"""Collection: full-resolution frames from Frigate's recordings, through
Frigate's API (never the cameras directly).

  continuous  one frame every collect_every_s over the window Frigate keeps
              (about a day), so every ordinary scene ends up in the set;
              night-time yard frames only one per 5 minutes.
  event       frames through every Frigate event on these cameras (people,
              dogs, rabbits, birds ... and him): the negatives.
  snapshot    each event's clean 640x360 snapshot, kept by Frigate for weeks.

Frames go to frames/<camera>/<YYYY-MM-DD>/ under the media folder, one row
each in the database. Already-saved frames are skipped."""
import io, json, os, shutil, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

from . import config, db, ha, rules

WINDOW = int(23.5 * 3600)
SETTLE = 120               # the newest 2 minutes may still be being written
EVENT_DAYS = 120          # Frigate keeps event snapshots for months; frames only for about a day
EVENT_STEP = 5
EVENT_MAX_FRAMES = 24
PARALLEL = 2               # Frigate decodes each frame: keep its load light

state = {"running": False, "last_start": None, "last_end": None, "last_ok": None, "last_counts": {}, "error": None}
_lock = threading.Lock()


def _get(path):
    with urllib.request.urlopen(config.options()["frigate_url"] + "/api" + path, timeout=60) as r:
        return json.load(r)


def _jpeg_size(data):
    i = 2
    while i < len(data) - 9:
        if data[i] != 0xFF:
            return None
        m = data[i + 1]; ln = int.from_bytes(data[i + 2:i + 4], "big")
        if m in (0xC0, 0xC1, 0xC2):
            return int.from_bytes(data[i + 7:i + 9], "big"), int.from_bytes(data[i + 5:i + 7], "big")
        i += 2 + ln
    return None


def store(rel, data, meta):
    """Write a frame file and its row (used by collection and by the import)."""
    path = os.path.join(config.FRAMES, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "wb") as f:
        f.write(data)
    os.replace(path + ".part", path)
    w, h = _jpeg_size(data) or (None, None)
    c = db.connect()
    c.execute("INSERT OR REPLACE INTO frames(file, camera, ts, source, event_id, frigate_label, frigate_score, w, h, bytes, added)"
              " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
              (rel, meta["camera"], meta["ts"], meta["source"], meta.get("event_id"), meta.get("frigate_label"),
               meta.get("frigate_score"), w, h, len(data), time.time()))
    c.commit()


def _have(c):
    return {r["file"] for r in c.execute("SELECT file FROM frames")}


def _fetch(job, have, missing):
    cam, ts, meta = job
    day = rules.local(ts).strftime("%Y-%m-%d")
    rel = f"{cam}/{day}/{cam}-{ts:.1f}.jpg".replace(".0.jpg", ".jpg")
    if rel in have:
        return "have"
    if (cam, float(ts)) in missing:
        return "missing"
    url = f"{config.options()['frigate_url']}/api/{cam}/recordings/{ts}/snapshot.jpg"
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            c = db.connect(); c.execute("INSERT OR IGNORE INTO missing VALUES (?, ?)", (cam, float(ts))); c.commit()
            return "missing"
        return "error"
    except Exception:
        return "error"
    if len(data) < 10_000 or not data.startswith(b"\xff\xd8"):
        return "error"
    store(rel, data, {"camera": cam, "ts": ts, **meta})
    return "saved"


def run_once(log=print):
    if not _lock.acquire(blocking=False):
        return
    state.update(running=True, last_start=time.time(), error=None)
    counts = {}
    try:
        now = time.time()
        c = db.connect(); have = _have(c)
        missing = {(r["camera"], r["ts"]) for r in c.execute("SELECT camera, ts FROM missing")}
        after = int(now) - EVENT_DAYS * 86400
        jobs = []
        for cam, cc in config.cameras().items():
            if cc.get("role") in ("thermal", "pool"):
                continue
            has_recs = False
            try:
                has_recs = bool(_get(f"/{cam}/recordings/summary"))
            except Exception:
                has_recs = False
            if not has_recs:
                continue
            events = _get(f"/events?cameras={cam}&after={after}&limit=10000&include_thumbnails=0")
            for e in events:
                if e.get("end_time") is None:
                    continue
                data = e.get("data") or {}
                meta = {"source": "event", "event_id": e["id"], "frigate_label": e["label"], "frigate_score": data.get("top_score")}
                t0, t1 = float(e["start_time"]), float(e["end_time"])
                if t1 > now - WINDOW:
                    n = min(EVENT_MAX_FRAMES, max(1, int((t1 - t0) // EVENT_STEP) + 1))
                    for ts in sorted({round(t0 + (t1 - t0) * i / max(1, n - 1), 1) for i in range(n)}):
                        jobs.append((cam, ts, meta))
            step = int(cc.get("collect_every_s", 60))
            for ts in range((int(now) - WINDOW) // step * step + step, int(now) - SETTLE, step):
                if rules.wanted(cam, "continuous", ts):
                    jobs.append((cam, ts, {"source": "continuous"}))
        with ThreadPoolExecutor(PARALLEL) as pool:
            for (cam, _, meta), res in zip(jobs, pool.map(lambda j: _fetch(j, have, missing), jobs)):
                k = f"{cam} {meta['source']} {res}"; counts[k] = counts.get(k, 0) + 1
        state.update(last_ok=True)
        log("collection: " + (", ".join(f"{k} {v}" for k, v in sorted(counts.items()) if "have" not in k) or "live snapshots only (no Frigate recordings)"))
    except Exception as e:
        state.update(last_ok=False, error=str(e)); log(f"collection failed: {e}")
    finally:
        state.update(running=False, last_end=time.time(), last_counts=counts)
        _lock.release()


_live_lock = threading.Lock()
_live_last: dict[str, float] = {}
_thermal_skip_logged = 0.0


def _is_flat_frame(data):
    """True if JPEG is solid/nearly-flat (e.g. FFmpeg solid-grey H.264 error-concealment frame)."""
    try:
        from PIL import Image, ImageStat
        with Image.open(io.BytesIO(data)) as im:
            im.thumbnail((160, 120))
            st = ImageStat.Stat(im.convert("RGB"))
            return max(st.stddev) < 3.0
    except Exception:
        return True


def _link_pool_frame(src_row, pool_cam):
    """Hard-link (or copy) a full-res source frame into `pool_cam` with 0 extra disk space."""
    src_path = os.path.join(config.FRAMES, src_row["file"])
    if not os.path.exists(src_path):
        return False
    ts = float(src_row["ts"])
    day = rules.local(ts).strftime("%Y-%m-%d")
    rel = f"{pool_cam}/{day}/{pool_cam}-{int(ts)}.jpg"
    dst_path = os.path.join(config.FRAMES, rel)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    if not os.path.exists(dst_path):
        try:
            os.link(src_path, dst_path)
        except OSError:
            shutil.copy2(src_path, dst_path + ".part")
            os.replace(dst_path + ".part", dst_path)
    c = db.connect()
    c.execute("INSERT OR IGNORE INTO frames(file, camera, ts, source, event_id, frigate_label, frigate_score, w, h, bytes, added)"
              " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
              (rel, pool_cam, ts, "continuous", None, None, None, src_row["w"], src_row["h"], src_row["bytes"], time.time()))
    c.commit()
    return True


def _sync_pool_frames(cam, cc, log=print):
    """Seed diverse full-res Yard frames into a `pool` target (hard-linked, 0 extra bytes),
    then add at most 1 fresh daytime frame per `collect_every_s`."""
    src_cam = (cc.get("source_camera") or "").strip()
    if not src_cam:
        src_cam = next((k for k, v in config.cameras().items() if v.get("role") == "yard"), "")
    if not src_cam:
        return
    c = db.connect()
    have_ts = {int(r["ts"]) for r in c.execute("SELECT ts FROM frames WHERE camera=? AND deleted IS NULL", (cam,))}
    if len(have_ts) < 30:
        # Seed up to 30 diverse full-res daytime/dusk/night frames across distinct days & lighting buckets
        rows = c.execute(
            "SELECT file, ts, w, h, bytes FROM frames WHERE camera=? AND deleted IS NULL "
            "AND source='continuous' AND COALESCE(w, 0) >= 1280 ORDER BY ts DESC LIMIT 5000",
            (src_cam,),
        ).fetchall()
        picked = []
        seen_buckets = set()
        # Pass 1: newest frame per (day, light_bucket), daytime first
        for daytime_only in (True, False):
            for r in rows:
                if len(have_ts) + len(picked) >= 30:
                    break
                if int(r["ts"]) in have_ts:
                    continue
                lb = rules.light_bucket(r["ts"], src_cam)
                if daytime_only and lb == "night":
                    continue
                bk = (rules.local(r["ts"]).strftime("%Y-%m-%d"), lb)
                if bk in seen_buckets:
                    continue
                seen_buckets.add(bk)
                picked.append(r)
        # Pass 2: if still under 30 (e.g. few distinct days), sample spread-out daytime frames
        if len(have_ts) + len(picked) < 30:
            picked_ts = {int(r["ts"]) for r in picked} | have_ts
            day_rows = [r for r in rows if int(r["ts"]) not in picked_ts and rules.light_bucket(r["ts"], src_cam) != "night"]
            need = 30 - len(have_ts) - len(picked)
            if day_rows and need > 0:
                step = max(1, len(day_rows) // need)
                for r in day_rows[::step][:need]:
                    picked.append(r)
        added = sum(1 for r in picked if _link_pool_frame(r, cam))
        if added:
            log(f"pool collection {cam}: seeded {added} full-res frames from {src_cam}")
        return
    # Ongoing: link newest daytime full-res frame from src_cam
    if not (6 <= rules.local(time.time()).hour < 19):
        return
    r = c.execute(
        "SELECT file, ts, w, h, bytes FROM frames WHERE camera=? AND deleted IS NULL "
        "AND source='continuous' AND COALESCE(w, 0) >= 1280 ORDER BY ts DESC LIMIT 1",
        (src_cam,),
    ).fetchone()
    if r and int(r["ts"]) not in have_ts:
        _link_pool_frame(r, cam)


def collect_live_once(log=print):
    """Grab one live JPEG per due camera (house, yard, thermal) from Frigate's go2rtc
    HTTP API (falling back to Frigate latest.jpg / HA camera_proxy). Works without
    Frigate disk recording enabled; thermal cameras stay gated on thermal_active_entity.
    Pool targets hard-link full-res frames from their source yard camera."""
    cams = config.cameras()
    if not cams:
        return
    if not _live_lock.acquire(blocking=False):
        return
    global _thermal_skip_logged
    try:
        now = time.time()
        due = []
        for k, cc in cams.items():
            step = int(cc.get("collect_every_s", 3600 if cc.get("role") == "pool" else 60))
            if cc.get("role") == "yard" and not (6 <= rules.local(now).hour < 19):
                # Nighttime yard thinning: at most 1 frame every 5 min
                step = max(step, 300)
            if now - _live_last.get(k, 0.0) >= step:
                due.append((k, cc))
        if not due:
            return
        o = config.options()
        gate_ent = (o.get("thermal_active_entity") or "").strip()
        gate_val = (o.get("thermal_active_value") or "").strip()
        go2rtc = (o.get("go2rtc_url") or "http://ccab4aaf-frigate-fa:1984").rstrip("/")
        frigate = (o.get("frigate_url") or "http://ccab4aaf-frigate-fa:5000").rstrip("/")
        thermal_ok = None
        for cam, cc in due:
            if cc.get("role") == "pool":
                try:
                    _sync_pool_frames(cam, cc, log)
                except Exception as e:
                    log(f"pool collection {cam}: {e}")
                _live_last[cam] = time.time()
                continue
            is_thermal = (cc.get("role") == "thermal")
            if is_thermal and gate_ent and gate_val:
                if thermal_ok is None:
                    cur = ha.entity_state(gate_ent)
                    thermal_ok = (cur == gate_val)
                    if not thermal_ok and now - _thermal_skip_logged >= 3600:
                        _thermal_skip_logged = now
                        log(f"thermal collection: skipped ({gate_ent}={cur!r}, waiting for {gate_val!r})")
                if not thermal_ok:
                    continue
            ts = time.time()
            min_bytes = 1500 if is_thermal else 10_000
            data = b""
            try:
                for url in (f"{go2rtc}/api/frame.jpeg?src={cam}", f"{frigate}/api/{cam}/latest.jpg"):
                    try:
                        with urllib.request.urlopen(url, timeout=15) as r:
                            data = r.read()
                        if len(data) >= min_bytes and data.startswith(b"\xff\xd8"):
                            break
                    except Exception:
                        data = b""
                if not (len(data) >= min_bytes and data.startswith(b"\xff\xd8")):
                    data = ha.camera_snapshot(f"camera.{cam}", timeout=15) or b""
                if len(data) >= min_bytes and data.startswith(b"\xff\xd8") and not _is_flat_frame(data):
                    day = rules.local(ts).strftime("%Y-%m-%d")
                    rel = f"{cam}/{day}/{cam}-{int(ts)}.jpg"
                    store(rel, data, {"camera": cam, "ts": float(int(ts)), "source": "continuous"})
                    _live_last[cam] = ts
                else:
                    _live_last[cam] = ts
                    log(f"live collection {cam}: unusable/flat frame ({len(data)} bytes)")
            except Exception as e:
                _live_last[cam] = ts
                log(f"live collection {cam}: {e}")
    finally:
        _live_lock.release()


collect_thermal_once = collect_live_once
