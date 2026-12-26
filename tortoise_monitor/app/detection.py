"""Live detection: where he is now.

The training server is the main detector: it reads Frigate's restream and
posts what it finds. While its results keep arriving, this add-on only
decides what they mean. When they stop (the server is off, busy or gone),
the add-on runs the same detector itself -- OpenVINO on this machine's Intel
GPU (VA-API decodes and scales the keyframes), or its CPU -- and hands back
as soon as the server reports again.

Each result: the best box over MODEL_YES means he is seen; where his feet
are against the pen outline gives the place. The add-on publishes the
entities, keeps a row per sighting (for the heatmap), counts cycles per hour
(for the Results page), and keeps a picture of the last sighting."""
import io, json, math, os, threading, time
from datetime import datetime, timezone

import numpy as np

from . import align, config, db, ha, rules, stats
from . import paths_worker  # noqa: F401  (puts the shared detector module on the path)
import tmdetect as D

STALE_S = 60            # a camera with no result this long: its entities go to "unknown"
# Location: the house camera decides House (it sees him) or Out of house (a
# usable frame without him). Outside walls comes from the yard camera and holds
# until the house camera sees him again or it is cleared by hand, so the escape
# alert can't clear when he walks out of the yard camera's view. No answer from
# a camera changes nothing.
LOCATION_TEXT = {"house": "House", "out": "Out of house", "outside": "Outside walls"}
SNAP_EVERY_S = 30       # last-location picture: at most this often while he stays put
WAKE_SUSTAIN_S = 45.0   # must stay shifted at least this long (ignores 1-2 frame detector jitter)
WAKE_MIN_HOUR = 5.5     # before 5:30 AM local, re-anchor overnight wiggles instead of waking
SLEEP_MIN_HOUR = 14.5   # 2:30 PM local: earliest hour to confirm bedtime
SLEEP_TRACK_HOUR = 13.5 # 1:30 PM local: begin stillness window early if already awake today
SLEEP_CONFIRM_S = 35 * 60.0  # 35 minutes of continuous stillness to confirm bedtime
SLEEP_WAKE_SUSTAIN_S = 45.0  # must stay shifted at least this long to cancel bedtime
SLEEP_MISS_TOLERANCE_S = 180.0  # tolerate brief missed house detections without resetting stillness
ACTIVITY_COOLDOWN_S = 300.0     # 5 min dedup for identical consecutive activity events
PATROL_WINDOW_S = 600.0         # 10 min rolling window of yard foot points
PATROL_MIN_POINTS = 6           # minimum sightings in window to judge patrolling
PATROL_STEP_MIN_PCT = 1.5       # ignore per-frame jitter smaller than 1.5%
PATROL_MAX_SPEED_PCT = 3.5      # max tortoise walk speed (%/s); rejects teleporting false positives
PATROL_CELL_PCT = 8.0           # coarse heatmap grid cell size (% of frame)
PATROL_MIN_CELLS = 8            # must traverse >= 8 distinct grid cells (linear or circular trail)
PATROL_PATH_PCT = 150.0         # cumulative smooth travel >= 150% of frame in 10 min
PATROL_SPAN_PCT = 35.0          # spatial span >= 35% of frame (not pacing in one spot)
POOL_SUSTAIN_S = 15.0           # must stay in soaking pool >= 15s (ignores rim walk-bys)
POOL_MISS_GRACE_S = 15.0        # tolerate brief missed detection while in pool
POOL_ELLIPSE_INSET = 0.85       # inset auto-detected pool box to interior water area (excludes outer rim)
POOL_MEDIAN_WINDOW = 7          # rolling median of recent pool boxes (ignores 1-frame stretched detections)
LOC_SUSTAIN_S = 20.0            # house <-> out must hold >= 20s (ignores IR switches / 1-frame misses)
OUTSIDE_SUSTAIN_S = 12.0        # outside-walls must hold >= 12s (~3 frames) before latching escape alert


def server_fresh_s():
    return max(20, 4 * int(config.options().get("detect_every_s", 5)))


def model_files(run):
    d = os.path.join(config.MODELS, str(run))
    return {"dir": d, "xml": os.path.join(d, "model.xml"), "bin": os.path.join(d, "model.bin"), "pt": os.path.join(d, "best.pt")}


def frame_size(cam):
    c = db.connect()
    r = c.execute("SELECT w, h FROM frames WHERE camera=? AND source='continuous' AND w IS NOT NULL ORDER BY ts DESC LIMIT 1", (cam,)).fetchone()
    if r:
        return (r["w"], r["h"])
    rl = rules.role(cam)
    return (2688, 1512) if rl in ("yard", "pool") else (256, 192) if rl == "thermal" else (2560, 1440)


def _parse_exclude_zones(raw):
    if not raw:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return []
    return raw if isinstance(raw, list) else []


def _parse_pool_zone(raw):
    """Parse pool_zone config: [cx, cy, rx, ry] ellipse in % or [[x, y], ...] polygon in %."""
    if not raw or (isinstance(raw, str) and raw.strip().lower() == "auto"):
        return None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return None
    if not isinstance(raw, list) or not raw:
        return None
    if len(raw) == 4 and all(isinstance(v, (int, float)) for v in raw):
        return ("ellipse", [float(v) for v in raw])
    if len(raw) >= 3 and isinstance(raw[0], list):
        return ("poly", raw)
    return None


def _point_in_pool(x, y, pool):
    if not pool:
        return False
    kind, data = pool
    if kind == "ellipse":
        cx, cy, rx, ry = data
        if rx <= 0 or ry <= 0:
            return False
        return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0
    return _point_in_zone(x, y, data)


def _point_in_zone(x, y, zone):
    """zone is [x1, y1, x2, y2] (percent rect) or [[x, y], ...] (percent polygon)."""
    if not isinstance(zone, list) or not zone:
        return False
    if isinstance(zone[0], (int, float)) and len(zone) == 4:
        return zone[0] <= x <= zone[2] and zone[1] <= y <= zone[3]
    inside = False
    n = len(zone)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = zone[i][0], zone[i][1]
        xj, yj = zone[j][0], zone[j][1]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def _pick_thermal_spot(bp, zones):
    """Pick (x_pct, y_pct) inside the tortoise box avoiding excluded zones (e.g. UV lamp/chain).
    Returns center if unobstructed, else nearest unobstructed point in inner 60% of box, or None."""
    cx, cy = bp["cx_pct"], bp["cy_pct"]
    if not zones or not any(_point_in_zone(cx, cy, z) for z in zones):
        return cx, cy
    best, best_d2 = None, 1e9
    rx, ry = bp["w_pct"] * 0.30, bp["h_pct"] * 0.30
    for iy in range(-3, 4):
        for ix in range(-3, 4):
            px = cx + (ix / 3.0) * rx
            py = cy + (iy / 3.0) * ry
            if any(_point_in_zone(px, py, z) for z in zones):
                continue
            d2 = (px - cx) ** 2 + (py - cy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best = (round(px, 2), round(py, 2))
    return best


def snapshot_jpeg(rgb, cam, box_frame, size, poly):
    """The frame he was last seen in, with the pen outline and his box drawn."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(rgb)
    W, H = im.size; sx, sy = W / size[0], H / size[1]
    d = ImageDraw.Draw(im)
    if poly:
        d.line([(p[0] * W, p[1] * H) for p in poly + poly[:1]], fill=(255, 79, 216), width=2)
    if box_frame:
        b = box_frame
        d.rectangle([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], outline=(255, 212, 0), width=3)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=82)
    return buf.getvalue()


def _full_res_snapshot(cam, is_thermal=False):
    """Grab one full-resolution native JPEG from go2rtc so Results snapshots saved for
    training are never downscaled to the inference model's imgsz."""
    import urllib.request
    from PIL import Image
    go2rtc = (config.options().get("go2rtc_url") or "http://ccab4aaf-frigate-fa:1984").rstrip("/")
    min_bytes = 1500 if is_thermal else 10_000
    try:
        with urllib.request.urlopen(f"{go2rtc}/api/frame.jpeg?src={cam}", timeout=5) as r:
            data = r.read()
        if len(data) >= min_bytes and data.startswith(b"\xff\xd8"):
            with Image.open(io.BytesIO(data)) as im:
                w, h = im.size
            if w > 0 and h > 0:
                return data, w, h
    except Exception:
        pass
    return None, 0, 0


def raw_jpeg(rgb):
    """Clean unannotated frame saved alongside a live snapshot so it can be fed back into training."""
    from PIL import Image
    buf = io.BytesIO(); Image.fromarray(rgb).save(buf, "JPEG", quality=90)
    return buf.getvalue()


class LocalLoop(threading.Thread):
    """This add-on's own detection for one camera (the fallback)."""

    def __init__(self, mgr, cam, run):
        super().__init__(daemon=True)
        self.mgr, self.cam, self.run_id = mgr, cam, run
        self.stopping = False; self.reader = None; self.device = None; self.error = None

    def build(self, hwaccel):
        import openvino as ov
        cc = config.cameras()[self.cam]
        mdl = db.kv_get(f"model:{self.cam}") or {}
        w, h = frame_size(self.cam)
        self.lb = D.Letterbox(int(mdl.get("imgsz") or cc.get("imgsz", 960)), w, h)
        self.size = (w, h)
        url = f"{config.options()['restream_url'].rstrip('/')}/{self.cam}"
        self.reader = D.KeyframeReader(url, self.lb.sw, self.lb.sh, hwaccel=hwaccel, log=self.mgr.log)
        self.reader.start()
        dev = "GPU" if "GPU" in ov.Core().available_devices else "CPU"
        self.det = D.OpenVinoDetector(model_files(self.run_id)["xml"], dev, self.reader.kind, cache_dir=config.OV_CACHE)
        self.device = f"this add-on, {'Intel GPU' if dev == 'GPU' else 'CPU'}" + (" (VA-API decode)" if hwaccel else "")

    def run(self):
        hw = "vaapi" if os.path.exists("/dev/dri/renderD128") else None
        try:
            self.build(hw)
        except Exception as e:
            self.error = str(e); self.mgr.log(f"local detection {self.cam}: {e}"); return
        started = time.time(); last = 0.0; every = float(config.options().get("detect_every_s", 5))
        while not self.stopping:
            f = self.reader.newest(after=last, timeout=20)
            if f is None:
                if hw and self.reader.frames == 0 and time.time() - started > 30:
                    self.mgr.log(f"local detection {self.cam}: no frames through VA-API; decoding on the CPU instead")
                    self.reader.stop(); hw = None
                    try:
                        self.build(None)
                    except Exception as e:
                        self.error = str(e); return
                continue
            ts, buf, bad = f; last = ts
            if bad:                                      # no answer from this frame
                self.mgr.handle(self.cam, ts, self.run_id, [], self.size, "local", self.device, None, unusable=bad)
                time.sleep(max(0.0, every - (time.time() - ts)))
                continue
            x = self.lb.pad_nv12(buf) if self.reader.kind == "nv12" else self.lb.pad_rgb(np.frombuffer(buf, np.uint8).reshape(self.lb.sh, self.lb.sw, 3))
            t = time.time(); dets = D.decode(self.det(x), self.lb); ms = (time.time() - t) * 1000
            self.mgr.handle(self.cam, ts, self.run_id, dets, self.size, "local", self.device, ms,
                            frame=(self.reader.kind, buf, self.lb.sw, self.lb.sh))
            time.sleep(max(0.0, every - (time.time() - ts)))
        self.reader.stop()

    def stop(self):
        self.stopping = True
        if self.reader:
            self.reader.stop()


class Manager:
    def __init__(self, mqtt, log=print):
        self.mqtt, self.log = mqtt, log
        self.lock = threading.Lock()
        self.cams = {}
        self.local = {}
        self.last_seen = db.kv_get("last_seen", None)
        self.location = db.kv_get("location", None)          # {"place": house|out|outside, "since": ts}
        self._loc_pending = None                             # (place, since_ts) awaiting LOC_SUSTAIN_S
        self._outside_since = None                           # first ts of continuous yard outside-walls sighting
        self.awake = db.kv_get("awake_state", None)          # {"date", "awake", "woke_at", "reason", "anchor", "moved_since"}
        self.asleep = db.kv_get("asleep_state", None)        # {"date", "asleep", "asleep_at", "reason", "anchor", "still_since", "last_box_ts", "moved_since"}
        self.activity = db.kv_get("activity_log", None)      # {"date", "events": [{"text", "kind", "ts"}]}
        self._yard_trail = []                                # [(ts, fx_pct, fy_pct)] rolling 10-min window
        self._yard_last_ts = 0.0
        self._pool_since = None
        self._pool_last_in = 0.0
        self._pool_auto = db.kv_get("pool_auto", None)       # {"cam", "pool_cam", "run", "score", "ellipse": [cx,cy,rx,ry], "ts"}
        self._pool_samples = []                              # recent raw pool ellipses for rolling median
        self._pool_samples_key = None                        # (cam, run) for self._pool_samples
        self._pool_scan_at = 0.0
        self._pool_model_run = None
        self._pool_det = None                                # (run_id, OpenVinoDetector) cached for periodic scans
        self._stats_scan_at = 0.0
        self._align_running = False
        self.aligner = align.OutlineAligner(log=self.log)
        self._thermal_valid = False
        self._thermal_pushed_at = 0.0
        self._thermal_pushed_xy = None
        mqtt.on_press("clear_outside_walls", self.clear_outside_walls)
        threading.Thread(target=self._loop, daemon=True).start()

    def cam(self, cam):
        return self.cams.setdefault(cam, {"source": None, "device": None, "ts": None, "ms": None, "seen": None, "place": None,
                                          "score": None, "server_ts": 0, "snap_ts": 0, "snap_place": None, "run": None,
                                          "unusable": None, "unusable_logged": 0})

    def handle(self, cam, ts, run, dets, size, source, device, ms, frame=None, jpeg=None, unusable=None):
        """One detection cycle's result, from a server or from this add-on.
        `unusable` (why the frame can't be used) means no answer: nothing about
        him changes, and the camera's last answer ages towards stale."""
        with self.lock:
            st = self.cam(cam)
            if source != "local":
                st["server_ts"] = time.time()
            elif time.time() - st["server_ts"] < server_fresh_s():
                return                                   # a server is reporting: its results win
            if unusable:
                st["unusable"] = {"ts": ts, "reason": unusable, "source": source}
                log_it = ts - st["unusable_logged"] >= 300
                if log_it:
                    st["unusable_logged"] = ts
        if unusable:
            c = db.connect()
            c.execute("INSERT INTO cycles(camera, hour, n, seen, outside, bad) VALUES (?,?,0,0,0,1) "
                      "ON CONFLICT(camera, hour) DO UPDATE SET bad=bad+1", (cam, ts - ts % 3600))
            c.commit()
            if log_it:
                self.log(f"detection {cam}: frame not used ({unusable}); no answer")
            return
        is_thermal = rules.role(cam) == "thermal"
        is_yard = rules.role(cam) == "yard"
        tort_dets = [d for d in dets if (d[2] if len(d) > 2 else 0) == 0]
        pool_dets = [d for d in dets if len(d) > 2 and d[2] == 1 and d[0] >= rules.MODEL_YES] if is_yard else []
        with self.lock:
            top = tort_dets[0] if tort_dets and tort_dets[0][0] >= rules.MODEL_YES else None
            poly = rules.effective_outline(cam) if rules.outlined(cam) else None
            place = rules.place(cam, top[1], size, poly) if top else None
            box_pct = None
            if top and size[0] and size[1]:
                b = top[1]
                x1 = round(max(0.0, min(100.0, b[0] / size[0] * 100.0)), 2)
                y1 = round(max(0.0, min(100.0, b[1] / size[1] * 100.0)), 2)
                x2 = round(max(0.0, min(100.0, b[2] / size[0] * 100.0)), 2)
                y2 = round(max(0.0, min(100.0, b[3] / size[1] * 100.0)), 2)
                cx = round((x1 + x2) / 2.0, 2)
                cy = round((y1 + y2) / 2.0, 2)
                box_pct = {
                    "x1_pct": x1, "y1_pct": y1, "x2_pct": x2, "y2_pct": y2,
                    "cx_pct": cx, "cy_pct": cy,
                    "w_pct": round(max(0.0, x2 - x1), 2), "h_pct": round(max(0.0, y2 - y1), 2),
                }
            centroid = (box_pct["cx_pct"], box_pct["cy_pct"]) if (box_pct and is_thermal) else None
            st.update(source=source, device=device, ts=ts, ms=ms, seen=bool(top), place=place,
                      score=top[0] if top else None, run=run, centroid=centroid, box_pct=box_pct)
        # If the active yard model is multi-class (cls 1 = pool), update live pool location directly
        if pool_dets and size[0] > 0 and size[1] > 0:
            phit = None
            for pd in pool_dets:
                cxn = (pd[1][0] + pd[1][2]) * 0.5 / size[0]
                cyn = (pd[1][1] + pd[1][3]) * 0.5 / size[1]
                if not poly or rules.inside((cxn, cyn), poly):
                    phit = pd
                    break
            if phit:
                sc, bx = float(phit[0]), phit[1]
                ell = [
                    round((bx[0] + bx[2]) * 50.0 / size[0], 2),
                    round((bx[1] + bx[3]) * 50.0 / size[1], 2),
                    round((bx[2] - bx[0]) * 50.0 / size[0], 2),
                    round((bx[3] - bx[1]) * 50.0 / size[1], 2),
                ]
                save_snap = None
                log_pool = False
                with self.lock:
                    prev = self._pool_auto or {}
                    prev_ell = prev.get("ellipse")
                    skey = (cam, run)
                    if self._pool_samples_key != skey:
                        self._pool_samples = []
                        self._pool_samples_key = skey
                    self._pool_samples.append(ell)
                    if len(self._pool_samples) > POOL_MEDIAN_WINDOW:
                        del self._pool_samples[:-POOL_MEDIAN_WINDOW]
                    # If we already have a saved pool for this cam/run, wait for 3 samples so a single
                    # stretched frame right after restart can't overwrite it; otherwise take rolling median.
                    have_saved = bool(prev_ell and prev.get("cam") == cam and prev.get("run") == run)
                    if not have_saved or len(self._pool_samples) >= 3:
                        mid = len(self._pool_samples) // 2
                        med = [round(sorted(s[i] for s in self._pool_samples)[mid], 2) for i in range(4)]
                        moved = (not prev_ell) or any(abs(a - b) >= 1.5 for a, b in zip(prev_ell, med))
                        age_ok = (ts - float(prev.get("ts") or 0)) >= 600.0
                        self._pool_auto = {"cam": cam, "pool_cam": cam, "run": run, "score": round(sc, 3), "ellipse": med, "ts": ts}
                        if moved or age_ok or prev.get("run") != run:
                            save_snap = dict(self._pool_auto)
                            log_pool = moved or prev.get("run") != run
                if save_snap:
                    db.kv_set("pool_auto", save_snap)
                    if log_pool:
                        self.log(f"pool: multi-class run {run} located {cam} pool at {save_snap['ellipse']} ({sc:.2f})")
        c = db.connect()
        hour = ts - ts % 3600
        c.execute("INSERT INTO cycles(camera, hour, n, seen, outside) VALUES (?,?,1,?,?) "
                  "ON CONFLICT(camera, hour) DO UPDATE SET n=n+1, seen=seen+excluded.seen, outside=outside+excluded.outside",
                  (cam, hour, 1 if top else 0, 1 if place == "outside" else 0))
        if top:
            fx, fy = rules.foot(top[1], size)
            c.execute("INSERT INTO detections(camera, ts, run, source, score, box, w, h, fx, fy, place) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                      (cam, ts, run, source, top[0], json.dumps(top[1]), size[0], size[1], fx, fy, place))
            if not is_thermal:
                self.last_seen = {"ts": ts, "camera": cam, "place": place, "score": top[0], "source": source}
                db.kv_set("last_seen", self.last_seen, c)
        c.commit()
        self.publish()
        if top and (place != st["snap_place"] or ts - st["snap_ts"] >= SNAP_EVERY_S):
            rgb = None
            try:
                if frame:
                    kind, buf, w, h = frame
                    rgb = D.nv12_to_rgb(buf, w, h) if kind == "nv12" else np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                elif jpeg:
                    from PIL import Image
                    rgb = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
            except Exception as e:
                self.log(f"snapshot {cam}: {e}")
            if rgb is not None:
                jp = snapshot_jpeg(rgb, cam, top[1], size, poly)
                raw_jp, raw_w, raw_h = _full_res_snapshot(cam, is_thermal)
                if not raw_jp:
                    raw_jp = raw_jpeg(rgb)
                    raw_w, raw_h = int(rgb.shape[1]), int(rgb.shape[0])
                meta = json.dumps({"ts": ts, "run": run, "score": top[0], "box": top[1],
                                   "w": raw_w, "h": raw_h,
                                   "det_w": size[0], "det_h": size[1], "place": place})
                targets = (f"{cam}.jpg",) if is_thermal else (f"{cam}.jpg", "last.jpg")
                for name in targets:
                    with open(os.path.join(config.LIVE, name + ".part"), "wb") as f:
                        f.write(jp)
                    os.replace(os.path.join(config.LIVE, name + ".part"), os.path.join(config.LIVE, name))
                raw_dir = os.path.join(config.LIVE, "raw"); os.makedirs(raw_dir, exist_ok=True)
                with open(os.path.join(raw_dir, f"{cam}.jpg.part"), "wb") as f:
                    f.write(raw_jp)
                os.replace(os.path.join(raw_dir, f"{cam}.jpg.part"), os.path.join(raw_dir, f"{cam}.jpg"))
                with open(os.path.join(raw_dir, f"{cam}.json.part"), "w") as f:
                    f.write(meta)
                os.replace(os.path.join(raw_dir, f"{cam}.json.part"), os.path.join(raw_dir, f"{cam}.json"))
                if not is_thermal:
                    self.mqtt.image("last_location", jp)
                st["snap_ts"], st["snap_place"] = ts, place
                if place == "outside":                   # kept for the Results page (the newest 200)
                    d = os.path.join(config.LIVE, "outside"); os.makedirs(d, exist_ok=True)
                    rd = os.path.join(d, "raw"); os.makedirs(rd, exist_ok=True)
                    base = f"{cam}-{ts:.0f}"
                    with open(os.path.join(d, f"{base}.jpg"), "wb") as f:
                        f.write(jp)
                    with open(os.path.join(rd, f"{base}.jpg"), "wb") as f:
                        f.write(raw_jp)
                    with open(os.path.join(rd, f"{base}.json"), "w") as f:
                        f.write(meta)
                    jpgs = sorted(n for n in os.listdir(d) if n.endswith(".jpg"))
                    for old in jpgs[:-200]:
                        os.remove(os.path.join(d, old))
                        for ext in (".jpg", ".json"):
                            p_old = os.path.join(rd, old[:-4] + ext)
                            if os.path.exists(p_old):
                                os.remove(p_old)

    def publish(self):
        now = time.time()
        by_role = {}
        for cam, st in self.cams.items():
            fresh = st["ts"] is not None and now - st["ts"] < STALE_S
            by_role.setdefault(rules.role(cam), []).append((st, fresh))

        def any_seen(role, place=None):
            rows = by_role.get(role, [])
            if not rows or not any(f for _, f in rows):
                return None                               # not running: unknown
            return any(f and st["seen"] and (place is None or st["place"] == place) for st, f in rows)
        house, yard, raw_walls = any_seen("house"), any_seen("yard"), any_seen("yard", "outside")
        with self.lock:
            if raw_walls:
                if self._outside_since is None:
                    self._outside_since = now
                walls = (now - self._outside_since) >= OUTSIDE_SUSTAIN_S
                outside_since = self._outside_since
            else:
                self._outside_since = None
                walls = raw_walls
                outside_since = None
        self.mqtt.state("in_house", house)
        self.mqtt.state("in_yard", yard)
        self.mqtt.state("outside_walls", walls)
        self.mqtt.state("thermal_seen", any_seen("thermal"))
        h_hit = next(((c_name, st) for c_name, st in self.cams.items()
                      if rules.role(c_name) == "house" and st["ts"] and now - st["ts"] < STALE_S and st.get("box_pct")), None)
        if h_hit:
            h_cam, h_st = h_hit
            bp = h_st["box_pct"]
            self.mqtt.state("house_box", f"{bp['cx_pct']:.1f},{bp['cy_pct']:.1f}")
            self.mqtt.attributes("house_box", {"valid": True, **bp, "score": h_st["score"], "camera": h_cam, "ts": h_st["ts"]})
        else:
            self.mqtt.state("house_box", "none")
            self.mqtt.attributes("house_box", {"valid": False})
        y_hit = next(((c_name, st) for c_name, st in self.cams.items()
                      if rules.role(c_name) == "yard" and st["ts"] and now - st["ts"] < STALE_S and st.get("box_pct")), None)
        if y_hit:
            y_cam, y_st = y_hit
            ybp = y_st["box_pct"]
            self.mqtt.state("yard_box", f"{ybp['cx_pct']:.1f},{ybp['cy_pct']:.1f}")
            self.mqtt.attributes("yard_box", {
                "valid": True, **ybp,
                "x1": ybp["x1_pct"], "y1": ybp["y1_pct"], "x2": ybp["x2_pct"], "y2": ybp["y2_pct"],
                "cx": ybp["cx_pct"], "cy": ybp["cy_pct"], "w": ybp["w_pct"], "h": ybp["h_pct"],
                "score": y_st["score"], "camera": y_cam, "ts": y_st["ts"],
            })
        else:
            self.mqtt.state("yard_box", "none")
            self.mqtt.attributes("yard_box", {"valid": False})
        obs_role, obs_box = (("house", h_hit[1]["box_pct"]) if h_hit else
                             ("yard", y_hit[1]["box_pct"]) if y_hit else (None, None))
        with self.lock:
            cur = self.location["place"] if self.location else None
            new = "house" if house else "outside" if walls else "out" if house is False and cur != "outside" else cur
            if new != cur:
                if cur is None or new == "outside":
                    self._loc_pending = None
                    self.set_location(new, "", ts=outside_since if new == "outside" else None)
                else:
                    if not self._loc_pending or self._loc_pending[0] != new:
                        self._loc_pending = (new, now)
                    elif (now - self._loc_pending[1]) >= LOC_SUSTAIN_S:
                        since = self._loc_pending[1]
                        self._loc_pending = None
                        self.set_location(new, "", ts=since)
            else:
                self._loc_pending = None
        if self.location:
            self.mqtt.state("location", LOCATION_TEXT[self.location["place"]])
            from datetime import datetime, timezone
            self.mqtt.attributes("location", {"since": datetime.fromtimestamp(self.location["since"], timezone.utc).isoformat()})
        self._update_awake(now, obs_role, obs_box)
        self._update_asleep(now, obs_role, obs_box)
        self._update_yard_activities(now, y_hit)
        t_hit = next(((c_name, st) for c_name, st in self.cams.items()
                      if rules.role(c_name) == "thermal" and st["ts"] and now - st["ts"] < STALE_S and st.get("box_pct")), None)
        if t_hit:
            t_cam, t_st = t_hit
            bp = t_st["box_pct"]
            zones = _parse_exclude_zones((config.cameras().get(t_cam) or {}).get("exclude_zones"))
            spot = _pick_thermal_spot(bp, zones)
            if spot is not None:
                sx, sy = spot
                shifted = (sx != bp["cx_pct"] or sy != bp["cy_pct"])
                self.mqtt.state("thermal_position", f"{sx:.1f},{sy:.1f}")
                self.mqtt.attributes("thermal_position", {"valid": True, "x_pct": sx, "y_pct": sy, **bp,
                                                          "spot_shifted": shifted, "spot_occluded": False,
                                                          "score": t_st["score"], "camera": t_cam, "ts": t_st["ts"]})
                self._push_thermal_spot(sx, sy, True, now, box_pct=bp)
            else:
                self.mqtt.state("thermal_position", "occluded")
                self.mqtt.attributes("thermal_position", {"valid": False, **bp, "spot_occluded": True,
                                                          "score": t_st["score"], "camera": t_cam, "ts": t_st["ts"]})
                self._push_thermal_spot(0.0, 0.0, False, now, box_pct=None)
        elif by_role.get("thermal"):
            self.mqtt.state("thermal_position", "none")
            self.mqtt.attributes("thermal_position", {"valid": False})
            self._push_thermal_spot(0.0, 0.0, False, now, box_pct=None)
        self._publish_activity(now)
        if self.last_seen:
            from datetime import datetime, timezone
            self.mqtt.state("last_seen", datetime.fromtimestamp(self.last_seen["ts"], timezone.utc).isoformat())
            self.mqtt.state("last_place", rules.PLACE_TEXT.get(self.last_seen["place"], self.last_seen["place"]))
            self.mqtt.attributes("last_seen", {"camera": self.last_seen["camera"], "place": rules.PLACE_TEXT.get(self.last_seen["place"]),
                                               "score": self.last_seen["score"], "detected_by": self.last_seen["source"]})
        srcs = sorted({st["device"] for st in self.cams.values() if st["ts"] and now - st["ts"] < STALE_S and st["device"]})
        self.mqtt.state("detector", "; ".join(srcs) if srcs else "not running")
        yard_cams = [c_name for c_name, cc in config.cameras().items() if cc.get("role") == "yard"]
        if yard_cams:
            al = self.aligner.get(yard_cams[0]) or {}
            st_name = al.get("status") or ("pending" if rules.outline(yard_cams[0]) else "no_outline")
            moved = st_name == "lost"
            al_attrs = {k: al.get(k) for k in ("status", "method", "shift_pct", "max_shift_pct", "dx_pct", "dy_pct",
                                               "rot_deg", "visible_pct", "inliers", "good", "ecc_cc", "reason",
                                               "checked_at", "aligned_at", "ref_frame", "night_skipped")
                        if al.get(k) is not None}
            self.mqtt.state("yard_camera_moved", moved)
            self.mqtt.attributes("yard_camera_moved", al_attrs)
            self.mqtt.state("outline_alignment", st_name)
            self.mqtt.attributes("outline_alignment", al_attrs)

    @staticmethod
    def _body_size(box):
        return max(float(box.get("w_pct") or 0.0), float(box.get("h_pct") or 0.0))

    def _update_awake(self, now, obs_role, obs_box):
        """Daily wake-up tracker (camera-agnostic: works whether he slept in the house or yard).
        Resets at local midnight; before WAKE_MIN_HOUR re-anchors overnight wiggles; after
        WAKE_MIN_HOUR trips once per day on sustained movement or switching cameras."""
        local_dt = datetime.fromtimestamp(now).astimezone()
        today = local_dt.strftime("%Y-%m-%d")
        hour = local_dt.hour + local_dt.minute / 60.0
        save = False
        log_msg = None
        with self.lock:
            st = self.awake
            if not isinstance(st, dict) or st.get("date") != today:
                st = {
                    "date": today,
                    "awake": False,
                    "woke_at": None,
                    "reason": None,
                    "anchor_role": obs_role,
                    "anchor": [float(obs_box["cx_pct"]), float(obs_box["cy_pct"])] if obs_box else None,
                    "moved_since": None,
                }
                self.awake = st
                save = True
            if not st["awake"] and obs_box is not None:
                cx, cy = float(obs_box["cx_pct"]), float(obs_box["cy_pct"])
                body = self._body_size(obs_box)
                wake_dist = max(3.5, 0.38 * body)
                reanchor_dist = max(1.0, 0.08 * body)
                if not st.get("anchor") or not st.get("anchor_role"):
                    st["anchor_role"] = obs_role
                    st["anchor"] = [cx, cy]
                    save = True
                elif hour < WAKE_MIN_HOUR:
                    st["moved_since"] = None
                    ax, ay = float(st["anchor"][0]), float(st["anchor"][1])
                    if st.get("anchor_role") != obs_role or math.hypot(cx - ax, cy - ay) >= reanchor_dist:
                        st["anchor_role"] = obs_role
                        st["anchor"] = [cx, cy]
                        save = True
                elif st.get("anchor_role") != obs_role:
                    if st.get("moved_since") is None:
                        st["moved_since"] = now
                    elif now - float(st["moved_since"]) >= WAKE_SUSTAIN_S:
                        st["awake"] = True
                        st["woke_at"] = float(st["moved_since"])
                        st["reason"] = f"moved_{obs_role}"
                        st["moved_since"] = None
                        save = True
                        log_msg = f"awake: woke up (switched to {obs_role})"
                        self._record_activity_locked(today, "Woke up", "day", st["woke_at"])
                else:
                    ax, ay = float(st["anchor"][0]), float(st["anchor"][1])
                    dist = math.hypot(cx - ax, cy - ay)
                    if dist >= wake_dist:
                        if st.get("moved_since") is None:
                            st["moved_since"] = now
                        elif now - float(st["moved_since"]) >= WAKE_SUSTAIN_S:
                            st["awake"] = True
                            st["woke_at"] = now
                            st["reason"] = f"moved_{obs_role}"
                            st["moved_since"] = None
                            save = True
                            log_msg = f"awake: woke up ({obs_role}, moved {dist:.1f}% >= {wake_dist:.1f}%)"
                            self._record_activity_locked(today, "Woke up", "day", now)
                    else:
                        st["moved_since"] = None
            snap = dict(st)
        if save:
            db.kv_set("awake_state", snap)
        if log_msg:
            self.log(log_msg)
        self.mqtt.state("awake", bool(snap["awake"]))
        woke_iso = datetime.fromtimestamp(snap["woke_at"], timezone.utc).isoformat() if snap.get("woke_at") else None
        self.mqtt.attributes("awake", {"date": snap["date"], "woke_at": woke_iso, "reason": snap.get("reason")})

    def _update_asleep(self, now, obs_role, obs_box):
        """Daily bedtime tracker (camera-agnostic: works whether he settles in the house or yard).
        Resets at local midnight; trips after ~35 min of continuous stillness in the afternoon/evening
        (no sunset/UV requirement), and converts 'Went to bed' -> 'Took a nap' if he wakes back up."""
        local_dt = datetime.fromtimestamp(now).astimezone()
        today = local_dt.strftime("%Y-%m-%d")
        hour = local_dt.hour + local_dt.minute / 60.0
        save = False
        log_msg = None
        with self.lock:
            st = self.asleep
            if not isinstance(st, dict) or st.get("date") != today:
                st = {
                    "date": today,
                    "asleep": False,
                    "asleep_at": None,
                    "reason": None,
                    "anchor_role": None,
                    "anchor": None,
                    "still_since": None,
                    "last_box_ts": None,
                    "moved_since": None,
                }
                self.asleep = st
                save = True
            awake_today = bool(self.awake and self.awake.get("date") == today and self.awake.get("awake"))
            if obs_box is not None:
                cx, cy = float(obs_box["cx_pct"]), float(obs_box["cy_pct"])
                body = self._body_size(obs_box)
                still_radius = max(2.0, 0.15 * body)
                nap_wake_dist = max(3.0, 0.25 * body)
                if st["asleep"]:
                    switched = bool(st.get("anchor_role") and st.get("anchor_role") != obs_role)
                    if not switched and st.get("anchor") is None:
                        st["anchor_role"] = obs_role
                        st["anchor"] = [cx, cy]
                    dist = 0.0 if switched else math.hypot(cx - float(st["anchor"][0]), cy - float(st["anchor"][1]))
                    if switched or dist > nap_wake_dist:
                        if st.get("moved_since") is None:
                            st["moved_since"] = now
                        elif now - float(st["moved_since"]) >= SLEEP_WAKE_SUSTAIN_S:
                            st["asleep"] = False
                            st["asleep_at"] = None
                            st["reason"] = None
                            st["anchor_role"] = obs_role
                            st["anchor"] = [cx, cy]
                            st["still_since"] = now
                            st["last_box_ts"] = now
                            st["moved_since"] = None
                            save = True
                            log_msg = (f"asleep: woke back up (switched to {obs_role})" if switched
                                       else f"asleep: woke back up ({obs_role}, moved {dist:.1f}% > {nap_wake_dist:.1f}%)")
                            self._convert_bedtime_to_nap_locked(today)
                    else:
                        st["moved_since"] = None
                        st["last_box_ts"] = now
                else:
                    can_track = (hour >= SLEEP_MIN_HOUR) or (awake_today and hour >= SLEEP_TRACK_HOUR)
                    if can_track:
                        if st.get("anchor") is None or st.get("still_since") is None or st.get("anchor_role") != obs_role:
                            st["anchor_role"] = obs_role
                            st["anchor"] = [cx, cy]
                            st["still_since"] = now
                            st["last_box_ts"] = now
                            save = True
                        else:
                            ax, ay = float(st["anchor"][0]), float(st["anchor"][1])
                            dist = math.hypot(cx - ax, cy - ay)
                            if dist <= still_radius:
                                st["last_box_ts"] = now
                                if hour >= SLEEP_MIN_HOUR and (now - float(st["still_since"])) >= SLEEP_CONFIRM_S:
                                    st["asleep"] = True
                                    st["asleep_at"] = float(st["still_since"])
                                    st["reason"] = f"still_in_{obs_role}_{int(SLEEP_CONFIRM_S // 60)}m"
                                    st["moved_since"] = None
                                    save = True
                                    log_msg = f"asleep: confirmed ({st['reason']})"
                                    self._remove_activity_kind_locked(today, "night")
                                    self._record_activity_locked(today, "Went to bed", "night", st["asleep_at"])
                            else:
                                st["anchor_role"] = obs_role
                                st["anchor"] = [cx, cy]
                                st["still_since"] = now
                                st["last_box_ts"] = now
                                save = True
            else:
                # Brief missed detection: tolerate up to SLEEP_MISS_TOLERANCE_S
                if not st["asleep"] and st.get("still_since") is not None:
                    last_ts = float(st.get("last_box_ts") or st["still_since"])
                    if now - last_ts > SLEEP_MISS_TOLERANCE_S:
                        st["anchor_role"] = None
                        st["anchor"] = None
                        st["still_since"] = None
                        st["last_box_ts"] = None
                        save = True
            snap = dict(st)
        if save:
            db.kv_set("asleep_state", snap)
        if log_msg:
            self.log(log_msg)
        self.mqtt.state("asleep", bool(snap["asleep"]))
        asleep_iso = datetime.fromtimestamp(snap["asleep_at"], timezone.utc).isoformat() if snap.get("asleep_at") else None
        self.mqtt.attributes("asleep", {"date": snap["date"], "asleep_at": asleep_iso, "reason": snap.get("reason")})

    def _push_thermal_spot(self, x_pct, y_pct, valid, now, box_pct=None):
        """Notify ESPHome's dynamic tracked spot or box (throttled keepalive while valid; immediate on transition)."""
        svc = (config.options().get("thermal_track_service") or "").strip()
        if not svc:
            return
        use_box = "track_box" in svc
        eff_valid = bool(valid and box_pct) if use_box else bool(valid)
        key = ((box_pct["x1_pct"], box_pct["y1_pct"], box_pct["x2_pct"], box_pct["y2_pct"]) if (use_box and box_pct)
               else (x_pct, y_pct))
        with self.lock:
            if eff_valid:
                moved = (self._thermal_pushed_xy is None or len(self._thermal_pushed_xy) != len(key) or
                         any(abs(a - b) >= 0.5 for a, b in zip(key, self._thermal_pushed_xy)))
                if self._thermal_valid and not moved and now - self._thermal_pushed_at < 15.0:
                    return
                self._thermal_valid = True
                self._thermal_pushed_at = now
                self._thermal_pushed_xy = key
            else:
                if not self._thermal_valid:
                    return
                self._thermal_valid = False
                self._thermal_pushed_at = now
                self._thermal_pushed_xy = None
        if use_box:
            if eff_valid and box_pct:
                payload = {"x1_pct": float(box_pct["x1_pct"]), "y1_pct": float(box_pct["y1_pct"]),
                           "x2_pct": float(box_pct["x2_pct"]), "y2_pct": float(box_pct["y2_pct"]), "valid": True}
            else:
                payload = {"x1_pct": 0.0, "y1_pct": 0.0, "x2_pct": 0.0, "y2_pct": 0.0, "valid": False}
        else:
            payload = {"x_pct": float(x_pct), "y_pct": float(y_pct), "valid": bool(valid)}
        threading.Thread(target=ha.call_service, args=(svc, payload), daemon=True).start()

    def _last_activity_ts_locked(self, today, text):
        st, _ = self._ensure_activity_today_locked(today)
        for e in reversed(st["events"]):
            if e.get("text") == text:
                return float(e["ts"])
        return 0.0

    def _update_yard_activities(self, now, y_hit):
        """Detect 'Patrolling the yard' (sustained multi-area yard travel) and
        'Going swimming' (sustained presence inside the configured soaking pool zone)."""
        today = datetime.fromtimestamp(now).astimezone().strftime("%Y-%m-%d")
        log_msgs = []
        with self.lock:
            if y_hit is None:
                if self._pool_since is not None and (now - self._pool_last_in) > POOL_MISS_GRACE_S:
                    self._pool_since = None
                return
            y_cam, y_st = y_hit
            ts = float(y_st["ts"])
            bp = y_st["box_pct"]
            # Foot point in % of frame (bottom-center of box, matching rules.foot)
            fx, fy = float(bp["cx_pct"]), float(bp["y2_pct"])
            # Box center in % of frame (used for pool check so walking behind the back rim doesn't trip swimming)
            bcx, bcy = float(bp["cx_pct"]), float(bp["cy_pct"])

            # 1. Went swimming (soaking pool zone dwell — manual pool_zone or auto-detected pool)
            pool = _parse_pool_zone((config.cameras().get(y_cam) or {}).get("pool_zone"))
            if pool is None and isinstance(self._pool_auto, dict) and self._pool_auto.get("ellipse"):
                pcx, pcy, prx, pry = self._pool_auto["ellipse"]
                pool = ("ellipse", [pcx, pcy, prx * POOL_ELLIPSE_INSET, pry * POOL_ELLIPSE_INSET])
            if pool and _point_in_pool(bcx, bcy, pool):
                self._pool_last_in = now
                if self._pool_since is None:
                    self._pool_since = ts
                elif (ts - self._pool_since) >= POOL_SUSTAIN_S:
                    if self._record_activity_locked(today, "Went swimming", "pool", ts):
                        swims = [float(t) for t in (db.kv_get("swim_history", []) or []) if now - float(t) <= 14 * 86400]
                        if not any(abs(ts - t) < 600.0 for t in swims):
                            swims.append(ts)
                            db.kv_set("swim_history", swims)
                        log_msgs.append(f"activity: Went swimming ({bcx:.1f}%, {bcy:.1f}%)")
            elif self._pool_since is not None and (now - self._pool_last_in) > POOL_MISS_GRACE_S:
                self._pool_since = None

            # 2. Patrolling the yard (speed-filtered 10-min heatmap grid trail)
            if ts > self._yard_last_ts:
                self._yard_last_ts = ts
                if not self._yard_trail:
                    self._yard_trail.append((ts, fx, fy))
                else:
                    pt, px, py = self._yard_trail[-1]
                    dt = max(1.0, ts - pt)
                    if dt > 60.0 or math.hypot(fx - px, fy - py) <= max(12.0, PATROL_MAX_SPEED_PCT * dt):
                        self._yard_trail.append((ts, fx, fy))
            cutoff = ts - PATROL_WINDOW_S
            while self._yard_trail and self._yard_trail[0][0] < cutoff:
                self._yard_trail.pop(0)
            if len(self._yard_trail) >= PATROL_MIN_POINTS:
                path = 0.0
                px, py = self._yard_trail[0][1], self._yard_trail[0][2]
                xs = [px]; ys = [py]
                cells = {(int(px // PATROL_CELL_PCT), int(py // PATROL_CELL_PCT))}
                for _, nx, ny in self._yard_trail[1:]:
                    xs.append(nx); ys.append(ny)
                    step = math.hypot(nx - px, ny - py)
                    if step >= PATROL_STEP_MIN_PCT:
                        path += step
                        px, py = nx, ny
                        cells.add((int(nx // PATROL_CELL_PCT), int(ny // PATROL_CELL_PCT)))
                span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
                if path >= PATROL_PATH_PCT and span >= PATROL_SPAN_PCT and len(cells) >= PATROL_MIN_CELLS:
                    if self._record_activity_locked(today, "Patrolling the yard", "patrol", ts):
                        log_msgs.append(f"activity: Patrolling the yard (path={path:.0f}%, span={span:.0f}%, cells={len(cells)})")
        for m in log_msgs:
            self.log(m)

    def _ensure_activity_today_locked(self, today):
        """Ensure self.activity is initialized for `today`; seed already-known wake/bedtime
        for today on first init, but never fabricate a startup/boot event."""
        st = self.activity
        if isinstance(st, dict) and st.get("date") == today and isinstance(st.get("events"), list):
            migrated = False
            cleaned = []
            for e in sorted(st["events"], key=lambda x: float(x.get("ts", 0))):
                if e.get("text") == "Went for a walk":
                    e["text"] = "Went outside"
                    migrated = True
                if e.get("text") == "Going swimming":
                    e["text"] = "Went swimming"
                    migrated = True
                if e.get("text") == "Patrolling the yard" and e.get("kind") != "patrol":
                    e["kind"] = "patrol"
                    migrated = True
                if "display" not in e:
                    e["display"] = True
                    migrated = True
                # Collapse any consecutive duplicate events of the same visibility
                disp = bool(e.get("display", True))
                prev_same = next((p for p in reversed(cleaned) if bool(p.get("display", True)) == disp), None)
                if prev_same and prev_same.get("text") == e.get("text"):
                    migrated = True
                    continue
                cleaned.append(e)
            if isinstance(self.awake, dict) and self.awake.get("date") == today and self.awake.get("awake") and self.awake.get("woke_at"):
                if not any(e.get("text") == "Woke up" for e in cleaned):
                    cleaned.insert(0, {"text": "Woke up", "kind": "day", "ts": float(self.awake["woke_at"]), "display": True})
                    cleaned.sort(key=lambda x: float(x.get("ts", 0)))
                    migrated = True
            if isinstance(self.location, dict) and self.location.get("place") in ("out", "outside") and self.location.get("since"):
                loc_since = float(self.location["since"])
                if datetime.fromtimestamp(loc_since).astimezone().strftime("%Y-%m-%d") == today:
                    if not any(e.get("text") == "Went outside" for e in cleaned):
                        cleaned.append({"text": "Went outside", "kind": "yard", "ts": loc_since, "display": True})
                        cleaned.sort(key=lambda x: float(x.get("ts", 0)))
                        migrated = True
            if migrated:
                st["events"] = cleaned
            return st, migrated
        events = []
        if isinstance(self.awake, dict) and self.awake.get("date") == today and self.awake.get("awake") and self.awake.get("woke_at"):
            events.append({"text": "Woke up", "kind": "day", "ts": float(self.awake["woke_at"]), "display": True})
        if isinstance(self.asleep, dict) and self.asleep.get("date") == today and self.asleep.get("asleep") and self.asleep.get("asleep_at"):
            events.append({"text": "Went to bed", "kind": "night", "ts": float(self.asleep["asleep_at"]), "display": True})
        events.sort(key=lambda e: e["ts"])
        st = {"date": today, "events": events}
        self.activity = st
        return st, True

    def _record_activity_locked(self, today, text, kind, ts, display=True):
        """Called with self.lock held. Appends a real activity event; never duplicates
        an existing timestamp or an adjacent event of the same visibility."""
        st, _ = self._ensure_activity_today_locked(today)
        evs = st["events"]
        disp = bool(display)
        ts_f = float(ts)
        # Reject exact/near-identical duplicate already in the log (even if sorted earlier)
        if any(e.get("text") == text and abs(float(e.get("ts", 0)) - ts_f) < 60.0 for e in evs):
            return False
        same_vis = [e for e in evs if bool(e.get("display", True)) == disp]
        # Check chronological neighbor before and after ts_f
        before = [e for e in same_vis if float(e.get("ts", 0)) <= ts_f]
        after = [e for e in same_vis if float(e.get("ts", 0)) > ts_f]
        if before and before[-1].get("text") == text:
            return False
        if after and after[0].get("text") == text:
            return False
        evs.append({"text": text, "kind": kind, "ts": ts_f, "display": disp})
        evs.sort(key=lambda e: float(e.get("ts", 0)))
        if len(evs) > 24:
            del evs[:-24]
        if disp:
            # Start a fresh movement window after any recorded event so old pre-event
            # points can't immediately re-trigger 'Patrolling the yard'.
            self._yard_trail.clear()
        db.kv_set("activity_log", st)
        return True

    def _convert_bedtime_to_nap_locked(self, today):
        """Called with self.lock held. Turns an earlier 'Went to bed' into 'Took a nap'
        when he wakes back up later in the afternoon."""
        st, _ = self._ensure_activity_today_locked(today)
        changed = False
        for e in st["events"]:
            if e.get("kind") == "night":
                e["text"] = "Took a nap"
                e["kind"] = "nap"
                changed = True
        if changed:
            # Collapse any adjacent duplicates exposed by renaming bedtime -> nap
            deduped = []
            for e in st["events"]:
                disp = bool(e.get("display", True))
                prev_same = next((p for p in reversed(deduped) if bool(p.get("display", True)) == disp), None)
                if prev_same and prev_same.get("text") == e.get("text"):
                    continue
                deduped.append(e)
            st["events"] = deduped
            db.kv_set("activity_log", st)

    def _remove_activity_kind_locked(self, today, kind):
        """Called with self.lock held. Removes all events of `kind` for today (e.g. nap reversal)."""
        st, _ = self._ensure_activity_today_locked(today)
        before = len(st["events"])
        st["events"] = [e for e in st["events"] if e.get("kind") != kind]
        if len(st["events"]) != before:
            db.kv_set("activity_log", st)

    def set_activity_events(self, events):
        """Replace today's persisted activity_log events and republish immediately."""
        now = time.time()
        today = datetime.fromtimestamp(now).astimezone().strftime("%Y-%m-%d")
        norm = []
        for e in events or []:
            ts_val = e["ts"]
            if isinstance(ts_val, str):
                ts_val = datetime.fromisoformat(ts_val).timestamp()
            norm.append({
                "text": str(e["text"]),
                "kind": str(e.get("kind", "info")),
                "ts": float(ts_val),
                "display": bool(e.get("display", True)),
            })
        norm.sort(key=lambda x: x["ts"])
        with self.lock:
            self.activity = {"date": today, "events": norm[-24:]}
            snap = dict(self.activity)
        db.kv_set("activity_log", snap)
        # Keep today's swim_history entries in sync when events are edited/cleaned manually
        prev_swims = [float(t) for t in (db.kv_get("swim_history", []) or []) if now - float(t) <= 14 * 86400]
        kept_swims = [t for t in prev_swims if datetime.fromtimestamp(t).astimezone().strftime("%Y-%m-%d") != today]
        today_swims = [e["ts"] for e in norm if e.get("kind") == "pool"]
        new_swims = sorted(kept_swims + today_swims)
        if new_swims != sorted(prev_swims):
            db.kv_set("swim_history", new_swims)
            threading.Thread(target=self._refresh_stats, daemon=True).start()
        self._publish_activity(now)
        return snap

    def _publish_activity(self, now):
        today = datetime.fromtimestamp(now).astimezone().strftime("%Y-%m-%d")
        with self.lock:
            st, changed = self._ensure_activity_today_locked(today)
            events = list(st["events"])
            loc_place = self.location["place"] if self.location else None
            awake_today = bool(self.awake and self.awake.get("date") == today and self.awake.get("awake"))
            asleep_today = bool(self.asleep and self.asleep.get("date") == today and self.asleep.get("asleep"))
            snap = {"date": st["date"], "events": events}
        if changed:
            db.kv_set("activity_log", snap)
        if asleep_today or not awake_today:
            status = "Sleeping outside" if loc_place in ("out", "outside") else "Sleeping inside"
        elif loc_place in ("out", "outside"):
            status = "Out in the yard"
        else:
            status = "Hanging out inside"
        shown = [e for e in events if e.get("display", True)]
        self.mqtt.state("activity", shown[-1]["text"] if shown else status)
        self.mqtt.attributes("activity", {
            "date": today,
            "status": status,
            "events": [
                {
                    "text": e["text"],
                    "kind": e["kind"],
                    "ts": datetime.fromtimestamp(float(e["ts"]), timezone.utc).isoformat(),
                    "display": bool(e.get("display", True)),
                }
                for e in events
            ],
        })

    def set_location(self, place, why, ts=None):
        """Called with self.lock held."""
        was = self.location["place"] if self.location else None
        now = float(ts) if ts is not None else time.time()
        self.location = {"place": place, "since": now}
        db.kv_set("location", self.location)
        self.log(f"location: {LOCATION_TEXT.get(was, 'none')} -> {LOCATION_TEXT[place]}{why}")
        if was is not None:
            today = datetime.fromtimestamp(now).astimezone().strftime("%Y-%m-%d")
            if was == "house" and place in ("out", "outside"):
                self._record_activity_locked(today, "Went outside", "yard", now)
            elif was in ("out", "outside") and place == "house":
                self._record_activity_locked(today, "Came back inside", "house", now)

    def clear_outside_walls(self):
        """The Clear outside the walls button: back to what the house camera says now."""
        with self.lock:
            if not self.location or self.location["place"] != "outside":
                return
            st = [s for c, s in self.cams.items() if rules.role(c) == "house" and s["ts"] and time.time() - s["ts"] < STALE_S]
            self.set_location("house" if any(s["seen"] for s in st) else "out", " (outside the walls cleared by hand)")
        self.publish()

    def _refresh_stats(self):
        try:
            now = time.time()
            slides = stats.build_slides(now)
            self.mqtt.state("stats", f"{len(slides)} slides")
            self.mqtt.attributes("stats", {
                "updated_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                "slides": slides,
            })
            self.log(f"stats: published {len(slides)} slides")
        except Exception as e:
            self.log(f"stats: refresh failed: {e}")

    def _scan_pool(self):
        """Periodically locate the soaking pool using the trained `pool` YOLO model."""
        import urllib.request
        from PIL import Image
        cams = config.cameras()
        pool_cams = [(k, v) for k, v in cams.items() if v.get("role") == "pool"]
        if not pool_cams:
            return
        o = config.options()
        go2rtc = (o.get("go2rtc_url") or "http://ccab4aaf-frigate-fa:1984").rstrip("/")
        frigate = (o.get("frigate_url") or "http://ccab4aaf-frigate-fa:5000").rstrip("/")
        for pool_cam, pcfg in pool_cams:
            src_cam = (pcfg.get("source_camera") or "").strip() or next((k for k, v in cams.items() if v.get("role") == "yard"), "")
            if not src_cam:
                continue
            if _parse_pool_zone((cams.get(src_cam) or {}).get("pool_zone")) is not None:
                continue  # manual override configured on source yard camera
            src_m = db.kv_get(f"model:{src_cam}") or {}
            if "pool" in (src_m.get("classes") or []):
                continue  # active multi-class yard model already locates the pool live every 5 s
            m = db.kv_get(f"model:{pool_cam}")
            if not m or not os.path.exists(model_files(m["run"])["xml"]):
                with self.lock:
                    had = self._pool_auto is not None
                    self._pool_auto = None
                if had:
                    db.kv_set("pool_auto", None)
                    self.log(f"pool: cleared cached pool zone (no trained {pool_cam} model active)")
                continue
            try:
                jpg = b""
                for url in (f"{go2rtc}/api/frame.jpeg?src={src_cam}", f"{frigate}/api/{src_cam}/latest.jpg"):
                    try:
                        with urllib.request.urlopen(url, timeout=12) as r:
                            jpg = r.read()
                        if len(jpg) >= 10_000 and jpg.startswith(b"\xff\xd8"):
                            break
                    except Exception:
                        jpg = b""
                if not (len(jpg) >= 10_000 and jpg.startswith(b"\xff\xd8")):
                    continue
                with Image.open(io.BytesIO(jpg)) as im:
                    im = im.convert("RGB")
                    w, h = im.size
                    imgsz = int(m.get("imgsz") or pcfg.get("imgsz", 640))
                    lb = D.Letterbox(imgsz, w, h)
                    rgb = np.asarray(im.resize((lb.sw, lb.sh), Image.BILINEAR))
                if not self._pool_det or self._pool_det[0] != m["run"]:
                    self._pool_det = (m["run"], D.OpenVinoDetector(model_files(m["run"])["xml"], "CPU", "rgb", cache_dir=config.OV_CACHE))
                t0 = time.time()
                dets = D.decode(self._pool_det[1](lb.pad_rgb(rgb)), lb)
                ms = (time.time() - t0) * 1000.0
                poly = rules.effective_outline(src_cam)
                hit = None
                for d in dets:
                    sc, bx = d[0], d[1]
                    if sc < rules.MODEL_YES:
                        break
                    cxn = (bx[0] + bx[2]) * 0.5 / max(1, w)
                    cyn = (bx[1] + bx[3]) * 0.5 / max(1, h)
                    if poly and not rules.inside((cxn, cyn), poly):
                        continue
                    hit = (sc, bx)
                    break
                now = time.time()
                with self.lock:
                    st = self.cam(pool_cam)
                    st.update(source="local (10m)", device="this add-on, CPU", ts=now, ms=round(ms, 1),
                              seen=bool(hit), place="pool" if hit else None,
                              score=round(hit[0], 4) if hit else None, run=m["run"])
                    if hit:
                        sc, bx = hit
                        ell = [
                            round((bx[0] + bx[2]) * 50.0 / w, 2),
                            round((bx[1] + bx[3]) * 50.0 / h, 2),
                            round((bx[2] - bx[0]) * 50.0 / w, 2),
                            round((bx[3] - bx[1]) * 50.0 / h, 2),
                        ]
                        prev = (self._pool_auto or {}).get("ellipse")
                        prev_run = (self._pool_auto or {}).get("run")
                        self._pool_auto = {"cam": src_cam, "pool_cam": pool_cam, "run": m["run"],
                                           "score": round(sc, 3), "ellipse": ell, "ts": now}
                        snap = dict(self._pool_auto)
                    else:
                        snap = None
                if snap:
                    db.kv_set("pool_auto", snap)
                    if prev_run != m["run"] or not prev or any(abs(a - b) >= 1.5 for a, b in zip(prev, snap["ellipse"])):
                        self.log(f"pool: model run {m['run']} located {src_cam} pool at {snap['ellipse']} ({snap['score']:.2f})")
            except Exception as e:
                self.log(f"pool: scan {pool_cam}: {e}")

    def _scan_align(self):
        try:
            for cam, cc in config.cameras().items():
                if cc.get("role") == "yard" and self.aligner.due(cam):
                    self.aligner.check_cam(cam)
            self.publish()
        except Exception as e:
            self.log(f"align: {e}")
        finally:
            self._align_running = False

    def _loop(self):
        """Every 2 s: hand each camera to the server or to this add-on."""
        while True:
            try:
                self.tick()
            except Exception as e:
                self.log(f"detection: {e}")
            time.sleep(2)

    def tick(self):
        now = time.time()
        cams = config.cameras()
        pool_runs = tuple((k, (db.kv_get(f"model:{k}") or {}).get("run")) for k, v in cams.items() if v.get("role") == "pool")
        if pool_runs != self._pool_model_run:
            self._pool_model_run = pool_runs
            self._pool_scan_at = 0.0
        if now - self._pool_scan_at >= 600.0:
            self._pool_scan_at = now
            threading.Thread(target=self._scan_pool, daemon=True).start()
        if now - self._stats_scan_at >= 900.0:
            self._stats_scan_at = now
            threading.Thread(target=self._refresh_stats, daemon=True).start()
        if not self._align_running and any(cc.get("role") == "yard" and self.aligner.due(k, now) for k, cc in cams.items()):
            self._align_running = True
            threading.Thread(target=self._scan_align, daemon=True).start()
        for cam, cc in cams.items():
            if cc.get("role") == "pool":
                continue
            st = self.cam(cam)
            m = db.kv_get(f"model:{cam}")
            server_ok = now - st["server_ts"] < server_fresh_s()
            loop = self.local.get(cam)
            want_local = bool(m) and not server_ok and os.path.exists(model_files(m["run"])["xml"])
            if loop and (not want_local or loop.run_id != m["run"] or not loop.is_alive()):
                loop.stop(); self.local.pop(cam, None); loop = None
                if want_local and not server_ok:
                    pass
            if want_local and loop is None:
                if st["source"] and st["source"] != "local":
                    self.log(f"detection {cam}: no results from the server for {server_fresh_s()} s; detecting here")
                l = LocalLoop(self, cam, m["run"]); l.start(); self.local[cam] = l
        self.publish()

    def status(self):
        now = time.time(); out = {}
        for cam, cc in config.cameras().items():
            st = dict(self.cam(cam))
            loop = self.local.get(cam)
            st["local_running"] = bool(loop and loop.is_alive())
            st["local_error"] = loop.error if loop else None
            stale = 900.0 if cc.get("role") == "pool" else STALE_S
            st["fresh"] = st["ts"] is not None and now - st["ts"] < stale
            st["model"] = db.kv_get(f"model:{cam}")
            out[cam] = st
        return {"cameras": out, "last_seen": self.last_seen, "location": self.location, "pool": self._pool_auto,
                "alignment": self.aligner.summary()}
