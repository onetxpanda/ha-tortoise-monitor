"""Detector pass: the detector in use, run over the collected frames it hasn't
seen, here in the add-on (OpenVINO on the Intel GPU, else the CPU). Its
results show on the review page next to the first pass's, and frames where
the two disagree go to Review."""
import json, os, threading, time

from . import config, db
from . import paths_worker  # noqa: F401
import tmdetect as D

state = {"running": False, "last_end": None, "done": 0, "waiting": {}, "error": None, "device": None}
_stop = threading.Event()


def waiting(c=None):
    c = c or db.connect(); out = {}
    for cam in config.cameras():
        m = db.kv_get(f"model:{cam}", None, c)
        if m:
            out[cam] = c.execute("SELECT COUNT(*) FROM frames f WHERE f.camera=? AND f.deleted IS NULL AND f.source != 'event_snapshot' AND NOT EXISTS"
                                 " (SELECT 1 FROM preds p WHERE p.file=f.file AND p.run=?)", (cam, m["run"])).fetchone()[0]
    return out


def write(c, rows):
    if rows:
        c.executemany("INSERT OR REPLACE INTO preds VALUES (?,?,?,?)", rows); c.commit()
        state["done"] += len(rows)


def run_once(log=print, budget_s=600):
    """Work through unchecked frames, newest first, for up to budget_s."""
    import openvino as ov
    from .detection import model_files
    state.update(running=True, error=None)
    t_end = time.time() + budget_s; n0 = state["done"]
    try:
        dev = "GPU" if "GPU" in ov.Core().available_devices else "CPU"
        state["device"] = "Intel GPU" if dev == "GPU" else "CPU"
        c = db.connect()
        for cam in config.cameras():
            m = db.kv_get(f"model:{cam}", None, c)
            if not m or not os.path.exists(model_files(m["run"])["xml"]):
                continue
            det = D.OpenVinoDetector(model_files(m["run"])["xml"], dev, "rgb", cache_dir=config.OV_CACHE)
            rows = c.execute("SELECT f.file, f.w, f.h FROM frames f WHERE f.camera=? AND f.deleted IS NULL AND f.source != 'event_snapshot' AND NOT EXISTS"
                             " (SELECT 1 FROM preds p WHERE p.file=f.file AND p.run=?) ORDER BY f.ts DESC LIMIT 2000", (cam, m["run"])).fetchall()
            imgsz = int(m.get("imgsz") or config.cameras()[cam].get("imgsz", 960))
            # Results are written 50 at a time in one short write. A write left open
            # while frames are checked holds the database lock for the whole block,
            # and live detections wait behind it (the server gives up after 10 s).
            done = []
            try:
                for r in rows:
                    if time.time() > t_end or _stop.is_set():
                        return
                    w, h = r["w"] or 2688, r["h"] or 1512
                    lb = D.Letterbox(imgsz, w, h)
                    try:
                        rgb, _ = D.load_rgb(os.path.join(config.FRAMES, r["file"]), lb.sw, lb.sh)
                    except OSError:
                        continue
                    dets = D.decode(det(lb.pad_rgb(rgb)), lb)
                    done.append((r["file"], m["run"], json.dumps(dets), time.time()))
                    if len(done) == 50:
                        write(c, done); done = []
            finally:
                write(c, done)
    except Exception as e:
        state["error"] = str(e); log(f"detector pass: {e}")
    finally:
        state.update(running=False, last_end=time.time(), waiting=waiting())
        log(f"checked {state['done'] - n0} frames on the {state.get('device') or '?'}; not yet checked: "
            + (", ".join(f"{k} {v}" for k, v in state["waiting"].items()) or "nothing"))


_prelabel_lock = threading.Lock()


def prelabel_pool(cam="yard_camera", log=print):
    """Migrate human-reviewed `yard_pool` boxes into `annotations(file, 'pool')` on `cam`,
    then run the active pool YOLO model across all remaining human-reviewed full-res frames
    of `cam`. Confident hits (>= MODEL_YES inside pen) are saved as `prelabel`; uncertain or
    missed frames are left unannotated (with any >= 0.25 candidate saved in `preds`) so only
    those few frames need human pool verification."""
    import openvino as ov
    from . import rules
    from .detection import model_files
    if not _prelabel_lock.acquire(blocking=False):
        raise ValueError("pool pre-labeling is already running")
    try:
        c = db.connect()
        cams = config.cameras()
        if cam not in cams:
            raise ValueError(f"unknown camera {cam}")

        # 1. Migrate existing human-reviewed `role == 'pool'` frames onto matching full-res `cam` frames
        migrated = 0
        src_by_ts = {}
        for r in c.execute("SELECT file, ts FROM frames WHERE camera=? AND deleted IS NULL AND source != 'event_snapshot'", (cam,)):
            src_by_ts[int(r["ts"])] = r["file"]
        pool_cams = [k for k, v in cams.items() if v.get("role") == "pool"]
        for pcam in pool_cams:
            for r in c.execute(
                "SELECT f.ts, rev.verdict, rev.box, rev.at FROM reviews rev "
                "JOIN frames f ON f.file = rev.file WHERE f.camera=? AND f.deleted IS NULL AND rev.verdict IN ('tortoise', 'none')",
                (pcam,),
            ):
                target = src_by_ts.get(int(r["ts"]))
                if not target:
                    continue
                box_val = r["box"] if r["verdict"] == "tortoise" else None
                cur = c.execute(
                    "INSERT OR IGNORE INTO annotations(file, cls, box, source, at) VALUES (?,?,?,?,?)",
                    (target, "pool", box_val, "you", float(r["at"])),
                )
                if cur.rowcount:
                    migrated += 1
        c.commit()

        # 2. Pick the pool YOLO model: active yard_pool model, or multi-class yard model if it already has pool
        pool_mdl = None
        pool_cls_id = 0
        for pcam in pool_cams:
            m = db.kv_get(f"model:{pcam}", None, c)
            if m and os.path.exists(model_files(m["run"])["xml"]):
                pool_mdl = m
                pool_cls_id = 0
                break
        if pool_mdl is None:
            ym = db.kv_get(f"model:{cam}", None, c)
            if ym and "pool" in (ym.get("classes") or []) and os.path.exists(model_files(ym["run"])["xml"]):
                pool_mdl = ym
                pool_cls_id = (ym.get("classes") or []).index("pool")
        if pool_mdl is None:
            raise ValueError("no trained pool model is active yet")

        dev = "GPU" if "GPU" in ov.Core().available_devices else "CPU"
        det = D.OpenVinoDetector(model_files(pool_mdl["run"])["xml"], dev, "rgb", cache_dir=config.OV_CACHE)
        imgsz = int(pool_mdl.get("imgsz") or 640)
        poly = rules.outline(cam, c) if rules.outlined(cam) else None

        # 3. Run over every human-reviewed full-res frame of `cam` without a human ('you') pool annotation
        rows = c.execute(
            "SELECT f.file, f.w, f.h FROM frames f JOIN reviews rev ON rev.file = f.file "
            "WHERE f.camera=? AND f.deleted IS NULL AND f.source != 'event_snapshot' "
            "AND rev.verdict IN ('tortoise', 'none') ORDER BY f.ts DESC",
            (cam,),
        ).fetchall()
        existing = {r["file"]: r["source"] for r in c.execute("SELECT file, source FROM annotations WHERE cls='pool'")}
        prelabeled = needs_review = already_human = 0
        now = time.time()
        ann_batch = []
        pred_batch = []
        for r in rows:
            f = r["file"]
            if existing.get(f) == "you":
                already_human += 1
                continue
            w, h = r["w"] or 2688, r["h"] or 1512
            lb = D.Letterbox(imgsz, w, h)
            try:
                rgb, _ = D.load_rgb(os.path.join(config.FRAMES, f), lb.sw, lb.sh)
            except OSError:
                continue
            dets = D.decode(det(lb.pad_rgb(rgb)), lb)
            cdets = [d for d in dets if (d[2] if len(d) > 2 else 0) == pool_cls_id]
            hit = None
            weak = None
            for d in cdets:
                sc, bx = d[0], d[1]
                cxn = (bx[0] + bx[2]) * 0.5 / max(1, w)
                cyn = (bx[1] + bx[3]) * 0.5 / max(1, h)
                if poly and not rules.inside((cxn, cyn), poly):
                    continue
                if sc >= rules.MODEL_YES and hit is None:
                    hit = (sc, bx)
                if sc >= rules.MODEL_SHOW and weak is None:
                    weak = (sc, bx)
            if hit:
                bx = [round(v) for v in hit[1]]
                ann_batch.append((f, "pool", json.dumps(bx), "prelabel", now))
                prelabeled += 1
            else:
                needs_review += 1
                # Remove any stale prelabel if score dropped, keep weak candidate in preds for review UI
                c.execute("DELETE FROM annotations WHERE file=? AND cls='pool' AND source='prelabel'", (f,))
                if weak:
                    pred_batch.append((f, pool_mdl["run"], json.dumps([[weak[0], weak[1], 1]]), now))
            if len(ann_batch) >= 50:
                c.executemany("INSERT OR REPLACE INTO annotations VALUES (?,?,?,?,?)", ann_batch)
                ann_batch = []
                c.commit()
        if ann_batch:
            c.executemany("INSERT OR REPLACE INTO annotations VALUES (?,?,?,?,?)", ann_batch)
        if pred_batch:
            c.executemany("INSERT OR REPLACE INTO preds VALUES (?,?,?,?)", pred_batch)
        c.commit()
        out = {"cam": cam, "run": pool_mdl["run"], "device": dev, "total": len(rows),
               "migrated": migrated, "already_human": already_human, "prelabeled": prelabeled, "needs_review": needs_review}
        log(f"pool prelabel ({cam}, run {pool_mdl['run']} on {dev}): {prelabeled} prelabeled, {already_human} human ({migrated} migrated), {needs_review} need review")
        return out
    finally:
        _prelabel_lock.release()
