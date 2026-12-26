"""What goes into training, what goes to Review, and what a detection means
against the pen outline.

Training frames come from the safety checks: every 2 minutes the location
automation asks the local LLM whether he is in his house (house camera) and,
when he isn't, whether he is outside the pen walls (yard camera). The frame
collected at each check's moment, with the first pass's (and the detector's)
boxes on it, is labelled by that answer:

  house camera   in his house + a box on him         -> him, with that box
                 out of his house + no clear box     -> not him
  yard camera    in his house + no clear tortoise    -> not him (look-alikes
                                                        such as the globe become
                                                        hard negatives)
                 out of his house + a clear box      -> him, with that box
                 out of his house + no box           -> not used (he may be
                                                        hidden)
  either         the answer and the boxes disagree,  -> Review
                 or "outside the pen walls"

Frigate's events (people, cats, dogs, deer ... on either camera; not the house
camera's "cat", which is him) are labelled by where the detector in use saw
him at that moment: on the yard camera while he was in his house, or on the
house camera while it didn't see him, the frame is "not him" unless something
in it strongly looks like him (then Review); with no record of where he was,
anything that looks like him goes to Review.

A frame only joins the training set if it teaches the detector in use
something: a frame with him that it misses or is less than SURE of, or a
frame without him where it puts a box on something. Frames of the run in use
stay in the set, so the next model can't forget what this one learned; frames
it already gets right are left out. Everything new that goes into a run is
made diverse first: frames with him, at most one per hour for each part of the
picture he is in, and none where he hasn't moved within 2 hours; frames
without him, an empty scene once per 20 minutes and each look-alike once per
hour.

Each camera has test days that no run trains on, so every run and the
detector in use are scored on the same frames (see choose_test_days()). Only
full frames are test frames -- what live detection sees -- never Frigate's
low-resolution event snapshots. The days are fixed when the next run is
approved."""
import bisect, collections, hashlib, json, math, threading, time
from datetime import datetime

from . import config, db, ha

POS, NEG, CAND = 0.40, 0.15, 0.10           # first-pass score: clearly him / clearly not / worth drawing
MODEL_YES, MODEL_SHOW = 0.65, 0.25          # detector in use: found / worth drawing
SURE = 0.75                                 # detector in use: a frame with him it scores this or more teaches it nothing
EVENT_NEAR = 60                             # a detector sighting within this many seconds says where he was at an event
CHECK_NEAR = 40                             # a collected frame within this many seconds of a check is that check's frame
SNAP_NEAR = 120                             # for Frigate's event snapshots
SAME_IOU, SAME_SECS = 0.8, 7200             # him in the same spot within 2 hours: not a new frame
GRID = (4, 3)                               # parts of the picture, for "one per hour for each part"
COV_GRID = (5, 4)                           # coverage grid (cols x rows) for diversity & stratified splits
REVIEW_MAX_AGE_DAYS = 14                    # auto-queued review frames must be recent (manual flags always show)
COV_TARGET_POS = 5                          # target human-reviewed positives per (5x4 cell x lighting) bucket
COV_TARGET_NEG = 30                         # target human-reviewed negatives per (cam x lighting) bucket
TEST_MIN, TEST_MAX = 0.20, 0.40             # legacy test-day bounds
TEST_SHARE = 0.17                           # stratified per-frame test holdout (~17%)
NIGHT_SUN = -6.0                            # sun below this many degrees: night


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def local(ts):
    return datetime.fromtimestamp(ts).astimezone()


def role(cam):
    return config.cameras().get(cam, {}).get("role", "yard")


def classes(cam):
    """Ordered object classes for a camera (class 0 is always the primary target)."""
    r = role(cam)
    if r == "yard":
        return ["tortoise", "pool"]
    if r == "pool":
        return ["pool"]
    return ["tortoise"]


def outlined(cam):
    return role(cam) == "yard"     # only the yard has an outline: the pen walls


def wanted(camera, source, ts):
    """Frames worth collecting: all except yard frames at night (19:00-06:00),
    of which one per 5 minutes."""
    if source != "continuous" or role(camera) != "yard":
        return True
    h = local(ts).hour
    return 6 <= h < 19 or int(ts) % 300 < 30


def inside(pt, poly):
    x, y = pt; n = len(poly); hit = False
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit


def foot(box, size):
    """Where his feet are, as fractions of the frame: the bottom centre of his box."""
    return ((box[0] + box[2]) / 2 / size[0], box[3] / size[1])


def outline(cam, c=None):
    o = db.kv_get(f"outline:{cam}", None, c)
    return o["poly"] if o and len(o.get("poly") or []) >= 3 else None


def effective_outline(cam, c=None):
    """Auto-aligned pen polygon for live detection (or None if alignment is lost)."""
    from . import align
    return align.effective_poly(cam, c)


def place(cam, box, size, poly):
    r = role(cam)
    if r == "house":
        return "house"
    if r == "thermal":
        return "thermal"
    if r == "pool":
        return "pool"
    if not poly:
        return "yard"
    return "pen" if inside(foot(box, size), poly) else "outside"


PLACE_TEXT = {"house": "in his house", "pen": "inside the pen walls", "outside": "outside the pen walls",
              "yard": "in the yard", "thermal": "in his house (thermal)", "pool": "soaking pool"}


# ---------------- frames, with their boxes and their safety check ----------------
class Frames:
    """Everything known about each frame with first-pass boxes. Reloaded when
    the tables change, checked at most every 30 s (in the background once warm
    so UI clicks never stall on a cache rebuild)."""

    def __init__(self):
        self.lock = threading.Lock(); self.sig = None; self.checked = 0
        self._refreshing = False
        self.frames = {}; self.index = {}

    def refresh(self, force=False):
        now = time.time()
        if not force and self.sig is not None:
            if now - self.checked < 30:
                return
            if not self._refreshing:
                self._refreshing = True
                threading.Thread(target=self._run_refresh, daemon=True).start()
            return
        self._run_refresh(force=force)

    def _run_refresh(self, force=False):
        try:
            with self.lock:
                if not force and self.sig is not None and time.time() - self.checked < 30:
                    return
                self.checked = time.time()
                c = db.connect()
                sig = tuple(tuple(r) for r in c.execute(
                    "SELECT (SELECT COUNT(*) FROM frames WHERE deleted IS NULL), (SELECT MAX(added) FROM frames),"
                    " (SELECT COUNT(*) FROM owl), (SELECT MAX(at) FROM owl), (SELECT COUNT(*) FROM preds), (SELECT MAX(at) FROM preds),"
                    " (SELECT COUNT(*) FROM checks), (SELECT group_concat(value) FROM kv WHERE key LIKE 'model:%')"))
                if sig != self.sig:
                    frames, index = build(c)
                    self.frames, self.index = frames, index
                    self.sig = sig
        finally:
            self._refreshing = False


def load_checks(c):
    rows = c.execute("SELECT ts, house_in, outside FROM checks ORDER BY ts").fetchall()
    return [r["ts"] for r in rows], [{"ts": r["ts"], "house_in": bool(r["house_in"]), "outside": bool(r["outside"])} for r in rows]


def nearest_check(tss, chk, ts, near):
    i = bisect.bisect_left(tss, ts)
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(tss) and abs(tss[j] - ts) <= near and (best is None or abs(tss[j] - ts) < abs(best["ts"] - ts)):
            best = chk[j]
    return best


def check_frames(c, idx=None):
    """The collected frame nearest each check, per camera (within CHECK_NEAR)."""
    tss, chk = load_checks(c)
    idx = idx if idx is not None else {r["file"]: dict(r) for r in c.execute("SELECT file, camera, ts, source FROM frames WHERE deleted IS NULL")}
    by_cam = {}
    for f, r in idx.items():
        if r["source"] == "continuous":
            by_cam.setdefault(r["camera"], []).append((r["ts"], f))
    out = set()
    for cam, seq in by_cam.items():
        seq.sort(); ts = [t for t, _ in seq]
        for t in tss:
            i = bisect.bisect_left(ts, t); best = None
            for j in (i - 1, i):
                if 0 <= j < len(ts) and abs(ts[j] - t) <= CHECK_NEAR and (best is None or abs(ts[j] - t) < abs(ts[best] - t)):
                    best = j
            if best is not None:
                out.add(seq[best][1])
    return out


def build(c):
    idx = {r["file"]: dict(r) for r in c.execute("SELECT * FROM frames WHERE deleted IS NULL")}
    owl = {}
    for r in c.execute("SELECT file, dets FROM owl"):
        o = owl.setdefault(r["file"], [])
        o += [[d[1], d[2]] for d in json.loads(r["dets"]) if d[0] in ("tortoise", "turtle") and d[1] >= CAND]
    use = {k[6:]: v for k, v in ((r["key"], json.loads(r["value"])) for r in c.execute("SELECT key, value FROM kv WHERE key LIKE 'model:%'"))}
    pred = {}
    for cam, m in use.items():
        for r in c.execute("SELECT p.file, p.dets FROM preds p JOIN frames f ON f.file = p.file WHERE p.run=? AND f.camera=?", (m["run"], cam)):
            pred[r["file"]] = json.loads(r["dets"])
    tss, chk = load_checks(c)
    at_check = check_frames(c, idx)
    cams = config.cameras()
    houses = [k for k in cams if cams[k].get("role", "yard") == "house"]
    yards = [k for k in cams if cams[k].get("role", "yard") == "yard"]
    thermals = {k for k in cams if cams[k].get("role") == "thermal"}
    pools = {k for k in cams if cams[k].get("role") == "pool"}

    house_det = [r[0] for r in c.execute(f"SELECT ts FROM detections WHERE camera IN ({','.join('?' * len(houses))}) ORDER BY ts", houses)] if houses else []
    yard_det = [r[0] for r in c.execute(f"SELECT ts FROM detections WHERE camera IN ({','.join('?' * len(yards))}) ORDER BY ts", yards)] if yards else []
    house_hrs = {r[0] for r in c.execute(f"SELECT DISTINCT hour FROM cycles WHERE camera IN ({','.join('?' * len(houses))}) AND n > 0", houses)} if houses else set()

    def seen(seq, ts):
        if not seq:
            return False
        i = bisect.bisect_left(seq, ts)
        return (i < len(seq) and seq[i] - ts <= EVENT_NEAR) or (i > 0 and ts - seq[i - 1] <= EVENT_NEAR)

    def answered_house(ts):
        return (ts - ts % 3600) in house_hrs
    frames = {}
    all_files = list(owl.keys()) + [f for f, r in idx.items() if (f in pred or r["camera"] in thermals or r["camera"] in pools or r["source"] == "result") and f not in owl]
    for f in all_files:
        dets = owl.get(f, [])
        r = idx.get(f)
        if not r:
            continue
        cands = []
        for s, b in sorted(dets, key=lambda d: -d[0]):
            if all(iou(b, x[1]) < 0.5 for x in cands):
                cands.append([s, b, "first pass"])
        obox = cands[0][1] if cands else None
        s = cands[0][0] if cands else 0.0
        m = mbox = None
        extra_preds = {}
        if f in pred:
            cam_cls = classes(r["camera"])
            tort_p = [d for d in pred[f] if (d[2] if len(d) > 2 else 0) == 0]
            d = max(tort_p, key=lambda d: d[0], default=None)
            m, mbox = (d[0], d[1]) if d else (0.0, None)
            if d and m >= MODEL_SHOW and all(iou(mbox, x[1]) < 0.5 for x in cands):
                cands.append([m, mbox, "detector"])
            for ci, cname in enumerate(cam_cls[1:], 1):
                cp = [dd for dd in pred[f] if len(dd) > 2 and dd[2] == ci]
                cd = max(cp, key=lambda dd: dd[0], default=None)
                if cd:
                    extra_preds[cname] = [cd[0], cd[1]]
        cands.sort(key=lambda x: -x[0])
        snap = r["source"] == "event_snapshot"
        check = None
        if snap:
            check = nearest_check(tss, chk, r["ts"], SNAP_NEAR)
        elif f in at_check:
            check = nearest_check(tss, chk, r["ts"], CHECK_NEAR)
        x = {"file": f, "cam": r["camera"], "ts": r["ts"], "snap": snap, "result": r["source"] == "result", "size": [r["w"], r["h"]],
             "cands": cands[:4], "s": s, "obox": obox, "m": m, "mbox": mbox, "extra_preds": extra_preds, "check": check,
             "event": r["event_id"] if r["source"] in ("event", "event_snapshot") else None, "flabel": r["frigate_label"]}
        if r["camera"] in thermals:
            x["house_seen"] = (True if seen(house_det, r["ts"]) else False if answered_house(r["ts"]) else None)
        elif x["event"] and not (role(r["camera"]) == "house" and r["frigate_label"] == "cat"):
            x["where"] = ("house" if seen(house_det, r["ts"]) else "yard" if seen(yard_det, r["ts"])
                          else "away" if answered_house(r["ts"]) else None)
        x["label"], x["info"] = check_label(x)
        frames[f] = x
    return frames, idx


def best_box(x):
    """The box to train on: the detector's when it is sure and the first pass isn't, else the first pass's."""
    if x["m"] is not None and x["m"] >= MODEL_YES and x["mbox"] and (x["s"] < POS or x["m"] >= x["s"]):
        return x["mbox"]
    return x["obox"] if x["s"] >= NEG else (x["mbox"] if x["m"] is not None and x["m"] >= MODEL_SHOW else None)


def check_label(x):
    """What the safety check at this frame's moment says: ('him', box),
    ('not', None), ('ask', reason) or (None, None) (no check, or not usable)."""
    if x["snap"]:
        return None, None
    ck = x["check"]
    strong = x["s"] >= POS or (x["m"] is not None and x["m"] >= MODEL_YES)
    some = x["s"] >= NEG or (x["m"] is not None and x["m"] >= MODEL_SHOW)
    if role(x["cam"]) == "pool":
        if x["m"] is not None and x["m"] >= SURE and x["mbox"]:
            return ("him", x["mbox"])
        return ("ask", "pool_review")
    if role(x["cam"]) == "thermal":
        in_house = x.get("house_seen")
        if in_house is None and ck is not None:
            in_house = ck["house_in"]
        if in_house is False:
            return ("ask", "thermal_out_box") if strong else ("not", None)
        if x["m"] is not None and x["m"] >= MODEL_YES and x["mbox"]:
            return ("him", x["mbox"])
        return ("ask", "thermal_review")
    if "where" in x:                                 # a Frigate event (not the house camera's "cat": that's him)
        if x["m"] is None:
            return None, None                        # the detector in use hasn't looked at it yet
        house_cam = role(x["cam"]) == "house"
        if x["where"] == ("house" if house_cam else "yard"):
            return None, None                        # he was in this camera's view then
        if x["where"] == "house" or (house_cam and x["where"] == "away"):
            return ("ask", "event_box") if strong else ("not", None)     # he was elsewhere
        return ("ask", "event_box") if some else ("not", None)           # no record of where he was
    if x.get("result"):
        return ("ask", "result_feedback")
    if ck is None:
        return ("ask", "snapshot") if x["snap"] and some else (None, None)
    if role(x["cam"]) == "house":
        if ck["house_in"]:
            return ("him", best_box(x)) if some else ("ask", "in_nobox")
        return ("ask", "out_box") if strong else ("not", None)
    if ck["outside"]:
        return ("ask", "outside")
    if ck["house_in"]:
        return ("ask", "in_yardbox") if strong else ("not", None)
    return ("him", best_box(x)) if strong else (None, None)


def why(x):
    reason = x.get("ask_reason") or (x["info"] if x["label"] == "ask" else "")
    return {
        "in_nobox": "The safety check saw him in his house, but there is no box on him here: drag one",
        "out_box": f"The safety check says he's out of his house, but something here looks like him ({max(x['s'], x['m'] or 0):.2f})",
        "in_yardbox": f"The safety check says he's in his house, but something in the yard looks like him ({max(x['s'], x['m'] or 0):.2f})",
        "outside": "The safety check says he's outside the pen walls",
        "snapshot": f"Frigate event snapshot: possible match ({max(x['s'], x['m'] or 0):.2f})",
        "event_box": f"Frigate event ({x.get('flabel') or 'something'}): something here looks like him ({max(x['s'], x['m'] or 0):.2f})",
        "thermal_review": "Thermal frame while Pickle may be in his house: drag a box on him (or mark Not him)",
        "thermal_out_box": f"House camera says he's out, but thermal detector saw something ({x['m'] or 0:.2f})",
        "pool_review": "Drag a box around the soaking pool (or mark No pool if it isn't visible)",
        "result_feedback": "Flagged from Results: drag a box on him or mark Not him",
        "uncertain_box": f"Detector wasn't sure ({x['m'] or 0:.2f}): confirm box or mark Not him",
        "coverage_gap": f"Low training coverage in this spot/lighting ({x['m'] or 0:.2f}): confirm to strengthen this area",
        "neg_gap": "Low empty-scene coverage for this lighting: confirm Not him (or drag a box if he's here)",
    }.get(reason, "")


# ---------------- review, counts, training sets ----------------
def reviews(c):
    return {r["file"]: dict(r) for r in c.execute("SELECT * FROM reviews")}


def annotations(c):
    """Per-file extra-class annotations: {file: {cls: {file, cls, box, source, at}}}."""
    out = {}
    for r in c.execute("SELECT * FROM annotations"):
        out.setdefault(r["file"], {})[r["cls"]] = dict(r)
    return out


def context(revs, frames):
    return {}


def final(x, rev, ctx=None):
    """(label, box, source): label pos/neg/uncertain/skip/unused; source you.
    Only full-resolution human-reviewed frames enter the training set; low-res
    Frigate event snapshots (640x360 detect substream) and auto-labels are ignored."""
    if x.get("snap"):
        return "unused", None, None
    if rev:
        if rev["verdict"] == "tortoise":
            return "pos", json.loads(rev["box"]), "you"
        if rev["verdict"] == "none":
            return "neg", None, "you"
        return "skip", None, "you"
    if x["label"] == "ask":
        return "uncertain", None, None
    return "unused", None, None


def hour_key(x):
    return local(x["ts"]).strftime("%Y-%m-%d %H")


def _coverage_counts(frames, revs):
    """Human-reviewed coverage counts: pos_counts[(cam, gx, gy, lb)] and neg_counts[(cam, lb)]."""
    pos_counts = collections.Counter()
    neg_counts = collections.Counter()
    for f, rev in revs.items():
        x = frames.get(f)
        if not x:
            continue
        lab, box, _ = final(x, rev)
        lb = light_bucket(x["ts"], x["cam"])
        if lab == "pos" and box:
            for gx, gy in cov_cells(x, box):
                pos_counts[(x["cam"], gx, gy, lb)] += 1
        elif lab == "neg":
            neg_counts[(x["cam"], lb)] += 1
    return pos_counts, neg_counts


def asked(frames, revs=None, cov=None):
    """Frames Review asks about: {file: reason}.
    - Manual Result flags always show (no age cutoff, no dedup).
    - Auto-queued frames come from the last REVIEW_MAX_AGE_DAYS (newest-first):
      1. Existing disagreement/event triggers (outside, event_box, thermal_out_box, etc.)
      2. Uncertain detector scores (MODEL_SHOW <= m < SURE)
      3. Low-coverage positive spots (< COV_TARGET_POS in 5x4 cell x lighting)
      4. Low-coverage negative lighting buckets (< COV_TARGET_NEG in cam x lighting)
    - Deduplicated to at most 1 per (cam, day, bucket_key, reason), skipping buckets
      already reviewed on that same day so consecutive-minute frames don't spam."""
    revs = revs or {}
    now = time.time()
    cutoff = now - REVIEW_MAX_AGE_DAYS * 86400
    pos_counts, neg_counts = cov if cov is not None else _coverage_counts(frames, revs)

    reviewed_day_buckets = set()
    for f, rev in revs.items():
        x = frames.get(f)
        if not x or x["snap"] or x["ts"] < cutoff:
            continue
        lb = light_bucket(x["ts"], x["cam"])
        lab, rbox, _ = final(x, rev)
        box = rbox if (lab == "pos" and rbox) else (x.get("mbox") or x.get("obox"))
        bkey = ("pos", *cov_cell(x, box), lb) if box else ("neg", lb)
        reviewed_day_buckets.add((x["cam"], day_of(x), bkey))

    explicit_asks = {"outside", "in_nobox", "out_box", "in_yardbox", "event_box", "thermal_out_box"}
    pool_cams = {k for k, v in config.cameras().items() if v.get("role") == "pool"}
    cands = [x for x in frames.values()
             if x["file"] not in revs and not x["snap"]
             and (x.get("result") or x["ts"] >= cutoff or (x["cam"] in pool_cams and x["m"] is None))]
    cands.sort(key=lambda x: -x["ts"])

    keep = {}
    seen = set()
    for x in cands:
        f = x["file"]
        if x.get("result"):
            keep[f] = "result_feedback"
            continue
        is_pool_bootstrap = (x["cam"] in pool_cams and x["m"] is None)

        lb = light_bucket(x["ts"], x["cam"])
        m = x["m"]
        box = x.get("mbox") or x.get("obox")
        reason = None
        if x["label"] == "ask" and x["info"] in explicit_asks:
            reason = x["info"]
        elif m is not None:
            if MODEL_SHOW <= m < SURE:
                reason = "uncertain_box"
            elif m >= MODEL_SHOW and x.get("mbox"):
                if any(pos_counts[(x["cam"], gx, gy, lb)] < COV_TARGET_POS for gx, gy in cov_cells(x, x["mbox"])):
                    reason = "coverage_gap"
            elif m < MODEL_SHOW:
                if x["label"] == "ask" and x["info"] == "thermal_review":
                    reason = "thermal_review"
                elif neg_counts[(x["cam"], lb)] < COV_TARGET_NEG:
                    reason = "neg_gap"
        elif x["label"] == "ask" and x["info"]:
            reason = x["info"]

        if not reason:
            continue
        bkey = ("pos", *cov_cell(x, box), lb) if box else ("neg", lb)
        day = day_of(x)
        if not is_pool_bootstrap and (x["cam"], day, bkey) in reviewed_day_buckets:
            continue
        dk = (x["cam"], day, bkey, reason) if not is_pool_bootstrap else (x["cam"], f)
        if dk not in seen:
            seen.add(dk)
            keep[f] = reason
    return keep


def light_bucket(ts, cam):
    """Lighting / time-of-day stratum for diversity & stratified splits."""
    h = local(ts).hour
    if role(cam) in ("yard", "pool"):
        if 6 <= h < 10:
            return "morning"
        if 10 <= h < 14:
            return "midday"
        if 14 <= h < 18:
            return "afternoon"
        if 18 <= h < 20:
            return "dusk"
        return "night"
    return "day" if 8 <= h < 20 else "night"


def cov_cell(x, box, grid=COV_GRID):
    """(gx, gy) cell of box center in a cols x rows grid."""
    W, H = x["size"]
    cx = ((box[0] + box[2]) * 0.5) / max(1, W)
    cy = ((box[1] + box[3]) * 0.5) / max(1, H)
    gx = min(grid[0] - 1, max(0, int(cx * grid[0])))
    gy = min(grid[1] - 1, max(0, int(cy * grid[1])))
    return gx, gy


def cov_cells(x, box, grid=COV_GRID, min_frac=0.25):
    """All (gx, gy) cells covered by `box`: always includes the center cell plus
    any cell where `box` overlaps at least `min_frac` of that cell's area."""
    cols, rows = grid
    W, H = max(1, x["size"][0]), max(1, x["size"][1])
    bx1, by1 = max(0.0, box[0] / W), max(0.0, box[1] / H)
    bx2, by2 = min(1.0, box[2] / W), min(1.0, box[3] / H)
    cell_area = (1.0 / cols) * (1.0 / rows)
    out = {cov_cell(x, box, grid)}
    gx0 = max(0, int(bx1 * cols))
    gx1 = min(cols - 1, int(bx2 * cols))
    gy0 = max(0, int(by1 * rows))
    gy1 = min(rows - 1, int(by2 * rows))
    for gy in range(gy0, gy1 + 1):
        cy1, cy2 = gy / rows, (gy + 1) / rows
        iy = max(0.0, min(by2, cy2) - max(by1, cy1))
        if iy <= 0.0:
            continue
        for gx in range(gx0, gx1 + 1):
            cx1, cx2 = gx / cols, (gx + 1) / cols
            ix = max(0.0, min(bx2, cx2) - max(bx1, cx1))
            if ix * iy >= min_frac * cell_area:
                out.add((gx, gy))
    return out


def aspect_bucket(box):
    """Coarse pose/orientation proxy from bounding box aspect ratio."""
    w = max(1.0, box[2] - box[0])
    h = max(1.0, box[3] - box[1])
    r = w / h
    return "wide" if r >= 1.25 else "tall" if r < 0.85 else "square"


def coverage_grid(frames, revs, cam, c=None):
    """5x4 spatial x lighting x aspect coverage map of human-reviewed frames for `cam`."""
    c = c or db.connect()
    cols, rows = COV_GRID
    poly = outline(cam, c) if outlined(cam) else None
    cells = []
    for gy in range(rows):
        for gx in range(cols):
            cx = (gx + 0.5) / cols
            cy = (gy + 0.5) / rows
            in_pen = True if not poly else inside((cx, cy), poly)
            cells.append({"gx": gx, "gy": gy, "count": 0, "in_pen": in_pen, "by_light": {}, "by_aspect": {}})
    neg_by_light = {}
    total_pos = total_neg = 0
    bg_frame = None
    bg_score = -1
    for x in frames.values():
        if x["cam"] != cam:
            continue
        # Pick a clean daytime full frame as background image for the grid overlay
        if not x["snap"]:
            h = local(x["ts"]).hour
            sc = (2 if 10 <= h < 16 else 1 if 8 <= h < 18 else 0) * 1e12 + x["ts"]
            if sc > bg_score:
                bg_score = sc
                bg_frame = x["file"]
        lab, box, _ = final(x, revs.get(x["file"]))
        lb = light_bucket(x["ts"], cam)
        if lab == "pos" and box:
            total_pos += 1
            ab = aspect_bucket(box)
            for gx, gy in cov_cells(x, box):
                cell = cells[gy * cols + gx]
                cell["count"] += 1
                cell["by_light"][lb] = cell["by_light"].get(lb, 0) + 1
                cell["by_aspect"][ab] = cell["by_aspect"].get(ab, 0) + 1
        elif lab == "neg":
            total_neg += 1
            neg_by_light[lb] = neg_by_light.get(lb, 0) + 1
    active = [cl for cl in cells if cl["in_pen"]]
    covered = sum(1 for cl in active if cl["count"] > 0)
    strong = sum(1 for cl in active if cl["count"] >= 5)
    return {
        "cols": cols, "rows": rows, "cells": cells,
        "total_pos": total_pos, "total_neg": total_neg, "neg_by_light": neg_by_light,
        "active_cells": len(active), "covered_cells": covered, "strong_cells": strong,
        "bg_frame": bg_frame,
    }


def queue(frames, revs, cam=None, keep=None, cov=None):
    """Active-learning review queue (last 14 days, newest-first): prioritize flagged
    Results, then uncertain detections / disagreements, then rarest (position x lighting)
    coverage gaps, then newest."""
    if cov is None:
        cov = _coverage_counts(frames, revs)
    if keep is None:
        keep = asked(frames, revs, cov=cov)
    pos_counts, neg_counts = cov
    items = [{**frames[f], "ask_reason": reason}
             for f, reason in keep.items()
             if (not cam or frames[f]["cam"] == cam) and f not in revs]

    urgent = {"uncertain_box", "thermal_out_box", "event_box", "out_box", "in_yardbox", "outside"}

    def priority(x):
        is_result = 0 if x.get("result") else 1
        is_urgent = 0 if x.get("ask_reason") in urgent else 1
        lb = light_bucket(x["ts"], x["cam"])
        box = x.get("mbox") or x.get("obox")
        if box:
            rarity = min(pos_counts[(x["cam"], gx, gy, lb)] for gx, gy in cov_cells(x, box))
        else:
            rarity = neg_counts[(x["cam"], lb)]
        return (is_result, is_urgent, rarity, -x["ts"])

    items.sort(key=priority)
    return items


def counts(frames, revs, keep=None):
    if keep is None:
        keep = asked(frames, revs)
    out = {cam: {"boxed": 0, "pos_you": 0, "neg_you": 0, "skipped": 0, "pos_check": 0, "neg_check": 0, "neg_event": 0,
                 "to_review": 0, "unused": 0} for cam in config.cameras()}
    for x in frames.values():
        k = out.setdefault(x["cam"], dict.fromkeys(next(iter(out.values())), 0)); k["boxed"] += 1
        f = x["file"]
        if f not in revs and f in keep:
            k["to_review"] += 1
            continue
        lab, _, src = final(x, revs.get(f))
        if lab == "skip":
            k["skipped"] += 1
        elif lab in ("unused", "uncertain"):
            k["unused"] += 1
        else:
            k[f"{lab}_{src}"] += 1
    return out


def teaches(x, box):
    """Whether a labelled frame teaches the detector in use something: a frame
    with him it misses or is less than SURE of (or boxes in the wrong place), a
    frame without him where it puts a box on something. None: it hasn't looked."""
    if x["m"] is None:
        return None
    if box is None:
        return x["m"] >= MODEL_SHOW
    return not (x["mbox"] is not None and x["m"] >= SURE and iou(x["mbox"], box) >= 0.5)


def in_use_items(cam, c=None):
    """(run, files) of the run whose detector is in use for this camera."""
    c = c or db.connect()
    m = db.kv_get(f"model:{cam}", None, c)
    if not m:
        return None, set()
    r = c.execute("SELECT items FROM runs WHERE id=?", (m["run"],)).fetchone()
    return m["run"], set(json.loads(r["items"]) if r and r["items"] else [])


_where = {"latlon": None, "at": 0.0}


def latlon():
    """Home Assistant's location, asked at most once an hour."""
    if time.time() - _where["at"] > 3600:
        _where["at"] = time.time()
        try:
            _where["latlon"] = ha.location()
        except Exception:
            pass
    return _where["latlon"]


def sun_elevation(ts, lat, lon):
    """The sun's elevation in degrees at a time and place (within about a degree)."""
    d = ts / 86400.0 - 10957.5                                  # days since 2000-01-01 12:00 UTC
    g = math.radians((357.529 + 0.98560028 * d) % 360)
    q = (280.459 + 0.98564736 * d) % 360
    L = math.radians((q + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g)) % 360)
    e = math.radians(23.439 - 0.00000036 * d)
    ra = math.atan2(math.cos(e) * math.sin(L), math.cos(L))
    dec = math.asin(math.sin(e) * math.sin(L))
    gmst = (18.697374558 + 24.06570982441908 * d) % 24
    h = math.radians(gmst * 15 + lon) - ra
    la = math.radians(lat)
    return math.degrees(math.asin(math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(h)))


def night(ts):
    """Whether the sun was down (below NIGHT_SUN), or None without a location."""
    ll = latlon()
    return None if not ll else sun_elevation(ts, *ll) < NIGHT_SUN


def day_of(x):
    return local(x["ts"]).strftime("%Y-%m-%d")


def spot(x, box):
    """The part of the picture his feet are in."""
    fx, fy = foot(box, x["size"])
    return min(GRID[0] - 1, int(fx * GRID[0])), min(GRID[1] - 1, int(fy * GRID[1]))


def neg_kind(x):
    """What a frame without him shows: a Frigate event's label, a look-alike, or an empty scene."""
    if x.get("event"):
        return x.get("flabel") or "event"
    lk = max(([x["s"], x["obox"]], [x["m"] or 0, x["mbox"]]), key=lambda t: t[0])
    return "look-alike" if lk[0] >= NEG and lk[1] else "empty"


def diverse(pos, neg):
    """Labelled frames (frame, box, source, from the run in use), made diverse:
    with him, at most one per hour for each part of the picture he's in (the run
    in use's frames first, then yours) and none where he hasn't moved within 2
    hours; without him, a Frigate event once, a look-alike once per hour for
    each spot, an empty scene once per 20 minutes. The run in use's frames always stay."""
    order = lambda t: (not t[3], t[2] != "you", t[0]["snap"], t[0]["ts"])
    if len(pos) < 100:
        kept = sorted(pos, key=order)
    else:
        kept, keys, recent = [], set(), collections.defaultdict(list)
        for x, b, src, base in sorted(pos, key=order):
            keep_all = x["snap"] or x.get("result")
            k = (x["file"] if keep_all else hour_key(x), *spot(x, b))
            h = int(x["ts"] // 3600)
            if not base and not keep_all:
                if k in keys:
                    continue
                if any(abs(x["ts"] - t) < SAME_SECS and iou(b, bb) >= SAME_IOU
                       for hh in range(h - 2, h + 3) for t, bb in recent.get(hh, ())):
                    continue
            keys.add(k); recent[h].append((x["ts"], b)); kept.append((x, b, src, base))
    if len(neg) < 100:
        negs = [(x, None, src, base) for x, _, src, base in sorted(neg, key=order)]
    else:
        negs, nkeys = [], set()
        for x, b, src, base in sorted(neg, key=order):
            kind = neg_kind(x)
            if x.get("event"):
                k = ("event", x["event"])
            elif x["snap"] or x.get("result"):
                k = x["file"]
            elif kind == "look-alike":
                lk = max(([x["s"], x["obox"]], [x["m"] or 0, x["mbox"]]), key=lambda t: t[0])
                k = ("look-alike", hour_key(x), *spot(x, lk[1]))
            else:
                t = local(x["ts"]); k = ("empty", t.strftime("%Y-%m-%d %H"), t.minute // 20)
            if not base and k in nkeys:
                continue
            nkeys.add(k); negs.append((x, None, src, base))
    return kept, negs


def trained_days(run, c):
    """Days a run trained on: the days of its frames, except the days it was
    tested on. Without recorded test days (runs before whole-day testing),
    every day of its frames counts."""
    if run is None:
        return set()
    r = c.execute("SELECT items, counts FROM runs WHERE id=?", (run,)).fetchone()
    if not r or not r["items"]:
        return set()
    k = json.loads(r["counts"] or "{}")
    held = set(k.get("test_days") or k.get("val_days") or [])
    files = json.loads(r["items"]); days = set()
    for i in range(0, len(files), 500):
        part = files[i:i + 500]
        for row in c.execute(f"SELECT ts FROM frames WHERE file IN ({','.join('?' * len(part))})", part):
            days.add(local(row["ts"]).strftime("%Y-%m-%d"))
    return days - held


def choose_test_days(pos, negs):
    """Test days, from full frames only (event snapshots are left out of the
    choice): first, day by day, the day that adds the most of what the test set
    lacks -- him at day and at night in each part of the picture, and without
    him each kind of scene (each Frigate label, look-alikes, empty) at day and
    at night -- preferring days with fewer frames with him; then the smallest
    days until the test set has TEST_MIN of the full frames with him. Never more
    than TEST_MAX of them."""
    cells, npos = collections.defaultdict(set), collections.Counter()
    for x, b, *_ in pos:
        if not x["snap"]:
            d = day_of(x); cells[d].add(("him", night(x["ts"]), *spot(x, b))); npos[d] += 1
    for x, *_ in negs:
        if not x["snap"]:
            cells[day_of(x)].add(("not", night(x["ts"]), neg_kind(x)))
    total = sum(npos.values())
    cand = set(cells)
    chosen, have, n = set(), set(), 0
    fits = lambda d: not total or n + npos[d] <= TEST_MAX * total
    while True:
        best = max((d for d in cand - chosen if fits(d) and cells[d] - have),
                   key=lambda d: (len(cells[d] - have), -npos[d], d), default=None)
        if best is None:
            break
        chosen.add(best); have |= cells[best]; n += npos[best]
    for d in sorted(cand - chosen, key=lambda d: (npos[d], d)):
        if n >= TEST_MIN * total:
            break
        if npos[d] and fits(d):
            chosen.add(d); n += npos[d]
    return chosen


def in_use_score(tpos, tneg):
    """The detector in use on the test frames, from the detector pass's results:
    found him (best box at least MODEL_YES, overlapping his box by at least
    0.3), false alarms (a box at least MODEL_YES on a frame without him), and
    frames it hasn't looked at yet. The training job scores runs the same way."""
    k = {"with_him": 0, "found": 0, "without_him": 0, "false_alarms": 0, "waiting": 0}
    for x, b, *_ in tpos + tneg:
        if x["m"] is None:
            k["waiting"] += 1; continue
        hit = x["m"] >= MODEL_YES and x["mbox"] is not None
        if b:
            k["with_him"] += 1; k["found"] += bool(hit and iou(x["mbox"], b) >= 0.3)
        else:
            k["without_him"] += 1; k["false_alarms"] += bool(hit)
    return k


def stratified_test_files(labelled, cam):
    """Deterministic ~17% stratified test holdout across (position x lighting) for positives
    and (lighting x kind) for negatives, using only full frames (never event snapshots)."""
    eligible = [t for t in labelled if not t[0]["snap"]]
    if len(eligible) < 20:
        return set()
    strata = collections.defaultdict(list)
    for t in eligible:
        x, box, *_ = t
        lb = light_bucket(x["ts"], cam)
        key = ("pos", *cov_cell(x, box), lb) if box else ("neg", lb, neg_kind(x))
        strata[key].append(x["file"])
    test_files = set()
    for key, files in strata.items():
        files.sort(key=lambda f: hashlib.md5(f.encode()).hexdigest())
        n = len(files)
        if n >= 3:
            take = max(1, int(round(n * TEST_SHARE)))
            test_files.update(files[:take])
        elif n == 2:
            # Deterministic ~17% chance to take 1 of 2 so small strata aren't over-held-out
            if int(hashlib.md5(files[0].encode()).hexdigest()[:4], 16) < int(65536 * TEST_SHARE):
                test_files.add(files[0])
    return test_files


def dataset(frames, revs, cam, c=None):
    """Training items [(frame, box or None, split)] and their counts. split:
    "train" or "test" (deterministic stratified holdout across position x lighting)."""
    c = c or db.connect()
    run_in_use, base_files = in_use_items(cam, c)
    labelled = []
    for x in frames.values():
        if x["cam"] != cam:
            continue
        lab, box, src = final(x, revs.get(x["file"]))
        if lab == "pos" and box:
            W, H = x["size"]
            box = [max(0, min(W, box[0])), max(0, min(H, box[1])), max(0, min(W, box[2])), max(0, min(H, box[3]))]
        elif lab == "neg":
            box = None
        else:
            continue
        labelled.append((x, box, src, x["file"] in base_files))
    test_files = stratified_test_files(labelled, cam)
    tl = [t for t in labelled if t[0]["file"] in test_files]
    tpos = [t for t in tl if t[1]]
    tneg = [t for t in tl if not t[1]]

    pos, neg = [], []
    known = waiting = 0
    for x, box, src, base in labelled:
        if x["file"] in test_files:
            continue
        (pos if box else neg).append((x, box, src, base))
    n_pos_all, n_neg_all = len(pos), len(neg)
    train_pos = pos
    negs = [(x, None, src, base) for x, _, src, base in neg]
    capped = {}
    items = [(x, b, "train") for x, b, _, _ in train_pos] + [(x, None, "train") for x, _, _, _ in negs] + \
            [(x, b, "test") for x, b, _, _ in tpos] + [(x, None, "test") for x, _, _, _ in tneg]
    nights = [night(x["ts"]) for x, *_ in tpos], [night(x["ts"]) for x, *_ in tneg]
    anns = annotations(c)
    cam_cls = classes(cam)
    extra_stats = {}
    for cname in cam_cls[1:]:
        epos = eneg = epre = eyou = emiss = 0
        for x, _, _ in items:
            a = (anns.get(x["file"]) or {}).get(cname)
            if not a:
                emiss += 1
            else:
                if a["box"]:
                    epos += 1
                else:
                    eneg += 1
                if a["source"] == "you":
                    eyou += 1
                else:
                    epre += 1
        extra_stats[cname] = {"pos": epos, "neg": eneg, "you": eyou, "prelabel": epre, "missing": emiss}
    k = {"pos": len(train_pos), "pos_all": n_pos_all, "pos_you": sum(1 for p in train_pos if p[2] == "you"),
         "neg": len(negs), "neg_all": n_neg_all, "neg_you": sum(1 for n in negs if n[2] == "you"),
         "neg_event": sum(1 for n in negs if n[2] == "event"),
         "classes": cam_cls, "extra_classes": extra_stats,
         "in_use_run": run_in_use, "from_in_use": sum(1 for p in train_pos if p[3]) + sum(1 for n in negs if n[3]),
         "new": sum(1 for p in train_pos if not p[3]) + sum(1 for n in negs if not n[3]), "known": known, "waiting": waiting,
         "left_out": sum(1 for x in frames.values() if x["cam"] == cam and x["label"] == "ask" and x["file"] not in revs),
         "split": "stratified", "capped": capped, "train_days": len({day_of(t[0]) for t in train_pos}),
         "train": sum(1 for i in items if i[2] == "train"),
         "test_days": [], "test_fixed": True, "test_since_run": None,
         "test": len(tpos) + len(tneg), "test_pos": len(tpos), "test_neg": len(tneg), "test_snaps_unused": 0,
         "test_night_pos": None if None in nights[0] else sum(nights[0]),
         "test_night_neg": None if None in nights[1] else sum(nights[1]),
         "test_spots": len({cov_cell(x, b) for x, b, *_ in tpos}), "spots": len({cov_cell(x, b) for x, b, *_ in labelled if b and not x["snap"]}),
         "test_events": dict(collections.Counter(neg_kind(x) for x, *_ in tneg if x.get("event"))),
         "test_in_use_trained": sum(1 for x, *_ in tpos + tneg if x["file"] in base_files),
         "test_in_use": in_use_score(tpos, tneg) if run_in_use is not None else None,
         "reviews": sum(1 for f in revs if f in frames and frames[f]["cam"] == cam)}
    return items, k


def default_config(cam):
    imgsz = int(config.cameras().get(cam, {}).get("imgsz", 960))
    cfg = {"model": "yolo11s.pt", "imgsz": imgsz, "epochs": 100, "batch": 16, "device": "cpu"}
    if role(cam) == "thermal":
        cfg["hsv_h"] = 0.0
    return cfg


def protected_files(c):
    """Frames that must never be deleted: everything you answered, every
    frame a training run used, and saved pen-outline reference frames."""
    keep = {r["file"] for r in c.execute("SELECT file FROM reviews")}
    keep.update(r["file"] for r in c.execute("SELECT file FROM annotations"))
    for r in c.execute("SELECT items FROM runs WHERE items IS NOT NULL"):
        keep.update(json.loads(r["items"]))
    for r in c.execute("SELECT value FROM kv WHERE key LIKE 'outline:%'"):
        try:
            o = json.loads(r["value"])
            if isinstance(o, dict) and o.get("frame"):
                keep.add(o["frame"])
        except Exception:
            pass
    return keep
