"""Automatic camera-shift compensation for the yard pen outline.

A mounted outdoor camera can slowly droop or get bumped on its bracket, causing
a fixed pixel polygon to drift off the real pen walls. This module keeps a copy
of the reference frame the outline was drawn on (in /data so it survives media
pruning), periodically registers a daytime live frame against that reference
using SIFT + CLAHE + USAC_MAGSAC homography, and warps the saved polygon to
match the camera's current view.

Safety rules:
- Night / IR (monochrome or dark) frames are skipped; the last verified daytime
  alignment stays in force until morning.
- Strict geometric checks reject degenerate/flipped/clustered warps and flag
  "lost" if the camera moves too far (>25% shift, >20 deg roll, or >15% of the
  pen clipped out of view) or fails to match 3 daytime checks in a row.
- When status is "lost", effective_poly() returns None so live detection stops
  firing false "outside the walls" alerts and raises the yard_camera_moved
  problem sensor instead.
"""
import io
import math
import os
import threading
import time
import urllib.request

import numpy as np

from . import config, db

WORK_W = 960
MIN_INLIERS = 20
MIN_INLIER_RATIO = 0.25
MIN_SPAN_X = 0.25
MIN_SPAN_Y = 0.20
MAX_SHIFT_PCT = 25.0
MAX_ROT_DEG = 20.0
MIN_VISIBLE_FRAC = 0.85
SHIFT_REPORT_PCT = 1.5     # >= this shift -> status "aligned" (noticeably shifted, auto-corrected)
SHIFT_APPLY_PCT = 0.4      # < this jitter -> use raw saved polygon to avoid 1-2 px noise
JUMP_CONFIRM_PCT = 2.5     # sudden jump > this from existing alignment -> confirm once before committing
FAIL_THRESHOLD = 3         # consecutive daytime failures before declaring alignment lost
CHECK_EVERY_S = 600.0      # normal daytime check interval (10 min)
RETRY_EVERY_S = 45.0       # quick retry interval on pending jump confirmation or failure


def ref_path(cam):
    return os.path.join(config.DATA, f"outline_ref_{cam}.jpg")


def _load_bgr(path):
    import cv2
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    return im


def _decode_bgr(jpg_bytes):
    import cv2
    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def save_ref_from_frame(cam, frame_rel):
    """Copy a collected frame to /data/outline_ref_<cam>.jpg (max 1280px wide)."""
    if not frame_rel:
        return False
    src = os.path.join(config.FRAMES, frame_rel)
    if not os.path.exists(src):
        return False
    try:
        import cv2
        im = cv2.imread(src, cv2.IMREAD_COLOR)
        if im is None or im.size == 0:
            return False
        h, w = im.shape[:2]
        if w > 1280:
            im = cv2.resize(im, (1280, max(1, round(1280 * h / w))), interpolation=cv2.INTER_AREA)
        dst = ref_path(cam)
        part = dst + ".part.jpg"
        ok = cv2.imwrite(part, im, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            return False
        os.replace(part, dst)
        return True
    except Exception:
        return False


def ensure_ref(cam, outline_obj):
    """Ensure /data/outline_ref_<cam>.jpg exists (backfill from outline.frame if needed)."""
    p = ref_path(cam)
    if os.path.exists(p):
        return p
    frame_rel = (outline_obj or {}).get("frame")
    if frame_rel and save_ref_from_frame(cam, frame_rel):
        return p
    return None


def _grab_live_bgr(cam):
    o = config.options()
    go2rtc = (o.get("go2rtc_url") or "http://ccab4aaf-frigate-fa:1984").rstrip("/")
    frigate = (o.get("frigate_url") or "http://ccab4aaf-frigate-fa:5000").rstrip("/")
    for url in (f"{go2rtc}/api/frame.jpeg?src={cam}", f"{frigate}/api/{cam}/latest.jpg"):
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                data = r.read()
            if len(data) >= 10_000 and data.startswith(b"\xff\xd8"):
                bgr = _decode_bgr(data)
                if bgr is not None and bgr.size > 0:
                    return bgr
        except Exception:
            pass
    return None


def is_daytime_frame(bgr):
    """True when the frame is a usable color daylight frame (not night IR or blown out)."""
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        return False, "bad_image"
    import cv2
    small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
    b, g, r = cv2.split(small.astype(np.int16))
    chroma = float(np.mean(np.abs(r - g) + np.abs(g - b)))
    luma = float(np.mean(0.114 * b + 0.587 * g + 0.299 * r))
    if chroma < 6.0:
        return False, f"monochrome_ir(chroma={chroma:.1f})"
    if luma < 35.0 or luma > 235.0:
        return False, f"lighting(luma={luma:.1f})"
    return True, ""


def _poly_area(pts):
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def _visible_fraction(poly_norm):
    """Exact fraction of warped polygon area that lies inside [0, 1] x [0, 1]."""
    import cv2
    pts = np.asarray(poly_norm, dtype=np.float32)
    # Map [-1, 2] x [-1, 2] onto a 300x300 raster canvas (frame [0,1] maps to [100,200])
    scale = 100.0
    off = 100.0
    pix = np.round(pts * scale + off).astype(np.int32).reshape(-1, 1, 2)
    canvas = np.zeros((300, 300), dtype=np.uint8)
    cv2.fillPoly(canvas, [pix], 255)
    total = int(np.count_nonzero(canvas))
    if total == 0:
        return 0.0
    inside = int(np.count_nonzero(canvas[100:200, 100:200]))
    return inside / total


def _corners_convex(corners):
    """Verify the 4 warped image corners form a convex quad with positive orientation."""
    signs = []
    for i in range(4):
        p0 = corners[i]
        p1 = corners[(i + 1) % 4]
        p2 = corners[(i + 2) % 4]
        cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
        signs.append(cross)
    return all(s > 0 for s in signs)


def align_image(ref_bgr, cur_bgr, ref_poly):
    """Register cur_bgr against ref_bgr and warp ref_poly (normalized [0..1] coords).

    Returns a dict with:
      ok: bool
      moved_too_far: bool (when homography succeeded cleanly, proving the camera
                           actually moved past safe auto-align limits)
      poly: warped normalized polygon (when ok)
      dx_pct, dy_pct, shift_pct, max_shift_pct, rot_deg, visible_pct, inliers, good, ms, reason
    """
    import cv2
    t0 = time.time()
    rh, rw = ref_bgr.shape[:2]
    work_w = min(WORK_W, rw)
    work_h = max(1, round(work_w * rh / rw))
    im1 = cv2.resize(ref_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
    im2 = cv2.resize(cur_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    g1 = clahe.apply(cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY))
    g2 = clahe.apply(cv2.cvtColor(im2, cv2.COLOR_BGR2GRAY))

    # Ignore top 6% (sky / swaying treetops)
    mask = np.full((work_h, work_w), 255, dtype=np.uint8)
    mask[:max(1, int(work_h * 0.06)), :] = 0

    sift = cv2.SIFT_create(nfeatures=1500)
    k1, d1 = sift.detectAndCompute(g1, mask)
    k2, d2 = sift.detectAndCompute(g2, mask)
    if d1 is None or d2 is None or len(k1) < MIN_INLIERS or len(k2) < MIN_INLIERS:
        return {"ok": False, "moved_too_far": False, "reason": "too few visual features",
                "ms": round((time.time() - t0) * 1000, 1)}

    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw_matches = bf.knnMatch(d1, d2, k=2)
    # Lowe's ratio test + keep best match per trainIdx (1:1 dedup)
    best_by_train = {}
    for pair in raw_matches:
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            m = pair[0]
            prev = best_by_train.get(m.trainIdx)
            if prev is None or m.distance < prev.distance:
                best_by_train[m.trainIdx] = m
    good = list(best_by_train.values())
    if len(good) < MIN_INLIERS:
        return {"ok": False, "moved_too_far": False, "good": len(good),
                "reason": f"only {len(good)} feature matches",
                "ms": round((time.time() - t0) * 1000, 1)}

    p1 = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    p2 = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
    H, inl = cv2.findHomography(p1, p2, method, 4.0, maxIters=2000, confidence=0.995)
    ms = round((time.time() - t0) * 1000, 1)
    if H is None or inl is None or not np.all(np.isfinite(H)):
        return {"ok": False, "moved_too_far": False, "good": len(good), "reason": "homography failed", "ms": ms}

    inl_mask = inl.ravel().astype(bool)
    n_inl = int(inl_mask.sum())
    ratio = n_inl / len(good)
    if n_inl < MIN_INLIERS or ratio < MIN_INLIER_RATIO:
        return {"ok": False, "moved_too_far": False, "good": len(good), "inliers": n_inl,
                "reason": f"low match consensus ({n_inl}/{len(good)})", "ms": ms}

    pts_in = p1[inl_mask, 0, :]
    span_x = float(pts_in[:, 0].max() - pts_in[:, 0].min()) / work_w
    span_y = float(pts_in[:, 1].max() - pts_in[:, 1].min()) / work_h
    if span_x < MIN_SPAN_X or span_y < MIN_SPAN_Y:
        return {"ok": False, "moved_too_far": False, "good": len(good), "inliers": n_inl,
                "reason": f"matches clustered ({span_x:.0%}x{span_y:.0%})", "ms": ms}

    # Check local Jacobian determinant at 4 corners + center (prevents flips, mirrors, severe warps)
    h0, h1, h2 = H[0], H[1], H[2]
    for (x, y) in ((0.0, 0.0), (work_w, 0.0), (work_w, work_h), (0.0, work_h), (work_w * 0.5, work_h * 0.5)):
        denom = float(h2[0] * x + h2[1] * y + h2[2])
        if denom <= 0.2:
            return {"ok": False, "moved_too_far": False, "good": len(good), "inliers": n_inl,
                    "reason": "degenerate projective warp", "ms": ms}
        u = float(h0[0] * x + h0[1] * y + h0[2]) / denom
        v = float(h1[0] * x + h1[1] * y + h1[2]) / denom
        du_dx = (h0[0] - u * h2[0]) / denom
        du_dy = (h0[1] - u * h2[1]) / denom
        dv_dx = (h1[0] - v * h2[0]) / denom
        dv_dy = (h1[1] - v * h2[1]) / denom
        jdet = du_dx * dv_dy - du_dy * dv_dx
        if not (0.55 <= jdet <= 1.75):
            return {"ok": False, "moved_too_far": False, "good": len(good), "inliers": n_inl,
                    "reason": f"unrealistic warp scale ({jdet:.2f})", "ms": ms}

    img_corners = np.float32([[0, 0], [work_w, 0], [work_w, work_h], [0, work_h]]).reshape(-1, 1, 2)
    w_corners = cv2.perspectiveTransform(img_corners, H).reshape(-1, 2)
    if not _corners_convex(w_corners):
        return {"ok": False, "moved_too_far": False, "good": len(good), "inliers": n_inl,
                "reason": "inverted warp geometry", "ms": ms}

    # Warp the saved reference polygon
    ref_arr = np.asarray(ref_poly, dtype=np.float32)
    pts_px = (ref_arr * np.array([work_w, work_h], dtype=np.float32)).reshape(-1, 1, 2)
    warped_px = cv2.perspectiveTransform(pts_px, H).reshape(-1, 2)
    warped_norm = warped_px / np.array([work_w, work_h], dtype=np.float32)

    ref_area = _poly_area(ref_arr.tolist())
    new_area = _poly_area(warped_norm.tolist())
    if ref_area <= 1e-6 or not (0.55 <= (new_area / ref_area) <= 1.75):
        return {"ok": False, "moved_too_far": False, "good": len(good), "inliers": n_inl,
                "reason": "warped pen area out of bounds", "ms": ms}

    dxy = warped_norm - ref_arr
    dx_pct = round(float(np.median(dxy[:, 0])) * 100.0, 2)
    dy_pct = round(float(np.median(dxy[:, 1])) * 100.0, 2)
    dists = np.hypot(dxy[:, 0], dxy[:, 1]) * 100.0
    shift_pct = round(float(np.median(dists)), 2)
    max_shift_pct = round(float(dists.max()), 2)
    # Approximate in-plane roll angle at frame center
    rot_deg = round(math.degrees(math.atan2(float(H[1, 0]), float(H[0, 0]))), 2)
    vis_frac = _visible_fraction(warped_norm)

    base_info = {
        "dx_pct": dx_pct, "dy_pct": dy_pct,
        "shift_pct": shift_pct, "max_shift_pct": max_shift_pct,
        "rot_deg": rot_deg, "visible_pct": round(vis_frac * 100.0, 1),
        "inliers": n_inl, "good": len(good), "ms": ms,
    }
    if vis_frac < MIN_VISIBLE_FRAC:
        return {"ok": False, "moved_too_far": True, **base_info,
                "reason": f"pen clipped out of view ({vis_frac:.0%} visible)"}
    if max_shift_pct > MAX_SHIFT_PCT:
        return {"ok": False, "moved_too_far": True, **base_info,
                "reason": f"camera shifted too far ({max_shift_pct:.1f}%)"}
    if abs(rot_deg) > MAX_ROT_DEG:
        return {"ok": False, "moved_too_far": True, **base_info,
                "reason": f"camera rotated too far ({rot_deg:+.1f} deg)"}

    clamped = [[round(float(min(1.0, max(0.0, x))), 5), round(float(min(1.0, max(0.0, y))), 5)]
               for x, y in warped_norm.tolist()]
    return {"ok": True, "moved_too_far": False, "poly": clamped,
            "H": [[round(float(v), 6) for v in row] for row in H.tolist()], **base_info}


def _poly_diff_pct(a, b):
    if not a or not b or len(a) != len(b):
        return 100.0
    arr_a = np.asarray(a, dtype=np.float32)
    arr_b = np.asarray(b, dtype=np.float32)
    return float(np.median(np.hypot(arr_a[:, 0] - arr_b[:, 0], arr_a[:, 1] - arr_b[:, 1])) * 100.0)


def effective_poly(cam, c=None):
    """Return the active pen polygon for live detection, or None if unaligned/missing."""
    o = db.kv_get(f"outline:{cam}", None, c)
    raw = o["poly"] if o and len(o.get("poly") or []) >= 3 else None
    if not raw:
        return None
    al = db.kv_get(f"outline_align:{cam}", None, c)
    if not al or al.get("ref_saved") != o.get("saved"):
        return raw
    st = al.get("status")
    if st == "lost":
        return None
    if st in ("ok", "aligned") and len(al.get("poly") or []) >= 3:
        if float(al.get("shift_pct") or 0.0) >= SHIFT_APPLY_PCT:
            return al["poly"]
        return raw
    return raw


class OutlineAligner:
    """Maintains per-camera outline alignment state in SQLite KV."""

    def __init__(self, log=print):
        self.log = log
        self.lock = threading.Lock()
        self._pending = {}      # cam -> {"poly": ..., "res": ..., "at": ts}
        self._next_check = {}   # cam -> unix ts
        self._state = {}        # cam -> latest dict cache

    def get(self, cam, c=None):
        with self.lock:
            if cam in self._state:
                return dict(self._state[cam])
        al = db.kv_get(f"outline_align:{cam}", None, c)
        if al:
            with self.lock:
                self._state[cam] = dict(al)
            return dict(al)
        return None

    def _save(self, cam, st):
        with self.lock:
            self._state[cam] = dict(st)
        db.kv_set(f"outline_align:{cam}", st)

    def on_outline_saved(self, cam, outline_obj):
        """Called whenever a user saves or clears an outline."""
        with self.lock:
            self._pending.pop(cam, None)
            self._next_check[cam] = 0.0
        if not outline_obj or len(outline_obj.get("poly") or []) < 3:
            p = ref_path(cam)
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
            self._save(cam, {"status": "no_outline", "checked_at": time.time(), "fail_streak": 0, "reason": ""})
            return
        saved_ok = save_ref_from_frame(cam, outline_obj.get("frame"))
        st = {
            "status": "pending" if saved_ok else "no_ref",
            "ref_saved": outline_obj.get("saved"),
            "ref_frame": outline_obj.get("frame"),
            "poly": outline_obj["poly"],
            "dx_pct": 0.0, "dy_pct": 0.0, "shift_pct": 0.0, "max_shift_pct": 0.0, "rot_deg": 0.0,
            "checked_at": time.time(), "aligned_at": time.time(), "fail_streak": 0,
            "reason": "" if saved_ok else "reference frame not found on disk",
        }
        self._save(cam, st)

    def due(self, cam, now=None):
        now = time.time() if now is None else now
        with self.lock:
            return now >= self._next_check.get(cam, 0.0)

    def check_cam(self, cam, cur_bgr=None, force=False):
        """Run one alignment check for `cam` against its saved reference frame."""
        now = time.time()
        o = db.kv_get(f"outline:{cam}", None)
        if not o or len(o.get("poly") or []) < 3:
            st = {"status": "no_outline", "checked_at": now, "fail_streak": 0, "reason": ""}
            self._save(cam, st)
            with self.lock:
                self._next_check[cam] = now + CHECK_EVERY_S
            return st

        prev = self.get(cam) or {}
        if prev.get("ref_saved") != o.get("saved"):
            prev = {}
        rp = ensure_ref(cam, o)
        if not rp:
            st = {
                "status": "no_ref", "ref_saved": o.get("saved"), "ref_frame": o.get("frame"),
                "poly": o["poly"], "checked_at": now, "fail_streak": 0,
                "reason": "reference frame missing — re-save outline on a recent frame",
            }
            if prev.get("status") != "no_ref":
                self.log(f"align {cam}: reference frame {o.get('frame')} missing; cannot auto-align")
            self._save(cam, st)
            with self.lock:
                self._next_check[cam] = now + CHECK_EVERY_S
            return st

        ref_bgr = _load_bgr(rp)
        if ref_bgr is None:
            st = {**prev, "status": "no_ref", "ref_saved": o.get("saved"), "checked_at": now,
                  "reason": "failed to read reference image"}
            self._save(cam, st)
            with self.lock:
                self._next_check[cam] = now + CHECK_EVERY_S
            return st

        if cur_bgr is None:
            cur_bgr = _grab_live_bgr(cam)
        if cur_bgr is None:
            with self.lock:
                self._next_check[cam] = now + RETRY_EVERY_S
            return prev or {"status": "pending", "reason": "no live frame"}

        day_ok, day_why = is_daytime_frame(cur_bgr)
        if not day_ok:
            # Night / IR frame: hold the last verified daytime alignment without faulting
            with self.lock:
                self._next_check[cam] = now + CHECK_EVERY_S
            if prev:
                updated = dict(prev, checked_at=now, night_skipped=True, night_reason=day_why)
                self._save(cam, updated)
                return updated
            st = {
                "status": "ok", "ref_saved": o.get("saved"), "ref_frame": o.get("frame"),
                "poly": o["poly"], "dx_pct": 0.0, "dy_pct": 0.0, "shift_pct": 0.0, "max_shift_pct": 0.0,
                "rot_deg": 0.0, "checked_at": now, "aligned_at": None, "fail_streak": 0,
                "night_skipped": True, "night_reason": day_why,
                "reason": "waiting for daylight to verify alignment",
            }
            self._save(cam, st)
            return st

        res = align_image(ref_bgr, cur_bgr, o["poly"])
        if res["ok"]:
            prev_poly = prev.get("poly") if prev.get("status") in ("ok", "aligned") else None
            # Require 2-frame confirmation on sudden >2.5% jumps once we already have an accepted alignment
            if not force and prev_poly and _poly_diff_pct(prev_poly, res["poly"]) >= JUMP_CONFIRM_PCT:
                with self.lock:
                    pend = self._pending.get(cam)
                    if not pend or _poly_diff_pct(pend["poly"], res["poly"]) >= 1.5 or (now - pend["at"]) > 300:
                        self._pending[cam] = {"poly": res["poly"], "at": now}
                        self._next_check[cam] = now + 20.0
                        self.log(f"align {cam}: detected shift ({res['dx_pct']:+.1f}%, {res['dy_pct']:+.1f}%); confirming in 20 s")
                        return prev
                    self._pending.pop(cam, None)
            else:
                with self.lock:
                    self._pending.pop(cam, None)

            status = "aligned" if res["shift_pct"] >= SHIFT_REPORT_PCT else "ok"
            st = {
                "status": status,
                "ref_saved": o.get("saved"),
                "ref_frame": o.get("frame"),
                "poly": res["poly"],
                "dx_pct": res["dx_pct"],
                "dy_pct": res["dy_pct"],
                "shift_pct": res["shift_pct"],
                "max_shift_pct": res["max_shift_pct"],
                "rot_deg": res["rot_deg"],
                "visible_pct": res["visible_pct"],
                "inliers": res["inliers"],
                "good": res["good"],
                "ms": res["ms"],
                "checked_at": now,
                "aligned_at": now,
                "fail_streak": 0,
                "night_skipped": False,
                "reason": "" if status == "ok" else f"auto-aligned ({res['dx_pct']:+.1f}% X, {res['dy_pct']:+.1f}% Y, {res['inliers']} matches)",
            }
            changed = (prev.get("status") != status or
                       abs(float(prev.get("shift_pct") or 0) - res["shift_pct"]) >= 1.0)
            if changed:
                self.log(
                    f"align {cam}: {status} (dx={res['dx_pct']:+.1f}%, dy={res['dy_pct']:+.1f}%, "
                    f"shift={res['shift_pct']:.1f}%, rot={res['rot_deg']:+.1f}°, {res['inliers']}/{res['good']} matches, {res['ms']:.0f} ms)"
                )
            self._save(cam, st)
            with self.lock:
                self._next_check[cam] = now + CHECK_EVERY_S
            return st

        # Alignment failed on a daytime frame
        with self.lock:
            self._pending.pop(cam, None)
        streak = int(prev.get("fail_streak") or 0) + 1
        needed = 2 if res.get("moved_too_far") else FAIL_THRESHOLD
        if force or streak >= needed:
            st = {
                "status": "lost",
                "ref_saved": o.get("saved"),
                "ref_frame": o.get("frame"),
                "poly": prev.get("poly") or o["poly"],
                "dx_pct": res.get("dx_pct"),
                "dy_pct": res.get("dy_pct"),
                "shift_pct": res.get("shift_pct"),
                "max_shift_pct": res.get("max_shift_pct"),
                "rot_deg": res.get("rot_deg"),
                "visible_pct": res.get("visible_pct"),
                "inliers": res.get("inliers", 0),
                "good": res.get("good", 0),
                "ms": res.get("ms"),
                "checked_at": now,
                "aligned_at": prev.get("aligned_at"),
                "fail_streak": streak,
                "night_skipped": False,
                "reason": res.get("reason") or "could not align with reference frame",
            }
            if prev.get("status") != "lost":
                self.log(f"align {cam}: LOST ({st['reason']}); suppressing outside-walls alerts until re-aligned")
            self._save(cam, st)
            with self.lock:
                self._next_check[cam] = now + 180.0   # re-check every 3 min so recovery is fast if camera is re-aimed
            return st

        # First/second failure: keep last good alignment and retry shortly
        st = dict(prev) if prev else {"status": "ok", "ref_saved": o.get("saved"), "ref_frame": o.get("frame"), "poly": o["poly"]}
        st["checked_at"] = now
        st["fail_streak"] = streak
        st["last_error"] = res.get("reason") or "alignment failed"
        self.log(f"align {cam}: check failed ({streak}/{needed}): {st['last_error']}; retrying in {int(RETRY_EVERY_S)} s")
        self._save(cam, st)
        with self.lock:
            self._next_check[cam] = now + RETRY_EVERY_S
        return st

    def reanchor(self, cam):
        """Bake the auto-aligned outline onto the newest daytime frame as the new saved reference."""
        c = db.connect()
        o = db.kv_get(f"outline:{cam}", None, c)
        if not o or len(o.get("poly") or []) < 3:
            raise ValueError("no outline saved yet")
        rp = ensure_ref(cam, o)
        if not rp:
            raise ValueError("reference frame missing")
        ref_bgr = _load_bgr(rp)
        if ref_bgr is None:
            raise ValueError("failed to read reference image")
        # Pick the newest daytime collected frame (8am-5pm)
        target = None
        for r in c.execute("SELECT file, ts FROM frames WHERE camera=? AND source='continuous' AND deleted IS NULL ORDER BY ts DESC LIMIT 2000", (cam,)):
            t = datetime_local_hour(r["ts"])
            if 8 <= t < 17:
                p = os.path.join(config.FRAMES, r["file"])
                if os.path.exists(p):
                    target = r["file"]
                    break
        if not target:
            raise ValueError("no recent daytime frame available to re-anchor onto")
        cur_bgr = _load_bgr(os.path.join(config.FRAMES, target))
        if cur_bgr is None:
            raise ValueError("failed to read recent daytime frame")
        res = align_image(ref_bgr, cur_bgr, o["poly"])
        if not res["ok"]:
            raise ValueError(f"cannot align to {target}: {res.get('reason')}")
        new_o = {"poly": res["poly"], "saved": time.time(), "frame": target}
        db.kv_set(f"outline:{cam}", new_o, c)
        hist = db.kv_get("outline_history", [], c)
        hist.append({"cam": cam, "poly": res["poly"], "at": new_o["saved"], "reanchored": True})
        db.kv_set("outline_history", hist[-50:], c)
        c.commit()
        self.on_outline_saved(cam, new_o)
        return self.check_cam(cam, force=True)

    def summary(self):
        out = {}
        for cam, cc in config.cameras().items():
            if cc.get("role") == "yard":
                al = self.get(cam)
                if al:
                    out[cam] = {k: v for k, v in al.items() if k != "H"}
        return out


def datetime_local_hour(ts):
    from datetime import datetime
    return datetime.fromtimestamp(ts).astimezone().hour
