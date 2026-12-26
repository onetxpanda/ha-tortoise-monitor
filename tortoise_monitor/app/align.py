"""Automatic camera-shift compensation for the yard pen outline.

A mounted outdoor camera can slowly droop or get bumped on its bracket, causing
a fixed pixel polygon to drift off the real pen walls. This module keeps a copy
of the reference frame the outline was drawn on (in /data so it survives media
pruning), periodically registers a daytime live frame against that reference
using a two-stage hybrid matcher:
  1. Grid-distributed RootSIFT + USAC_MAGSAC homography (handles large pan/tilt/roll
     and prevents noisy grass/trees from starving structural keypoints).
  2. Two-stage masked Gradient-Magnitude ECC fallback (coarse Euclidean -> fine
     Homography on log-compressed Sobel edges; invariant to seasonal color and
     opposite morning/afternoon shadow polarity).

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
import math
import os
import threading
import time
import urllib.request

import numpy as np

from . import config, db

WORK_W = 1280
MIN_INLIERS = 12
MIN_INLIER_RATIO = 0.20
MIN_SPAN_X = 0.22
MIN_SPAN_Y = 0.18
ECC_MIN_CC = 0.32          # minimum gradient-edge ECC correlation to accept fallback
ECC_MIN_PROMINENCE = 0.08  # correlation must drop by at least this when shifted ±14px (proves sharp structural lock)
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
    return cv2.imread(path, cv2.IMREAD_COLOR)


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
        if not cv2.imwrite(part, im, [int(cv2.IMWRITE_JPEG_QUALITY), 90]):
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
    pix = np.round(pts * 100.0 + 100.0).astype(np.int32).reshape(-1, 1, 2)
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
        p0, p1, p2 = corners[i], corners[(i + 1) % 4], corners[(i + 2) % 4]
        signs.append((p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0]))
    return all(s > 0 for s in signs)


def _grid_rootsift(gray, mask, cols=6, rows=4, per_cell=160):
    """Spatially distributed RootSIFT so grass/foliage never starve rigid structures."""
    import cv2
    sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=0.025, edgeThreshold=12)
    kps = sift.detect(gray, mask)
    if not kps:
        return [], None
    h, w = gray.shape[:2]
    buckets = [[[] for _ in range(cols)] for _ in range(rows)]
    for kp in kps:
        cx = min(cols - 1, max(0, int(kp.pt[0] * cols / w)))
        cy = min(rows - 1, max(0, int(kp.pt[1] * rows / h)))
        buckets[cy][cx].append(kp)
    kept = []
    for r in range(rows):
        for c in range(cols):
            cell = buckets[r][c]
            cell.sort(key=lambda k: -k.response)
            kept.extend(cell[:per_cell])
    kps, desc = sift.compute(gray, kept)
    if desc is None or len(kps) == 0:
        return [], None
    desc = desc / (np.sum(desc, axis=1, keepdims=True) + 1e-7)
    desc = np.sqrt(desc).astype(np.float32)
    return kps, desc


def _grad_mag(bgr, w, h, sigma):
    import cv2
    im = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.log1p(np.hypot(gx, gy))
    return cv2.GaussianBlur(mag, (0, 0), sigma) if sigma > 0 else mag


def _eval_cc(e1, e2, W_mat, mask):
    import cv2
    warped = cv2.warpPerspective(e2, W_mat, (e1.shape[1], e1.shape[0]), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    m = mask > 0
    a = e1[m]
    b = warped[m]
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-6 else 0.0


def _ecc_prominence(e1, e2, W_mat, mask, delta=14.0):
    c0 = _eval_cc(e1, e2, W_mat, mask)
    offs = []
    for dx, dy in ((delta, 0.0), (-delta, 0.0), (0.0, delta), (0.0, -delta)):
        Wp = W_mat.copy()
        Wp[0, 2] += dx
        Wp[1, 2] += dy
        offs.append(_eval_cc(e1, e2, Wp, mask))
    return c0, c0 - max(offs)


def _ecc_fallback(ref_bgr, cur_bgr, work_w, work_h):
    """Two-stage masked Gradient-Magnitude ECC (coarse Euclidean -> fine Homography)."""
    import cv2
    cw, ch = 320, max(1, round(320 * work_h / work_w))
    fw, fh = 640, max(1, round(640 * work_h / work_w))
    mask_c = np.zeros((ch, cw), dtype=np.uint8)
    mask_c[int(ch * 0.08):int(ch * 0.96), int(cw * 0.04):int(cw * 0.96)] = 255
    mask_f = np.zeros((fh, fw), dtype=np.uint8)
    mask_f[int(fh * 0.08):int(fh * 0.96), int(fw * 0.04):int(fw * 0.96)] = 255

    e1c = _grad_mag(ref_bgr, cw, ch, 2.5)
    e2c = _grad_mag(cur_bgr, cw, ch, 2.5)
    win = cv2.createHanningWindow((cw, ch), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(e1c * (mask_c > 0) * win, e2c * (mask_c > 0) * win)
    inits = [np.eye(2, 3, dtype=np.float32)]
    if resp > 0.05 and abs(dx) < cw * 0.25 and abs(dy) < ch * 0.25:
        w0 = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
        inits.insert(0, w0)

    crit_c = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-4)
    best_cc, best_euc = -1.0, None
    for w_init in inits:
        try:
            cc, w_out = cv2.findTransformECC(e1c, e2c, w_init.copy(), cv2.MOTION_EUCLIDEAN, crit_c, inputMask=mask_c)
            if cc > best_cc:
                best_cc, best_euc = float(cc), w_out
        except cv2.error:
            pass
    if best_euc is None or best_cc < 0.20:
        return None, max(0.0, best_cc), 0.0

    sx, sy = fw / cw, fh / ch
    w_hom = np.vstack([best_euc, [0.0, 0.0, 1.0]]).astype(np.float32)
    S = np.diag([sx, sy, 1.0]).astype(np.float32)
    Sinv = np.diag([1.0 / sx, 1.0 / sy, 1.0]).astype(np.float32)
    w_hom = S @ w_hom @ Sinv
    w_hom /= w_hom[2, 2]

    e1f = _grad_mag(ref_bgr, fw, fh, 1.4)
    e2f = _grad_mag(cur_bgr, fw, fh, 1.4)
    crit_f = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    try:
        cc_f, w_hom = cv2.findTransformECC(e1f, e2f, w_hom, cv2.MOTION_HOMOGRAPHY, crit_f, inputMask=mask_f)
    except cv2.error:
        cc_f = best_cc

    c0, prom = _ecc_prominence(e1f, e2f, w_hom, mask_f, delta=14.0)
    cc_final = max(float(cc_f), c0)
    if cc_final < ECC_MIN_CC or prom < ECC_MIN_PROMINENCE:
        return None, cc_final, prom

    sx2, sy2 = work_w / fw, work_h / fh
    S2 = np.diag([sx2, sy2, 1.0]).astype(np.float32)
    S2inv = np.diag([1.0 / sx2, 1.0 / sy2, 1.0]).astype(np.float32)
    H = (S2 @ w_hom @ S2inv).astype(np.float64)
    H /= H[2, 2]
    return H, cc_final, prom


def _validate_and_warp(H, ref_poly, work_w, work_h, meta):
    """Apply strict geometric, area, visibility, and shift checks to a candidate homography."""
    import cv2
    if H is None or not np.all(np.isfinite(H)):
        return {"ok": False, "moved_too_far": False, "reason": "homography invalid", **meta}

    h0, h1, h2 = H[0], H[1], H[2]
    for (x, y) in ((0.0, 0.0), (work_w, 0.0), (work_w, work_h), (0.0, work_h), (work_w * 0.5, work_h * 0.5)):
        denom = float(h2[0] * x + h2[1] * y + h2[2])
        if denom <= 0.2:
            return {"ok": False, "moved_too_far": False, "reason": "degenerate projective warp", **meta}
        u = float(h0[0] * x + h0[1] * y + h0[2]) / denom
        v = float(h1[0] * x + h1[1] * y + h1[2]) / denom
        du_dx = (h0[0] - u * h2[0]) / denom
        du_dy = (h0[1] - u * h2[1]) / denom
        dv_dx = (h1[0] - v * h2[0]) / denom
        dv_dy = (h1[1] - v * h2[1]) / denom
        jdet = du_dx * dv_dy - du_dy * dv_dx
        if not (0.55 <= jdet <= 1.75):
            return {"ok": False, "moved_too_far": False, "reason": f"unrealistic warp scale ({jdet:.2f})", **meta}

    img_corners = np.float32([[0, 0], [work_w, 0], [work_w, work_h], [0, work_h]]).reshape(-1, 1, 2)
    w_corners = cv2.perspectiveTransform(img_corners, H).reshape(-1, 2)
    if not _corners_convex(w_corners):
        return {"ok": False, "moved_too_far": False, "reason": "inverted warp geometry", **meta}

    ref_arr = np.asarray(ref_poly, dtype=np.float32)
    pts_px = (ref_arr * np.array([work_w, work_h], dtype=np.float32)).reshape(-1, 1, 2)
    warped_px = cv2.perspectiveTransform(pts_px, H).reshape(-1, 2)
    warped_norm = warped_px / np.array([work_w, work_h], dtype=np.float32)

    ref_area = _poly_area(ref_arr.tolist())
    new_area = _poly_area(warped_norm.tolist())
    if ref_area <= 1e-6 or not (0.55 <= (new_area / ref_area) <= 1.75):
        return {"ok": False, "moved_too_far": False, "reason": "warped pen area out of bounds", **meta}

    dxy = warped_norm - ref_arr
    dx_pct = round(float(np.median(dxy[:, 0])) * 100.0, 2)
    dy_pct = round(float(np.median(dxy[:, 1])) * 100.0, 2)
    dists = np.hypot(dxy[:, 0], dxy[:, 1]) * 100.0
    shift_pct = round(float(np.median(dists)), 2)
    max_shift_pct = round(float(dists.max()), 2)
    rot_deg = round(math.degrees(math.atan2(float(H[1, 0]), float(H[0, 0]))), 2)
    vis_frac = _visible_fraction(warped_norm)

    base_info = {
        **meta,
        "dx_pct": dx_pct, "dy_pct": dy_pct,
        "shift_pct": shift_pct, "max_shift_pct": max_shift_pct,
        "rot_deg": rot_deg, "visible_pct": round(vis_frac * 100.0, 1),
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
    return {"ok": True, "moved_too_far": False, "poly": clamped, **base_info}


def align_image(ref_bgr, cur_bgr, ref_poly):
    """Register cur_bgr against ref_bgr and warp ref_poly (normalized [0..1] coords)."""
    import cv2
    t0 = time.time()
    rh, rw = ref_bgr.shape[:2]
    work_w = min(WORK_W, rw)
    work_h = max(1, round(work_w * rh / rw))
    im1 = cv2.resize(ref_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
    im2 = cv2.resize(cur_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)

    g1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(im2, cv2.COLOR_BGR2GRAY)
    mask = np.full((work_h, work_w), 255, dtype=np.uint8)
    mask[:max(1, int(work_h * 0.06)), :] = 0

    # Stage 1: Grid-distributed RootSIFT + USAC_MAGSAC
    sift_reason = "too few visual features"
    good_n, inl_n = 0, 0
    k1, d1 = _grid_rootsift(g1, mask)
    k2, d2 = _grid_rootsift(g2, mask)
    if d1 is not None and d2 is not None and len(k1) >= MIN_INLIERS and len(k2) >= MIN_INLIERS:
        bf = cv2.BFMatcher(cv2.NORM_L2)
        raw_matches = bf.knnMatch(d1, d2, k=2)
        best_by_train = {}
        for pair in raw_matches:
            if len(pair) == 2 and pair[0].distance < 0.82 * pair[1].distance:
                m = pair[0]
                prev = best_by_train.get(m.trainIdx)
                if prev is None or m.distance < prev.distance:
                    best_by_train[m.trainIdx] = m
        good = list(best_by_train.values())
        good_n = len(good)
        if good_n >= MIN_INLIERS:
            p1 = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            p2 = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
            H, inl = cv2.findHomography(p1, p2, method, 5.0, maxIters=4000, confidence=0.999)
            if H is not None and inl is not None and np.all(np.isfinite(H)):
                inl_mask = inl.ravel().astype(bool)
                inl_n = int(inl_mask.sum())
                ratio = inl_n / good_n
                if inl_n >= MIN_INLIERS and ratio >= MIN_INLIER_RATIO:
                    pts_in = p1[inl_mask, 0, :]
                    span_x = float(pts_in[:, 0].max() - pts_in[:, 0].min()) / work_w
                    span_y = float(pts_in[:, 1].max() - pts_in[:, 1].min()) / work_h
                    if span_x >= MIN_SPAN_X and span_y >= MIN_SPAN_Y:
                        meta = {"method": "rootsift", "inliers": inl_n, "good": good_n,
                                "ms": round((time.time() - t0) * 1000, 1)}
                        res = _validate_and_warp(H, ref_poly, work_w, work_h, meta)
                        if res["ok"] or res["moved_too_far"]:
                            return res
                        sift_reason = res["reason"]
                    else:
                        sift_reason = f"matches clustered ({span_x:.0%}x{span_y:.0%})"
                else:
                    sift_reason = f"low match consensus ({inl_n}/{good_n})"
            else:
                sift_reason = "homography failed"
        else:
            sift_reason = f"only {good_n} feature matches"

    # Stage 2: Masked Gradient-Magnitude ECC fallback (cross-season / opposite shadows)
    H_ecc, cc, prom = _ecc_fallback(ref_bgr, cur_bgr, work_w, work_h)
    ms = round((time.time() - t0) * 1000, 1)
    if H_ecc is not None:
        meta = {"method": "ecc", "inliers": inl_n, "good": good_n, "ecc_cc": round(cc, 3),
                "ecc_prom": round(prom, 3), "ms": ms}
        res = _validate_and_warp(H_ecc, ref_poly, work_w, work_h, meta)
        if res["ok"] or res["moved_too_far"]:
            return res
        return res

    return {"ok": False, "moved_too_far": False, "method": "none", "inliers": inl_n, "good": good_n,
            "ecc_cc": round(cc, 3), "ecc_prom": round(prom, 3), "ms": ms,
            "reason": f"{sift_reason}; edge cc={cc:.2f} (prom={prom:.2f})"}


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
        self._pending = {}      # cam -> {"poly": ..., "at": ts}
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
            prev_poly = prev.get("poly") if prev.get("status") in ("ok", "aligned") and prev.get("aligned_at") else None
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
            method = res.get("method", "rootsift")
            detail = (f"cc={res.get('ecc_cc')}" if method == "ecc"
                      else f"{res.get('inliers', 0)} matches")
            st = {
                "status": status,
                "method": method,
                "ref_saved": o.get("saved"),
                "ref_frame": o.get("frame"),
                "poly": res["poly"],
                "dx_pct": res["dx_pct"],
                "dy_pct": res["dy_pct"],
                "shift_pct": res["shift_pct"],
                "max_shift_pct": res["max_shift_pct"],
                "rot_deg": res["rot_deg"],
                "visible_pct": res["visible_pct"],
                "inliers": res.get("inliers", 0),
                "good": res.get("good", 0),
                "ecc_cc": res.get("ecc_cc"),
                "ecc_prom": res.get("ecc_prom"),
                "ms": res["ms"],
                "checked_at": now,
                "aligned_at": now,
                "fail_streak": 0,
                "night_skipped": False,
                "reason": "" if status == "ok" else f"auto-aligned via {method} ({res['dx_pct']:+.1f}% X, {res['dy_pct']:+.1f}% Y, {detail})",
            }
            changed = (prev.get("status") != status or
                       abs(float(prev.get("shift_pct") or 0) - res["shift_pct"]) >= 1.0 or
                       not prev.get("aligned_at"))
            if changed:
                self.log(
                    f"align {cam}: {status} [{method}] (dx={res['dx_pct']:+.1f}%, dy={res['dy_pct']:+.1f}%, "
                    f"shift={res['shift_pct']:.1f}%, rot={res['rot_deg']:+.1f}°, {detail}, {res['ms']:.0f} ms)"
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
                "method": res.get("method", "none"),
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
                "ecc_cc": res.get("ecc_cc"),
                "ecc_prom": res.get("ecc_prom"),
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
                self._next_check[cam] = now + 180.0
            return st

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
        target = None
        for r in c.execute("SELECT file, ts FROM frames WHERE camera=? AND source='continuous' AND deleted IS NULL ORDER BY ts DESC LIMIT 2000", (cam,)):
            if 8 <= datetime_local_hour(r["ts"]) < 17:
                if os.path.exists(os.path.join(config.FRAMES, r["file"])):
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
                    out[cam] = dict(al)
        return out


def datetime_local_hour(ts):
    from datetime import datetime
    return datetime.fromtimestamp(ts).astimezone().hour
