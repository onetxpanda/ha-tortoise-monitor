"""The add-on's page, through Home Assistant's ingress (Home Assistant does
the login). All paths are relative: ingress serves the page under a prefix."""
import io, json, os, re, shutil, threading, time, traceback
from datetime import datetime, timedelta
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

from PIL import Image

from . import collect, config, db, passes, retention, rules, servers
from .logbuf import logs


def when(ts):
    return rules.local(ts).strftime("%a %d %b %H:%M")


def item_json(x, revs, anns=None, cls_filter=None, pool_cand=None):
    r = revs.get(x["file"])
    fa = (anns or {}).get(x["file"]) or {}
    ann_out = {k: {"box": json.loads(v["box"]) if v["box"] else None, "source": v["source"]} for k, v in fa.items()}
    ep = dict(x.get("extra_preds") or {})
    if pool_cand and "pool" not in ep:
        ep["pool"] = pool_cand
    return {"file": x["file"], "cam": x["cam"], "camName": cam_name(x["cam"]), "ts": x["ts"], "when": when(x["ts"]),
            "size": x["size"], "cands": x["cands"], "hint": x.get("hint"),
            "why": ("Verify soaking pool box (tortoise label is preserved untouched)" if cls_filter == "pool" else rules.why(x)),
            "classes": rules.classes(x["cam"]), "extra_preds": ep, "annotations": ann_out,
            "review": {"verdict": r["verdict"], "box": json.loads(r["box"]) if r["box"] else None} if r else None}


def cam_name(cam):
    return {"yard": "Yard", "house": "House", "pool": "Soaking Pool"}.get(rules.role(cam), cam)


def hull(pts):
    pts = sorted(set(pts))
    if len(pts) < 3:
        return pts
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


class Site:
    def __init__(self, F, detection, sched, log=print):
        self.F, self.detection, self.sched, self.log = F, detection, sched, log
        site = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, body, ctype="application/json", cache=False):
                if isinstance(body, (dict, list)):
                    body = json.dumps(body).encode()
                elif isinstance(body, str):
                    body = body.encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
                self.end_headers(); self.wfile.write(body)

            def do_GET(self):
                try:
                    site.get(self)
                except (ValueError, KeyError) as e:
                    self.send(400, {"error": str(e)})
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as e:
                    traceback.print_exc(); self.send(500, {"error": str(e)})

            def do_POST(self):
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    site.post(self, urlparse(self.path).path, json.loads(self.rfile.read(n) or b"{}"))
                except (ValueError, KeyError) as e:
                    self.send(400, {"error": str(e)})
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as e:
                    traceback.print_exc(); self.send(500, {"error": str(e)})

        self.httpd = ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("TM_WEB_PORT", "8099"))), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    # ---------------- helpers ----------------
    def frame_path(self, f):
        r = db.connect().execute("SELECT file FROM frames WHERE file=? AND deleted IS NULL", (f,)).fetchone()
        if not r:
            raise ValueError("unknown frame")
        return os.path.join(config.FRAMES, r["file"])

    def review_state(self, cam, first=None, cls_filter=None):
        F = self.F; F.refresh()
        c = db.connect(); revs = rules.reviews(c); anns = rules.annotations(c)
        if cls_filter and cam:
            # Extra-class verification queue (e.g. cls=pool on yard_camera): never modifies tortoise reviews
            q = [x for x in F.frames.values()
                 if x["cam"] == cam and not x["snap"] and x["file"] in revs
                 and revs[x["file"]]["verdict"] in ("tortoise", "none")
                 and cls_filter not in (anns.get(x["file"]) or {})]
            q.sort(key=lambda x: -x["ts"])
            item = F.frames.get(first) if first else (q[0] if q else None)
            after = next((x["file"] for x in q if item is None or x["file"] != item["file"]), None)
            pool_cand = None
            if item and cls_filter == "pool":
                # Check if prelabeler saved a weak candidate for this frame
                pr = c.execute("SELECT dets FROM preds WHERE file=? ORDER BY at DESC LIMIT 1", (item["file"],)).fetchone()
                if pr:
                    for d in json.loads(pr["dets"]):
                        if len(d) > 2 and d[2] == 1:
                            pool_cand = [d[0], d[1]]; break
            cov = rules._coverage_counts(F.frames, revs)
            keep = rules.asked(F.frames, revs, cov=cov)
            return {"counts": rules.counts(F.frames, revs, keep=keep), "remaining": len(q), "cls": cls_filter,
                    "item": item_json(item, revs, anns, cls_filter=cls_filter, pool_cand=pool_cand) if item else None, "after": after}
        cov = rules._coverage_counts(F.frames, revs)
        keep = rules.asked(F.frames, revs, cov=cov)
        q = rules.queue(F.frames, revs, cam or None, keep=keep, cov=cov)
        item = F.frames.get(first) if first else (q[0] if q else None)
        after = None
        if item is not None:
            rest = [x for x in q if x["file"] != item["file"]]
            after = rest[0]["file"] if rest else None
        return {"counts": rules.counts(F.frames, revs, keep=keep), "remaining": len(q), "cls": None,
                "item": item_json(item, revs, anns) if item else None, "after": after}

    def outline_state(self, cam):
        if not rules.outlined(cam):
            raise ValueError("only the yard camera has an outline")
        F = self.F; F.refresh(); c = db.connect()
        o = db.kv_get(f"outline:{cam}", None, c)
        seen, frames = set(), []
        for r in c.execute("SELECT file, ts, w, h FROM frames WHERE camera=? AND source='continuous' AND deleted IS NULL ORDER BY ts DESC LIMIT 4000", (cam,)):
            t = rules.local(r["ts"]); key = t.strftime("%Y-%m-%d %H")
            if 8 <= t.hour < 17 and key not in seen:
                seen.add(key); frames.append({"file": r["file"], "when": when(r["ts"]), "size": [r["w"], r["h"]]})
            if len(frames) >= 36:
                break
        revs = rules.reviews(c); ctx = rules.context(revs, F.frames)
        feet = [tuple(round(v, 4) for v in rules.foot(b, x["size"])) for x in F.frames.values()
                if x["cam"] == cam and not x["snap"] for lab, b, _ in [rules.final(x, revs.get(x["file"]), ctx)] if lab == "pos"]
        return {"cam": cam, "camName": cam_name(cam), "outline": o, "alignment": self.detection.aligner.get(cam, c),
                "frames": frames, "size": frames[0]["size"] if frames else None,
                "suggestion": [list(p) for p in hull(feet)] if len(feet) >= 3 else None, "feet": len(feet),
                "feet_pts": feet[::max(1, len(feet) // 1500)]}

    def heatmap_state(self, cam, day=None):
        """Where he was on one day: every sighting's point (fractions of the frame)
        with its time, over a frame of that day. The yard uses his foot point (the
        bottom centre of his box, as the walls do); the house uses the centre of
        his box. The days with sightings come from the hourly cycle counts (as
        many as there are detection rows)."""
        if cam not in config.cameras():
            raise ValueError("unknown camera")
        c = db.connect()
        days = {}
        for r in c.execute("SELECT hour, seen FROM cycles WHERE camera=? AND seen > 0 AND hour >= ? ORDER BY hour DESC",
                           (cam, time.time() - 91 * 86400)):
            d = rules.local(r["hour"]).strftime("%Y-%m-%d")
            days[d] = days.get(d, 0) + r["seen"]
        day_list = [{"day": d, "n": n} for d, n in sorted(days.items(), reverse=True)]
        if day is not None and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
            raise ValueError("bad day")
        day = day or (day_list[0]["day"] if day_list else rules.local(time.time()).strftime("%Y-%m-%d"))
        d0 = datetime.strptime(day, "%Y-%m-%d")
        start, end = d0.timestamp(), (d0 + timedelta(days=1)).timestamp()     # local midnights
        rows = c.execute("SELECT ts, fx, fy, box, w, h, place FROM detections WHERE camera=? AND ts >= ? AND ts < ? ORDER BY ts",
                         (cam, start, end)).fetchall()
        if rules.role(cam) == "house":
            def point(r):
                b = json.loads(r["box"])
                return (b[0] + b[2]) / 2 / r["w"], (b[1] + b[3]) / 2 / r["h"]
        else:
            def point(r):
                return r["fx"], r["fy"]
        every = float(config.options().get("detect_every_s", 5))
        seen_s, places = 0.0, {}
        for i, r in enumerate(rows):   # time in view: the gap to the next sighting, at most two cycles
            gap = rows[i + 1]["ts"] - r["ts"] if i + 1 < len(rows) else every
            seen_s += min(max(gap, 0.0), 2 * every)
            places[r["place"] or "seen"] = places.get(r["place"] or "seen", 0) + 1
        # The background: that day's frame nearest 1 pm; else the newest daytime
        # frame (8 am to 5 pm), else the newest there is.
        noon = start + 13 * 3600
        fr = c.execute("SELECT file, ts, w, h FROM frames WHERE camera=? AND source='continuous' AND deleted IS NULL AND ts >= ? AND ts < ? "
                       "AND w IS NOT NULL ORDER BY ABS(ts - ?) LIMIT 1", (cam, start, end, noon)).fetchone()
        if not fr:
            newest = c.execute("SELECT file, ts, w, h FROM frames WHERE camera=? AND source='continuous' AND deleted IS NULL AND w IS NOT NULL "
                               "ORDER BY ts DESC LIMIT 2000", (cam,)).fetchall()
            fr = next((r for r in newest if 8 <= rules.local(r["ts"]).hour < 17), newest[0] if newest else None)
        if fr:
            size = [fr["w"], fr["h"]]
        else:      # no frame kept: the size the detector saw
            d = c.execute("SELECT w, h FROM detections WHERE camera=? AND w IS NOT NULL ORDER BY ts DESC LIMIT 1", (cam,)).fetchone()
            size = [d["w"], d["h"]] if d else None
        today_str = rules.local(time.time()).strftime("%Y-%m-%d")
        hm_poly = (rules.effective_outline(cam, c) if day == today_str else rules.outline(cam, c)) if rules.outlined(cam) else None
        return {"cam": cam, "camName": cam_name(cam), "role": rules.role(cam), "days": day_list, "day": day,
                "points": [[*(round(v, 4) for v in point(r)), round(r["ts"] - start), r["place"]] for r in rows],
                "every": every, "seen_s": round(seen_s), "places": places,
                "first": rows[0]["ts"] if rows else None, "last": rows[-1]["ts"] if rows else None,
                "frame": {"file": fr["file"], "when": when(fr["ts"]), "same_day": start <= fr["ts"] < end} if fr else None,
                "size": size, "outline": hm_poly}

    def run_json(self, c, r, revs, datasets=None):
        d = dict(r); d.pop("items", None)
        for k in ("config", "counts", "result", "progress"):
            d[k] = json.loads(d[k]) if d[k] else None
        d["camName"] = cam_name(d["camera"])
        if d["status"] == "proposed":
            d["counts"] = datasets[d["camera"]] if datasets and d["camera"] in datasets else rules.dataset(self.F.frames, revs, d["camera"])[1]
        if d["status"] in ("proposed", "approved"):
            d["estimate"] = servers.estimate(c, d, d["config"], d["counts"])
        m = db.kv_get(f"model:{d['camera']}", None, c)
        d["in_use"] = bool(m and m["run"] == d["id"])
        srv = c.execute("SELECT name FROM servers WHERE id=?", (d["server"],)).fetchone() if d.get("server") else None
        d["server_name"] = srv["name"] if srv else None
        return d

    def runs_state(self):
        self.F.refresh(); c = db.connect(); revs = rules.reviews(c)
        ss = servers.servers(c)
        datasets = {cam: rules.dataset(self.F.frames, revs, cam, c)[1] for cam in config.cameras()}
        tests = {}
        for cam, k in datasets.items():
            tests[cam] = {"camName": cam_name(cam), **{x: k[x] for x in (
                "split", "test_days", "test_fixed", "test_since_run", "test", "test_pos", "test_neg", "test_night_pos", "test_night_neg",
                "test_spots", "spots", "test_events", "test_in_use_trained", "test_in_use", "test_snaps_unused", "in_use_run")}}
        return {"runs": [self.run_json(c, r, revs, datasets) for r in c.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 50")],
                "servers": [{"name": s["name"], "online": s["online"], "gpus": len((s["info"] or {}).get("gpus") or [])} for s in ss],
                "tests": tests}

    def _nearest_clean_frame(self, c, cam, ts, window=30.0):
        if ts is None:
            return None
        r = c.execute(
            "SELECT file FROM frames WHERE camera=? AND deleted IS NULL AND ts BETWEEN ? AND ? "
            "ORDER BY ABS(ts - ?) LIMIT 1",
            (cam, ts - window, ts + window, ts),
        ).fetchone()
        return r["file"] if r else None

    def _result_meta(self, c, cam, kind, name=None):
        if kind == "outside":
            if not name or not re.fullmatch(r"[\w.\-]+\.jpg", name) or not name.startswith(cam + "-"):
                raise ValueError("bad outside snapshot name")
            ts = float(name[len(cam) + 1:-4])
            raw_jpg = os.path.join(config.LIVE, "outside", "raw", name)
            raw_meta = os.path.join(config.LIVE, "outside", "raw", name[:-4] + ".json")
        elif kind == "last":
            raw_jpg = os.path.join(config.LIVE, "raw", f"{cam}.jpg")
            raw_meta = os.path.join(config.LIVE, "raw", f"{cam}.json")
            ts = None
        else:
            raise ValueError("bad kind")
        meta = None
        if os.path.exists(raw_meta):
            try:
                with open(raw_meta) as f:
                    meta = json.load(f)
                ts = meta.get("ts", ts)
            except Exception:
                meta = None
        if meta is None:
            if ts is not None:
                r = c.execute(
                    "SELECT ts, run, score, box, w, h FROM detections WHERE camera=? AND ts BETWEEN ? AND ? "
                    "ORDER BY ABS(ts - ?) LIMIT 1",
                    (cam, ts - 5.0, ts + 5.0, ts),
                ).fetchone()
            else:
                r = c.execute(
                    "SELECT ts, run, score, box, w, h FROM detections WHERE camera=? ORDER BY ts DESC LIMIT 1",
                    (cam,),
                ).fetchone()
            if r:
                ts = r["ts"]
                meta = {"ts": r["ts"], "run": r["run"], "score": r["score"],
                        "box": json.loads(r["box"]) if r["box"] else None,
                        "det_w": r["w"], "det_h": r["h"]}
        return ts, raw_jpg, raw_meta, meta

    def _import_result_frame(self, c, cam, kind, name=None):
        ts, raw_jpg, _raw_meta, meta = self._result_meta(c, cam, kind, name)
        box = meta.get("box") if meta else None
        if os.path.exists(raw_jpg):
            ts_val = ts or time.time()
            rel = f"{cam}/results/{name}" if kind == "outside" else f"{cam}/results/{cam}-{ts_val:.0f}.jpg"
            dst = os.path.join(config.FRAMES, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(dst):
                shutil.copy2(raw_jpg, dst + ".part")
                os.replace(dst + ".part", dst)
            with Image.open(dst) as im:
                w, h = im.size
            sz = os.path.getsize(dst)
            c.execute(
                "INSERT OR IGNORE INTO frames(file, camera, ts, source, w, h, bytes, added) VALUES (?,?,?,?,?,?,?,?)",
                (rel, cam, ts_val, "result", w, h, sz, time.time()),
            )
            c.execute("UPDATE frames SET deleted=NULL, deleted_why=NULL WHERE file=?", (rel,))
            scaled_box = None
            if box and len(box) == 4:
                dw = (meta.get("det_w") or w) if meta else w
                dh = (meta.get("det_h") or h) if meta else h
                sx, sy = (w / dw if dw else 1.0), (h / dh if dh else 1.0)
                scaled_box = [round(box[0] * sx, 1), round(box[1] * sy, 1), round(box[2] * sx, 1), round(box[3] * sy, 1)]
                run_id = (meta.get("run") if meta else None) or (db.kv_get(f"model:{cam}", None, c) or {}).get("run")
                score = float(meta.get("score") or 0.5) if meta else 0.5
                if run_id is not None:
                    c.execute(
                        "INSERT OR REPLACE INTO preds(file, run, dets, at) VALUES (?,?,?,?)",
                        (rel, int(run_id), json.dumps([[score, scaled_box]]), time.time()),
                    )
            return rel, scaled_box
        existing = self._nearest_clean_frame(c, cam, ts)
        if not existing:
            raise ValueError("No clean unannotated frame available for this snapshot")
        return existing, box

    def _remove_result_files(self, cam, kind, name=None):
        paths = []
        if kind == "outside":
            if not name or not re.fullmatch(r"[\w.\-]+\.jpg", name) or not name.startswith(cam + "-"):
                raise ValueError("bad outside snapshot name")
            d = os.path.join(config.LIVE, "outside")
            paths = [os.path.join(d, name), os.path.join(d, "raw", name), os.path.join(d, "raw", name[:-4] + ".json")]
        elif kind == "last":
            paths = [os.path.join(config.LIVE, f"{cam}.jpg"),
                     os.path.join(config.LIVE, "raw", f"{cam}.jpg"),
                     os.path.join(config.LIVE, "raw", f"{cam}.json")]
        for p in paths:
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass

    def results_state(self, cam):
        c = db.connect(); now = time.time()
        first = now - 86400; first -= first % 3600
        hours = []
        rows = {r["hour"]: r for r in c.execute("SELECT * FROM cycles WHERE camera=? AND hour>=?", (cam, first))}
        for i in range(25):
            h = first + i * 3600; r = rows.get(h)
            hours.append({"start": h, "label": rules.local(h).strftime("%H"), "n": r["n"] if r else 0,
                          "seen": r["seen"] if r else 0, "outside": r["outside"] if r else 0, "bad": r["bad"] if r else 0})
        outs = []
        d = os.path.join(config.LIVE, "outside")
        if os.path.isdir(d):
            names = [n for n in sorted(os.listdir(d), reverse=True) if n.endswith(".jpg") and n.startswith(cam + "-")][:60]
            for name in names:
                ts = float(name[len(cam) + 1:-4])
                has_raw = os.path.exists(os.path.join(d, "raw", name))
                can_train = has_raw or (self._nearest_clean_frame(c, cam, ts) is not None)
                outs.append({"name": name, "when": when(ts), "can_train": can_train})
        has_snap = os.path.exists(os.path.join(config.LIVE, f"{cam}.jpg"))
        snap_can_train = False
        if has_snap:
            if os.path.exists(os.path.join(config.LIVE, "raw", f"{cam}.jpg")):
                snap_can_train = True
            else:
                r = c.execute("SELECT ts FROM detections WHERE camera=? ORDER BY ts DESC LIMIT 1", (cam,)).fetchone()
                snap_can_train = r is not None and (self._nearest_clean_frame(c, cam, r["ts"]) is not None)
        return {"cam": cam, "camName": cam_name(cam), "role": rules.role(cam), "model": db.kv_get(f"model:{cam}", None, c),
                "outline": bool(rules.outline(cam, c)), "hours": hours, "outside": outs,
                "unusable": self.detection.status()["cameras"].get(cam, {}).get("unusable"),
                "has_snapshot": has_snap, "snapshot_can_train": snap_can_train}

    def dataset_state(self, cam, source="all", label="all", sort="newest", page=1, limit=48, pool_filter="all"):
        if cam not in config.cameras():
            raise ValueError("unknown camera")
        self.F.refresh()
        c = db.connect()
        revs = rules.reviews(c)
        anns = rules.annotations(c)
        ctx = rules.context(revs, self.F.frames)
        limit = max(12, min(100, int(limit or 48)))
        page = max(1, int(page or 1))
        rows = []
        counts = {"training": 0, "pos": 0, "neg": 0, "skip": 0, "uncertain": 0, "human": 0, "auto": 0}
        pool_counts = {"pos": 0, "neg": 0, "you": 0, "prelabel": 0, "missing": 0}
        has_pool_cls = "pool" in rules.classes(cam)[1:]
        for x in self.F.frames.values():
            if x["cam"] != cam:
                continue
            rev = revs.get(x["file"])
            lab, box, src = rules.final(x, rev, ctx)
            if lab == "unused":
                continue
            human = rev is not None
            fa = anns.get(x["file"]) or {}
            pa = fa.get("pool")
            if lab in ("pos", "neg"):
                counts["training"] += 1
                counts[lab] += 1
                if human:
                    counts["human"] += 1
                else:
                    counts["auto"] += 1
                if has_pool_cls:
                    if not pa:
                        pool_counts["missing"] += 1
                    else:
                        pool_counts["pos" if pa["box"] else "neg"] += 1
                        pool_counts["you" if pa["source"] == "you" else "prelabel"] += 1
            elif lab in ("skip", "uncertain"):
                counts[lab] += 1
            if label == "all":
                if lab not in ("pos", "neg"):
                    continue
            elif lab != label:
                continue
            if source == "human" and not human:
                continue
            if source == "auto" and human:
                continue
            if has_pool_cls and pool_filter != "all":
                if pool_filter == "missing" and pa is not None:
                    continue
                if pool_filter == "prelabel" and (not pa or pa["source"] != "prelabel"):
                    continue
                if pool_filter == "you" and (not pa or pa["source"] != "you"):
                    continue
                if pool_filter == "none" and (not pa or pa["box"] is not None):
                    continue
            rows.append((x, lab, box, src, human, fa))
        rows.sort(key=lambda r: r[0]["ts"], reverse=(sort != "oldest"))
        total = len(rows)
        pages = max(1, (total + limit - 1) // limit)
        page = min(page, pages)
        start = (page - 1) * limit
        items = []
        for x, lab, box, src, human, fa in rows[start:start + limit]:
            ann_out = {k: {"box": json.loads(v["box"]) if v["box"] else None, "source": v["source"]} for k, v in fa.items()}
            items.append({
                "file": x["file"],
                "ts": x["ts"],
                "when": when(x["ts"]),
                "size": x["size"],
                "label": lab,
                "box": box,
                "annotations": ann_out,
                "source": src or ("you" if human else "auto"),
                "human": human,
                "score": round(x["m"], 2) if x["m"] is not None else round(x["s"], 2),
            })
        return {
            "cam": cam,
            "camName": cam_name(cam),
            "classes": rules.classes(cam),
            "source": source,
            "label": label,
            "pool": pool_filter,
            "sort": sort,
            "page": page,
            "pages": pages,
            "limit": limit,
            "total": total,
            "counts": counts,
            "pool_counts": pool_counts if has_pool_cls else None,
            "coverage": rules.coverage_grid(self.F.frames, revs, cam, c),
            "items": items,
        }

    def overview(self):
        self.F.refresh(); c = db.connect(); revs = rules.reviews(c)
        k = rules.counts(self.F.frames, revs)
        cams = {}
        targets = servers.label_targets(c)
        for cam in config.cameras():
            n = c.execute("SELECT COUNT(*), COALESCE(SUM(ts > ?), 0), MAX(CASE WHEN source='continuous' THEN ts END) FROM frames WHERE camera=? AND deleted IS NULL",
                          (time.time() - 86400, cam)).fetchone()
            waiting = sum(1 for r in targets if r["camera"] == cam)
            cams[cam] = {"name": cam_name(cam), "role": rules.role(cam), "collected": n[0], "collected_24h": n[1], "newest": n[2],
                         "waiting_first_pass": waiting, "counts": k.get(cam, {}), "outline": db.kv_get(f"outline:{cam}", None, c) if rules.outlined(cam) else None,
                         "alignment": self.detection.aligner.get(cam, c) if rules.outlined(cam) else None,
                         "model": db.kv_get(f"model:{cam}", None, c)}
        runs = [dict(r) for r in c.execute("SELECT id, camera, status, config, progress FROM runs WHERE status IN ('proposed','approved','running') ORDER BY id DESC")]
        for r in runs:
            cfg = json.loads(r.pop("config") or "{}"); r["device"] = cfg.get("device", "cpu")
            r["progress"] = json.loads(r["progress"]) if r["progress"] else None
        ss = servers.servers(c)
        label = c.execute("SELECT status, progress, server FROM jobs WHERE kind='label' ORDER BY id DESC LIMIT 1").fetchone()
        return {"version": config.version(), "cams": cams,
                "runs": {"proposed": [r for r in runs if r["status"] == "proposed"], "approved": [r for r in runs if r["status"] == "approved"],
                         "running": [r for r in runs if r["status"] == "running"]},
                "servers": [{"id": s["id"], "name": s["name"], "online": s["online"], "version": (s["info"] or {}).get("version"),
                             "detect": s["settings"].get("detect", "cpu")} for s in ss],
                "jobs": self.sched.status(label), "detection": self.detection.status(), "storage": retention.state}

    # ---------------- GET ----------------
    def get(self, h):
        u = urlparse(h.path); p = u.path; q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if p in ("/", "/index.html"):
            with open(os.path.join(config.WEB, "index.html"), "rb") as f:
                return h.send(200, f.read(), "text/html; charset=utf-8")
        if p == "/app.js":     # the React UI, built from web/src at image build time
            with open(os.path.join(config.WEB, "app.js"), "rb") as f:
                return h.send(200, f.read(), "text/javascript; charset=utf-8")
        if p == "/img":
            im = Image.open(self.frame_path(q["f"])); w = int(q.get("w", 1600))
            if im.width > w:
                im.draft("RGB", (w, w * im.height // im.width))
                im = im.convert("RGB").resize((w, round(w * im.height / im.width)), Image.LANCZOS)
            buf = io.BytesIO(); im.convert("RGB").save(buf, "JPEG", quality=85)
            return h.send(200, buf.getvalue(), "image/jpeg", cache=True)
        if p == "/crop":
            im = Image.open(self.frame_path(q["f"])).convert("RGB")
            x, y, s, w = (int(float(q[k])) for k in ("x", "y", "s", "w"))
            im = im.crop((x, y, x + s, y + s)).resize((w, w), Image.LANCZOS)
            buf = io.BytesIO(); im.save(buf, "JPEG", quality=88)
            return h.send(200, buf.getvalue(), "image/jpeg", cache=True)
        if p == "/live":
            name = q.get("name", "last.jpg")
            if not re.fullmatch(r"(outside/)?[\w.\-]+\.jpg", name):
                raise ValueError("bad name")
            path = os.path.join(config.LIVE, name)
            if not os.path.exists(path):
                return h.send(404, {"error": "no picture yet"})
            with open(path, "rb") as f:
                return h.send(200, f.read(), "image/jpeg")
        routes = {
            "/api/overview": lambda: self.overview(),
            "/api/review": lambda: self.review_state(q.get("cam"), q.get("first"), q.get("cls")),
            "/api/dataset": lambda: self.dataset_state(
                q["cam"], q.get("source", "all"), q.get("label", "all"),
                q.get("sort", "newest"), int(q.get("page", "1")), int(q.get("limit", "48")),
                q.get("pool", "all"),
            ),
            "/api/outline": lambda: self.outline_state(q["cam"]),
            "/api/runs": lambda: self.runs_state(),
            "/api/results": lambda: self.results_state(q["cam"]),
            "/api/heatmap": lambda: self.heatmap_state(q["cam"], q.get("day")),
            "/api/live": lambda: self.detection.status(),
            "/api/servers": lambda: {"servers": servers.servers(), "install": servers.install_command(),
                                     "pair_expires": servers.pair_code()["expires"], "main": (servers.main_detector() or {}).get("id"),
                                     "version": config.version()},
            "/api/storage": lambda: self.storage(),
        }
        if p in routes:
            return h.send(200, routes[p]())
        m = re.fullmatch(r"/api/runs/(\d+)/log", p)
        if m:
            r = db.connect().execute("SELECT progress, result FROM jobs WHERE run=? ORDER BY id DESC LIMIT 1", (int(m.group(1)),)).fetchone()
            pr = json.loads(r["progress"]) if r and r["progress"] else {}
            res = json.loads(r["result"]) if r and r["result"] else {}
            return h.send(200, {"log": res.get("log") or pr.get("log") or ""})
        m = re.fullmatch(r"/api/jobs/(collect|label|pass)/log", p)
        if m:
            return h.send(200, {"log": "\n".join(logs(m.group(1)))})
        return h.send(404, {"error": "not found"})

    def storage(self):
        c = db.connect()
        dels = [dict(r) for r in c.execute("SELECT * FROM deletions ORDER BY at DESC LIMIT 30")]
        return {"state": retention.state, "limit": config.options().get("prune_at_percent", 95), "deletions": dels,
                "frames": c.execute("SELECT COUNT(*) FROM frames WHERE deleted IS NULL").fetchone()[0],
                "protected": len(rules.protected_files(c))}

    # ---------------- POST ----------------
    def post(self, h, p, body):
        F = self.F
        if p == "/api/prelabel/pool":
            res = passes.prelabel_pool(body.get("cam") or "yard_camera", self.log)
            return h.send(200, res)
        if p == "/api/review":
            F.refresh()
            x = F.frames.get(body.get("file"))
            if not x:
                raise ValueError("unknown frame")
            W, H = x["size"]
            def _clamp_box(raw):
                b = [float(v) for v in raw]
                b = [max(0, min(W, min(b[0], b[2]))), max(0, min(H, min(b[1], b[3]))), max(0, min(W, max(b[0], b[2]))), max(0, min(H, max(b[1], b[3])))]
                if b[2] - b[0] < 4 or b[3] - b[1] < 4:
                    raise ValueError("box too small")
                return [round(v) for v in b]
            cls_only = body.get("cls")
            c = db.connect()
            if cls_only:
                verdict = body.get("verdict")
                if verdict == "tortoise":
                    abox = _clamp_box(body["box"])
                    c.execute("INSERT OR REPLACE INTO annotations VALUES (?,?,?,?,?)", (x["file"], cls_only, json.dumps(abox), "you", time.time()))
                elif verdict == "none":
                    c.execute("INSERT OR REPLACE INTO annotations VALUES (?,?,?,?,?)", (x["file"], cls_only, None, "you", time.time()))
                elif verdict != "skip":
                    raise ValueError("bad verdict")
                c.commit()
                return h.send(200, self.review_state(body.get("cam"), cls_filter=cls_only))
            verdict = body.get("verdict"); shown = [cd[1] for cd in x["cands"] if cd[0] >= rules.NEG]; box = None
            if verdict == "tortoise":
                box = _clamp_box(body["box"]); rejected = [s for s in shown if rules.iou(s, box) < 0.3]
            elif verdict == "none":
                rejected = shown
            elif verdict == "skip":
                rejected = []
            else:
                raise ValueError("bad verdict")
            c.execute("INSERT OR REPLACE INTO reviews VALUES (?,?,?,?,?)", (x["file"], verdict, json.dumps(box) if box else None, json.dumps(rejected), time.time()))
            extra = body.get("extra")
            if isinstance(extra, dict):
                now_ts = time.time()
                for cname, raw_b in extra.items():
                    if cname in rules.classes(x["cam"])[1:]:
                        eb = _clamp_box(raw_b) if raw_b else None
                        c.execute("INSERT OR REPLACE INTO annotations VALUES (?,?,?,?,?)", (x["file"], cname, json.dumps(eb) if eb else None, "you", now_ts))
            c.commit()
            return h.send(200, self.review_state(body.get("cam")))
        if p == "/api/undo":
            c = db.connect(); cam = body.get("cam"); cls_only = body.get("cls")
            if cls_only:
                for r in c.execute("SELECT file FROM annotations WHERE cls=? AND source='you' ORDER BY at DESC", (cls_only,)).fetchall():
                    x = F.frames.get(r["file"])
                    if x and (not cam or x["cam"] == cam):
                        c.execute("DELETE FROM annotations WHERE file=? AND cls=?", (r["file"], cls_only)); c.commit()
                        return h.send(200, self.review_state(cam, first=r["file"], cls_filter=cls_only))
                return h.send(200, self.review_state(cam, cls_filter=cls_only))
            for r in c.execute("SELECT file FROM reviews ORDER BY at DESC").fetchall():
                x = F.frames.get(r["file"])
                if x and (not cam or x["cam"] == cam):
                    c.execute("DELETE FROM reviews WHERE file=?", (r["file"],)); c.commit()
                    return h.send(200, self.review_state(cam, first=r["file"]))
            return h.send(200, self.review_state(cam))
        if p == "/api/outline":
            cam = body["cam"]
            if not rules.outlined(cam):
                raise ValueError("only the yard camera has an outline")
            poly = [[round(min(1, max(0, float(a))), 5), round(min(1, max(0, float(b))), 5)] for a, b in body.get("poly") or []]
            if poly and len(poly) < 3:
                raise ValueError("an outline needs at least 3 points")
            c = db.connect()
            saved_obj = {"poly": poly, "saved": time.time(), "frame": body.get("frame")} if poly else None
            db.kv_set(f"outline:{cam}", saved_obj, c)
            hist = db.kv_get("outline_history", [], c); hist.append({"cam": cam, "poly": poly, "at": time.time()})
            db.kv_set("outline_history", hist[-50:], c); c.commit()
            self.detection.aligner.on_outline_saved(cam, saved_obj)
            if saved_obj:
                threading.Thread(target=lambda: (self.detection.aligner.check_cam(cam, force=True), self.detection.publish()), daemon=True).start()
            else:
                self.detection.publish()
            return h.send(200, self.outline_state(cam))
        if p == "/api/outline/align":
            cam = body["cam"]
            if not rules.outlined(cam):
                raise ValueError("only the yard camera has an outline")
            self.detection.aligner.check_cam(cam, force=True)
            self.detection.publish()
            return h.send(200, self.outline_state(cam))
        if p == "/api/outline/reanchor":
            cam = body["cam"]
            if not rules.outlined(cam):
                raise ValueError("only the yard camera has an outline")
            self.detection.aligner.reanchor(cam)
            self.detection.publish()
            return h.send(200, self.outline_state(cam))
        if p == "/api/activity":
            if not isinstance(body.get("events"), list):
                raise ValueError("events list required")
            return h.send(200, self.detection.set_activity_events(body["events"]))
        if p == "/api/results/feedback":
            cam = body.get("cam")
            if cam not in config.cameras():
                raise ValueError("unknown camera")
            kind = body.get("kind")
            action = body.get("action")
            name = body.get("name")
            c = db.connect()
            if action == "dismiss":
                self._remove_result_files(cam, kind, name)
                return h.send(200, {"ok": True, "results": self.results_state(cam)})
            if action == "dismiss_stale" and kind == "outside":
                d = os.path.join(config.LIVE, "outside")
                removed = 0
                if os.path.isdir(d):
                    for n in sorted(os.listdir(d)):
                        if not (n.endswith(".jpg") and n.startswith(cam + "-")):
                            continue
                        ts = float(n[len(cam) + 1:-4])
                        has_raw = os.path.exists(os.path.join(d, "raw", n))
                        if not has_raw and self._nearest_clean_frame(c, cam, ts) is None:
                            self._remove_result_files(cam, "outside", n)
                            removed += 1
                return h.send(200, {"ok": True, "removed": removed, "results": self.results_state(cam)})
            if action in ("not_him", "review"):
                rel, box = self._import_result_frame(c, cam, kind, name)
                if action == "not_him":
                    rejected = [box] if box else []
                    c.execute("INSERT OR REPLACE INTO reviews VALUES (?,?,?,?,?)",
                              (rel, "none", None, json.dumps(rejected), time.time()))
                    c.commit()
                    self._remove_result_files(cam, kind, name)
                    F.refresh(force=True)
                    return h.send(200, {"ok": True, "file": rel, "results": self.results_state(cam)})
                c.commit()
                F.refresh(force=True)
                return h.send(200, {"ok": True, "file": rel, "cam": cam})
            raise ValueError("bad action")
        if p == "/api/runs/propose":
            servers.propose(F, body.get("cam")); return h.send(200, self.runs_state())
        m = re.fullmatch(r"/api/runs/(\d+)/(approve|decline|stop|use|unuse)", p)
        if m:
            servers.run_action(F, int(m.group(1)), m.group(2), body); return h.send(200, self.runs_state())
        if p == "/api/servers/pair":
            servers.pair_code(new=True); return h.send(200, {"install": servers.install_command()})
        m = re.fullmatch(r"/api/servers/(\w+)/(settings|remove)", p)
        if m:
            c = db.connect(); sid = m.group(1)
            if m.group(2) == "remove":
                c.execute("DELETE FROM servers WHERE id=?", (sid,))
            else:
                r = c.execute("SELECT settings FROM servers WHERE id=?", (sid,)).fetchone()
                if not r:
                    raise ValueError("no such server")
                s = json.loads(r["settings"] or "{}")
                if "detect" in body:
                    if body["detect"] not in ("off", "cpu", "gpu"):
                        raise ValueError("detect must be off, cpu or gpu")
                    s["detect"] = body["detect"]
                if "auto_update" in body:
                    s["auto_update"] = bool(body["auto_update"])
                c.execute("UPDATE servers SET settings=? WHERE id=?", (json.dumps(s), sid))
                if body.get("name"):
                    c.execute("UPDATE servers SET name=? WHERE id=?", (str(body["name"])[:60], sid))
            c.commit()
            return h.send(200, {"ok": True})
        m = re.fullmatch(r"/api/jobs/(collect|label|pass)/(run|on|off)", p)
        if m:
            self.sched.control(m.group(1), m.group(2)); return h.send(200, self.overview())
        return h.send(404, {"error": "not found"})
