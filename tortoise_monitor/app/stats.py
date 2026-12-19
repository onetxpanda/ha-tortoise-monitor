"""Periodic real-data 'PICKLE STATS' slide generator for sensor.tortoise_stats.
Combines Tortoise Monitor's SQLite detections/cycles/swim history with Home Assistant's
recorder history (location + outdoor temperature) using deterministic templates."""
import math, time
from datetime import datetime, timedelta, timezone

from . import config, db, ha, rules

OUTDOOR_TEMP_ENTITY = "sensor.back_porch_sensor_temperature"
LOCATION_ENTITY = "sensor.tortoise_location"


def _fmt_dur(secs):
    mins = max(0, int(round(secs / 60.0)))
    h, m = divmod(mins, 60)
    if h and m:
        return f"{h}h {m:02d}m"
    if h:
        return f"{h}h"
    return f"{m}m"


def _fmt_clock_min(avg_min):
    m = int(round(avg_min)) % (24 * 60)
    # Round to nearest 5 minutes for clean readable schedule times
    m = ((m + 2) // 5) * 5 % (24 * 60)
    h24, mm = divmod(m, 60)
    ap = "AM" if h24 < 12 else "PM"
    h12 = h24 % 12 or 12
    return f"{h12}:{mm:02d} {ap}"


def _fmt_hour(h24):
    ap = "AM" if h24 < 12 else "PM"
    h12 = h24 % 12 or 12
    return f"{h12} {ap}"


def _outdoor_days_from_ha(now, days_back=10):
    """Return {day_str: {'out_s': float, 'exits': [min], 'returns': [min], 'high_f': float|None}}."""
    start_ts = now - days_back * 86400
    series = ha.history_series([LOCATION_ENTITY, OUTDOOR_TEMP_ENTITY], start_ts)
    by_day = {}

    def day_rec(d):
        return by_day.setdefault(d, {"out_s": 0.0, "exits": [], "returns": [], "high_f": None})

    loc_rows = series.get(LOCATION_ENTITY) or []
    prev_s, prev_t = None, None
    for ts, s in loc_rows:
        if s not in ("House", "Out of house", "Outside walls"):
            continue
        dt_loc = datetime.fromtimestamp(ts).astimezone()
        d = dt_loc.strftime("%Y-%m-%d")
        if prev_s in ("Out of house", "Outside walls") and prev_t is not None and ts > prev_t:
            # Attribute interval to the day it started (clipped to midnight if overnight)
            t0 = datetime.fromtimestamp(prev_t).astimezone()
            day_rec(t0.strftime("%Y-%m-%d"))["out_s"] += min(ts - prev_t, 16 * 3600)
        if s in ("Out of house", "Outside walls") and prev_s == "House":
            mins = dt_loc.hour * 60 + dt_loc.minute
            if 6 * 60 <= mins <= 18 * 60:
                day_rec(d)["exits"].append(mins)
        if s == "House" and prev_s in ("Out of house", "Outside walls"):
            mins = dt_loc.hour * 60 + dt_loc.minute
            if 10 * 60 <= mins <= 21 * 60:
                day_rec(d)["returns"].append(mins)
        prev_s, prev_t = s, ts
    if prev_s in ("Out of house", "Outside walls") and prev_t is not None and now > prev_t:
        t0 = datetime.fromtimestamp(prev_t).astimezone()
        day_rec(t0.strftime("%Y-%m-%d"))["out_s"] += min(now - prev_t, 16 * 3600)

    for ts, s in series.get(OUTDOOR_TEMP_ENTITY) or []:
        try:
            v = float(s)
        except (TypeError, ValueError):
            continue
        if not (-10.0 <= v <= 130.0):
            continue
        d = datetime.fromtimestamp(ts).astimezone().strftime("%Y-%m-%d")
        rec = day_rec(d)
        if rec["high_f"] is None or v > rec["high_f"]:
            rec["high_f"] = v
    return by_day


def _busiest_hour_today(now):
    """Return peak yard-movement local hour today (int 0..23), or None if minimal movement."""
    yard_cams = [c for c in config.cameras() if rules.role(c) == "yard"]
    if not yard_cams:
        return None
    local_now = datetime.fromtimestamp(now).astimezone()
    d0 = local_now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    c = db.connect()
    rows = c.execute(
        "SELECT ts, fx, fy FROM detections WHERE camera=? AND ts >= ? ORDER BY ts",
        (yard_cams[0], d0),
    ).fetchall()
    if len(rows) < 6:
        return None
    hour_path = {}
    pt, px, py = None, None, None
    for r in rows:
        ts, x, y = float(r["ts"]), float(r["fx"]) * 100.0, float(r["fy"]) * 100.0
        if pt is None:
            pt, px, py = ts, x, y
            continue
        dt = max(1.0, ts - pt)
        step = math.hypot(x - px, y - py)
        if step > max(12.0, 3.5 * dt):
            continue  # ignore teleport glitch
        if step >= 1.5:
            h = datetime.fromtimestamp(ts).astimezone().hour
            hour_path[h] = hour_path.get(h, 0.0) + step
            pt, px, py = ts, x, y
    if not hour_path:
        return None
    best_h, best_p = max(hour_path.items(), key=lambda kv: kv[1])
    return best_h if best_p >= 30.0 else None


def _outdoor_streak_days(now):
    """Consecutive local days (ending today or yesterday) with meaningful yard sightings."""
    yard_cams = [c for c in config.cameras() if rules.role(c) == "yard"]
    if not yard_cams:
        return 0
    c = db.connect()
    by_day = {}
    for r in c.execute(
        "SELECT hour, seen FROM cycles WHERE camera=? AND seen > 0 AND hour >= ?",
        (yard_cams[0], now - 60 * 86400),
    ):
        d = rules.local(r["hour"]).strftime("%Y-%m-%d")
        by_day[d] = by_day.get(d, 0) + int(r["seen"])
    local_today = datetime.fromtimestamp(now).astimezone().date()
    streak = 0
    cur = local_today
    # If he hasn't gone out yet today, start counting from yesterday
    if by_day.get(cur.strftime("%Y-%m-%d"), 0) < 12:
        cur -= timedelta(days=1)
    while by_day.get(cur.strftime("%Y-%m-%d"), 0) >= 12:
        streak += 1
        cur -= timedelta(days=1)
    return streak


def build_slides(now=None):
    """Build the approved deterministic 'PICKLE STATS' slides from live DB + HA history."""
    now = now or time.time()
    today_dt = datetime.fromtimestamp(now).astimezone()
    today = today_dt.strftime("%Y-%m-%d")
    by_day = _outdoor_days_from_ha(now, days_back=10)

    # Past 7 completed days (excluding partial today) for averages
    past7_keys = [(today_dt.date() - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(1, 8)]
    past7_out = [by_day[k]["out_s"] for k in past7_keys if k in by_day and by_day[k]["out_s"] > 0]
    today_out_s = by_day.get(today, {}).get("out_s", 0.0)

    slides = []

    # 1. Time Outside
    if past7_out:
        avg_7d = sum(past7_out) / len(past7_out)
        if today_out_s >= 300:
            body = f"Pickle has spent {_fmt_dur(today_out_s)} outside today! Over the last week, he averages {_fmt_dur(avg_7d)} of yard time each day."
        else:
            body = f"Over the last week, Pickle has averaged {_fmt_dur(avg_7d)} of yard time each day!"
        slides.append({"id": "time_outside", "kicker": "PICKLE STATS", "title": "Time Outside", "body": body})

    # 2. Daily Schedule
    exits = [by_day[k]["exits"][0] for k in past7_keys if k in by_day and by_day[k]["exits"]]
    returns = [by_day[k]["returns"][-1] for k in past7_keys if k in by_day and by_day[k]["returns"]]
    if len(exits) >= 3 and len(returns) >= 3:
        avg_exit = _fmt_clock_min(sum(exits) / len(exits))
        avg_ret = _fmt_clock_min(sum(returns) / len(returns))
        slides.append({
            "id": "typical_schedule",
            "kicker": "PICKLE STATS",
            "title": "Daily Schedule",
            "body": f"Pickle usually heads outside around {avg_exit} and heads back in around {avg_ret}.",
        })

    # 3. Busiest Hour Today
    peak_h = _busiest_hour_today(now)
    if peak_h is not None:
        slides.append({
            "id": "most_active_hour",
            "kicker": "PICKLE STATS",
            "title": "Busiest Hour Today",
            "body": f"Pickle's busiest hour exploring the yard today was {_fmt_hour(peak_h)}!",
        })

    # 4. Soaking Pool (past 7 completed days + today; hidden when 0; dedup swims within 10 min)
    week_days = set(past7_keys) | {today}
    swims = sorted(
        float(t) for t in (db.kv_get("swim_history", []) or [])
        if datetime.fromtimestamp(float(t)).astimezone().strftime("%Y-%m-%d") in week_days
    )
    distinct_swims = []
    for t in swims:
        if not distinct_swims or (t - distinct_swims[-1]) >= 600.0:
            distinct_swims.append(t)
    swims_7d = len(distinct_swims)
    if swims_7d >= 1:
        word = "time" if swims_7d == 1 else "times"
        slides.append({
            "id": "pool_dips",
            "kicker": "PICKLE STATS",
            "title": "Soaking Pool",
            "body": f"Pickle has splashed in his blue soaking pool {swims_7d} {word} this week.",
        })

    # 5. Warm vs. Cool Days
    warm = [by_day[k]["out_s"] for k in past7_keys if k in by_day and by_day[k]["out_s"] > 0 and (by_day[k]["high_f"] or 0) >= 70.0]
    cool = [by_day[k]["out_s"] for k in past7_keys if k in by_day and by_day[k]["out_s"] > 0 and by_day[k]["high_f"] is not None and by_day[k]["high_f"] < 70.0]
    if warm and cool:
        w_avg = sum(warm) / len(warm)
        c_avg = sum(cool) / len(cool)
        if w_avg > c_avg:
            body = f"Pickle loves warm weather! On 70°F+ days he stays outside {_fmt_dur(w_avg)}, compared to {_fmt_dur(c_avg)} on cooler days."
        else:
            body = f"On 70°F+ days Pickle averages {_fmt_dur(w_avg)} outside, compared to {_fmt_dur(c_avg)} on cooler days."
        slides.append({"id": "temp_vs_time", "kicker": "PICKLE STATS", "title": "Warm vs. Cool Days", "body": body})

    # 6. Longest Day Outside (same past 7 completed days + today; prefix 'last' if 7 days ago)
    cand_keys = past7_keys + [today]
    best = max(
        ((k, by_day[k]["out_s"]) for k in cand_keys if k in by_day and by_day[k]["out_s"] >= 1800),
        key=lambda kv: kv[1],
        default=None,
    )
    if best:
        b_day, b_sec = best
        if b_day == today:
            day_name = "today"
        else:
            wd = datetime.strptime(b_day, "%Y-%m-%d").strftime("%A")
            day_name = f"last {wd}" if b_day == past7_keys[-1] else wd
        slides.append({
            "id": "longest_day_outside",
            "kicker": "PICKLE STATS",
            "title": "Longest Day Outside",
            "body": f"Pickle's biggest yard day this week was {day_name}, when he stayed outside for {_fmt_dur(b_sec)}!",
        })

    # 7. Days Outside Streak
    streak = _outdoor_streak_days(now)
    if streak >= 2:
        slides.append({
            "id": "outdoor_streak",
            "kicker": "PICKLE STATS",
            "title": "Days Outside Streak",
            "body": f"Pickle has gone outside to explore {streak} days in a row!",
        })

    return slides
