"""Activity feed and period summaries (Activities, Workout and Summaries pages).

The feed puts every session in one table: Garmin activities (cycling, running, walking, …)
and StrongLifts workouts. Each row has a stable `key` ("a<activity_id>" or "s<yyyy-mm-dd>[-n]")
used in the Workout page URL.
"""

import numpy as np
import pandas as pd

FEED_COLS = ["key", "start", "day", "sport", "name", "indoor", "activity_id", "duration_h", "distance_km",
             "elevation_m", "avg_hr", "max_hr", "avg_power_w", "norm_power_w", "load", "calories",
             "aerobic_te", "volume_kg", "exercises"]

SPORT_ICON = {"cycling": ":material/directions_bike:", "running": ":material/directions_run:",
              "strength": ":material/fitness_center:", "walking": ":material/directions_walk:",
              "other": ":material/exercise:"}


def activity_feed(activities: pd.DataFrame, workouts: pd.DataFrame, strength_default_h: float = 0.9) -> pd.DataFrame:
    """Every session, newest first. Strength duration falls back to `strength_default_h` when StrongLifts logged none
    (the same rule as overview.training_days, so hours agree across pages)."""
    a = activities
    garmin = pd.DataFrame({
        "key": "a" + a["activity_id"].astype("int64").astype(str),
        "start": pd.to_datetime(a["start_local"]), "day": pd.to_datetime(a["day"]),
        "sport": a["sport"], "name": a["name"], "indoor": a["indoor"].astype("boolean"),
        "activity_id": a["activity_id"].astype("Int64"), "duration_h": a["duration_s"] / 3600,
        "distance_km": a["distance_m"] / 1000, "elevation_m": a["elevation_gain_m"],
        # Garmin stores 0 when no HR strap / power meter was connected: that is "missing", not zero.
        "avg_hr": a["avg_hr"].where(a["avg_hr"] > 0), "max_hr": a["max_hr"].where(a["max_hr"] > 0),
        "avg_power_w": a["avg_power_w"].where(a["avg_power_w"] > 0),
        "norm_power_w": a["norm_power_w"], "load": a["training_load"], "calories": a["calories"],
        "aerobic_te": a["aerobic_te"], "volume_kg": np.nan, "exercises": np.nan,
    })
    parts = [garmin]
    if not workouts.empty:
        w = workouts.assign(day=pd.to_datetime(workouts["day"])).sort_values("day").reset_index(drop=True)
        n = w.groupby("day").cumcount()
        start = w["day"] + pd.to_timedelta(pd.to_datetime(w["start_time"], format="%H:%M", errors="coerce")
                                           .dt.strftime("%H:%M:00").fillna("00:00:00"))
        parts.append(pd.DataFrame({
            "key": "s" + w["day"].dt.strftime("%Y-%m-%d") + np.where(n > 0, "-" + n.astype(str), ""),
            "start": start, "day": w["day"], "sport": "strength",
            "name": w["workout_name"].fillna("Strength workout"), "indoor": True,
            "activity_id": pd.array([pd.NA] * len(w), dtype="Int64"),
            "duration_h": w["duration_h"].where(w["duration_h"] > 0, strength_default_h),
            "distance_km": np.nan, "elevation_m": np.nan, "avg_hr": np.nan, "max_hr": np.nan,
            "avg_power_w": np.nan, "norm_power_w": np.nan, "load": np.nan, "calories": np.nan,
            "aerobic_te": np.nan, "volume_kg": w["volume_kg"], "exercises": w["exercises"],
        }))
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=FEED_COLS)
    return pd.concat(parts, ignore_index=True)[FEED_COLS].sort_values("start", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- periods

def period_bounds(kind: str, anchor: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last day of the Mon–Sun week or calendar month containing `anchor`."""
    p = pd.Timestamp(anchor).to_period("W-SUN" if kind == "week" else "M")
    return p.start_time.normalize(), p.end_time.normalize()


def shift(kind: str, start: pd.Timestamp, n: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The period n weeks/months away from the one starting at `start` (n < 0 = earlier)."""
    step = pd.DateOffset(weeks=n) if kind == "week" else pd.DateOffset(months=n)
    return period_bounds(kind, pd.Timestamp(start) + step)


def periods_with_data(feed: pd.DataFrame, kind: str, today: pd.Timestamp | None = None) -> list[pd.Timestamp]:
    """Start of every period from the first session up to the current one, newest first."""
    today = (today or pd.Timestamp.today()).normalize()
    if feed.empty:
        return [period_bounds(kind, today)[0]]
    first = period_bounds(kind, feed["day"].min())[0]
    freq = "W-MON" if kind == "week" else "MS"
    return list(pd.date_range(first, period_bounds(kind, today)[0], freq=freq)[::-1])


def in_period(feed: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return feed[(feed["day"] >= start) & (feed["day"] <= end)]


def totals(feed: pd.DataFrame) -> dict:
    """Volume of the sessions in `feed` (already filtered to a period)."""
    return {
        "sessions": len(feed), "hours": float(feed["duration_h"].sum()),
        "distance_km": float(feed["distance_km"].sum()), "elevation_m": float(feed["elevation_m"].sum()),
        "load": float(feed["load"].sum()), "calories": float(feed["calories"].sum()),
        "active_days": int(feed["day"].nunique()), "volume_kg": float(feed["volume_kg"].sum()),
    }


def by_sport(feed: pd.DataFrame) -> pd.DataFrame:
    """Returns: sport, sessions, hours, distance_km, elevation_m, load (longest first)."""
    cols = ["sport", "sessions", "hours", "distance_km", "elevation_m", "load"]
    if feed.empty:
        return pd.DataFrame(columns=cols)
    g = feed.groupby("sport").agg(sessions=("key", "size"), hours=("duration_h", "sum"),
                                  distance_km=("distance_km", "sum"), elevation_m=("elevation_m", "sum"),
                                  load=("load", "sum"))
    return g.reset_index().sort_values("hours", ascending=False)[cols]


COMPARE_METRICS = {"hours": "Time (h)", "sessions": "Sessions", "active_days": "Active days",
                   "distance_km": "Distance (km)", "elevation_m": "Elevation (m)", "load": "Training load",
                   "volume_kg": "Lifted (kg)"}


def compare(feed: pd.DataFrame, kind: str, start: pd.Timestamp) -> pd.DataFrame:
    """This period against the previous one, the average of the 4 (weeks) / 3 (months) before it,
    and the same period a year earlier.

    Returns: metric, this, previous, typical, last_year
    """
    n_typ = 4 if kind == "week" else 3
    this = totals(in_period(feed, *shift(kind, start, 0)))
    prev = totals(in_period(feed, *shift(kind, start, -1)))
    typ = [totals(in_period(feed, *shift(kind, start, -i))) for i in range(1, n_typ + 1)]
    ly_start = period_bounds(kind, pd.Timestamp(start) - pd.DateOffset(years=1))[0]
    ly = totals(in_period(feed, *shift(kind, ly_start, 0)))
    return pd.DataFrame([{"metric": label, "this": this[k], "previous": prev[k],
                          "typical": float(np.mean([t[k] for t in typ])), "last_year": ly[k]}
                         for k, label in COMPARE_METRICS.items()])


def daily(feed: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Hours per day and sport for every day in the period (rest days included as 0 h).

    Returns: day, sport, hours
    """
    rng = pd.date_range(start, end, freq="D")
    d = in_period(feed, start, end).groupby(["day", "sport"], as_index=False)["duration_h"].sum()
    rest = pd.DataFrame({"day": rng.difference(pd.DatetimeIndex(d["day"])), "sport": "rest", "duration_h": 0.0})
    return pd.concat([d, rest], ignore_index=True).rename(columns={"duration_h": "hours"}).sort_values("day")


def month_calendar(feed: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """One row per day of the month positioned on a Mon–Sun grid, with that day's sessions.

    Returns: day, week_row, weekday, hours, sessions, main_sport, label
    """
    rng = pd.date_range(start, end, freq="D")
    p = in_period(feed, start, end)
    hrs = p.groupby("day")["duration_h"].sum().reindex(rng, fill_value=0.0)
    n = p.groupby("day").size().reindex(rng, fill_value=0)
    main = p.sort_values("duration_h").groupby("day")["sport"].last().reindex(rng).fillna("rest")
    first_monday = rng[0] - pd.Timedelta(days=rng[0].day_of_week)
    return pd.DataFrame({
        "day": rng, "week_row": ((rng - first_monday).days // 7).astype(int), "weekday": rng.day_of_week,
        "hours": hrs.to_numpy(), "sessions": n.to_numpy(), "main_sport": main.to_numpy(),
        "label": [f"{d.day}" + (f"\n{h:.1f} h" if h else "") for d, h in zip(rng, hrs.to_numpy())],
    })


def weekly_in_month(feed: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Hours per sport for each week that overlaps the month (only the days inside the month count).

    Returns: week, sport, hours
    """
    p = in_period(feed, start, end)
    if p.empty:
        return pd.DataFrame(columns=["week", "sport", "hours"])
    wk = p["day"].dt.to_period("W-SUN").dt.start_time
    return p.assign(week=wk).groupby(["week", "sport"], as_index=False)["duration_h"].sum().rename(
        columns={"duration_h": "hours"})


def highlights(feed: pd.DataFrame) -> list[tuple[str, str, str]]:
    """Standout sessions of a period: (label, session key, text)."""
    out = []

    def top(col, label, fmt, sub=None):
        d = (feed if sub is None else feed[sub]).dropna(subset=[col])
        d = d[d[col] > 0]
        if not d.empty:
            r = d.loc[d[col].idxmax()]
            out.append((label, r["key"], f"{r['name']} · {fmt(r[col])} · {r['day']:%a %d %b}"))

    top("duration_h", "Longest session", lambda v: f"{v * 60:.0f} min")
    top("distance_km", "Longest distance", lambda v: f"{v:.1f} km")
    top("load", "Hardest (training load)", lambda v: f"load {v:.0f}")
    top("norm_power_w", "Highest normalized power", lambda v: f"{v:.0f} W")
    top("elevation_m", "Most climbing", lambda v: f"{v:.0f} m")
    top("volume_kg", "Biggest lifting session", lambda v: f"{v:,.0f} kg")
    return out


def similar(feed: pd.DataFrame, key: str, n: int = 10) -> pd.DataFrame:
    """This session next to the median of the last `n` sessions of the same sport and setting
    (indoor/outdoor) before it.

    Returns: metric, this, typical, sessions_compared
    """
    me = feed[feed["key"] == key].iloc[0]
    same = feed[(feed["sport"] == me["sport"]) & (feed["indoor"] == me["indoor"]) & (feed["start"] < me["start"])]
    same = same.sort_values("start").tail(n)
    cols = {"duration_h": "Duration (min)", "distance_km": "Distance (km)", "elevation_m": "Elevation (m)",
            "avg_hr": "Avg HR (bpm)", "avg_power_w": "Avg power (W)", "norm_power_w": "Normalized power (W)",
            "load": "Training load", "volume_kg": "Lifted (kg)"}
    rows = []
    for c, label in cols.items():
        if pd.isna(me[c]):
            continue
        scale = 60 if c == "duration_h" else 1
        rows.append({"metric": label, "this": float(me[c]) * scale,
                     "typical": float(same[c].median()) * scale if same[c].notna().any() else np.nan,
                     "sessions_compared": int(same[c].notna().sum())})
    return pd.DataFrame(rows, columns=["metric", "this", "typical", "sessions_compared"])


def strength_session(sets: pd.DataFrame, sessions: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Per exercise on one workout day, with the change since the previous time it was done.

    `sessions` is strength.per_session output. Returns: exercise, sets_reps, top_kg, volume_kg,
    e1rm_kg, top_kg_change, all_sets_done
    """
    day = pd.Timestamp(day)
    s = sets.assign(day=pd.to_datetime(sets["day"]))
    today = s[s["day"] == day].sort_values(["exercise", "set_no"])
    rows = []
    for ex, g in today.groupby("exercise", sort=False):
        ses = sessions[(sessions["exercise"] == ex) & (sessions["day"] == day)]
        before = sessions[(sessions["exercise"] == ex) & (sessions["day"] < day)].sort_values("day")
        r = ses.iloc[0] if not ses.empty else None
        rows.append({
            "exercise": ex, "sets_reps": " ".join(f"{int(x)}" for x in g["reps"]),
            "top_kg": g["weight_kg"].max(), "volume_kg": float((g["weight_kg"] * g["reps"]).sum()),
            "e1rm_kg": None if r is None else r["e1rm_kg"],
            "top_kg_change": g["weight_kg"].max() - before["top_kg"].iloc[-1] if not before.empty else np.nan,
            "all_sets_done": None if r is None else bool(r["all_sets_done"]),
        })
    return pd.DataFrame(rows, columns=["exercise", "sets_reps", "top_kg", "volume_kg", "e1rm_kg",
                                       "top_kg_change", "all_sets_done"])


def recovery(start: pd.Timestamp, end: pd.Timestamp, load: pd.DataFrame, rhr_base: pd.DataFrame,
             sleep: pd.DataFrame) -> dict:
    """Fitness and recovery context for a period, from outputs you already compute elsewhere
    (cycling.training_load_model, wellness.rhr_baseline, sleep_daily). Missing data -> NaN.

    Returns: ctl_start, ctl_end, tsb_end, rhr_mean, rhr_days, rhr_elevated, sleep_median_h,
             sleep_nights, hrv_median
    """
    nan = float("nan")
    out = dict.fromkeys(["ctl_start", "ctl_end", "tsb_end", "rhr_mean", "sleep_median_h", "hrv_median"], nan)
    out.update(rhr_days=0, rhr_elevated=0, sleep_nights=0)
    if not load.empty:
        l = load.assign(day=pd.to_datetime(load["day"])).set_index("day").sort_index()
        out.update(ctl_start=float(l["ctl"].asof(start - pd.Timedelta(days=1))),
                   ctl_end=float(l["ctl"].asof(end)), tsb_end=float(l["tsb"].asof(end)))
    b = rhr_base[(pd.to_datetime(rhr_base["day"]) >= start) & (pd.to_datetime(rhr_base["day"]) <= end)]
    if not b.empty:
        out.update(rhr_mean=float(b["resting_hr"].mean()), rhr_days=len(b),
                   rhr_elevated=int(b["elevated"].fillna(False).astype(bool).sum()) if "elevated" in b else 0)
    s = sleep[(pd.to_datetime(sleep["day"]) >= start) & (pd.to_datetime(sleep["day"]) <= end) & (sleep["sleep_h"] >= 3)]
    if not s.empty:
        out.update(sleep_median_h=float(s["sleep_h"].median()), sleep_nights=len(s),
                   hrv_median=float(s["hrv_ms"].median()) if s["hrv_ms"].notna().any() else nan)
    return out


def recovery_lines(r: dict) -> list[str]:
    lines = []
    if not np.isnan(r["ctl_end"]):
        lines.append(f"Fitness (CTL) {r['ctl_start']:.0f} → {r['ctl_end']:.0f} ({r['ctl_end'] - r['ctl_start']:+.1f}), "
                     f"form at the end {r['tsb_end']:+.0f}")
    if r["rhr_days"]:
        lines.append(f"Resting HR {r['rhr_mean']:.0f} bpm on {r['rhr_days']} days, {r['rhr_elevated']} elevated")
    if r["sleep_nights"]:
        lines.append(f"Sleep median {r['sleep_median_h']:.1f} h over {r['sleep_nights']} nights"
                     + (f", HRV {r['hrv_median']:.0f} ms" if not np.isnan(r["hrv_median"]) else ""))
    return lines


def to_markdown(kind: str, start: pd.Timestamp, end: pd.Timestamp, feed: pd.DataFrame,
                extra: list[str] | None = None) -> str:
    """Plain-text report of one week or month (for download / pasting into notes)."""
    p = in_period(feed, start, end)
    t = totals(p)
    title = f"Week {start:%d %b} – {end:%d %b %Y}" if kind == "week" else f"{start:%B %Y}"
    lines = [f"# {title}", "",
             f"**{t['hours']:.1f} h** in {t['sessions']} sessions on {t['active_days']} day{'s' if t['active_days'] != 1 else ''}"
             + (f" · {t['distance_km']:.0f} km" if t["distance_km"] else "")
             + (f" · {t['elevation_m']:.0f} m up" if t["elevation_m"] else "") + "."]
    c = compare(feed, kind, start).set_index("metric")
    prev = c.loc["Time (h)", "previous"]
    lines.append(f"Previous {kind}: {prev:.1f} h; typical: {c.loc['Time (h)', 'typical']:.1f} h.")
    bs = by_sport(p)
    if not bs.empty:
        lines += ["", "## By sport"] + [f"- {r.sport}: {r.sessions}×, {r.hours:.1f} h"
                                        + (f", {r.distance_km:.0f} km" if r.distance_km else "") for r in bs.itertuples()]
    hl = highlights(p)
    if hl:
        lines += ["", "## Highlights"] + [f"- **{label}:** {text}" for label, _, text in hl]
    if extra:
        lines += ["", "## Fitness and recovery"] + [f"- {e}" for e in extra]
    if not p.empty:
        lines += ["", "## Sessions"] + [
            f"- {r.start:%a %d %b %H:%M} · {r.sport} · {r.name} · {r.duration_h * 60:.0f} min"
            + (f" · {r.distance_km:.1f} km" if pd.notna(r.distance_km) and r.distance_km else "")
            for r in p.sort_values("start").itertuples()]
    return "\n".join(lines)


# --------------------------------------------------------------------------- best efforts

def best_efforts(curve: pd.DataFrame, activity_id: int) -> pd.DataFrame:
    """Strava-style trophies: how this ride's best power at each duration ranks against your history.

    `curve` is ride_power_curve joined with activities (activity_id, day, duration_s, power_w)
    for all rides — see app.data.power_curve().

    Returns: duration_s, power_w, rank, previous_best_w, badge
      - power_w: this ride's best average power at that duration
      - rank: 1 = best ever at that duration (as of this ride), 2 = second best, …
      - previous_best_w: the best before this ride (NaN if none)
      - badge: "PR", "Tied PR", "2nd best", "3rd best", or "" when it does not place

    Choices (as Strava does): history = only rides *before* this one, all-time, so a ride keeps the
    trophies it earned at the time. Same-day rides are ordered by activity_id (Garmin ids increase over
    time). Rank = 1 + number of earlier rides that were strictly better, so equalling your best ranks 1
    and is labelled "Tied PR". Durations with no power value are left out.
    """
    cols = ["duration_s", "power_w", "rank", "previous_best_w", "badge"]
    c = curve.dropna(subset=["power_w"]).assign(day=lambda d: pd.to_datetime(d["day"]))
    mine = c[c["activity_id"] == activity_id]
    if mine.empty:
        return pd.DataFrame(columns=cols)
    day = mine["day"].iloc[0]
    earlier = c[(c["day"] < day) | ((c["day"] == day) & (c["activity_id"] < activity_id))]
    # One value per ride and duration (the transform already gives one, but be safe against duplicates).
    earlier = earlier.groupby(["duration_s", "activity_id"])["power_w"].max()
    rows = []
    for d, p in mine.groupby("duration_s")["power_w"].max().items():
        hist = earlier.loc[d] if d in earlier.index.get_level_values(0) else pd.Series(dtype=float)
        rank = 1 + int((hist > p).sum())
        prev = float(hist.max()) if len(hist) else np.nan
        badge = {1: "Tied PR" if prev == p else "PR", 2: "2nd best", 3: "3rd best"}.get(rank, "")
        rows.append({"duration_s": int(d), "power_w": float(p), "rank": rank, "previous_best_w": prev, "badge": badge})
    return pd.DataFrame(rows, columns=cols)
