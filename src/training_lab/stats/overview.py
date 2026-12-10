"""Everything together: all sports per day/week, streaks, cross-effects, daily
metrics table, data coverage, goals and the weekly summary (Overview / Statistics / Data pages)."""

import numpy as np
import pandas as pd

SPORT_ORDER = ["cycling", "running", "strength", "walking", "other"]


def training_days(activities: pd.DataFrame, workouts: pd.DataFrame, strength_default_h: float = 0.9) -> pd.DataFrame:
    """One row per (day, sport) with hours and sessions; StrongLifts workouts count as 'strength'
    (`strength_default_h` hours when the workout logged no duration).

    Returns: day, sport, hours, sessions, load
    """
    a = activities.assign(day=pd.to_datetime(activities["day"]), hours=activities["duration_s"] / 3600)
    parts = [a.groupby(["day", "sport"]).agg(hours=("hours", "sum"), sessions=("hours", "size"),
                                            load=("training_load", "sum")).reset_index()]
    if not workouts.empty:
        w = workouts.assign(day=pd.to_datetime(workouts["day"]), sport="strength",
                            hours=workouts["duration_h"].where(workouts["duration_h"] > 0, strength_default_h))
        parts.append(w.groupby(["day", "sport"]).agg(hours=("hours", "sum"), sessions=("hours", "size")).reset_index()
                     .assign(load=np.nan))
    return pd.concat(parts, ignore_index=True).sort_values("day").reset_index(drop=True)


def weekly_by_sport(days: pd.DataFrame) -> pd.DataFrame:
    """Returns: week, sport, hours, sessions"""
    if days.empty:
        return pd.DataFrame(columns=["week", "sport", "hours", "sessions"])
    wk = days["day"].dt.to_period("W-SUN").dt.start_time
    return days.assign(week=wk).groupby(["week", "sport"], as_index=False)[["hours", "sessions"]].sum()


def calendar(days: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Every day in [start, end] with total hours and the main sport that day (for a heatmap).

    Returns: day, week, weekday, hours, main_sport
    """
    rng = pd.date_range(start, end, freq="D")
    d = days[(days["day"] >= start) & (days["day"] <= end)]
    tot = d.groupby("day")["hours"].sum().reindex(rng, fill_value=0.0)
    main = d.sort_values("hours").groupby("day")["sport"].last().reindex(rng)
    return pd.DataFrame({"day": rng, "week": rng.to_period("W-SUN").start_time, "weekday": rng.day_of_week,
                         "hours": tot.to_numpy(), "main_sport": main.fillna("rest").to_numpy()})


def streaks(days: pd.DataFrame, today: pd.Timestamp | None = None) -> dict:
    """Consistency in whole weeks (Mon–Sun) with at least one session.

    Returns: {"current_weeks", "longest_weeks", "longest_end", "active_share", "weeks_total",
              "median_gap_days", "longest_gap_days"}
    """
    if days.empty:
        return {}
    today = (today or pd.Timestamp.today()).normalize()
    weeks = days["day"].dt.to_period("W-SUN").dt.start_time.drop_duplicates().sort_values()
    allw = pd.date_range(weeks.min(), today.to_period("W-SUN").start_time, freq="W-MON")
    active = pd.Series(allw.isin(weeks), index=allw)
    run = active.groupby((~active).cumsum()).cumsum()
    current = int(run.iloc[-1]) if active.iloc[-1] else int(run.iloc[-2]) if len(run) > 1 and active.iloc[-2] else 0
    d = days["day"].drop_duplicates().sort_values()
    gaps = d.diff().dt.days.dropna() - 1
    return {"current_weeks": current, "longest_weeks": int(run.max()), "longest_end": run.idxmax(),
            "active_share": float(active.mean()), "weeks_total": len(active),
            "median_gap_days": float(gaps.median()) if len(gaps) else np.nan,
            "longest_gap_days": int(gaps.max()) if len(gaps) else 0}


def cross_effects(rides: pd.DataFrame, workouts: pd.DataFrame, rhr_base: pd.DataFrame) -> pd.DataFrame:
    """Do strength days affect the next day? Rides and resting HR the day after a
    StrongLifts workout vs other days.

    Returns: measure, after_strength, otherwise, n_after, n_other
    """
    if workouts.empty:
        return pd.DataFrame(columns=["measure", "after_strength", "otherwise", "n_after", "n_other"])
    lift_days = set(pd.to_datetime(workouts["day"]))
    r = rides.dropna(subset=["norm_power_w"]).assign(day=lambda d: pd.to_datetime(d["day"]))
    r["after"] = (r["day"] - pd.Timedelta(days=1)).isin(lift_days)
    r["ef"] = r["norm_power_w"] / r["avg_hr"]
    rows = []
    for col, label in [("norm_power_w", "ride NP (W)"), ("ef", "ride efficiency (NP/HR)"), ("avg_hr", "ride avg HR")]:
        a, o = r.loc[r["after"], col].dropna(), r.loc[~r["after"], col].dropna()
        rows.append((label, a.median(), o.median(), len(a), len(o)))
    b = rhr_base.dropna(subset=["deviation"]).assign(day=lambda d: pd.to_datetime(d["day"]))
    after = (b["day"] - pd.Timedelta(days=1)).isin(lift_days)
    rows.append(("resting HR vs baseline (bpm)", b.loc[after, "deviation"].mean(), b.loc[~after, "deviation"].mean(),
                 int(after.sum()), int((~after).sum())))
    return pd.DataFrame(rows, columns=["measure", "after_strength", "otherwise", "n_after", "n_other"])


def daily_metrics(activities, load, wellness, sleep, steps, sessions, rhr_base) -> pd.DataFrame:
    """One row per calendar day with every daily metric, for the correlation explorer.

    Training: ride_load (Garmin load, all sports), ride_hours, ride_np (max NP of the day),
    ride_ef, ctl, atl, tsb, strength_volume_kg. Body: resting_hr (well-measured days),
    rhr_deviation, sleep_h, sleep_score, hrv_ms, sleep_rhr, stress, steps.
    """
    a = activities.assign(day=pd.to_datetime(activities["day"]))
    rides = a[a["sport"] == "cycling"]
    out = pd.DataFrame(index=pd.DatetimeIndex([], name="day"))
    parts = {
        "training_load": a.groupby("day")["training_load"].sum(min_count=1),
        "ride_hours": (rides["duration_s"] / 3600).groupby(rides["day"]).sum(),
        "ride_np": rides.groupby("day")["norm_power_w"].max(),
        "ride_ef": (rides["norm_power_w"] / rides["avg_hr"]).groupby(rides["day"]).max(),
    }
    if not load.empty:
        l = load.assign(day=pd.to_datetime(load["day"])).set_index("day")
        parts.update(ctl=l["ctl"], atl=l["atl"], tsb=l["tsb"])
    if not sessions.empty:
        s = sessions.assign(day=pd.to_datetime(sessions["day"]))
        if "suspect" in s:
            s = s[~s["suspect"]]
        parts["strength_volume_kg"] = s.groupby("day")["volume_kg"].sum()
    if not rhr_base.empty:
        b = rhr_base.assign(day=pd.to_datetime(rhr_base["day"])).set_index("day")
        parts.update(resting_hr=b["resting_hr"], rhr_deviation=b["deviation"])
    if not sleep.empty:
        sl = sleep[sleep["sleep_h"] >= 3].assign(day=lambda d: pd.to_datetime(d["day"])).set_index("day")
        parts.update(sleep_h=sl["sleep_h"], sleep_score=sl["score"], hrv_ms=sl["hrv_ms"], sleep_rhr=sl["sleep_rhr"])
    if not wellness.empty:
        w = wellness.assign(day=pd.to_datetime(wellness["day"])).set_index("day")
        parts["stress"] = w["stress_avg"].where(w["worn_min"].fillna(0) >= 240)
    if not steps.empty:
        st_ = steps.assign(day=pd.to_datetime(steps["day"])).set_index("day")
        parts["steps"] = st_["steps"].astype(float)
    for k, v in parts.items():
        out = out.join(v.rename(k), how="outer")
    return out.rename_axis("day").reset_index()


METRIC_LABELS = {
    "training_load": "training load (all sports)", "ride_hours": "ride hours", "ride_np": "ride normalized power",
    "ride_ef": "ride efficiency (NP/HR)", "ctl": "fitness (CTL)", "atl": "fatigue (ATL)", "tsb": "form (TSB)",
    "strength_volume_kg": "strength volume (kg)", "resting_hr": "resting HR", "rhr_deviation": "resting HR vs baseline",
    "sleep_h": "sleep hours", "sleep_score": "sleep score", "hrv_ms": "overnight HRV", "sleep_rhr": "sleeping resting HR",
    "stress": "stress", "steps": "steps",
}


# --------------------------------------------------------------------------- coverage

def coverage(sources: dict[str, pd.Series], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Share of days per month that each data source covers.

    `sources` maps a name to a Series of covered dates.
    Returns: month, source, days_covered, days_in_month, share
    """
    months = pd.period_range(start, end, freq="M")
    rows = []
    for name, days in sources.items():
        d = pd.to_datetime(pd.Series(days)).dropna().dt.normalize().drop_duplicates()
        d = d[(d >= start) & (d <= end)]
        counts = d.dt.to_period("M").value_counts()
        for m in months:
            n_days = m.days_in_month if m != months[-1] else min(m.days_in_month, end.day)
            c = int(counts.get(m, 0))
            rows.append({"month": m.start_time, "source": name, "days_covered": c, "days_in_month": n_days,
                         "share": c / n_days if n_days else 0.0})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- goals

GOAL_METRICS = {
    "ftp_w": "FTP estimate (W, 95% of best 20 min, last 6 weeks)",
    "ctl": "fitness CTL",
    "rides_per_week": "rides per week (last 4 weeks)",
    "hours_per_week": "training hours per week, all sports (last 4 weeks)",
    "vo2max": "cycling VO2max",
    "resting_hr": "resting HR baseline (lower is better)",
    "weight_kg": "body weight (lower is better)",
    "tenk_days_month": "days with 10,000+ steps this calendar month",
    "e1rm:<exercise>": "estimated 1RM of an exercise, e.g. e1rm:Squat",
}
LOWER_IS_BETTER = {"resting_hr", "weight_kg"}


def goal_progress(goals: pd.DataFrame, current: dict[str, float], start_values: dict[str, float]) -> pd.DataFrame:
    """Progress towards each goal.

    `goals`: metric, target, deadline (optional), label (optional).
    `current` / `start_values`: metric -> value now / when the goal was set (or first value).
    Returns: label, metric, current, target, progress (0–1), deadline, days_left, status
    """
    rows = []
    for g in goals.itertuples():
        m = str(g.metric).strip()
        cur, base = current.get(m, np.nan), start_values.get(m, np.nan)
        target = float(g.target)
        lower = m in LOWER_IS_BETTER
        if np.isnan(cur):
            progress, status = np.nan, "no data"
        else:
            span = (base - target) if lower else (target - base)
            done = (base - cur) if lower else (cur - base)
            progress = 1.0 if (cur <= target if lower else cur >= target) else (max(0.0, done / span) if span > 0 else 0.0)
            status = "reached" if progress >= 1 else "in progress"
        deadline = pd.to_datetime(getattr(g, "deadline", None), errors="coerce")
        days_left = (deadline - pd.Timestamp.today().normalize()).days if pd.notna(deadline) else np.nan
        if status == "in progress" and pd.notna(days_left) and days_left < 0:
            status = "missed deadline"
        label = getattr(g, "label", None)
        rows.append({"label": label if isinstance(label, str) and label else m, "metric": m, "current": cur,
                     "target": target, "progress": progress, "deadline": deadline, "days_left": days_left, "status": status})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- weekly summary

def weekly_summary(week_start: pd.Timestamp, days: pd.DataFrame, load: pd.DataFrame, rides: pd.DataFrame,
                   rhr_base: pd.DataFrame, sleep: pd.DataFrame, events: pd.DataFrame | None = None) -> str:
    """Markdown summary of one Monday–Sunday week, compared with the previous four."""
    ws = pd.Timestamp(week_start).normalize()
    we = ws + pd.Timedelta(days=6)
    week = days[(days["day"] >= ws) & (days["day"] <= we)]
    prev = days[(days["day"] >= ws - pd.Timedelta(weeks=4)) & (days["day"] < ws)]
    lines = [f"# Training week {ws:%d %b} – {we:%d %b %Y}", ""]
    hrs, prev_hrs = week["hours"].sum(), prev["hours"].sum() / 4
    lines.append(f"**Volume:** {hrs:.1f} h in {int(week['sessions'].sum())} sessions "
                 f"(4-week average {prev_hrs:.1f} h).")
    if not week.empty:
        by = week.groupby("sport").agg(hours=("hours", "sum"), sessions=("sessions", "sum"))
        lines += [f"- {sport}: {r.sessions:.0f} session{'s' if r.sessions != 1 else ''}, {r.hours:.1f} h" for sport, r in by.iterrows()]
    if not load.empty:
        l = load.assign(day=pd.to_datetime(load["day"])).set_index("day")
        a, b = l["ctl"].asof(ws - pd.Timedelta(days=1)), l["ctl"].asof(we)
        lines.append(f"\n**Fitness (CTL):** {a:.0f} → {b:.0f} ({b - a:+.1f}); form at week end {l['tsb'].asof(we):+.0f}. "
                     "(Garmin-recorded sessions only: StrongLifts workouts have no load value.)")
    r = rides[(pd.to_datetime(rides["day"]) >= ws) & (pd.to_datetime(rides["day"]) <= we)]
    if not r.empty and r["norm_power_w"].notna().any():
        top = r.loc[r["norm_power_w"].idxmax()]
        lines.append(f"**Best ride:** {top['name']} — NP {top['norm_power_w']:.0f} W, {top['duration_s'] / 60:.0f} min.")
    b = rhr_base[(pd.to_datetime(rhr_base["day"]) >= ws) & (pd.to_datetime(rhr_base["day"]) <= we)]
    if not b.empty:
        lines.append(f"**Resting HR:** {b['resting_hr'].mean():.0f} bpm on {len(b)} well-measured days"
                     + (f", {int(b['elevated'].sum())} elevated." if b["elevated"].any() else ", none elevated."))
    s = sleep[(pd.to_datetime(sleep["day"]) >= ws) & (pd.to_datetime(sleep["day"]) <= we) & (sleep["sleep_h"] >= 3)]
    if not s.empty:
        lines.append(f"**Sleep:** {len(s)} nights tracked, median {s['sleep_h'].median():.1f} h, score {s['score'].median():.0f}.")
    if events is not None and not events.empty:
        e = events[(events["end_date"] >= ws) & (events["date"] <= we)]
        for r in e.itertuples():
            lines.append(f"**{r.type.capitalize()}:** {r.note or ''} ({r.date:%d %b}"
                         + (f"–{r.end_date:%d %b}" if r.end_date != r.date else "") + ")")
    if week.empty:
        lines.append("\nNo training recorded this week.")
    return "\n".join(lines)
