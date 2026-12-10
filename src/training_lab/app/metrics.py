"""Assemble every metric series once (cached) for the Overview, Statistics and goals."""

import pandas as pd
import streamlit as st

from training_lab import settings
from training_lab.app import data
from training_lab.stats import cycling, overview, physiology, strength, wellness


@st.cache_data(ttl=600)
def base_frames() -> dict[str, pd.DataFrame]:
    acts = data.all_activities()
    rides = acts[acts["sport"] == "cycling"]
    sets = data.load("SELECT * FROM stronglifts_sets ORDER BY day")
    workouts = data.load("SELECT * FROM stronglifts_workouts ORDER BY day")
    well = data.wellness()
    sessions = strength.flag_suspect(strength.per_session(sets)) if not sets.empty else strength.per_session(sets)
    return {
        "acts": acts, "rides": rides, "sets": sets, "workouts": workouts, "sessions": sessions,
        "well": well, "sleep": data.sleep(), "steps": data.load("SELECT * FROM daily_steps ORDER BY day"),
        "curve": data.power_curve(), "vo2": data.load("SELECT * FROM vo2max_daily ORDER BY day"),
        "weight": data.body_weight(), "rhr_base": wellness.rhr_baseline(well),
        "load": cycling.training_load_model(acts),
        "days": overview.training_days(acts, workouts, settings.get("strength_default_hours")),
    }


# (label, unit, description) per metric key
SERIES_INFO = {
    "ftp_w": ("FTP estimate", "W", "95% of best 20 min in the trailing 6 weeks, on each ride day"),
    "cp_w": ("Critical power", "W", "CP from the 5/10/20-min bests per 6-week block"),
    "vo2max_cycling": ("VO2max (cycling)", "ml/kg/min", "Garmin's estimate on update days"),
    "vo2max_running": ("VO2max (running)", "ml/kg/min", "Garmin's estimate on update days"),
    "ctl_weekly": ("Fitness (CTL), weekly", "", "CTL on each Sunday (weekly to limit day-to-day autocorrelation)"),
    "hours_weekly": ("Training hours per week", "h", "all sports incl. StrongLifts, weeks with any training"),
    "ef": ("Ride efficiency (NP/HR)", "", "steady rides only"),
    "resting_hr": ("Resting HR", "bpm", "days worn 4 h+"),
    "sleep_rhr": ("Sleeping resting HR", "bpm", "nights with sleep tracking"),
    "hrv_ms": ("Overnight HRV", "ms", "nights with sleep tracking"),
    "sleep_h": ("Sleep duration", "h", "nights (naps excluded)"),
    "steps": ("Daily steps", "steps", "tracked days"),
    "weight_kg": ("Body weight", "kg", "your weigh-ins"),
}


@st.cache_data(ttl=600)
def all_series() -> dict[str, pd.DataFrame]:
    """metric key -> DataFrame(day, value). Strength 1RMs use suspect-free sessions."""
    f = base_frames()
    out: dict[str, pd.DataFrame] = {}

    def put(key, df, col):
        d = df[["day", col]].rename(columns={col: "value"}).dropna()
        out[key] = d.assign(day=pd.to_datetime(d["day"])).sort_values("day").reset_index(drop=True)

    est = cycling.estimate_ftp(f["curve"])
    put("ftp_w", est[est["method"] == "95% of 20 min"], "ftp_w")
    put("cp_w", physiology.cp_model(f["curve"]), "cp_w")
    vo2 = f["vo2"]
    put("vo2max_cycling", vo2[vo2["sport"] == "cycling"], "vo2max")
    put("vo2max_running", vo2[vo2["sport"] == "running"], "vo2max")
    if not f["load"].empty:
        l = f["load"].assign(day=pd.to_datetime(f["load"]["day"])).set_index("day")["ctl"].resample("W-SUN").last()
        put("ctl_weekly", l.rename("ctl").reset_index(), "ctl")
    wk = overview.weekly_by_sport(f["days"]).groupby("week", as_index=False)["hours"].sum().rename(columns={"week": "day"})
    put("hours_weekly", wk, "hours")
    put("ef", cycling.efficiency_factor(f["rides"]), "ef")
    put("resting_hr", f["rhr_base"], "resting_hr")
    nights = f["sleep"][f["sleep"]["sleep_h"] >= 3]
    put("sleep_rhr", nights, "sleep_rhr")
    put("hrv_ms", nights, "hrv_ms")
    put("sleep_h", nights, "sleep_h")
    put("steps", f["steps"].astype({"steps": float}), "steps")
    put("weight_kg", f["weight"], "weight_kg")
    clean = strength.clean(f["sessions"]) if not f["sessions"].empty else f["sessions"]
    for ex in strength.MAIN_LIFTS:
        s = clean[clean["exercise"] == ex]
        if not s.empty:
            put(f"e1rm:{ex}", s, "e1rm_kg")
    return out


def series_label(key: str) -> tuple[str, str, str]:
    if key.startswith("e1rm:"):
        ex = key.split(":", 1)[1]
        return f"{ex} estimated 1RM", "kg", "best Epley estimate per session (suspect sessions excluded)"
    return SERIES_INFO.get(key, (key, "", ""))


def current_values() -> dict[str, float]:
    """Latest value of each goal metric."""
    f = base_frames()
    s = all_series()
    today = pd.Timestamp.today().normalize()
    cur: dict[str, float] = {}
    for key in ["ftp_w", "vo2max_cycling", "weight_kg"]:
        if key in s and not s[key].empty:
            cur["vo2max" if key == "vo2max_cycling" else key] = float(s[key]["value"].iloc[-1])
    if not f["load"].empty:
        cur["ctl"] = float(f["load"]["ctl"].iloc[-1])
    four = f["days"][f["days"]["day"] > today - pd.Timedelta(weeks=4)]
    cur["hours_per_week"] = float(four["hours"].sum() / 4)
    cur["rides_per_week"] = float(four.loc[four["sport"] == "cycling", "sessions"].sum() / 4)
    from training_lab.stats import walking

    cur["tenk_days_month"] = float(walking.month_to_date(walking.tenk_days(f["steps"])))
    b = f["rhr_base"].dropna(subset=["baseline"])
    if not b.empty:
        cur["resting_hr"] = float(b["baseline"].iloc[-1])
    for key, d in s.items():
        if key.startswith("e1rm:") and not d.empty:
            recent = d[d["day"] > d["day"].max() - pd.Timedelta(days=90)]
            cur[key] = float(recent["value"].max())
    return cur


def value_at(metric: str, day: pd.Timestamp) -> float:
    """A goal metric's value on (or just before) a date, for 'progress since start'."""
    if metric == "tenk_days_month":
        return 0.0  # a monthly count restarts at 0 every month
    s = all_series()
    key = {"vo2max": "vo2max_cycling"}.get(metric, metric)
    if metric == "ctl":
        l = base_frames()["load"]
        if l.empty:
            return float("nan")
        return float(l.assign(day=pd.to_datetime(l["day"])).set_index("day")["ctl"].asof(day))
    if key in s and not s[key].empty:
        d = s[key].set_index("day")["value"]
        v = d.asof(day)
        return float(v if pd.notna(v) else d.iloc[0])
    return float("nan")


@st.cache_data(ttl=600)
def feed() -> pd.DataFrame:
    """Every session across sports, newest first (Activities, Workout and Summaries pages)."""
    from training_lab.stats import summaries

    f = base_frames()
    return summaries.activity_feed(f["acts"], f["workouts"], settings.get("strength_default_hours"))
