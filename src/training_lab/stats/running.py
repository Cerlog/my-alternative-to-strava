"""Running analysis (Running page).

Input `runs`: activities WHERE sport = 'running' with distance_m, duration_s,
moving_s, avg_hr, run_cadence, stride_length_cm, ground_contact_ms,
vertical_osc_cm, indoor. Treadmill (indoor) distance comes from the watch's
wrist-based estimate unless calibrated, so pace on treadmill runs is less
reliable than outdoors; functions keep an `indoor` flag so charts can split it.
"""

import pandas as pd


def per_run(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per run with pace and running economy.

    - pace_min_km: moving time / distance (falls back to elapsed time).
    - efficiency: speed (m/min) per heartbeat (bpm), the running analogue of the
      cycling efficiency factor. Only runs >= 15 min with HR; rising = faster at
      the same heart rate.

    Returns: activity_id, day, indoor, km, pace_min_km, avg_hr, efficiency,
             run_cadence, stride_length_cm, ground_contact_ms, vertical_osc_cm
    """
    # < 500 m is an accidental start/stop, not a run (it would show e.g. 137 min/km).
    r = runs[(runs["distance_m"] >= 500) & (runs["duration_s"] > 0)].copy()
    t = r["moving_s"].where(r["moving_s"] > 0, r["duration_s"])
    r["km"] = r["distance_m"] / 1000
    r["pace_min_km"] = t / 60 / r["km"]
    speed_m_min = r["distance_m"] / (t / 60)
    ok = (t >= 15 * 60) & (r["avg_hr"] > 0)
    r["efficiency"] = (speed_m_min / r["avg_hr"]).where(ok)
    r["day"] = pd.to_datetime(r["day"])
    cols = ["activity_id", "day", "indoor", "km", "pace_min_km", "avg_hr", "efficiency",
            "run_cadence", "stride_length_cm", "ground_contact_ms", "vertical_osc_cm"]
    return r[cols].sort_values("day").reset_index(drop=True)


def weekly_volume(runs: pd.DataFrame) -> pd.DataFrame:
    """Kilometres and number of runs per week (Monday start), weeks without runs = 0.

    Returns: week (datetime), km (float), runs (int)
    """
    if runs.empty:
        return pd.DataFrame(columns=["week", "km", "runs"])
    week = pd.to_datetime(runs["day"]).dt.to_period("W-SUN").dt.start_time
    g = runs.assign(week=week, km=runs["distance_m"] / 1000).groupby("week").agg(km=("km", "sum"), runs=("km", "size"))
    g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="W-MON"), fill_value=0)
    return g.rename_axis("week").reset_index()


def insight(per: pd.DataFrame) -> str:
    """Trend sentence for the running page."""
    if per.empty:
        return ""
    last = per.iloc[-1]
    gap = (pd.Timestamp.today().normalize() - last["day"]).days
    text = f"{len(per)} runs, {per['km'].sum():.0f} km in total; last run {last['day']:%d %b %Y} ({gap} days ago)."
    out = per[~per["indoor"]].dropna(subset=["pace_min_km"])
    if len(out) >= 2:
        fastest = out.loc[out["pace_min_km"].idxmin()]
        text += f" Fastest outdoor pace: {_pace(fastest['pace_min_km'])}/km on {fastest['day']:%d %b %Y}."
    eff = per.dropna(subset=["efficiency"])
    if len(eff) >= 6:
        n = min(5, len(eff) // 2)
        a, b = eff.tail(n)["efficiency"].median(), eff.iloc[-2 * n:-n]["efficiency"].median()
        text += f" Efficiency of your last {n} runs {a:.2f} vs {b:.2f} before ({'up' if a > b else 'down'})."
    return text


def _pace(minutes: float) -> str:
    m, s = divmod(round(minutes * 60), 60)
    return f"{m}:{s:02d}"


# --------------------------------------------------------------------------- VDOT (Jack Daniels)
# Daniels & Gilbert's equations: oxygen cost of running at v (m/min) and the
# fraction of VO2max sustainable for t minutes. Garmin's running VO2max is used
# as VDOT; it's a close stand-in (both are pace-vs-effort estimates).

import numpy as np  # noqa: E402

RACES = {"5 km": 5000, "10 km": 10000, "Half marathon": 21097.5, "Marathon": 42195}


def _vo2_cost(v: float) -> float:
    return -4.60 + 0.182258 * v + 0.000104 * v * v


def _sustainable_fraction(t_min: float) -> float:
    return 0.8 + 0.1894393 * np.exp(-0.012778 * t_min) + 0.2989558 * np.exp(-0.1932605 * t_min)


def predict_time(vdot: float, distance_m: float) -> float:
    """Predicted race time in minutes for a VDOT (bisection on Daniels' equations)."""
    lo, hi = 1.0, 600.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _vo2_cost(distance_m / mid) / _sustainable_fraction(mid) > vdot:
            lo = mid  # too fast for this VDOT -> needs more time
        else:
            hi = mid
    return (lo + hi) / 2


def race_predictions(vdot: float, best_runs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Predicted times from VDOT, plus a Riegel prediction (T2 = T1 x (D2/D1)^1.06)
    from your best actual outdoor run of 3 km or more.

    Returns: race, vdot_time_min, vdot_pace, riegel_time_min
    """
    rows = []
    ref = None
    if best_runs is not None and not best_runs.empty:
        b = best_runs[(~best_runs["indoor"]) & (best_runs["km"] >= 3)].dropna(subset=["pace_min_km"])
        if not b.empty:
            ref = b.loc[b["pace_min_km"].idxmin()]
    for race, d in RACES.items():
        t = predict_time(vdot, d)
        riegel = (ref["pace_min_km"] * ref["km"]) * (d / (ref["km"] * 1000)) ** 1.06 if ref is not None else np.nan
        rows.append({"race": race, "vdot_time_min": t, "vdot_pace": _pace(t / (d / 1000)), "riegel_time_min": riegel})
    return pd.DataFrame(rows)


def pace_zones(vdot: float) -> pd.DataFrame:
    """Daniels' training paces as % of VO2max -> min/km.

    E (easy) 59–74%, M (marathon) 75–84%, T (threshold) 83–88%, I (interval) 95–100%,
    R (repetition) 105–110%. Returns: zone, purpose, fast_pace, slow_pace
    """
    def pace_at(frac):
        # solve _vo2_cost(v) = frac * vdot for v (quadratic), return min/km
        a, b, c = 0.000104, 0.182258, -4.60 - frac * vdot
        v = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
        return 1000 / v

    zones = [("E easy", "aerobic base, most of your running", 0.59, 0.74),
             ("M marathon", "long steady runs", 0.75, 0.84),
             ("T threshold", "comfortably hard, ~1 h race effort", 0.83, 0.88),
             ("I interval", "3–5 min reps, VO2max", 0.95, 1.00),
             ("R repetition", "short fast reps, economy", 1.05, 1.10)]
    return pd.DataFrame([{"zone": z, "purpose": p, "fast_pace": _pace(pace_at(hi)), "slow_pace": _pace(pace_at(lo))}
                         for z, p, lo, hi in zones])


def format_minutes(t: float) -> str:
    if np.isnan(t):
        return "–"
    h, rem = divmod(round(t * 60), 3600)
    return f"{h}:{rem // 60:02d}:{rem % 60:02d}" if h else f"{rem // 60}:{rem % 60:02d}"


# --------------------------------------------------------------------------- running HR

def running_hr_profile(samples: pd.DataFrame) -> dict:
    """Running max HR and LTHR estimate from run samples (smart recording, ~6 s).

    LTHR ≈ the highest 20-minute average HR in any run (the HR you could hold for
    a hard 20–30 min effort, as in Friel's run test); max HR = highest 30-s average.
    Running LTHR is typically 5–10 bpm higher than cycling LTHR.
    Returns: {"max_hr", "lthr", "runs"}
    """
    s = samples.dropna(subset=["hr"])
    out = {"max_hr": np.nan, "lthr": np.nan, "runs": 0}
    best20, top = [], []
    for _, g in s.sort_values(["activity_id", "t_s"]).groupby("activity_id"):
        x = g.set_index(pd.to_timedelta(g["t_s"], unit="s"))["hr"]
        top.append(x.rolling("30s").mean().max())
        r20 = x.rolling("1200s").mean()
        r20 = r20[r20.index >= r20.index[0] + pd.Timedelta(seconds=1200)]
        if len(r20):
            best20.append(r20.max())
    out.update(max_hr=float(np.nanmax(top)) if top else np.nan,
               lthr=float(np.nanmax(best20)) if best20 else np.nan, runs=len(best20))
    return out


def run_trace(samples: pd.DataFrame) -> pd.DataFrame:
    """Pace and HR through one run, smoothed over 30 s. Returns: minutes, pace_min_km, hr"""
    s = samples.sort_values("t_s").copy()
    if s.empty:
        return pd.DataFrame(columns=["minutes", "pace_min_km", "hr"])
    idx = pd.to_timedelta(s["t_s"], unit="s")
    speed = pd.Series(s["speed_mps"].to_numpy(), index=idx).rolling("30s").mean()
    hr = pd.Series(s["hr"].to_numpy(), index=idx).rolling("30s").mean()
    pace = (1000 / speed / 60).where(speed > 0.8)  # slower than ~21 min/km = walking/standing
    return pd.DataFrame({"minutes": s["t_s"].to_numpy() / 60, "pace_min_km": pace.to_numpy(), "hr": hr.to_numpy()})
