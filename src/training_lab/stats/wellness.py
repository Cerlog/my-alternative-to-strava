"""Resting heart rate monitoring and daily wellness (Health page).

Input `wellness`: wellness_daily (day, resting_hr, stress_avg, stress_high_min,
stress_rest_min, bb_charged, bb_drained, bb_max, bb_min, im_moderate, im_vigorous).

Why resting HR: when your body fights an infection, is overreached, under-slept,
dehydrated or stressed, resting HR typically rises a few bpm, often 1–3 days
before you feel symptoms (seen in large wearable studies, e.g. Stanford's COVID
work, Radin et al. 2020). The signal is *personal*: 60 bpm can be high for one
person and low for another, so everything here is relative to your own baseline.

Caveat for your data: you don't wear the watch at night, so Garmin's resting HR
is the calmest 30 minutes of the time you *did* wear it. On short-wear days
(e.g. only during a ride) that "rest" isn't rest: median RHR is ~67 bpm on days
worn < 4 h vs ~54 bpm on days worn 8 h+. So baseline and alerts only use days
with at least MIN_WEAR_HOURS of wear (`worn_min`, minutes with a stress reading).
Raise it to 8+ once you wear the watch overnight. Single elevated days are
flagged more softly than runs of consecutive days.
"""

import numpy as np
import pandas as pd

BASELINE_DAYS = 28     # rolling window for "normal you"
MIN_BASELINE_N = 7     # need at least this many measured days in the window
ELEVATED_BPM = 5       # absolute floor for "clearly elevated"
SPREAD_K = 2.0         # ... or this many robust standard deviations, whichever is larger
MIN_WEAR_HOURS = 4     # days worn less than this give an unreliable resting HR


def rhr_quality(wellness: pd.DataFrame, min_wear_hours: float = MIN_WEAR_HOURS) -> pd.DataFrame:
    """Every day with a resting HR, labelled by how trustworthy it is.

    Returns: day, resting_hr, worn_h, quality ("reliable" 8 h+, "usable", "too short")
    """
    w = wellness.dropna(subset=["resting_hr"])
    worn_h = w["worn_min"].fillna(0) / 60
    quality = np.select([worn_h >= 8, worn_h >= min_wear_hours], ["reliable (8 h+)", "usable"], "too short")
    return pd.DataFrame({"day": pd.to_datetime(w["day"]), "resting_hr": w["resting_hr"],
                         "worn_h": worn_h, "quality": quality}).reset_index(drop=True)


def rhr_baseline(wellness: pd.DataFrame, min_wear_hours: float = MIN_WEAR_HOURS) -> pd.DataFrame:
    """Personal baseline and deviation for each measured day.

    Method:
    - baseline = rolling median of the previous 28 *calendar* days (today excluded,
      so a sick day doesn't raise its own baseline); median ignores outliers;
    - spread = 1.4826 x rolling median absolute deviation (a robust standard
      deviation), floored at 1.5 bpm so a very stable stretch doesn't flag noise;
    - threshold = baseline + max(5 bpm, 2 x spread);
    - deviation = resting_hr - baseline.
    Only days worn >= min_wear_hours count (see module docstring); days with
    fewer than 7 such days in the window get no baseline.

    Returns: day, resting_hr, baseline, spread, threshold, deviation, elevated (bool)
    """
    cols = ["day", "resting_hr", "baseline", "spread", "threshold", "deviation", "elevated"]
    w = wellness.dropna(subset=["resting_hr"])
    if "worn_min" in w:
        w = w[w["worn_min"].fillna(0) >= min_wear_hours * 60]
    if w.empty:
        return pd.DataFrame(columns=cols)
    s = w.assign(day=pd.to_datetime(w["day"])).set_index("day")["resting_hr"].sort_index()
    window = f"{BASELINE_DAYS}D"
    roll = s.rolling(window, closed="left")  # closed="left": today is not in its own baseline
    baseline = roll.median()
    n = roll.count()
    mad = s.rolling(window, closed="left").apply(lambda x: np.median(np.abs(x - np.median(x))), raw=True)
    spread = (1.4826 * mad).clip(lower=1.5)
    baseline = baseline.where(n >= MIN_BASELINE_N)
    threshold = baseline + np.maximum(ELEVATED_BPM, SPREAD_K * spread)
    out = pd.DataFrame({
        "resting_hr": s, "baseline": baseline, "spread": spread.where(baseline.notna()),
        "threshold": threshold, "deviation": s - baseline,
    })
    out["elevated"] = (out["resting_hr"] >= out["threshold"]).fillna(False)
    return out.rename_axis("day").reset_index()[cols]


def elevated_episodes(base: pd.DataFrame, loads: pd.DataFrame | None = None) -> pd.DataFrame:
    """Group elevated days into episodes and add context.

    An episode is a run of elevated days with at most one measured, non-elevated
    or unmeasured day in between (the watch isn't worn every day).
    Severity: "watch" = single day; "warning" = 2+ elevated days or a peak
    >= +8 bpm. `load_before` is the training load in the 2 days before the
    episode, to tell "hard training" apart from "maybe getting sick".

    Returns: start, end, days_elevated, peak_bpm_over, severity, load_before
    """
    cols = ["start", "end", "days_elevated", "peak_bpm_over", "severity", "load_before"]
    e = base[base["elevated"]].sort_values("day")
    if e.empty:
        return pd.DataFrame(columns=cols)
    gap = e["day"].diff().dt.days.fillna(99)
    episode = (gap > 2).cumsum()
    rows = []
    daily_load = None
    if loads is not None and not loads.empty:
        daily_load = loads.assign(day=pd.to_datetime(loads["day"])).set_index("day")["load"]
    for _, g in e.groupby(episode):
        start, end = g["day"].min(), g["day"].max()
        peak = float(g["deviation"].max())
        severity = "warning" if (len(g) >= 2 or peak >= 8) else "watch"
        before = float("nan")
        if daily_load is not None:
            before = float(daily_load.reindex(pd.date_range(start - pd.Timedelta(days=2), start - pd.Timedelta(days=1))).fillna(0).sum())
        rows.append((start, end, len(g), peak, severity, before))
    return pd.DataFrame(rows, columns=cols).sort_values("start", ascending=False).reset_index(drop=True)


def latest_status(base: pd.DataFrame, today: pd.Timestamp | None = None) -> dict:
    """Today's resting-HR status for the headline card.

    Returns: {"level": "ok" | "watch" | "warning" | "no_data", "headline": str, "detail": str}
    """
    today = (today or pd.Timestamp.today()).normalize()
    b = base.dropna(subset=["baseline"])
    if b.empty:
        return {"level": "no_data", "headline": "No baseline yet",
                "detail": f"Needs at least {MIN_BASELINE_N} days with resting HR in a {BASELINE_DAYS}-day window."}
    last = b.iloc[-1]
    age = (today - last["day"]).days
    if age > 3:
        return {"level": "no_data", "headline": "No recent measurement",
                "detail": f"Last reliable resting HR was {last['day']:%d %b %Y} ({age} days ago). Wear the "
                          f"watch at least {MIN_WEAR_HOURS} h a day (ideally overnight) to get daily readings."}
    recent = b[b["day"] >= last["day"] - pd.Timedelta(days=2)]
    n_elev = int(recent["elevated"].sum())
    detail = (f"Resting HR {last['resting_hr']:.0f} bpm vs your baseline {last['baseline']:.0f} "
              f"({last['deviation']:+.0f} bpm; flag above {last['threshold']:.0f}).")
    if n_elev >= 2 or (last["elevated"] and last["deviation"] >= 8):
        return {"level": "warning", "headline": "Resting HR clearly elevated",
                "detail": detail + " Several elevated days in a row often precede illness or signal "
                          "overreaching: favour rest or easy riding, sleep and fluids, and watch for symptoms."}
    if last["elevated"]:
        return {"level": "watch", "headline": "Resting HR up today",
                "detail": detail + " One high day is often stress, caffeine, heat or a hard session; "
                          "see if it persists tomorrow."}
    return {"level": "ok", "headline": "Resting HR normal", "detail": detail}


def load_vs_rhr(base: pd.DataFrame, loads: pd.DataFrame) -> dict:
    """Does a hard training day raise your next-day resting HR?

    Spearman rank correlation between training load on day t-1 and the RHR
    deviation on day t, plus the mean deviation after big (top-quartile) vs
    rest days. Spearman because the relation needn't be linear and loads are skewed.
    Returns: {"n": int, "spearman": float, "after_hard": float, "after_rest": float}
    """
    if base.empty or loads.empty:
        return {"n": 0, "spearman": float("nan"), "after_hard": float("nan"), "after_rest": float("nan")}
    l = loads.assign(day=pd.to_datetime(loads["day"])).set_index("day")["load"]
    b = base.dropna(subset=["deviation"]).set_index("day")
    prev_load = l.reindex(b.index - pd.Timedelta(days=1)).fillna(0).to_numpy()
    d = pd.DataFrame({"prev_load": prev_load, "dev": b["deviation"].to_numpy()})
    if len(d) < 10:
        return {"n": len(d), "spearman": float("nan"), "after_hard": float("nan"), "after_rest": float("nan")}
    hard = d["prev_load"] >= d.loc[d["prev_load"] > 0, "prev_load"].quantile(0.75) if (d["prev_load"] > 0).any() else d["prev_load"] > 0
    return {
        "n": len(d),
        "spearman": float(d["prev_load"].rank().corr(d["dev"].rank())),
        "after_hard": float(d.loc[hard & (d["prev_load"] > 0), "dev"].mean()),
        "after_rest": float(d.loc[d["prev_load"] == 0, "dev"].mean()),
    }


def weekly_intensity_minutes(wellness: pd.DataFrame) -> pd.DataFrame:
    """Intensity minutes per week, counted the WHO way (vigorous minutes count double).

    Returns: week (datetime), moderate (float), vigorous (float), total (float)
    """
    w = wellness.dropna(subset=["im_moderate", "im_vigorous"], how="all")
    if w.empty:
        return pd.DataFrame(columns=["week", "moderate", "vigorous", "total"])
    week = pd.to_datetime(w["day"]).dt.to_period("W-SUN").dt.start_time
    g = w.assign(week=week).groupby("week")[["im_moderate", "im_vigorous"]].sum()
    g.columns = ["moderate", "vigorous"]
    g["total"] = g["moderate"] + 2 * g["vigorous"]
    return g.reset_index()


def insight_rhr(base: pd.DataFrame, episodes: pd.DataFrame) -> str:
    m = base.dropna(subset=["resting_hr"])
    if m.empty:
        return ""
    m = m.assign(month=m["day"].dt.to_period("M"))
    monthly = m.groupby("month")["resting_hr"].median()
    first, last = monthly.iloc[0], monthly.iloc[-1]
    text = (f"{len(m)} well-measured days. Monthly median went from {first:.0f} bpm ({monthly.index[0]:%b %Y}) "
            f"to {last:.0f} bpm ({monthly.index[-1]:%b %Y}); lowest month {monthly.min():.0f} bpm "
            f"({monthly.idxmin():%b %Y}). A falling resting HR over months usually reflects better aerobic fitness.")
    warn = episodes[episodes["severity"] == "warning"] if not episodes.empty else episodes
    if len(warn):
        text += f" {len(warn)} warning episodes found; most recent {warn['start'].iloc[0]:%d %b %Y}."
    return text


def insight_load(stats: dict) -> str:
    if not stats["n"] or np.isnan(stats["spearman"]):
        return ""
    strength = abs(stats["spearman"])
    word = "no clear" if strength < 0.1 else "a weak" if strength < 0.3 else "a moderate" if strength < 0.5 else "a strong"
    text = f"Across {stats['n']} days: {word} link (Spearman {stats['spearman']:+.2f}) between yesterday's load and today's resting HR."
    if not np.isnan(stats["after_hard"]) and not np.isnan(stats["after_rest"]):
        text += (f" After your hardest days RHR averages {stats['after_hard']:+.1f} bpm vs baseline, "
                 f"after rest days {stats['after_rest']:+.1f} bpm.")
    return text
