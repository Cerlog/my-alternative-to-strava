"""Daily readiness score and sleep analysis (Health page).

The Fenix 6X has no Garmin "Training Readiness", so this builds a transparent
one from signals you do have. Each component costs points from 100 only when it
is worse than *your* normal; missing components are skipped (and listed), so a
score built from one signal is shown with low confidence.

Components (max penalty):
- resting HR above baseline        4 points per bpm over        (40)
- overnight HRV below its baseline 1 point per % below          (25)
- last night's sleep               score below 75, or < 7 h     (25)
- yesterday's stress               average above 40             (15)
- training form (TSB / CTL)        below -25% of fitness        (20)
Level: >= 75 ready, 50–74 caution, < 50 recover.
These weights are judgement calls, not validated science; adjust them in this file.
"""

import numpy as np
import pandas as pd

MAIN_SLEEP_MIN_H = 3  # shorter "sleeps" are naps and don't describe the night


def main_sleep(sleep: pd.DataFrame) -> pd.DataFrame:
    """Nights only (naps < 3 h removed)."""
    return sleep[sleep["sleep_h"] >= MAIN_SLEEP_MIN_H].copy()


def hrv_baseline(sleep: pd.DataFrame) -> pd.DataFrame:
    """Overnight HRV against its own rolling 60-day median (today excluded).

    HRV (rMSSD) drops with illness, stress, alcohol and accumulated fatigue,
    and is very individual, so only the deviation from your baseline matters.
    A longer window than RHR because you have few nights.
    Returns: day, hrv_ms, hrv_baseline, hrv_dev_pct
    """
    s = main_sleep(sleep).dropna(subset=["hrv_ms"])
    if s.empty:
        return pd.DataFrame(columns=["day", "hrv_ms", "hrv_baseline", "hrv_dev_pct"])
    x = s.assign(day=pd.to_datetime(s["day"])).set_index("day")["hrv_ms"].sort_index()
    roll = x.rolling("60D", closed="left")
    base = roll.median().where(roll.count() >= 3)
    return pd.DataFrame({"hrv_ms": x, "hrv_baseline": base, "hrv_dev_pct": (x / base - 1) * 100}).rename_axis("day").reset_index()


def daily_readiness(rhr_base: pd.DataFrame, sleep: pd.DataFrame, wellness: pd.DataFrame,
                    load: pd.DataFrame) -> pd.DataFrame:
    """Readiness per day that has at least one body signal (RHR, HRV or sleep).

    Returns: day, score, level, components (n used), rhr_pen, hrv_pen, sleep_pen, stress_pen, form_pen, notes
    """
    days = set(pd.to_datetime(rhr_base.dropna(subset=["deviation"])["day"]))
    ms = main_sleep(sleep).assign(day=lambda d: pd.to_datetime(d["day"]))
    days |= set(ms["day"])
    if not days:
        return pd.DataFrame(columns=["day", "score", "level", "components", "rhr_pen", "hrv_pen",
                                     "sleep_pen", "stress_pen", "form_pen", "notes"])
    rhr = rhr_base.assign(day=pd.to_datetime(rhr_base["day"])).set_index("day")["deviation"]
    hrv = hrv_baseline(sleep).set_index("day")["hrv_dev_pct"] if not ms.empty else pd.Series(dtype=float)
    sl = ms.set_index("day")
    stress = wellness.assign(day=pd.to_datetime(wellness["day"])).set_index("day")["stress_avg"]
    form = pd.Series(dtype=float)
    if not load.empty:
        l = load.assign(day=pd.to_datetime(load["day"])).set_index("day")
        form = (l["tsb"] / l["ctl"].where(l["ctl"] >= 5))

    rows = []
    for d in sorted(days):
        pens, notes = {}, []
        dev = rhr.get(d, np.nan)
        if pd.notna(dev):
            pens["rhr_pen"] = min(40.0, max(0.0, dev) * 4)
            if dev >= 3:
                notes.append(f"resting HR +{dev:.0f} bpm")
        h = hrv.get(d, np.nan)
        if pd.notna(h):
            pens["hrv_pen"] = min(25.0, max(0.0, -h))
            if h <= -10:
                notes.append(f"HRV {abs(h):.0f}% below normal")
        if d in sl.index:
            night = sl.loc[d]
            if pd.notna(night["score"]):
                pens["sleep_pen"] = min(25.0, max(0.0, (75 - night["score"]) * 0.8))
            else:
                pens["sleep_pen"] = min(25.0, max(0.0, (7 - night["sleep_h"]) * 8))
            if night["sleep_h"] < 6:
                notes.append(f"short sleep ({night['sleep_h']:.1f} h)")
        st_y = stress.get(d - pd.Timedelta(days=1), np.nan)
        if pd.notna(st_y):
            pens["stress_pen"] = min(15.0, max(0.0, (st_y - 40) * 0.6))
            if st_y > 50:
                notes.append(f"high stress yesterday ({st_y:.0f})")
        f = form.get(d, np.nan)
        if pd.notna(f):
            pens["form_pen"] = min(20.0, max(0.0, (-0.25 - f) * 40))
            if f < -0.25:
                notes.append("training fatigue")
        body = {"rhr_pen", "hrv_pen", "sleep_pen"} & pens.keys()
        if not body:
            continue
        score = 100 - sum(pens.values())
        level = "ready" if score >= 75 else "caution" if score >= 50 else "recover"
        rows.append({"day": d, "score": round(score), "level": level, "components": len(pens),
                     **{k: pens.get(k, np.nan) for k in ["rhr_pen", "hrv_pen", "sleep_pen", "stress_pen", "form_pen"]},
                     "notes": ", ".join(notes) or "all signals normal"})
    return pd.DataFrame(rows)


def sleep_insight(sleep: pd.DataFrame) -> str:
    s = main_sleep(sleep)
    if s.empty:
        return ""
    stages = s[["deep_h", "light_h", "rem_h"]].sum()
    share = stages / stages.sum()
    text = (f"{len(s)} nights recorded (last {pd.Timestamp(s['day'].max()):%d %b %Y}). Median {s['sleep_h'].median():.1f} h "
            f"of sleep, score {s['score'].median():.0f}; {(s['sleep_h'] >= 7).mean():.0%} of nights reach 7 h. "
            f"Stages: {share['deep_h']:.0%} deep, {share['light_h']:.0%} light, {share['rem_h']:.0%} REM "
            "(typical adults: 13–23% deep, 20–25% REM).")
    return text


def sleep_vs_training(sleep: pd.DataFrame, load: pd.DataFrame) -> str:
    s = main_sleep(sleep)
    if len(s) < 10 or load.empty:
        return ""
    l = load.assign(day=pd.to_datetime(load["day"])).set_index("day")["load"]
    s = s.assign(prev_load=l.reindex(pd.to_datetime(s["day"]) - pd.Timedelta(days=1)).fillna(0).to_numpy())
    hard, easy = s[s["prev_load"] >= 80], s[s["prev_load"] == 0]
    if len(hard) < 3 or len(easy) < 3:
        return ""
    return (f"After hard training days (load ≥ 80, {len(hard)} nights) you slept {hard['sleep_h'].median():.1f} h with "
            f"HRV {hard['hrv_ms'].median():.0f} ms; after rest days ({len(easy)} nights) {easy['sleep_h'].median():.1f} h "
            f"and {easy['hrv_ms'].median():.0f} ms.")
