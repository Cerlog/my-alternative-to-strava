"""Your own notes and events (illness, injury, travel, races...) and what they tell the other data.

Stored in data/raw/manual/events.csv, written by the Journal page:
    date,end_date,type,note
    2025-09-08,2025-09-12,illness,cold
end_date is optional (single-day event).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from training_lab.config import RAW_DIR

EVENTS_CSV = RAW_DIR / "manual" / "events.csv"
EVENT_TYPES = ["illness", "injury", "travel", "race", "vacation", "stress", "alcohol", "poor sleep", "note"]
# Events that should show up as a bad day in body data — used to validate readiness.
BAD_DAY_TYPES = {"illness", "injury", "stress", "alcohol", "poor sleep"}
EVENT_COLUMNS = ["date", "end_date", "type", "note"]


def load_events(path: Path | None = None) -> pd.DataFrame:
    """Events with parsed dates; end_date defaults to date. Empty frame if no file."""
    path = path or EVENTS_CSV  # looked up at call time so tests can point it elsewhere
    try:
        e = pd.read_csv(path, dtype={"type": str, "note": str})
    except (FileNotFoundError, pd.errors.EmptyDataError):
        e = pd.DataFrame(columns=EVENT_COLUMNS)
    for c in EVENT_COLUMNS:
        if c not in e:
            e[c] = None
    e["date"] = pd.to_datetime(e["date"], errors="coerce")
    e["end_date"] = pd.to_datetime(e["end_date"], errors="coerce").fillna(e["date"])
    e["type"] = e["type"].fillna("note").str.strip().str.lower()
    e["note"] = e["note"].fillna("")
    e = e.dropna(subset=["date"])
    e["end_date"] = e[["date", "end_date"]].max(axis=1)
    return e[EVENT_COLUMNS].sort_values("date").reset_index(drop=True)


def save_events(events: pd.DataFrame, path: Path | None = None) -> None:
    path = path or EVENTS_CSV
    path.parent.mkdir(parents=True, exist_ok=True)
    e = events.dropna(subset=["date"]).copy()
    e.to_csv(path, index=False, columns=EVENT_COLUMNS, date_format="%Y-%m-%d")


def in_range(events: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Events overlapping [start, end]."""
    return events[(events["end_date"] >= start) & (events["date"] <= end)]


def event_days(events: pd.DataFrame, types: set[str] | None = None) -> pd.DatetimeIndex:
    """Every calendar day covered by (selected types of) events."""
    e = events if types is None else events[events["type"].isin(types)]
    days = [pd.date_range(r.date, r.end_date, freq="D") for r in e.itertuples()]
    return pd.DatetimeIndex(np.concatenate([d.values for d in days])) if days else pd.DatetimeIndex([])


def readiness_validation(ready: pd.DataFrame, events: pd.DataFrame, rides: pd.DataFrame) -> dict:
    """Does the readiness score mean anything for you?

    1. Around bad-day events (illness, injury, stress, alcohol, poor sleep): mean
       readiness in the 3 days before and during the event vs all other days.
       If the score works, it should be lower there.
    2. Next-day ride quality: Spearman correlation between readiness and the next
       ride's efficiency (NP / HR) relative to your rolling 60-day median, so
       general fitness changes don't drive the result.
    Returns: {"n_events", "bad_mean", "other_mean", "n_bad_days", "warned_share",
              "ride_n", "ride_rho", "ride_p", "pairs" (DataFrame for the scatter)}
    """
    from scipy import stats as sps

    out = {"n_events": 0, "bad_mean": np.nan, "other_mean": np.nan, "n_bad_days": 0, "warned_share": np.nan,
           "ride_n": 0, "ride_rho": np.nan, "ride_p": np.nan, "pairs": pd.DataFrame(columns=["readiness", "ef_vs_normal"])}
    if ready.empty:
        return out
    r = ready.assign(day=pd.to_datetime(ready["day"])).set_index("day")["score"]
    bad = events[events["type"].isin(BAD_DAY_TYPES)]
    out["n_events"] = len(bad)
    if len(bad):
        window = pd.DatetimeIndex(np.concatenate([
            pd.date_range(e.date - pd.Timedelta(days=3), e.end_date, freq="D").values for e in bad.itertuples()]))
        is_bad = r.index.isin(window)
        out.update(bad_mean=float(r[is_bad].mean()) if is_bad.any() else np.nan,
                   other_mean=float(r[~is_bad].mean()) if (~is_bad).any() else np.nan, n_bad_days=int(is_bad.sum()))
        warned = []
        for e in bad.itertuples():
            pre = r[(r.index >= e.date - pd.Timedelta(days=3)) & (r.index <= e.date)]
            if len(pre):
                warned.append(bool((pre < 75).any()))
        out["warned_share"] = float(np.mean(warned)) if warned else np.nan

    rd = rides.dropna(subset=["norm_power_w", "avg_hr"]).assign(day=lambda d: pd.to_datetime(d["day"]))
    if not rd.empty:
        ef = (rd["norm_power_w"] / rd["avg_hr"]).groupby(rd["day"]).max().sort_index()
        rel = ef / ef.rolling("60D", min_periods=3).median() - 1
        prev_ready = r.reindex(rel.index - pd.Timedelta(days=1))
        prev_ready.index = rel.index
        same_ready = r.reindex(rel.index)
        score = same_ready.fillna(prev_ready)  # readiness that morning (or the evening before)
        pairs = pd.DataFrame({"readiness": score, "ef_vs_normal": rel * 100}).dropna()
        out["pairs"] = pairs.reset_index()
        out["ride_n"] = len(pairs)
        if len(pairs) >= 8 and pairs["readiness"].nunique() > 2:
            res = sps.spearmanr(pairs["readiness"], pairs["ef_vs_normal"])
            out.update(ride_rho=float(res.statistic), ride_p=float(res.pvalue))
    return out


def validation_sentence(v: dict) -> str:
    parts = []
    if v["n_events"] == 0:
        parts.append("No illness/injury/stress events logged yet: add them on the Journal page to test the score.")
    elif np.isnan(v["bad_mean"]):
        parts.append(f"{v['n_events']} bad-day events logged, but none fall on days with a readiness score.")
    else:
        diff = v["bad_mean"] - v["other_mean"]
        parts.append(f"Around your {v['n_events']} logged bad-day events readiness averaged {v['bad_mean']:.0f} vs "
                     f"{v['other_mean']:.0f} on other days ({diff:+.0f}, {v['n_bad_days']} days)"
                     + (f"; it dipped below 75 in the 3 days before {v['warned_share']:.0%} of them." if not np.isnan(v["warned_share"]) else "."))
    if v["ride_n"] >= 8 and not np.isnan(v["ride_rho"]):
        sig = "significant" if v["ride_p"] < 0.05 else "not significant"
        parts.append(f"Readiness vs next ride's efficiency: Spearman ρ = {v['ride_rho']:+.2f} over {v['ride_n']} rides ({sig}).")
    else:
        parts.append(f"Only {v['ride_n']} rides have a readiness score that morning: too few to test ride quality.")
    return " ".join(parts)
