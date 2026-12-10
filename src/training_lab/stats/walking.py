"""10,000-step days (Walking page and Overview goal).

A fixed threshold of 10,000 steps, independent of the step goal set in Garmin
(Garmin's goal can change or auto-adjust; this one never does).

Streaks are consecutive *calendar* days at or above the threshold. A day with no
watch data breaks a streak: there's no evidence you reached 10k that day.
"""

import pandas as pd

TENK = 10_000


def tenk_days(steps: pd.DataFrame, threshold: int = TENK) -> pd.DataFrame:
    """Tracked days with a flag. Returns: day, steps, tenk (bool)"""
    s = steps.dropna(subset=["steps"]).assign(day=lambda d: pd.to_datetime(d["day"])).sort_values("day")
    return pd.DataFrame({"day": s["day"].to_numpy(), "steps": s["steps"].to_numpy(),
                         "tenk": (s["steps"] >= threshold).to_numpy()})


def streaks(days: pd.DataFrame, today: pd.Timestamp | None = None) -> dict:
    """Current and longest run of consecutive 10k days, with dates.

    The current streak counts back from today (or yesterday, so a streak isn't
    broken before today's steps are in).
    Returns: {"current", "current_start", "longest", "longest_start", "longest_end", "total"}
    """
    out = {"current": 0, "current_start": pd.NaT, "longest": 0, "longest_start": pd.NaT,
           "longest_end": pd.NaT, "total": int(days["tenk"].sum()) if not days.empty else 0}
    hit = days.loc[days["tenk"], "day"].sort_values().reset_index(drop=True)
    if hit.empty:
        return out
    new_run = hit.diff().dt.days.ne(1)
    run_id = new_run.cumsum()
    runs = hit.groupby(run_id).agg(["min", "max", "size"])
    best = runs.loc[runs["size"].idxmax()]
    out.update(longest=int(best["size"]), longest_start=best["min"], longest_end=best["max"])
    today = (today or pd.Timestamp.today()).normalize()
    last = runs.iloc[-1]
    if last["max"] >= today - pd.Timedelta(days=1):
        out.update(current=int(last["size"]), current_start=last["min"])
    return out


def per_period(days: pd.DataFrame, freq: str = "M") -> pd.DataFrame:
    """10k days and tracked days per month ("M") or week ("W"), empty periods included.

    Returns: period, tenk_days, tracked_days, share (of tracked days)
    """
    cols = ["period", "tenk_days", "tracked_days", "share"]
    if days.empty:
        return pd.DataFrame(columns=cols)
    rule = "W-SUN" if freq == "W" else "M"
    p = days["day"].dt.to_period(rule)
    g = days.assign(p=p).groupby("p").agg(tenk_days=("tenk", "sum"), tracked_days=("tenk", "size"))
    g = g.reindex(pd.period_range(p.min(), p.max(), freq=rule), fill_value=0)
    g["share"] = (g["tenk_days"] / g["tracked_days"]).where(g["tracked_days"] > 0)
    return g.rename_axis("p").reset_index().assign(period=lambda d: d["p"].dt.start_time)[cols]


def month_to_date(days: pd.DataFrame, today: pd.Timestamp | None = None) -> int:
    """10k days so far this calendar month (the Overview goal metric `tenk_days_month`)."""
    today = (today or pd.Timestamp.today()).normalize()
    m = days[(days["day"] >= today.replace(day=1)) & (days["day"] <= today)]
    return int(m["tenk"].sum())


def insight(days: pd.DataFrame, s: dict, today: pd.Timestamp | None = None) -> str:
    if days.empty:
        return ""
    today = (today or pd.Timestamp.today()).normalize()
    text = f"{s['total']} days with 10,000+ steps out of {len(days)} tracked days ({s['total'] / len(days):.0%}). "
    if s["longest"] > 1:
        text += f"Longest streak {s['longest']} days ({s['longest_start']:%d %b} – {s['longest_end']:%d %b %Y})"
    elif s["longest"] == 1:
        text += "No two 10k days in a row yet, so your longest streak is 1 day"
    else:
        text += "No 10k day yet"
    text += f"; current streak {s['current']} day{'s' if s['current'] != 1 else ''}."
    m = per_period(days, "M")
    recent = m[m["period"] >= today.replace(day=1) - pd.DateOffset(months=2)]
    before = m[(m["period"] < today.replace(day=1) - pd.DateOffset(months=2)) &
               (m["period"] >= today.replace(day=1) - pd.DateOffset(months=14))]
    if len(before):
        a, b = recent["tenk_days"].mean(), before["tenk_days"].mean()
        word = "more" if a > b + 0.5 else "fewer" if a < b - 0.5 else "about as many"
        text += f" Last 3 months: {a:.1f} per month, {word} than the year before ({b:.1f} per month)."
    last = days.loc[days["tenk"], "day"].max()
    if pd.notna(last):
        text += f" Last 10k day: {last:%d %b %Y}."
    return text
