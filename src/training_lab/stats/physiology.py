"""Personal physiology from ride data: HR profile & zones, critical power model, W' balance."""

import numpy as np
import pandas as pd

# Friel cycling zones as % of lactate threshold HR (LTHR), merged to 5 zones.
HR_ZONE_EDGES = [0, 0.81, 0.90, 0.94, 1.00, 2.0]
HR_ZONE_NAMES = ["Z1 recovery", "Z2 endurance", "Z3 tempo", "Z4 threshold", "Z5 VO2max+"]


def _rolling_window(g: pd.DataFrame, col: str, seconds: int) -> pd.Series:
    s = g.set_index(pd.to_timedelta(g["t_s"], unit="s"))[col]
    return s.rolling(f"{seconds}s", min_periods=int(seconds * 0.8)).mean()


def hr_profile(samples: pd.DataFrame, rides: pd.DataFrame) -> dict:
    """Estimate max HR and lactate-threshold HR from your rides.

    - max HR: the highest 5-second average HR in any ride (sub-second spikes are
      usually strap artefacts), checked against Garmin's per-ride max.
    - LTHR: in each ride with power and HR, find the best 20-minute power window
      and take the average HR in that window; LTHR = median of the top 3 such
      windows by power. A hard 20-min effort averages close to LTHR (Friel's
      field test uses the last 20 min of a 30-min all-out effort).
    Returns: {"max_hr", "lthr", "lthr_rides", "garmin_max_hr"}
    """
    out = {"max_hr": np.nan, "lthr": np.nan, "lthr_rides": 0,
           "garmin_max_hr": float(rides["max_hr"].max()) if "max_hr" in rides and rides["max_hr"].notna().any() else np.nan}
    s = samples.dropna(subset=["hr"])
    if s.empty:
        return out
    tops, windows = [], []
    for aid, g in s.sort_values(["activity_id", "t_s"]).groupby("activity_id"):
        hr5 = _rolling_window(g, "hr", 5)
        tops.append(hr5.max())
        if g["power_w"].notna().sum() > 1500:
            gp = g.dropna(subset=["power_w"])
            p20 = _rolling_window(gp, "power_w", 1200)
            p20 = p20[p20.index >= p20.index[0] + pd.Timedelta(seconds=1200)]  # full 20-min windows only
            if p20.notna().any():
                end = p20.idxmax()
                win = gp.set_index(pd.to_timedelta(gp["t_s"], unit="s")).loc[end - pd.Timedelta(seconds=1200):end]
                windows.append((p20.max(), win["hr"].mean()))
    out["max_hr"] = float(np.nanmax(tops)) if tops else np.nan
    if windows:
        top = sorted(windows, reverse=True)[:3]
        out["lthr"] = float(np.median([h for _, h in top]))
        out["lthr_rides"] = len(windows)
    return out


def hr_zone_bounds(lthr: float) -> pd.DataFrame:
    """Your HR zones in bpm. Returns: zone, low_bpm, high_bpm"""
    edges = [round(e * lthr) for e in HR_ZONE_EDGES]
    return pd.DataFrame({"zone": HR_ZONE_NAMES, "low_bpm": edges[:-1], "high_bpm": [*edges[1:-1], None]})


def own_zone_time(samples: pd.DataFrame, rides: pd.DataFrame, lthr: float) -> pd.DataFrame:
    """Hours per month in your own HR zones, from the per-second samples (time-weighted).

    Returns: month, zone, hours
    """
    s = samples.dropna(subset=["hr"]).sort_values(["activity_id", "t_s"])
    if s.empty or not lthr:
        return pd.DataFrame(columns=["month", "zone", "hours"])
    dt = s.groupby("activity_id")["t_s"].diff().shift(-1).clip(lower=0, upper=5).fillna(0)
    s = s.assign(dt=dt, zone=pd.cut(s["hr"] / lthr, HR_ZONE_EDGES, labels=HR_ZONE_NAMES, right=False))
    s = s.merge(rides[["activity_id", "day"]], on="activity_id")
    s["month"] = pd.to_datetime(s["day"]).dt.to_period("M").dt.start_time
    g = s.groupby(["month", "zone"], observed=False)["dt"].sum() / 3600
    return g.rename("hours").reset_index()


# --------------------------------------------------------------------------- critical power & W'

def cp_model(curve: pd.DataFrame, weeks: int = 6) -> pd.DataFrame:
    """Critical power (CP) and W' per 6-week block from the 5/10/20-min bests.

    Same fit as estimate_ftp's "critical power" line, but keeping W' (the
    anaerobic work capacity in joules above CP). Blocks where the fit is not
    physiological (W' <= 0 or CP <= 0) are dropped.
    Returns: period_start, day (last ride in block), cp_w, w_prime_j
    """
    from training_lab.stats.cycling import _period_start, best_power_by_period

    if curve.empty:
        return pd.DataFrame(columns=["period_start", "day", "cp_w", "w_prime_j"])
    curve = curve.assign(day=pd.to_datetime(curve["day"]))
    last_ride = curve.assign(ps=_period_start(curve["day"], weeks)).groupby("ps")["day"].max()
    best = best_power_by_period(curve, f"{weeks}W")
    rows = []
    for start, g in best[best["duration_s"].isin([300, 600, 1200])].groupby("period_start"):
        if len(g) == 3:
            t = g["duration_s"].to_numpy(float)
            cp, wp = np.polyfit(t, g["best_w"].to_numpy() * t, 1)
            if cp > 0 and wp > 0:
                rows.append({"period_start": start, "day": last_ride[start], "cp_w": float(cp), "w_prime_j": float(wp)})
    return pd.DataFrame(rows, columns=["period_start", "day", "cp_w", "w_prime_j"])


def cp_for_day(model: pd.DataFrame, day: pd.Timestamp) -> tuple[float, float] | None:
    """CP and W' valid on a date: the latest block that ended on or before it (else the first)."""
    if model.empty:
        return None
    m = model.sort_values("day")
    prior = m[m["day"] <= pd.Timestamp(day)]
    row = prior.iloc[-1] if len(prior) else m.iloc[0]
    return float(row["cp_w"]), float(row["w_prime_j"])


def w_prime_balance(samples: pd.DataFrame, cp: float, w_prime: float) -> pd.DataFrame:
    """W' balance through a ride (Skiba's differential model).

    Above CP you spend W' at (P - CP) joules per second; below CP it recovers
    towards full at a rate proportional to how far below CP you are and how
    empty it is: dW'/dt = (CP - P) x (W' - W'bal) / W'. 0% = fully spent
    ("matches burnt" until you can't hold the effort).
    Returns: t_s, power_w, wbal_j, wbal_pct
    """
    s = samples.dropna(subset=["power_w"]).sort_values("t_s")
    if s.empty or not cp or not w_prime:
        return pd.DataFrame(columns=["t_s", "power_w", "wbal_j", "wbal_pct"])
    t = s["t_s"].to_numpy(float)
    p = s["power_w"].to_numpy(float)
    dt = np.clip(np.diff(t, prepend=t[0]), 0, 5)
    bal = np.empty_like(p)
    cur = w_prime
    for i in range(len(p)):
        if p[i] > cp:
            cur -= (p[i] - cp) * dt[i]
        else:
            cur += (cp - p[i]) * dt[i] * (w_prime - cur) / w_prime
        cur = min(cur, w_prime)
        bal[i] = cur
    return pd.DataFrame({"t_s": t, "power_w": p, "wbal_j": bal, "wbal_pct": bal / w_prime * 100})


def wbal_insight(wb: pd.DataFrame, cp: float, w_prime: float) -> str:
    if wb.empty:
        return ""
    low = wb.loc[wb["wbal_pct"].idxmin()]
    text = (f"Using CP {cp:.0f} W and W′ {w_prime / 1000:.1f} kJ: lowest point {low['wbal_pct']:.0f}% at "
            f"minute {low['t_s'] / 60:.0f}.")
    if low["wbal_pct"] < 0:
        text += (" Going below 0% means you held more than the model thought possible, so your CP or W′ "
                 "is probably underestimated (recent bests weren't maximal).")
    elif low["wbal_pct"] < 25:
        text += " You went deep into your reserve: a genuinely hard effort."
    else:
        text += " You stayed well within your reserve: a controlled ride."
    return text
