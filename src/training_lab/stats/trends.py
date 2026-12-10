"""Statistical tests for trends, change points and correlations (Statistics page).

Kept deliberately simple and explainable:
- trend: ordinary least squares slope per month with a 95% confidence interval
  and p-value, plus the Theil–Sen slope (median of all pairwise slopes), which is
  robust to outliers; Mann-Kendall's tau checks for a monotonic trend without
  assuming a straight line.
- change points: binary segmentation on the mean, accepting a split only when it
  reduces squared error by more than a BIC penalty (so noise doesn't create
  segments).
- correlation: Spearman rank correlation (robust, no linearity assumption) with
  p-value, optionally with the x metric lagged by N days.
"""

import numpy as np
import pandas as pd
from scipy import stats as sps

DAYS_PER_MONTH = 30.44


def trend(series: pd.DataFrame, value: str = "value", since: pd.Timestamp | None = None) -> dict:
    """Trend of `value` over `day`.

    Returns: {"n", "slope_per_month", "ci_low", "ci_high", "p_value", "theil_sen_per_month",
              "kendall_tau", "kendall_p", "start", "end", "verdict"}
    """
    d = series.dropna(subset=[value]).assign(day=lambda x: pd.to_datetime(x["day"])).sort_values("day")
    if since is not None:
        d = d[d["day"] >= since]
    out = {"n": len(d), "slope_per_month": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan,
           "theil_sen_per_month": np.nan, "kendall_tau": np.nan, "kendall_p": np.nan,
           "start": d["day"].min() if len(d) else pd.NaT, "end": d["day"].max() if len(d) else pd.NaT,
           "verdict": "not enough data"}
    if len(d) < 8 or d["day"].nunique() < 3:
        return out
    x = (d["day"] - d["day"].min()).dt.days.to_numpy(float) / DAYS_PER_MONTH
    y = d[value].to_numpy(float)
    lr = sps.linregress(x, y)
    t = sps.t.ppf(0.975, len(d) - 2)
    ts = sps.theilslopes(y, x)
    kt = sps.kendalltau(x, y)
    out.update(slope_per_month=lr.slope, ci_low=lr.slope - t * lr.stderr, ci_high=lr.slope + t * lr.stderr,
               p_value=lr.pvalue, theil_sen_per_month=ts.slope, kendall_tau=kt.statistic, kendall_p=kt.pvalue)
    # Both tests must agree for a clear verdict: OLS can be driven by a few extreme
    # points or a step change; Mann-Kendall only asks "do later values tend to be higher?".
    if lr.pvalue < 0.05 and kt.pvalue < 0.05:
        out["verdict"] = "rising" if lr.slope > 0 else "falling"
    elif lr.pvalue < 0.05 or kt.pvalue < 0.05:
        out["verdict"] = "weak evidence of " + ("a rise" if lr.slope > 0 else "a fall")
    else:
        out["verdict"] = "no significant trend"
    return out


def change_points(series: pd.DataFrame, value: str = "value", max_points: int = 4, min_size: int = 8) -> pd.DataFrame:
    """Shifts in the level of a series (binary segmentation on the mean).

    A split is accepted when it lowers the residual sum of squares by more than
    the BIC penalty 2 x sigma² x ln(n), with sigma estimated robustly from
    day-to-day differences (so a trending series isn't penalised for its trend).
    Returns one row per segment: start, end, mean, n
    """
    d = series.dropna(subset=[value]).assign(day=lambda x: pd.to_datetime(x["day"])).sort_values("day").reset_index(drop=True)
    y = d[value].to_numpy(float)
    n = len(y)
    if n < 2 * min_size:
        return pd.DataFrame([{"start": d["day"].min(), "end": d["day"].max(), "mean": float(np.mean(y)) if n else np.nan, "n": n}])
    sigma = np.median(np.abs(np.diff(y))) / (0.6745 * np.sqrt(2)) or np.std(y) or 1.0
    penalty = 2 * sigma**2 * np.log(n)

    def sse(a):
        return float(((a - a.mean()) ** 2).sum())

    def best_split(lo, hi):
        seg = y[lo:hi]
        base = sse(seg)
        best = (0.0, None)
        for k in range(lo + min_size, hi - min_size + 1):
            gain = base - sse(y[lo:k]) - sse(y[k:hi])
            if gain > best[0]:
                best = (gain, k)
        return best

    cuts = [0, n]
    for _ in range(max_points):
        cands = [(best_split(a, b), a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b - a >= 2 * min_size]
        if not cands:
            break
        (gain, k), _, _ = max(cands, key=lambda c: c[0][0])
        if k is None or gain <= penalty:
            break
        cuts = sorted([*cuts, k])
    rows = [{"start": d["day"].iloc[a], "end": d["day"].iloc[b - 1], "mean": float(y[a:b].mean()), "n": b - a}
            for a, b in zip(cuts[:-1], cuts[1:])]
    return pd.DataFrame(rows)


def correlate(daily: pd.DataFrame, x: str, y: str, lag_days: int = 0) -> dict:
    """Spearman correlation of y(t) with x(t - lag). Returns: {"n", "rho", "p_value", "data"}"""
    d = daily.assign(day=pd.to_datetime(daily["day"])).set_index("day")
    xs = d[x].shift(lag_days, freq="D") if lag_days else d[x]  # x from `lag_days` earlier
    pair = pd.DataFrame({"x": xs}).join(d[y].rename("y"), how="inner").dropna()
    if len(pair) < 8 or pair["x"].nunique() < 3 or pair["y"].nunique() < 3:
        return {"n": len(pair), "rho": np.nan, "p_value": np.nan, "data": pair.reset_index()}
    r = sps.spearmanr(pair["x"], pair["y"])
    return {"n": len(pair), "rho": float(r.statistic), "p_value": float(r.pvalue), "data": pair.reset_index()}


def describe_correlation(res: dict, x_label: str, y_label: str, lag: int) -> str:
    if not res["n"] or np.isnan(res["rho"]):
        return f"Only {res['n']} days have both values: not enough to test."
    a = abs(res["rho"])
    size = "no" if a < 0.1 else "a weak" if a < 0.3 else "a moderate" if a < 0.5 else "a strong"
    direction = "" if a < 0.1 else (" positive" if res["rho"] > 0 else " negative")
    when = f"{x_label} {lag} day{'s' if lag != 1 else ''} earlier" if lag else f"{x_label} on the same day"
    sig = "statistically significant" if res["p_value"] < 0.05 else "not statistically significant"
    return (f"{size.capitalize()}{direction} relationship between {when} and {y_label} "
            f"(Spearman ρ = {res['rho']:+.2f}, p = {res['p_value']:.3f}, {res['n']} days): {sig}."
            + (" Small sample: treat as a hint, not a finding." if res["n"] < 30 else "")
            + " Correlation isn't causation: both may follow a third factor such as season or training block.")


def trend_sentence(label: str, unit: str, t: dict) -> str:
    if t["verdict"] == "not enough data":
        return f"{label}: not enough data ({t['n']} points)."
    return (f"{label}: {t['verdict']} — {t['slope_per_month']:+.2f} {unit}/month "
            f"(95% CI {t['ci_low']:+.2f} to {t['ci_high']:+.2f}; straight-line p = {t['p_value']:.3f}, "
            f"Mann-Kendall p = {t['kendall_p']:.3f}; n = {t['n']}).")
