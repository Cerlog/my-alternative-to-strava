"""Plain-language trend sentences for each dashboard chart.

Each function takes the same DataFrame the chart shows and returns one or two
sentences ("" when there isn't enough data). Comparisons are deliberately
simple (recent window vs. the window before it, medians rather than means)
so the sentence is easy to verify against the chart.
"""

import pandas as pd

from training_lab.stats.cycling import CTL_DAYS


def _pct(new: float, old: float) -> str:
    return f"{(new - old) / old:+.0%}" if old else "n/a"


def _direction(new: float, old: float, tol: float = 0.03) -> str:
    if not old:
        return "steady"
    change = (new - old) / old
    return "up" if change > tol else "down" if change < -tol else "about the same"


def weekly_hours(rides: pd.DataFrame, today: pd.Timestamp | None = None) -> str:
    if rides.empty:
        return ""
    today = (today or pd.Timestamp.today()).normalize()
    start = pd.to_datetime(rides["start_local"])
    hours = rides["duration_s"] / 3600
    last4 = hours[start > today - pd.Timedelta(weeks=4)].sum() / 4
    prev12 = hours[(start <= today - pd.Timedelta(weeks=4)) & (start > today - pd.Timedelta(weeks=16))].sum() / 12
    busiest = hours.groupby(start.dt.to_period("W").dt.start_time).sum()
    return (
        f"Last 4 weeks: {last4:.1f} h/week vs {prev12:.1f} h/week in the 12 weeks before "
        f"({_direction(last4, prev12)}). Busiest week: {busiest.idxmax():%d %b %Y} with {busiest.max():.1f} h."
    )


def vo2max(vo2: pd.DataFrame) -> str:
    if len(vo2) < 2:
        return ""
    v = vo2.assign(day=pd.to_datetime(vo2["day"])).sort_values("day")
    latest = v.iloc[-1]
    earlier = v[v["day"] <= latest["day"] - pd.Timedelta(days=180)]
    peak = v.loc[v["vo2max"].idxmax()]
    text = f"Latest {latest['vo2max']:.1f} on {latest['day']:%d %b %Y}"
    if not earlier.empty:
        ref = earlier.iloc[-1]
        text += f", {latest['vo2max'] - ref['vo2max']:+.1f} vs six months earlier ({ref['vo2max']:.1f})"
    text += f". Highest so far: {peak['vo2max']:.1f} ({peak['day']:%b %Y})."
    stale = (pd.Timestamp.today().normalize() - latest["day"]).days
    if stale > 21:
        text += f" No update for {stale} days: Garmin only updates it after a qualifying ride with power and HR."
    return text


def ftp(estimate: pd.DataFrame, profile_ftp: float | None) -> str:
    if estimate.empty:
        return ""
    parts = []
    for method, g in estimate.dropna(subset=["ftp_w"]).groupby("method"):
        g = g.sort_values("day")
        parts.append(f"{method}: {g['ftp_w'].iloc[-1]:.0f} W (best {g['ftp_w'].max():.0f} W, {g.loc[g['ftp_w'].idxmax(), 'day']:%b %Y})")
    text = "Current estimates: " + "; ".join(parts) + "."
    if profile_ftp:
        latest = estimate.sort_values("day").groupby("method")["ftp_w"].last().mean()
        if abs(profile_ftp - latest) / latest > 0.1:
            text += (f" Your Garmin profile FTP ({profile_ftp:.0f} W) is {_pct(profile_ftp, latest)} off these, "
                     "so Garmin's power zones and intensity factor are skewed; update it in Garmin Connect.")
    return text


def garmin_status(status: pd.DataFrame) -> str:
    s = status.dropna(subset=["acute_load"])
    if s.empty:
        return ""
    last = s.iloc[-1]
    where = ("below" if last["acute_load"] < last["chronic_load_min"]
             else "above" if last["acute_load"] > last["chronic_load_max"] else "inside")
    phrase = str(last["status_phrase"]).rsplit("_", 1)[0].replace("_", " ").lower()
    share = s["status_phrase"].fillna("").str.startswith("DETRAINING").mean()
    return (
        f"Latest ({pd.Timestamp(last['day']):%d %b}): {phrase}; acute load {last['acute_load']:.0f} is {where} "
        f"Garmin's optimal range ({last['chronic_load_min']:.0f}–{last['chronic_load_max']:.0f}). "
        f"Garmin rated you 'detraining' on {share:.0%} of tracked days, a sign of on/off training blocks."
    )


def load_model(load: pd.DataFrame) -> str:
    if len(load) < CTL_DAYS:
        return ""
    now = load.iloc[-1]
    six_weeks = load.iloc[-CTL_DAYS]
    peak = load.loc[load["ctl"].idxmax()]
    ramp = (now["ctl"] - load.iloc[-8]["ctl"]) if len(load) > 8 else 0.0
    return (
        f"Fitness (CTL) is {now['ctl']:.0f}, {_direction(now['ctl'], six_weeks['ctl'], 0.05)} from "
        f"{six_weeks['ctl']:.0f} six weeks ago; your peak was {peak['ctl']:.0f} on {pd.Timestamp(peak['day']):%d %b %Y}. "
        f"Ramp rate {ramp:+.1f}/week (sustainable build: roughly +3 to +7 per week in these units)."
    )


def power_curve(best: pd.DataFrame) -> str:
    if best.empty:
        return ""
    periods = sorted(best["period_start"].unique())
    pivot = best.pivot_table(index="period_start", columns="duration_s", values="best_w")
    parts = []
    for d, label in [(60, "1 min"), (300, "5 min"), (1200, "20 min")]:
        if d in pivot:
            col = pivot[d].dropna()
            if not col.empty:
                parts.append(f"{label} best {col.max():.0f} W (6-week block from {col.idxmax():%d %b %Y})")
    text = "All-time: " + ", ".join(parts) + "."
    if len(periods) >= 2 and 1200 in pivot:
        last, prev = pivot[1200].get(periods[-1]), pivot[1200].get(periods[-2])
        if pd.notna(last) and pd.notna(prev):
            text += f" 20-min best this period {last:.0f} W vs {prev:.0f} W last period ({_pct(last, prev)})."
    return text


def power_per_ride(rides: pd.DataFrame) -> str:
    p = rides.dropna(subset=["norm_power_w"]).sort_values("start_local")
    if len(p) < 10:
        return ""
    recent, before = p.tail(10)["norm_power_w"].median(), p.iloc[-20:-10]["norm_power_w"].median()
    return (f"Median normalized power over your last 10 powered rides: {recent:.0f} W, "
            f"vs {before:.0f} W over the 10 before ({_direction(recent, before)}).")


def efficiency(ef: pd.DataFrame) -> str:
    if len(ef) < 6:
        return ""
    e = ef.sort_values("day")
    n = min(10, len(e) // 2)
    recent, before = e.tail(n)["ef"].median(), e.iloc[-2 * n:-n]["ef"].median()
    return (f"Median EF of your last {n} steady rides: {recent:.2f}, vs {before:.2f} for the {n} before "
            f"({_direction(recent, before)}). Higher means more watts per heartbeat.")


def intensity(dist: pd.DataFrame) -> str:
    if dist.empty:
        return ""
    d = dist.assign(period_start=pd.to_datetime(dist["period_start"]))
    overall = d.groupby("band")["share"].mean()
    low, mod, high = (overall.get(k, 0.0) for k in ("low (Z1–2)", "moderate (Z3)", "high (Z4–5)"))
    # Typical literature shares: polarized ~80/5/15, pyramidal ~75/20/5; >= 30% Z3 is threshold-heavy.
    if high > mod and low > 0.7:
        pattern = "polarized (mostly easy, some hard, little in between)"
    elif low > mod > high and mod < 0.3:
        pattern = "pyramidal (mostly easy, less moderate, least hard)"
    else:
        pattern = "threshold-heavy (a lot of moderate Z3 time)"
    recent = d[d["period_start"] >= d["period_start"].max() - pd.DateOffset(months=2)]
    r_low = recent[recent["band"] == "low (Z1–2)"]["share"].mean()
    return (f"On average {low:.0%} low, {mod:.0%} moderate, {high:.0%} high: a {pattern} pattern. "
            f"Last 3 months: {r_low:.0%} low. Many endurance plans aim for ~75–80% low.")


def decoupling(value: float | None, all_rides: pd.DataFrame | None = None) -> str:
    if value is None:
        return ""
    verdict = ("good aerobic endurance for this effort" if value < 5
               else "noticeable HR drift; expected on hard or interval rides, a fitness gap on steady ones")
    text = f"{value:.1f}% means {verdict}."
    if all_rides is not None and not all_rides.empty:
        text += f" Your median across {len(all_rides)} rides is {all_rides['decoupling_pct'].median():.1f}%."
    return text


def steps(tracked: pd.DataFrame, today: pd.Timestamp | None = None) -> str:
    if tracked.empty:
        return ""
    today = (today or pd.Timestamp.today()).normalize()
    day = pd.to_datetime(tracked["day"])
    recent = tracked[day > today - pd.Timedelta(days=28)]["steps"]
    before = tracked[(day <= today - pd.Timedelta(days=28)) & (day > today - pd.Timedelta(days=112))]["steps"]
    text = f"Median on tracked days: {tracked['steps'].median():,.0f} steps."
    if len(recent) and len(before):
        text += (f" Last 4 weeks {recent.median():,.0f} vs {before.median():,.0f} in the 12 weeks before "
                 f"({_direction(recent.median(), before.median())}), from {len(recent)} tracked days.")
    return text + " Untracked days are excluded, not counted as zero."


def year_on_year(compare: pd.DataFrame) -> str:
    if compare.empty:
        return ""
    parts = []
    for r in compare.itertuples():
        if pd.notna(r.last_year) and r.last_year:
            parts.append(f"{r.metric[0].lower() + r.metric[1:]}: {r.this_year:,.0f} vs {r.last_year:,.0f} ({_pct(r.this_year, r.last_year)})")
    return ("Compared with the same date last year, " + "; ".join(parts) + ".") if parts else ""


def best_power_years(by_year: pd.DataFrame) -> str:
    years = sorted(by_year["year"].unique())
    if len(years) < 2:
        return ""
    p = by_year.pivot(index="duration_s", columns="year", values="best_w")
    a, b = years[-1], years[-2]
    better = [f"{d // 60} min" if d >= 60 else f"{d} s" for d in p.index if p.loc[d, a] > p.loc[d, b]]
    return (f"{a} beats {b} at {len(better)} of {p[[a, b]].dropna().shape[0]} durations"
            + (f" ({', '.join(better)})." if better else "."))


def cadence(dist: pd.DataFrame, trend: pd.DataFrame) -> str:
    if dist.empty:
        return ""
    low = dist.loc[dist["band"].isin(["< 60", "60–69"]), "share"].sum()
    text = f"{low:.0%} of your pedalling time is below 70 rpm"
    if not trend.empty:
        text += f"; median ride average {trend['avg_cadence'].median():.0f} rpm"
    text += "."
    if low > 0.5:
        text += (" That's low compared with the 80–95 rpm most riders settle at. If it isn't deliberate "
                 "(strength work, big gears), try spinning a lighter gear; if it feels wrong, check that "
                 "your trainer measures cadence rather than estimating it.")
    return text


def wkg(series: pd.DataFrame) -> str:
    s = series.dropna(subset=["w_per_kg"])
    if s.empty:
        return ""
    last = s.iloc[-1]
    return (f"Latest {last['w_per_kg']:.2f} W/kg ({last['ftp_w']:.0f} W at {last['weight_kg']:.1f} kg). "
            "Rough guide for FTP: 2.0–2.5 fit recreational, 3.0–3.5 strong amateur, 4+ racing.")
