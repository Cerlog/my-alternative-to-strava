"""Cycling analysis: statistics and models behind the dashboard's Cycling page.

Every function takes plain DataFrames (loaded from DuckDB by the dashboard) and
returns a DataFrame with the columns listed under "Returns". Each docstring
says which method was chosen and why, so the choices can be revisited.

Input tables (columns, see transform/*.py for full schemas):
- rides:    activities WHERE sport = 'cycling'
            activity_id, start_local, day, indoor, duration_s, distance_m,
            avg_power_w, norm_power_w, max_20min_power_w, avg_hr, training_load, tss, ...
- curve:    ride_power_curve joined with day: activity_id, day, duration_s, power_w
- samples:  ride_samples for one or more rides: activity_id, t_s, power_w, hr, cadence, ...
            Zwift/indoor rides are 1 s; outdoor rides are ~1.8 s (smart recording),
            so averages are weighted by time (diff of t_s), not by sample count.
- zones:    activity_zones: activity_id, metric ('power'|'hr'), zone, seconds
            Garmin's POWER zones use the FTP in your profile (305 W, stale since
            2025-04), so power-zone times are skewed to zone 1. HR zones are fine.
- vo2max:   vo2max_daily WHERE sport = 'cycling': day, vo2max
- ftp:      ftp_history: day, ftp_w
- status:   training_status_daily: day, status_phrase, acute_load, chronic_load, acwr, acwr_status
"""

import numpy as np
import pandas as pd

CTL_DAYS = 42  # fitness time constant
ATL_DAYS = 7   # fatigue time constant


def _period_start(days: pd.Series, weeks: int) -> pd.Series:
    """Map dates to fixed `weeks`-long calendar blocks starting on the first Monday."""
    days = pd.to_datetime(days)
    origin = (days.min() - pd.to_timedelta(days.min().weekday(), unit="D")).normalize()
    block = pd.Timedelta(weeks=weeks)
    return origin + ((days - origin) // block) * block


def best_power_by_period(curve: pd.DataFrame, period: str = "6W") -> pd.DataFrame:
    """Best power per duration within each time window.

    Method: fixed calendar blocks (default 6 weeks), not a rolling window, so
    each period is a stable, comparable "season chunk": a block's curve only
    changes while you are riding in it.

    Returns: period_start (datetime), duration_s (int), best_w (float)
    """
    if curve.empty:
        return pd.DataFrame(columns=["period_start", "duration_s", "best_w"])
    weeks = int(period.rstrip("W"))
    df = curve.assign(period_start=_period_start(curve["day"], weeks))
    out = df.groupby(["period_start", "duration_s"], as_index=False)["power_w"].max()
    return out.rename(columns={"power_w": "best_w"})


def estimate_ftp(curve: pd.DataFrame) -> pd.DataFrame:
    """Your own FTP estimates over time, to compare with Garmin's profile FTP.

    Two methods, returned as separate `method` series:
    - "95% of 20 min": 0.95 x the best 20-min power of the trailing 42 days,
      evaluated on each ride day. Simple, but low if you never ride 20 min hard.
    - "critical power": per 6-week block, fit the work-time model
      W = CP*t + W' to the block's best 5, 10 and 20 min powers (the classic
      3–20 min range; 30-min bests are usually from steady, not maximal, rides and
      drag CP down). The slope CP approximates FTP. Dated on the block's last ride
      day; the current block is still in progress, so its value can move.

    Both assume your bests are near-maximal efforts; easy-only blocks underestimate.

    Returns: day (datetime), ftp_w (float), method (str)
    """
    cols = ["day", "ftp_w", "method"]
    if curve.empty:
        return pd.DataFrame(columns=cols)
    curve = curve.assign(day=pd.to_datetime(curve["day"]))

    p20 = curve[curve["duration_s"] == 1200].groupby("day")["power_w"].max().sort_index()
    rolling = (0.95 * p20.rolling("42D").max()).rename("ftp_w").reset_index()
    rolling["method"] = "95% of 20 min"

    cp_rows = []
    best = best_power_by_period(curve)
    last_ride = curve.assign(period_start=_period_start(curve["day"], 6)).groupby("period_start")["day"].max()
    for start, g in best[best["duration_s"].isin([300, 600, 1200])].groupby("period_start"):
        if len(g) == 3:
            t = g["duration_s"].to_numpy(float)
            cp, _w_prime = np.polyfit(t, g["best_w"].to_numpy() * t, 1)
            cp_rows.append({"day": last_ride[start], "ftp_w": float(cp), "method": "critical power"})
    out = pd.concat([rolling, pd.DataFrame(cp_rows, columns=cols)], ignore_index=True)
    return out[cols].sort_values(["method", "day"]).reset_index(drop=True)


def vo2max_trend(vo2max: pd.DataFrame) -> pd.DataFrame:
    """Smoothed VO2max trend.

    Method: Garmin's value is a step function that only changes after a
    qualifying ride, so the trend is computed on the update days only (forward
    filling would over-weight long gaps). A 30-day time-based rolling median
    ignores one-off jumps but follows real changes within a month.

    Returns: day (datetime), vo2max (float), trend (float)
    """
    if vo2max.empty:
        return pd.DataFrame(columns=["day", "vo2max", "trend"])
    s = vo2max.assign(day=pd.to_datetime(vo2max["day"])).set_index("day")["vo2max"].sort_index()
    return pd.DataFrame({"vo2max": s, "trend": s.rolling("30D").median()}).reset_index()


def _daily_load(rides: pd.DataFrame) -> pd.Series:
    """Garmin training_load per ride; rides without one are estimated from duration.

    The estimate uses your median load per hour over rides that have a load,
    which is better than counting those rides as 0 (that would understate
    fitness) and keeps the units consistent.
    """
    hours = rides["duration_s"] / 3600
    known = rides["training_load"].notna() & (hours > 0)
    per_hour = (rides.loc[known, "training_load"] / hours[known]).median() if known.any() else 0.0
    load = rides["training_load"].fillna(hours * per_hour)
    return load.groupby(pd.to_datetime(rides["day"])).sum()


def training_load_model(rides: pd.DataFrame, today: pd.Timestamp | None = None) -> pd.DataFrame:
    """Fitness / fatigue / form (CTL / ATL / TSB) per calendar day.

    Method (Banister / Coggan performance management):
    - daily load = sum of Garmin training_load (186 of 220 rides have it; TSS only
      42), missing values estimated from duration, rest days = 0, up to today
      so fitness decays when you stop riding;
    - CTL = EWMA with alpha = 1/42, ATL = EWMA with alpha = 1/7 (adjust=False:
      the classic recursive form, CTL_t = CTL_{t-1} + (load_t - CTL_{t-1})/42),
      starting from 0 the day before the first ride;
    - TSB = yesterday's CTL - yesterday's ATL, i.e. form going *into* the day,
      so today's ride doesn't change today's readiness.

    Units are Garmin load, not TSS, so absolute TSB thresholds from TSS-based
    literature don't transfer 1:1; `recommend` uses TSB relative to CTL.

    Returns: day (datetime), load (float), ctl (float), atl (float), tsb (float)
    """
    cols = ["day", "load", "ctl", "atl", "tsb"]
    if rides.empty:
        return pd.DataFrame(columns=cols)
    daily = _daily_load(rides)
    end = max(daily.index.max(), (today or pd.Timestamp.today()).normalize())
    # Start one rest day before the first ride so CTL/ATL build up from 0; otherwise the
    # recursive EWMA seeds fitness with the first ride's load (e.g. CTL = 284 on day one).
    start = daily.index.min() - pd.Timedelta(days=1)
    daily = daily.reindex(pd.date_range(start, end, freq="D"), fill_value=0.0)
    ctl = daily.ewm(alpha=1 / CTL_DAYS, adjust=False).mean()
    atl = daily.ewm(alpha=1 / ATL_DAYS, adjust=False).mean()
    tsb = (ctl - atl).shift(1, fill_value=0.0)
    out = pd.DataFrame({"load": daily, "ctl": ctl, "atl": atl, "tsb": tsb})
    return out.rename_axis("day").reset_index()[cols]


def efficiency_factor(rides: pd.DataFrame) -> pd.DataFrame:
    """Aerobic efficiency per ride: normalized power / average heart rate.

    Only comparable rides are kept: >= 20 min, with power and HR, and steady
    (variability index NP / avg power <= 1.10). Intervals and races have a high
    VI and a lagging HR, which would make EF noisy rather than informative.
    A rising EF at similar efforts means more power for the same heart rate.

    Returns: activity_id (int), day (datetime), ef (float)
    """
    r = rides.dropna(subset=["norm_power_w", "avg_power_w", "avg_hr"])
    r = r[(r["duration_s"] >= 20 * 60) & (r["avg_hr"] > 0) & (r["avg_power_w"] > 0)]
    r = r[r["norm_power_w"] / r["avg_power_w"] <= 1.10]
    return pd.DataFrame({
        "activity_id": r["activity_id"].astype("int64"),
        "day": pd.to_datetime(r["day"]),
        "ef": r["norm_power_w"] / r["avg_hr"],
    }).reset_index(drop=True)


def aerobic_decoupling(samples: pd.DataFrame) -> pd.DataFrame:
    """HR drift relative to power between the first and second half of each ride (Pw:HR).

    Method (Friel): ratio = mean power / mean HR in each half; decoupling =
    (ratio_1 - ratio_2) / ratio_1 x 100. Positive = HR drifted up for the same
    power; under ~5% on a steady ride is commonly read as good aerobic endurance.
    - the first 10 min (warm-up) and last 5 min (cool-down) are dropped when at
      least 20 min remain;
    - each sample is weighted by the time it covers (diff of t_s, capped at 5 s so
      pauses don't count), because outdoor rides use smart recording;
    - only samples with HR; rides with < 80% HR coverage or < 20 min are skipped.
    Only meaningful on steady rides; intervals will show large values.

    Returns: activity_id (int), decoupling_pct (float)
    """
    rows = []
    for aid, g in samples.sort_values(["activity_id", "t_s"]).groupby("activity_id"):
        g = g.assign(dt=g["t_s"].diff().shift(-1).clip(lower=0, upper=5).fillna(0))
        total = g["t_s"].max() - g["t_s"].min()
        if total - 15 * 60 >= 20 * 60:
            g = g[(g["t_s"] >= g["t_s"].min() + 10 * 60) & (g["t_s"] <= g["t_s"].max() - 5 * 60)]
        if g["dt"].sum() < 20 * 60 or g["power_w"].isna().all():
            continue
        with_hr = g.dropna(subset=["hr", "power_w"])
        if with_hr["dt"].sum() < 0.8 * g["dt"].sum():
            continue
        mid = with_hr["t_s"].min() + (with_hr["t_s"].max() - with_hr["t_s"].min()) / 2
        ratios = []
        for half in (with_hr[with_hr["t_s"] < mid], with_hr[with_hr["t_s"] >= mid]):
            w = half["dt"]
            ratios.append(np.average(half["power_w"], weights=w) / np.average(half["hr"], weights=w))
        rows.append({"activity_id": int(aid), "decoupling_pct": (ratios[0] - ratios[1]) / ratios[0] * 100})
    return pd.DataFrame(rows, columns=["activity_id", "decoupling_pct"])


INTENSITY_BANDS = {1: "low (Z1–2)", 2: "low (Z1–2)", 3: "moderate (Z3)", 4: "high (Z4–5)", 5: "high (Z4–5)"}


def intensity_distribution(zones: pd.DataFrame, rides: pd.DataFrame) -> pd.DataFrame:
    """Share of riding time per intensity band, per month.

    Method: Garmin's HR zones, grouped into the three bands used in polarized vs
    pyramidal training analysis (low Z1–2, moderate Z3, high Z4–5). Power zones are
    not used because Garmin computed them from the stale 305 W FTP. HR lags power
    in short intervals, so very short efforts are under-counted as "high".

    Returns: period_start (datetime), band (str), share (float, 0–1)
    """
    hr = zones[zones["metric"] == "hr"].merge(rides[["activity_id", "day"]], on="activity_id")
    if hr.empty:
        return pd.DataFrame(columns=["period_start", "band", "share"])
    hr = hr.assign(
        period_start=pd.to_datetime(hr["day"]).dt.to_period("M").dt.start_time,
        band=hr["zone"].map(INTENSITY_BANDS),
    ).dropna(subset=["band"])
    secs = hr.groupby(["period_start", "band"], as_index=False)["seconds"].sum()
    secs["share"] = secs["seconds"] / secs.groupby("period_start")["seconds"].transform("sum")
    return secs[["period_start", "band", "share"]]


def recommend(load: pd.DataFrame, status: pd.DataFrame) -> dict:
    """Today's suggestion from the load model, with Garmin's status as a second opinion.

    Rules use form relative to fitness (TSB / CTL), because the load is in Garmin
    units rather than TSS:
    - CTL < 5: barely any recent training -> moderate, rebuild gradually;
    - TSB/CTL < -50%: very fatigued -> rest;
    - -50% .. -25%: fatigued -> easy (Z1–2);
    - -25% .. +5%: normal training load -> moderate;
    - > +5%: fresh -> a hard session is fine.
    If Garmin's acute:chronic status from the last 3 days is HIGH or VERY_HIGH,
    a "hard" suggestion is capped at "moderate".
    These are heuristics, not medical advice.

    `load` is the output of training_load_model.
    Returns: {"headline": str, "detail": str, "level": "easy" | "moderate" | "hard" | "rest"}
    """
    if load.empty:
        return {"headline": "No data", "detail": "No rides to base a recommendation on.", "level": "moderate"}
    today = load.iloc[-1]
    ctl, atl, tsb = float(today["ctl"]), float(today["atl"]), float(today["tsb"])
    numbers = f"Fitness (CTL) {ctl:.0f}, fatigue (ATL) {atl:.0f}, form (TSB) {tsb:+.0f}"

    if ctl < 5:
        level, headline, why = "moderate", "Rebuild gradually", "Very little training in the last weeks."
    else:
        ratio = tsb / ctl
        numbers += f" ({ratio:+.0%} of fitness)"
        if ratio < -0.5:
            level, headline, why = "rest", "Rest day", "Fatigue is far above your fitness."
        elif ratio < -0.25:
            level, headline, why = "easy", "Easy ride", "You're carrying fatigue: keep it in Z1–2."
        elif ratio <= 0.05:
            level, headline, why = "moderate", "Normal training", "Load is in a productive range."
        else:
            level, headline, why = "hard", "Hard session is fine", "You're fresh."

    if level == "hard" and not status.empty:
        s = status.dropna(subset=["acwr_status"]).assign(day=lambda d: pd.to_datetime(d["day"]))
        recent = s[s["day"] >= pd.to_datetime(load["day"].iloc[-1]) - pd.Timedelta(days=3)]
        if not recent.empty and recent.iloc[-1]["acwr_status"] in ("HIGH", "VERY_HIGH"):
            level, headline = "moderate", "Moderate session"
            why += f" But Garmin rates your acute:chronic load {recent.iloc[-1]['acwr_status']}."
    return {"headline": headline, "detail": f"{why} {numbers}.", "level": level}


# --------------------------------------------------------------------------- year on year

def monthly_by_year(rides: pd.DataFrame) -> pd.DataFrame:
    """Ride hours, km and count per calendar month, one row per (year, month).

    Returns: year (int), month (int 1–12), hours (float), km (float), rides (int)
    """
    if rides.empty:
        return pd.DataFrame(columns=["year", "month", "hours", "km", "rides"])
    d = pd.to_datetime(rides["start_local"])
    g = rides.assign(year=d.dt.year, month=d.dt.month, hours=rides["duration_s"] / 3600,
                     km=rides["distance_m"] / 1000)
    return g.groupby(["year", "month"], as_index=False).agg(
        hours=("hours", "sum"), km=("km", "sum"), rides=("hours", "size"))


def cumulative_by_year(rides: pd.DataFrame, today: pd.Timestamp | None = None) -> pd.DataFrame:
    """Cumulative ride hours through each year, aligned on day of year.

    Lets you see whether you're ahead of or behind last year *at the same date*.
    The current year stops at today.
    Returns: year (int), day_of_year (int), hours (float)
    """
    if rides.empty:
        return pd.DataFrame(columns=["year", "day_of_year", "hours"])
    today = (today or pd.Timestamp.today()).normalize()
    d = pd.to_datetime(rides["start_local"]).dt.normalize()
    daily = (rides["duration_s"] / 3600).groupby(d).sum()
    out = []
    for year in sorted(d.dt.year.unique()):
        end = min(pd.Timestamp(year=year, month=12, day=31), today)
        days = pd.date_range(pd.Timestamp(year=year, month=1, day=1), end, freq="D")
        cum = daily.reindex(days, fill_value=0.0).cumsum()
        out.append(pd.DataFrame({"year": year, "day_of_year": days.day_of_year, "hours": cum.to_numpy()}))
    return pd.concat(out, ignore_index=True)


def same_date_last_year(load: pd.DataFrame, monthly: pd.DataFrame, today: pd.Timestamp | None = None) -> pd.DataFrame:
    """Compare today with the same calendar date one year earlier.

    Returns: metric (str), this_year (float), last_year (float)
    """
    today = (today or pd.Timestamp.today()).normalize()
    ly = today - pd.DateOffset(years=1)
    rows = []
    if not load.empty:
        l = load.assign(day=pd.to_datetime(load["day"])).set_index("day")["ctl"]
        rows.append(("Fitness (CTL)", l.asof(today), l.asof(ly) if ly >= l.index.min() else float("nan")))
    for label, col in [("Hours, year to date", "hours"), ("Km, year to date", "km"), ("Rides, year to date", "rides")]:
        this = monthly[(monthly["year"] == today.year) & (monthly["month"] <= today.month)][col].sum()
        # last year up to the same month (whole current month included on both sides)
        last = monthly[(monthly["year"] == ly.year) & (monthly["month"] <= ly.month)][col].sum()
        rows.append((label, float(this), float(last)))
    return pd.DataFrame(rows, columns=["metric", "this_year", "last_year"])


def best_power_by_year(curve: pd.DataFrame) -> pd.DataFrame:
    """Best power per duration per calendar year.

    Returns: year (int), duration_s (int), best_w (float)
    """
    if curve.empty:
        return pd.DataFrame(columns=["year", "duration_s", "best_w"])
    return (curve.assign(year=pd.to_datetime(curve["day"]).dt.year)
            .groupby(["year", "duration_s"], as_index=False)["power_w"].max()
            .rename(columns={"power_w": "best_w"}))


# --------------------------------------------------------------------------- records

def ride_records(rides: pd.DataFrame, curve: pd.DataFrame) -> pd.DataFrame:
    """Your all-time cycling records computed from your own data.

    Includes best power at key durations (with the ride it came from), longest
    ride, most climbing, highest-load ride and biggest week.
    Returns: record (str), value (str), day (datetime), ride (str)
    """
    rows = []
    names = rides.set_index("activity_id")["name"]
    labels = {5: "5 s", 60: "1 min", 300: "5 min", 1200: "20 min", 3600: "60 min"}
    for d, label in labels.items():
        c = curve[curve["duration_s"] == d]
        if not c.empty:
            best = c.loc[c["power_w"].idxmax()]
            rows.append((f"Best {label} power", f"{best['power_w']:.0f} W", best["day"], names.get(best["activity_id"], "")))
    for col, label, fmt in [("duration_s", "Longest ride", lambda v: f"{v / 3600:.1f} h"),
                            ("distance_m", "Furthest ride", lambda v: f"{v / 1000:.1f} km"),
                            ("elevation_gain_m", "Most climbing", lambda v: f"{v:.0f} m"),
                            ("training_load", "Hardest ride (Garmin load)", lambda v: f"{v:.0f}")]:
        r = rides.dropna(subset=[col])
        if not r.empty:
            best = r.loc[r[col].idxmax()]
            rows.append((label, fmt(best[col]), best["day"], best["name"]))
    if not rides.empty:
        week = pd.to_datetime(rides["start_local"]).dt.to_period("W-SUN").dt.start_time
        hours = (rides["duration_s"] / 3600).groupby(week).sum()
        rows.append(("Biggest week", f"{hours.max():.1f} h", hours.idxmax(), ""))
    out = pd.DataFrame(rows, columns=["record", "value", "day", "ride"])
    out["day"] = pd.to_datetime(out["day"])
    return out


# --------------------------------------------------------------------------- cadence

CADENCE_BINS = [0, 60, 70, 80, 90, 100, 110, 250]
CADENCE_LABELS = ["< 60", "60–69", "70–79", "80–89", "90–99", "100–109", "110+"]


def cadence_distribution(samples: pd.DataFrame) -> pd.DataFrame:
    """Share of pedalling time per cadence band (rpm) for the given ride samples.

    Coasting (cadence 0) is excluded so the shares describe how you pedal, and
    samples are time-weighted like the decoupling calculation.
    Returns: band (str), share (float 0–1), minutes (float)
    """
    s = samples.dropna(subset=["cadence"]).sort_values(["activity_id", "t_s"])
    if s.empty:
        return pd.DataFrame(columns=["band", "share", "minutes"])
    dt = s.groupby("activity_id")["t_s"].diff().shift(-1).clip(lower=0, upper=5).fillna(0)
    s = s.assign(dt=dt)[s["cadence"] > 0]
    s["band"] = pd.cut(s["cadence"], CADENCE_BINS, labels=CADENCE_LABELS, right=False)
    g = s.groupby("band", observed=False)["dt"].sum()
    total = g.sum()
    return pd.DataFrame({"band": g.index.astype(str), "share": g / total if total else 0.0, "minutes": g / 60}).reset_index(drop=True)


def cadence_trend(rides: pd.DataFrame) -> pd.DataFrame:
    """Average pedalling cadence per ride over time (rides with a cadence sensor).

    Returns: day (datetime), avg_cadence (float), kind (str)
    """
    r = rides.dropna(subset=["avg_bike_cadence"])
    r = r[r["avg_bike_cadence"] > 0]
    return pd.DataFrame({"day": pd.to_datetime(r["day"]), "avg_cadence": r["avg_bike_cadence"],
                         "kind": r["indoor"].map({True: "Indoor / Zwift", False: "Outdoor"})})


# --------------------------------------------------------------------------- W/kg

def watts_per_kg(series: pd.DataFrame, weight: pd.DataFrame, value_col: str = "ftp_w") -> pd.DataFrame:
    """Divide a power series by the body weight valid on each date.

    Uses the most recent weigh-in on or before the date (or the first one for
    earlier dates), so occasional weigh-ins are enough.
    Returns: the input columns plus weight_kg and w_per_kg
    """
    if series.empty or weight.empty:
        return series.assign(weight_kg=float("nan"), w_per_kg=float("nan"))
    w = weight.assign(day=pd.to_datetime(weight["day"])).sort_values("day")[["day", "weight_kg"]]
    s = series.assign(day=pd.to_datetime(series["day"])).sort_values("day")
    merged = pd.merge_asof(s, w, on="day", direction="backward")
    merged["weight_kg"] = merged["weight_kg"].fillna(w["weight_kg"].iloc[0])
    merged["w_per_kg"] = merged[value_col] / merged["weight_kg"]
    return merged
