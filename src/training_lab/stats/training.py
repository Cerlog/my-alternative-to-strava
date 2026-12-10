"""Training structure: ride types, FTP tests, breaks & comebacks, planning, patterns."""

import re

import numpy as np
import pandas as pd

from training_lab.stats.cycling import ATL_DAYS, CTL_DAYS

# --------------------------------------------------------------------------- ride types

# First match wins. Patterns target Zwift/Garmin activity names.
RIDE_TYPES = [
    ("FTP test", r"ftp test|ramp test|\bftp\b.*test"),
    ("Race", r"\brace\b|racing|\bcrit\b|crit city|time trial|\btt\b|zrl|tour of .* stage.*race"),
    ("Group ride / event", r"group ride|pacer|fondo|\bevent\b|tour of|stage \d|meetup|club ride"),
    ("Workout", r"workout|interval|sweet ?spot|\bzone \d\b|z2|threshold|vo2|over.?under|tempo"),
]


def classify_rides(rides: pd.DataFrame) -> pd.Series:
    """Ride type per ride from its name: FTP test, Race, Group ride / event,
    Workout, or Free ride (indoor) / Outdoor ride."""
    def one(name: str, indoor: bool) -> str:
        n = (name or "").lower()
        for label, pat in RIDE_TYPES:
            if re.search(pat, n):
                return label
        return "Free ride" if indoor else "Outdoor ride"
    return pd.Series([one(n, i) for n, i in zip(rides["name"], rides["indoor"])], index=rides.index, name="ride_type")


def ride_type_summary(rides: pd.DataFrame) -> pd.DataFrame:
    """Per ride type: count, hours, median NP, median intensity of HR, median Garmin load.

    Returns: ride_type, rides, hours, median_np_w, median_avg_hr, median_load
    """
    r = rides.assign(ride_type=classify_rides(rides), hours=rides["duration_s"] / 3600)
    return (r.groupby("ride_type").agg(rides=("hours", "size"), hours=("hours", "sum"),
                                       median_np_w=("norm_power_w", "median"), median_avg_hr=("avg_hr", "median"),
                                       median_load=("training_load", "median"))
            .sort_values("hours", ascending=False).reset_index())


def ftp_test_results(rides: pd.DataFrame, curve: pd.DataFrame) -> pd.DataFrame:
    """FTP from each FTP-test ride: 95% of its best 20 min (standard 20-min protocol).

    For a ramp test the best 1-min power x 0.75 is the usual conversion; both are
    shown and the 20-min value is used when the ride had a 20-min effort.
    Returns: day, name, ftp_20min_w, ftp_ramp_w
    """
    tests = rides[classify_rides(rides) == "FTP test"]
    if tests.empty:
        return pd.DataFrame(columns=["day", "name", "ftp_20min_w", "ftp_ramp_w"])
    c = curve.pivot_table(index="activity_id", columns="duration_s", values="power_w")
    rows = []
    for t in tests.itertuples():
        p20 = c.loc[t.activity_id].get(1200) if t.activity_id in c.index else np.nan
        p1 = c.loc[t.activity_id].get(60) if t.activity_id in c.index else np.nan
        rows.append({"day": pd.Timestamp(t.day), "name": t.name,
                     "ftp_20min_w": 0.95 * p20 if pd.notna(p20) else np.nan,
                     "ftp_ramp_w": 0.75 * p1 if pd.notna(p1) else np.nan})
    return pd.DataFrame(rows).sort_values("day").reset_index(drop=True)


# --------------------------------------------------------------------------- breaks and comebacks

def breaks_and_comebacks(rides: pd.DataFrame, load: pd.DataFrame, curve: pd.DataFrame,
                         min_break_days: int = 14) -> pd.DataFrame:
    """Every gap of >= min_break_days without a ride, what it cost and how fast you came back.

    - ctl_before / ctl_after: fitness the day before the break and on the day you returned;
    - days_to_regain: days after returning until fitness was back at ctl_before
      (NaN if not yet regained);
    - p20_before / p20_after: best 20-min power in the 6 weeks before the break and
      in the first 6 weeks after it.
    Returns: break_start, break_end, days_off, ctl_before, ctl_after, ctl_lost_pct,
             days_to_regain, p20_before, p20_after
    """
    cols = ["break_start", "break_end", "days_off", "ctl_before", "ctl_after", "ctl_lost_pct",
            "days_to_regain", "p20_before", "p20_after"]
    days = pd.to_datetime(pd.Series(sorted(pd.to_datetime(rides["day"]).unique())))
    if len(days) < 2 or load.empty:
        return pd.DataFrame(columns=cols)
    ctl = load.assign(day=pd.to_datetime(load["day"])).set_index("day")["ctl"]
    p20 = curve[curve["duration_s"] == 1200].assign(day=lambda d: pd.to_datetime(d["day"]))
    rows = []
    for last_ride, back in zip(days[:-1], days[1:]):
        off = (back - last_ride).days - 1
        if off < min_break_days:
            continue
        before, after = ctl.asof(last_ride), ctl.asof(back)
        later = ctl[(ctl.index >= back) & (ctl >= before)]
        regain = (later.index[0] - back).days if len(later) else np.nan
        pb = p20[(p20["day"] > last_ride - pd.Timedelta(weeks=6)) & (p20["day"] <= last_ride)]["power_w"].max()
        pa = p20[(p20["day"] >= back) & (p20["day"] < back + pd.Timedelta(weeks=6))]["power_w"].max()
        rows.append({"break_start": last_ride + pd.Timedelta(days=1), "break_end": back - pd.Timedelta(days=1),
                     "days_off": off, "ctl_before": before, "ctl_after": after,
                     "ctl_lost_pct": (1 - after / before) * 100 if before else np.nan,
                     "days_to_regain": regain, "p20_before": pb, "p20_after": pa})
    return pd.DataFrame(rows, columns=cols).sort_values("break_start", ascending=False).reset_index(drop=True)


MIN_CTL_FOR_COMEBACK = 10  # below this there's too little fitness to lose for the numbers to mean anything


def comeback_insight(b: pd.DataFrame) -> str:
    if b.empty:
        return ""
    all_breaks = b
    b = b[b["ctl_before"] >= MIN_CTL_FOR_COMEBACK]
    if b.empty:
        return f"{len(all_breaks)} breaks of 2+ weeks, all from a low fitness base, so there's no comeback to measure yet."
    regained = b.dropna(subset=["days_to_regain"])
    text = (f"{len(all_breaks)} breaks of 2+ weeks, {all_breaks['days_off'].sum():.0f} days off in total. "
            f"Of the {len(b)} that started from real fitness (CTL ≥ {MIN_CTL_FOR_COMEBACK}), a break cost you on average {b['ctl_lost_pct'].mean():.0f}% of fitness")
    if len(regained):
        text += f" and it took a median {regained['days_to_regain'].median():.0f} days of riding to get it back"
    text += "."
    per_week = (b["ctl_lost_pct"] / (b["days_off"] / 7)).median()
    if pd.notna(per_week):
        text += f" Rule of thumb from your data: ~{per_week:.0f}% fitness lost per week off."
    return text


# --------------------------------------------------------------------------- planner

def project_load(load: pd.DataFrame, planned: list[float], start: pd.Timestamp | None = None) -> pd.DataFrame:
    """Project CTL / ATL / TSB forward for a list of planned daily loads.

    Continues the same recursion as training_load_model from the last modelled
    day; day 1 of the plan is the day after the model ends (or `start`).
    Returns: day, load, ctl, atl, tsb
    """
    if load.empty:
        ctl = atl = 0.0
        first = start or pd.Timestamp.today().normalize()
    else:
        last = load.iloc[-1]
        ctl, atl = float(last["ctl"]), float(last["atl"])
        first = start or (pd.to_datetime(last["day"]) + pd.Timedelta(days=1))
    rows = []
    for i, x in enumerate(planned):
        tsb = ctl - atl  # form going into the day
        ctl += (x - ctl) / CTL_DAYS
        atl += (x - atl) / ATL_DAYS
        rows.append({"day": first + pd.Timedelta(days=i), "load": float(x), "ctl": ctl, "atl": atl, "tsb": tsb})
    return pd.DataFrame(rows)


def typical_loads(rides: pd.DataFrame) -> dict[str, float]:
    """Median Garmin load per ride type, to pre-fill the planner with realistic numbers."""
    r = rides.assign(ride_type=classify_rides(rides)).dropna(subset=["training_load"])
    return r.groupby("ride_type")["training_load"].median().round().to_dict()


# --------------------------------------------------------------------------- patterns

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def by_weekday(rides: pd.DataFrame) -> pd.DataFrame:
    """Rides and hours per weekday (all time). Returns: weekday, rides, hours"""
    d = pd.to_datetime(rides["start_local"])
    g = rides.assign(weekday=d.dt.day_of_week, hours=rides["duration_s"] / 3600).groupby("weekday").agg(
        rides=("hours", "size"), hours=("hours", "sum")).reindex(range(7), fill_value=0)
    g.index = WEEKDAYS
    return g.rename_axis("weekday").reset_index()


def by_time_of_day(rides: pd.DataFrame) -> pd.DataFrame:
    """Rides and median power by start time (morning / midday / afternoon / evening / night).

    Returns: slot, rides, median_np_w, median_ef
    """
    slots = pd.cut(pd.to_datetime(rides["start_local"]).dt.hour, [0, 6, 11, 14, 18, 22, 24], right=False,
                   labels=["night (0–6)", "morning (6–11)", "midday (11–14)", "afternoon (14–18)",
                           "evening (18–22)", "late (22–24)"])
    ef = rides["norm_power_w"] / rides["avg_hr"]
    g = rides.assign(slot=slots, ef=ef).groupby("slot", observed=False).agg(
        rides=("duration_s", "size"), median_np_w=("norm_power_w", "median"), median_ef=("ef", "median"))
    return g.reset_index()


def heat_effect(rides: pd.DataFrame) -> pd.DataFrame:
    """Outdoor rides with a temperature reading: temperature vs heart rate per watt.

    Indoor rides have no temperature, so this only covers outdoor rides.
    Returns: day, name, max_temp_c, avg_hr, avg_power_w
    """
    r = rides[(~rides["indoor"]) & rides["max_temp_c"].notna()]
    return r[["day", "name", "max_temp_c", "avg_hr", "avg_power_w"]].reset_index(drop=True)


def patterns_insight(wd: pd.DataFrame, tod: pd.DataFrame) -> str:
    if wd["rides"].sum() == 0:
        return ""
    top = wd.loc[wd["hours"].idxmax()]
    low = wd.loc[wd["hours"].idxmin()]
    best = tod.dropna(subset=["median_np_w"])
    best = best[best["rides"] >= 5]
    text = f"Most riding on {top['weekday']} ({top['hours']:.0f} h), least on {low['weekday']} ({low['hours']:.0f} h)."
    if len(best) >= 2:
        b = best.loc[best["median_np_w"].idxmax()]
        text += f" Highest median power in the {b['slot']} ({b['median_np_w']:.0f} W NP over {b['rides']} rides)."
    return text


# --------------------------------------------------------------------------- plan builder

def _load_for_ctl(ctl_now: float, ctl_target: float, days: int = 7) -> float:
    """Average daily load that moves CTL from ctl_now to ctl_target in `days` (closed form of the EWMA)."""
    k = (1 - 1 / CTL_DAYS) ** days
    return max(0.0, (ctl_target - ctl_now * k) / (1 - k))


def session_for_load(load: float, typical: dict[str, float]) -> str:
    """Name a planned day by intensity, using your own median loads per ride type as anchors."""
    if load <= 0:
        return "rest"
    free = typical.get("Free ride", 40.0)
    workout = typical.get("Workout", 80.0)
    race = typical.get("Race", 100.0)
    if load < 0.7 * free:
        return "easy spin (Z1–2, short)"
    if load < (free + workout) / 2:
        return "endurance / free ride (Z2)"
    if load < (workout + race) / 2:
        return "structured workout (sweet spot / threshold)"
    return "hard: race, long ride or VO2 intervals"


def build_plan(load: pd.DataFrame, target_ctl: float, target_date: pd.Timestamp, training_days: list[str],
               max_ramp: float = 5.0, recovery_every: int = 4, taper: bool = True,
               start: pd.Timestamp | None = None) -> tuple[pd.DataFrame, dict]:
    """A day-by-day load plan from tomorrow to `target_date` aiming for `target_ctl`.

    Method, week by week:
    - aim to raise CTL by (gap / weeks left), but never by more than `max_ramp` per week
      (too fast a ramp is the classic route to illness/injury);
    - every `recovery_every`-th week is a recovery week at 60% of the previous week's load;
    - with `taper`, the final week's daily load is 60% of your fitness (CTL), so fatigue drains
      faster than fitness and you arrive fresh (positive form);
    - the week's load (7 x the needed daily average) is split evenly over your training days.
    Returns (plan: day, weekday, week, load, ctl, atl, tsb, session_hint;
             summary: weeks, ctl_now, ctl_end, reached, peak_day_load, notes)
    """
    ctl_now = float(load["ctl"].iloc[-1]) if not load.empty else 0.0
    first = start or (pd.to_datetime(load["day"].iloc[-1]) + pd.Timedelta(days=1) if not load.empty
                      else pd.Timestamp.today().normalize())
    target_date = pd.Timestamp(target_date).normalize()
    n_days = (target_date - first).days + 1
    notes = []
    if n_days < 7:
        return pd.DataFrame(), {"weeks": 0, "ctl_now": ctl_now, "ctl_end": ctl_now, "reached": False,
                                "peak_day_load": 0.0, "notes": ["Pick a target date at least a week away."]}
    days = pd.date_range(first, target_date, freq="D")
    wd_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    train = set(training_days) or set(wd_names)
    n_weeks = int(np.ceil(n_days / 7))
    # Decide each week's role up front so build weeks know how many of them are left.
    kinds = []
    for w in range(n_weeks):
        if taper and w == n_weeks - 1 and n_weeks > 1:
            kinds.append("taper")
        elif recovery_every and (w + 1) % recovery_every == 0 and w < n_weeks - 1:
            kinds.append("recovery")
        else:
            kinds.append("build")
    # A taper week at 60% of CTL costs about 6% of fitness, so build slightly above the target.
    build_goal = target_ctl / (1 - 0.4 * (1 - (1 - 1 / CTL_DAYS) ** 7)) if "taper" in kinds else target_ctl
    loads = np.zeros(n_days)
    ctl = ctl_now
    prev_build_total = 0.0
    for w, kind in enumerate(kinds):
        idx = np.arange(w * 7, min((w + 1) * 7, n_days))
        if kind == "taper":
            total = 0.6 * ctl * len(idx)  # below fitness: fatigue drains faster than fitness, form turns positive
        elif kind == "recovery":
            total = prev_build_total * 0.6
        else:
            builds_left = kinds[w:].count("build")
            step = min(max_ramp, max(0.0, build_goal - ctl) / builds_left)
            total = _load_for_ctl(ctl, ctl + step, len(idx)) * len(idx)
            prev_build_total = total
        tdays = [i for i in idx if wd_names[days[i].day_of_week] in train]
        for i in tdays:
            loads[i] = total / len(tdays)
        for i in idx:  # advance CTL through the week
            ctl += (loads[i] - ctl) / CTL_DAYS
    proj = project_load(load, loads.tolist(), first)
    proj["weekday"] = proj["day"].dt.strftime("%a")
    proj["week"] = ((proj["day"] - first).dt.days // 7) + 1
    ctl_end = float(proj["ctl"].iloc[-1])
    reached = ctl_end >= target_ctl - 0.5
    if not reached:
        builds = int(np.ceil((build_goal - ctl_now) / max_ramp))
        recoveries = builds // max(1, recovery_every - 1) if recovery_every else 0
        needed_weeks = builds + recoveries + (1 if taper else 0)
        notes.append(f"With a ramp of at most {max_ramp:g}/week you reach {ctl_end:.0f}, not {target_ctl:g}. "
                     f"That target needs about {needed_weeks} weeks including recovery"
                     + (" and taper" if taper else "") + " weeks, or a steeper ramp (riskier).")
    peak = float(loads.max())
    return proj, {"weeks": n_weeks, "ctl_now": ctl_now, "ctl_end": ctl_end, "reached": reached,
                  "peak_day_load": peak, "notes": notes}
