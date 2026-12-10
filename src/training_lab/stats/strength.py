"""StrongLifts analysis (Strength page).

Input `sets`: stronglifts_sets (day, exercise, set_no, reps, weight_kg).
"""

import pandas as pd


def estimated_1rm(weight_kg: pd.Series, reps: pd.Series) -> pd.Series:
    """Epley estimate: 1RM = weight x (1 + reps / 30).

    Only sets of 1–10 reps are used: beyond ~10 reps the formula overestimates.
    A single (1 rep) is taken at face value. 0 kg (bodyweight moves) gives NaN.
    """
    est = (weight_kg * (1 + reps / 30)).where(weight_kg > 0)
    est = est.where(reps != 1, weight_kg)
    return est.where((reps >= 1) & (reps <= 10))


def per_session(sets: pd.DataFrame) -> pd.DataFrame:
    """One row per exercise per workout day.

    - top_kg: heaviest weight lifted that day;
    - e1rm_kg: best estimated 1RM of the day's sets (Epley);
    - volume_kg: sum of weight x reps (tonnage) across all sets;
    - total_reps: all reps that day (the progress measure for bodyweight moves,
      which StrongLifts logs at 0 kg);
    - all_sets_done: True when every set reached 5 reps (StrongLifts' rule for
      adding weight next session).

    Returns: day, exercise, top_kg, e1rm_kg, volume_kg, total_reps, sets, all_sets_done
    """
    cols = ["day", "exercise", "top_kg", "e1rm_kg", "volume_kg", "total_reps", "sets", "all_sets_done"]
    if sets.empty:
        return pd.DataFrame(columns=cols)
    s = sets.assign(day=pd.to_datetime(sets["day"]),
                    e1rm=estimated_1rm(sets["weight_kg"], sets["reps"]),
                    volume=sets["weight_kg"] * sets["reps"])
    g = s.groupby(["day", "exercise"]).agg(
        top_kg=("weight_kg", "max"), e1rm_kg=("e1rm", "max"), volume_kg=("volume", "sum"), total_reps=("reps", "sum"),
        sets=("reps", "size"), all_sets_done=("reps", lambda r: bool((r >= 5).all())),
    )
    return g.reset_index()[cols]


def progression(sessions: pd.DataFrame) -> pd.DataFrame:
    """Per exercise: first vs latest estimated 1RM and the change per month (suspect sessions excluded).

    Returns: exercise, sessions, first_e1rm, latest_e1rm, best_e1rm, kg_per_month
    """
    rows = []
    sessions = clean(sessions)
    for ex, g in sessions.dropna(subset=["e1rm_kg"]).sort_values("day").groupby("exercise"):
        months = max((g["day"].iloc[-1] - g["day"].iloc[0]).days / 30.44, 1e-9)
        rows.append({
            "exercise": ex, "sessions": len(g), "first_e1rm": g["e1rm_kg"].iloc[0],
            "latest_e1rm": g["e1rm_kg"].iloc[-1], "best_e1rm": g["e1rm_kg"].max(),
            "kg_per_month": (g["e1rm_kg"].iloc[-1] - g["e1rm_kg"].iloc[0]) / months if len(g) > 1 else 0.0,
        })
    return pd.DataFrame(rows, columns=["exercise", "sessions", "first_e1rm", "latest_e1rm", "best_e1rm", "kg_per_month"])


def insight(prog: pd.DataFrame, sessions: pd.DataFrame) -> str:
    if prog.empty:
        return ""
    regular = prog[(prog["sessions"] >= 10) & prog["latest_e1rm"].gt(0)]
    if regular.empty:
        return ""
    best = regular.loc[regular["kg_per_month"].idxmax()]  # >= 10 sessions, so a handful of logs can't win
    stalled = sessions.sort_values("day").groupby("exercise").tail(3)
    stalled = stalled.groupby("exercise")["all_sets_done"].apply(lambda s: len(s) == 3 and not s.any())
    text = f"Fastest progress: {best['exercise']} at {best['kg_per_month']:+.1f} kg/month (estimated 1RM)."
    if stalled.any():
        text += (f" Stalled (missed reps 3 sessions in a row): {', '.join(stalled[stalled].index)}; "
                 "StrongLifts suggests a 10% deload there.")
    return text


def bodyweight_exercises(sessions: pd.DataFrame) -> list[str]:
    """Exercises always logged at 0 kg (push-ups, dips, pull-ups...)."""
    g = sessions.groupby("exercise")["top_kg"].max()
    return sorted(g[g <= 0].index)


# --------------------------------------------------------------------------- data quality

MAIN_LIFTS = ["Squat", "Bench Press", "Deadlift", "Overhead Press", "Barbell Row"]
SUSPECT_FACTOR = 2.0


AUTOPILOT_RUN = 10      # consecutive sessions, each heavier than the last
AUTOPILOT_FACTOR = 1.5  # ... ending this far above your usual weight


def flag_suspect(sessions: pd.DataFrame) -> pd.DataFrame:
    """Mark accessory-exercise sessions whose weight looks auto-incremented.

    The StrongLifts app adds weight after every "successful" session, so an
    accessory you don't actually log carefully can climb on autopilot (your
    barbell curl went +2.5 kg every session through 2024, up to 161 kg, while
    your squat was ~30 kg). Long runs of increases are normal on the main lifts
    (that's 5x5 linear progression), so the five main lifts are never flagged.

    An accessory session is suspect when either
    - it's in a run of >= 10 consecutive heavier sessions AND its weight is more
      than 1.5x your typical weight for that exercise outside such runs, or
    - it follows such a run and the weight hasn't come back below 1.5x typical yet, or
    - its weight is more than 2x the exercise's overall median.
    Suspect sessions stay visible on charts but are excluded from records,
    progression and trend statistics.
    Returns: sessions with a boolean `suspect` column.
    """
    s = sessions.sort_values(["exercise", "day"]).copy()
    s["suspect"] = False
    for ex, g in s.groupby("exercise"):
        if ex in MAIN_LIFTS:
            continue
        up = g["top_kg"].diff() > 0
        group = (~up).cumsum()                              # each run of increases (plus its start)
        run_len = up.groupby(group).transform("sum")
        in_run = run_len >= AUTOPILOT_RUN                   # the *whole* run, including its first sessions
        typical = g.loc[~in_run & (g["top_kg"] > 0), "top_kg"].median()
        overall = g.loc[g["top_kg"] > 0, "top_kg"].median()
        flag = pd.Series(False, index=g.index)
        if pd.notna(typical):
            flag |= in_run & (g["top_kg"] > AUTOPILOT_FACTOR * typical)
            # Once on autopilot, stay suspect until the weight is back in your normal range
            # (the plateau after a runaway run repeats weights, which breaks the run itself).
            on, sticky = False, []
            for f, w in zip(flag, g["top_kg"]):
                on = bool(f) or (on and w > AUTOPILOT_FACTOR * typical)
                sticky.append(on)
            flag = pd.Series(sticky, index=g.index)
        if pd.notna(overall):
            flag |= g["top_kg"] > SUSPECT_FACTOR * overall
        s.loc[g.index, "suspect"] = flag
    return s.sort_index()


def clean(sessions: pd.DataFrame) -> pd.DataFrame:
    """Sessions without suspect ones (flags them first if needed)."""
    s = sessions if "suspect" in sessions else flag_suspect(sessions)
    return s[~s["suspect"]]


# --------------------------------------------------------------------------- per exercise

def rep_records(sets: pd.DataFrame, sessions: pd.DataFrame, exercise: str) -> pd.DataFrame:
    """Heaviest weight lifted for each rep count (1–12) for one exercise, suspect sessions excluded.

    Returns: reps, best_kg, day
    """
    ok = clean(sessions)
    ok = ok[ok["exercise"] == exercise][["day"]]
    s = sets[(sets["exercise"] == exercise) & (sets["weight_kg"] > 0)].assign(day=lambda d: pd.to_datetime(d["day"]))
    s = s.merge(ok, on="day")
    if s.empty:
        return pd.DataFrame(columns=["reps", "best_kg", "day"])
    best = s.loc[s.groupby("reps")["weight_kg"].idxmax()][["reps", "weight_kg", "day"]]
    best = best[best["reps"] <= 12].rename(columns={"weight_kg": "best_kg"}).sort_values("reps")
    # a heavier weight at more reps also counts as a record for fewer reps
    best["best_kg"] = best["best_kg"][::-1].cummax()[::-1]
    return best.reset_index(drop=True)


def completion_by_quarter(sessions: pd.DataFrame, exercise: str) -> pd.DataFrame:
    """Share of sessions where every set hit 5+ reps, per quarter. Returns: quarter, sessions, completion"""
    s = sessions[sessions["exercise"] == exercise]
    if s.empty:
        return pd.DataFrame(columns=["quarter", "sessions", "completion"])
    q = pd.to_datetime(s["day"]).dt.to_period("Q").dt.start_time
    g = s.assign(quarter=q).groupby("quarter").agg(sessions=("all_sets_done", "size"), completion=("all_sets_done", "mean"))
    return g.reset_index()


def stall_deload_events(sessions: pd.DataFrame, exercise: str) -> pd.DataFrame:
    """Timeline of stalls and deloads for one exercise.

    - deload: top weight drops >= 5% vs the previous session;
    - stall: third consecutive session with missed reps (StrongLifts' deload trigger);
    - new best: top weight above every earlier session.
    Returns: day, event, top_kg
    """
    s = clean(sessions)
    s = s[s["exercise"] == exercise].sort_values("day")
    if s.empty:
        return pd.DataFrame(columns=["day", "event", "top_kg"])
    prev = s["top_kg"].shift()
    missed = ~s["all_sets_done"]
    run = missed.groupby((~missed).cumsum()).cumsum()
    events = []
    events += [("deload", d, w) for d, w in s.loc[(s["top_kg"] < prev * 0.95), ["day", "top_kg"]].itertuples(index=False)]
    events += [("stall", d, w) for d, w in s.loc[run == 3, ["day", "top_kg"]].itertuples(index=False)]
    events += [("new best", d, w) for d, w in s.loc[s["top_kg"] > s["top_kg"].cummax().shift().fillna(0), ["day", "top_kg"]].itertuples(index=False)]
    out = pd.DataFrame(events, columns=["event", "day", "top_kg"])
    return out[["day", "event", "top_kg"]].sort_values("day").reset_index(drop=True)


def time_at_weight(sessions: pd.DataFrame, exercise: str) -> pd.DataFrame:
    """How many sessions you spent at each top weight. Returns: top_kg, sessions, first_day, last_day"""
    s = clean(sessions)
    s = s[(s["exercise"] == exercise) & (s["top_kg"] > 0)]
    g = s.groupby("top_kg").agg(sessions=("day", "size"), first_day=("day", "min"), last_day=("day", "max"))
    return g.reset_index().sort_values("top_kg")


# --------------------------------------------------------------------------- balance

# Typical ratios for balanced recreational lifters, relative to the squat 1RM
# (and OHP / row relative to bench), from common strength-standard tables.
STANDARD_RATIOS = {
    ("Deadlift", "Squat"): 1.20,
    ("Bench Press", "Squat"): 0.75,
    ("Overhead Press", "Bench Press"): 0.65,
    ("Barbell Row", "Bench Press"): 0.90,
}


def lift_balance(sessions: pd.DataFrame, window_days: int = 120, today: pd.Timestamp | None = None) -> pd.DataFrame:
    """Your lift ratios vs typical ones, from the best estimated 1RM in the last `window_days`.

    Falls back to all-time bests when a lift wasn't trained recently.
    Returns: lift, relative_to, ratio, typical, verdict
    """
    s = clean(sessions).dropna(subset=["e1rm_kg"])
    if s.empty:
        return pd.DataFrame(columns=["lift", "relative_to", "ratio", "typical", "verdict"])
    today = (today or pd.to_datetime(s["day"]).max()).normalize()
    recent = s[pd.to_datetime(s["day"]) > today - pd.Timedelta(days=window_days)]
    best = recent.groupby("exercise")["e1rm_kg"].max().combine_first(s.groupby("exercise")["e1rm_kg"].max())
    rows = []
    for (lift, ref), typical in STANDARD_RATIOS.items():
        if lift in best and ref in best and best[ref] > 0:
            ratio = best[lift] / best[ref]
            off = ratio / typical - 1
            verdict = "balanced" if abs(off) <= 0.15 else (f"{lift} lags" if off < 0 else f"{ref} lags")
            rows.append({"lift": lift, "relative_to": ref, "ratio": ratio, "typical": typical, "verdict": verdict})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- workouts

def workout_stats(workouts: pd.DataFrame) -> dict:
    """Summary of workout structure: frequency, rest days, duration, A vs B."""
    if workouts.empty:
        return {}
    w = workouts.assign(day=pd.to_datetime(workouts["day"])).sort_values("day")
    gaps = w["day"].diff().dt.days.dropna()
    recent = w[w["day"] > w["day"].max() - pd.Timedelta(days=90)]
    return {
        "workouts": len(w),
        "years": sorted(w["day"].dt.year.unique()),
        "per_week_recent": len(recent) / (90 / 7),
        "median_rest_days": float(gaps[gaps <= 14].median() - 1) if (gaps <= 14).any() else float("nan"),
        "median_duration_min": float(w["duration_h"].where(w["duration_h"] > 0).median() * 60),
        "by_name": w.groupby("workout_name").agg(workouts=("day", "size"), median_volume_kg=("volume_kg", "median"),
                                                 median_minutes=("duration_h", lambda x: x[x > 0].median() * 60)).reset_index(),
    }


def workouts_per_month(workouts: pd.DataFrame) -> pd.DataFrame:
    """Returns: month, workouts"""
    if workouts.empty:
        return pd.DataFrame(columns=["month", "workouts"])
    m = pd.to_datetime(workouts["day"]).dt.to_period("M")
    g = m.value_counts().sort_index()
    full = pd.period_range(g.index.min(), g.index.max(), freq="M")
    g = g.reindex(full, fill_value=0)
    return pd.DataFrame({"month": full.to_timestamp(), "workouts": g.to_numpy()})
