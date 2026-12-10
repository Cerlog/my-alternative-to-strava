import numpy as np
import pandas as pd
import pytest

from training_lab.stats import overview as ov
from training_lab.stats import strength as st
from training_lab.stats import trends as tr
from training_lab.transform.stronglifts import map_workouts


# ---------------------------------------------------------------- strength deep dive
def sessions_frame(exercise, weights, done=True, start="2024-01-01"):
    days = pd.date_range(start, periods=len(weights), freq="3D")
    return pd.DataFrame({"day": days, "exercise": exercise, "top_kg": weights, "e1rm_kg": np.array(weights) * 7 / 6,
                         "volume_kg": np.array(weights) * 25, "total_reps": 25, "sets": 5,
                         "all_sets_done": done if isinstance(done, list) else [done] * len(weights)})


def test_flag_suspect_autopilot_run_and_plateau():
    real = [20.0, 22.5, 20.0, 22.5, 25.0, 22.5, 20.0, 22.5] * 2          # normal, non-monotonic accessory work
    autopilot = [25.0 + 2.5 * i for i in range(1, 25)]                  # +2.5 every session: 27.5 → 85
    plateau = [85.0, 85.0, 82.5, 85.0]                                  # stays high, repeats weights
    back = [22.5, 20.0]
    s = st.flag_suspect(sessions_frame("Barbell Curl", real + autopilot + plateau + back))
    flags = s["suspect"].tolist()
    assert not any(flags[:16])                                           # real sessions kept
    assert all(flags[-6:-2])                                             # plateau after the run is sticky
    assert not any(flags[-2:])                                           # back to normal → no longer suspect
    assert s.loc[s["top_kg"] > 40, "suspect"].all()


def test_main_lifts_never_flagged():
    s = st.flag_suspect(sessions_frame("Squat", [20.0 + 2.5 * i for i in range(40)]))
    assert not s["suspect"].any()


def test_rep_records_cascade_and_exclude_suspect():
    sets = pd.DataFrame({"day": pd.to_datetime(["2024-01-01"] * 2 + ["2024-02-01"] * 2),
                         "exercise": "Squat", "set_no": [1, 2, 1, 2], "reps": [5, 3, 5, 1], "weight_kg": [60.0, 65.0, 70.0, 60.0]})
    sess = st.flag_suspect(st.per_session(sets))
    rr = st.rep_records(sets, sess, "Squat").set_index("reps")["best_kg"]
    assert rr[5] == 70.0 and rr[3] == 70.0 and rr[1] == 70.0  # a heavier 5RM is also a 3RM / 1RM


def test_stall_deload_events():
    s = st.flag_suspect(sessions_frame("Squat", [50, 52.5, 55, 55, 55, 49.5, 52], done=[True, True, False, False, False, True, True]))
    ev = st.stall_deload_events(s, "Squat")
    assert ev.loc[ev["event"] == "stall", "top_kg"].tolist() == [55]
    assert ev.loc[ev["event"] == "deload", "top_kg"].tolist() == [49.5]
    assert ev.loc[ev["event"] == "new best", "top_kg"].tolist() == [50, 52.5, 55]


def test_lift_balance_flags_lagging_deadlift():
    s = pd.concat([sessions_frame(ex, [w * 6 / 7]) for ex, w in
                   [("Squat", 100), ("Deadlift", 90), ("Bench Press", 75), ("Overhead Press", 50), ("Barbell Row", 68)]])
    bal = st.lift_balance(s).set_index("lift")
    assert bal.loc["Deadlift", "ratio"] == pytest.approx(0.9)
    assert bal.loc["Deadlift", "verdict"] == "Deadlift lags" and bal.loc["Bench Press", "verdict"] == "balanced"


def test_map_workouts_and_stats():
    raw = pd.DataFrame({"Date (yyyy/mm/dd)": ["2024/01/01", "2024/01/01", "2024/01/03"], "Workout": ["1", "1", "2"],
                        "Workout Name": ["Workout A", "Workout A", "Workout B"], "Exercise": ["Squat", "Bench Press", "Squat"],
                        "Duration (hours)": ["1", "1", "0.75"], "Start Time (h:mm)": ["6:30 PM", "6:30 PM", "7:00 AM"],
                        "Workout Volume (KG)": ["2000", "2000", "1500"]})
    w = map_workouts(raw)
    assert len(w) == 2 and w["exercises"].tolist() == [2, 1] and w["start_time"].tolist() == ["18:30", "07:00"]
    ws = st.workout_stats(w)
    assert ws["median_rest_days"] == 1 and ws["median_duration_min"] == pytest.approx(52.5)
    assert st.workouts_per_month(w)["workouts"].tolist() == [2]


# ---------------------------------------------------------------- trends
def series(values, start="2025-01-01", freq="7D"):
    return pd.DataFrame({"day": pd.date_range(start, periods=len(values), freq=freq), "value": values})


def test_trend_detects_rise_with_ci():
    rng = np.random.default_rng(1)
    d = series(100 + 0.5 * np.arange(60) + rng.normal(0, 1, 60))  # +0.5 per week ≈ +2.17 per month
    t = tr.trend(d)
    assert t["verdict"] == "rising" and t["ci_low"] < 0.5 * 30.44 / 7 < t["ci_high"]
    assert "rising" in tr.trend_sentence("FTP", "W", t)


def test_trend_no_trend_and_too_little_data():
    rng = np.random.default_rng(2)
    assert tr.trend(series(rng.normal(50, 1, 60)))["verdict"] == "no significant trend"
    assert tr.trend(series([1.0, 2.0, 3.0]))["verdict"] == "not enough data"


def test_change_points_find_level_shift_only():
    rng = np.random.default_rng(3)
    d = series(np.r_[rng.normal(150, 2, 30), rng.normal(170, 2, 30)])
    cps = tr.change_points(d)
    assert len(cps) == 2 and cps["n"].tolist() == [30, 30]
    assert cps["mean"].round(0).tolist() == [150, 170]
    assert len(tr.change_points(series(rng.normal(150, 2, 60)))) == 1  # pure noise: no split


def test_correlate_with_lag():
    days = pd.date_range("2025-01-01", periods=60)
    rng = np.random.default_rng(4)
    load = rng.uniform(0, 150, 60)
    rhr = 55 + np.r_[0, 0.05 * load[:-1]] + rng.normal(0, 0.3, 60)  # today's RHR follows yesterday's load
    daily = pd.DataFrame({"day": days, "training_load": load, "resting_hr": rhr})
    assert tr.correlate(daily, "training_load", "resting_hr", 1)["rho"] > 0.8
    assert abs(tr.correlate(daily, "training_load", "resting_hr", 0)["rho"]) < 0.3
    res = tr.correlate(daily.iloc[:12], "training_load", "resting_hr", 1)
    assert "Small sample" in tr.describe_correlation(res, "load", "RHR", 1)


# ---------------------------------------------------------------- overview
def test_training_days_streaks_and_calendar():
    acts = pd.DataFrame({"day": pd.to_datetime(["2026-01-05", "2026-01-12", "2026-01-26"]), "sport": "cycling",
                         "duration_s": 3600.0, "training_load": 50.0})
    wk = pd.DataFrame({"day": pd.to_datetime(["2026-01-13"]), "duration_h": [1.0]})
    days = ov.training_days(acts, wk)
    assert set(days["sport"]) == {"cycling", "strength"}
    s = ov.streaks(days, today=pd.Timestamp("2026-01-28"))
    assert s["longest_weeks"] == 2 and s["current_weeks"] == 1 and s["weeks_total"] == 4
    cal = ov.calendar(days, pd.Timestamp("2026-01-12"), pd.Timestamp("2026-01-14"))
    assert cal["main_sport"].tolist() == ["cycling", "strength", "rest"]


def test_goal_progress_directions():
    goals = pd.DataFrame({"metric": ["ftp_w", "resting_hr", "ctl"], "target": [200, 50, 40], "deadline": [None, None, "2020-01-01"]})
    prog = ov.goal_progress(goals, {"ftp_w": 180, "resting_hr": 52, "ctl": 20}, {"ftp_w": 160, "resting_hr": 56, "ctl": 10})
    p = prog.set_index("metric")
    assert p.loc["ftp_w", "progress"] == pytest.approx(0.5) and p.loc["resting_hr", "progress"] == pytest.approx(4 / 6)
    assert p.loc["ctl", "status"] == "missed deadline"


def test_coverage_share():
    cov = ov.coverage({"rides": pd.Series(pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-02"]))},
                      pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-10"))
    assert cov["days_covered"].tolist() == [2] and cov["share"].iloc[0] == pytest.approx(0.2)


def test_weekly_summary_mentions_volume_and_sports():
    days = pd.DataFrame({"day": pd.to_datetime(["2026-01-05", "2026-01-06"]), "sport": ["cycling", "strength"],
                         "hours": [1.5, 1.0], "sessions": [1, 1], "load": [80.0, np.nan]})
    md = ov.weekly_summary(pd.Timestamp("2026-01-05"), days, pd.DataFrame(), pd.DataFrame(columns=["day", "norm_power_w"]),
                           pd.DataFrame(columns=["day", "resting_hr", "elevated"]), pd.DataFrame(columns=["day", "sleep_h", "score"]))
    assert "2.5 h in 2 sessions" in md and "- cycling: 1 session, 1.5 h" in md
