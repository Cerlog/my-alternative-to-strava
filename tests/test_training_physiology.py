import json

import numpy as np
import pandas as pd
import pytest

from training_lab.stats import cycling as c
from training_lab.stats import physiology as ph
from training_lab.stats import readiness as rd
from training_lab.stats import training as t
from training_lab.stats import wellness as w
from training_lab.transform.wellness import parse_sleep


# ---------------------------------------------------------------- ride types
@pytest.mark.parametrize("name, indoor, expected", [
    ("Zwift - FTP Test [Standard] on Gotham Grind", True, "FTP test"),
    ("Zwift - Race: Stage 2 - Race - Tour of Watopia 2026 (E)", True, "Race"),
    ("Zwift - Group Ride: Zwift Racing: Racing 101 (E)", True, "Race"),  # race beats group ride
    ("Zwift - Pacer Group Ride with Maria", True, "Group ride / event"),
    ("Zwift - eFondo: zFondo Series", True, "Group ride / event"),
    ("Springfield - Zone 2 Aerobic", False, "Workout"),
    ("Zwift - Watopia", True, "Free ride"),
    ("Springfield Cycling", False, "Outdoor ride"),
])
def test_classify_rides(name, indoor, expected):
    assert t.classify_rides(pd.DataFrame({"name": [name], "indoor": [indoor]})).iloc[0] == expected


def test_ftp_test_results():
    rides = pd.DataFrame({"activity_id": [1, 2], "name": ["Zwift - FTP Test", "Zwift - Watopia"], "indoor": True,
                          "day": pd.to_datetime(["2026-01-01", "2026-01-02"])})
    curve = pd.DataFrame({"activity_id": [1, 1, 2], "duration_s": [60, 1200, 1200], "power_w": [300.0, 200.0, 250.0]})
    out = t.ftp_test_results(rides, curve)
    assert out["ftp_20min_w"].tolist() == [190.0] and out["ftp_ramp_w"].tolist() == [225.0]


# ---------------------------------------------------------------- comebacks + planner
def test_breaks_and_comebacks():
    days = list(pd.date_range("2026-01-01", periods=60)) + list(pd.date_range("2026-03-22", periods=120))
    rides = pd.DataFrame({"activity_id": range(len(days)), "day": days, "training_load": 60.0, "duration_s": 3600.0})
    load = c.training_load_model(rides, today=pd.Timestamp("2026-07-20"))
    curve = pd.DataFrame({"activity_id": [0, 70], "day": pd.to_datetime(["2026-02-20", "2026-03-25"]),
                          "duration_s": 1200, "power_w": [200.0, 180.0]})
    b = t.breaks_and_comebacks(rides, load, curve)
    assert len(b) == 1
    row = b.iloc[0]
    assert row["days_off"] == 20 and row["ctl_after"] < row["ctl_before"]
    assert row["days_to_regain"] > 0 and (row["p20_before"], row["p20_after"]) == (200.0, 180.0)
    assert "fitness lost per week off" in t.comeback_insight(b)


def test_project_load_matches_model_recursion():
    rides = pd.DataFrame({"activity_id": range(3), "day": pd.date_range("2026-01-01", periods=3),
                          "training_load": [50.0, 60.0, 70.0], "duration_s": 3600.0})
    full = c.training_load_model(rides, today=pd.Timestamp("2026-01-05"))
    partial = c.training_load_model(rides.iloc[:2], today=pd.Timestamp("2026-01-02"))
    proj = t.project_load(partial, [70.0, 0.0, 0.0])
    assert proj["ctl"].tolist() == pytest.approx(full["ctl"].iloc[-3:].tolist())
    assert proj["tsb"].tolist() == pytest.approx(full["tsb"].iloc[-3:].tolist())


def test_patterns():
    rides = pd.DataFrame({"start_local": pd.to_datetime(["2026-01-05 07:00", "2026-01-05 18:00", "2026-01-10 12:00"]),
                          "duration_s": [3600.0, 1800.0, 7200.0], "norm_power_w": [150.0, 160.0, 170.0], "avg_hr": 140.0})
    wd = t.by_weekday(rides).set_index("weekday")
    assert wd.loc["Mon", "rides"] == 2 and wd.loc["Sat", "hours"] == 2.0 and wd.loc["Sun", "rides"] == 0
    tod = t.by_time_of_day(rides).set_index("slot")
    assert tod.loc["morning (6–11)", "rides"] == 1 and tod.loc["evening (18–22)", "median_np_w"] == 160.0


# ---------------------------------------------------------------- physiology
def ride_samples(aid, minutes, power, hr, start_hr=None):
    t_s = np.arange(0, minutes * 60, 1.0)
    return pd.DataFrame({"activity_id": aid, "t_s": t_s, "power_w": power, "hr": hr if start_hr is None else np.where(t_s < 60, start_hr, hr)})


def test_hr_profile_and_zones():
    s = pd.concat([ride_samples(1, 40, 250.0, 160.0), ride_samples(2, 40, 150.0, 130.0, start_hr=190.0)])
    s.loc[(s["activity_id"] == 2) & (s["t_s"] == 100), "hr"] = 230.0  # single-sample spike: ignored
    prof = ph.hr_profile(s, pd.DataFrame({"max_hr": [188.0]}))
    # ride 2's best (first full) window includes the 60 s at 190 bpm: (60*190 + 1140*130) / 1200 = 133
    assert prof["max_hr"] == pytest.approx(190.0) and prof["lthr"] == pytest.approx((160 + 133) / 2, abs=0.2)
    bounds = ph.hr_zone_bounds(160).set_index("zone")
    assert bounds.loc["Z2 endurance", "low_bpm"] == 130 and bounds.loc["Z5 VO2max+", "low_bpm"] == 160
    rides = pd.DataFrame({"activity_id": [1], "day": pd.to_datetime(["2026-01-01"])})
    oz = ph.own_zone_time(ride_samples(1, 60, 200.0, 152.0), rides, 160).set_index("zone")["hours"]
    assert oz["Z4 threshold"] == pytest.approx(1.0, abs=0.01) and oz.drop("Z4 threshold").sum() == 0


def test_cp_model_and_w_prime_balance():
    cp, wp = 200.0, 20_000.0
    curve = pd.DataFrame({"activity_id": 1, "day": pd.Timestamp("2026-01-05"), "duration_s": [300, 600, 1200],
                          "power_w": [cp + wp / d for d in (300, 600, 1200)]})
    m = ph.cp_model(curve)
    assert m["cp_w"].iloc[0] == pytest.approx(cp) and m["w_prime_j"].iloc[0] == pytest.approx(wp)
    assert ph.cp_for_day(m, pd.Timestamp("2025-01-01")) == pytest.approx((cp, wp))  # before first block: first
    # 100 s at CP + 100 W drains 10 kJ = 50%; then riding below CP refills it
    s = pd.DataFrame({"t_s": np.arange(0, 400, 1.0), "power_w": [300.0] * 100 + [100.0] * 300})
    wb = ph.w_prime_balance(s, cp, wp)
    assert wb["wbal_pct"].min() == pytest.approx(50.0, abs=0.6)
    assert wb["wbal_pct"].iloc[-1] > 70 and wb["wbal_pct"].max() <= 100
    assert "lowest point 50%" in ph.wbal_insight(wb, cp, wp)


# ---------------------------------------------------------------- sleep + readiness
def test_parse_sleep(tmp_path):
    (tmp_path / "2025-07.json").write_text(json.dumps([
        {"calendarDate": "2025-07-06", "values": {"totalSleepTimeInSeconds": 25200, "deepTime": 3600, "lightTime": 14400,
                                                  "remTime": 7200, "awakeTime": 600, "sleepScore": 80, "restingHeartRate": 52,
                                                  "avgOvernightHrv": 60.0, "respiration": 15.0, "spO2": 94.0,
                                                  "localSleepStartTimeInMillis": 1751762520000}},
        {"calendarDate": "2025-07-07", "values": {"totalSleepTimeInSeconds": None}}]))
    df = parse_sleep(tmp_path)
    assert len(df) == 1 and df["sleep_h"].iloc[0] == 7.0 and df["hrv_ms"].iloc[0] == 60.0
    assert df["sleep_start"].iloc[0] == pd.Timestamp("2025-07-06 00:42:00")


def sleep_frame(n, hrv=60.0, last_hrv=None, last_h=7.5, score=80):
    days = pd.date_range("2026-01-01", periods=n)
    hrvs = [hrv] * (n - 1) + [last_hrv if last_hrv is not None else hrv]
    hours = [7.5] * (n - 1) + [last_h]
    return pd.DataFrame({"day": days, "sleep_h": hours, "score": score, "hrv_ms": hrvs,
                         "deep_h": 1.2, "light_h": 4.5, "rem_h": 1.6, "awake_h": 0.2})


def test_readiness_all_good_and_penalties():
    n = 30
    well = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=n), "resting_hr": 55.0, "worn_min": 900, "stress_avg": 30.0})
    base = w.rhr_baseline(well)
    r = rd.daily_readiness(base, sleep_frame(n), well, pd.DataFrame())
    assert r["score"].iloc[-1] == 100 and r["level"].iloc[-1] == "ready"
    well.loc[n - 1, "resting_hr"] = 62.0  # +7 bpm -> 28 points
    well.loc[n - 2, "stress_avg"] = 60.0  # stress yesterday -> 12 points
    sl = sleep_frame(n, last_hrv=48.0)    # -20% HRV -> 20 points
    r = rd.daily_readiness(w.rhr_baseline(well), sl, well, pd.DataFrame())
    last = r.iloc[-1]
    assert last["score"] == 100 - 28 - 20 - 12 and last["level"] == "recover"  # 40 < 50
    assert "resting HR +7 bpm" in last["notes"] and "HRV 20% below normal" in last["notes"]


def test_naps_excluded_and_sleep_insight():
    s = sleep_frame(5)
    s.loc[2, "sleep_h"] = 1.0
    assert len(rd.main_sleep(s)) == 4
    assert "4 nights recorded" in rd.sleep_insight(s)
