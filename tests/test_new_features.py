import json
import gzip

import duckdb
import pandas as pd
import pytest

from training_lab.stats import cycling as c
from training_lab.stats import insights, running, strength
from training_lab.transform.body import build_body_weight, build_personal_records
from training_lab.transform.stronglifts import build_stronglifts, map_stronglifts


# ---------------------------------------------------------------- weight + records
def test_body_weight_manual_overrides_garmin(tmp_path):
    g = tmp_path / "garmin"; g.mkdir()
    (g / "2026-11.json").write_text(json.dumps({"dateWeightList": [
        {"calendarDate": "2026-11-01", "weight": 80000.0}, {"calendarDate": "2026-11-02", "weight": 79500.0}]}))
    manual = tmp_path / "w.csv"
    manual.write_text("date,weight_kg\n2026-11-02,79.0\n\n2026-11-03,78.8\n")
    con = duckdb.connect()
    assert build_body_weight(con, g, manual) == 3
    assert con.execute("SELECT weight_kg, source FROM body_weight ORDER BY day").fetchall() == [
        (80.0, "garmin"), (79.0, "manual"), (78.8, "manual")]


def test_personal_records_use_latest_snapshot_and_labels(tmp_path):
    (tmp_path / "2026-01-01.json").write_text(json.dumps([{"typeId": 10, "value": 150.0}]))
    (tmp_path / "2026-02-01.json").write_text(json.dumps([
        {"typeId": 10, "value": 193.1, "prStartTimeLocalFormatted": "2026-01-20T10:00:00.0", "activityId": 5},
        {"typeId": 99, "value": 1.0}]))
    con = duckdb.connect()
    assert build_personal_records(con, tmp_path) == 2
    assert con.execute("SELECT label, value, achieved_on::VARCHAR FROM personal_records ORDER BY type_id").fetchall() == [
        ("Ride: best 20-min power", 193.1, "2026-01-20"), ("Garmin record type 99", 1.0, None)]


# ---------------------------------------------------------------- stronglifts
def test_stronglifts_long_layout_in_lb():
    raw = pd.DataFrame({"Date": ["2026-01-01"] * 2, "Exercise": ["Squat"] * 2, "Set": ["1", "2"],
                        "Reps": ["5", "5"], "Weight (lb)": ["100", "100"], "source_file": "x.csv"})
    sets, problem = map_stronglifts(raw)
    assert problem is None
    assert sets["weight_kg"].round(2).tolist() == [45.36, 45.36] and sets["set_no"].tolist() == [1, 2]


def test_stronglifts_wide_layout():
    raw = pd.DataFrame({"Date": ["2026-01-01"], "Exercise": ["Bench Press"], "Weight (kg)": ["50"],
                        "Set 1": ["5"], "Set 2": ["5"], "Set 3": ["3"]})
    sets, problem = map_stronglifts(raw)
    assert problem is None and sets["reps"].tolist() == [5, 5, 3]


def test_stronglifts_unrecognised_columns_explain():
    sets, problem = map_stronglifts(pd.DataFrame({"foo": ["1"], "bar": ["2"]}))
    assert sets.empty and "Columns found: foo, bar" in problem


def test_build_stronglifts_creates_sets_table(tmp_path):
    (tmp_path / "e.csv").write_text("Date,Exercise,Weight (kg),Set 1,Set 2\n2026-01-01,Squat,60,5,5\n")
    con = duckdb.connect()
    build_stronglifts(con, tmp_path)
    assert con.execute("SELECT exercise, set_no, reps, weight_kg FROM stronglifts_sets ORDER BY set_no").fetchall() == [
        ("Squat", 1, 5, 60.0), ("Squat", 2, 5, 60.0)]


def test_strength_stats():
    sets = pd.DataFrame({
        "day": pd.to_datetime(["2026-01-01"] * 2 + ["2026-03-02"] * 2),
        "exercise": "Squat", "set_no": [1, 2, 1, 2], "reps": [5, 5, 5, 3], "weight_kg": [60.0, 60.0, 70.0, 70.0]})
    sess = strength.per_session(sets)
    assert sess["e1rm_kg"].tolist() == pytest.approx([70.0, 70 * (1 + 5 / 30)])
    assert sess["all_sets_done"].tolist() == [True, False]
    prog = strength.progression(sess)
    assert prog["kg_per_month"].iloc[0] == pytest.approx((70 * 7 / 6 - 70) / (60 / 30.44))
    assert strength.estimated_1rm(pd.Series([100.0]), pd.Series([12])).isna().all()  # > 10 reps ignored


# ---------------------------------------------------------------- running
def test_running_per_run_filters_and_efficiency():
    runs = pd.DataFrame({
        "activity_id": [1, 2, 3], "day": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
        "indoor": [False, False, True], "distance_m": [5000.0, 3.0, 4000.0],
        "duration_s": [1500.0, 30.0, 1200.0], "moving_s": [1500.0, 30.0, 0.0], "avg_hr": [150.0, 100.0, 140.0],
        "run_cadence": 160.0, "stride_length_cm": 100.0, "ground_contact_ms": 250.0, "vertical_osc_cm": 8.0})
    out = running.per_run(runs)
    assert out["activity_id"].tolist() == [1, 3]  # 3 m run dropped
    assert out["pace_min_km"].tolist() == pytest.approx([5.0, 5.0])  # run 3 falls back to elapsed time
    assert out["efficiency"].iloc[0] == pytest.approx(200 / 150)
    wk = running.weekly_volume(runs.iloc[[0, 2]])
    assert wk["km"].sum() == pytest.approx(9.0)


# ---------------------------------------------------------------- year on year, records, cadence, W/kg
def rides_df():
    return pd.DataFrame({
        "activity_id": [1, 2, 3], "name": ["a", "b", "c"],
        "start_local": pd.to_datetime(["2025-03-10 08:00", "2026-03-11 08:00", "2026-03-12 08:00"]),
        "day": pd.to_datetime(["2025-03-10", "2026-03-11", "2026-03-12"]),
        "duration_s": [3600.0, 7200.0, 1800.0], "distance_m": [30000.0, 60000.0, 15000.0],
        "elevation_gain_m": [100.0, 300.0, None], "training_load": [50.0, 120.0, 30.0],
        "indoor": [False, True, True], "avg_bike_cadence": [None, 85.0, 90.0]})


def test_year_on_year():
    rides = rides_df()
    m = c.monthly_by_year(rides)
    assert m.set_index("year")["hours"].to_dict() == {2025: 1.0, 2026: 2.5}
    cum = c.cumulative_by_year(rides, today=pd.Timestamp("2026-03-15"))
    assert cum[cum["year"] == 2026]["hours"].iloc[-1] == pytest.approx(2.5)
    assert cum[cum["year"] == 2026]["day_of_year"].max() == 74  # stops at today
    cmp = c.same_date_last_year(c.training_load_model(rides, pd.Timestamp("2026-03-15")), m, pd.Timestamp("2026-03-15"))
    hours = cmp.set_index("metric").loc["Hours, year to date"]
    assert (hours["this_year"], hours["last_year"]) == (2.5, 1.0)
    assert "+150%" in insights.year_on_year(cmp)


def test_records_and_power_by_year():
    curve = pd.DataFrame({"activity_id": [1, 2], "day": pd.to_datetime(["2025-03-10", "2026-03-11"]),
                          "duration_s": [1200, 1200], "power_w": [180.0, 190.0]})
    rec = c.ride_records(rides_df(), curve).set_index("record")
    assert rec.loc["Best 20 min power", "value"] == "190 W" and rec.loc["Best 20 min power", "ride"] == "b"
    assert rec.loc["Longest ride", "value"] == "2.0 h"
    assert rec.loc["Biggest week", "value"] == "2.5 h"
    assert "2026 beats 2025 at 1 of 1" in insights.best_power_years(c.best_power_by_year(curve))


def test_cadence_distribution_excludes_coasting_and_weights_time():
    s = pd.DataFrame({"activity_id": 1, "t_s": [0.0, 1.0, 2.0, 4.0, 5.0], "cadence": [85.0, 85.0, 0.0, 95.0, 95.0]})
    d = c.cadence_distribution(s).set_index("band")["share"]
    # dt: 1, 1, (coast 2 s excluded), 1, 0 -> 80–89: 2 s, 90–99: 1 s
    assert d["80–89"] == pytest.approx(2 / 3) and d["90–99"] == pytest.approx(1 / 3)
    assert "below 70 rpm" in insights.cadence(c.cadence_distribution(s), c.cadence_trend(rides_df()))


def test_watts_per_kg_uses_latest_weigh_in():
    ftp = pd.DataFrame({"day": pd.to_datetime(["2026-01-01", "2026-02-15"]), "ftp_w": [200.0, 210.0]})
    w = pd.DataFrame({"day": pd.to_datetime(["2026-01-10", "2026-02-01"]), "weight_kg": [80.0, 75.0]})
    out = c.watts_per_kg(ftp, w)
    assert out["w_per_kg"].tolist() == pytest.approx([2.5, 2.8])  # first uses earliest weigh-in
    assert "W/kg" in insights.wkg(out)
    assert c.watts_per_kg(ftp, w.iloc[0:0])["w_per_kg"].isna().all()


def test_stronglifts_real_export_layout():
    """The StrongLifts app's own export: weight per set, body weight column, timed sets."""
    raw = pd.DataFrame({
        "Date (yyyy/mm/dd)": ["2017/11/03", "2017/11/03", "2018/01/01"],
        "Body Weight (KG)": ["100", "100", "100"],
        "Exercise": ["Squat", "Pushups", "Planks"],
        "Set 1 (Reps)": ["5", "12", None], "Set 1 (KG)": ["20", "0", None],
        "Set 2 (Reps)": ["5", "10", None], "Set 2 (KG)": ["22.5", "0", None],
        "Set 1 (Time)": [None, None, "60"],
        "source_file": "StrongLifts.csv",
    })
    sets, problem = map_stronglifts(raw)
    assert problem is None
    squat = sets[sets["exercise"] == "Squat"]
    assert squat["weight_kg"].tolist() == [20.0, 22.5]  # per-set weight, not body weight (100)
    assert sets[sets["exercise"] == "Pushups"]["reps"].tolist() == [12, 10]
    assert "Planks" not in set(sets["exercise"])  # timed sets have no reps
    sess = strength.per_session(sets)
    assert strength.bodyweight_exercises(sess) == ["Pushups"]
    assert sess.set_index("exercise").loc["Pushups", "e1rm_kg"] != sess.set_index("exercise").loc["Pushups", "e1rm_kg"]  # NaN
