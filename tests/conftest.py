"""Shared fixture: a tiny raw-data tree in Garmin's real shapes, and a DB built from it."""

import gzip
import json
from pathlib import Path

import pytest

import training_lab.db
import training_lab.settings
import training_lab.refresh
import training_lab.stats.events
from training_lab.transform.activities import build_activities, build_power_curve, build_zones
from training_lab.transform.body import build_body_weight, build_personal_records
from training_lab.transform.fitness import build_ftp, build_training_status, build_vo2max
from training_lab.transform.ride_samples import build_ride_samples
from training_lab.transform.steps import build_daily_steps
from training_lab.transform.stronglifts import build_stronglifts
from training_lab.transform.wellness import build_sleep, build_wellness


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    """Tests never read or write the real settings.json."""
    monkeypatch.setattr(training_lab.settings, "SETTINGS_PATH", tmp_path / "settings.json")


def activity(aid, type_key, start, **extra):
    return {
        "activityId": aid, "activityName": f"a{aid}", "startTimeLocal": start,
        "activityType": {"typeKey": type_key}, "distance": 20000.0, "duration": 3600.0,
        "someNewGarminField": "ignored", **extra,
    }


def details(aid, n=120, power=200.0, hr=140.0):
    # Descriptor order deliberately differs from Garmin's sample to prove lookup by key.
    keys = ["directHeartRate", "directTimestamp", "directPower", "sumDistance", "directBikeCadence"]
    rows = [{"metrics": [0.0 if i == 0 else hr, 1_700_000_000_000 + i * 1000, power, i * 8.0, 85.0]}
            for i in range(n)]
    return {
        "activityId": aid,
        "metricDescriptors": [{"metricsIndex": i, "key": k} for i, k in enumerate(keys)],
        "activityDetailMetrics": rows,
    }


@pytest.fixture
def raw_tree(tmp_path) -> dict[str, Path]:
    d = {name: tmp_path / "raw" / name for name in
         ["steps", "activities", "vo2max", "ftp", "training_status", "details", "stronglifts", "body", "prs"]}
    for p in d.values():
        p.mkdir(parents=True)
    (d["steps"] / "2026-11.json").write_text(json.dumps([
        {"calendarDate": "2026-11-02", "totalSteps": 9000, "totalDistance": 7000, "stepGoal": 8000},
        {"calendarDate": "2026-11-03", "totalSteps": None, "totalDistance": None, "stepGoal": 8000},
    ]))
    curve = {"maxAvgPower_1": 700.0, "maxAvgPower_60": 350.0, "maxAvgPower_1200": 210.0, "maxAvgPower_7200": None}
    zones = {"powerTimeInZone_1": 1800.0, "powerTimeInZone_2": 1200.0, "hrTimeInZone_2": 3000.0, "hrTimeInZone_3": 600.0}
    (d["activities"] / "2026-11.json").write_text(json.dumps([
        activity(1, "virtual_ride", "2026-11-02 18:00:00", avgPower=200.0, normPower=215.0,
                 averageHR=140.0, activityTrainingLoad=80.0, aerobicTrainingEffect=3.1, **curve, **zones),
        activity(2, "cycling", "2026-11-04 09:00:00", averageHR=130.0),
        activity(3, "running", "2026-11-05 07:00:00", averageHR=150.0, averageRunningCadenceInStepsPerMinute=160.0),
    ]))
    (d["vo2max"] / "2026-11.json").write_text(json.dumps([
        {"generic": None, "cycling": {"calendarDate": "2026-11-02", "vo2MaxPreciseValue": 31.4, "vo2MaxValue": 31.0}},
        {"generic": {"calendarDate": "2026-11-05", "vo2MaxPreciseValue": 30.2}, "cycling": None},
    ]))
    ftp_row = {"from": "2025-04-24", "until": "2025-04-24", "series": "cycling", "value": 305.0}
    (d["ftp"] / "2025-04.json").write_text(json.dumps([ftp_row]))
    (d["ftp"] / "2025-05.json").write_text(json.dumps([ftp_row]))  # same setting reported twice
    (d["training_status"] / "2026-11.json").write_text(json.dumps({"reportData": {"123": [
        {"calendarDate": "2026-11-02", "trainingStatus": 7, "trainingStatusFeedbackPhrase": "PRODUCTIVE_3",
         "fitnessTrend": 1, "primaryTrainingDevice": True,
         "acuteTrainingLoadDTO": {"dailyTrainingLoadAcute": 300, "dailyTrainingLoadChronic": 250,
                                  "minTrainingLoadChronic": 200, "maxTrainingLoadChronic": 375,
                                  "dailyAcuteChronicWorkloadRatio": 1.2, "acwrStatus": "OPTIMAL"}},
        {"calendarDate": "2026-11-02", "trainingStatus": 0, "primaryTrainingDevice": False},
    ]}}))
    with gzip.open(d["details"] / "1.json.gz", "wt") as f:
        json.dump(details(1), f)
    (d["body"] / "weight.csv").write_text("date,weight_kg\n2026-11-01,78.0\n")
    (d["prs"] / "2026-11-27.json").write_text(json.dumps([
        {"typeId": 10, "value": 193.1, "prStartTimeLocalFormatted": "2026-11-02T18:00:00.0", "activityId": 1, "activityName": "a1"},
        {"typeId": 3, "value": 2490.9, "prStartTimeLocalFormatted": "2021-07-27T06:56:42.0"},
    ]))
    (d["stronglifts"] / "export.csv").write_text(
        "Date,Exercise,Weight (kg),Set 1,Set 2,Set 3\n2026-11-01,Squat,60,5,5,5\n2026-11-03,Squat,62.5,5,5,4\n")
    return d


@pytest.fixture
def fixture_db(tmp_path, raw_tree, monkeypatch) -> Path:
    db = tmp_path / "t.duckdb"
    with training_lab.db.connect(db) as con:
        build_daily_steps(con, raw_tree["steps"])
        build_activities(con, raw_tree["activities"])
        build_power_curve(con, raw_tree["activities"])
        build_zones(con, raw_tree["activities"])
        build_vo2max(con, raw_tree["vo2max"])
        build_ftp(con, raw_tree["ftp"])
        build_training_status(con, raw_tree["training_status"])
        build_ride_samples(con, raw_tree["details"])
        build_stronglifts(con, raw_tree["stronglifts"])
        build_body_weight(con, raw_tree["body"] / "none", raw_tree["body"] / "weight.csv")
        build_personal_records(con, raw_tree["prs"])
        build_wellness(con, *write_wellness(raw_tree["body"].parent))
        build_sleep(con, write_sleep(raw_tree["body"].parent))
    monkeypatch.setattr(training_lab.db, "DB_PATH", db)
    events_csv = tmp_path / "events.csv"
    events_csv.write_text("date,end_date,type,note\n2026-10-29,2026-10-31,illness,cold\n2026-11-04,,race,club race\n")
    monkeypatch.setattr(training_lab.stats.events, "EVENTS_CSV", events_csv)
    monkeypatch.setattr(training_lab.refresh, "LOG", tmp_path / "refresh_log.jsonl")
    return db


def write_wellness(base: Path) -> tuple[Path, Path, Path, Path]:
    """30 well-worn days with a two-day RHR spike at the end, in Garmin's shapes."""
    dirs = [base / "wellness" / k for k in ("rhr", "stress", "bb", "im")]
    for d in dirs:
        d.mkdir(parents=True)
    days = [f"2026-10-{i:02d}" for i in range(1, 31)]
    vals = [55 + (i % 3) - 1 for i in range(28)] + [63, 64]
    (dirs[0] / "2026-10.json").write_text(json.dumps([{"allMetrics": {"metricsMap": {
        "WELLNESS_RESTING_HEART_RATE": [{"calendarDate": d, "value": v} for d, v in zip(days, vals)]}}}]))
    (dirs[1] / "2026-10.json").write_text(json.dumps(
        [{"calendarDate": d, "values": {"overallStressLevel": 30, "restStressDuration": 36000}} for d in days]))
    (dirs[2] / "2026-10.json").write_text(json.dumps([{"date": days[0], "charged": 40, "drained": 30,
        "bodyBatteryValuesArray": [[1, 20], [2, 70]]}]))
    (dirs[3] / "2026-10.json").write_text(json.dumps(
        [{"calendarDate": d, "moderateValue": 20, "vigorousValue": 5} for d in days]))
    return tuple(dirs)


def write_sleep(base: Path) -> Path:
    d = base / "wellness" / "sleep"
    d.mkdir(parents=True)
    nights = [{"calendarDate": f"2026-10-{i:02d}", "values": {
        "totalSleepTimeInSeconds": 25200, "deepTime": 4000, "lightTime": 14000, "remTime": 7200, "awakeTime": 600,
        "sleepScore": 78, "restingHeartRate": 52, "avgOvernightHrv": 60 - (8 if i == 30 else 0),
        "respiration": 15.0, "spO2": 94.0, "localSleepStartTimeInMillis": 1790000000000}} for i in range(1, 31)]
    (d / "2026-10.json").write_text(json.dumps(nights))
    return d
