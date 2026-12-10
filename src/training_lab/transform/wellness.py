"""Rebuild wellness_daily and sleep_daily from data/raw/garmin/wellness/*/.

One row per calendar day that any wellness source reported:
resting_hr, stress (average level and minutes per band), Body Battery
(charged, drained, highest, lowest level) and intensity minutes.
"""

import json
from pathlib import Path

import duckdb
import pandas as pd

from training_lab.db import scalar
from training_lab.ingest.wellness import BODY_BATTERY_DIR, INTENSITY_DIR, RHR_DIR, SLEEP_DIR, STRESS_DIR

COLUMNS = ["day", "resting_hr", "stress_avg", "stress_high_min", "stress_medium_min", "stress_low_min",
           "stress_rest_min", "worn_min", "bb_charged", "bb_drained", "bb_max", "bb_min", "im_moderate", "im_vigorous"]


def _entries(raw_dir: Path) -> list:
    out = []
    for f in sorted(raw_dir.glob("*.json")):
        data = json.loads(f.read_text()) or []
        out.extend(data if isinstance(data, list) else [data])
    return out


def _minutes(seconds):
    return None if seconds is None else seconds / 60


def parse_wellness(rhr_dir: Path, stress_dir: Path, bb_dir: Path, im_dir: Path) -> pd.DataFrame:
    rows: dict[str, dict] = {}

    def row(day: str) -> dict:
        return rows.setdefault(day, {"day": day})

    for chunk in _entries(rhr_dir):
        for e in ((chunk.get("allMetrics") or {}).get("metricsMap") or {}).get("WELLNESS_RESTING_HEART_RATE", []):
            if e.get("value"):
                row(e["calendarDate"])["resting_hr"] = e["value"]
    for e in _entries(stress_dir):
        v = e.get("values") or {}
        level = v.get("overallStressLevel")
        if level is not None and level >= 0:  # negative = "not enough data"
            r = row(e["calendarDate"])
            r.update(stress_avg=level, stress_high_min=_minutes(v.get("highStressDuration")),
                     stress_medium_min=_minutes(v.get("mediumStressDuration")),
                     stress_low_min=_minutes(v.get("lowStressDuration")),
                     stress_rest_min=_minutes(v.get("restStressDuration")))
    for e in _entries(bb_dir):
        idx = {d["bodyBatteryValueDescriptorKey"]: d["bodyBatteryValueDescriptorIndex"]
               for d in e.get("bodyBatteryValueDescriptorDTOList") or []}
        li = idx.get("bodyBatteryLevel", 1)
        levels = [p[li] for p in e.get("bodyBatteryValuesArray") or [] if len(p) > li and p[li] is not None]
        if levels or e.get("charged") is not None:
            r = row(e["date"])
            r.update(bb_charged=e.get("charged"), bb_drained=e.get("drained"),
                     bb_max=max(levels) if levels else None, bb_min=min(levels) if levels else None)
    for e in _entries(im_dir):
        if e.get("moderateValue") is not None or e.get("vigorousValue") is not None:
            row(e["calendarDate"]).update(im_moderate=e.get("moderateValue"), im_vigorous=e.get("vigorousValue"))

    df = pd.DataFrame(list(rows.values()), columns=COLUMNS)
    bands = ["stress_high_min", "stress_medium_min", "stress_low_min", "stress_rest_min"]
    df["worn_min"] = df[bands].sum(axis=1, min_count=1)
    df["day"] = pd.to_datetime(df["day"])
    return df.sort_values("day").reset_index(drop=True)


def build_wellness(
    con: duckdb.DuckDBPyConnection,
    rhr_dir: Path = RHR_DIR, stress_dir: Path = STRESS_DIR,
    bb_dir: Path = BODY_BATTERY_DIR, im_dir: Path = INTENSITY_DIR,
) -> int:
    con.execute(
        """
        CREATE OR REPLACE TABLE wellness_daily (
            day DATE PRIMARY KEY, resting_hr DOUBLE,
            stress_avg DOUBLE, stress_high_min DOUBLE, stress_medium_min DOUBLE,
            stress_low_min DOUBLE, stress_rest_min DOUBLE,
            worn_min DOUBLE,  -- minutes with a stress reading: proxy for watch wear time (excl. exercise)
            bb_charged DOUBLE, bb_drained DOUBLE, bb_max DOUBLE, bb_min DOUBLE,
            im_moderate DOUBLE, im_vigorous DOUBLE
        )
        """
    )
    df = parse_wellness(rhr_dir, stress_dir, bb_dir, im_dir)  # noqa: F841 (read by DuckDB below)
    if not df.empty:
        con.execute("INSERT INTO wellness_daily SELECT * FROM df")
    return scalar(con, "SELECT count(*) FROM wellness_daily")


SLEEP_SCHEMA = """
CREATE OR REPLACE TABLE sleep_daily (
    day           DATE PRIMARY KEY,   -- the morning you woke up (Garmin's calendarDate)
    sleep_start   TIMESTAMP,          -- local time
    sleep_end     TIMESTAMP,
    sleep_h       DOUBLE,             -- total sleep (excl. awake)
    deep_h        DOUBLE,
    light_h       DOUBLE,
    rem_h         DOUBLE,
    awake_h       DOUBLE,
    score         DOUBLE,             -- Garmin sleep score 0-100
    quality       VARCHAR,            -- EXCELLENT | GOOD | FAIR | POOR
    sleep_rhr     DOUBLE,             -- resting HR measured during sleep (the reliable one)
    hrv_ms        DOUBLE,             -- average overnight HRV (rMSSD, ms)
    respiration   DOUBLE,             -- breaths per minute
    spo2          DOUBLE,             -- average blood oxygen %
    bb_change     DOUBLE              -- Body Battery recharged overnight
)
"""


def parse_sleep(sleep_dir: Path) -> pd.DataFrame:
    rows = {}
    for e in _entries(sleep_dir):
        v = e.get("values") or {}
        total = v.get("totalSleepTimeInSeconds")
        if not total:
            continue
        ts = lambda k: pd.to_datetime(v[k], unit="ms") if v.get(k) else pd.NaT  # local millis, no tz
        h = lambda k: v[k] / 3600 if v.get(k) is not None else None
        rows[e["calendarDate"]] = {
            "day": pd.Timestamp(e["calendarDate"]), "sleep_start": ts("localSleepStartTimeInMillis"),
            "sleep_end": ts("localSleepEndTimeInMillis"), "sleep_h": total / 3600,
            "deep_h": h("deepTime"), "light_h": h("lightTime"), "rem_h": h("remTime"), "awake_h": h("awakeTime"),
            "score": v.get("sleepScore"), "quality": v.get("sleepScoreQuality"),
            "sleep_rhr": v.get("restingHeartRate"), "hrv_ms": v.get("avgOvernightHrv"),
            "respiration": v.get("respiration"), "spo2": v.get("spO2"), "bb_change": v.get("bodyBatteryChange"),
        }
    cols = ["day", "sleep_start", "sleep_end", "sleep_h", "deep_h", "light_h", "rem_h", "awake_h", "score",
            "quality", "sleep_rhr", "hrv_ms", "respiration", "spo2", "bb_change"]
    return pd.DataFrame(list(rows.values()), columns=cols).sort_values("day").reset_index(drop=True)


def build_sleep(con: duckdb.DuckDBPyConnection, sleep_dir: Path = SLEEP_DIR) -> int:
    con.execute(SLEEP_SCHEMA)
    df = parse_sleep(sleep_dir)  # noqa: F841 (read by DuckDB below)
    if not df.empty:
        con.execute("INSERT INTO sleep_daily SELECT * FROM df")
    return scalar(con, "SELECT count(*) FROM sleep_daily")
