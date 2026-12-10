"""Rebuild fitness-metric tables from data/raw/garmin/{vo2max,ftp,training_status}/.

- vo2max_daily(day, sport, vo2max):  sport 'cycling' or 'running' (Garmin's "generic")
- ftp_history(day, ftp_w):            cycling FTP changes (manual or auto-detected)
- training_status_daily(...):        Garmin's own daily status and acute/chronic load
"""

import json
from pathlib import Path

import duckdb
import pandas as pd

from training_lab.db import scalar
from training_lab.ingest.metrics import FTP_DIR, TRAINING_STATUS_DIR, VO2MAX_DIR


def _load_json(files: list[Path]) -> list[tuple[str, object]]:
    return [(f.name, json.loads(f.read_text())) for f in files]


def build_vo2max(con: duckdb.DuckDBPyConnection, raw_dir: Path = VO2MAX_DIR) -> int:
    con.execute(
        """
        CREATE OR REPLACE TABLE vo2max_daily (
            day DATE, sport VARCHAR, vo2max DOUBLE, source_file VARCHAR NOT NULL,
            PRIMARY KEY (day, sport)
        )
        """
    )
    rows = []
    for name, entries in _load_json(sorted(raw_dir.glob("*.json"))):
        for e in entries or []:
            for key, sport in (("cycling", "cycling"), ("generic", "running")):
                m = e.get(key)
                if m and m.get("calendarDate"):
                    value = m.get("vo2MaxPreciseValue") or m.get("vo2MaxValue")
                    if value:
                        rows.append((m["calendarDate"], sport, value, name))
    if rows:
        con.executemany("INSERT INTO vo2max_daily VALUES (?, ?, ?, ?)", rows)
    return scalar(con, "SELECT count(*) FROM vo2max_daily")


def build_ftp(con: duckdb.DuckDBPyConnection, raw_dir: Path = FTP_DIR) -> int:
    con.execute(
        "CREATE OR REPLACE TABLE ftp_history (day DATE PRIMARY KEY, ftp_w DOUBLE, source_file VARCHAR NOT NULL)"
    )
    rows = {}
    for name, entries in _load_json(sorted(raw_dir.glob("*.json"))):
        for e in entries or []:
            if e.get("value") and e.get("from"):
                # The same FTP setting can be reported in neighbouring months; keep one.
                rows.setdefault(e["from"], (e["from"], e["value"], name))
    if rows:
        con.executemany("INSERT INTO ftp_history VALUES (?, ?, ?)", list(rows.values()))
    return scalar(con, "SELECT count(*) FROM ftp_history")


def build_training_status(con: duckdb.DuckDBPyConnection, raw_dir: Path = TRAINING_STATUS_DIR) -> int:
    con.execute(
        """
        CREATE OR REPLACE TABLE training_status_daily (
            day DATE PRIMARY KEY,
            status_code INTEGER,
            status_phrase VARCHAR,       -- e.g. PRODUCTIVE_1, MAINTAINING_2, NO_STATUS_2
            fitness_trend INTEGER,
            acute_load DOUBLE,           -- Garmin's 7-day load
            chronic_load DOUBLE,         -- Garmin's 28-day load
            chronic_load_min DOUBLE,     -- optimal range for acute load
            chronic_load_max DOUBLE,
            acwr DOUBLE,                 -- acute:chronic workload ratio
            acwr_status VARCHAR,         -- LOW | OPTIMAL | HIGH | VERY_HIGH
            source_file VARCHAR NOT NULL
        )
        """
    )
    rows = {}
    for name, doc in _load_json(sorted(raw_dir.glob("*.json"))):
        for device_rows in (doc or {}).get("reportData", {}).values():
            for r in device_rows:
                if not r.get("primaryTrainingDevice", True):
                    continue
                a = r.get("acuteTrainingLoadDTO") or {}
                rows[r["calendarDate"]] = {
                    "day": r["calendarDate"],
                    "status_code": r.get("trainingStatus"),
                    "status_phrase": r.get("trainingStatusFeedbackPhrase"),
                    "fitness_trend": r.get("fitnessTrend"),
                    "acute_load": a.get("dailyTrainingLoadAcute"),
                    "chronic_load": a.get("dailyTrainingLoadChronic"),
                    "chronic_load_min": a.get("minTrainingLoadChronic"),
                    "chronic_load_max": a.get("maxTrainingLoadChronic"),
                    "acwr": a.get("dailyAcuteChronicWorkloadRatio"),
                    "acwr_status": a.get("acwrStatus"),
                    "source_file": name,
                }
    if rows:
        df = pd.DataFrame(list(rows.values()))  # noqa: F841 (read by DuckDB below)
        con.execute("INSERT INTO training_status_daily SELECT day::DATE, * EXCLUDE (day) FROM df")
    return scalar(con, "SELECT count(*) FROM training_status_daily")
