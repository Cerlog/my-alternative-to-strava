"""Rebuild body_weight and personal_records.

- body_weight(day, weight_kg, source):  Garmin body composition (grams) plus your
  manual CSV data/raw/manual/body_weight.csv (date,weight_kg). Manual wins on the
  same day, since it's what you deliberately entered.
- personal_records: Garmin's records from the latest dated snapshot.
"""

import csv
import json
from pathlib import Path

import duckdb

from training_lab.db import scalar
from training_lab.ingest.metrics import BODY_COMP_DIR, MANUAL_WEIGHT_CSV, PERSONAL_RECORDS_DIR

# Garmin prTypeLabelKey is empty in this API, so map type ids ourselves.
# (label, unit) — unit drives display: s = duration, m / km = distance, W, steps, days.
PR_TYPES = {
    1: ("Run: fastest 1 km", "s"),
    2: ("Run: fastest mile", "s"),
    3: ("Run: fastest 5 km", "s"),
    4: ("Run: fastest 10 km", "s"),
    5: ("Run: fastest half marathon", "s"),
    6: ("Run: fastest marathon", "s"),
    7: ("Run: longest", "km"),
    8: ("Ride: longest", "km"),
    9: ("Ride: most ascent", "m"),
    10: ("Ride: best 20-min power", "W"),
    11: ("Ride: fastest 40 km", "s"),
    12: ("Steps: most in a day", "steps"),
    13: ("Steps: most in a week", "steps"),
    14: ("Steps: most in a month", "steps"),
    15: ("Steps: longest goal streak", "days"),
}


def build_body_weight(
    con: duckdb.DuckDBPyConnection, garmin_dir: Path = BODY_COMP_DIR, manual_csv: Path = MANUAL_WEIGHT_CSV
) -> int:
    con.execute(
        "CREATE OR REPLACE TABLE body_weight (day DATE PRIMARY KEY, weight_kg DOUBLE, source VARCHAR)"
    )
    rows: dict[str, tuple] = {}
    for f in sorted(garmin_dir.glob("*.json")):
        for e in (json.loads(f.read_text()) or {}).get("dateWeightList") or []:
            if e.get("weight") and e.get("calendarDate"):
                rows[e["calendarDate"]] = (e["calendarDate"], e["weight"] / 1000, "garmin")
    if manual_csv.exists():
        with manual_csv.open(newline="") as fh:
            for r in csv.DictReader(fh):
                if (r.get("date") or "").strip() and (r.get("weight_kg") or "").strip():
                    rows[r["date"].strip()] = (r["date"].strip(), float(r["weight_kg"]), "manual")
    if rows:
        con.executemany("INSERT INTO body_weight VALUES (?, ?, ?)", list(rows.values()))
    return scalar(con, "SELECT count(*) FROM body_weight")


def build_personal_records(con: duckdb.DuckDBPyConnection, pr_dir: Path = PERSONAL_RECORDS_DIR) -> int:
    con.execute(
        """
        CREATE OR REPLACE TABLE personal_records (
            type_id INTEGER PRIMARY KEY, label VARCHAR, unit VARCHAR, value DOUBLE,
            achieved_on DATE, activity_id BIGINT, activity_name VARCHAR, snapshot VARCHAR
        )
        """
    )
    snapshots = sorted(pr_dir.glob("*.json"))
    if snapshots:
        latest = snapshots[-1]
        rows = []
        for p in json.loads(latest.read_text()) or []:
            label, unit = PR_TYPES.get(p["typeId"], (f"Garmin record type {p['typeId']}", ""))
            when = (p.get("prStartTimeLocalFormatted") or p.get("prStartTimeGmtFormatted") or "")[:10] or None
            rows.append((p["typeId"], label, unit, p.get("value"), when, p.get("activityId"),
                         p.get("activityName"), latest.name))
        if rows:
            con.executemany("INSERT INTO personal_records VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return scalar(con, "SELECT count(*) FROM personal_records")
