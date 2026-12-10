"""Rebuild every table in data/training.duckdb from data/raw/.

Usage: uv run python -m training_lab.transform
"""

from training_lab.db import connect
from training_lab.transform.activities import (build_activities, build_power_curve, build_zones,
                                               drop_duplicate_recordings)
from training_lab.transform.body import build_body_weight, build_personal_records
from training_lab.transform.fitness import build_ftp, build_training_status, build_vo2max
from training_lab.transform.ride_samples import build_ride_samples
from training_lab.transform.steps import build_daily_steps
from training_lab.transform.stronglifts import build_stronglifts
from training_lab.transform.wellness import build_sleep, build_wellness

BUILDERS = [
    ("daily_steps", build_daily_steps),
    ("activities", build_activities),
    ("ride_power_curve", build_power_curve),
    ("activity_zones", build_zones),
    ("vo2max_daily", build_vo2max),
    ("ftp_history", build_ftp),
    ("training_status_daily", build_training_status),
    ("ride_samples", build_ride_samples),
    ("wellness_daily", build_wellness),
    ("sleep_daily", build_sleep),
    ("body_weight", build_body_weight),
    ("personal_records", build_personal_records),
    ("stronglifts_raw", build_stronglifts),
    # last: needs activities and every per-activity table above
    ("duplicate_activities", drop_duplicate_recordings),
]


def main() -> None:
    with connect() as con:
        for table, build in BUILDERS:
            print(f"{table}: {build(con):,} rows", flush=True)


if __name__ == "__main__":
    main()
