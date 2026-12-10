"""Rebuild the daily_steps table from data/raw/garmin/steps/*.json.

Usage: uv run python -m training_lab.transform.steps
"""

from pathlib import Path

import duckdb

from training_lab.db import connect, scalar
from training_lab.ingest.steps import STEPS_DIR

SCHEMA = """
CREATE OR REPLACE TABLE daily_steps (
    day          DATE PRIMARY KEY,
    steps        INTEGER,
    distance_m   INTEGER,
    step_goal    INTEGER,
    source_file  VARCHAR NOT NULL
)
"""


def build_daily_steps(con: duckdb.DuckDBPyConnection, steps_dir: Path = STEPS_DIR) -> int:
    """Drop and recreate daily_steps from raw JSON; return the row count.

    The PRIMARY KEY makes a day that shows up in two files fail loudly
    instead of being silently double counted.
    """
    con.execute(SCHEMA)
    files = sorted(steps_dir.glob("*.json"))
    if files:
        con.execute(
            """
            INSERT INTO daily_steps
            SELECT
                calendarDate::DATE,
                totalSteps::INTEGER,
                totalDistance::INTEGER,
                stepGoal::INTEGER,
                parse_filename(filename)
            FROM read_json(
                ?,
                format = 'array',
                filename = true,
                columns = {
                    calendarDate: 'VARCHAR',
                    totalSteps: 'BIGINT',
                    totalDistance: 'BIGINT',
                    stepGoal: 'BIGINT'
                }
            )
            """,
            [[str(f) for f in files]],
        )
    return scalar(con, "SELECT count(*) FROM daily_steps")


if __name__ == "__main__":
    with connect() as con:
        print(f"daily_steps: {build_daily_steps(con)} rows")
