"""Rebuild activity tables from data/raw/garmin/activities/*.json.

- activities:        one row per Garmin activity (all types)
- ride_power_curve:  best average power per duration per activity (long format)
- activity_zones:    seconds in each power / HR zone per activity (long format)

`sport` groups Garmin's many type keys into cycling / running / walking / other;
`indoor` flags trainer, Zwift and treadmill sessions.
"""

from pathlib import Path

import duckdb

from training_lab.db import scalar
from training_lab.ingest.activities import ACTIVITIES_DIR

SCHEMA = """
CREATE OR REPLACE TABLE activities (
    activity_id        BIGINT PRIMARY KEY,
    name               VARCHAR,
    start_local        TIMESTAMP,
    day                DATE,
    type_key           VARCHAR,
    sport              VARCHAR,     -- cycling | running | walking | other
    indoor             BOOLEAN,
    distance_m         DOUBLE,
    duration_s         DOUBLE,
    moving_s           DOUBLE,
    elevation_gain_m   DOUBLE,
    avg_speed_mps      DOUBLE,
    avg_hr             DOUBLE,
    max_hr             DOUBLE,
    avg_power_w        DOUBLE,
    max_power_w        DOUBLE,
    norm_power_w       DOUBLE,
    max_20min_power_w  DOUBLE,
    avg_bike_cadence   DOUBLE,
    max_bike_cadence   DOUBLE,
    calories           DOUBLE,
    training_load      DOUBLE,      -- Garmin's per-activity load (EPOC based)
    tss                DOUBLE,
    intensity_factor   DOUBLE,
    aerobic_te         DOUBLE,      -- Garmin training effect, 0-5
    anaerobic_te       DOUBLE,
    vo2max_activity    DOUBLE,      -- VO2max Garmin stamped on this activity (rare)
    run_cadence        DOUBLE,      -- steps per minute
    stride_length_cm   DOUBLE,
    ground_contact_ms  DOUBLE,
    vertical_osc_cm    DOUBLE,
    max_temp_c         DOUBLE,
    source_file        VARCHAR NOT NULL
)
"""

# Garmin type keys -> sport. Patterns cover variants (road_biking, gravel_cycling,
# trail_running, casual_walking, ...). Order matters: first match wins.
SPORT_CASE = """
CASE
    WHEN t LIKE '%cycl%' OR t LIKE '%biking%' OR t LIKE '%ride%' OR t = 'bmx' THEN 'cycling'
    WHEN t LIKE '%run%' THEN 'running'
    WHEN t LIKE '%walk%' OR t = 'hiking' THEN 'walking'
    ELSE 'other'
END
"""
INDOOR_CASE = "(t IN ('virtual_ride', 'indoor_cycling', 'treadmill_running', 'indoor_running', 'virtual_run', 'indoor_walking'))"

COLUMNS = {
    "activityId": "BIGINT",
    "activityName": "VARCHAR",
    "startTimeLocal": "VARCHAR",
    "activityType": "STRUCT(typeKey VARCHAR)",
    "distance": "DOUBLE",
    "duration": "DOUBLE",
    "movingDuration": "DOUBLE",
    "elevationGain": "DOUBLE",
    "averageSpeed": "DOUBLE",
    "averageHR": "DOUBLE",
    "maxHR": "DOUBLE",
    "avgPower": "DOUBLE",
    "maxPower": "DOUBLE",
    "normPower": "DOUBLE",
    "max20MinPower": "DOUBLE",
    "averageBikingCadenceInRevPerMinute": "DOUBLE",
    "maxBikingCadenceInRevPerMinute": "DOUBLE",
    "calories": "DOUBLE",
    "activityTrainingLoad": "DOUBLE",
    "trainingStressScore": "DOUBLE",
    "intensityFactor": "DOUBLE",
    "aerobicTrainingEffect": "DOUBLE",
    "anaerobicTrainingEffect": "DOUBLE",
    "vO2MaxValue": "DOUBLE",
    "averageRunningCadenceInStepsPerMinute": "DOUBLE",
    "avgStrideLength": "DOUBLE",
    "avgGroundContactTime": "DOUBLE",
    "avgVerticalOscillation": "DOUBLE",
    "maxTemperature": "DOUBLE",
}

# Durations (seconds) Garmin reports as maxAvgPower_<n>.
POWER_CURVE_DURATIONS = [1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 1800, 3600, 7200]
POWER_ZONES = range(1, 8)
HR_ZONES = range(1, 6)


def _raw_files(activities_dir: Path) -> list[str]:
    return [str(f) for f in sorted(activities_dir.glob("*.json"))]


def _read_raw(columns: dict[str, str]) -> str:
    cols = ", ".join(f"{k}: '{v}'" for k, v in columns.items())
    return f"read_json(?, format = 'array', filename = true, columns = {{{cols}}})"


def build_activities(con: duckdb.DuckDBPyConnection, activities_dir: Path = ACTIVITIES_DIR) -> int:
    """Drop and recreate activities from raw JSON; return the row count."""
    con.execute(SCHEMA)
    files = _raw_files(activities_dir)
    if files:
        con.execute(
            f"""
            INSERT INTO activities
            WITH raw AS (
                SELECT *, activityType.typeKey AS t, parse_filename(filename) AS src
                FROM {_read_raw(COLUMNS)}
            )
            SELECT
                activityId, activityName,
                startTimeLocal::TIMESTAMP, startTimeLocal::TIMESTAMP::DATE,
                t, {SPORT_CASE}, {INDOOR_CASE},
                distance, duration, movingDuration, elevationGain, averageSpeed,
                averageHR, maxHR, avgPower, maxPower, normPower, max20MinPower,
                averageBikingCadenceInRevPerMinute, maxBikingCadenceInRevPerMinute, calories,
                activityTrainingLoad, trainingStressScore, intensityFactor,
                aerobicTrainingEffect, anaerobicTrainingEffect, vO2MaxValue,
                averageRunningCadenceInStepsPerMinute, avgStrideLength, avgGroundContactTime,
                avgVerticalOscillation, maxTemperature,
                src
            FROM raw
            """,
            [files],
        )
    return scalar(con, "SELECT count(*) FROM activities")


def build_power_curve(con: duckdb.DuckDBPyConnection, activities_dir: Path = ACTIVITIES_DIR) -> int:
    """ride_power_curve(activity_id, duration_s, power_w): one row per activity x duration."""
    con.execute(
        """
        CREATE OR REPLACE TABLE ride_power_curve (
            activity_id BIGINT, duration_s INTEGER, power_w DOUBLE,
            PRIMARY KEY (activity_id, duration_s)
        )
        """
    )
    files = _raw_files(activities_dir)
    if files:
        cols = {"activityId": "BIGINT"} | {f"maxAvgPower_{d}": "DOUBLE" for d in POWER_CURVE_DURATIONS}
        con.execute(
            f"""
            INSERT INTO ride_power_curve
            SELECT activityId, replace(k, 'maxAvgPower_', '')::INTEGER, v
            FROM (SELECT * EXCLUDE (filename) FROM {_read_raw(cols)})
            UNPIVOT (v FOR k IN (COLUMNS('maxAvgPower_.*')))
            WHERE v IS NOT NULL AND v > 0
            """,
            [files],
        )
    return scalar(con, "SELECT count(*) FROM ride_power_curve")


def build_zones(con: duckdb.DuckDBPyConnection, activities_dir: Path = ACTIVITIES_DIR) -> int:
    """activity_zones(activity_id, metric 'power'|'hr', zone, seconds)."""
    con.execute(
        """
        CREATE OR REPLACE TABLE activity_zones (
            activity_id BIGINT, metric VARCHAR, zone INTEGER, seconds DOUBLE,
            PRIMARY KEY (activity_id, metric, zone)
        )
        """
    )
    files = _raw_files(activities_dir)
    if files:
        cols = (
            {"activityId": "BIGINT"}
            | {f"powerTimeInZone_{z}": "DOUBLE" for z in POWER_ZONES}
            | {f"hrTimeInZone_{z}": "DOUBLE" for z in HR_ZONES}
        )
        con.execute(
            f"""
            INSERT INTO activity_zones
            SELECT activityId,
                   CASE WHEN k LIKE 'power%' THEN 'power' ELSE 'hr' END,
                   regexp_extract(k, '_(\\d+)$', 1)::INTEGER,
                   v
            FROM (SELECT * EXCLUDE (filename) FROM {_read_raw(cols)})
            UNPIVOT (v FOR k IN (COLUMNS('.*TimeInZone_.*')))
            WHERE v IS NOT NULL
            """,
            [files],
        )
    return scalar(con, "SELECT count(*) FROM activity_zones")


# --------------------------------------------------------------------------- double recordings

def drop_duplicate_recordings(con: duckdb.DuckDBPyConnection, min_overlap: float | None = None,
                              generic_names: list[str] | None = None) -> int:
    """Keep one activity per session that was recorded twice (e.g. Zwift upload + watch recording).

    Two same-sport activities are the same session when they overlap in time by at least `min_overlap`
    of the shorter one (0.4: an app segment that ran on after the watch stopped still counts, while
    back-to-back separate rides overlap far less). Kept: the one with heart rate, then the longer one (it covers the whole session),
    then the lower activity_id. A kept generic watch name ("Indoor Cycling") takes the dropped copy's
    route name. Dropped ids are removed from the per-activity tables and Garmin PRs point at the kept one.
    Run after every other builder. Records each pair in `duplicate_activities`; returns the number dropped.
    Defaults for `min_overlap` and `generic_names` (the names a watch gives a ride it records next to an
    app) come from Settings.
    """
    from training_lab import settings

    s = settings.load()
    min_overlap = s["duplicate_min_overlap"] if min_overlap is None else min_overlap
    generic_names = s["generic_activity_names"] if generic_names is None else generic_names
    con.execute("""
        CREATE OR REPLACE TABLE duplicate_activities AS
        WITH a AS (
            SELECT *, start_local + to_microseconds((duration_s * 1e6)::BIGINT) AS end_local,
                   ((avg_hr > 0)::INT * 1e9 + duration_s) AS score  -- HR first, then duration
            FROM activities
        ),
        pairs AS (
            SELECT x.activity_id AS dropped_id, y.activity_id AS kept_id, x.name AS dropped_name,
                   epoch(least(x.end_local, y.end_local) - greatest(x.start_local, y.start_local)) AS overlap_s,
                   least(x.duration_s, y.duration_s) AS shorter_s
            FROM a x JOIN a y ON x.sport = y.sport AND x.activity_id <> y.activity_id
             AND (x.score < y.score OR (x.score = y.score AND x.activity_id > y.activity_id))
        )
        -- if one copy overlaps several better ones, keep only its best match
        SELECT dropped_id, kept_id, dropped_name, overlap_s FROM pairs
        WHERE shorter_s > 0 AND overlap_s >= ? * shorter_s
        QUALIFY row_number() OVER (PARTITION BY dropped_id ORDER BY overlap_s DESC) = 1
    """, [min_overlap])
    # A dropped copy that was itself the "kept" side of another pair hands that pair on to its own keeper.
    con.execute("""
        UPDATE duplicate_activities d SET kept_id = k.kept_id
        FROM duplicate_activities k WHERE d.kept_id = k.dropped_id
    """)
    con.execute("""
        UPDATE activities a SET name = n.dropped_name
        FROM (SELECT kept_id, arg_max(dropped_name, overlap_s) AS dropped_name
              FROM duplicate_activities WHERE NOT list_contains(?, dropped_name) GROUP BY kept_id) n
        WHERE a.activity_id = n.kept_id AND list_contains(?, a.name)
    """, [list(generic_names), list(generic_names)])
    con.execute("""
        UPDATE personal_records p SET activity_id = d.kept_id
        FROM duplicate_activities d WHERE p.activity_id = d.dropped_id
    """)
    for table in ["ride_power_curve", "activity_zones", "ride_samples", "activities"]:
        con.execute(f"DELETE FROM {table} WHERE activity_id IN (SELECT dropped_id FROM duplicate_activities)")
    return scalar(con, "SELECT count(*) FROM duplicate_activities")
