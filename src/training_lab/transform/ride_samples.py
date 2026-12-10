"""Rebuild ride_samples from data/raw/garmin/activity_details/*.json.gz.

One row per recorded sample (≈1 s). Garmin sends each sample as a list of
numbers whose meaning is given per file by `metricDescriptors`, so the
column order is looked up per file instead of assumed.

Heart rate 0 means "no HR signal" and becomes NULL; power and cadence 0 are
real (coasting) and are kept. GPS coordinates stay in raw only.
"""

import gzip
import json
from pathlib import Path

import duckdb
import pandas as pd

from training_lab.db import scalar
from training_lab.ingest.ride_details import DETAILS_DIR

# output column -> Garmin metric key
METRICS = {
    "power_w": "directPower",
    "hr": "directHeartRate",
    "cadence": "directBikeCadence",
    "speed_mps": "directSpeed",
    "elevation_m": "directElevation",
    "distance_m": "sumDistance",
    "moving_s": "sumMovingDuration",
}

SCHEMA = """
CREATE OR REPLACE TABLE ride_samples (
    activity_id BIGINT,
    t_s         DOUBLE,     -- seconds since the first sample (wall clock)
    power_w     DOUBLE,
    hr          DOUBLE,
    cadence     DOUBLE,
    speed_mps   DOUBLE,
    elevation_m DOUBLE,
    distance_m  DOUBLE,
    moving_s    DOUBLE
)
"""


def parse_details(doc: dict) -> pd.DataFrame:
    """Turn one activity-details document into a samples DataFrame."""
    index = {m["key"]: m["metricsIndex"] for m in doc.get("metricDescriptors") or []}
    samples = [s["metrics"] for s in doc.get("activityDetailMetrics") or []]
    ts_i = index.get("directTimestamp")
    if not samples or ts_i is None:
        return pd.DataFrame(columns=["activity_id", "t_s", *METRICS])
    raw = pd.DataFrame(samples)
    out = pd.DataFrame({"activity_id": doc["activityId"]}, index=raw.index)
    ts = pd.to_numeric(raw[ts_i], errors="coerce")
    out["t_s"] = (ts - ts.min()) / 1000
    for col, key in METRICS.items():
        out[col] = pd.to_numeric(raw[index[key]], errors="coerce") if key in index else None
    out.loc[out["hr"] == 0, "hr"] = None
    return out.dropna(subset=["t_s"]).sort_values("t_s")


def build_ride_samples(con: duckdb.DuckDBPyConnection, details_dir: Path = DETAILS_DIR) -> int:
    con.execute(SCHEMA)
    for f in sorted(details_dir.glob("*.json.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            df = parse_details(json.load(fh))  # noqa: F841 (read by DuckDB below)
        if not df.empty:
            con.execute("INSERT INTO ride_samples SELECT activity_id, t_s, " + ", ".join(METRICS) + " FROM df")
    con.execute("CREATE INDEX IF NOT EXISTS ride_samples_activity ON ride_samples (activity_id)")
    return scalar(con, "SELECT count(*) FROM ride_samples")
