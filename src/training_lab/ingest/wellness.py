"""Fetch daily wellness data (24/7 watch data), one raw JSON file per month.

- resting_hr/:         WELLNESS_RESTING_HEART_RATE per day
- stress/:             daily stress level and minutes per stress band
- body_battery/:       daily Body Battery charge/drain and the intraday curve
- intensity_minutes/:  daily moderate / vigorous intensity minutes
- sleep/:              per-night sleep stages, score, sleeping RHR, HRV, respiration, SpO2

These only exist for days the watch was worn; Garmin measures resting HR from
your calmest 30 minutes, which is during sleep only if you wear it at night.
"""

from datetime import date
from pathlib import Path
from typing import Any

from training_lab.config import RAW_DIR
from training_lab.ingest.monthly import chunked, ingest_monthly

WELLNESS_DIR = RAW_DIR / "garmin" / "wellness"
RHR_DIR = WELLNESS_DIR / "resting_hr"
STRESS_DIR = WELLNESS_DIR / "stress"
BODY_BATTERY_DIR = WELLNESS_DIR / "body_battery"
INTENSITY_DIR = WELLNESS_DIR / "intensity_minutes"
SLEEP_DIR = WELLNESS_DIR / "sleep"


def _rhr_range(client: Any):
    def fetch(start: str, end: str) -> Any:
        url = f"{client.garmin_connect_rhr_url}/{client.display_name}"
        return client.connectapi(url, params={"fromDate": start, "untilDate": end, "metricId": 60})
    return fetch


def _daily_stats(client: Any, metric: str):
    def fetch(start: str, end: str) -> Any:
        return client.connectapi(f"/usersummary-service/stats/{metric}/daily/{start}/{end}")
    return fetch


def _sleep_range(client: Any):
    def fetch(start: str, end: str) -> Any:
        r = client.connectapi(f"/sleep-service/stats/sleep/daily/{start}/{end}") or {}
        return r.get("individualStats") or []
    return fetch


def ingest_wellness(client: Any, first: date, today: date | None = None, base: Path = WELLNESS_DIR) -> dict[str, int]:
    """Fetch all four wellness series; return files written per series."""
    sources = {
        "resting_hr": chunked(_rhr_range(client)),
        "stress": chunked(_daily_stats(client, "stress")),
        "body_battery": chunked(client.get_body_battery, max_days=7),
        "intensity_minutes": chunked(_daily_stats(client, "im")),
        "sleep": chunked(_sleep_range(client)),
    }
    return {name: len(ingest_monthly(fetch, first, base / name, today)) for name, fetch in sources.items()}
