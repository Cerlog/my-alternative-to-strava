"""Fetch Garmin activity summaries (all types) into data/raw/garmin/activities/YYYY-MM.json.

Raw keeps every activity type; filtering to cycling/walking happens in transform,
so a new sport later needs no refetch.
"""

from datetime import date
from pathlib import Path
from typing import Any, Protocol

from training_lab.config import RAW_DIR
from training_lab.ingest.monthly import ingest_monthly

ACTIVITIES_DIR = RAW_DIR / "garmin" / "activities"


class ActivitiesClient(Protocol):
    def get_activities_by_date(
        self, startdate: str, enddate: str | None = None, activitytype: str | None = None,
        sortorder: str | None = None,
    ) -> list[dict[str, Any]]: ...


def ingest_activities(
    client: ActivitiesClient, first: date, today: date | None = None,
    activities_dir: Path = ACTIVITIES_DIR,
) -> list[Path]:
    def fetch(start: str, end: str) -> list[dict[str, Any]]:
        return client.get_activities_by_date(start, end, sortorder="asc")

    return ingest_monthly(fetch, first, activities_dir, today)
