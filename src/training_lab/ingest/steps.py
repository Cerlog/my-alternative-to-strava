"""Fetch Garmin daily step totals into data/raw/garmin/steps/YYYY-MM.json."""

from datetime import date
from pathlib import Path
from typing import Any, Protocol

from training_lab.config import RAW_DIR
from training_lab.ingest.monthly import ingest_monthly

STEPS_DIR = RAW_DIR / "garmin" / "steps"


class StepsClient(Protocol):
    def get_daily_steps(self, start: str, end: str) -> list[dict[str, Any]]: ...


def ingest_steps(
    client: StepsClient, first: date, today: date | None = None, steps_dir: Path = STEPS_DIR
) -> list[Path]:
    return ingest_monthly(client.get_daily_steps, first, steps_dir, today)
