"""Fetch Garmin fitness metrics, one raw JSON file per month.

- vo2max/:          daily VO2max (cycling + generic/running) via get_max_metrics_range
- ftp/:             cycling FTP history via get_functional_threshold_power_range
- training_status/: Garmin's weekly training status + acute/chronic load

Training readiness and HRV are not fetched: the Fenix 6X does not record them
(the endpoints return empty).
"""

from datetime import date
from pathlib import Path
from typing import Any

from training_lab.config import RAW_DIR
from training_lab.ingest.monthly import ingest_monthly

VO2MAX_DIR = RAW_DIR / "garmin" / "vo2max"
FTP_DIR = RAW_DIR / "garmin" / "ftp"
TRAINING_STATUS_DIR = RAW_DIR / "garmin" / "training_status"


def ingest_vo2max(client: Any, first: date, today: date | None = None, out_dir: Path = VO2MAX_DIR) -> list[Path]:
    return ingest_monthly(client.get_max_metrics_range, first, out_dir, today)


def ingest_ftp(client: Any, first: date, today: date | None = None, out_dir: Path = FTP_DIR) -> list[Path]:
    def fetch(start: str, end: str) -> Any:
        return client.get_functional_threshold_power_range(start, end, sport="CYCLING")

    return ingest_monthly(fetch, first, out_dir, today)


def ingest_training_status(
    client: Any, first: date, today: date | None = None, out_dir: Path = TRAINING_STATUS_DIR
) -> list[Path]:
    return ingest_monthly(client.get_weekly_training_status, first, out_dir, today)


BODY_COMP_DIR = RAW_DIR / "garmin" / "body_composition"
PERSONAL_RECORDS_DIR = RAW_DIR / "garmin" / "personal_records"
# Weight you enter yourself (Garmin has none): date,weight_kg  e.g. 2026-11-27,78.4
MANUAL_WEIGHT_CSV = RAW_DIR / "manual" / "body_weight.csv"


def ingest_body_composition(
    client: Any, first: date, today: date | None = None, out_dir: Path = BODY_COMP_DIR
) -> list[Path]:
    return ingest_monthly(client.get_body_composition, first, out_dir, today)


def ingest_personal_records(client: Any, today: date | None = None, out_dir: Path = PERSONAL_RECORDS_DIR) -> list[Path]:
    """Garmin only serves the current records, so keep one dated snapshot per fetch day."""
    from training_lab.ingest.monthly import write_json_atomic

    path = out_dir / f"{(today or date.today()).isoformat()}.json"
    if path.exists():
        return []
    write_json_atomic(path, client.get_personal_record() or [])
    return [path]


def ensure_manual_weight_template(path: Path = MANUAL_WEIGHT_CSV) -> None:
    """Create an empty weight CSV (header only) so there's an obvious place to type into."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("date,weight_kg\n")
