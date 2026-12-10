"""Fetch all Garmin raw data into data/raw/garmin/.

Usage: uv run python -m training_lab.ingest --start 2024-01 [--no-details]
"""

import argparse
from datetime import date

from training_lab.ingest.activities import ingest_activities
from training_lab.ingest.garmin_auth import get_client
from training_lab.ingest.metrics import (
    ensure_manual_weight_template,
    ingest_body_composition,
    ingest_ftp,
    ingest_personal_records,
    ingest_training_status,
    ingest_vo2max,
)
from training_lab.ingest.ride_details import ingest_details
from training_lab.ingest.steps import ingest_steps
from training_lab.ingest.wellness import ingest_wellness


def main() -> None:
    p = argparse.ArgumentParser(description="Fetch Garmin data into data/raw/")
    p.add_argument("--start", required=True, help="first month, YYYY-MM")
    p.add_argument("--no-details", action="store_true", help="skip per-second activity samples")
    args = p.parse_args()
    first = date.fromisoformat(f"{args.start}-01")

    client = get_client()
    monthly = [
        ("steps", ingest_steps),
        ("activities", ingest_activities),
        ("vo2max", ingest_vo2max),
        ("ftp", ingest_ftp),
        ("training_status", ingest_training_status),
        ("body_composition", ingest_body_composition),
    ]
    for name, ingest in monthly:
        print(f"{name}: wrote {len(ingest(client, first))} month file(s)", flush=True)
    for name, n in ingest_wellness(client, first).items():
        print(f"{name}: wrote {n} month file(s)", flush=True)
    print(f"personal_records: wrote {len(ingest_personal_records(client))} snapshot(s)")
    ensure_manual_weight_template()
    if not args.no_details:
        print("activity_details: fetching new activities (≈0.5 s each)...", flush=True)
        print(f"activity_details: wrote {len(ingest_details(client))} file(s)")


if __name__ == "__main__":
    main()
