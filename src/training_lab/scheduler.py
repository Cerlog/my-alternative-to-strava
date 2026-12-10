"""Daily Garmin sync for setups without systemd (the Docker image runs this next to the dashboard).

    uv run python -m training_lab.scheduler            # sync every day at SYNC_HOUR (default 6, local time)

Skips quietly while Garmin isn't connected yet (connect on the Settings page) and in demo mode.
"""

import os
import time
from datetime import datetime, timedelta


def next_run(now: datetime, hour: int) -> datetime:
    at = now.replace(hour=hour, minute=0, second=0, microsecond=0)
    return at if at > now else at + timedelta(days=1)


def main() -> None:
    from training_lab import refresh
    from training_lab.ingest.garmin_auth import is_connected

    if os.getenv("TRAINING_LAB_DEMO") == "1":
        return
    hour = int(os.getenv("SYNC_HOUR", "6"))
    while True:
        wake = next_run(datetime.now(), hour)
        print(f"scheduler: next sync {wake:%Y-%m-%d %H:%M}", flush=True)
        time.sleep(max((wake - datetime.now()).total_seconds(), 1))
        if not is_connected():
            print("scheduler: Garmin not connected yet, skipping", flush=True)
            continue
        try:
            refresh.run(details=True, notify=False)
        except Exception as e:  # noqa: BLE001 - keep the loop alive; the error is in the refresh log
            print(f"scheduler: sync failed: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
