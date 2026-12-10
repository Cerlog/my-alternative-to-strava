import json
from datetime import date

import duckdb
import pytest

from training_lab.ingest.monthly import iter_months
from training_lab.ingest.steps import ingest_steps
from training_lab.transform.steps import build_daily_steps


class FakeClient:
    def __init__(self):
        self.calls = []

    def get_daily_steps(self, start, end):
        self.calls.append((start, end))
        return [{"calendarDate": start, "totalSteps": 1000, "totalDistance": 800, "stepGoal": 7500}]


def test_iter_months_clips_to_today():
    months = list(iter_months(date(2025, 11, 15), date(2026, 1, 10)))
    assert months == [
        (date(2025, 11, 1), date(2025, 11, 30)),
        (date(2025, 12, 1), date(2025, 12, 31)),
        (date(2026, 1, 1), date(2026, 1, 10)),
    ]


def test_ingest_writes_one_file_per_month_into_empty_dir(tmp_path):
    client = FakeClient()
    written = ingest_steps(client, date(2025, 12, 1), today=date(2026, 1, 10), steps_dir=tmp_path)
    assert [p.name for p in written] == ["2025-12.json", "2026-01.json"]
    assert client.calls[-1] == ("2026-01-01", "2026-01-10")


def test_ingest_skips_final_months_but_refetches_recent(tmp_path):
    for name in ["2025-10.json", "2025-11.json", "2025-12.json"]:
        (tmp_path / name).write_text("[]")
    client = FakeClient()
    written = ingest_steps(client, date(2025, 10, 1), today=date(2025, 12, 2), steps_dir=tmp_path)
    # Oct is final; Nov ended 2 days ago (late-sync window); Dec is current.
    assert [p.name for p in written] == ["2025-11.json", "2025-12.json"]
    assert (tmp_path / "2025-10.json").read_text() == "[]"


def _write(path, rows):
    path.write_text(json.dumps(rows))


def test_build_daily_steps(tmp_path):
    _write(tmp_path / "2025-11.json", [
        {"calendarDate": "2025-11-01", "totalSteps": 9000, "totalDistance": 7000, "stepGoal": 8000},
        {"calendarDate": "2025-11-02", "totalSteps": None, "totalDistance": None, "stepGoal": 8000},
    ])
    _write(tmp_path / "2025-12.json", [
        {"calendarDate": "2025-12-01", "totalSteps": 5000, "totalDistance": 4000, "stepGoal": 8000},
    ])
    con = duckdb.connect()
    assert build_daily_steps(con, tmp_path) == 3
    assert con.execute(
        "SELECT steps, source_file FROM daily_steps WHERE day = '2025-12-01'"
    ).fetchone() == (5000, "2025-12.json")


def test_build_daily_steps_rejects_duplicate_days(tmp_path):
    row = {"calendarDate": "2025-11-01", "totalSteps": 1, "totalDistance": 1, "stepGoal": 1}
    _write(tmp_path / "a.json", [row])
    _write(tmp_path / "b.json", [row])
    with pytest.raises(duckdb.ConstraintException):
        build_daily_steps(duckdb.connect(), tmp_path)


def test_build_daily_steps_empty_dir(tmp_path):
    assert build_daily_steps(duckdb.connect(), tmp_path) == 0
