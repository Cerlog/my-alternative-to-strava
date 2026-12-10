from datetime import date

import duckdb

from tests.conftest import details
from training_lab.ingest.metrics import ingest_ftp, ingest_training_status, ingest_vo2max
from training_lab.ingest.ride_details import ingest_details
from training_lab.transform.ride_samples import parse_details


def q(db, sql):
    with duckdb.connect(str(db), read_only=True) as con:
        return con.execute(sql).fetchall()


def test_power_curve_is_long_and_skips_missing(fixture_db):
    assert q(fixture_db, "SELECT duration_s, power_w FROM ride_power_curve ORDER BY 1") == [
        (1, 700.0), (60, 350.0), (1200, 210.0),
    ]


def test_zones_split_by_metric(fixture_db):
    assert q(fixture_db, "SELECT metric, zone, seconds FROM activity_zones ORDER BY 1, 2") == [
        ("hr", 2, 3000.0), ("hr", 3, 600.0), ("power", 1, 1800.0), ("power", 2, 1200.0),
    ]


def test_new_activity_columns(fixture_db):
    assert q(fixture_db, "SELECT aerobic_te FROM activities WHERE activity_id = 1") == [(3.1,)]


def test_vo2max_maps_generic_to_running(fixture_db):
    assert q(fixture_db, "SELECT day::VARCHAR, sport, vo2max FROM vo2max_daily ORDER BY 1") == [
        ("2026-11-02", "cycling", 31.4), ("2026-11-05", "running", 30.2),
    ]


def test_ftp_deduplicates_repeated_setting(fixture_db):
    assert q(fixture_db, "SELECT day::VARCHAR, ftp_w FROM ftp_history") == [("2025-04-24", 305.0)]


def test_training_status_keeps_primary_device(fixture_db):
    assert q(fixture_db, "SELECT status_phrase, acute_load, acwr_status FROM training_status_daily") == [
        ("PRODUCTIVE_3", 300.0, "OPTIMAL"),
    ]


def test_parse_details_by_descriptor_and_hr_zero_is_null():
    df = parse_details(details(7, n=5))
    assert list(df["t_s"]) == [0, 1, 2, 3, 4]
    assert df["power_w"].tolist() == [200.0] * 5
    assert df["hr"].isna().tolist() == [True, False, False, False, False]
    assert df["speed_mps"].isna().all()  # metric absent in this file


def test_ride_samples_table(fixture_db):
    assert q(fixture_db, "SELECT count(*), count(hr), max(t_s) FROM ride_samples") == [(120, 119, 119.0)]


class FakeClient:
    def __init__(self):
        self.calls = []

    def get_max_metrics_range(self, start, end):
        self.calls.append(("vo2", start, end))
        return []

    def get_functional_threshold_power_range(self, start, end, sport):
        self.calls.append(("ftp", start, end, sport))
        return []

    def get_weekly_training_status(self, start, end):
        self.calls.append(("status", start, end))
        return {"reportData": {}}

    def get_activity_details(self, aid, maxchart, maxpoly):
        self.calls.append(("details", aid, maxchart, maxpoly))
        return details(int(aid), n=3)


def test_metric_ingests_are_monthly(tmp_path):
    c = FakeClient()
    today = date(2026, 11, 5)
    for fn, sub in [(ingest_vo2max, "v"), (ingest_ftp, "f"), (ingest_training_status, "s")]:
        assert len(fn(c, date(2026, 10, 1), today, tmp_path / sub)) == 2
    assert ("ftp", "2026-11-01", "2026-11-05", "CYCLING") in c.calls


def test_details_fetched_once_at_full_resolution(tmp_path):
    c = FakeClient()
    assert len(ingest_details(c, [5, 6], tmp_path, pause_s=0)) == 2
    assert ingest_details(c, [5, 6], tmp_path, pause_s=0) == []  # immutable: never refetched
    assert c.calls[0] == ("details", "5", 100_000, 0)
