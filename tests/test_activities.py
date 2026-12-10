import json
from datetime import date

import duckdb
import pytest

from training_lab.ingest.activities import ingest_activities
from training_lab.transform.activities import build_activities


def act(aid, type_key, start="2026-11-01 08:00:00", **extra):
    return {"activityId": aid, "activityName": f"a{aid}", "startTimeLocal": start,
            "activityType": {"typeKey": type_key, "typeId": 1}, "distance": 1000.0,
            "duration": 600.0, "someNewGarminField": "ignored", **extra}


class FakeClient:
    def __init__(self):
        self.calls = []

    def get_activities_by_date(self, startdate, enddate=None, activitytype=None, sortorder=None):
        self.calls.append((startdate, enddate, sortorder))
        return [act(1, "virtual_ride", f"{startdate} 08:00:00")]


def test_ingest_activities_fetches_all_types_per_month(tmp_path):
    client = FakeClient()
    written = ingest_activities(client, date(2026, 10, 1), today=date(2026, 11, 5), activities_dir=tmp_path)
    assert [p.name for p in written] == ["2026-10.json", "2026-11.json"]
    assert client.calls[-1] == ("2026-11-01", "2026-11-05", "asc")


@pytest.mark.parametrize("type_key, sport, indoor", [
    ("virtual_ride", "cycling", True),
    ("indoor_cycling", "cycling", True),
    ("road_biking", "cycling", False),
    ("gravel_cycling", "cycling", False),
    ("treadmill_running", "running", True),
    ("trail_running", "running", False),
    ("walking", "walking", False),
    ("hiking", "walking", False),
    ("strength_training", "other", False),
])
def test_sport_mapping(tmp_path, type_key, sport, indoor):
    (tmp_path / "2026-11.json").write_text(json.dumps([act(1, type_key)]))
    con = duckdb.connect()
    build_activities(con, tmp_path)
    assert con.execute("SELECT sport, indoor FROM activities").fetchone() == (sport, indoor)


def test_build_activities_types_and_missing_fields(tmp_path):
    (tmp_path / "2026-10.json").write_text("[]")
    (tmp_path / "2026-11.json").write_text(json.dumps([
        act(1, "virtual_ride", "2026-11-02 18:30:00", avgPower=210.0, normPower=225.0),
        act(2, "running", "2026-11-03 07:00:00"),  # no power fields at all
    ]))
    con = duckdb.connect()
    assert build_activities(con, tmp_path) == 2
    row = con.execute(
        "SELECT day, start_local, avg_power_w, source_file FROM activities WHERE activity_id = 1"
    ).fetchone()
    assert str(row[0]) == "2026-11-02" and row[1].hour == 18
    assert row[2:] == (210.0, "2026-11.json")
    assert con.execute("SELECT avg_power_w FROM activities WHERE activity_id = 2").fetchone() == (None,)


def test_build_activities_rejects_duplicate_ids(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps([act(1, "running")]))
    (tmp_path / "b.json").write_text(json.dumps([act(1, "running")]))
    with pytest.raises(duckdb.ConstraintException):
        build_activities(duckdb.connect(), tmp_path)


def test_build_activities_empty_dir(tmp_path):
    assert build_activities(duckdb.connect(), tmp_path / "missing") == 0


def test_double_recording_keeps_one(fixture_db):
    """Zwift upload (id 1) + the watch's 'Indoor Cycling' copy of the same ride: keep one, with the route name."""
    import training_lab.db
    from training_lab.transform.activities import drop_duplicate_recordings

    with training_lab.db.connect(fixture_db) as con:
        con.execute("""INSERT INTO activities SELECT * REPLACE (99 AS activity_id, 'Indoor Cycling' AS name,
                       start_local - INTERVAL 1 MINUTE AS start_local, 3700.0 AS duration_s, 145.0 AS avg_hr)
                       FROM activities WHERE activity_id = 1""")
        # Starts 55 min into ride 2: overlaps only 5 min, so a separate session.
        con.execute("""INSERT INTO activities SELECT * REPLACE (98 AS activity_id,
                       start_local + INTERVAL 55 MINUTE AS start_local) FROM activities WHERE activity_id = 2""")
        # Ride 2 again, 34 min earlier: overlaps 26 of its 60 min (43%), like an app segment that ran on
        # beyond the watch recording (14 Jun 2025): counted as the same session.
        con.execute("""INSERT INTO activities SELECT * REPLACE (97 AS activity_id, 0.0 AS avg_hr,
                       start_local - INTERVAL 34 MINUTE AS start_local) FROM activities WHERE activity_id = 2""")
        assert drop_duplicate_recordings(con) == 2
        assert con.execute("SELECT kept_id FROM duplicate_activities WHERE dropped_id = 97").fetchone()[0] == 2
        ids = {r[0]: r[1] for r in con.execute("SELECT activity_id, name FROM activities").fetchall()}
        assert 1 not in ids and 97 not in ids and ids[99] == "a1" and {2, 98, 3} <= set(ids)  # both have HR: the longer wins
        for table in ["ride_power_curve", "activity_zones", "ride_samples"]:
            assert con.execute(f"SELECT count(*) FROM {table} WHERE activity_id = 1").fetchone()[0] == 0
        assert con.execute("SELECT activity_id FROM personal_records WHERE type_id = 10").fetchone()[0] == 99
        assert drop_duplicate_recordings(con) == 0  # idempotent
