"""Things a new user meets: settings, the demo dataset, the Welcome page and connecting Garmin."""

from pathlib import Path

import duckdb
import pytest
from streamlit.testing.v1 import AppTest

import training_lab.db
import training_lab.refresh
import training_lab.stats.events
from training_lab import demo, settings

APP = str(Path(__file__).parents[1] / "src/training_lab/app/main.py")
PAGES = ["overview", "activities", "summaries", "workout", "cycling", "running", "strength", "walking", "health",
         "journal", "statistics", "year_review", "settings", "data_coverage"]


@pytest.fixture(autouse=True)
def fresh_cache():
    import streamlit as st
    st.cache_data.clear()


def test_settings_defaults_and_roundtrip(tmp_path):
    p = tmp_path / "s.json"
    assert settings.load(p) == settings.DEFAULTS
    settings.save({"display_name": "Ana", "unknown_key": 1, "duplicate_min_overlap": 0.6}, p)
    s = settings.load(p)
    assert s["display_name"] == "Ana" and s["duplicate_min_overlap"] == 0.6 and "unknown_key" not in s
    p.write_text("{broken")
    assert settings.load(p) == settings.DEFAULTS


@pytest.fixture(scope="module")
def demo_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    assert demo.ensure(d)
    assert not demo.ensure(d)  # second call keeps the existing database
    return d


@pytest.fixture
def demo_db(demo_dir, monkeypatch):
    monkeypatch.setattr(training_lab.db, "DB_PATH", demo_dir / "training.duckdb")
    monkeypatch.setattr(training_lab.stats.events, "EVENTS_CSV", demo_dir / "raw" / "manual" / "events.csv")
    monkeypatch.setattr(training_lab.refresh, "LOG", demo_dir / "refresh_log.jsonl")
    return demo_dir


def test_demo_data_is_complete_and_plausible(demo_db):
    with duckdb.connect(str(demo_db / "training.duckdb"), read_only=True) as con:
        q = lambda sql: con.execute(sql).fetchall()  # noqa: E731
        sports = dict(q("SELECT sport, count(*) FROM activities GROUP BY 1"))
        assert sports["cycling"] > 150 and sports["running"] > 30 and sports["walking"] > 10
        assert q("SELECT count(DISTINCT activity_id) FROM ride_samples")[0][0] >= 40
        assert q("SELECT count(*) FROM stronglifts_workouts")[0][0] > 100
        squat = q("SELECT max(weight_kg) FROM stronglifts_sets WHERE exercise = 'Squat'")[0][0]
        assert 80 <= squat <= 130  # progression stalls at a believable weight
        for table in ["sleep_daily", "wellness_daily", "daily_steps", "vo2max_daily", "body_weight"]:
            assert q(f"SELECT count(*) FROM {table}")[0][0] > 0, table


def test_demo_is_deterministic(tmp_path):
    from datetime import date

    a, b = tmp_path / "a", tmp_path / "b"
    demo.generate(a, end=date(2026, 6, 30))
    demo.generate(b, end=date(2026, 6, 30))
    f = "garmin/activities/2026-05.json"
    assert (a / f).read_text() == (b / f).read_text()


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_on_demo_data(demo_db, page):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.switch_page(f"app_pages/{page}.py").run()
    assert not at.exception, at.exception
    assert not at.get("exception")


def test_welcome_when_no_data(tmp_path, monkeypatch):
    monkeypatch.setattr(training_lab.db, "DB_PATH", tmp_path / "none" / "training.duckdb")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception, at.exception
    assert at.title[0].value == "Welcome to Training lab"


def test_connect_garmin_with_mfa(tmp_path, monkeypatch):
    from training_lab.ingest import garmin_auth

    monkeypatch.setattr(training_lab.db, "DB_PATH", tmp_path / "none" / "training.duckdb")
    calls = {}
    monkeypatch.setattr(garmin_auth, "is_connected", lambda *a: "done" in calls)
    monkeypatch.setattr(garmin_auth, "start_login", lambda e, p, *a: calls.setdefault("start", (e, p)) and {"mfa": 1})
    monkeypatch.setattr(garmin_auth, "finish_login", lambda s, c, *a: calls.update(done=(s, c)))
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_input(key="garmin_email").input("me@example.com")
    at.text_input(key="garmin_password").input("secret")
    next(b for b in at.button if b.label == "Connect").click().run()
    assert calls["start"] == ("me@example.com", "secret")
    at.text_input(key="garmin_mfa_code").input("123456")
    next(b for b in at.button if b.label == "Verify").click().run()
    assert not at.exception, at.exception
    assert calls["done"] == ({"mfa": 1}, "123456")
    assert any("Connected to Garmin" in m.value for m in at.markdown)
    assert any(b.label == "Start first sync" for b in at.button)


def test_fresh_data_folder_with_only_stronglifts(tmp_path):
    """A new user who only has a StrongLifts export: TRAINING_LAB_DATA points at their own folder,
    the normal rebuild creates every table (Garmin ones empty) without touching ./data."""
    import os
    import subprocess
    import sys

    sl = tmp_path / "raw" / "stronglifts"
    sl.mkdir(parents=True)
    (sl / "export.csv").write_text(
        "Date (yyyy/mm/dd),Workout,Workout Name,Exercise,Duration (hours),Start Time (h:mm),Workout Volume (KG),"
        "Set 1 (Reps),Set 1 (KG)\n2026/11/03,1,Workout A,Squat,1,8:00 AM,300,5,60\n")
    env = {**os.environ, "TRAINING_LAB_DATA": str(tmp_path)}
    out = subprocess.run([sys.executable, "-m", "training_lab.transform"], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    with duckdb.connect(str(tmp_path / "training.duckdb"), read_only=True) as con:
        assert con.execute("SELECT count(*) FROM stronglifts_workouts").fetchone()[0] == 1
        assert con.execute("SELECT count(*) FROM activities").fetchone()[0] == 0
