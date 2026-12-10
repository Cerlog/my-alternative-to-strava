"""Render every dashboard page and cycling section headlessly against the fixture DB."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from training_lab.stats import cycling

APP = str(Path(__file__).parents[1] / "src/training_lab/app/main.py")
SECTIONS = ["Overview", "Fitness", "Power", "Intensity", "HR zones", "Ride detail", "Ride types", "Comebacks",
            "Planner", "Patterns", "Year on year", "Records"]


def run_section(section: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.switch_page("app_pages/cycling.py").run()
    at.get_by_key("cycling_section").set_value(section).run()
    if section == "Ride detail":
        at.selectbox(key="ride_detail_id").select(1).run()  # the fixture ride with samples
    return at


@pytest.fixture(autouse=True)
def fresh_cache():
    import streamlit as st
    st.cache_data.clear()


@pytest.mark.parametrize("section", SECTIONS)
def test_cycling_sections_render_with_real_stats(fixture_db, section):
    at = run_section(section)
    assert not at.exception, at.exception
    assert not any("Not implemented yet" in (i.proto.title or "") for i in at.info)
    assert not at.get("exception")  # no stats function crashed inside a section


def test_placeholder_shown_for_unimplemented_stat(fixture_db, monkeypatch):
    def not_yet(*_):
        raise NotImplementedError

    not_yet.__name__, not_yet.__module__ = "vo2max_trend", cycling.__name__
    monkeypatch.setattr(cycling, "vo2max_trend", not_yet)
    at = run_section("Fitness")
    assert not at.exception, at.exception
    assert any("vo2max_trend" in i.value for i in at.info if "Not implemented yet" in (i.proto.title or ""))


def test_overview_numbers(fixture_db):
    at = run_section("Overview")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Rides"] == "2" and metrics["Indoor / Zwift rides"] == "1"


@pytest.mark.parametrize("page", ["app_pages/overview.py", "app_pages/statistics.py", "app_pages/data_coverage.py",
                                  "app_pages/journal.py",
                                  "app_pages/health.py", "app_pages/running.py", "app_pages/walking.py", "app_pages/strength.py"])
def test_other_pages_render(fixture_db, page):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.switch_page(page).run()
    assert not at.exception, at.exception


def fake_stats(monkeypatch):
    """Minimal outputs with the documented columns, to check the page can display them."""
    days = pd.to_datetime(["2026-11-01", "2026-11-02"])
    load = pd.DataFrame({"day": days, "load": [0, 80], "ctl": [1, 3], "atl": [5, 15], "tsb": [-4, -12]})
    fakes = {
        "vo2max_trend": lambda v: pd.DataFrame({"day": days, "vo2max": [31, 31.4], "trend": [31, 31.2]}),
        "estimate_ftp": lambda c: pd.DataFrame({"day": days, "ftp_w": [200, 201], "method": "95% of 20 min"}),
        "training_load_model": lambda r: load,
        "recommend": lambda l, s: {"headline": "Easy day", "detail": "TSB is low", "level": "easy"},
        "best_power_by_period": lambda c, period="6W": pd.DataFrame(
            {"period_start": days[:1].repeat(2), "duration_s": [60, 1200], "best_w": [350.0, 210.0]}),
        "efficiency_factor": lambda r: pd.DataFrame({"activity_id": [1], "day": days[:1], "ef": [1.5]}),
        "intensity_distribution": lambda z, r: pd.DataFrame(
            {"period_start": days[:1].repeat(2), "band": ["low", "high"], "share": [0.8, 0.2]}),
        "aerobic_decoupling": lambda s: pd.DataFrame({"activity_id": [1], "decoupling_pct": [3.2]}),
    }
    for name, fn in fakes.items():
        monkeypatch.setattr(cycling, name, fn)


@pytest.mark.parametrize("section", SECTIONS)
def test_cycling_sections_render_with_stats_implemented(fixture_db, monkeypatch, section):
    fake_stats(monkeypatch)
    at = run_section(section)
    assert not at.exception, at.exception
    assert not any("Not implemented yet" in (i.proto.title or "") for i in at.info)
    if section == "Fitness":
        assert any(w.proto.title == "Easy day" for w in at.warning)


def test_strength_page_shows_progression(fixture_db):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.switch_page("app_pages/strength.py").run()
    assert not at.exception, at.exception
    assert {m.label: m.value for m in at.metric}["Workouts"] == "2"
    for section in ["Exercise detail", "Balance", "Workouts"]:
        at.get_by_key("strength_section").set_value(section).run()
        assert not at.exception, (section, at.exception)


def test_wkg_shown_when_weight_exists(fixture_db):
    at = run_section("Fitness")
    assert any("W/kg" in m.value for m in at.markdown)


def test_health_page_flags_fixture_spike(fixture_db):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.switch_page("app_pages/health.py").run()
    assert not at.exception, at.exception
    assert {m.label: m.value for m in at.metric}["Warning episodes"] == "1"


def test_health_page_shows_readiness_and_sleep(fixture_db):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.switch_page("app_pages/health.py").run()
    assert not at.exception, at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Nights recorded"] == "30" and metrics["Sleeping resting HR"] == "52 bpm"
    assert any(k.startswith("Latest readiness") for k in metrics)


def test_planner_projects_entered_loads(fixture_db):
    at = run_section("Planner")
    assert not at.exception, at.exception
    assert any("Plan result" in m.value for m in at.markdown)


def test_running_sections_render(fixture_db):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.switch_page("app_pages/running.py").run()
    for section in ["Zones & predictions", "Run detail"]:
        at.get_by_key("running_section").set_value(section).run()
        assert not at.exception, (section, at.exception)


def test_journal_shows_event_context(fixture_db):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.switch_page("app_pages/journal.py").run()
    assert not at.exception, at.exception
    assert len(at.dataframe) >= 1


def test_weekly_summary_lists_events(fixture_db):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception, at.exception
    at.selectbox(key="summary_week").select_index(4).run()
    assert not at.exception, at.exception


def test_walking_page_10k_section(fixture_db):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.switch_page("app_pages/walking.py").run()
    assert not at.exception, at.exception
    m = {x.label: x.value for x in at.metric}
    assert m["10k days"] == "0" and m["Longest streak"] == "0 days"  # fixture max is 9000 steps
    at.get_by_key("tenk_freq").set_value("Week").run()
    assert not at.exception, at.exception


def test_plan_builder_renders(fixture_db):
    at = run_section("Planner")
    assert not at.exception, at.exception
    assert any(m.label == "Weeks" for m in at.metric)
