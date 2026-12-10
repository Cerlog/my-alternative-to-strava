"""Activity feed, period summaries and the Activities / Workout / Summaries pages."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from training_lab.stats import summaries as S

APP = str(Path(__file__).parents[1] / "src/training_lab/app/main.py")


def acts():
    return pd.DataFrame({
        "activity_id": [1, 2, 3], "name": ["Zwift", "Road", "Run"],
        "start_local": pd.to_datetime(["2026-11-02 18:00", "2026-11-04 09:00", "2026-11-10 07:00"]),
        "day": pd.to_datetime(["2026-11-02", "2026-11-04", "2026-11-10"]),
        "sport": ["cycling", "cycling", "running"], "indoor": [True, False, False],
        "duration_s": [3600.0, 7200.0, 1800.0], "distance_m": [30000.0, 60000.0, 5000.0],
        "elevation_gain_m": [100.0, 800.0, 20.0], "avg_hr": [140.0, 0.0, 150.0], "max_hr": [170.0, 0.0, 180.0],
        "avg_power_w": [200.0, np.nan, np.nan], "norm_power_w": [215.0, np.nan, np.nan],
        "training_load": [80.0, 120.0, 40.0], "calories": [700.0, 1400.0, 350.0], "aerobic_te": [3.1, 3.5, 2.8],
    })


def workouts():
    return pd.DataFrame({"day": pd.to_datetime(["2026-11-03", "2026-11-03"]), "workout_no": [1, 2],
                         "workout_name": ["Workout A", "Workout B"], "duration_h": [0.0, 1.0],
                         "start_time": ["08:00", "19:30"], "volume_kg": [3000.0, 3500.0], "exercises": [3, 3]})


@pytest.fixture
def feed():
    return S.activity_feed(acts(), workouts())


def test_feed_merges_sports_with_unique_keys(feed):
    assert feed["key"].is_unique and len(feed) == 5
    assert list(feed["start"]) == sorted(feed["start"], reverse=True)
    lifts = feed[feed["sport"] == "strength"].sort_values("start")
    assert list(lifts["key"]) == ["s2026-11-03", "s2026-11-03-1"]
    assert lifts["duration_h"].tolist() == [0.9, 1.0]  # missing StrongLifts duration -> 0.9 h
    assert lifts["start"].iloc[1] == pd.Timestamp("2026-11-03 19:30")


def test_zero_hr_is_missing(feed):
    assert pd.isna(feed.loc[feed["key"] == "a2", "avg_hr"]).all()


def test_period_bounds_and_shift():
    assert S.period_bounds("week", pd.Timestamp("2026-11-04")) == (pd.Timestamp("2026-11-02"), pd.Timestamp("2026-11-08"))
    assert S.period_bounds("month", pd.Timestamp("2026-02-14")) == (pd.Timestamp("2026-02-01"), pd.Timestamp("2026-02-28"))
    assert S.shift("month", pd.Timestamp("2026-03-01"), -1)[0] == pd.Timestamp("2026-02-01")


def test_totals_and_compare(feed):
    wk = S.in_period(feed, *S.period_bounds("week", pd.Timestamp("2026-11-02")))
    t = S.totals(wk)
    assert t["sessions"] == 4 and t["active_days"] == 3 and t["distance_km"] == 90
    assert t["hours"] == pytest.approx(1 + 2 + 0.9 + 1)
    c = S.compare(feed, "week", pd.Timestamp("2026-11-09")).set_index("metric")
    assert c.loc["Sessions", "this"] == 1 and c.loc["Sessions", "previous"] == 4
    assert c.loc["Sessions", "typical"] == 1  # 4 sessions over the 4 previous weeks


def test_month_calendar_grid(feed):
    cal = S.month_calendar(feed, pd.Timestamp("2026-11-01"), pd.Timestamp("2026-11-30"))
    assert len(cal) == 30
    first = cal.iloc[0]  # 1 Nov 2026 is a Sunday: first row, last column
    assert first["week_row"] == 0 and first["weekday"] == 6
    assert cal.loc[cal["day"] == "2026-11-02", "week_row"].item() == 1
    assert cal.loc[cal["day"] == "2026-11-03", "sessions"].item() == 2


def test_highlights_and_similar(feed):
    hl = {label: key for label, key, _ in S.highlights(feed)}
    assert hl["Longest distance"] == "a2" and hl["Biggest lifting session"] == "s2026-11-03-1"
    sim = S.similar(feed, "a1")
    assert sim["sessions_compared"].max() == 0  # nothing indoor before it


def test_strength_session_change():
    sets = pd.DataFrame({"day": pd.to_datetime(["2026-11-01"] * 2 + ["2026-11-03"] * 2), "exercise": "Squat",
                         "set_no": [1, 2, 1, 2], "reps": [5, 5, 5, 4], "weight_kg": [60.0, 60.0, 62.5, 62.5]})
    from training_lab.stats.strength import per_session

    ex = S.strength_session(sets, per_session(sets), pd.Timestamp("2026-11-03"))
    r = ex.iloc[0]
    assert r["sets_reps"] == "5 4" and r["top_kg_change"] == 2.5 and not r["all_sets_done"]


def test_markdown_report(feed):
    md = S.to_markdown("month", pd.Timestamp("2026-11-01"), pd.Timestamp("2026-11-30"), feed, ["Sleep fine"])
    assert md.startswith("# November 2026") and "## Highlights" in md and "Sleep fine" in md


# --------------------------------------------------------------------------- pages

@pytest.fixture(autouse=True)
def fresh_cache():
    import streamlit as st
    st.cache_data.clear()


def page(path: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.switch_page(path).run()
    assert not at.exception, at.exception
    return at


def test_activities_feed(fixture_db):
    at = page("app_pages/activities.py")
    assert any(m.value.startswith("Week of") for m in at.subheader)
    assert len(at.button) >= 3  # one Open per session


@pytest.fixture
def db_with_workout(fixture_db):
    """The fixture's StrongLifts CSV is the old format without workout rows: add the 3 Nov workout."""
    import training_lab.db

    with training_lab.db.connect(fixture_db) as con:
        con.execute("INSERT INTO stronglifts_workouts VALUES ('2026-11-03', 2, 'Workout A', 'Stronglifts 5x5', "
                    "0.8, '08:00', 1093.75, 1, 'test')")
    return fixture_db


@pytest.mark.parametrize("key", ["a1", "a2", "a3", "s2026-11-03"])
def test_workout_page_each_session(db_with_workout, key):
    at = page("app_pages/workout.py")
    at.selectbox(key="workout").set_value(key).run()
    assert not at.exception, at.exception
    assert at.title[0].value.endswith({"a1": "a1", "a2": "a2", "a3": "a3", "s2026-11-03": "Workout A"}[key])
    if key == "s2026-11-03":
        assert at.dataframe[0].value["sets_reps"].tolist() == ["5 5 4"]
    at.button(key="wo_prev").click().run()
    assert not at.exception, at.exception


def test_open_from_feed_switches_to_workout(db_with_workout):
    at = page("app_pages/activities.py")
    at.button(key="feed_a1").click().run()
    assert not at.exception, at.exception
    assert at.title[0].value.endswith("a1")


def test_summaries_week_and_month(fixture_db):
    at = page("app_pages/summaries.py")
    for kind in ["Week", "Month"]:
        at.segmented_control(key="view").set_value(kind).run()
        assert not at.exception, (kind, at.exception)
        nov = "2026-11-02" if kind == "Week" else "2026-11-01"
        at.selectbox(key=kind.lower()).set_value(nov).run()
        assert not at.exception, (kind, at.exception)
        assert {m.label: m.value for m in at.metric}["Sessions"] != "0"
        at.button(key="sum_prev").click().run()
        assert not at.exception, (kind, at.exception)


def test_best_efforts_ranks_against_earlier_rides_only():
    curve = pd.DataFrame({
        "activity_id": [1, 1, 2, 2, 3, 3, 4, 4],
        "day": pd.to_datetime(["2026-01-01"] * 2 + ["2026-02-01"] * 2 + ["2026-02-01"] * 2 + ["2026-03-01"] * 2),
        "duration_s": [60, 1200] * 4,
        "power_w": [300, 200, 320, 200, 310, 190, 250, np.nan],
    })
    first = S.best_efforts(curve, 1).set_index("duration_s")
    assert (first["badge"] == "PR").all() and first["previous_best_w"].isna().all()

    two = S.best_efforts(curve, 2).set_index("duration_s")
    assert two.loc[60, "badge"] == "PR" and two.loc[60, "previous_best_w"] == 300
    assert two.loc[1200, "badge"] == "Tied PR" and two.loc[1200, "rank"] == 1

    three = S.best_efforts(curve, 3).set_index("duration_s")  # same day as ride 2, later id
    assert three.loc[60, "rank"] == 2 and three.loc[60, "badge"] == "2nd best"
    assert three.loc[1200, "rank"] == 3 and three.loc[1200, "badge"] == "3rd best"

    four = S.best_efforts(curve, 4)  # later ride beats nothing; its NaN 20-min value is dropped
    assert four["duration_s"].tolist() == [60] and four["rank"].item() == 4 and four["badge"].item() == ""
    assert not S.best_efforts(curve, 99).shape[0]  # unknown ride -> empty
