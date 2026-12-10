"""Run with: uv run streamlit run src/training_lab/app/main.py
(or the demo: uv run python -m training_lab.demo --serve)"""

import duckdb
import streamlit as st

from training_lab.app.data import load

st.set_page_config(page_title="Training lab", page_icon=":material/monitoring:", layout="wide")

from training_lab.app import setup  # noqa: E402
from training_lab.app.auth import require_password  # noqa: E402

require_password()

if setup.DEMO:
    from training_lab import demo
    from training_lab.config import DATA_DIR

    @st.cache_resource(show_spinner="Building the demo athlete's data (about 10 s, once)…")
    def _demo_ready() -> bool:
        return demo.ensure(DATA_DIR)

    _demo_ready()


def P(path: str, title: str, icon: str, help: str, **kw) -> st.Page:  # noqa: A002 - mirrors st.Page
    return st.Page(f"app_pages/{path}.py", title=title, icon=icon, help=help, **kw)


try:
    sports = set(load("SELECT DISTINCT sport FROM activities")["sport"])
    lifting = not load("SELECT 1 FROM stronglifts_sets LIMIT 1").empty
    stepping = not load("SELECT 1 FROM daily_steps WHERE steps > 0 LIMIT 1").empty
except (duckdb.CatalogException, duckdb.IOException):
    st.navigation([P("welcome", "Welcome", ":material/waving_hand:", "Connect your data to get started."),
                   P("settings", "Settings", ":material/settings:", "Connections, preferences and where data lives.")],
                  position="hidden").run()
    st.stop()

sport_pages = [
    page for show, page in [
        ("cycling" in sports, P("cycling", "Cycling", ":material/directions_bike:",
                                "Power, fitness, intensity, ride detail, records and the training planner.")),
        ("running" in sports, P("running", "Running", ":material/directions_run:",
                                "Pace, heart-rate zones, race predictions and run detail.")),
        (lifting, P("strength", "Strength", ":material/fitness_center:",
                    "StrongLifts progression, estimated 1RMs, stalls and lift balance.")),
        ("walking" in sports or stepping, P("walking", "Walking", ":material/directions_walk:",
                                        "Steps, 10k-step days and walks.")),
    ] if show
]

sections = {
    "": [
        P("overview", "Overview", ":material/dashboard:", "This week, streaks, calendar, goals.", default=True),
        P("activities", "Activities", ":material/list:",
          "Feed of every session across sports, newest first, grouped by week. Open one for its summary."),
        P("summaries", "Summaries", ":material/summarize:",
          "Weekly and monthly reports: totals, calendar, comparisons, highlights and recovery."),
        P("workout", "Workout", ":material/timer:",
          "Summary of one session: stats, charts, zones, best efforts and comparison with similar sessions.",
          visibility="hidden"),
    ],
    "Sports": sport_pages,
    "Body": [
        P("health", "Health", ":material/favorite:", "Resting HR, HRV, sleep, readiness and stress."),
        P("journal", "Journal", ":material/edit_note:", "Illness, travel, races and notes shown on every chart."),
    ],
    "Insights": [
        P("statistics", "Statistics", ":material/query_stats:", "Correlations and trends across all your metrics."),
        P("year_review", "Year in review", ":material/calendar_month:", "One year on one page, as PDF too."),
    ],
    "Settings": [
        P("settings", "Settings", ":material/settings:", "Connect Garmin, sync, import StrongLifts, preferences."),
        P("data_coverage", "Data", ":material/database:", "What data you have for which days, and sync history."),
    ],
}
page = st.navigation({name: pages for name, pages in sections.items() if pages}, position="top")
if setup.DEMO:
    st.caption(":material/science: Demo mode: a fictional athlete's data.")
page.run()
