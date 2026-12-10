import altair as alt
import pandas as pd
import streamlit as st

from training_lab.app import data, metrics
from training_lab.app.data import explain
from training_lab.config import RAW_DIR
from training_lab.stats import overview as stats

GOALS_CSV = RAW_DIR / "manual" / "goals.csv"

from training_lab import settings as _settings  # noqa: E402

_name = _settings.get("display_name")
st.title(f"Hi {_name}" if _name else "Overview")

from training_lab import refresh as _refresh  # noqa: E402

_last = _refresh.last_run()
if _last:
    _age = (pd.Timestamp.now() - pd.Timestamp(_last["started"])).days
    st.caption(f"Data last refreshed {pd.Timestamp(_last['started']):%d %b %Y %H:%M} ({_last['status']})"
               + (" — over 2 days ago: use Data → Refresh now" if _age >= 2 else ""))

f = metrics.base_frames()
days = f["days"]
if days.empty:
    st.info("No training data yet.")
    st.stop()
today = pd.Timestamp.today().normalize()
this_week = today.to_period("W-SUN").start_time
streak = stats.streaks(days)


def week_hours(start):
    w = days[(days["day"] >= start) & (days["day"] < start + pd.Timedelta(days=7))]
    return w["hours"].sum(), int(w["sessions"].sum())


h_now, n_now = week_hours(this_week)
h_last, n_last = week_hours(this_week - pd.Timedelta(days=7))
with st.container(horizontal=True):
    st.metric("This week", f"{h_now:.1f} h", f"{h_now - h_last:+.1f} h vs last week", border=True,
              help=f"{n_now} sessions this week, {n_last} last week (all sports incl. StrongLifts).")
    st.metric("Training streak", f"{streak['current_weeks']} weeks", border=True,
              help="Consecutive weeks (Mon–Sun) with at least one session, up to this week.")
    st.metric("Longest streak", f"{streak['longest_weeks']} weeks", border=True,
              help=f"Ended week of {streak['longest_end']:%d %b %Y}.")
    st.metric("Weeks with training", f"{streak['active_share']:.0%}", border=True,
              help=f"Of {streak['weeks_total']} weeks since your first recorded session.")

from training_lab.stats import alerts as _alerts  # noqa: E402

_recent = _alerts.recent_alerts(5)
if _recent:
    with st.expander(f"Recent alerts ({len(_recent)})", icon=":material/notifications:"):
        for a in _recent:
            (st.warning if a["level"] == "warning" else st.info)(a["body"], title=f"{a['title']} · {a['sent'][:10]}")

# --------------------------------------------------------------------------- weekly by sport
with st.container(border=True):
    st.subheader("Training hours per week, by sport")
    span = st.segmented_control("Period", ["6 months", "1 year", "All"], default="1 year", key="overview_span",
                                label_visibility="collapsed")
    start = {"6 months": today - pd.DateOffset(months=6), "1 year": today - pd.DateOffset(years=1)}.get(span, days["day"].min())
    weekly = stats.weekly_by_sport(days[days["day"] >= start])
    st.bar_chart(weekly, x="week", y="hours", color="sport", y_label="hours",
                 alt="Weekly training hours stacked by sport")
    explain(
        "Every recorded session per week (Mon–Sun), stacked by sport: Garmin activities (cycling, running, "
        "walking) plus StrongLifts workouts as **strength**. Strength hours use the workout duration "
        "StrongLifts logged. This is your complete training volume in one place.",
        f"Current streak {streak['current_weeks']} weeks; you trained in {streak['active_share']:.0%} of weeks "
        f"since the first record. Median gap between training days {streak['median_gap_days']:.0f} day(s); "
        f"longest gap {streak['longest_gap_days']} days.",
    )

# --------------------------------------------------------------------------- calendar
with st.container(border=True):
    st.subheader("Training calendar (last 12 months)")
    cal = stats.calendar(days, today - pd.Timedelta(days=364), today)
    cal["weekday_name"] = cal["weekday"].map(dict(enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])))
    st.altair_chart(
        alt.Chart(cal).mark_rect(cornerRadius=2).encode(
            x=alt.X("week:T", title=None, axis=alt.Axis(format="%b")),
            y=alt.Y("weekday_name:N", title=None, sort=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]),
            color=alt.Color("hours:Q", title="hours", scale=alt.Scale(scheme="greens")),
            tooltip=["day:T", "main_sport:N", alt.Tooltip("hours:Q", format=".1f")],
        ).properties(height=170),
        alt="Calendar heatmap of training hours per day for the last year",
    )
    explain("One square per day, darker = more hours; hover to see the main sport. Gaps of white columns "
            "are breaks. A consistent pattern (the same weekdays filled week after week) is what builds fitness.")

# --------------------------------------------------------------------------- cross effects
with st.container(border=True):
    st.subheader("Does lifting affect the next day?")
    ce = stats.cross_effects(f["rides"], f["workouts"], f["rhr_base"])
    if ce.empty:
        st.caption("Needs StrongLifts workouts.")
    else:
        st.dataframe(ce.round(2), hide_index=True, alt="Next-day ride and resting HR after strength days vs other days")
    explain(
        "Rides on the day **after** a StrongLifts workout compared with all other rides (medians), and resting "
        "HR the day after lifting vs other days. Heavy leg sessions often cost a few watts the next day; if "
        "your numbers show no difference, the combination works for you. Few days in a group = less certain."
    )

# --------------------------------------------------------------------------- goals
with st.container(border=True):
    st.subheader("Goals")
    try:
        goals = pd.read_csv(GOALS_CSV, dtype={"metric": str, "label": str})
    except (FileNotFoundError, pd.errors.EmptyDataError):
        goals = pd.DataFrame(columns=["metric", "target", "deadline", "label", "start_date"])
    for col in ["metric", "target", "deadline", "label", "start_date"]:
        if col not in goals:
            goals[col] = None
    goals["deadline"] = pd.to_datetime(goals["deadline"], errors="coerce")
    goals["start_date"] = pd.to_datetime(goals["start_date"], errors="coerce")
    edited = st.data_editor(
        goals[["label", "metric", "target", "deadline", "start_date"]], num_rows="dynamic", hide_index=True, key="goals_editor",
        column_config={
            "metric": st.column_config.SelectboxColumn(options=list(stats.GOAL_METRICS)[:-1] +
                                                       [f"e1rm:{e}" for e in ["Squat", "Bench Press", "Deadlift", "Overhead Press", "Barbell Row"]],
                                                       required=True),
            "target": st.column_config.NumberColumn(required=True),
            "deadline": st.column_config.DateColumn(),
            "start_date": st.column_config.DateColumn(help="Progress is measured from this date (default: 12 weeks ago)."),
        },
        alt="Editable list of training goals",
    )
    if st.button("Save goals", icon=":material/save:", key="save_goals"):
        GOALS_CSV.parent.mkdir(parents=True, exist_ok=True)
        edited.dropna(subset=["metric", "target"]).to_csv(GOALS_CSV, index=False, date_format="%Y-%m-%d")
        st.toast("Goals saved", icon=":material/check:")
    g = edited.dropna(subset=["metric", "target"])
    if not g.empty:
        cur = metrics.current_values()
        start_vals = {
            r.metric: metrics.value_at(r.metric, r.start_date if pd.notna(r.start_date) else today - pd.Timedelta(weeks=12))
            for r in g.itertuples()
        }
        prog = stats.goal_progress(g, cur, start_vals)
        st.dataframe(
            prog, hide_index=True,
            column_config={"progress": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
                           "deadline": st.column_config.DateColumn(), "current": st.column_config.NumberColumn(format="%.1f")},
            alt="Progress towards each goal",
        )
    explain(
        "Add a row per goal, pick a metric and a target, optionally a deadline, then **Save goals** (stored in "
        "`data/raw/manual/goals.csv`). Progress runs from the metric's value on the start date (default 12 weeks "
        "ago) to the target. Metrics: " + "; ".join(f"`{k}` = {v}" for k, v in stats.GOAL_METRICS.items()) + "."
    )

# --------------------------------------------------------------------------- weekly summary
with st.container(border=True):
    st.subheader("Weekly summary")
    weeks = [this_week - pd.Timedelta(weeks=i) for i in range(12)]
    chosen = st.selectbox("Week", weeks, index=1, format_func=lambda d: f"{d:%d %b} – {d + pd.Timedelta(days=6):%d %b %Y}",
                          key="summary_week")
    md = stats.weekly_summary(chosen, days, f["load"], f["rides"], f["rhr_base"], f["sleep"], data.events())
    st.markdown(md)
    st.download_button("Download as Markdown", md, file_name=f"training-week-{chosen:%Y-%m-%d}.md",
                       mime="text/markdown", icon=":material/download:", key="summary_download")
    st.page_link("app_pages/summaries.py", label="Full weekly and monthly summaries", icon=":material/summarize:")
