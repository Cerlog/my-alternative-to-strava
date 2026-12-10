import altair as alt
import pandas as pd
import streamlit as st

from training_lab.app import data, metrics
from training_lab.app.data import explain
from training_lab.stats import summaries as S
from training_lab.stats.events import in_range

feed = metrics.feed()
f = metrics.base_frames()

view = st.segmented_control("View", ["Week", "Month"], default="Week", key="view", bind="query-params",
                            label_visibility="collapsed", required=True)
kind = (view or "Week").lower()
starts = [d.strftime("%Y-%m-%d") for d in S.periods_with_data(feed, kind)]


def fmt(s: str) -> str:
    a, b = S.period_bounds(kind, pd.Timestamp(s))
    return f"{a:%d %b} – {b:%d %b %Y}" if kind == "week" else f"{a:%B %Y}"


def step(n: int) -> None:
    cur = st.session_state.get(kind, starts[0])
    i = starts.index(cur) if cur in starts else 0
    st.session_state[kind] = starts[min(max(i - n, 0), len(starts) - 1)]  # list is newest first


with st.container(horizontal=True, vertical_alignment="bottom"):
    st.button("Previous", icon=":material/chevron_left:", on_click=step, args=(-1,), key="sum_prev")
    chosen = st.selectbox(kind.capitalize(), starts, format_func=fmt, key=kind, bind="query-params",
                          label_visibility="collapsed")
    st.button("Next", icon=":material/chevron_right:", on_click=step, args=(1,), key="sum_next")

start, end = S.period_bounds(kind, pd.Timestamp(chosen))
period = S.in_period(feed, start, end)
t = S.totals(period)
cmp = S.compare(feed, kind, start).set_index("metric")
st.title(("Week " if kind == "week" else "") + fmt(chosen))
if end >= pd.Timestamp.today().normalize():
    st.caption(f"This {kind} is still running: totals are up to today.")


def delta(metric: str, unit: str = "", digits: int = 0) -> str:
    d = cmp.loc[metric, "this"] - cmp.loc[metric, "previous"]
    return f"{d:+,.{digits}f}{unit} vs last {kind}"


with st.container(horizontal=True):
    st.metric("Time", data.fmt_duration(t["hours"]), delta("Time (h)", " h", 1), border=True)
    st.metric("Sessions", t["sessions"], delta("Sessions"), border=True)
    st.metric("Active days", t["active_days"], delta("Active days"), border=True)
    st.metric("Distance", f"{t['distance_km']:,.0f} km", delta("Distance (km)", " km"), border=True)
    st.metric("Elevation", f"{t['elevation_m']:,.0f} m", delta("Elevation (m)", " m"), border=True)
    st.metric("Lifted", f"{t['volume_kg'] / 1000:,.1f} t", delta("Lifted (kg)", " kg"), border=True,
              help="StrongLifts tonnage: weight × reps over every set.")

if period.empty:
    st.info(f"No training recorded this {kind}.")

# --------------------------------------------------------------------------- when
left, right = st.columns([3, 2])
with left, st.container(border=True, height="stretch"):
    if kind == "week":
        st.subheader("Day by day")
        d = S.daily(feed, start, end)
        d = d.assign(weekday=d["day"].dt.strftime("%a"))
        st.altair_chart(
            alt.Chart(d[d["sport"] != "rest"]).mark_bar().encode(
                x=alt.X("weekday:N", sort=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], title=None,
                        scale=alt.Scale(domain=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])),
                y=alt.Y("hours:Q", title="hours"), color=alt.Color("sport:N", title=None),
                tooltip=["day:T", "sport:N", alt.Tooltip("hours:Q", format=".2f")],
            ),
            alt="Training hours per day of the week, stacked by sport",
        )
    else:
        st.subheader("Calendar")
        cal = S.month_calendar(feed, start, end)
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        cal = cal.assign(weekday_name=cal["weekday"].map(dict(enumerate(days))))
        base = alt.Chart(cal).encode(
            x=alt.X("weekday_name:N", sort=days, title=None, axis=alt.Axis(orient="top", labelAngle=0)),
            y=alt.Y("week_row:O", title=None, axis=None))
        st.altair_chart(
            alt.layer(
                base.mark_rect(cornerRadius=4, stroke="white").encode(
                    color=alt.Color("hours:Q", title="hours", scale=alt.Scale(scheme="greens")),
                    tooltip=["day:T", "main_sport:N", "sessions:Q", alt.Tooltip("hours:Q", format=".1f")]),
                base.mark_text(fontSize=11, lineBreak="\n").encode(
                    text="label:N",
                    color=alt.condition("datum.hours > 1.2", alt.value("white"), alt.value("black"))),
            ).properties(height=alt.Step(48)),
            alt="Calendar of the month with training hours per day",
        )
with right, st.container(border=True, height="stretch"):
    st.subheader("By sport")
    bs = S.by_sport(period)
    if bs.empty:
        st.caption("Nothing recorded.")
    else:
        st.dataframe(bs, hide_index=True, column_config={
            "sport": "Sport", "sessions": "Sessions",
            "hours": st.column_config.NumberColumn("Hours", format="%.1f"),
            "distance_km": st.column_config.NumberColumn("km", format="%.0f"),
            "elevation_m": st.column_config.NumberColumn("Climb (m)", format="%.0f"),
            "load": st.column_config.NumberColumn("Load", format="%.0f")},
            alt="Sessions, hours, distance, climbing and load per sport")

if kind == "month" and not period.empty:
    with st.container(border=True):
        st.subheader("Week by week")
        wk = S.weekly_in_month(feed, start, end)
        st.bar_chart(wk.assign(week=wk["week"].dt.strftime("from %d %b")), x="week", y="hours", color="sport",
                     sort=False, x_label="", y_label="hours", alt="Training hours per week within the month, by sport")
        explain("Weeks run Monday–Sunday; the first and last week only count the days inside this month.")

# --------------------------------------------------------------------------- compared
with st.container(border=True):
    st.subheader("How it compares")
    n_typ = "4 weeks" if kind == "week" else "3 months"
    st.dataframe(cmp.reset_index(), hide_index=True, column_config={
        "metric": "Metric", "this": st.column_config.NumberColumn(f"This {kind}", format="%,.1f"),
        "previous": st.column_config.NumberColumn(f"Previous {kind}", format="%,.1f"),
        "typical": st.column_config.NumberColumn(f"Average of previous {n_typ}", format="%,.1f"),
        "last_year": st.column_config.NumberColumn("Same period last year", format="%,.1f")},
        alt=f"This {kind}'s volume against the previous period, the recent average and last year")
    explain(f"**Average of previous {n_typ}** smooths out one unusually big or small {kind}; **same period last "
            "year** shows the seasonal comparison. Training load is Garmin's per-activity value (StrongLifts "
            "workouts have none).")

# --------------------------------------------------------------------------- highlights + recovery
left, right = st.columns(2)
with left, st.container(border=True, height="stretch"):
    st.subheader("Highlights")
    hl = S.highlights(period)
    if not hl:
        st.caption("Nothing yet.")
    for i, (label, key, text) in enumerate(hl):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{label}**  \n{text}")
            if st.button("Open", key=f"hl_{i}", icon=":material/arrow_forward:"):
                data.open_workout(key)
with right, st.container(border=True, height="stretch"):
    st.subheader("Fitness and recovery")
    rec = S.recovery(start, end, f["load"], f["rhr_base"], f["sleep"])
    rec_lines = S.recovery_lines(rec)
    with st.container(horizontal=True):
        if pd.notna(rec["ctl_end"]):
            st.metric("Fitness (CTL)", f"{rec['ctl_end']:.0f}", f"{rec['ctl_end'] - rec['ctl_start']:+.1f}")
            st.metric("Form at end", f"{rec['tsb_end']:+.0f}")
        if rec["rhr_days"]:
            st.metric("Resting HR", f"{rec['rhr_mean']:.0f} bpm", help=f"{rec['rhr_days']} days, {rec['rhr_elevated']} elevated")
        if rec["sleep_nights"]:
            st.metric("Sleep (median)", f"{rec['sleep_median_h']:.1f} h", help=f"{rec['sleep_nights']} nights tracked")
    if not rec_lines:
        st.caption("No load, resting-HR or sleep data in this period.")
    ev = in_range(data.events(), start, end)
    for e in ev.itertuples():
        st.markdown(f":material/event_note: **{e.type.capitalize()}** {e.note or ''} "
                    f":gray[({e.date:%d %b}" + (f"–{e.end_date:%d %b}" if e.end_date != e.date else "") + ")]")

# --------------------------------------------------------------------------- sessions
with st.container(border=True):
    st.subheader(f"All sessions ({len(period)})")
    if not period.empty:
        lst = period.sort_values("start")
        sel = st.dataframe(
            lst[["start", "sport", "name", "duration_h", "distance_km", "elevation_m", "avg_hr", "norm_power_w", "load"]]
            .assign(duration_h=lst["duration_h"] * 60),
            hide_index=True, on_select="rerun", selection_mode="single-row", key="sum_sessions",
            column_config={"start": st.column_config.DatetimeColumn("When", format="ddd D MMM, HH:mm"),
                           "sport": "Sport", "name": "Name",
                           "duration_h": st.column_config.NumberColumn("Minutes", format="%.0f"),
                           "distance_km": st.column_config.NumberColumn("km", format="%.1f"),
                           "elevation_m": st.column_config.NumberColumn("Climb (m)", format="%.0f"),
                           "avg_hr": st.column_config.NumberColumn("Avg HR", format="%.0f"),
                           "norm_power_w": st.column_config.NumberColumn("NP (W)", format="%.0f"),
                           "load": st.column_config.NumberColumn("Load", format="%.0f")},
            alt=f"Every session this {kind}; select a row to open it",
        )
        st.caption("Select a row to open the workout.")
        if sel.selection.rows:
            data.open_workout(lst.iloc[sel.selection.rows[0]]["key"])

md = S.to_markdown(kind, start, end, feed, rec_lines)
st.download_button("Download as Markdown", md, file_name=f"training-{kind}-{chosen}.md", mime="text/markdown",
                   icon=":material/download:", key="sum_download")
