import altair as alt
import pandas as pd
import streamlit as st

from training_lab.app.data import explain, load, week_start
from training_lab.stats import insights
from training_lab.stats import walking as wstats

st.title("Walking")

steps = load("SELECT * FROM daily_steps ORDER BY day")
walks = load("SELECT * FROM activities WHERE sport = 'walking' ORDER BY start_local")
tracked = steps.dropna(subset=["steps"])

if tracked.empty:
    st.info("No step data yet.")
    st.stop()

with st.container(horizontal=True):
    st.metric("Days with step data", f"{len(tracked)}", border=True)
    st.metric("Days returned by Garmin", f"{len(steps)}", border=True)
    st.metric("Total steps", f"{int(tracked['steps'].sum()):,}", border=True)
    hit = (tracked["steps"] >= tracked["step_goal"]).sum()
    st.metric("Days at or above Garmin goal", f"{int(hit)}", border=True,
              help="Uses the step goal set in Garmin, which can change; the 10k counter below is fixed.")

# --------------------------------------------------------------------------- 10k days
tenk = wstats.tenk_days(steps)
streak = wstats.streaks(tenk)
with st.container(border=True):
    st.subheader("10,000-step days")
    with st.container(horizontal=True):
        st.metric("10k days", streak["total"], border=True, help="Days with 10,000+ steps (fixed threshold, not your Garmin goal).")
        st.metric("This month", wstats.month_to_date(tenk), border=True)
        st.metric("Current streak", f"{streak['current']} day{'' if streak['current'] == 1 else 's'}", border=True,
                  help=f"Since {streak['current_start']:%d %b %Y}" if streak["current"] else "Counts back from today or yesterday.")
        st.metric("Longest streak", f"{streak['longest']} day{'' if streak['longest'] == 1 else 's'}", border=True,
                  help=(f"{streak['longest_start']:%d %b %Y} – {streak['longest_end']:%d %b %Y}" if streak["longest"] else None))

    today = pd.Timestamp.today().normalize()
    start = today - pd.Timedelta(days=364)
    cal = pd.DataFrame({"day": pd.date_range(start, today, freq="D")})
    cal = cal.merge(tenk, on="day", how="left")
    cal["status"] = cal["tenk"].map({True: "10k+", False: "under 10k"}).fillna("no data")
    cal["week"] = cal["day"].dt.to_period("W-SUN").dt.start_time
    cal["weekday"] = cal["day"].dt.strftime("%a")
    st.altair_chart(
        alt.Chart(cal).mark_rect(cornerRadius=2).encode(
            x=alt.X("week:T", title=None, axis=alt.Axis(format="%b")),
            y=alt.Y("weekday:N", title=None, sort=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]),
            color=alt.Color("status:N", title=None, scale=alt.Scale(domain=["10k+", "under 10k", "no data"],
                                                                   range=["#2ca02c", "#c7e9c0", "#eeeeee"])),
            tooltip=["day:T", "status:N", alt.Tooltip("steps:Q", format=",.0f")],
        ).properties(height=170),
        alt="Calendar of the last 12 months marking 10,000-step days",
    )

    freq = st.segmented_control("Per", ["Month", "Week"], default="Month", key="tenk_freq", label_visibility="collapsed")
    per = wstats.per_period(tenk, "W" if freq == "Week" else "M")
    st.bar_chart(per, x="period", y="tenk_days", y_label=f"10k days per {(freq or 'Month').lower()}",
                 alt=f"Number of 10,000-step days per {(freq or 'month').lower()}")
    explain(
        "Days with at least **10,000 steps**, a fixed threshold kept separate from the step goal in Garmin. "
        "The **calendar** marks each of the last 365 days: dark green = 10k+, light green = tracked but under "
        "10k, grey = no watch data. A **streak** is consecutive calendar days at 10k+; a day without watch data "
        "breaks it, because there's no record you reached 10k. The bars count 10k days per month or week; "
        "months with few tracked days will look low even if you walked a lot, so compare with the grey in the "
        "calendar. 10,000 is a round-number target: studies find most of the health benefit by about "
        "7,000–8,000 steps a day, with smaller gains above that.",
        wstats.insight(tenk, streak),
    )

with st.container(border=True):
    st.subheader("Daily steps")
    st.bar_chart(tracked, x="day", y="steps", alt="Daily step count per tracked day")
    explain(
        "One bar per day your watch recorded steps. Days with no watch data are **left blank, not "
        "shown as zero**, so gaps mean 'not worn', not 'didn't walk'. Your Garmin step goal is "
        f"{int(tracked['step_goal'].dropna().iloc[-1]):,}; 7,000–10,000 steps/day is the range most "
        "health studies associate with lower mortality, with benefits levelling off above that.",
        insights.steps(tracked),
    )

with st.container(border=True):
    st.subheader("Weekly total steps")
    weekly = tracked.groupby(week_start(tracked["day"]))["steps"].sum()
    st.bar_chart(weekly, y_label="steps", alt="Total steps per week")
    explain(
        "Total steps per week (Monday–Sunday). Because untracked days count as nothing here, a low "
        "week can mean fewer tracked days rather than less walking. Compare with the daily chart "
        "before reading a drop as a real change."
    )

if walks.empty:
    st.caption("No recorded walk activities in Garmin; this page uses daily steps only.")
else:
    with st.container(border=True):
        st.subheader("Recorded walks")
        st.dataframe(
            walks[["start_local", "name", "duration_s", "distance_m"]],
            hide_index=True,
            alt="Recorded walk activities",
        )
