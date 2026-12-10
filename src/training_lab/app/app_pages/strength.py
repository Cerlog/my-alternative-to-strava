import altair as alt
import pandas as pd
import streamlit as st

from training_lab.app.data import explain, load
from training_lab.stats import strength as stats
from training_lab.transform.stronglifts import map_stronglifts

st.title("Strength")

raw = load("SELECT * FROM stronglifts_raw")
if raw.empty:
    st.info(
        "Export a CSV from the StrongLifts app (Settings → Export), put it in data/raw/stronglifts/, "
        "then run: uv run python -m training_lab.transform",
        title="No StrongLifts data yet",
        icon=":material/upload_file:",
    )
    st.stop()

sets = load("SELECT * FROM stronglifts_sets ORDER BY day, exercise, set_no")
if sets.empty:
    _, problem = map_stronglifts(raw)
    st.warning(problem or "The export loaded but contained no complete sets.", title="Couldn't read the sets")
    st.dataframe(raw.head(20), hide_index=True, alt="First rows of the raw StrongLifts export")
    st.stop()

workouts = load("SELECT * FROM stronglifts_workouts ORDER BY day")
sessions = stats.flag_suspect(stats.per_session(sets))
sessions["status"] = sessions["suspect"].map({True: "suspect (auto-increment?)", False: "logged"})
prog = stats.progression(sessions)
bodyweight = stats.bodyweight_exercises(sessions)
weighted = sorted(set(sessions["exercise"]) - set(bodyweight))
main_lifts = [e for e in stats.MAIN_LIFTS if e in weighted] or weighted
n_suspect = int(sessions["suspect"].sum())

with st.container(horizontal=True):
    st.metric("Workouts", workouts["day"].nunique() if not workouts.empty else sessions["day"].nunique(), border=True)
    st.metric("Exercises", sessions["exercise"].nunique(), border=True)
    st.metric("Total volume", f"{stats.clean(sessions)['volume_kg'].sum() / 1000:,.0f} t", border=True,
              help="Suspect sessions excluded.")
    st.metric("Suspect sessions", n_suspect, border=True,
              help="Accessory sessions whose weight looks auto-incremented by the app; excluded from records and trends.")
    st.metric("Last workout", f"{sessions['day'].max():%d %b %Y}", border=True)

section = st.segmented_control("Section", ["Progress", "Exercise detail", "Balance", "Workouts"], default="Progress",
                               key="strength_section", label_visibility="collapsed")

suspect_color = alt.Color("status:N", title=None, scale=alt.Scale(domain=["logged", "suspect (auto-increment?)"],
                                                                   range=["#1f77b4", "#d62728"]))

# --------------------------------------------------------------------------- progress
if section == "Progress":
    chosen = st.pills("Exercises", weighted, selection_mode="multi", default=main_lifts, key="strength_exercises")
    shown = stats.clean(sessions)
    shown = shown[shown["exercise"].isin(chosen or main_lifts)]
    with st.container(border=True):
        st.subheader("Estimated one-rep max")
        st.altair_chart(
            alt.Chart(shown).mark_line(point=True).encode(
                x=alt.X("day:T", title=None), y=alt.Y("e1rm_kg:Q", title="kg", scale=alt.Scale(zero=False)),
                color=alt.Color("exercise:N", title=None),
                tooltip=["day:T", "exercise:N", alt.Tooltip("e1rm_kg:Q", format=".1f"), "top_kg:Q"],
            ),
            alt="Estimated one-rep max per exercise over time",
        )
        explain(
            "Your estimated **one-rep max** (the heaviest single rep you could lift) per exercise and workout, "
            "from the Epley formula: weight × (1 + reps / 30), using sets of 1–10 reps. It puts a 5×5 at 80 kg "
            "and a 3×3 at 90 kg on one scale. Suspect (auto-incremented) sessions are left out here; see "
            "Exercise detail for them.",
            stats.insight(prog, sessions),
        )
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Volume per session")
        st.bar_chart(shown, x="day", y="volume_kg", color="exercise", alt="Tonnage per exercise per session")
        explain("**Tonnage** = sum of weight × reps over all sets. Volume is the main driver of muscle growth; "
                "a drop at the same weight usually means missed reps or skipped sets.")
    with right, st.container(border=True):
        st.subheader("Progression per exercise")
        st.dataframe(prog[prog["exercise"].isin(weighted)].round(1), hide_index=True,
                     alt="First, latest and best estimated 1RM per exercise")
        explain("Change in estimated 1RM from first to latest session, per month, suspect sessions excluded. "
                "Beginners on StrongLifts typically gain several kg/month on squat and deadlift, less on bench "
                "and press; progress slows with training age.")
    if bodyweight:
        with st.container(border=True):
            st.subheader("Bodyweight exercises")
            bw = sessions[sessions["exercise"].isin(bodyweight)]
            st.altair_chart(
                alt.Chart(bw).mark_line(point=True).encode(
                    x=alt.X("day:T", title=None), y=alt.Y("total_reps:Q", title="total reps per session"),
                    color=alt.Color("exercise:N", title=None), tooltip=["day:T", "exercise:N", "total_reps:Q", "sets:Q"]),
                alt="Total reps per session for bodyweight exercises",
            )
            explain("StrongLifts logs these (" + ", ".join(bodyweight) + ") at 0 kg, so a 1RM doesn't apply; "
                    "progress is **total reps per session**.")

# --------------------------------------------------------------------------- exercise detail
elif section == "Exercise detail":
    ex = st.selectbox("Exercise", weighted + bodyweight, index=(weighted + bodyweight).index("Squat") if "Squat" in weighted else 0,
                      key="strength_exercise")
    s = sessions[sessions["exercise"] == ex]
    ok = s[~s["suspect"]]
    with st.container(horizontal=True):
        st.metric("Sessions", len(s), border=True)
        st.metric("Heaviest top set", f"{ok['top_kg'].max():.1f} kg", border=True)
        st.metric("Best estimated 1RM", "–" if ok["e1rm_kg"].isna().all() else f"{ok['e1rm_kg'].max():.1f} kg", border=True)
        st.metric("All sets completed", f"{s['all_sets_done'].mean():.0%}", border=True,
                  help="Share of sessions where every set reached 5 reps.")
    with st.container(border=True):
        st.subheader("Top weight per session")
        st.altair_chart(
            alt.Chart(s).mark_circle(size=45).encode(
                x=alt.X("day:T", title=None), y=alt.Y("top_kg:Q", title="kg"), color=suspect_color,
                tooltip=["day:T", "top_kg:Q", "total_reps:Q", "all_sets_done:N", "status:N"]),
            alt=f"Top set weight per {ex} session, suspect sessions in red",
        )
        explain(
            "Heaviest weight of each session. **Red** = flagged as suspect: an accessory exercise in a long run "
            "of sessions that each went up (the app's automatic +2.5 kg) and ended far above your usual weight, "
            "or more than double the exercise's median. The five main lifts are never flagged. Flagged sessions "
            "are kept here but excluded from records, progression and the Statistics page."
        )
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Rep records")
        rr = stats.rep_records(sets, sessions, ex)
        if rr.empty:
            st.caption("No weighted sets.")
        else:
            st.dataframe(rr, hide_index=True, column_config={"day": st.column_config.DateColumn("date")},
                         alt="Heaviest weight per rep count")
        explain("The heaviest weight you've lifted for each number of reps (a heavier set at more reps also "
                "counts for fewer). Gaps between neighbouring rep counts show where a heavy single or triple "
                "would likely set a new record.")
    with right, st.container(border=True):
        st.subheader("Set completion per quarter")
        cq = stats.completion_by_quarter(sessions, ex)
        st.bar_chart(cq, x="quarter", y="completion", y_label="share of sessions with all sets done",
                     alt="Share of sessions with every set completed, per quarter")
        explain("How often you completed every set at 5+ reps. In StrongLifts, success means +2.5 kg next time; "
                "a falling completion rate means the weight has caught up with you and a deload is near.")
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Stalls, deloads and new bests")
        ev = stats.stall_deload_events(sessions, ex)
        if ev.empty:
            st.caption("No events.")
        else:
            st.altair_chart(
                alt.Chart(ev).mark_point(filled=True, size=70).encode(
                    x=alt.X("day:T", title=None), y=alt.Y("top_kg:Q", title="kg"),
                    shape=alt.Shape("event:N", title=None), color=alt.Color("event:N", title=None),
                    tooltip=["day:T", "event:N", "top_kg:Q"]),
                alt="Timeline of stalls, deloads and new bests",
            )
            st.caption(", ".join(f"{k}: {v}" for k, v in ev["event"].value_counts().items()))
        explain("**New best**: heavier than every session before. **Stall**: third session in a row with missed "
                "reps (StrongLifts' deload trigger). **Deload**: weight dropped 5%+ from the previous session, "
                "whether planned or after a break.")
    with right, st.container(border=True):
        st.subheader("Sessions at each weight")
        taw = stats.time_at_weight(sessions, ex)
        st.bar_chart(taw, x="top_kg", y="sessions", alt="Number of sessions spent at each top weight")
        explain("How many sessions you spent at each top weight. Tall bars are plateaus: weights you repeated "
                "many times before moving on.")

# --------------------------------------------------------------------------- balance
elif section == "Balance":
    bal = stats.lift_balance(sessions)
    with st.container(border=True):
        st.subheader("Lift ratios")
        if bal.empty:
            st.caption("Needs squat, bench, deadlift, overhead press and row.")
        else:
            chart = bal.melt(id_vars=["lift", "relative_to"], value_vars=["ratio", "typical"], var_name="kind")
            chart["pair"] = chart["lift"] + " / " + chart["relative_to"]
            st.altair_chart(
                alt.Chart(chart).mark_bar().encode(
                    y=alt.Y("pair:N", title=None), x=alt.X("value:Q", title="ratio"),
                    color=alt.Color("kind:N", title=None, scale=alt.Scale(domain=["ratio", "typical"], range=["#1f77b4", "#bbbbbb"])),
                    yOffset="kind:N", tooltip=["pair:N", "kind:N", alt.Tooltip("value:Q", format=".2f")]),
                alt="Your lift ratios compared with typical ratios",
            )
            st.dataframe(bal.round(2), hide_index=True, alt="Lift ratio table")
        explain(
            "Your best estimated 1RMs of the last 4 months (all-time where a lift wasn't trained recently), as "
            "ratios. Typical balanced recreational lifters: deadlift ≈ 1.2 × squat, bench ≈ 0.75 × squat, "
            "overhead press ≈ 0.65 × bench, row ≈ 0.9 × bench. More than 15% off is marked as a **lagging** lift: "
            "a hint where extra focus pays off (or where technique limits you)."
        )
    with st.container(border=True):
        st.subheader("Best estimated 1RM per year")
        c = stats.clean(sessions).dropna(subset=["e1rm_kg"])
        c = c[c["exercise"].isin(main_lifts)]
        yearly = c.assign(year=pd.to_datetime(c["day"]).dt.year.astype(str)).groupby(["year", "exercise"], as_index=False)["e1rm_kg"].max()
        st.bar_chart(yearly, x="year", y="e1rm_kg", color="exercise", stack=False, y_label="kg",
                     alt="Best estimated one-rep max per year for the main lifts")
        explain("The season best of each main lift per calendar year: the long view of whether you're stronger "
                "than in earlier years.")

# --------------------------------------------------------------------------- workouts
elif section == "Workouts":
    ws = stats.workout_stats(workouts)
    if not ws:
        st.caption("The export has no workout-level columns.")
        st.stop()
    with st.container(horizontal=True):
        st.metric("Workouts per week (last 90 days)", f"{ws['per_week_recent']:.1f}", border=True)
        st.metric("Median rest between workouts", f"{ws['median_rest_days']:.0f} day(s)", border=True)
        st.metric("Median workout length", f"{ws['median_duration_min']:.0f} min", border=True)
        st.metric("Years with workouts", len(ws["years"]), border=True)
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Workouts per month")
        st.bar_chart(stats.workouts_per_month(workouts), x="month", y="workouts", alt="StrongLifts workouts per month")
        explain("StrongLifts is designed for 3 workouts a week (~13 per month), alternating A and B with a rest "
                "day in between. Months well below that are where progress stalls or reverses.")
    with right, st.container(border=True):
        st.subheader("Workout A vs B")
        st.dataframe(ws["by_name"].round(0), hide_index=True, alt="Comparison of workout A and B")
        explain("Workout A is typically squat, bench press, barbell row; B is squat, overhead press, deadlift. "
                "Their volume differs because deadlift is 1×5 while the others are 5×5.")
    with st.container(border=True):
        st.subheader("Start time and duration")
        w = workouts.dropna(subset=["start_time"]).copy()
        w["hour"] = pd.to_datetime(w["start_time"], format="%H:%M", errors="coerce").dt.hour
        st.altair_chart(
            alt.Chart(w).mark_bar().encode(x=alt.X("hour:O", title="start hour"), y=alt.Y("count():Q", title="workouts")),
            alt="Number of workouts by start hour",
        )
        explain("When you usually lift. Consistent timing makes the habit stick; strength tends to peak in the "
                "late afternoon, but consistency matters more than the hour.")
