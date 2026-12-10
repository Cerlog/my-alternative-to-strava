import altair as alt
import pandas as pd
import streamlit as st

from training_lab.app import data
from training_lab.app.data import explain, with_events
from training_lab.stats import events as evstats
from training_lab.stats import cycling as cstats
from training_lab.stats import readiness as rstats
from training_lab.stats import wellness as stats

st.title("Health")

well = data.wellness()
if well.dropna(subset=["resting_hr"]).empty:
    st.info("No resting heart rate data yet. Run the ingest, and wear the watch during the day (ideally at night too).",
            title="No wellness data")
    st.stop()

base = stats.rhr_baseline(well)
quality = stats.rhr_quality(well)
load = cstats.training_load_model(data.all_activities())  # all sports' Garmin load
episodes = stats.elevated_episodes(base, load)

# --------------------------------------------------------------------------- status
status = stats.latest_status(base)
show = {"ok": st.success, "watch": st.warning, "warning": st.error, "no_data": st.info}
show[status["level"]](status["detail"], title=status["headline"], icon=":material/monitor_heart:")

with st.container(horizontal=True):
    reliable = base.dropna(subset=["baseline"])
    st.metric("Current baseline", "–" if reliable.empty else f"{reliable['baseline'].iloc[-1]:.0f} bpm", border=True)
    st.metric("Well-measured days", f"{len(base)}", border=True,
              help=f"Days worn at least {stats.MIN_WEAR_HOURS} h. {len(quality)} days have some resting HR.")
    st.metric("Lowest resting HR", f"{base['resting_hr'].min():.0f} bpm", border=True)
    st.metric("Warning episodes", int((episodes["severity"] == "warning").sum()) if not episodes.empty else 0, border=True)

# --------------------------------------------------------------------------- readiness
sleep = data.sleep()
ready = rstats.daily_readiness(base, sleep, well, load)
with st.container(border=True):
    st.subheader("Readiness")
    if ready.empty:
        st.caption("Needs at least one day with a reliable resting HR, HRV or sleep.")
    else:
        last = ready.iloc[-1]
        with st.container(horizontal=True):
            st.metric(f"Latest readiness ({pd.Timestamp(last['day']):%d %b %Y})", f"{last['score']:.0f} / 100", border=True,
                      help=f"{last['components']} of 5 signals available that day.")
            st.metric("Level", str(last["level"]).title(), border=True)
            st.metric("What pulled it down", last["notes"], border=True)
        st.altair_chart(with_events(
            alt.Chart(ready).mark_circle(size=60).encode(
                x=alt.X("day:T", title=None), y=alt.Y("score:Q", title="readiness", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("level:N", title=None, scale=alt.Scale(domain=["ready", "caution", "recover"],
                                                                        range=["#2ca02c", "#ff7f0e", "#d62728"])),
                tooltip=["day:T", "score:Q", "level:N", "notes:N", "components:Q"],
            ), ready["day"]),
            alt="Daily readiness score",
        )
    explain(
        "Your own readiness score (Garmin's isn't available on the Fenix 6X). It starts at 100 and loses "
        "points only where a signal is worse than **your** normal:\n"
        "- resting HR above baseline: 4 points per bpm (max 40);\n"
        "- overnight HRV below its baseline: 1 point per % (max 25);\n"
        "- last night's sleep: score below 75 or under 7 h (max 25);\n"
        "- yesterday's stress above 40 (max 15);\n"
        "- training fatigue: form below −25% of fitness (max 20).\n\n"
        "**≥ 75 ready**, 50–74 caution, < 50 recover. Hover a dot to see what pulled it down. Days with "
        "few signals (see 'components') are less certain. The weights are judgement calls, set in "
        "`stats/readiness.py`. It only appears on days the watch measured you, so overnight wear fills it in.",
    )

# --------------------------------------------------------------------------- readiness check
with st.container(border=True):
    st.subheader("Does the readiness score work for you?")
    check = evstats.readiness_validation(ready, data.events(), data.rides())
    if check["ride_n"]:
        st.scatter_chart(check["pairs"], x="readiness", y="ef_vs_normal", x_label="readiness that morning",
                         y_label="ride efficiency vs your normal (%)", alt="Readiness against same-day ride efficiency")
    explain(
        "Two checks of whether the score predicts anything:\n"
        "1. **Bad days you logged** (illness, injury, stress, alcohol, poor sleep on the Journal page): readiness "
        "in the 3 days before and during them should be lower than on other days, and ideally drop below 75 "
        "before they start.\n"
        "2. **Ride quality**: readiness that morning vs that ride's efficiency (NP / HR) compared with your rolling "
        "60-day normal. If the score works, high readiness should go with better-than-usual rides (positive ρ).\n\n"
        "With few measured days these checks are weak; they get stronger as you log events and wear the watch.",
        evstats.validation_sentence(check),
    )

# --------------------------------------------------------------------------- RHR chart
with st.container(border=True):
    st.subheader("Resting heart rate vs your baseline")
    qcolor = alt.Color("quality:N", title="measurement",
                       scale=alt.Scale(domain=["reliable (8 h+)", "usable", "too short"],
                                       range=["#1f77b4", "#7fb3d5", "#cccccc"]))
    points = alt.Chart(quality).mark_circle(size=35).encode(
        x=alt.X("day:T", title=None), y=alt.Y("resting_hr:Q", title="bpm", scale=alt.Scale(zero=False)),
        color=qcolor, tooltip=["day:T", "resting_hr:Q", alt.Tooltip("worn_h:Q", format=".1f", title="hours worn")],
    )
    layers = [points]
    if base["baseline"].notna().any():
        b = base.dropna(subset=["baseline"])
        layers.insert(0, alt.Chart(b).mark_area(opacity=0.15, color="green").encode(
            x="day:T", y="baseline:Q", y2="threshold:Q"))
        layers.append(alt.Chart(b).mark_line(color="green").encode(x="day:T", y="baseline:Q"))
        flagged = base[base["elevated"]]
        if not flagged.empty:
            layers.append(alt.Chart(flagged).mark_point(shape="triangle-up", size=120, color="crimson", filled=True)
                          .encode(x="day:T", y="resting_hr:Q", tooltip=["day:T", "resting_hr:Q", "deviation:Q"]))
    st.altair_chart(with_events(alt.layer(*layers), quality["day"]), alt="Daily resting heart rate with personal baseline and alert band")
    explain(
        "Each dot is Garmin's resting heart rate for a day. The **green line** is your personal baseline "
        f"(median of the previous {stats.BASELINE_DAYS} days) and the **green band** reaches up to the "
        f"alert threshold: baseline + {stats.ELEVATED_BPM} bpm, or more if your readings are naturally "
        "jumpy. **Red triangles** are days above it.\n\n"
        "**Why it matters:** infection, overreaching, poor sleep, alcohol, heat and dehydration all "
        "raise resting HR, often 1–3 days before you feel ill. Two or more elevated days in a row is "
        "the signal to take seriously; one high day is often just a stressful day.\n\n"
        "**Dot colours = how trustworthy the day is.** You don't wear the watch at night, so Garmin's "
        "'resting' HR comes from your calmest 30 minutes of wear. On short-wear days (grey) that isn't "
        f"real rest (median ~67 bpm vs ~54 bpm on 8 h+ days), so only days worn {stats.MIN_WEAR_HOURS} h+ "
        "count for the baseline and alerts. **Wearing the watch overnight** would make this far more "
        "reliable, since sleeping HR is the gold standard for this kind of monitoring.",
        stats.insight_rhr(base, episodes),
    )

# --------------------------------------------------------------------------- episodes
with st.container(border=True):
    st.subheader("Elevated episodes")
    if episodes.empty:
        st.caption("No elevated days among your well-measured days.")
    else:
        st.dataframe(
            episodes.assign(start=episodes["start"].dt.date, end=episodes["end"].dt.date).round(1),
            hide_index=True,
            column_config={
                "peak_bpm_over": st.column_config.NumberColumn("peak above baseline", format="+%.0f bpm"),
                "load_before": st.column_config.NumberColumn("training load 2 days before", format="%.0f"),
            },
            alt="Episodes of elevated resting heart rate",
        )
    explain(
        "Runs of elevated days, newest first. **watch** = one day; **warning** = two or more days, or "
        "one day 8+ bpm above baseline. The training load in the two days before helps tell causes "
        "apart: high load before → probably training fatigue; little or no load → more likely illness, "
        "stress, poor sleep or alcohol. Compare these dates with what you remember: that's the best "
        "way to learn how your body signals getting sick."
    )

# --------------------------------------------------------------------------- training vs RHR
with st.container(border=True):
    st.subheader("Does training raise your resting HR?")
    link = stats.load_vs_rhr(base, load)
    if link["n"] < 10:
        st.caption("Needs at least 10 well-measured days with a baseline.")
    else:
        b = base.dropna(subset=["deviation"]).copy()
        l = load.assign(day=pd.to_datetime(load["day"])).set_index("day")["load"]
        b["load_yesterday"] = l.reindex(b["day"] - pd.Timedelta(days=1)).fillna(0).to_numpy()
        st.scatter_chart(b, x="load_yesterday", y="deviation", x_label="training load yesterday",
                         y_label="RHR vs baseline (bpm)", alt="Next-day resting HR deviation against training load")
    explain(
        "Each dot is a day: yesterday's training load (all sports) against how far today's resting HR "
        "was from your baseline. A hard session normally raises next-day RHR a little while you "
        "recover; if hard days push it up a lot, recovery is lagging. **Spearman** correlation runs "
        "from −1 to +1; around ±0.1 means no real link.",
        stats.insight_load(link),
    )

# --------------------------------------------------------------------------- sleep
nights = rstats.main_sleep(sleep)
with st.container(border=True):
    st.subheader("Sleep")
    if nights.empty:
        st.caption("No sleep recorded: wear the watch at night to track sleep.")
    else:
        with st.container(horizontal=True):
            st.metric("Nights recorded", len(nights), border=True)
            st.metric("Median sleep", f"{nights['sleep_h'].median():.1f} h", border=True)
            st.metric("Median sleep score", f"{nights['score'].median():.0f}", border=True)
            st.metric("Sleeping resting HR", f"{nights['sleep_rhr'].median():.0f} bpm", border=True,
                      help="Measured during sleep: the most reliable resting HR you have.")
        stages = nights.melt(id_vars=["day"], value_vars=["deep_h", "light_h", "rem_h", "awake_h"],
                             var_name="stage", value_name="hours")
        stages["stage"] = stages["stage"].str.replace("_h", "")
        st.altair_chart(
            alt.Chart(stages).mark_bar().encode(
                x=alt.X("day:T", title=None), y=alt.Y("hours:Q", title="hours"),
                color=alt.Color("stage:N", title=None, sort=["deep", "light", "rem", "awake"],
                                scale=alt.Scale(domain=["deep", "light", "rem", "awake"],
                                                range=["#1f3b73", "#6baed6", "#9e66ab", "#f2b134"])),
                tooltip=["day:T", "stage:N", alt.Tooltip("hours:Q", format=".1f")],
            ),
            alt="Sleep stages per night",
        )
        explain(
            "One bar per night, split into sleep stages:\n"
            "- **deep**: physical recovery, growth hormone release; most of it early in the night;\n"
            "- **light**: most of the night; transitions between stages;\n"
            "- **REM**: dreaming, memory and learning; mostly in the last hours, so short nights cut it first;\n"
            "- **awake**: brief wakings are normal.\n\n"
            "Adults generally need 7–9 h. Wrist-based stage detection is an estimate; trends over many "
            "nights are more meaningful than any single night's split. Naps (< 3 h) are excluded.",
            rstats.sleep_insight(sleep),
        )

        nightly = nights.melt(id_vars=["day"], value_vars=["sleep_rhr", "hrv_ms", "respiration", "spo2"],
                              var_name="metric", value_name="value").dropna()
        labels = {"sleep_rhr": "sleeping resting HR (bpm)", "hrv_ms": "overnight HRV (ms)",
                  "respiration": "respiration (breaths/min)", "spo2": "SpO2 (%)"}
        nightly["metric"] = nightly["metric"].map(labels)
        st.altair_chart(
            alt.Chart(nightly).mark_line(point=True).encode(
                x=alt.X("day:T", title=None), y=alt.Y("value:Q", title=None, scale=alt.Scale(zero=False)),
                row=alt.Row("metric:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left")),
            ).properties(height=110).resolve_scale(y="independent"),
            alt="Overnight resting HR, HRV, respiration and SpO2 per night",
        )
        explain(
            "The overnight signals, which are the best early-warning signs of illness:\n"
            "- **sleeping resting HR** rises 3–10 bpm when you're fighting something off;\n"
            "- **HRV** (beat-to-beat variation) drops with illness, stress, alcohol and fatigue; higher "
            "than *your* normal is good, and only your own trend matters;\n"
            "- **respiration rate** rising by 1–2 breaths/min overnight is one of the earliest signs of "
            "respiratory infection;\n"
            "- **SpO2** (blood oxygen) is normally 95–100% awake and can dip in sleep; wrist sensors read "
            "low and noisy, so only look at sustained drops.\n\n"
            "When two of these move the wrong way on the same night, take it seriously.",
            rstats.sleep_vs_training(sleep, load),
        )

# --------------------------------------------------------------------------- stress / body battery / intensity
left, right = st.columns(2)
with left, st.container(border=True):
    st.subheader("Stress")
    s = well.dropna(subset=["stress_avg"])
    s = s[s["worn_min"].fillna(0) >= stats.MIN_WEAR_HOURS * 60]
    if s.empty:
        st.caption("No well-measured stress days.")
    else:
        weekly = s.set_index(pd.to_datetime(s["day"]))["stress_avg"].resample("W-MON", label="left", closed="left").median().dropna()
        st.line_chart(weekly, y_label="average stress (0–100)", alt="Weekly median of daily average stress")
    explain(
        "Garmin's stress score (0–100) comes from heart-rate variability while you're still: 0–25 "
        "rest, 26–50 low, 51–75 medium, 76–100 high. It reflects *physiological* stress, so illness, "
        "poor sleep, alcohol and hard training raise it as well as a busy day. Shown as a weekly "
        f"median of days worn {stats.MIN_WEAR_HOURS} h+. A week-long rise together with elevated resting "
        "HR is a stronger illness/overreaching signal than either alone."
    )

with right, st.container(border=True):
    st.subheader("Intensity minutes per week")
    im = stats.weekly_intensity_minutes(well)
    if im.empty:
        st.caption("No intensity minutes.")
    else:
        st.bar_chart(im, x="week", y=["moderate", "vigorous"], y_label="minutes",
                     alt="Weekly moderate and vigorous intensity minutes")
        recent = im.tail(4)["total"].mean()
        st.caption(f"Last 4 weeks: {recent:.0f} WHO-weighted min/week (target 150).")
    explain(
        "Minutes of moderate and vigorous activity per week, as recorded by the watch. The WHO "
        "recommends at least **150 minutes** of moderate activity a week, where a vigorous minute "
        "counts double. Only counts time the watch was worn, so rides on a watch-less day are missing."
    )

bb = well.dropna(subset=["bb_max"])
if not bb.empty:
    with st.container(border=True):
        st.subheader("Body Battery")
        st.altair_chart(
            alt.Chart(bb).mark_bar(opacity=0.6).encode(
                x=alt.X("day:T", title=None), y=alt.Y("bb_min:Q", title="Body Battery"), y2="bb_max:Q",
                tooltip=["day:T", "bb_min:Q", "bb_max:Q", "bb_charged:Q", "bb_drained:Q"]),
            alt="Daily Body Battery range",
        )
        explain(
            "Each bar spans the day's lowest to highest Body Battery (0–100), Garmin's energy estimate "
            "from HRV, stress and activity. It mostly recharges during sleep, so without overnight wear "
            "the top of the bar stays low and this chart says little; it becomes useful once you wear "
            "the watch at night."
        )
