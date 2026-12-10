import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from training_lab.app import data, metrics
from training_lab.app.data import EVENT_COLORS, explain
from training_lab.stats import events as ev

st.title("Journal")
st.caption("Log what the data can't know: illness, injuries, travel, races, holidays, stressful weeks. "
           "Events appear on the charts across the dashboard and are used to check the readiness score.")

events = data.events()

with st.container(border=True):
    st.subheader("Events")
    edited = st.data_editor(
        events, num_rows="dynamic", hide_index=True, key="events_editor",
        column_config={
            "date": st.column_config.DateColumn("from", required=True),
            "end_date": st.column_config.DateColumn("to", help="Leave empty for a single day."),
            "type": st.column_config.SelectboxColumn(options=ev.EVENT_TYPES, required=True, default="note"),
            "note": st.column_config.TextColumn(width="large"),
        },
        alt="Editable list of journal events",
    )
    if st.button("Save events", icon=":material/save:", key="save_events"):
        ev.save_events(edited)
        st.toast(f"Saved {len(edited.dropna(subset=['date']))} events", icon=":material/check:")
        st.rerun()
    explain(
        "Add a row per event: a start date, optional end date, a type and a short note, then **Save events** "
        "(stored in `data/raw/manual/events.csv`). Types used to test the readiness score as 'bad days': "
        + ", ".join(sorted(ev.BAD_DAY_TYPES)) + ". Tip: go back through the Health page's elevated episodes "
        "and resting-HR spikes and note what actually happened then."
    )

events = ev.load_events()
if events.empty:
    st.info("No events yet. Add some above.")
    st.stop()

# --------------------------------------------------------------------------- timeline
with st.container(border=True):
    st.subheader("Timeline")
    t = events.assign(end_plot=events["end_date"] + pd.Timedelta(days=1))
    scale = alt.Scale(domain=list(EVENT_COLORS), range=list(EVENT_COLORS.values()))
    st.altair_chart(
        alt.Chart(t).mark_bar(height=14, cornerRadius=3).encode(
            x=alt.X("date:T", title=None), x2="end_plot:T", y=alt.Y("type:N", title=None),
            color=alt.Color("type:N", scale=scale, legend=None), tooltip=["date:T", "end_date:T", "type:N", "note:N"]),
        alt="Timeline of journal events by type",
    )

# --------------------------------------------------------------------------- context per event
with st.container(border=True):
    st.subheader("What your data showed around each event")
    f = metrics.base_frames()
    base = f["rhr_base"].assign(day=lambda d: pd.to_datetime(d["day"])).set_index("day")
    load = f["load"].assign(day=lambda d: pd.to_datetime(d["day"])).set_index("day") if not f["load"].empty else pd.DataFrame()
    nights = f["sleep"][f["sleep"]["sleep_h"] >= 3].assign(day=lambda d: pd.to_datetime(d["day"])).set_index("day")
    rows = []
    for e in events.itertuples():
        before = slice(e.date - pd.Timedelta(days=7), e.date - pd.Timedelta(days=1))
        during = slice(e.date, e.end_date)
        after = slice(e.end_date + pd.Timedelta(days=1), e.end_date + pd.Timedelta(days=14))
        rows.append({
            "from": e.date, "type": e.type, "note": e.note,
            "RHR vs baseline during": base.loc[during, "deviation"].mean() if not base.empty else np.nan,
            "RHR days measured": int(base.loc[during, "deviation"].notna().sum()) if not base.empty else 0,
            "load 7 days before": load.loc[before, "load"].sum() if not load.empty else np.nan,
            "load 14 days after": load.loc[after, "load"].sum() if not load.empty else np.nan,
            "fitness change": (load["ctl"].asof(e.end_date + pd.Timedelta(days=14)) - load["ctl"].asof(e.date - pd.Timedelta(days=1)))
                              if not load.empty else np.nan,
            "HRV during": nights.loc[during, "hrv_ms"].mean() if not nights.empty else np.nan,
        })
    ctx = pd.DataFrame(rows).sort_values("from", ascending=False)
    st.dataframe(ctx.round({c: 1 for c in ctx.columns if c not in ("from", "type", "note")}), hide_index=True, column_config={"from": st.column_config.DateColumn()},
                 alt="Resting HR, training load, fitness and HRV around each event")
    explain(
        "For each event: resting HR vs your baseline **during** it (only well-measured days count), the training "
        "load in the **7 days before** (did hard training come first?), the load in the **14 days after** and the "
        "**fitness change** from the day before to 2 weeks after (what the event cost you), and overnight HRV "
        "during it. Empty cells mean the watch wasn't worn then. Over time this shows how your body signals "
        "illness, and how long you need to bounce back."
    )
