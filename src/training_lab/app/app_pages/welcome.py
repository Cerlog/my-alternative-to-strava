import streamlit as st

from training_lab.app import setup
from training_lab.ingest import garmin_auth

st.title("Welcome to Training lab")
st.markdown("Your own training log and analysis: every ride, run and lifting session, weekly and monthly "
            "summaries, fitness and recovery trends. Everything runs on this computer; your data never leaves it.")

with st.container(border=True):
    st.subheader(":material/counter_1: Connect Garmin Connect")
    connected = setup.garmin_connect()

with st.container(border=True):
    st.subheader(":material/counter_2: Download your history")
    if connected:
        st.caption("Downloads activities, per-second ride data, wellness and sleep since the month set in Settings "
                   "(default January 2024). Later syncs only fetch what's new and take about a minute.")
        setup.sync_now("welcome_sync", "Start first sync", first=True)
    else:
        st.caption("Available once Garmin is connected.")

with st.container(border=True):
    st.subheader(":material/counter_3: Optional: add StrongLifts workouts")
    setup.import_stronglifts("welcome_stronglifts")

if setup.raw_summary()["garmin_files"] or setup.raw_summary()["stronglifts_files"]:
    if st.button("Open my dashboard", type="primary", icon=":material/arrow_forward:", key="welcome_open"):
        st.rerun()

with st.expander("Just want to look around first?", icon=":material/science:"):
    st.markdown("Start the app with a fictional athlete's data instead (nothing is downloaded):")
    st.code("uv run python -m training_lab.demo --serve", language="bash")
    if not garmin_auth.is_connected():
        st.caption("Prefer a terminal login? `uv run python -m training_lab.ingest.garmin_auth` does the same as step 1.")
