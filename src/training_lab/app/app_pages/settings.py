import pandas as pd
import streamlit as st

from training_lab import settings
from training_lab.app import setup
from training_lab.config import DATA_DIR, TOKEN_DIR

st.title("Settings")

# --------------------------------------------------------------------------- connections
with st.container(border=True):
    st.subheader("Garmin Connect")
    connected = setup.garmin_connect()
    if connected:
        from training_lab import refresh

        last = refresh.last_run()
        if last:
            st.caption(f"Last sync {pd.Timestamp(last['started']):%d %b %Y %H:%M} ({last['status']}).")
        setup.sync_now("settings_sync")
        st.caption("For a daily automatic sync, see `deploy/` in the README (systemd timer or Docker).")

with st.container(border=True):
    st.subheader("StrongLifts")
    setup.import_stronglifts("settings_stronglifts")
    if setup.DEMO:
        st.caption("Uploads are off in the demo.")

# --------------------------------------------------------------------------- preferences
s = settings.load()
with st.container(border=True):
    st.subheader("Preferences")
    with st.form("prefs", border=False):
        name = st.text_input("Your name", s["display_name"], key="pref_name", help="Shown in the Overview greeting.")
        strength_h = st.number_input("Default length of a StrongLifts workout (hours)", 0.25, 3.0,
                                     float(s["strength_default_hours"]), 0.05, key="pref_strength_h",
                                     help="Used when the export has no duration for a workout.")
        overlap = st.slider("Treat two activities as one double-recorded session when they overlap by at least",
                            0.1, 1.0, float(s["duplicate_min_overlap"]), 0.05, format="percent", key="pref_overlap",
                            help="Of the shorter one. Catches a ride saved by both Zwift and your watch. "
                                 "Applies at the next sync or rebuild.")
        generic = st.text_input("Generic names your watch gives such rides (comma-separated)",
                                ", ".join(s["generic_activity_names"]), key="pref_generic",
                                help="The kept copy takes the app's route name instead.")
        start = st.text_input("Download history from (YYYY-MM)", s["sync_start_month"], key="pref_start",
                              max_chars=7, help="Only used by the first sync.")
        saved = st.form_submit_button("Save", type="primary", icon=":material/save:")
    if saved:
        if not pd.Series([start]).str.fullmatch(r"\d{4}-(0[1-9]|1[0-2])").iloc[0]:
            st.error("Use the form YYYY-MM, for example 2024-01.")
        else:
            settings.save({"display_name": name.strip(), "strength_default_hours": strength_h,
                           "duplicate_min_overlap": overlap, "sync_start_month": start,
                           "generic_activity_names": [g.strip() for g in generic.split(",") if g.strip()]})
            st.cache_data.clear()
            st.toast("Settings saved", icon=":material/check:")
    if not setup.DEMO:
        setup.rebuild("settings_rebuild")
        st.caption("Rebuild applies changed settings to existing data without downloading anything.")

# --------------------------------------------------------------------------- where things are
with st.container(border=True):
    st.subheader("Your data")
    db = DATA_DIR / "training.duckdb"
    raw = setup.raw_summary()
    st.markdown(f"- Data folder: `{DATA_DIR}`\n"
                f"- Database: {db.stat().st_size / 1e6:,.0f} MB" if db.exists() else f"- Data folder: `{DATA_DIR}`")
    st.markdown(f"- Raw downloads kept: {raw['garmin_files']:,} Garmin files, {raw['stronglifts_files']} StrongLifts exports\n"
                f"- Garmin login token: `{TOKEN_DIR}`")
    st.caption("Everything is rebuilt from the raw downloads, so backing up the data folder is enough. "
               "Set TRAINING_LAB_DATA to keep it somewhere else.")
