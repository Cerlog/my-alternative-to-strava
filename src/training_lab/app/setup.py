"""Setup building blocks shared by the Welcome, Settings and Data pages: connect Garmin,
sync, import StrongLifts and rebuild. All of it runs locally; credentials go straight to Garmin."""

import contextlib
import io
import os
import re

import streamlit as st

from training_lab.config import RAW_DIR

DEMO = os.getenv("TRAINING_LAB_DEMO") == "1"


def demo_note() -> None:
    st.info("This is the demo with a fictional athlete. Run your own copy to connect Garmin and import data: "
            "see the README.", title="Demo mode", icon=":material/science:")


def garmin_connect() -> bool:
    """Connection status plus a login form (with an MFA step). Returns True when connected."""
    from garminconnect import GarminConnectAuthenticationError, GarminConnectConnectionError

    from training_lab.ingest import garmin_auth

    if DEMO:
        demo_note()
        return False
    if garmin_auth.is_connected():
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(":green-badge[:material/check_circle: Connected to Garmin Connect]")
            if st.button("Disconnect", icon=":material/link_off:", key="garmin_disconnect", type="tertiary"):
                garmin_auth.disconnect()
                st.rerun()
        return True

    if "garmin_mfa" in st.session_state:
        with st.form("garmin_mfa_form", border=True):
            st.markdown("Garmin sent you a verification code.")
            code = st.text_input("Verification code", key="garmin_mfa_code", max_chars=10)
            ok = st.form_submit_button("Verify", type="primary", icon=":material/verified:")
        if ok:
            try:
                garmin_auth.finish_login(st.session_state.pop("garmin_mfa"), code)
                st.rerun()
            except Exception as e:  # noqa: BLE001 - any failure: start over with the password
                st.session_state.pop("garmin_mfa", None)
                st.error(f"Verification failed ({type(e).__name__}). Please log in again.")
        return False

    with st.form("garmin_login_form", border=True):
        st.markdown("**Connect Garmin Connect**  \n:gray[Your password goes only to Garmin and is not stored; "
                    "the app keeps Garmin's login token on this computer.]")
        email = st.text_input("Email", key="garmin_email", autocomplete="email")
        password = st.text_input("Password", type="password", key="garmin_password")
        ok = st.form_submit_button("Connect", type="primary", icon=":material/link:")
    if ok:
        if not email or not password:
            st.warning("Enter your Garmin email and password.")
            return False
        try:
            with st.spinner("Logging in to Garmin…"):
                state = garmin_auth.start_login(email, password)
        except GarminConnectAuthenticationError:
            st.error("Garmin did not accept that email and password.")
            return False
        except GarminConnectConnectionError as e:
            st.error(f"Could not reach Garmin: {e}")
            return False
        if state is not None:
            st.session_state["garmin_mfa"] = state
        st.rerun()
    return False


def sync_now(key: str, label: str = "Sync now", first: bool = False) -> None:
    """Fetch new Garmin data and rebuild, showing progress. `first` explains the longer first run."""
    from training_lab import refresh

    if DEMO:
        return
    if not st.button(label, icon=":material/sync:", key=key, type="primary"):
        return
    buf = io.StringIO()
    msg = ("Downloading your Garmin history: the first sync can take 10–30 minutes…" if first
           else "Fetching new Garmin data and rebuilding tables…")
    with st.status(msg, expanded=True) as status:
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                code = refresh.run(details=True, notify=not first)
            st.code(buf.getvalue() or "(no output)", language=None)
            if code == 0:
                status.update(label="Sync done", state="complete")
                st.cache_data.clear()
            else:
                status.update(label="Garmin login needed: connect again on the Settings page", state="error")
        except Exception as e:  # noqa: BLE001 - show the failure here instead of crashing the page
            st.code(buf.getvalue())
            status.update(label=f"Sync failed: {type(e).__name__}: {e}", state="error")


def import_stronglifts(key: str) -> None:
    """Upload a StrongLifts export CSV into data/raw/stronglifts and rebuild the strength tables."""
    from training_lab.db import connect
    from training_lab.transform.stronglifts import STRONGLIFTS_DIR, build_stronglifts

    if DEMO:
        return
    up = st.file_uploader("StrongLifts export (CSV)", type=["csv"], key=key,
                          help="In the StrongLifts app: Settings → Export data. Re-upload anytime; newer exports "
                               "replace older ones with the same name.")
    if up is None or st.session_state.get(f"{key}_done") == up.file_id:
        return
    name = re.sub(r"[^A-Za-z0-9._-]", "_", up.name)
    STRONGLIFTS_DIR.mkdir(parents=True, exist_ok=True)
    (STRONGLIFTS_DIR / name).write_bytes(up.getvalue())
    with connect() as con:
        tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
        if "activities" not in tables:  # first data ever (no Garmin): create every table, most of them empty
            from training_lab.transform.__main__ import BUILDERS

            for _, build in BUILDERS:
                build(con)
        else:
            build_stronglifts(con)
        n = con.execute("SELECT count(*) FROM stronglifts_workouts").fetchall()[0][0]
    st.session_state[f"{key}_done"] = up.file_id
    st.cache_data.clear()
    st.success(f"Imported {name}: {n} workouts in total.", icon=":material/check:")


def rebuild(key: str) -> None:
    """Rebuild every table from data/raw (no download), e.g. after changing settings."""
    from training_lab.db import connect
    from training_lab.transform.__main__ import BUILDERS

    if not st.button("Rebuild tables", icon=":material/autorenew:", key=key):
        return
    with st.spinner("Rebuilding from the raw files…"), connect() as con:
        for _, build in BUILDERS:
            build(con)
    st.cache_data.clear()
    st.toast("Tables rebuilt", icon=":material/check:")


def raw_summary() -> dict[str, int]:
    """How many raw files of each kind exist (for the Welcome/Settings status)."""
    g = RAW_DIR / "garmin"
    return {"garmin_files": sum(1 for _ in g.rglob("*.json*")) if g.exists() else 0,
            "stronglifts_files": len(list((RAW_DIR / "stronglifts").glob("*.csv"))) if (RAW_DIR / "stronglifts").exists() else 0}
