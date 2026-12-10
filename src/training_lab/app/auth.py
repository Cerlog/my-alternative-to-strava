"""Password gate for network (phone) mode.

Only active when the dashboard was started by `python -m training_lab.serve`
(TRAINING_LAB_LAN=1). On localhost nothing changes. This is a simple shared
password for a home network: Streamlit's st.login needs an external identity
provider, which is overkill for one person on their own Wi-Fi. Traffic on the LAN
is plain HTTP, so use it at home, not on public Wi-Fi.
"""

import hmac
import os

import streamlit as st


def require_password() -> None:
    if os.getenv("TRAINING_LAB_LAN") != "1":
        return
    expected = os.getenv("DASHBOARD_PASSWORD", "")
    if st.session_state.get("authenticated"):
        return
    st.title("Training lab")
    with st.form("login", border=True):
        entered = st.text_input("Password", type="password", key="login_password")
        submitted = st.form_submit_button("Open dashboard", type="primary", width="stretch")
    if submitted:
        if expected and hmac.compare_digest(entered.encode(), expected.encode()):
            st.session_state["authenticated"] = True
            st.rerun()
        st.error("Wrong password.")
    st.stop()
