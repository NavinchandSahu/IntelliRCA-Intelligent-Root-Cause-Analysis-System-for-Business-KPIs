"""IntelliRCA - entry point.  Run with:  streamlit run app.py"""
import hmac

import streamlit as st

from core.config import get_settings
from core.db import get_engine
from ui import pages
from ui.theme import apply_theme, render_header

st.set_page_config(page_title="IntelliRCA", page_icon="📊", layout="wide")
settings = get_settings()
apply_theme()


def _password_ok() -> bool:
    """Optional shared-password gate (set APP_PASSWORD). Disabled when empty."""
    if not settings.app_password or st.session_state.get("authed"):
        return True
    render_header()
    pw = st.text_input("Password", type="password")
    if pw:
        if hmac.compare_digest(pw.encode(), settings.app_password.encode()):
            st.session_state["authed"] = True
            st.rerun()
        st.error("Incorrect password.")
    return False


if not _password_ok():
    st.stop()

try:
    engine = get_engine(settings.database_url)
except Exception as exc:  # noqa: BLE001
    st.error("Could not connect to the database. Check `DATABASE_URL` in your `.env` file "
             "(leave it unset to use the built-in SQLite file).")
    st.caption(f"{type(exc).__name__}")  # no connection string or password is shown
    st.stop()

pages.init_state(engine)
render_header()
page = st.radio("Navigation", pages.PAGES, horizontal=True, key="page", label_visibility="collapsed")

if page == pages.PAGE_HOME:
    pages.page_home()
elif page == pages.PAGE_GUIDE:
    pages.page_guide()
elif page == pages.PAGE_ANALYZE:
    pages.page_analyze(settings, engine)
elif page == pages.PAGE_HISTORY:
    pages.page_history(settings, engine)
elif page == pages.PAGE_COMPARE:
    pages.page_compare(settings, engine)
