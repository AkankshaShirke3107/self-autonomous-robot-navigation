"""Streamlit entrypoint for the Stage 8.1 Mine Inspection Dashboard.

Launch with:
    .\\venv\\Scripts\\streamlit.exe run frontend/app.py
"""

from pathlib import Path
import sys

# Ensure repository root is importable when invoked via `streamlit run frontend/app.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st

from frontend.components.shell import render_sidebar, render_top_header
from frontend.config import APP_TITLE
from frontend.views import (
    inspection_reports,
    live_monitoring,
    navigation_safety,
    overview,
    system_info,
)
from frontend.services.backend_service import ensure_session_initialized


def _inject_theme_css() -> None:
    css_path = Path(__file__).resolve().parent / "styles" / "theme.css"
    css = css_path.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_theme_css()
    ensure_session_initialized()

    active_page = render_sidebar()
    render_top_header(active_page)

    page_handlers = {
        "overview": overview.render,
        "live_monitoring": live_monitoring.render,
        "navigation_safety": navigation_safety.render,
        "inspection_reports": inspection_reports.render,
        "system_information": system_info.render,
    }
    page_handlers[active_page.key]()


if __name__ == "__main__":
    main()
