"""Shared application shell: sidebar navigation and compact top header."""

from html import escape
from textwrap import dedent
import streamlit as st

from frontend.config import APP_SUBTITLE, APP_TITLE, APP_VERSION, PAGES, PageSpec
from frontend.services.backend_service import (
    format_utc,
    get_latest_cycle,
    get_scenario_catalog,
    step_inspection_cycle,
)


_BRAND_SVG = '<svg width="30" height="30" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg"><rect x="2" y="2" width="24" height="24" rx="4" fill="#17365D"/><path d="M8 18L11.5 9.5H16.5L20 18" stroke="#FFFFFF" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/><circle cx="14" cy="14" r="2.2" fill="#FFFFFF"/><path d="M6.5 21H21.5" stroke="#9DB4CE" stroke-width="1.4" stroke-linecap="round"/></svg>'


def render_status_pill(label: str, style_key: str) -> str:
    """Return HTML for a compact evidence-based status badge."""
    return f'<span class="status-pill pill-{escape(style_key)}">{escape(label)}</span>'


def status_pill_html(status: str) -> str:
    """Map an inspection/sensor status token into a status pill HTML span."""
    from frontend.config import STATUS_STYLE_KEY

    key = STATUS_STYLE_KEY.get(status, "unknown")
    return render_status_pill(status, key)


def render_sidebar() -> PageSpec:
    """Render the industrial navigation sidebar and return the active PageSpec."""
    latest = get_latest_cycle()
    page_titles = [p.title for p in PAGES]
    page_by_title = {p.title: p for p in PAGES}
    page_by_key = {p.key: p for p in PAGES}
    current_key = st.session_state.get("active_page", "overview")
    if "nav_radio" not in st.session_state or st.session_state.get("_nav_synced_key") != current_key:
        st.session_state["nav_radio"] = page_by_key[current_key].title
        st.session_state["_nav_synced_key"] = current_key

    with st.sidebar:
        st.markdown(
            f'<div class="brand-box">{_BRAND_SVG}<div><div class="brand-title">{escape(APP_TITLE)}</div><div class="brand-sub">{escape(APP_SUBTITLE)}</div></div></div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-label">Navigation</div>', unsafe_allow_html=True)
        selected_title = st.radio(
            "Navigation",
            options=page_titles,
            key="nav_radio",
            label_visibility="collapsed",
        )
        active_spec = page_by_title[selected_title]
        st.session_state["active_page"] = active_spec.key
        st.session_state["_nav_synced_key"] = active_spec.key

        st.markdown('<div class="sidebar-section-label">Simulation Controls</div>', unsafe_allow_html=True)
        ctrl_options = {"rule_based": "Rule-Based Baseline", "ppo": "PPO Policy (Tuned 50k)"}
        st.selectbox(
            "Navigation Controller",
            options=list(ctrl_options.keys()),
            format_func=lambda k: ctrl_options[k],
            key="controller_mode",
        )

        feed_options = ["Live Simulation Pipeline", "Deterministic Scenarios"]
        chosen_feed = st.selectbox(
            "Observation Source",
            options=feed_options,
            key="feed_source",
        )

        if chosen_feed == "Deterministic Scenarios":
            catalog = get_scenario_catalog()
            keys = list(catalog.keys())
            if st.session_state.get("selected_scenario") not in keys:
                st.session_state["selected_scenario"] = keys[0]
            st.selectbox("Scenario Input", options=keys, key="selected_scenario")

        st.checkbox(
            "Append to history JSON",
            key="save_history_enabled",
            help="When checked, manual refreshes append Stage 6 reports to logs/inspection_history.json.",
        )

        if st.button("Acquire Inspection Cycle", type="primary", width="stretch"):
            step_inspection_cycle()

        src_status = "SIMULATED READY" if latest is not None else "IDLE"
        st.markdown(
            f"""
            <div class="sidebar-footer">
              <div class="sidebar-kv"><span class="k">Operating Mode</span><span class="v">SIMULATION</span></div>
              <div class="sidebar-kv"><span class="k">Hardware Link</span><span class="v">DISABLED</span></div>
              <div class="sidebar-kv"><span class="k">Motors</span><span class="v">DISARMED</span></div>
              <div class="sidebar-kv"><span class="k">Feed Status</span><span class="v">{escape(src_status)}</span></div>
              <div class="sidebar-kv"><span class="k">App Version</span><span class="v">{escape(APP_VERSION)}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return active_spec


def render_top_header(page: PageSpec) -> None:
    """Render compact page header with mode badge, inspection status, and timestamp."""
    latest = get_latest_cycle()
    overall = latest.assessment.overall_status if latest is not None else "INSUFFICIENT DATA"
    ts_str = format_utc(latest.assessment.timestamp) if latest is not None else "No cycle recorded"

    st.markdown(
        f"""
        <div class="top-header">
          <div class="top-header-left">
            <h1>{escape(page.title)}</h1>
            <p>{escape(page.description)}</p>
          </div>
          <div class="top-header-right">
            <span class="mode-chip">SIMULATION MODE</span>
            {status_pill_html(overall)}
            <span class="timestamp-chip">{escape(ts_str)}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    err = st.session_state.get("last_error")
    if err:
        st.error(err)
