"""Page 3: Navigation & Safety — Requested vs Safety-Approved Actions and Safety Logs."""

from html import escape
import streamlit as st

from frontend.components.shell import status_pill_html
from frontend.components.ui_blocks import render_data_table
from frontend.services.backend_service import (
    format_utc,
    get_latest_cycle,
    get_system_configs,
)


def render() -> None:
    latest = get_latest_cycle()
    if latest is None:
        st.info("No navigation cycle recorded yet.")
        return

    sd = latest.safety_decision
    a = latest.assessment
    obs = latest.observation
    safety_cfg = get_system_configs()["safety"]
    override_count = int(st.session_state.get("override_count", 0))
    ts_str = format_utc(a.timestamp)

    col_nav, col_saf = st.columns([1.0, 1.15], gap="medium")

    with col_nav:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="panel-header">
                  <span class="panel-title">Controller Request vs. Safety Authority</span>
                  <span>{status_pill_html('WARNING' if sd.overridden else 'NORMAL')}</span>
                </div>
                <div class="kv-row"><span class="kv-label">Active Controller</span><span class="kv-value">{escape(latest.controller_label)}</span></div>
                <div class="kv-row"><span class="kv-label">Requested Action (Unfiltered)</span><span class="kv-value">{escape(latest.requested_action_name)}</span></div>
                <div class="kv-row"><span class="kv-label">Executed Action (Safety-Approved)</span><span class="kv-value">{escape(latest.executed_action_name)}</span></div>
                <div class="kv-row"><span class="kv-label">Decision Timestamp</span><span class="kv-value num-mono">{escape(ts_str)}</span></div>
                """,
                unsafe_allow_html=True,
            )
            if sd.overridden:
                st.markdown(
                    f"""
                    <div class="override-banner">
                      <strong>Blocked Action Notice:</strong> Requested action
                      <strong>{escape(latest.requested_action_name)}</strong> was blocked by
                      <code>SafetyController</code> and replaced with <strong>{escape(latest.executed_action_name)}</strong>.<br/>
                      Reason: {escape(sd.reason)}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="safety-boundary-bar">
                      Requested action passed all Stage 7.1 safety checks without override.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with col_saf:
        with st.container(border=True):
            dist_txt = (
                f"{obs.ultrasonic_distance_cm:.1f} cm"
                if obs.ultrasonic_valid and obs.ultrasonic_distance_cm is not None
                else "Invalid / Unavailable"
            )
            left_txt = f"{obs.left_distance_cm:.1f} cm" if obs.left_distance_cm is not None else "Unmeasured (None)"
            right_txt = f"{obs.right_distance_cm:.1f} cm" if obs.right_distance_cm is not None else "Unmeasured (None)"

            estop_active = bool(st.session_state.get("estop_active", False))
            estop_txt = "ACTIVE (Latched)" if estop_active else "Cleared"
            st.markdown(
                f"""
                <div class="panel-header">
                  <span class="panel-title">SafetyController Monitoring</span>
                  <span>{status_pill_html('CRITICAL' if (a.overall_status == 'CRITICAL' or estop_active) else 'NORMAL')}</span>
                </div>
                <div class="metric-grid" style="grid-template-columns: repeat(3, 1fr); margin-bottom:0.7rem;">
                  <div class="metric-cell">
                    <div class="metric-label">Session Overrides</div>
                    <div class="metric-val">{override_count}</div>
                    <div class="metric-sub">Safety interventions</div>
                  </div>
                  <div class="metric-cell">
                    <div class="metric-label">Forward Distance</div>
                    <div class="metric-val" style="font-size:1.05rem;">{escape(dist_txt)}</div>
                    <div class="metric-sub">Stop &lt; {safety_cfg.obstacle_stop_distance_cm:.0f} cm</div>
                  </div>
                  <div class="metric-cell">
                    <div class="metric-label">Safety Layer</div>
                    <div class="metric-val" style="font-size:1.0rem;">ENFORCED</div>
                    <div class="metric-sub">E-Stop: {escape(estop_txt)}</div>
                  </div>
                </div>
                <div class="kv-row"><span class="kv-label">Override Reason (Latest)</span><span class="kv-value">{escape(sd.reason)}</span></div>
                <div class="kv-row"><span class="kv-label">Emergency Stop Status</span><span class="kv-value">{escape(estop_txt)}</span></div>
                <div class="kv-row"><span class="kv-label">Side Clearance (Left / Right)</span><span class="kv-value">{escape(left_txt)} / {escape(right_txt)}</span></div>
                <div class="kv-row"><span class="kv-label">Active Stage 7.1 Restrictions</span><span class="kv-value">No blind turns; no reverse; stop on invalid camera/US/stale</span></div>
                <div class="kv-row"><span class="kv-label">Low-Light Clearance Rule</span><span class="kv-value">Requires valid US &ge; {safety_cfg.caution_distance_cm:.0f} cm</span></div>
                """,
                unsafe_allow_html=True,
            )

    # Safety & Perception Event Log
    with st.container(border=True):
        st.markdown(
            """
            <div class="panel-header">
              <span class="panel-title">Safety & Perception Event Log</span>
              <span class="panel-meta">Actual cycle events (obstacles, blocked moves, sensor faults)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        events = list(st.session_state.get("event_log", ()))
        filter_types = sorted({ev.event_type for ev in events})
        selected_types = st.multiselect(
            "Filter event categories",
            options=filter_types,
            default=filter_types,
        )
        filtered = [ev for ev in events if ev.event_type in selected_types] if filter_types else []
        if not filtered:
            st.info("No matching events recorded in the current session.")
        else:
            render_data_table(
                ["Timestamp", "Event Type", "Severity", "Controller", "Requested", "Executed", "Message"],
                [
                    [
                        ev.timestamp_iso,
                        ev.event_type,
                        ev.severity,
                        ev.controller,
                        ev.requested_action,
                        ev.executed_action,
                        ev.summary,
                    ]
                    for ev in filtered
                ],
            )
