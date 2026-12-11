"""Page 1: Overview — operational inspection summary, camera & sensors, and recent events."""

from html import escape
import streamlit as st

from frontend.components.shell import status_pill_html
from frontend.components.ui_blocks import render_camera_panel, render_data_table
from frontend.services.backend_service import (
    format_utc,
    get_latest_cycle,
    get_system_configs,
)
from python.inspection.assessment_engine import PERMANENT_LIMITATION_STATEMENT


def render() -> None:
    latest = get_latest_cycle()
    if latest is None:
        st.info("No inspection cycle recorded yet. Use 'Acquire Inspection Cycle' in the sidebar.")
        return

    a = latest.assessment
    obs = latest.observation
    sd = latest.safety_decision
    cfgs = get_system_configs()
    hw_mode_label = "SIMULATION (Hardware Disabled)" if not cfgs["hardware"].enabled else "HARDWARE ENABLED"
    ts_str = format_utc(a.timestamp)

    # A. Inspection status strip (single restrained horizontal summary panel)
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="panel-header">
              <span class="panel-title">Inspection State Summary</span>
              <span class="panel-meta">Report ID: <span class="num-mono">{escape(latest.report.report_id)}</span></span>
            </div>
            <div class="metric-grid">
              <div class="metric-cell">
                <div class="metric-label">Overall Inspection Status</div>
                <div style="margin-top:0.2rem;">{status_pill_html(a.overall_status)}</div>
                <div class="metric-sub">Reliability: {escape(a.reliability.overall_certainty)}</div>
              </div>
              <div class="metric-cell">
                <div class="metric-label">Operating Mode</div>
                <div class="metric-val" style="font-size:1.0rem;">{escape(hw_mode_label)}</div>
                <div class="metric-sub">Source: {escape(latest.sensor_reading.source_label)}</div>
              </div>
              <div class="metric-cell">
                <div class="metric-label">Navigation Controller</div>
                <div class="metric-val" style="font-size:1.0rem;">{escape(latest.controller_label)}</div>
                <div class="metric-sub">Safety layer active</div>
              </div>
              <div class="metric-cell">
                <div class="metric-label">Latest Inspection Timestamp</div>
                <div class="metric-val num-mono" style="font-size:0.95rem;">{escape(ts_str)}</div>
                <div class="metric-sub">Skew: {f'{obs.sensor_time_skew_s:.3f} s' if obs.sensor_time_skew_s is not None else 'N/A'}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # B. Main monitoring area (2-column layout: large camera left, sensors + navigation right)
    col_main, col_sec = st.columns([1.45, 1.0], gap="medium")

    with col_main:
        with st.container(border=True):
            render_camera_panel(latest, large=True)
            st.markdown(
                f"""
                <div class="safety-boundary-bar">
                  <strong>Visual Assessment:</strong> {escape('; '.join(a.visual.notes))}
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_sec:
        with st.container(border=True):
            dist_txt = (
                f"{a.obstacle.distance_cm:.1f} cm"
                if a.obstacle.valid and a.obstacle.distance_cm is not None
                else "Unavailable"
            )
            amb_txt = (
                f"{a.temperature.ambient_temp_c:.2f} °C"
                if a.temperature.valid and a.temperature.ambient_temp_c is not None
                else "Unavailable"
            )
            obj_txt = (
                f"{a.temperature.object_temp_c:.2f} °C"
                if a.temperature.valid and a.temperature.object_temp_c is not None
                else "Unavailable"
            )
            st.markdown(
                f"""
                <div class="panel-header">
                  <span class="panel-title">Forward & Thermal Sensors</span>
                  <span>{status_pill_html(a.obstacle.status)}</span>
                </div>
                <div class="metric-grid" style="grid-template-columns: repeat(2, minmax(120px, 1fr));">
                  <div class="metric-cell">
                    <div class="metric-label">Forward Ultrasonic</div>
                    <div class="metric-val">{escape(dist_txt)}</div>
                    <div class="metric-sub">{'Valid & fresh' if (a.obstacle.valid and not a.obstacle.stale) else ('Stale' if a.obstacle.stale else 'Invalid / Missing')}</div>
                  </div>
                  <div class="metric-cell">
                    <div class="metric-label">GY-906 Object Temp</div>
                    <div class="metric-val">{escape(obj_txt)}</div>
                    <div class="metric-sub">Status: {escape(a.temperature.status)}</div>
                  </div>
                  <div class="metric-cell">
                    <div class="metric-label">GY-906 Ambient Temp</div>
                    <div class="metric-val">{escape(amb_txt)}</div>
                    <div class="metric-sub">{'Valid' if a.temperature.valid else 'Unavailable'}</div>
                  </div>
                  <div class="metric-cell">
                    <div class="metric-label">Side / Rear Sensors</div>
                    <div class="metric-val" style="font-size:0.95rem;">Not Fitted</div>
                    <div class="metric-sub">Fixed forward HC-SR04 only</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # C. Navigation summary
        with st.container(border=True):
            move_state = "STATIONARY (STOPPED)" if latest.executed_action_name == "STOP" else f"ACTIVE ({latest.executed_action_name})"
            override_pill = status_pill_html("WARNING" if sd.overridden else "NORMAL")
            st.markdown(
                f"""
                <div class="panel-header">
                  <span class="panel-title">Navigation Summary</span>
                  <span>{override_pill}</span>
                </div>
                <div class="kv-row"><span class="kv-label">Requested Action</span><span class="kv-value">{escape(latest.requested_action_name)}</span></div>
                <div class="kv-row"><span class="kv-label">Executed Action (Safety-Approved)</span><span class="kv-value">{escape(latest.executed_action_name)}</span></div>
                <div class="kv-row"><span class="kv-label">Safety Override State</span><span class="kv-value">{'OVERRIDDEN' if sd.overridden else 'Permitted'}</span></div>
                <div class="kv-row"><span class="kv-label">Current Movement State</span><span class="kv-value">{escape(move_state)}</span></div>
                <div class="kv-row"><span class="kv-label">Hardware Actuation</span><span class="kv-value">DISARMED (Simulation Only)</span></div>
                """,
                unsafe_allow_html=True,
            )
            if sd.overridden:
                st.markdown(
                    f'<div class="override-banner"><strong>Safety Override:</strong> {escape(sd.reason)}</div>',
                    unsafe_allow_html=True,
                )

    # D. Recent inspection events (real events only)
    with st.container(border=True):
        st.markdown(
            """
            <div class="panel-header">
              <span class="panel-title">Recent Inspection Events</span>
              <span class="panel-meta">Derived exclusively from backend inspection & safety cycles</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        events = list(st.session_state.get("event_log", ()))[:10]
        if not events:
            st.info("No inspection events recorded in this session yet.")
        else:
            render_data_table(
                ["Timestamp", "Event", "Status", "Controller", "Req -> Exec", "Details"],
                [
                    [
                        ev.timestamp_iso,
                        ev.event_type,
                        ev.severity,
                        ev.controller,
                        f"{ev.requested_action} -> {ev.executed_action}",
                        ev.summary,
                    ]
                    for ev in events
                ],
            )

    st.markdown(
        f'<div class="safety-boundary-bar">{escape(PERMANENT_LIMITATION_STATEMENT)}</div>',
        unsafe_allow_html=True,
    )
