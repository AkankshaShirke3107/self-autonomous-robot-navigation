"""Page 2: Live Monitoring — detailed camera metrics, ultrasonic/thermal telemetry, and analysis."""

from html import escape
import streamlit as st

from frontend.components.shell import status_pill_html
from frontend.components.ui_blocks import (
    build_edge_density_chart,
    build_telemetry_trend_chart,
    render_camera_panel,
)
from frontend.services.backend_service import (
    format_utc,
    get_latest_cycle,
    get_system_configs,
    get_telemetry_series,
)


def render() -> None:
    latest = get_latest_cycle()
    if latest is None:
        st.info("No sensor telemetry available. Acquire an inspection cycle from the sidebar.")
        return

    a = latest.assessment
    obs = latest.observation
    sr = latest.sensor_reading
    safety_cfg = get_system_configs()["safety"]

    col_cam, col_tel = st.columns([1.25, 1.0], gap="medium")

    with col_cam:
        with st.container(border=True):
            render_camera_panel(latest, large=False)
            vis = a.visual
            bright_txt = f"{vis.mean_brightness:.1f} (enh: {vis.enhanced_brightness:.1f})" if vis.valid else "Unavailable"
            contrast_txt = f"{vis.contrast_std:.2f}" if vis.valid else "Unavailable"
            clarity_txt = f"{vis.clarity_score:.2f}" if vis.valid else "Unavailable"
            scene_txt = f"{vis.scene_change_score:.2f}" if vis.scene_change_score is not None else "First cycle / N/A"
            st.markdown(
                f"""
                <div style="margin-top:0.65rem; padding-top:0.55rem; border-top:1px solid #E1E6ED;">
                  <div class="kv-row"><span class="kv-label">Mean Brightness</span><span class="kv-value">{escape(bright_txt)}</span></div>
                  <div class="kv-row"><span class="kv-label">Contrast Std. Dev.</span><span class="kv-value">{escape(contrast_txt)}</span></div>
                  <div class="kv-row"><span class="kv-label">Laplacian Clarity</span><span class="kv-value">{escape(clarity_txt)}</span></div>
                  <div class="kv-row"><span class="kv-label">Scene Change Metric</span><span class="kv-value">{escape(scene_txt)}</span></div>
                  <div class="kv-row"><span class="kv-label">Center Edge Clutter Flag</span><span class="kv-value">{'Detected' if vis.possible_obstacle_region else 'None'}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_tel:
        with st.container(border=True):
            age_s = max(0.0, a.timestamp - sr.timestamp)
            fresh_label = "Fresh" if age_s <= safety_cfg.max_sensor_age_s else f"Stale ({age_s:.2f}s > {safety_cfg.max_sensor_age_s:.2f}s)"
            dist_txt = f"{a.obstacle.distance_cm:.1f} cm" if (a.obstacle.valid and a.obstacle.distance_cm is not None) else "Unavailable"
            amb_txt = f"{a.temperature.ambient_temp_c:.2f} °C" if (a.temperature.valid and a.temperature.ambient_temp_c is not None) else "Unavailable"
            obj_txt = f"{a.temperature.object_temp_c:.2f} °C" if (a.temperature.valid and a.temperature.object_temp_c is not None) else "Unavailable"
            delta_txt = f"{a.temperature.delta_temp_c:+.2f} °C" if a.temperature.delta_temp_c is not None else "Unavailable"
            us_avail = "Simulated (Valid)" if (sr.is_simulated and a.obstacle.valid) else ("Available" if a.obstacle.valid else "Unavailable")
            th_avail = "Simulated (Valid)" if (sr.is_simulated and a.temperature.valid) else ("Available" if a.temperature.valid else "Unavailable")

            st.markdown(
                f"""
                <div class="panel-header">
                  <span class="panel-title">Sensor Telemetry & Freshness</span>
                  <span>{status_pill_html(a.reliability.overall_certainty)}</span>
                </div>
                <div class="metric-grid" style="grid-template-columns: repeat(2, minmax(125px, 1fr)); margin-bottom:0.7rem;">
                  <div class="metric-cell">
                    <div class="metric-label">Forward Ultrasonic</div>
                    <div class="metric-val">{escape(dist_txt)}</div>
                    <div class="metric-sub">{escape(a.obstacle.status)}</div>
                  </div>
                  <div class="metric-cell">
                    <div class="metric-label">Data Freshness</div>
                    <div class="metric-val" style="font-size:0.96rem;">{escape(fresh_label)}</div>
                    <div class="metric-sub">Age: {age_s:.3f} s</div>
                  </div>
                  <div class="metric-cell">
                    <div class="metric-label">Object Temp (GY-906)</div>
                    <div class="metric-val">{escape(obj_txt)}</div>
                    <div class="metric-sub">Delta: {escape(delta_txt)}</div>
                  </div>
                  <div class="metric-cell">
                    <div class="metric-label">Ambient Temp (GY-906)</div>
                    <div class="metric-val">{escape(amb_txt)}</div>
                    <div class="metric-sub">{escape(a.temperature.status)}</div>
                  </div>
                </div>
                <div class="kv-row"><span class="kv-label">Ultrasonic Availability</span><span class="kv-value">{escape(us_avail)}</span></div>
                <div class="kv-row"><span class="kv-label">Ultrasonic Validity</span><span class="kv-value">{'Valid' if (a.obstacle.valid and not a.obstacle.stale) else 'Invalid / Stale'}</span></div>
                <div class="kv-row"><span class="kv-label">Thermal Availability</span><span class="kv-value">{escape(th_avail)}</span></div>
                <div class="kv-row"><span class="kv-label">Thermal Validity</span><span class="kv-value">{'Valid' if (a.temperature.valid and not a.temperature.stale) else 'Invalid / Stale'}</span></div>
                <div class="kv-row"><span class="kv-label">Sensor Timestamp Skew</span><span class="kv-value num-mono">{f'{obs.sensor_time_skew_s:.3f} s' if obs.sensor_time_skew_s is not None else 'N/A'}</span></div>
                <div class="kv-row"><span class="kv-label">Reading Timestamp</span><span class="kv-value num-mono">{escape(format_utc(sr.timestamp))}</span></div>
                """,
                unsafe_allow_html=True,
            )

    # Informative Engineering Charts (sector edge density + clearance history)
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.plotly_chart(build_edge_density_chart(latest), width="stretch", config={"displayModeBar": False})
    with c2:
        with st.container(border=True):
            rows = get_telemetry_series()
            st.plotly_chart(build_telemetry_trend_chart(rows), width="stretch", config={"displayModeBar": False})
