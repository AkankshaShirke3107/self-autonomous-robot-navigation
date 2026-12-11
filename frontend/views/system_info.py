"""Page 5: System Information — software architecture, disabled hardware, and boundaries."""

from html import escape
import streamlit as st

from frontend.components.shell import status_pill_html
from frontend.services.backend_service import get_system_configs
from python.inspection.assessment_engine import PERMANENT_LIMITATION_STATEMENT


def render() -> None:
    cfgs = get_system_configs()
    hw = cfgs["hardware"]
    safety = cfgs["safety"]
    insp = cfgs["inspection"]
    hw_state = "ENABLED (Not Verified)" if hw.enabled else "DISABLED (Default Safe State)"
    motor_state = "ARMED" if hw.motors_armed else "DISARMED"

    col_sw, col_hw = st.columns(2, gap="medium")

    with col_sw:
        with st.container(border=True):
            ppo_status = "Loaded Artifact Available" if cfgs["ppo_model_available"] else "Model File Missing"
            st.markdown(
                f"""
                <div class="panel-header">
                  <span class="panel-title">Software Components (Stages 1–7.2)</span>
                  <span>{status_pill_html('SIMULATED')}</span>
                </div>
                <div class="kv-row"><span class="kv-label">Computer Vision</span><span class="kv-value">VisualPerception + VisualInspector (OpenCV)</span></div>
                <div class="kv-row"><span class="kv-label">Sensor Pipeline</span><span class="kv-value">SimulatedSensorPipeline (Default Active)</span></div>
                <div class="kv-row"><span class="kv-label">Sensor Fusion</span><span class="kv-value">SensorFusion -> NavigationObservation</span></div>
                <div class="kv-row"><span class="kv-label">Navigation Controllers</span><span class="kv-value">RuleBasedNavigator / PPO ({escape(ppo_status)})</span></div>
                <div class="kv-row"><span class="kv-label">Safety Authority</span><span class="kv-value">SafetyController (Emergency &lt;{safety.emergency_stop_distance_cm:.0f}cm, Stop &lt;{safety.obstacle_stop_distance_cm:.0f}cm)</span></div>
                <div class="kv-row"><span class="kv-label">Inspection Engine</span><span class="kv-value">InspectionAssessmentEngine (Thresholds: {insp.object_temp_warning_c:.0f} °C / {insp.object_temp_critical_c:.0f} °C)</span></div>
                <div class="kv-row"><span class="kv-label">Report & History</span><span class="kv-value">InspectionReportGenerator & InspectionHistoryStore</span></div>
                """,
                unsafe_allow_html=True,
            )

    with col_hw:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="panel-header">
                  <span class="panel-title">Hardware Configuration vs. Connection State</span>
                  <span>{status_pill_html('DISABLED')}</span>
                </div>
                <div class="kv-row"><span class="kv-label">Arduino Hardware Mode</span><span class="kv-value">{escape(hw_state)}</span></div>
                <div class="kv-row"><span class="kv-label">Motor Arming Status</span><span class="kv-value">{escape(motor_state)}</span></div>
                <div class="kv-row"><span class="kv-label">USB Webcam (Laptop)</span><span class="kv-value">Configured | Simulated Fallback Active</span></div>
                <div class="kv-row"><span class="kv-label">HC-SR04 Ultrasonic (Forward Only)</span><span class="kv-value">Configured | Physical Not Connected</span></div>
                <div class="kv-row"><span class="kv-label">GY-906 (MLX90614) Thermal</span><span class="kv-value">Configured | Physical Not Connected</span></div>
                <div class="kv-row"><span class="kv-label">Arduino Mega 2560</span><span class="kv-value">Configured ({hw.baud_rate} bps) | Not Connected</span></div>
                <div class="kv-row"><span class="kv-label">L298N Driver & 4x DC Motors</span><span class="kv-value">Configured (3–6 V) | Disarmed / Disconnected</span></div>
                """,
                unsafe_allow_html=True,
            )

    with st.container(border=True):
        st.markdown(
            """
            <div class="panel-header">
              <span class="panel-title">Mandatory System Limitations & Mine-Safety Scope</span>
              <span>NON-CERTIFIED</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        limitations = [
            ("Forward-Only Ultrasonic Sensing", "HC-SR04 is permanently mounted forward. Side clearances (`left_distance_cm`, `right_distance_cm`) and rear clearance are unmeasured (`None`)."),
            ("No Blind Turning or Reverse Movement", "Because side and rear distances are unknown, Stage 7.1 `SafetyController` blocks all turns without measured clearance and enforces `allow_reverse=False`."),
            ("No Gas or Oxygen Monitoring", "The system cannot detect methane (CH4), carbon monoxide (CO), toxic gases, or oxygen deficiency."),
            ("No Roof or Structural Instability Sensing", "Visible RGB frames and point ultrasonic echoes cannot measure rock-mass strength, ceiling cracks, or collapse risk."),
            ("Point Thermal Sensor Only", "GY-906 measures point object and ambient temperature; it is not a thermal imaging camera and cannot independently confirm fire."),
            ("Pending Physical Hardware Verification", "Physical wiring, Arduino bench verification, motor current validation, and subterranean trials remain pending."),
        ]
        for title, detail in limitations:
            st.markdown(f"- **{title}:** {detail}")

        st.markdown(
            f'<div class="safety-boundary-bar"><strong>Permanent Notice:</strong> {escape(PERMANENT_LIMITATION_STATEMENT)}</div>',
            unsafe_allow_html=True,
        )
