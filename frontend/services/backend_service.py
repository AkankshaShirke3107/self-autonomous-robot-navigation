"""Stateful frontend service wrapping existing Stage 1-7.2 backend interfaces."""

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple
import streamlit as st

from python.config.settings import (
    CameraConfig,
    HardwareConfig,
    InspectionConfig,
    SafetyConfig,
    SystemConfig,
)
from python.inspection.history_store import InspectionHistoryStore
from python.inspection.report_generator import InspectionReport
from python.system.controller import MineInspectionSystem, SystemCycleResult
from python.system.scenarios import build_stage7_2_scenarios, build_stage7_scenarios


@dataclass(frozen=True)
class SafetyEventEntry:
    """Actual event derived directly from a backend SystemCycleResult."""

    timestamp_iso: str
    event_type: str
    severity: str
    summary: str
    controller: str
    requested_action: str
    executed_action: str


def format_utc(ts: Optional[float]) -> str:
    """Format epoch seconds in compact UTC ISO-8601 notation."""
    if ts is None:
        return "Unavailable"
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _extract_events(result: SystemCycleResult) -> List[SafetyEventEntry]:
    """Derive actual inspection/safety events from one backend cycle."""
    ts_str = format_utc(result.assessment.timestamp)
    a = result.assessment
    sd = result.safety_decision
    events: List[SafetyEventEntry] = []

    if result.assessment.warnings:
        for warn in result.assessment.warnings:
            lower = warn.lower()
            if "emergency stop" in lower:
                etype = "Emergency stop"
            elif "stale" in lower:
                etype = "Stale sensor data"
            elif "unavailable sensors" in lower:
                etype = "Missing sensor data"
            elif "conflict" in lower:
                etype = "Conflicting observations"
            elif "obstacle" in lower:
                etype = "Obstacle detected"
            elif "temperature" in lower or "thermal" in lower:
                etype = "Temperature warning"
            else:
                etype = "Inspection warning"
            events.append(
                SafetyEventEntry(
                    timestamp_iso=ts_str,
                    event_type=etype,
                    severity=a.overall_status,
                    summary=warn,
                    controller=result.controller_label,
                    requested_action=result.requested_action_name,
                    executed_action=result.executed_action_name,
                )
            )

    if not a.visual.valid:
        events.append(
            SafetyEventEntry(
                timestamp_iso=ts_str,
                event_type="Invalid camera frame",
                severity="CAUTION",
                summary="Camera frame is unavailable or invalid; movement disabled by safety layer.",
                controller=result.controller_label,
                requested_action=result.requested_action_name,
                executed_action=result.executed_action_name,
            )
        )

    if sd.overridden:
        events.append(
            SafetyEventEntry(
                timestamp_iso=ts_str,
                event_type="Movement blocked",
                severity="WARNING",
                summary=f"{result.requested_action_name} overridden to {result.executed_action_name}: {sd.reason}",
                controller=result.controller_label,
                requested_action=result.requested_action_name,
                executed_action=result.executed_action_name,
            )
        )

    if not events:
        events.append(
            SafetyEventEntry(
                timestamp_iso=ts_str,
                event_type="Inspection cycle",
                severity=a.overall_status,
                summary=(
                    f"Forward clearance {a.obstacle.distance_cm:.1f} cm; {result.executed_action_name} permitted."
                    if a.obstacle.valid and a.obstacle.distance_cm is not None
                    else f"Cycle complete; {result.executed_action_name}."
                ),
                controller=result.controller_label,
                requested_action=result.requested_action_name,
                executed_action=result.executed_action_name,
            )
        )
    return events


def get_scenario_catalog() -> Dict[str, Tuple[str, Any, float, bool]]:
    """Collect deterministic Stage 7, Stage 7.2, and E-stop feeds for safe UI inspection."""
    catalog: Dict[str, Tuple[str, Any, float, bool]] = {}
    s7_list = build_stage7_scenarios()
    for sc in s7_list:
        catalog[f"Stage 7 · {sc.name}"] = (
            sc.description,
            sc.reading,
            sc.now_timestamp,
            bool(sc.estop_active),
        )
    # Explicit E-stop scenario using verified normal forward reading + active E-stop latch
    if s7_list:
        base_sc = s7_list[0]
        catalog["Stage 7 · emergency_stop_active"] = (
            "Clear corridor observation with SafetyController Emergency Stop active -> STOP.",
            base_sc.reading,
            base_sc.now_timestamp,
            True,
        )
    for sc2 in build_stage7_2_scenarios():
        reading, now_ts, _, _ = sc2.steps[-1]
        catalog[f"Stage 7.2 · {sc2.name}"] = (sc2.description, reading, now_ts, False)
    return catalog


def ensure_session_initialized() -> None:
    """Initialize backend orchestrator state once per Streamlit session without resetting on reruns."""
    qp_page = st.query_params.get("page")
    valid_pages = {"overview", "live_monitoring", "navigation_safety", "inspection_reports", "system_information"}

    if st.session_state.get("_mine_ui_initialized"):
        if isinstance(qp_page, str) and qp_page in valid_pages and st.session_state.get("_last_qp") != qp_page:
            st.session_state["active_page"] = qp_page
            st.session_state["_last_qp"] = qp_page
        return

    initial_page = qp_page if isinstance(qp_page, str) and qp_page in valid_pages else "overview"
    st.session_state["active_page"] = initial_page
    st.session_state["_last_qp"] = initial_page
    st.session_state["controller_mode"] = "rule_based"
    st.session_state["feed_source"] = "Live Simulation Pipeline"
    st.session_state["selected_scenario"] = "Stage 7 · 1_normal_tunnel"
    st.session_state["save_history_enabled"] = False
    st.session_state["systems"] = {}
    st.session_state["cycle_history"]: Deque[SystemCycleResult] = deque(maxlen=60)
    st.session_state["cycle_sources"]: Deque[str] = deque(maxlen=60)
    st.session_state["event_log"]: Deque[SafetyEventEntry] = deque(maxlen=100)
    st.session_state["reports_by_id"]: Dict[str, InspectionReport] = {}
    st.session_state["override_count"] = 0
    st.session_state["estop_active"] = False
    st.session_state["last_error"] = None
    st.session_state["last_refresh_utc"] = None
    st.session_state["_mine_ui_initialized"] = True

    # Run a single initial simulation step cleanly once
    step_inspection_cycle(save_history=False)


def _get_system(controller: str) -> MineInspectionSystem:
    systems: Dict[str, MineInspectionSystem] = st.session_state["systems"]
    if controller not in systems:
        cfg = SystemConfig(
            mode="simulation",
            navigation_controller="ppo" if controller == "ppo" else "rule_based",
            save_history=False,
        )
        # Keep CameraConfig prefer_hardware=False and HardwareConfig enabled=False strictly
        systems[controller] = MineInspectionSystem(
            system_config=cfg,
            hardware_config=HardwareConfig(enabled=False, motors_armed=False),
            camera_config=CameraConfig(prefer_hardware=False),
        )
    return systems[controller]


def step_inspection_cycle(save_history: Optional[bool] = None) -> Optional[SystemCycleResult]:
    """Advance one inspection cycle via the active backend MineInspectionSystem."""
    ctrl = st.session_state.get("controller_mode", "rule_based")
    feed = st.session_state.get("feed_source", "Live Simulation Pipeline")
    should_save = (
        bool(st.session_state.get("save_history_enabled", False))
        if save_history is None
        else save_history
    )

    try:
        system = _get_system(ctrl)
        if feed == "Live Simulation Pipeline":
            system.safety.clear_estop()
            st.session_state["estop_active"] = False
            res = system.run_simulation_step(include_camera=True, save_history=should_save)
        else:
            catalog = get_scenario_catalog()
            key = st.session_state.get("selected_scenario")
            if key not in catalog:
                key = next(iter(catalog))
            _, reading, now_ts, estop_flag = catalog[key]
            if estop_flag:
                system.safety.trigger_estop()
            else:
                system.safety.clear_estop()
            st.session_state["estop_active"] = estop_flag
            res = system.process_reading(
                reading, now_timestamp=now_ts, save_history=should_save
            )

        st.session_state["cycle_history"].appendleft(res)
        st.session_state["cycle_sources"].appendleft(feed)
        st.session_state["reports_by_id"][res.report.report_id] = res.report
        if res.safety_decision.overridden:
            st.session_state["override_count"] += 1
        for ev in _extract_events(res):
            st.session_state["event_log"].appendleft(ev)
        st.session_state["last_error"] = None
        st.session_state["last_refresh_utc"] = format_utc(res.assessment.timestamp)
        return res
    except Exception as exc:
        st.session_state["last_error"] = f"Backend acquisition error: {exc}"
        return None


def get_latest_cycle() -> Optional[SystemCycleResult]:
    hist: Deque[SystemCycleResult] = st.session_state.get("cycle_history", deque())
    return hist[0] if hist else None


def get_telemetry_series() -> List[Dict[str, Any]]:
    """Return chronological recent measurements matching active observation source."""
    hist = list(st.session_state.get("cycle_history", ()))
    sources = list(st.session_state.get("cycle_sources", ()))
    active_feed = st.session_state.get("feed_source", "Live Simulation Pipeline")
    paired = [
        res for res, src in zip(hist, sources) if src == active_feed
    ] if len(sources) == len(hist) else hist
    paired.reverse()
    rows: List[Dict[str, Any]] = []
    for idx, res in enumerate(paired, 1):
        obs = res.observation
        a = res.assessment
        rows.append(
            {
                "cycle": idx,
                "timestamp": format_utc(a.timestamp),
                "distance_cm": obs.ultrasonic_distance_cm if obs.ultrasonic_valid else None,
                "ambient_c": obs.ambient_temp_c if obs.thermal_valid else None,
                "object_c": obs.object_temp_c if obs.thermal_valid else None,
                "brightness": a.visual.mean_brightness if a.visual.valid else None,
                "contrast": a.visual.contrast_std if a.visual.valid else None,
                "clarity": a.visual.clarity_score if a.visual.valid else None,
                "status": a.overall_status,
                "overridden": res.safety_decision.overridden,
            }
        )
    return rows


def load_persisted_history() -> Tuple[List[Dict[str, Any]], bool, Optional[str]]:
    """Load persisted Stage 6 JSON history cleanly."""
    store = InspectionHistoryStore(InspectionConfig().history_file_path)
    res = store.load()
    return res.records, res.corrupted, res.error_message


def get_system_configs() -> Dict[str, Any]:
    """Expose read-only backend configuration dataclasses."""
    ppo_tuned_exists = Path("models/ppo_mine_inspector_tuned.zip").is_file()
    return {
        "system": SystemConfig(),
        "hardware": HardwareConfig(),
        "safety": SafetyConfig(),
        "inspection": InspectionConfig(),
        "camera": CameraConfig(),
        "ppo_model_available": ppo_tuned_exists,
    }
