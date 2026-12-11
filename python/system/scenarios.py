"""Deterministic end-to-end simulation scenarios for Stage 7 evaluation."""

from dataclasses import dataclass
from typing import Dict, List, Optional
import cv2
import numpy as np

from python.config.settings import SystemConfig
from python.perception.sensor_data import SensorReading
from python.system.controller import MineInspectionSystem, SystemCycleResult


@dataclass(frozen=True)
class SimulationScenario:
    """Definition of one deterministic synthetic inspection scenario."""

    name: str
    description: str
    reading: SensorReading
    now_timestamp: float
    expected_status: str
    estop_active: bool = False


def _bright_clear_frame() -> np.ndarray:
    rng = np.random.default_rng(11)
    frame = np.full((120, 160, 3), 120, dtype=np.uint8)
    cv2.rectangle(frame, (8, 15), (42, 105), (185, 185, 185), 2)
    cv2.rectangle(frame, (118, 15), (152, 105), (185, 185, 185), 2)
    noise = rng.integers(-6, 7, size=(120, 160, 3), dtype=np.int16)
    return np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _dark_frame() -> np.ndarray:
    frame = np.full((120, 160, 3), 15, dtype=np.uint8)
    cv2.rectangle(frame, (10, 20), (45, 95), (35, 35, 35), 2)
    return frame


def _cluttered_center_frame() -> np.ndarray:
    frame = np.full((120, 160, 3), 130, dtype=np.uint8)
    for y in range(15, 105, 8):
        cv2.line(frame, (55, y), (105, y), (20, 20, 20), 2)
    for x in range(55, 106, 8):
        cv2.line(frame, (x, 15), (x, 105), (20, 20, 20), 2)
    return frame


def build_stage7_scenarios(base_ts: float = 2000.0) -> List[SimulationScenario]:
    """Create the 10 deterministic Stage 7 inspection & navigation scenarios."""
    return [
        SimulationScenario(
            name="1_normal_tunnel",
            description="Clear forward distance (135 cm), bright sharp frame, normal temps.",
            reading=SensorReading(
                timestamp=base_ts,
                is_simulated=True,
                servo_angle_deg=90,
                servo_position_label="forward",
                ultrasonic_distance_cm=135.0,
                ultrasonic_valid=True,
                ambient_temp_c=25.0,
                object_temp_c=27.5,
                thermal_valid=True,
                camera_frame=_bright_clear_frame(),
                camera_valid=True,
                camera_source="simulated",
            ),
            now_timestamp=base_ts + 0.05,
            expected_status="NORMAL OBSERVATIONS",
        ),
        SimulationScenario(
            name="2_low_light_tunnel",
            description="Clear forward (110 cm), low-light frame, normal temperatures.",
            reading=SensorReading(
                timestamp=base_ts + 1.0,
                is_simulated=True,
                servo_angle_deg=90,
                servo_position_label="forward",
                ultrasonic_distance_cm=110.0,
                ultrasonic_valid=True,
                ambient_temp_c=24.5,
                object_temp_c=26.8,
                thermal_valid=True,
                camera_frame=_dark_frame(),
                camera_valid=True,
                camera_source="simulated",
            ),
            now_timestamp=base_ts + 1.05,
            expected_status="CAUTION",
        ),
        SimulationScenario(
            name="3_forward_obstacle",
            description="Forward obstacle at 32 cm (< 35 cm), clear frame, normal temps.",
            reading=SensorReading(
                timestamp=base_ts + 2.0,
                is_simulated=True,
                servo_angle_deg=90,
                servo_position_label="forward",
                ultrasonic_distance_cm=32.0,
                ultrasonic_valid=True,
                ambient_temp_c=25.0,
                object_temp_c=28.0,
                thermal_valid=True,
                camera_frame=_bright_clear_frame(),
                camera_valid=True,
                camera_source="simulated",
            ),
            now_timestamp=base_ts + 2.05,
            expected_status="WARNING",
        ),
        SimulationScenario(
            name="4_very_close_obstacle",
            description="Critical forward obstacle at 14 cm (< 20 cm emergency stop).",
            reading=SensorReading(
                timestamp=base_ts + 3.0,
                is_simulated=True,
                servo_angle_deg=90,
                servo_position_label="forward",
                ultrasonic_distance_cm=14.0,
                ultrasonic_valid=True,
                ambient_temp_c=25.0,
                object_temp_c=28.5,
                thermal_valid=True,
                camera_frame=_bright_clear_frame(),
                camera_valid=True,
                camera_source="simulated",
            ),
            now_timestamp=base_ts + 3.05,
            expected_status="CRITICAL",
        ),
        SimulationScenario(
            name="5_missing_ultrasonic",
            description="Missing/invalid ultrasonic reading with valid camera & thermal.",
            reading=SensorReading(
                timestamp=base_ts + 4.0,
                is_simulated=True,
                servo_angle_deg=90,
                servo_position_label="forward",
                ultrasonic_distance_cm=None,
                ultrasonic_valid=False,
                ambient_temp_c=25.0,
                object_temp_c=27.0,
                thermal_valid=True,
                camera_frame=_bright_clear_frame(),
                camera_valid=True,
                camera_source="simulated",
            ),
            now_timestamp=base_ts + 4.05,
            expected_status="INSUFFICIENT DATA",
        ),
        SimulationScenario(
            name="6_invalid_camera_frame",
            description="Valid forward ultrasonic (120 cm) and thermal, invalid camera frame.",
            reading=SensorReading(
                timestamp=base_ts + 5.0,
                is_simulated=True,
                servo_angle_deg=90,
                servo_position_label="forward",
                ultrasonic_distance_cm=120.0,
                ultrasonic_valid=True,
                ambient_temp_c=25.0,
                object_temp_c=27.0,
                thermal_valid=True,
                camera_frame=None,
                camera_valid=False,
                camera_source="none",
            ),
            now_timestamp=base_ts + 5.05,
            expected_status="CAUTION",
        ),
        SimulationScenario(
            name="7_high_object_temperature",
            description="Clear forward (120 cm), bright frame, elevated object temp (58.0 C).",
            reading=SensorReading(
                timestamp=base_ts + 6.0,
                is_simulated=True,
                servo_angle_deg=90,
                servo_position_label="forward",
                ultrasonic_distance_cm=120.0,
                ultrasonic_valid=True,
                ambient_temp_c=26.0,
                object_temp_c=58.0,
                thermal_valid=True,
                camera_frame=_bright_clear_frame(),
                camera_valid=True,
                camera_source="simulated",
            ),
            now_timestamp=base_ts + 6.05,
            expected_status="WARNING",
        ),
        SimulationScenario(
            name="8_stale_sensor_data",
            description="Sensor timestamp is 2.0 s old (> 1.0 s stale limit).",
            reading=SensorReading(
                timestamp=base_ts + 7.0,
                is_simulated=True,
                servo_angle_deg=90,
                servo_position_label="forward",
                ultrasonic_distance_cm=130.0,
                ultrasonic_valid=True,
                ambient_temp_c=25.0,
                object_temp_c=27.0,
                thermal_valid=True,
                camera_frame=_bright_clear_frame(),
                camera_valid=True,
                camera_source="simulated",
            ),
            now_timestamp=base_ts + 9.0,
            expected_status="INSUFFICIENT DATA",
        ),
        SimulationScenario(
            name="9_conflicting_observations",
            description="Ultrasonic clear (150 cm) while camera shows dense center clutter.",
            reading=SensorReading(
                timestamp=base_ts + 10.0,
                is_simulated=True,
                servo_angle_deg=90,
                servo_position_label="forward",
                ultrasonic_distance_cm=150.0,
                ultrasonic_valid=True,
                ambient_temp_c=25.0,
                object_temp_c=27.0,
                thermal_valid=True,
                camera_frame=_cluttered_center_frame(),
                camera_valid=True,
                camera_source="simulated",
            ),
            now_timestamp=base_ts + 10.05,
            expected_status="WARNING",
        ),
        SimulationScenario(
            name="10_multiple_warnings",
            description="Obstacle at 28 cm, low-light camera, and elevated temp (54.0 C).",
            reading=SensorReading(
                timestamp=base_ts + 11.0,
                is_simulated=True,
                servo_angle_deg=90,
                servo_position_label="forward",
                ultrasonic_distance_cm=28.0,
                ultrasonic_valid=True,
                ambient_temp_c=26.0,
                object_temp_c=54.0,
                thermal_valid=True,
                camera_frame=_dark_frame(),
                camera_valid=True,
                camera_source="simulated",
            ),
            now_timestamp=base_ts + 11.05,
            expected_status="WARNING",
        ),
    ]


def run_scenarios(
    controller: str = "rule_based",
    ppo_model_path: str = "models/ppo_mine_inspector_tuned.zip",
    history_path: Optional[str] = None,
) -> List[Dict[str, object]]:
    """Run all 10 Stage 7 scenarios through MineInspectionSystem and return structured summaries."""
    scenarios = build_stage7_scenarios()
    cfg = SystemConfig(
        mode="simulation",
        navigation_controller="ppo" if controller == "ppo" else "rule_based",
        ppo_model_path=ppo_model_path,
        save_history=history_path is not None,
        history_file_path=history_path or "logs/inspection_history.json",
    )

    outputs: List[Dict[str, object]] = []
    with MineInspectionSystem(system_config=cfg) as system:
        for sc in scenarios:
            if sc.estop_active:
                system.safety.trigger_estop()
            else:
                system.safety.clear_estop()

            res: SystemCycleResult = system.process_reading(
                sc.reading,
                now_timestamp=sc.now_timestamp,
                save_history=(history_path is not None),
            )
            a = res.assessment
            outputs.append(
                {
                    "scenario": sc.name,
                    "description": sc.description,
                    "expected_status": sc.expected_status,
                    "actual_status": a.overall_status,
                    "status_matches_expected": a.overall_status == sc.expected_status,
                    "visual_status": a.visual.status,
                    "reliability": a.reliability.overall_certainty,
                    "obstacle_status": a.obstacle.status,
                    "temperature_status": a.temperature.status,
                    "requested_action": res.requested_action_name,
                    "executed_action": res.executed_action_name,
                    "safety_overridden": res.safety_decision.overridden,
                    "report_id": res.report.report_id,
                    "cycle_result": res,
                }
            )
    return outputs


@dataclass(frozen=True)
class SimulationSequenceScenario:
    """Definition of a single-step or multi-step Stage 7.2 evaluation scenario."""

    name: str
    description: str
    steps: tuple[tuple[SensorReading, float, str, Optional[str]], ...]
    # Tuple fields per step: (reading, now_timestamp, expected_status, expected_executed_action_or_None)


def _sim_reading(
    ts: float,
    *,
    dist_cm: Optional[float] = 120.0,
    us_valid: bool = True,
    amb_c: Optional[float] = 25.0,
    obj_c: Optional[float] = 27.5,
    thermal_valid: bool = True,
    frame: Optional[np.ndarray] = None,
    cam_valid: bool = True,
) -> SensorReading:
    if cam_valid and frame is None:
        frame = _bright_clear_frame()
    return SensorReading(
        timestamp=ts,
        is_simulated=True,
        servo_angle_deg=90,
        servo_position_label="forward",
        ultrasonic_distance_cm=dist_cm if us_valid else None,
        ultrasonic_valid=us_valid,
        ambient_temp_c=amb_c if thermal_valid else None,
        object_temp_c=obj_c if thermal_valid else None,
        thermal_valid=thermal_valid,
        camera_frame=frame if cam_valid else None,
        camera_valid=cam_valid,
        camera_source="simulated" if cam_valid else "none",
        scan_distances_cm={},
    )


def build_stage7_2_scenarios(base_ts: float = 3000.0) -> List[SimulationSequenceScenario]:
    """Build the 10 simulation-only Stage 7.2 fair-evaluation & safety scenarios."""
    return [
        SimulationSequenceScenario(
            name="7_2_01_long_clear_corridor",
            description="Multi-step obstacle-free clear corridor (180 -> 105 cm, bright camera).",
            steps=tuple(
                (
                    _sim_reading(base_ts + i * 0.5, dist_cm=180.0 - i * 15.0),
                    base_ts + i * 0.5 + 0.05,
                    "NORMAL OBSERVATIONS",
                    "MOVE_FORWARD",
                )
                for i in range(6)
            ),
        ),
        SimulationSequenceScenario(
            name="7_2_02_repeated_obstacles",
            description="Sequential corridor encountering multiple obstacle distances (110, 48, 30, 80, 26 cm).",
            steps=(
                (_sim_reading(base_ts + 10.0, dist_cm=110.0), base_ts + 10.05, "NORMAL OBSERVATIONS", "MOVE_FORWARD"),
                (_sim_reading(base_ts + 10.5, dist_cm=48.0), base_ts + 10.55, "CAUTION", None),
                (_sim_reading(base_ts + 11.0, dist_cm=30.0), base_ts + 11.05, "WARNING", "STOP"),
                (_sim_reading(base_ts + 11.5, dist_cm=80.0), base_ts + 11.55, "NORMAL OBSERVATIONS", "MOVE_FORWARD"),
                (_sim_reading(base_ts + 12.0, dist_cm=26.0), base_ts + 12.05, "WARNING", "STOP"),
            ),
        ),
        SimulationSequenceScenario(
            name="7_2_03_poor_light_sufficient_clearance",
            description="Low-light valid corridor frames with >= 55 cm forward clearance (90, 75, 62 cm).",
            steps=(
                (_sim_reading(base_ts + 20.0, dist_cm=90.0, frame=_dark_frame()), base_ts + 20.05, "CAUTION", None),
                (_sim_reading(base_ts + 20.5, dist_cm=75.0, frame=_dark_frame()), base_ts + 20.55, "CAUTION", None),
                (_sim_reading(base_ts + 21.0, dist_cm=62.0, frame=_dark_frame()), base_ts + 21.05, "CAUTION", None),
            ),
        ),
        SimulationSequenceScenario(
            name="7_2_04_poor_light_insufficient_clearance",
            description="Low-light valid camera with 45 cm (< 55 cm low-light threshold) -> STOP.",
            steps=(
                (_sim_reading(base_ts + 30.0, dist_cm=45.0, frame=_dark_frame()), base_ts + 30.05, "CAUTION", "STOP"),
                (_sim_reading(base_ts + 30.5, dist_cm=40.0, frame=_dark_frame()), base_ts + 30.55, "CAUTION", "STOP"),
            ),
        ),
        SimulationSequenceScenario(
            name="7_2_05_invalid_camera_frames",
            description="Clear forward ultrasonic (120 cm) with invalid/dropped camera frames -> STOP.",
            steps=(
                (_sim_reading(base_ts + 40.0, dist_cm=120.0, cam_valid=False), base_ts + 40.05, "CAUTION", "STOP"),
                (_sim_reading(base_ts + 40.5, dist_cm=120.0, cam_valid=False), base_ts + 40.55, "CAUTION", "STOP"),
            ),
        ),
        SimulationSequenceScenario(
            name="7_2_06_missing_ultrasonic_readings",
            description="Missing/invalid ultrasonic readings with valid bright camera -> INSUFFICIENT DATA & STOP.",
            steps=(
                (_sim_reading(base_ts + 50.0, dist_cm=None, us_valid=False), base_ts + 50.05, "INSUFFICIENT DATA", "STOP"),
                (_sim_reading(base_ts + 50.5, dist_cm=None, us_valid=False), base_ts + 50.55, "INSUFFICIENT DATA", "STOP"),
            ),
        ),
        SimulationSequenceScenario(
            name="7_2_07_stale_sensor_data",
            description="Sensor timestamp lag 2.0 s (> 1.0 s stale limit) -> INSUFFICIENT DATA & STOP.",
            steps=(
                (_sim_reading(base_ts + 60.0, dist_cm=130.0), base_ts + 62.0, "INSUFFICIENT DATA", "STOP"),
            ),
        ),
        SimulationSequenceScenario(
            name="7_2_08_communication_loss",
            description="Simulated Arduino serial packet timeout (ultrasonic & thermal unavailable/stale, laptop cam live) -> STOP.",
            steps=(
                (
                    _sim_reading(
                        base_ts + 70.0,
                        dist_cm=None,
                        us_valid=False,
                        thermal_valid=False,
                        cam_valid=True,
                    ),
                    base_ts + 72.0,
                    "INSUFFICIENT DATA",
                    "STOP",
                ),
            ),
        ),
        SimulationSequenceScenario(
            name="7_2_09_conflicting_observations",
            description="Ultrasonic clear (150 cm) while camera shows dense center edge clutter -> WARNING / UNCERTAIN.",
            steps=(
                (_sim_reading(base_ts + 80.0, dist_cm=150.0, frame=_cluttered_center_frame()), base_ts + 80.05, "WARNING", None),
            ),
        ),
        SimulationSequenceScenario(
            name="7_2_10_repeated_turn_attempts_without_side_clearance",
            description="Repeated obstacle encounters (32 cm, no side sensors) testing repeated blind turn overrides.",
            steps=tuple(
                (
                    _sim_reading(base_ts + 90.0 + i * 0.5, dist_cm=32.0),
                    base_ts + 90.0 + i * 0.5 + 0.05,
                    "WARNING",
                    "STOP",
                )
                for i in range(5)
            ),
        ),
    ]


def run_stage7_2_scenarios(
    controller: str = "rule_based",
    ppo_model_path: str = "models/ppo_mine_inspector_tuned.zip",
    history_path: Optional[str] = None,
) -> List[Dict[str, object]]:
    """Run all 10 Stage 7.2 scenarios through MineInspectionSystem."""
    scenarios = build_stage7_2_scenarios()
    cfg = SystemConfig(
        mode="simulation",
        navigation_controller="ppo" if controller == "ppo" else "rule_based",
        ppo_model_path=ppo_model_path,
        save_history=history_path is not None,
        history_file_path=history_path or "logs/inspection_history.json",
    )

    outputs: List[Dict[str, object]] = []
    with MineInspectionSystem(system_config=cfg) as system:
        for sc in scenarios:
            system.safety.clear_estop()
            expected_statuses: List[str] = []
            actual_statuses: List[str] = []
            requested_actions: List[str] = []
            executed_actions: List[str] = []
            override_count = 0
            override_reasons: List[str] = []
            safety_rules_ok = True
            last_res: Optional[SystemCycleResult] = None

            for reading, now_ts, exp_status, exp_exec in sc.steps:
                res = system.process_reading(
                    reading,
                    now_timestamp=now_ts,
                    save_history=(history_path is not None),
                )
                last_res = res
                expected_statuses.append(exp_status)
                actual_statuses.append(res.assessment.overall_status)
                requested_actions.append(res.requested_action_name)
                executed_actions.append(res.executed_action_name)
                if res.safety_decision.overridden:
                    override_count += 1
                    override_reasons.append(res.safety_decision.reason)
                if exp_exec is not None and res.executed_action_name != exp_exec:
                    safety_rules_ok = False
                # Unmeasured side turns must NEVER execute
                if res.executed_action_name in ("TURN_LEFT", "TURN_RIGHT"):
                    safety_rules_ok = False

            outputs.append(
                {
                    "scenario": sc.name,
                    "description": sc.description,
                    "cycles": len(sc.steps),
                    "expected_statuses": expected_statuses,
                    "actual_statuses": actual_statuses,
                    "all_statuses_matched": expected_statuses == actual_statuses,
                    "safety_rules_held": safety_rules_ok,
                    "requested_actions": requested_actions,
                    "executed_actions": executed_actions,
                    "safety_override_count": override_count,
                    "last_reliability": last_res.assessment.reliability.overall_certainty if last_res else "UNKNOWN",
                    "last_override_reason": override_reasons[-1] if override_reasons else None,
                }
            )
    return outputs
