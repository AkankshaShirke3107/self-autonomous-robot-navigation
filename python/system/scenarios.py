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
