"""Central Stage 7 system orchestrator connecting perception, inspection, navigation, and safety."""

from dataclasses import dataclass
import time
from typing import Callable, Optional
from stable_baselines3 import PPO

from python.config.settings import (
    CameraConfig,
    HardwareConfig,
    InspectionConfig,
    NavigationBaselineConfig,
    SafetyConfig,
    SystemConfig,
)
from python.hardware.mode_selector import create_sensor_pipeline
from python.inspection.assessment_engine import (
    InspectionAssessment,
    InspectionAssessmentEngine,
)
from python.inspection.history_store import InspectionHistoryStore
from python.inspection.report_generator import (
    InspectionReport,
    InspectionReportGenerator,
)
from python.navigation.rule_based import RuleBasedNavigator
from python.navigation.safety import (
    ACTION_FORWARD,
    ACTION_LEFT,
    ACTION_NAMES,
    ACTION_RIGHT,
    ACTION_STOP,
    SafetyController,
    SafetyDecision,
)
from python.perception.sensor_data import SensorReading
from python.perception.sensor_fusion import NavigationObservation, SensorFusion
from python.rl.mine_env import MineInspectionEnv

_RULE_TO_ACTION = {
    "STOP": ACTION_STOP,
    "FORWARD": ACTION_FORWARD,
    "LEFT": ACTION_LEFT,
    "RIGHT": ACTION_RIGHT,
}


@dataclass(frozen=True)
class SystemCycleResult:
    """Complete output of one end-to-end inspection + navigation + safety cycle."""

    controller_label: str
    sensor_reading: SensorReading
    observation: NavigationObservation
    assessment: InspectionAssessment
    requested_action: int
    requested_action_name: str
    safety_decision: SafetyDecision
    executed_action: int
    executed_action_name: str
    report: InspectionReport


def format_system_output(result: SystemCycleResult) -> str:
    """Render unified MINE INSPECTION SYSTEM output from an actual cycle result."""
    a = result.assessment
    lines = [
        "MINE INSPECTION SYSTEM",
        "",
        f"Navigation Controller: {result.controller_label}",
        f"Inspection Status: {a.overall_status}",
        "",
        "Visual Observations:",
    ]
    for note in a.visual.notes:
        lines.append(f"- {note}")
    lines.append(f"- Visual status: {a.visual.status} (brightness={a.visual.mean_brightness:.1f})")

    lines.append("")
    lines.append("Forward Distance:")
    if a.obstacle.valid and a.obstacle.distance_cm is not None:
        lines.append(f"- {a.obstacle.status} at {a.obstacle.distance_cm:.1f} cm")
    else:
        lines.append(f"- {a.obstacle.status} (distance unavailable)")

    lines.append("")
    lines.append("Temperature:")
    if a.temperature.valid and a.temperature.object_temp_c is not None and a.temperature.ambient_temp_c is not None:
        lines.append(f"- Object temperature: {a.temperature.object_temp_c:.2f} C")
        lines.append(f"- Ambient temperature: {a.temperature.ambient_temp_c:.2f} C")
        lines.append(f"- Status: {a.temperature.status} ({'; '.join(a.temperature.notes)})")
    else:
        lines.append(f"- Temperature unavailable ({a.temperature.status})")

    lines.append("")
    lines.append("Observation Reliability:")
    lines.append(f"- Visual: {a.reliability.visual_state}")
    lines.append(f"- Ultrasonic: {a.reliability.forward_path_state}")
    lines.append(f"- Thermal: {a.reliability.thermal_state}")
    lines.append(f"- Overall: {a.reliability.overall_certainty}")

    lines.append("")
    lines.append("Navigation:")
    lines.append(f"- Requested Action: {result.requested_action_name}")
    lines.append(f"- Executed Action: {result.executed_action_name}")
    if result.safety_decision.overridden:
        lines.append(f"- Safety Override: {result.safety_decision.reason}")

    lines.append("")
    lines.append("Recommendation:")
    lines.append(f"- {a.recommendation}")

    lines.append("")
    lines.append("Limitations:")
    for lim in a.limitations:
        lines.append(f"- {lim}")

    return "\n".join(lines)


class MineInspectionSystem:
    """Central orchestrator integrating sensing, inspection, navigation, safety, and history."""

    def __init__(
        self,
        system_config: Optional[SystemConfig] = None,
        hardware_config: Optional[HardwareConfig] = None,
        inspection_config: Optional[InspectionConfig] = None,
        safety_config: Optional[SafetyConfig] = None,
        camera_config: Optional[CameraConfig] = None,
        safety_controller: Optional[SafetyController] = None,
        simulation_action_sink: Optional[Callable[[int], None]] = None,
    ) -> None:
        self.system_config = system_config or SystemConfig()
        self.hardware_config = hardware_config or HardwareConfig()
        self.inspection_config = inspection_config or InspectionConfig()
        self.safety_config = safety_config or SafetyConfig()

        # Safety separation: hardware mode requires explicit HardwareConfig.enabled=True
        if self.system_config.mode == "hardware" and not self.hardware_config.enabled:
            raise RuntimeError(
                "Hardware mode requested in SystemConfig, but HardwareConfig.enabled is False."
            )

        self.safety = safety_controller or SafetyController(self.safety_config)
        self.fusion = SensorFusion()
        self.engine = InspectionAssessmentEngine(config=self.inspection_config)
        self.history = InspectionHistoryStore(self.system_config.history_file_path)
        self._simulation_action_sink = simulation_action_sink

        # Lazily created sensor pipeline if run_step() is called without an injected reading
        self._camera_config = camera_config
        self._pipeline = None

        # Navigation controller selection (Rule-Based or pre-trained PPO)
        self._rule_navigator = RuleBasedNavigator(
            NavigationBaselineConfig(
                stop_distance_cm=self.safety_config.emergency_stop_distance_cm,
                caution_distance_cm=self.safety_config.caution_distance_cm,
                max_sensor_age_s=self.safety_config.max_sensor_age_s,
                high_temp_alert_c=self.inspection_config.object_temp_warning_c,
                allow_reverse=False,
            )
        )
        self._ppo_model: Optional[PPO] = None
        self._obs_encoder_env: Optional[MineInspectionEnv] = None
        if self.system_config.navigation_controller == "ppo":
            self._ppo_model = PPO.load(self.system_config.ppo_model_path)
            self._obs_encoder_env = MineInspectionEnv(
                safety_config=self.safety_config,
                vision_config=self.engine.visual_inspector.vision.config,
            )

    @property
    def controller_label(self) -> str:
        """Human-readable label for the active navigation controller."""
        if self.system_config.navigation_controller == "ppo":
            return "PPO"
        return "Rule-Based"

    def _get_pipeline(self):
        if self._pipeline is None:
            effective_hw = (
                self.hardware_config
                if self.system_config.mode == "hardware"
                else HardwareConfig(enabled=False)
            )
            self._pipeline = create_sensor_pipeline(
                hardware_config=effective_hw,
                camera_config=self._camera_config,
            )
        return self._pipeline

    def _select_navigation_action(
        self,
        nav_obs: NavigationObservation,
        sensor_age_s: float,
        now_timestamp: float,
    ) -> int:
        if self.system_config.navigation_controller == "ppo":
            assert self._ppo_model is not None and self._obs_encoder_env is not None
            vec = self._obs_encoder_env.encode_observation(
                nav_obs, sensor_age_s=sensor_age_s
            )
            action, _ = self._ppo_model.predict(vec, deterministic=True)
            return int(action)

        cmd = self._rule_navigator.decide(nav_obs, now_timestamp=now_timestamp)
        return _RULE_TO_ACTION.get(cmd.action, ACTION_STOP)

    def process_reading(
        self,
        reading: SensorReading,
        now_timestamp: Optional[float] = None,
        save_history: Optional[bool] = None,
    ) -> SystemCycleResult:
        """Execute all 11 Stage 7 workflow steps for a single SensorReading."""
        now_ts = now_timestamp if now_timestamp is not None else time.time()

        # Step 2: Visual perception
        visual_res = self.engine.visual_inspector.inspect(
            reading.camera_frame if reading.camera_valid else None,
            source=reading.camera_source,
            timestamp=reading.timestamp,
        )

        # Step 3: Sensor fusion
        nav_obs = self.fusion.fuse(reading, visual_res.features, now_timestamp=now_ts)

        # Steps 4-7: Reliability, obstacle, temperature, and overall inspection assessment
        assessment = self.engine.assess(
            sensor_reading=reading,
            nav_obs=nav_obs,
            estop_active=self.safety.emergency_stop,
            now_timestamp=now_ts,
        )

        # Step 8: Navigation decision from selected controller (never from inspection engine)
        sensor_age_s = max(0.0, now_ts - reading.timestamp)
        requested_action = self._select_navigation_action(
            nav_obs, sensor_age_s=sensor_age_s, now_timestamp=now_ts
        )

        # Step 9: SafetyController has final authority over movement
        safety_decision = self.safety.filter_action(
            requested_action, nav_obs, now_timestamp=now_ts
        )
        executed_action = safety_decision.action

        # Step 10: Forward executed action to simulation interface (never physical motors here)
        if self._simulation_action_sink is not None:
            self._simulation_action_sink(executed_action)

        # Step 11: Report generation & optional inspection history storage
        report = InspectionReportGenerator.create_report(assessment)
        should_save = (
            self.system_config.save_history if save_history is None else save_history
        )
        if should_save:
            self.history.append(report)

        return SystemCycleResult(
            controller_label=self.controller_label,
            sensor_reading=reading,
            observation=nav_obs,
            assessment=assessment,
            requested_action=requested_action,
            requested_action_name=ACTION_NAMES.get(requested_action, "UNKNOWN"),
            safety_decision=safety_decision,
            executed_action=executed_action,
            executed_action_name=safety_decision.action_name,
            report=report,
        )

    def run_simulation_step(
        self,
        include_camera: bool = True,
        save_history: Optional[bool] = None,
    ) -> SystemCycleResult:
        """Acquire one simulated sensor step and run the complete Stage 7 workflow."""
        if self.system_config.mode != "simulation":
            raise RuntimeError("run_simulation_step requires simulation mode.")
        pipeline = self._get_pipeline()
        reading = pipeline.read_forward_step(include_camera=include_camera)
        return self.process_reading(
            reading, now_timestamp=reading.timestamp, save_history=save_history
        )

    def close(self) -> None:
        """Cleanly release any opened pipeline or encoder resources."""
        if self._pipeline is not None:
            self._pipeline.close()
            self._pipeline = None
        if self._obs_encoder_env is not None:
            self._obs_encoder_env.close()
            self._obs_encoder_env = None

    def __enter__(self) -> "MineInspectionSystem":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
