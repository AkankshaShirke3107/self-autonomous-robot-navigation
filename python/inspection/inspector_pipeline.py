"""Integration of Stage 6 inspection assessment with sensor fusion and SafetyController.

Important:
- Inspection assessment describes observed conditions only.
- SafetyController retains final authority over every movement action.
- Simulation mode remains the default; hardware and PPO motor activation stay disabled.
"""

from dataclasses import dataclass
import time
from typing import Optional

from python.config.settings import InspectionConfig, SafetyConfig
from python.inspection.assessment_engine import (
    InspectionAssessment,
    InspectionAssessmentEngine,
)
from python.inspection.history_store import InspectionHistoryStore
from python.inspection.report_generator import (
    InspectionReport,
    InspectionReportGenerator,
)
from python.navigation.safety import (
    ACTION_STOP,
    SafetyController,
    SafetyDecision,
)
from python.perception.sensor_data import SensorReading
from python.perception.sensor_fusion import NavigationObservation, SensorFusion


@dataclass(frozen=True)
class InspectionCycleOutput:
    """Combined output of perception fusion, Stage 6 assessment, and SafetyController."""

    observation: NavigationObservation
    assessment: InspectionAssessment
    report: InspectionReport
    safety_decision: SafetyDecision


class MineInspector:
    """Runs Stage 6 inspection alongside existing SensorFusion and SafetyController."""

    def __init__(
        self,
        inspection_config: Optional[InspectionConfig] = None,
        safety_config: Optional[SafetyConfig] = None,
        safety_controller: Optional[SafetyController] = None,
        history_store: Optional[InspectionHistoryStore] = None,
    ) -> None:
        self.config = inspection_config or InspectionConfig()
        self.safety = safety_controller or SafetyController(safety_config or SafetyConfig())
        self.engine = InspectionAssessmentEngine(config=self.config)
        self.fusion = SensorFusion()
        self.history = history_store

    def process_reading(
        self,
        reading: SensorReading,
        proposed_action: int = ACTION_STOP,
        save_to_history: bool = False,
        now_timestamp: Optional[float] = None,
    ) -> InspectionCycleOutput:
        """Assess a SensorReading and verify proposed_action via SafetyController.

        SafetyController always has final authority over the returned SafetyDecision.
        """
        now_ts = now_timestamp if now_timestamp is not None else time.time()

        # Run visual inspection first to obtain VisualFeatures for SensorFusion
        visual_res = self.engine.visual_inspector.inspect(
            reading.camera_frame if reading.camera_valid else None,
            source=reading.camera_source,
            timestamp=reading.timestamp,
        )
        nav_obs = self.fusion.fuse(reading, visual_res.features, now_timestamp=now_ts)

        assessment = self.engine.assess(
            sensor_reading=reading,
            nav_obs=nav_obs,
            estop_active=self.safety.emergency_stop,
            now_timestamp=now_ts,
        )
        report = InspectionReportGenerator.create_report(assessment)
        safety_decision = self.safety.filter_action(
            proposed_action, nav_obs, now_timestamp=now_ts
        )

        if save_to_history and self.history is not None:
            self.history.append(report)

        return InspectionCycleOutput(
            observation=nav_obs,
            assessment=assessment,
            report=report,
            safety_decision=safety_decision,
        )
