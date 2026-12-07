"""Central Stage 6 inspection and hazard assessment engine."""

from dataclasses import dataclass
import time
from typing import Literal, Optional

from python.config.settings import InspectionConfig
from python.inspection.obstacle_assessor import (
    ForwardObstacleAssessment,
    ForwardObstacleAssessor,
)
from python.inspection.reliability_assessor import (
    ReliabilityAssessment,
    ReliabilityAssessor,
)
from python.inspection.temperature_assessor import (
    TemperatureAssessment,
    TemperatureAssessor,
)
from python.inspection.visual_inspector import VisualInspectionResult, VisualInspector
from python.perception.sensor_data import SensorReading
from python.perception.sensor_fusion import NavigationObservation

InspectionStatus = Literal[
    "NORMAL OBSERVATIONS",
    "CAUTION",
    "WARNING",
    "CRITICAL",
    "INSUFFICIENT DATA",
]

PERMANENT_LIMITATION_STATEMENT = (
    "Assessment is based only on the available camera, forward ultrasonic, and "
    "temperature observations. Gas concentration, oxygen levels, and structural "
    "stability have not been measured. This system does not certify mine safety."
)


@dataclass(frozen=True)
class InspectionAssessment:
    """Complete structured inspection result combining all Stage 6 assessors."""

    timestamp: float
    source_label: str
    overall_status: InspectionStatus
    visual: VisualInspectionResult
    obstacle: ForwardObstacleAssessment
    temperature: TemperatureAssessment
    reliability: ReliabilityAssessment
    warnings: tuple[str, ...]
    recommendation: str
    limitations: tuple[str, ...]


class InspectionAssessmentEngine:
    """Combines visual, ultrasonic, thermal, and reliability assessments using priority rules."""

    def __init__(self, config: Optional[InspectionConfig] = None) -> None:
        self.config = config or InspectionConfig()
        self.visual_inspector = VisualInspector(inspection_config=self.config)
        self.obstacle_assessor = ForwardObstacleAssessor(config=self.config)
        self.temperature_assessor = TemperatureAssessor(config=self.config)
        self.reliability_assessor = ReliabilityAssessor(config=self.config)

    def assess(
        self,
        sensor_reading: SensorReading,
        nav_obs: Optional[NavigationObservation] = None,
        estop_active: bool = False,
        now_timestamp: Optional[float] = None,
    ) -> InspectionAssessment:
        """Run all assessors and assign overall status with transparent priority rules."""
        now_ts = now_timestamp if now_timestamp is not None else time.time()

        visual_res = self.visual_inspector.inspect(
            sensor_reading.camera_frame if sensor_reading.camera_valid else None,
            source=sensor_reading.camera_source,
            timestamp=nav_obs.camera_timestamp if nav_obs else sensor_reading.timestamp,
        )
        obstacle_res = self.obstacle_assessor.assess(
            distance_cm=sensor_reading.ultrasonic_distance_cm,
            ultrasonic_valid=sensor_reading.ultrasonic_valid,
            sensor_timestamp=sensor_reading.timestamp,
            now_timestamp=now_ts,
        )
        temp_res = self.temperature_assessor.assess(
            ambient_temp_c=sensor_reading.ambient_temp_c,
            object_temp_c=sensor_reading.object_temp_c,
            thermal_valid=sensor_reading.thermal_valid,
            sensor_timestamp=sensor_reading.timestamp,
            now_timestamp=now_ts,
        )

        skew = nav_obs.sensor_time_skew_s if nav_obs is not None else None
        reliability_res = self.reliability_assessor.assess(
            visual=visual_res,
            obstacle=obstacle_res,
            temperature=temp_res,
            sensor_time_skew_s=skew,
        )

        warnings: list[str] = []
        if estop_active:
            warnings.append("Emergency stop is active.")
        if obstacle_res.status in ("CRITICAL_STOP", "OBSTACLE_DETECTED"):
            warnings.extend(obstacle_res.notes)
        if temp_res.warning_triggered:
            warnings.extend(temp_res.notes)
        if reliability_res.has_conflict:
            warnings.append("Conflicting ultrasonic and visual observations detected.")
        if reliability_res.unavailable_sensors:
            warnings.append(
                f"Unavailable sensors: {', '.join(reliability_res.unavailable_sensors)}."
            )

        # Priority rules:
        # 1. CRITICAL: emergency stop, critical forward obstacle, or high thermal anomaly
        if (
            estop_active
            or obstacle_res.status == "CRITICAL_STOP"
            or temp_res.status == "HIGH_ANOMALY"
        ):
            status: InspectionStatus = "CRITICAL"
            recommendation = (
                "Stop immediately. Do not advance until the critical obstacle or "
                "high-temperature anomaly is inspected by personnel."
            )
        # 2. INSUFFICIENT DATA: critical forward ultrasonic missing/invalid/stale
        #    or both camera and thermal unavailable
        elif obstacle_res.status == "UNKNOWN_INVALID" or (
            not visual_res.valid and not temp_res.valid
        ):
            status = "INSUFFICIENT DATA"
            recommendation = (
                "Stop and verify sensor connections/freshness before proceeding. "
                "Available observations are insufficient."
            )
        # 3. WARNING: obstacle detected (<35cm), elevated thermal reading, or conflict
        elif (
            obstacle_res.status == "OBSTACLE_DETECTED"
            or temp_res.status == "ELEVATED"
            or reliability_res.has_conflict
        ):
            status = "WARNING"
            recommendation = (
                "Stop and reassess the forward path and elevated sensor readings "
                "before taking any further movement."
            )
        # 4. CAUTION: caution distance (<60cm), poor/uncertain visibility, or missing auxiliary sensor
        elif (
            obstacle_res.status == "CAUTION"
            or visual_res.status != "VALID_VISUAL"
            or temp_res.status == "UNAVAILABLE"
            or reliability_res.overall_certainty == "UNCERTAIN"
        ):
            status = "CAUTION"
            if visual_res.is_low_light or visual_res.status == "POOR_QUALITY":
                recommendation = (
                    "Proceed only with caution or pause to improve torch illumination "
                    "and collect clearer observations."
                )
            else:
                recommendation = (
                    "Stop or proceed cautiously and reassess the forward path."
                )
        # 5. NORMAL OBSERVATIONS: all available sensors valid, clear, and consistent
        else:
            status = "NORMAL OBSERVATIONS"
            recommendation = (
                "No configured warning condition detected in current forward "
                "observations; continue cautious inspection."
            )

        limitations = (
            PERMANENT_LIMITATION_STATEMENT,
            "Ultrasonic sensing covers forward distance only; side and rear clearances are unmeasured.",
            "GY-906 provides point temperature only and is not a thermal camera.",
        )

        return InspectionAssessment(
            timestamp=now_ts,
            source_label=sensor_reading.source_label,
            overall_status=status,
            visual=visual_res,
            obstacle=obstacle_res,
            temperature=temp_res,
            reliability=reliability_res,
            warnings=tuple(dict.fromkeys(warnings)),
            recommendation=recommendation,
            limitations=limitations,
        )
