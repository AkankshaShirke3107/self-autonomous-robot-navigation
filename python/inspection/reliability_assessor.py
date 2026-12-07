"""Observation reliability and uncertainty assessment component."""

from dataclasses import dataclass
from typing import Literal, Optional

from python.config.settings import InspectionConfig
from python.inspection.obstacle_assessor import ForwardObstacleAssessment
from python.inspection.temperature_assessor import TemperatureAssessment
from python.inspection.visual_inspector import VisualInspectionResult

CertaintyLevel = Literal["KNOWN", "UNCERTAIN", "UNKNOWN"]


@dataclass(frozen=True)
class ReliabilityAssessment:
    """Explicit breakdown of known, uncertain, and unknown observation states."""

    overall_certainty: CertaintyLevel
    forward_path_state: CertaintyLevel
    visual_state: CertaintyLevel
    thermal_state: CertaintyLevel
    has_conflict: bool
    unavailable_sensors: tuple[str, ...]
    uncertainty_reasons: tuple[str, ...]
    sensor_time_skew_s: Optional[float]


class ReliabilityAssessor:
    """Evaluates observation reliability across camera, ultrasonic, and thermal sensors."""

    def __init__(self, config: Optional[InspectionConfig] = None) -> None:
        self.config = config or InspectionConfig()

    def assess(
        self,
        visual: VisualInspectionResult,
        obstacle: ForwardObstacleAssessment,
        temperature: TemperatureAssessment,
        sensor_time_skew_s: Optional[float] = None,
    ) -> ReliabilityAssessment:
        """Distinguish KNOWN, UNCERTAIN, and UNKNOWN conditions transparently."""
        unavailable: list[str] = []
        reasons: list[str] = []

        # 1. Ultrasonic forward-path certainty
        if not obstacle.valid or obstacle.stale:
            forward_state: CertaintyLevel = "UNKNOWN"
            unavailable.append("forward_ultrasonic")
            reasons.append("Forward ultrasonic distance is missing, invalid, or stale.")
        else:
            forward_state = "KNOWN"

        # 2. Visual certainty (invalid vs poor quality/uncertain vs known)
        if not visual.valid:
            visual_state: CertaintyLevel = "UNKNOWN"
            unavailable.append("webcam")
            reasons.append("Camera frame is unavailable or invalid.")
        elif visual.status in ("POOR_QUALITY", "UNCERTAIN", "POSSIBLE_VISUAL_OBSTRUCTION"):
            visual_state = "UNCERTAIN"
            reasons.extend(visual.notes)
        else:
            visual_state = "KNOWN"

        # 3. Thermal certainty
        if not temperature.valid or temperature.stale:
            thermal_state: CertaintyLevel = "UNKNOWN"
            unavailable.append("gy906_thermal")
            reasons.append("GY-906 thermal temperature data is unavailable or stale.")
        else:
            thermal_state = "KNOWN"

        # 4. Timestamp synchronization skew
        skew_high = (
            sensor_time_skew_s is not None
            and sensor_time_skew_s > self.config.max_time_skew_s
        )
        if skew_high:
            reasons.append(
                f"Sensor timestamp difference ({sensor_time_skew_s:.2f}s) exceeds "
                f"{self.config.max_time_skew_s:.2f}s threshold."
            )

        # 5. Conflicting observations between ultrasonic and visual cues
        has_conflict = False
        if obstacle.valid and visual.valid and obstacle.distance_cm is not None:
            if (
                obstacle.status == "CLEAR"
                and obstacle.distance_cm >= 100.0
                and visual.possible_obstacle_region
            ):
                has_conflict = True
                reasons.append(
                    "Conflicting observations: ultrasonic reads clear ahead while "
                    "camera shows dense center visual features."
                )
            elif (
                obstacle.status in ("CRITICAL_STOP", "OBSTACLE_DETECTED")
                and not visual.possible_obstacle_region
                and not visual.is_low_light
                and visual.contrast_std < self.config.min_contrast_std
            ):
                has_conflict = True
                reasons.append(
                    "Conflicting observations: ultrasonic detects a close obstacle "
                    "while camera shows a featureless low-contrast view."
                )

        # Side and rear regions are permanently unmeasured by this hardware
        reasons.append("Side and rear areas have not been inspected (forward sensor only).")

        # Overall certainty classification
        if forward_state == "UNKNOWN" or (
            visual_state == "UNKNOWN" and thermal_state == "UNKNOWN"
        ):
            overall: CertaintyLevel = "UNKNOWN"
        elif (
            has_conflict
            or skew_high
            or visual_state != "KNOWN"
            or thermal_state == "UNKNOWN"
        ):
            overall = "UNCERTAIN"
        else:
            overall = "KNOWN"

        # Deduplicate preserving order
        dedup_reasons = tuple(dict.fromkeys(reasons))
        return ReliabilityAssessment(
            overall_certainty=overall,
            forward_path_state=forward_state,
            visual_state=visual_state,
            thermal_state=thermal_state,
            has_conflict=has_conflict,
            unavailable_sensors=tuple(unavailable),
            uncertainty_reasons=dedup_reasons,
            sensor_time_skew_s=sensor_time_skew_s,
        )
