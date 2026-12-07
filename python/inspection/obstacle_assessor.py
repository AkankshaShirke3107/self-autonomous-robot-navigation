"""Fixed forward-facing HC-SR04 ultrasonic obstacle assessment.

Strictly forward distance only. Never fabricates left, right, or rear values,
never treats missing/invalid readings as clear space, and never recommends
blind reverse movement.
"""

from dataclasses import dataclass
import time
from typing import Literal, Optional

from python.config.settings import InspectionConfig

ObstacleStatus = Literal[
    "CLEAR",
    "CAUTION",
    "OBSTACLE_DETECTED",
    "CRITICAL_STOP",
    "UNKNOWN_INVALID",
]


@dataclass(frozen=True)
class ForwardObstacleAssessment:
    """Classification of forward distance from the fixed HC-SR04 sensor."""

    status: ObstacleStatus
    valid: bool
    stale: bool
    distance_cm: Optional[float]
    timestamp: Optional[float]
    stop_required: bool
    notes: tuple[str, ...]


class ForwardObstacleAssessor:
    """Classifies forward ultrasonic distance using configurable safety thresholds."""

    def __init__(self, config: Optional[InspectionConfig] = None) -> None:
        self.config = config or InspectionConfig()

    def assess(
        self,
        distance_cm: Optional[float],
        ultrasonic_valid: bool,
        sensor_timestamp: Optional[float],
        now_timestamp: Optional[float] = None,
    ) -> ForwardObstacleAssessment:
        """Assess forward clearance; invalid or stale data returns UNKNOWN_INVALID."""
        now_ts = now_timestamp if now_timestamp is not None else time.time()
        stale = (
            sensor_timestamp is None
            or (now_ts - sensor_timestamp) > self.config.max_sensor_age_s
        )

        if not ultrasonic_valid or stale or distance_cm is None:
            reason = (
                "Forward ultrasonic reading is stale; cannot confirm forward clearance."
                if stale and ultrasonic_valid
                else "Forward ultrasonic reading is missing or invalid; cannot confirm clear path."
            )
            return ForwardObstacleAssessment(
                status="UNKNOWN_INVALID",
                valid=False,
                stale=stale,
                distance_cm=None,
                timestamp=sensor_timestamp,
                stop_required=True,
                notes=(reason,),
            )

        dist = round(float(distance_cm), 2)
        if dist < self.config.critical_distance_cm:
            return ForwardObstacleAssessment(
                status="CRITICAL_STOP",
                valid=True,
                stale=False,
                distance_cm=dist,
                timestamp=sensor_timestamp,
                stop_required=True,
                notes=(
                    f"Critical forward obstacle at {dist:.1f} cm "
                    f"(< {self.config.critical_distance_cm:.1f} cm). Immediate stop required.",
                ),
            )

        if dist < self.config.obstacle_distance_cm:
            return ForwardObstacleAssessment(
                status="OBSTACLE_DETECTED",
                valid=True,
                stale=False,
                distance_cm=dist,
                timestamp=sensor_timestamp,
                stop_required=True,
                notes=(
                    f"Forward obstacle detected at {dist:.1f} cm "
                    f"(< {self.config.obstacle_distance_cm:.1f} cm).",
                ),
            )

        if dist < self.config.caution_distance_cm:
            return ForwardObstacleAssessment(
                status="CAUTION",
                valid=True,
                stale=False,
                distance_cm=dist,
                timestamp=sensor_timestamp,
                stop_required=False,
                notes=(
                    f"Forward object within caution range at {dist:.1f} cm "
                    f"(< {self.config.caution_distance_cm:.1f} cm).",
                ),
            )

        return ForwardObstacleAssessment(
            status="CLEAR",
            valid=True,
            stale=False,
            distance_cm=dist,
            timestamp=sensor_timestamp,
            stop_required=False,
            notes=(f"Forward ultrasonic distance is {dist:.1f} cm (clear ahead).",),
        )
