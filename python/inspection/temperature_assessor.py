"""GY-906 (MLX90614) temperature assessment component.

Note: The GY-906 measures point object and ambient temperatures only. It is NOT
a thermal camera and cannot independently confirm fire or a specific hazard.
"""

from dataclasses import dataclass
import time
from typing import Literal, Optional

from python.config.settings import InspectionConfig

TemperatureStatus = Literal["NORMAL", "ELEVATED", "HIGH_ANOMALY", "UNAVAILABLE"]


@dataclass(frozen=True)
class TemperatureAssessment:
    """Structured temperature evaluation from GY-906 readings."""

    status: TemperatureStatus
    valid: bool
    stale: bool
    timestamp: Optional[float]
    ambient_temp_c: Optional[float]
    object_temp_c: Optional[float]
    delta_temp_c: Optional[float]
    warning_triggered: bool
    notes: tuple[str, ...]


class TemperatureAssessor:
    """Evaluates GY-906 ambient and object temperatures against configurable thresholds."""

    def __init__(self, config: Optional[InspectionConfig] = None) -> None:
        self.config = config or InspectionConfig()

    def assess(
        self,
        ambient_temp_c: Optional[float],
        object_temp_c: Optional[float],
        thermal_valid: bool,
        sensor_timestamp: Optional[float],
        now_timestamp: Optional[float] = None,
    ) -> TemperatureAssessment:
        """Assess GY-906 readings; missing, stale, or invalid values report UNAVAILABLE."""
        now_ts = now_timestamp if now_timestamp is not None else time.time()
        stale = (
            sensor_timestamp is None
            or (now_ts - sensor_timestamp) > self.config.max_sensor_age_s
        )

        if (
            not thermal_valid
            or stale
            or ambient_temp_c is None
            or object_temp_c is None
        ):
            reason = (
                "Temperature reading is stale."
                if stale and thermal_valid
                else "Temperature sensor data is unavailable or invalid."
            )
            return TemperatureAssessment(
                status="UNAVAILABLE",
                valid=False,
                stale=stale,
                timestamp=sensor_timestamp,
                ambient_temp_c=None,
                object_temp_c=None,
                delta_temp_c=None,
                warning_triggered=False,
                notes=(reason,),
            )

        delta_c = round(object_temp_c - ambient_temp_c, 2)
        notes: list[str] = []

        if object_temp_c >= self.config.object_temp_critical_c:
            notes.append(
                f"High object temperature anomaly ({object_temp_c:.2f} C >= "
                f"{self.config.object_temp_critical_c:.1f} C threshold) requires immediate attention."
            )
            status: TemperatureStatus = "HIGH_ANOMALY"
            warning = True
        elif (
            object_temp_c >= self.config.object_temp_warning_c
            or ambient_temp_c >= self.config.ambient_temp_warning_c
            or delta_c >= self.config.temp_delta_warning_c
        ):
            notes.append(
                f"Elevated temperature observation (Obj={object_temp_c:.2f} C, "
                f"Amb={ambient_temp_c:.2f} C, Delta={delta_c:+.2f} C) requires attention."
            )
            status = "ELEVATED"
            warning = True
        else:
            notes.append("No configured temperature anomaly detected.")
            status = "NORMAL"
            warning = False

        return TemperatureAssessment(
            status=status,
            valid=True,
            stale=False,
            timestamp=sensor_timestamp,
            ambient_temp_c=round(ambient_temp_c, 2),
            object_temp_c=round(object_temp_c, 2),
            delta_temp_c=delta_c,
            warning_triggered=warning,
            notes=tuple(notes),
        )
