"""Human-readable text and JSON inspection report generator (Stage 6)."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import Any, Dict, Optional
import uuid

from python.inspection.assessment_engine import InspectionAssessment


@dataclass(frozen=True)
class InspectionReport:
    """Structured report generated from an InspectionAssessment."""

    report_id: str
    timestamp_iso: str
    timestamp: float
    source_label: str
    overall_status: str
    visual_observations: Dict[str, Any]
    forward_obstacle: Dict[str, Any]
    temperature_readings: Dict[str, Any]
    sensor_validity: Dict[str, bool]
    uncertainty_and_missing: Dict[str, Any]
    warnings: tuple[str, ...]
    recommendation: str
    limitations: tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize report to a JSON-compatible dictionary."""
        return {
            "report_id": self.report_id,
            "timestamp_iso": self.timestamp_iso,
            "timestamp": self.timestamp,
            "source_label": self.source_label,
            "overall_status": self.overall_status,
            "visual_observations": self.visual_observations,
            "forward_obstacle": self.forward_obstacle,
            "temperature_readings": self.temperature_readings,
            "sensor_validity": self.sensor_validity,
            "uncertainty_and_missing": self.uncertainty_and_missing,
            "warnings": list(self.warnings),
            "recommendation": self.recommendation,
            "limitations": list(self.limitations),
        }

    def to_json(self, indent: int = 2) -> str:
        """Render report as formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def to_text(self) -> str:
        """Render report as human-readable inspection text."""
        lines = [
            "INSPECTION REPORT",
            f"Report ID: {self.report_id}",
            f"Timestamp: {self.timestamp_iso} ({self.source_label})",
            f"Status: {self.overall_status}",
            "",
            "Observations:",
        ]

        if self.forward_obstacle["valid"]:
            lines.append(
                f"- Forward ultrasonic: {self.forward_obstacle['distance_cm']:.1f} cm "
                f"({self.forward_obstacle['status']})"
            )
        else:
            lines.append("- Forward ultrasonic: UNAVAILABLE / INVALID")

        if self.visual_observations["valid"]:
            lines.append(
                f"- Visual observation: {self.visual_observations['status']} "
                f"(brightness={self.visual_observations['mean_brightness']:.1f}, "
                f"low_light={self.visual_observations['is_low_light']}, "
                f"contrast={self.visual_observations['contrast_std']:.1f})"
            )
        else:
            lines.append("- Visual observation: INVALID / UNAVAILABLE CAMERA FRAME")

        if self.temperature_readings["valid"]:
            lines.append(
                f"- Temperature (GY-906): {self.temperature_readings['status']} "
                f"(Amb={self.temperature_readings['ambient_temp_c']:.2f} C, "
                f"Obj={self.temperature_readings['object_temp_c']:.2f} C, "
                f"Delta={self.temperature_readings['delta_temp_c']:+.2f} C)"
            )
        else:
            lines.append("- Temperature (GY-906): UNAVAILABLE / INVALID")

        lines.append("")
        lines.append(
            f"Uncertainty & Reliability ({self.uncertainty_and_missing['overall_certainty']}):"
        )
        if self.uncertainty_and_missing["unavailable_sensors"]:
            lines.append(
                "- Unavailable sensors: "
                + ", ".join(self.uncertainty_and_missing["unavailable_sensors"])
            )
        for reason in self.uncertainty_and_missing["reasons"]:
            lines.append(f"- {reason}")

        if self.warnings:
            lines.append("")
            lines.append("Warnings:")
            for w in self.warnings:
                lines.append(f"- {w}")

        lines.append("")
        lines.append("Recommendation:")
        lines.append(f"- {self.recommendation}")

        lines.append("")
        lines.append("Limitations:")
        for lim in self.limitations:
            lines.append(f"- {lim}")

        return "\n".join(lines)


class InspectionReportGenerator:
    """Builds structured InspectionReport instances from InspectionAssessment."""

    @staticmethod
    def create_report(
        assessment: InspectionAssessment,
        report_id: Optional[str] = None,
    ) -> InspectionReport:
        dt = datetime.fromtimestamp(assessment.timestamp, tz=timezone.utc)
        rid = report_id or f"INSP-{dt.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"

        visual_dict = {
            "status": assessment.visual.status,
            "valid": assessment.visual.valid,
            "source": assessment.visual.source,
            "mean_brightness": assessment.visual.mean_brightness,
            "is_low_light": assessment.visual.is_low_light,
            "contrast_std": assessment.visual.contrast_std,
            "clarity_score": assessment.visual.clarity_score,
            "possible_obstacle_region": assessment.visual.possible_obstacle_region,
            "scene_changed": assessment.visual.scene_changed,
            "notes": list(assessment.visual.notes),
        }
        obstacle_dict = {
            "status": assessment.obstacle.status,
            "valid": assessment.obstacle.valid,
            "stale": assessment.obstacle.stale,
            "distance_cm": assessment.obstacle.distance_cm,
            "stop_required": assessment.obstacle.stop_required,
            "notes": list(assessment.obstacle.notes),
        }
        temp_dict = {
            "status": assessment.temperature.status,
            "valid": assessment.temperature.valid,
            "stale": assessment.temperature.stale,
            "ambient_temp_c": assessment.temperature.ambient_temp_c,
            "object_temp_c": assessment.temperature.object_temp_c,
            "delta_temp_c": assessment.temperature.delta_temp_c,
            "warning_triggered": assessment.temperature.warning_triggered,
            "notes": list(assessment.temperature.notes),
        }
        validity_dict = {
            "camera_valid": assessment.visual.valid,
            "ultrasonic_valid": assessment.obstacle.valid and not assessment.obstacle.stale,
            "thermal_valid": assessment.temperature.valid and not assessment.temperature.stale,
        }
        uncertainty_dict = {
            "overall_certainty": assessment.reliability.overall_certainty,
            "forward_path_state": assessment.reliability.forward_path_state,
            "visual_state": assessment.reliability.visual_state,
            "thermal_state": assessment.reliability.thermal_state,
            "has_conflict": assessment.reliability.has_conflict,
            "sensor_time_skew_s": assessment.reliability.sensor_time_skew_s,
            "unavailable_sensors": list(assessment.reliability.unavailable_sensors),
            "reasons": list(assessment.reliability.uncertainty_reasons),
        }

        return InspectionReport(
            report_id=rid,
            timestamp_iso=dt.isoformat(),
            timestamp=assessment.timestamp,
            source_label=assessment.source_label,
            overall_status=assessment.overall_status,
            visual_observations=visual_dict,
            forward_obstacle=obstacle_dict,
            temperature_readings=temp_dict,
            sensor_validity=validity_dict,
            uncertainty_and_missing=uncertainty_dict,
            warnings=assessment.warnings,
            recommendation=assessment.recommendation,
            limitations=assessment.limitations,
        )
