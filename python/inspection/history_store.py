"""Local JSON inspection-history store with safe append and corruption handling."""

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from python.inspection.report_generator import InspectionReport


@dataclass(frozen=True)
class HistoryLoadResult:
    """Result of loading inspection history records safely."""

    records: List[Dict[str, Any]]
    corrupted: bool
    error_message: Optional[str]


class InspectionHistoryStore:
    """Appends and loads inspection history records using a local JSON file."""

    def __init__(self, file_path: str = "logs/inspection_history.json") -> None:
        self.file_path = Path(file_path)

    def load(self) -> HistoryLoadResult:
        """Load existing history records safely without crashing on missing/corrupt files."""
        if not self.file_path.exists():
            return HistoryLoadResult(records=[], corrupted=False, error_message=None)

        try:
            raw_text = self.file_path.read_text(encoding="utf-8").strip()
            if not raw_text:
                return HistoryLoadResult(records=[], corrupted=False, error_message=None)

            data = json.loads(raw_text)
            if not isinstance(data, list):
                return HistoryLoadResult(
                    records=[],
                    corrupted=True,
                    error_message="History JSON root is not a list.",
                )

            valid_records = [item for item in data if isinstance(item, dict)]
            corrupted = len(valid_records) != len(data)
            err = "Some non-dict entries were skipped." if corrupted else None
            return HistoryLoadResult(
                records=valid_records, corrupted=corrupted, error_message=err
            )
        except (json.JSONDecodeError, OSError) as exc:
            return HistoryLoadResult(
                records=[],
                corrupted=True,
                error_message=f"Failed to parse history file: {exc}",
            )

    @staticmethod
    def report_to_record(report: InspectionReport) -> Dict[str, Any]:
        """Extract compact history record from an InspectionReport."""
        return {
            "report_id": report.report_id,
            "timestamp": report.timestamp,
            "timestamp_iso": report.timestamp_iso,
            "source_label": report.source_label,
            "overall_status": report.overall_status,
            "sensor_readings": {
                "forward_distance_cm": report.forward_obstacle.get("distance_cm"),
                "ambient_temp_c": report.temperature_readings.get("ambient_temp_c"),
                "object_temp_c": report.temperature_readings.get("object_temp_c"),
                "mean_brightness": report.visual_observations.get("mean_brightness"),
                "is_low_light": report.visual_observations.get("is_low_light"),
            },
            "sensor_validity": dict(report.sensor_validity),
            "unavailable_sensors": list(
                report.uncertainty_and_missing.get("unavailable_sensors", [])
            ),
            "warnings": list(report.warnings),
            "recommendation": report.recommendation,
        }

    def append(self, report: InspectionReport) -> Path:
        """Append a report record without overwriting valid previous records.

        If an existing history file is corrupted, it is preserved with a
        '.corrupted.<timestamp>' backup before starting a clean history file.
        """
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        load_res = self.load()

        if load_res.corrupted and self.file_path.exists():
            backup_path = self.file_path.with_name(
                f"{self.file_path.name}.corrupted.{int(time.time())}"
            )
            self.file_path.replace(backup_path)
            records: List[Dict[str, Any]] = []
        else:
            records = list(load_res.records)

        records.append(self.report_to_record(report))
        self.file_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        return self.file_path
