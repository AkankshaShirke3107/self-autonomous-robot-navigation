"""Deterministic unit tests for Stage 6 inspection and hazard assessment."""

import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np

from python.config.settings import InspectionConfig, SafetyConfig
from python.inspection.assessment_engine import (
    PERMANENT_LIMITATION_STATEMENT,
    InspectionAssessmentEngine,
)
from python.inspection.history_store import InspectionHistoryStore
from python.inspection.inspector_pipeline import MineInspector
from python.inspection.obstacle_assessor import ForwardObstacleAssessor
from python.inspection.report_generator import InspectionReportGenerator
from python.inspection.temperature_assessor import TemperatureAssessor
from python.inspection.visual_inspector import VisualInspector
from python.navigation.safety import ACTION_FORWARD, ACTION_STOP, SafetyController
from python.perception.sensor_data import SensorReading


def _make_clear_frame() -> np.ndarray:
    """Create a bright, high-contrast, sharp BGR frame without excessive center edges."""
    rng = np.random.default_rng(1)
    frame = np.full((120, 160, 3), 120, dtype=np.uint8)
    # Add gentle left/right border texture for contrast & clarity while keeping center clean
    cv2.rectangle(frame, (8, 15), (42, 105), (185, 185, 185), 2)
    cv2.rectangle(frame, (118, 15), (152, 105), (185, 185, 185), 2)
    noise = rng.integers(-6, 7, size=(120, 160, 3), dtype=np.int16)
    return np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _make_dark_frame() -> np.ndarray:
    frame = np.full((120, 160, 3), 15, dtype=np.uint8)
    cv2.rectangle(frame, (10, 20), (45, 95), (35, 35, 35), 2)
    return frame


def _make_cluttered_center_frame() -> np.ndarray:
    frame = np.full((120, 160, 3), 130, dtype=np.uint8)
    for y in range(15, 105, 8):
        cv2.line(frame, (55, y), (105, y), (20, 20, 20), 2)
    for x in range(55, 106, 8):
        cv2.line(frame, (x, 15), (x, 105), (20, 20, 20), 2)
    return frame


def _make_reading(
    *,
    ts: float = 1000.0,
    dist_cm: float | None = 120.0,
    us_valid: bool = True,
    amb_c: float | None = 25.0,
    obj_c: float | None = 27.0,
    th_valid: bool = True,
    frame: np.ndarray | None = None,
    cam_valid: bool = True,
) -> SensorReading:
    if frame is None and cam_valid:
        frame = _make_clear_frame()
    return SensorReading(
        timestamp=ts,
        is_simulated=True,
        servo_angle_deg=90,
        servo_position_label="forward",
        ultrasonic_distance_cm=dist_cm if us_valid else None,
        ultrasonic_valid=us_valid,
        ambient_temp_c=amb_c if th_valid else None,
        object_temp_c=obj_c if th_valid else None,
        thermal_valid=th_valid,
        camera_frame=frame if cam_valid else None,
        camera_valid=cam_valid,
        camera_source="simulated" if cam_valid else "none",
        scan_distances_cm={},
    )


class TestVisualInspector(unittest.TestCase):
    def test_1_valid_camera_observation(self) -> None:
        inspector = VisualInspector()
        res = inspector.inspect(_make_clear_frame(), source="simulated", timestamp=100.0)
        self.assertTrue(res.valid)
        self.assertEqual(res.status, "VALID_VISUAL")
        self.assertFalse(res.is_low_light)

    def test_2_invalid_camera_frame(self) -> None:
        inspector = VisualInspector()
        res = inspector.inspect(None, source="none", timestamp=100.0)
        self.assertFalse(res.valid)
        self.assertEqual(res.status, "INVALID_FRAME")

    def test_3_low_light_condition(self) -> None:
        inspector = VisualInspector()
        res = inspector.inspect(_make_dark_frame(), source="simulated", timestamp=100.0)
        self.assertTrue(res.valid)
        self.assertTrue(res.is_low_light)
        self.assertEqual(res.status, "POOR_QUALITY")


class TestObstacleAndTemperatureAssessors(unittest.TestCase):
    def test_4_valid_ultrasonic_reading(self) -> None:
        assessor = ForwardObstacleAssessor()
        res = assessor.assess(120.0, True, sensor_timestamp=100.0, now_timestamp=100.1)
        self.assertTrue(res.valid)
        self.assertEqual(res.status, "CLEAR")
        self.assertFalse(res.stop_required)

    def test_5_missing_ultrasonic_reading(self) -> None:
        assessor = ForwardObstacleAssessor()
        res = assessor.assess(None, False, sensor_timestamp=100.0, now_timestamp=100.1)
        self.assertFalse(res.valid)
        self.assertEqual(res.status, "UNKNOWN_INVALID")
        self.assertTrue(res.stop_required)

    def test_6_stale_ultrasonic_reading(self) -> None:
        assessor = ForwardObstacleAssessor(InspectionConfig(max_sensor_age_s=0.5))
        res = assessor.assess(150.0, True, sensor_timestamp=100.0, now_timestamp=101.5)
        self.assertFalse(res.valid)
        self.assertTrue(res.stale)
        self.assertEqual(res.status, "UNKNOWN_INVALID")
        self.assertTrue(res.stop_required)

    def test_7_obstacle_distance_classification(self) -> None:
        assessor = ForwardObstacleAssessor()
        self.assertEqual(assessor.assess(15.0, True, 100.0, 100.1).status, "CRITICAL_STOP")
        self.assertEqual(assessor.assess(28.0, True, 100.0, 100.1).status, "OBSTACLE_DETECTED")
        self.assertEqual(assessor.assess(45.0, True, 100.0, 100.1).status, "CAUTION")
        self.assertEqual(assessor.assess(95.0, True, 100.0, 100.1).status, "CLEAR")

    def test_8_normal_temperature_reading(self) -> None:
        assessor = TemperatureAssessor()
        res = assessor.assess(25.0, 27.0, True, sensor_timestamp=100.0, now_timestamp=100.1)
        self.assertTrue(res.valid)
        self.assertEqual(res.status, "NORMAL")
        self.assertFalse(res.warning_triggered)

    def test_9_temperature_anomaly_without_fire_claim(self) -> None:
        assessor = TemperatureAssessor()
        res = assessor.assess(25.0, 52.0, True, sensor_timestamp=100.0, now_timestamp=100.1)
        self.assertTrue(res.valid)
        self.assertEqual(res.status, "ELEVATED")
        self.assertTrue(res.warning_triggered)
        self.assertNotIn("fire", " ".join(res.notes).lower())

        high_res = assessor.assess(25.0, 80.0, True, sensor_timestamp=100.0, now_timestamp=100.1)
        self.assertEqual(high_res.status, "HIGH_ANOMALY")

    def test_10_invalid_temperature_reading(self) -> None:
        assessor = TemperatureAssessor()
        res = assessor.assess(None, None, False, sensor_timestamp=100.0, now_timestamp=100.1)
        self.assertFalse(res.valid)
        self.assertEqual(res.status, "UNAVAILABLE")


class TestAssessmentEngineReportsAndHistory(unittest.TestCase):
    def test_11_conflicting_sensor_observations(self) -> None:
        engine = InspectionAssessmentEngine()
        reading = _make_reading(
            ts=1000.0, dist_cm=150.0, us_valid=True, frame=_make_cluttered_center_frame()
        )
        assessment = engine.assess(reading, now_timestamp=1000.1)
        self.assertTrue(assessment.reliability.has_conflict)
        self.assertEqual(assessment.reliability.overall_certainty, "UNCERTAIN")
        self.assertEqual(assessment.overall_status, "WARNING")

    def test_12_insufficient_data_classification(self) -> None:
        engine = InspectionAssessmentEngine()
        reading = _make_reading(ts=1000.0, dist_cm=None, us_valid=False)
        assessment = engine.assess(reading, now_timestamp=1000.1)
        self.assertEqual(assessment.overall_status, "INSUFFICIENT DATA")
        self.assertEqual(assessment.reliability.overall_certainty, "UNKNOWN")

    def test_13_critical_status_priority(self) -> None:
        engine = InspectionAssessmentEngine()
        # Even with poor lighting and unavailable thermal, < 20 cm obstacle must be CRITICAL
        reading = _make_reading(
            ts=1000.0,
            dist_cm=14.0,
            us_valid=True,
            th_valid=False,
            frame=_make_dark_frame(),
        )
        assessment = engine.assess(reading, now_timestamp=1000.1)
        self.assertEqual(assessment.overall_status, "CRITICAL")

    def test_14_and_15_report_generation_and_json_validity(self) -> None:
        engine = InspectionAssessmentEngine()
        reading = _make_reading(ts=1000.0, dist_cm=42.0, us_valid=True, frame=_make_dark_frame())
        assessment = engine.assess(reading, now_timestamp=1000.1)
        report = InspectionReportGenerator.create_report(assessment, report_id="INSP-TEST-01")

        text = report.to_text()
        self.assertIn("INSPECTION REPORT", text)
        self.assertIn("Status: CAUTION", text)
        self.assertIn(PERMANENT_LIMITATION_STATEMENT, text)

        parsed = json.loads(report.to_json())
        self.assertEqual(parsed["report_id"], "INSP-TEST-01")
        self.assertEqual(parsed["overall_status"], "CAUTION")
        self.assertIn("forward_obstacle", parsed)
        self.assertIn("temperature_readings", parsed)
        self.assertIn(PERMANENT_LIMITATION_STATEMENT, parsed["limitations"])

    def test_16_17_18_inspection_history_save_load_and_corrupted(self) -> None:
        engine = InspectionAssessmentEngine()
        r1 = InspectionReportGenerator.create_report(
            engine.assess(_make_reading(ts=1000.0), now_timestamp=1000.1),
            report_id="R-1",
        )
        r2 = InspectionReportGenerator.create_report(
            engine.assess(_make_reading(ts=1001.0, dist_cm=16.0), now_timestamp=1001.1),
            report_id="R-2",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            hist_path = Path(tmpdir) / "history.json"
            store = InspectionHistoryStore(str(hist_path))

            # Append twice without overwriting first record
            store.append(r1)
            store.append(r2)
            loaded = store.load()
            self.assertFalse(loaded.corrupted)
            self.assertEqual([rec["report_id"] for rec in loaded.records], ["R-1", "R-2"])

            # Corrupt the file and verify safe load + backup recovery on next append
            hist_path.write_text("{broken json!!!", encoding="utf-8")
            corrupted_res = store.load()
            self.assertTrue(corrupted_res.corrupted)
            self.assertEqual(corrupted_res.records, [])

            store.append(r1)
            recovered = store.load()
            self.assertFalse(recovered.corrupted)
            self.assertEqual(len(recovered.records), 1)
            backups = list(Path(tmpdir).glob("history.json.corrupted.*"))
            self.assertEqual(len(backups), 1)

    def test_19_sensor_failure_handling(self) -> None:
        engine = InspectionAssessmentEngine()
        reading = _make_reading(ts=1000.0, dist_cm=110.0, us_valid=True, th_valid=False)
        assessment = engine.assess(reading, now_timestamp=1000.1)
        self.assertEqual(assessment.overall_status, "CAUTION")
        self.assertIn("gy906_thermal", assessment.reliability.unavailable_sensors)
        self.assertFalse(assessment.temperature.valid)

    def test_20_safety_controller_independence(self) -> None:
        safety = SafetyController(SafetyConfig(emergency_stop_distance_cm=20.0))
        inspector = MineInspector(safety_controller=safety)

        # Critical close obstacle -> SafetyController overrides FORWARD to STOP
        close_reading = _make_reading(ts=1000.0, dist_cm=12.0, us_valid=True)
        out = inspector.process_reading(
            close_reading, proposed_action=ACTION_FORWARD, now_timestamp=1000.1
        )
        self.assertEqual(out.assessment.overall_status, "CRITICAL")
        self.assertTrue(out.safety_decision.overridden)
        self.assertEqual(out.safety_decision.action, ACTION_STOP)

        # Even if inspection is NORMAL OBSERVATIONS, active E-stop forces STOP
        safety.trigger_estop()
        clear_reading = _make_reading(ts=1001.0, dist_cm=150.0, us_valid=True)
        out2 = inspector.process_reading(
            clear_reading, proposed_action=ACTION_FORWARD, now_timestamp=1001.1
        )
        self.assertEqual(out2.assessment.overall_status, "CRITICAL")
        self.assertTrue(out2.safety_decision.overridden)
        self.assertEqual(out2.safety_decision.action, ACTION_STOP)


if __name__ == "__main__":
    unittest.main()
