"""Unit tests for Stage 3 OpenCV visual perception, sensor fusion, and rule-based baseline."""

from pathlib import Path
import tempfile
import time
import unittest
import cv2
import numpy as np

from python.config.settings import (
    CameraConfig,
    NavigationBaselineConfig,
    VisionConfig,
)
from python.hardware.camera import CameraInterface
from python.navigation.rule_based import RuleBasedNavigator
from python.perception.sensor_data import SensorReading
from python.perception.sensor_fusion import SensorFusion
from python.perception.vision import VisualPerception


class TestVisualPerception(unittest.TestCase):
    def test_low_light_preprocessing_and_feature_extraction(self) -> None:
        vp = VisualPerception(VisionConfig(target_width=160, target_height=120))
        # Create a dark synthetic BGR image with edges concentrated on the left side
        dark_frame = np.full((240, 320, 3), 15, dtype=np.uint8)
        cv2.rectangle(dark_frame, (10, 20), (80, 200), (90, 90, 90), 2)
        cv2.line(dark_frame, (20, 40), (70, 180), (110, 110, 110), 2)

        gray, enhanced, raw_bright, enh_bright = vp.preprocess_frame(dark_frame)
        self.assertIsNotNone(gray)
        self.assertIsNotNone(enhanced)
        assert gray is not None and enhanced is not None
        self.assertEqual(gray.shape, (120, 160))
        self.assertEqual(enhanced.shape, (120, 160))
        self.assertGreaterEqual(enh_bright, raw_bright)

        features = vp.extract_features(dark_frame, source="simulated", timestamp=100.0)
        self.assertTrue(features.valid)
        self.assertTrue(features.is_low_light)
        self.assertEqual(features.source, "simulated")
        self.assertGreater(features.edge_density_left, features.edge_density_right)
        self.assertIn(features.preferred_direction_hint, ("center", "right"))

    def test_invalid_and_empty_frames_handled_safely(self) -> None:
        vp = VisualPerception()
        for bad_frame in (None, np.array([], dtype=np.uint8), np.zeros((1, 1, 3), dtype=np.uint8)):
            features = vp.extract_features(bad_frame, source="none")
            self.assertFalse(features.valid)
            self.assertEqual(features.preferred_direction_hint, "unknown")

    def test_recorded_video_fallback_with_visual_perception(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            video_file = Path(tmpdir) / "test_tunnel.avi"
            writer = cv2.VideoWriter(
                str(video_file),
                cv2.VideoWriter_fourcc(*"MJPG"),
                10.0,
                (160, 120),
            )
            for idx in range(4):
                frame = np.full((120, 160, 3), 25 + idx * 5, dtype=np.uint8)
                cv2.circle(frame, (80, 60), 20, (120, 120, 120), 2)
                writer.write(frame)
            writer.release()

            vp = VisualPerception()
            cam_cfg = CameraConfig(frame_width=160, frame_height=120, prefer_hardware=False)
            with CameraInterface(config=cam_cfg, video_path=str(video_file)) as cam:
                self.assertEqual(cam.source, "video_file")
                features = vp.process_camera(cam)
                self.assertTrue(features.valid)
                self.assertEqual(features.source, "video_file")


class TestSensorFusion(unittest.TestCase):
    def test_preserves_invalid_sensors_and_computes_time_skew(self) -> None:
        fusion = SensorFusion()
        reading = SensorReading(
            timestamp=1000.0,
            is_simulated=True,
            servo_angle_deg=90,
            servo_position_label="center",
            ultrasonic_distance_cm=None,
            ultrasonic_valid=False,
            ambient_temp_c=None,
            object_temp_c=None,
            thermal_valid=False,
            scan_distances_cm={150: 45.0, 90: None, 30: 500.0},  # 500.0 is out of range
        )
        vp = VisualPerception()
        vis = vp.extract_features(
            np.full((120, 160, 3), 80, dtype=np.uint8),
            source="simulated",
            timestamp=1000.15,
        )

        obs = fusion.fuse(reading, vis, now_timestamp=1000.2)
        self.assertFalse(obs.ultrasonic_valid)
        self.assertIsNone(obs.ultrasonic_distance_cm)
        self.assertEqual(obs.left_distance_cm, 45.0)
        self.assertIsNone(obs.center_distance_cm)
        self.assertIsNone(obs.right_distance_cm)
        self.assertFalse(obs.thermal_valid)
        self.assertIsNone(obs.ambient_temp_c)
        self.assertIsNone(obs.object_temp_c)
        self.assertTrue(obs.visual_valid)
        self.assertEqual(obs.sensor_time_skew_s, 0.15)


class TestRuleBasedNavigator(unittest.TestCase):
    def _make_obs(
        self,
        center: float | None = 100.0,
        left: float | None = 100.0,
        right: float | None = 100.0,
        us_valid: bool = True,
        obj_temp: float | None = 28.0,
        thermal_valid: bool = True,
        vis_hint: str = "center",
        vis_valid: bool = True,
        age_s: float = 0.05,
    ):
        now = time.time()
        reading = SensorReading(
            timestamp=now - age_s,
            is_simulated=True,
            servo_angle_deg=90,
            servo_position_label="center",
            ultrasonic_distance_cm=center if us_valid else None,
            ultrasonic_valid=us_valid,
            ambient_temp_c=25.0 if thermal_valid else None,
            object_temp_c=obj_temp if thermal_valid else None,
            thermal_valid=thermal_valid,
            scan_distances_cm={150: left, 90: center, 30: right},
        )
        vp = VisualPerception()
        vis = vp.extract_features(
            np.full((120, 160, 3), 80, dtype=np.uint8),
            source="simulated",
            timestamp=now - age_s,
        )
        vis.valid = vis_valid
        vis.preferred_direction_hint = vis_hint
        obs = SensorFusion().fuse(reading, vis, now_timestamp=now)
        return obs, now

    def test_clear_path_moves_forward_and_labels_baseline(self) -> None:
        nav = RuleBasedNavigator()
        obs, now = self._make_obs(center=120.0)
        cmd = nav.decide(obs, now_timestamp=now)
        self.assertEqual(cmd.action, "FORWARD")
        self.assertFalse(cmd.safety_override)
        self.assertEqual(cmd.controller_type, "rule_based_baseline")

    def test_missing_ultrasonic_triggers_conservative_stop(self) -> None:
        nav = RuleBasedNavigator()
        obs, now = self._make_obs(center=None, us_valid=False)
        cmd = nav.decide(obs, now_timestamp=now)
        self.assertEqual(cmd.action, "STOP")
        self.assertTrue(cmd.safety_override)

    def test_too_close_triggers_backward_safety_override(self) -> None:
        nav = RuleBasedNavigator(NavigationBaselineConfig(stop_distance_cm=25.0))
        obs, now = self._make_obs(center=15.0)
        cmd = nav.decide(obs, now_timestamp=now)
        self.assertEqual(cmd.action, "BACKWARD")
        self.assertTrue(cmd.safety_override)

    def test_caution_zone_turns_toward_clearer_side(self) -> None:
        nav = RuleBasedNavigator()
        obs, now = self._make_obs(center=40.0, left=120.0, right=35.0)
        cmd = nav.decide(obs, now_timestamp=now)
        self.assertEqual(cmd.action, "LEFT")
        self.assertFalse(cmd.safety_override)

    def test_thermal_alert_is_separate_from_obstacle_distance(self) -> None:
        nav = RuleBasedNavigator(NavigationBaselineConfig(high_temp_alert_c=45.0))
        obs, now = self._make_obs(center=130.0, obj_temp=52.0, thermal_valid=True)
        cmd = nav.decide(obs, now_timestamp=now)
        self.assertTrue(cmd.thermal_alert)
        self.assertEqual(cmd.action, "FORWARD")

    def test_emergency_stop_overrides_everything(self) -> None:
        nav = RuleBasedNavigator()
        nav.trigger_estop()
        obs, now = self._make_obs(center=150.0)
        cmd = nav.decide(obs, now_timestamp=now)
        self.assertEqual(cmd.action, "STOP")
        self.assertTrue(cmd.safety_override)


if __name__ == "__main__":
    unittest.main()
