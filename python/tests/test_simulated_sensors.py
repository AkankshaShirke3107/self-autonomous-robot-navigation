"""Unit tests for Stage 2 simulated sensor pipeline and unified data model."""

import unittest
import numpy as np

from python.config.settings import (
    CameraConfig,
    ServoConfig,
    ThermalConfig,
    UltrasonicConfig,
)
from python.hardware.camera import CameraInterface
from python.perception.sensor_data import SensorReading
from python.simulation.sensor_pipeline import SimulatedSensorPipeline
from python.simulation.servo_sim import ServoSimulator
from python.simulation.thermal_sim import ThermalSimulator
from python.simulation.ultrasonic_sim import UltrasonicSimulator


class TestUltrasonicSimulator(unittest.TestCase):
    def test_near_medium_far_zones_in_range(self) -> None:
        cfg = UltrasonicConfig(noise_std_cm=0.5, missing_prob=0.0, out_of_range_prob=0.0)
        for zone, (low, high) in (
            ("near", (5.0, 35.0)),
            ("medium", (30.0, 125.0)),
            ("far", (125.0, 330.0)),
        ):
            sim = UltrasonicSimulator(config=cfg, zone=zone, seed=123)
            dist, valid = sim.read_distance(90)
            self.assertTrue(valid)
            self.assertIsNotNone(dist)
            assert dist is not None
            self.assertGreaterEqual(dist, low)
            self.assertLessEqual(dist, high)

    def test_missing_and_out_of_range_readings(self) -> None:
        missing_cfg = UltrasonicConfig(missing_prob=1.0, out_of_range_prob=0.0)
        sim_missing = UltrasonicSimulator(config=missing_cfg, seed=1)
        dist, valid = sim_missing.read_distance(90)
        self.assertFalse(valid)
        self.assertIsNone(dist)

        oor_cfg = UltrasonicConfig(missing_prob=0.0, out_of_range_prob=1.0)
        sim_oor = UltrasonicSimulator(config=oor_cfg, seed=1)
        dist, valid = sim_oor.read_distance(90)
        self.assertFalse(valid)
        self.assertIsNone(dist)


class TestServoSimulator(unittest.TestCase):
    def test_default_left_center_right_sweep_and_association(self) -> None:
        servo = ServoSimulator()
        self.assertEqual(servo.scan_angles, (150, 90, 30))

        angles = [servo.step_scan() for _ in range(5)]
        self.assertEqual(angles, [150, 90, 30, 90, 150])
        self.assertEqual(servo.get_position_label(150), "left")
        self.assertEqual(servo.get_position_label(90), "center")
        self.assertEqual(servo.get_position_label(30), "right")

        servo.record_distance(150, 24.5)
        servo.record_distance(90, 110.0)
        scan_map = servo.get_scan_map()
        self.assertEqual(scan_map[150], 24.5)
        self.assertEqual(scan_map[90], 110.0)
        self.assertIsNone(scan_map[30])

    def test_angle_bounds_validation(self) -> None:
        servo = ServoSimulator(ServoConfig())
        with self.assertRaises(ValueError):
            servo.move_to(200)
        with self.assertRaises(ValueError):
            servo.move_to(-5)


class TestThermalSimulator(unittest.TestCase):
    def test_simulated_flag_and_heat_source_change(self) -> None:
        cfg = ThermalConfig(
            ambient_temp_c=25.0,
            base_object_temp_c=27.0,
            noise_std_c=0.0,
            fault_prob=0.0,
        )
        thermal = ThermalSimulator(config=cfg, seed=7)
        self.assertTrue(thermal.is_simulated)

        amb, obj, valid = thermal.read_temperatures()
        self.assertTrue(valid)
        self.assertEqual(amb, 25.0)
        self.assertEqual(obj, 27.0)

        thermal.set_heat_source(15.0)
        amb2, obj2, valid2 = thermal.read_temperatures()
        self.assertTrue(valid2)
        self.assertEqual(amb2, 25.0)
        self.assertEqual(obj2, 42.0)


class TestCameraInterface(unittest.TestCase):
    def test_simulated_fallback_frame(self) -> None:
        cfg = CameraConfig(frame_width=160, frame_height=120, prefer_hardware=False)
        with CameraInterface(config=cfg) as cam:
            frame, valid, source = cam.read()
            self.assertTrue(valid)
            self.assertEqual(source, "simulated")
            self.assertIsNotNone(frame)
            assert frame is not None
            self.assertEqual(frame.shape, (120, 160, 3))
            self.assertEqual(frame.dtype, np.uint8)


class TestUnifiedPipelineAndSensorReading(unittest.TestCase):
    def test_pipeline_read_step_and_full_sweep(self) -> None:
        with SimulatedSensorPipeline(seed=10) as pipeline:
            reading = pipeline.read_step(include_camera=True)
            self.assertTrue(reading.is_simulated)
            self.assertEqual(reading.source_label, "SIMULATED")
            self.assertIn(reading.servo_angle_deg, (150, 90, 30))
            self.assertTrue(reading.camera_valid)
            self.assertEqual(reading.camera_source, "simulated")

            sweep = pipeline.scan_full_sweep()
            self.assertEqual(set(sweep.keys()), {150, 90, 30})

    def test_from_hardware_factory_validation(self) -> None:
        reading = SensorReading.from_hardware(
            servo_angle_deg=90,
            ultrasonic_distance_cm=75.0,
            ambient_temp_c=24.5,
            object_temp_c=31.2,
            servo_position_label="center",
        )
        self.assertFalse(reading.is_simulated)
        self.assertEqual(reading.source_label, "HARDWARE")
        self.assertTrue(reading.ultrasonic_valid)
        self.assertTrue(reading.thermal_valid)
        self.assertFalse(reading.camera_valid)

        invalid_reading = SensorReading.from_hardware(
            servo_angle_deg=90,
            ultrasonic_distance_cm=999.0,  # out of range
            ambient_temp_c=None,
            object_temp_c=None,
        )
        self.assertFalse(invalid_reading.ultrasonic_valid)
        self.assertIsNone(invalid_reading.ultrasonic_distance_cm)
        self.assertFalse(invalid_reading.thermal_valid)


if __name__ == "__main__":
    unittest.main()
