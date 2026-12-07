"""Unified simulated sensor pipeline producing hardware-compatible SensorReadings."""

import time
from typing import Dict, Optional

from python.config.settings import (
    CameraConfig,
    ServoConfig,
    ThermalConfig,
    UltrasonicConfig,
)
from python.hardware.camera import CameraInterface
from python.perception.sensor_data import SensorReading
from python.simulation.servo_sim import ServoSimulator
from python.simulation.thermal_sim import ThermalSimulator
from python.simulation.ultrasonic_sim import ObstacleZone, UltrasonicSimulator


class SimulatedSensorPipeline:
    """Coordinates simulated ultrasonic, servo, GY-906 thermal, and camera feeds."""

    def __init__(
        self,
        ultrasonic_config: Optional[UltrasonicConfig] = None,
        servo_config: Optional[ServoConfig] = None,
        thermal_config: Optional[ThermalConfig] = None,
        camera_config: Optional[CameraConfig] = None,
        zone: ObstacleZone = "mixed",
        seed: Optional[int] = None,
        video_path: Optional[str] = None,
    ) -> None:
        self.ultrasonic = UltrasonicSimulator(
            config=ultrasonic_config, zone=zone, seed=seed
        )
        self.servo = ServoSimulator(config=servo_config)
        self.thermal = ThermalSimulator(config=thermal_config, seed=seed)
        self.camera = CameraInterface(config=camera_config, video_path=video_path)

    def read_step(self, include_camera: bool = True) -> SensorReading:
        """Advance servo by one scan step and return a unified SensorReading."""
        angle = self.servo.step_scan()
        label = self.servo.get_position_label(angle)

        dist_cm, us_valid = self.ultrasonic.read_distance(angle)
        self.servo.record_distance(angle, dist_cm if us_valid else None)

        amb_c, obj_c, th_valid = self.thermal.read_temperatures()

        if include_camera:
            frame, cam_valid, cam_source = self.camera.read()
        else:
            frame, cam_valid, cam_source = None, False, "none"

        return SensorReading(
            timestamp=time.time(),
            is_simulated=True,
            servo_angle_deg=angle,
            servo_position_label=label,
            ultrasonic_distance_cm=dist_cm,
            ultrasonic_valid=us_valid,
            ambient_temp_c=amb_c,
            object_temp_c=obj_c,
            thermal_valid=th_valid,
            camera_frame=frame,
            camera_valid=cam_valid,
            camera_source=cam_source,
            scan_distances_cm=self.servo.get_scan_map(),
        )

    def read_forward_step(self, include_camera: bool = True) -> SensorReading:
        """Read a single step from a fixed forward-facing ultrasonic sensor (no servo scan)."""
        dist_cm, us_valid = self.ultrasonic.read_distance(90)
        amb_c, obj_c, th_valid = self.thermal.read_temperatures()

        if include_camera:
            frame, cam_valid, cam_source = self.camera.read()
        else:
            frame, cam_valid, cam_source = None, False, "none"

        return SensorReading(
            timestamp=time.time(),
            is_simulated=True,
            servo_angle_deg=90,
            servo_position_label="forward",
            ultrasonic_distance_cm=dist_cm,
            ultrasonic_valid=us_valid,
            ambient_temp_c=amb_c,
            object_temp_c=obj_c,
            thermal_valid=th_valid,
            camera_frame=frame,
            camera_valid=cam_valid,
            camera_source=cam_source,
            scan_distances_cm={},
        )

    def scan_full_sweep(self) -> Dict[int, Optional[float]]:
        """Sweep across all configured servo angles and return angle -> distance map."""
        for angle in self.servo.scan_angles:
            self.servo.move_to(angle)
            dist_cm, us_valid = self.ultrasonic.read_distance(angle)
            self.servo.record_distance(angle, dist_cm if us_valid else None)
        return self.servo.get_scan_map()

    def close(self) -> None:
        """Release camera resources."""
        self.camera.release()

    def __enter__(self) -> "SimulatedSensorPipeline":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
