"""Unified sensor data structures shared between simulation and future hardware."""

from dataclasses import dataclass, field
from typing import Dict, Optional
import time
import numpy as np


@dataclass
class SensorReading:
    """Common container for one perception cycle across all sensors.

    Designed so both simulated sensors and future Arduino Mega serial data
    produce the exact same data structure.
    """

    timestamp: float
    is_simulated: bool
    servo_angle_deg: int
    servo_position_label: str
    ultrasonic_distance_cm: Optional[float]
    ultrasonic_valid: bool
    ambient_temp_c: Optional[float]
    object_temp_c: Optional[float]
    thermal_valid: bool
    camera_frame: Optional[np.ndarray] = None
    camera_valid: bool = False
    camera_source: str = "none"  # "webcam", "video_file", "simulated", or "none"
    scan_distances_cm: Dict[int, Optional[float]] = field(default_factory=dict)

    @property
    def source_label(self) -> str:
        """Human-readable indicator distinguishing simulated vs real hardware."""
        return "SIMULATED" if self.is_simulated else "HARDWARE"

    @classmethod
    def from_hardware(
        cls,
        servo_angle_deg: int,
        ultrasonic_distance_cm: Optional[float],
        ambient_temp_c: Optional[float],
        object_temp_c: Optional[float],
        servo_position_label: str = "custom",
        camera_frame: Optional[np.ndarray] = None,
        camera_source: str = "none",
        scan_distances_cm: Optional[Dict[int, Optional[float]]] = None,
        timestamp: Optional[float] = None,
    ) -> "SensorReading":
        """Create a SensorReading from real Arduino Mega + webcam inputs."""
        us_valid = (
            ultrasonic_distance_cm is not None
            and 2.0 <= ultrasonic_distance_cm <= 400.0
        )
        th_valid = (
            ambient_temp_c is not None
            and object_temp_c is not None
            and -40.0 <= ambient_temp_c <= 125.0
            and -70.0 <= object_temp_c <= 380.0
        )
        cam_valid = camera_frame is not None and camera_frame.size > 0
        return cls(
            timestamp=timestamp if timestamp is not None else time.time(),
            is_simulated=False,
            servo_angle_deg=servo_angle_deg,
            servo_position_label=servo_position_label,
            ultrasonic_distance_cm=ultrasonic_distance_cm if us_valid else None,
            ultrasonic_valid=us_valid,
            ambient_temp_c=ambient_temp_c if th_valid else None,
            object_temp_c=object_temp_c if th_valid else None,
            thermal_valid=th_valid,
            camera_frame=camera_frame,
            camera_valid=cam_valid,
            camera_source=camera_source if cam_valid else "none",
            scan_distances_cm=dict(scan_distances_cm) if scan_distances_cm else {},
        )
