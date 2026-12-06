"""Sensor fusion module combining camera visual cues, ultrasonic scans, and GY-906 thermal data."""

from dataclasses import dataclass
import time
from typing import Optional

from python.perception.sensor_data import SensorReading
from python.perception.vision import VisualFeatures


@dataclass
class NavigationObservation:
    """Consistent navigation observation fused from asynchronous sensor streams.

    Missing or invalid values remain None with explicit validity flags rather than
    being silently converted to valid numbers.
    """

    timestamp: float
    arduino_timestamp: Optional[float]
    camera_timestamp: Optional[float]
    sensor_time_skew_s: Optional[float]
    is_simulated: bool
    source_label: str

    # Ultrasonic + SG90 servo measurements
    servo_angle_deg: int
    ultrasonic_distance_cm: Optional[float]
    ultrasonic_valid: bool
    left_distance_cm: Optional[float]
    center_distance_cm: Optional[float]
    right_distance_cm: Optional[float]

    # GY-906 thermal measurements (kept separate from obstacle distances)
    ambient_temp_c: Optional[float]
    object_temp_c: Optional[float]
    thermal_valid: bool

    # OpenCV visual cues
    visual_valid: bool
    camera_source: str
    is_low_light: bool
    mean_brightness: float
    edge_density_left: float
    edge_density_center: float
    edge_density_right: float
    visual_direction_hint: str


class SensorFusion:
    """Combines SensorReading and VisualFeatures into a NavigationObservation."""

    def __init__(
        self,
        left_angle_deg: int = 150,
        center_angle_deg: int = 90,
        right_angle_deg: int = 30,
    ) -> None:
        self.left_angle_deg = left_angle_deg
        self.center_angle_deg = center_angle_deg
        self.right_angle_deg = right_angle_deg

    @staticmethod
    def _clean_distance(value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        if 2.0 <= value <= 400.0:
            return value
        return None

    def fuse(
        self,
        sensor_reading: SensorReading,
        visual_features: Optional[VisualFeatures] = None,
        now_timestamp: Optional[float] = None,
    ) -> NavigationObservation:
        """Fuse asynchronous Arduino/simulated sensor readings and OpenCV features."""
        obs_ts = now_timestamp if now_timestamp is not None else time.time()

        # Ultrasonic validity preserved strictly
        us_dist = (
            sensor_reading.ultrasonic_distance_cm
            if sensor_reading.ultrasonic_valid
            else None
        )
        scan = sensor_reading.scan_distances_cm or {}
        left_dist = self._clean_distance(scan.get(self.left_angle_deg))
        center_dist = self._clean_distance(scan.get(self.center_angle_deg))
        right_dist = self._clean_distance(scan.get(self.right_angle_deg))

        # Thermal validity preserved strictly
        amb_c = (
            sensor_reading.ambient_temp_c if sensor_reading.thermal_valid else None
        )
        obj_c = (
            sensor_reading.object_temp_c if sensor_reading.thermal_valid else None
        )

        # Visual validity preserved strictly
        if visual_features is not None and visual_features.valid:
            vis_valid = True
            cam_ts: Optional[float] = visual_features.timestamp
            cam_source = visual_features.source
            is_low_light = visual_features.is_low_light
            mean_bright = visual_features.mean_brightness
            e_left = visual_features.edge_density_left
            e_center = visual_features.edge_density_center
            e_right = visual_features.edge_density_right
            vis_hint = visual_features.preferred_direction_hint
        else:
            vis_valid = False
            cam_ts = visual_features.timestamp if visual_features is not None else None
            cam_source = (
                visual_features.source
                if visual_features is not None
                else sensor_reading.camera_source
            )
            is_low_light = True
            mean_bright = 0.0
            e_left = 0.0
            e_center = 0.0
            e_right = 0.0
            vis_hint = "unknown"

        skew: Optional[float] = None
        if cam_ts is not None:
            skew = round(abs(cam_ts - sensor_reading.timestamp), 4)

        return NavigationObservation(
            timestamp=obs_ts,
            arduino_timestamp=sensor_reading.timestamp,
            camera_timestamp=cam_ts,
            sensor_time_skew_s=skew,
            is_simulated=sensor_reading.is_simulated,
            source_label=sensor_reading.source_label,
            servo_angle_deg=sensor_reading.servo_angle_deg,
            ultrasonic_distance_cm=us_dist,
            ultrasonic_valid=sensor_reading.ultrasonic_valid and us_dist is not None,
            left_distance_cm=left_dist,
            center_distance_cm=center_dist,
            right_distance_cm=right_dist,
            ambient_temp_c=amb_c,
            object_temp_c=obj_c,
            thermal_valid=sensor_reading.thermal_valid
            and amb_c is not None
            and obj_c is not None,
            visual_valid=vis_valid,
            camera_source=cam_source,
            is_low_light=is_low_light,
            mean_brightness=mean_bright,
            edge_density_left=e_left,
            edge_density_center=e_center,
            edge_density_right=e_right,
            visual_direction_hint=vis_hint,
        )
