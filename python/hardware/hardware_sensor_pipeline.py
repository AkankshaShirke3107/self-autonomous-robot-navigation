"""Hardware sensor pipeline reading real Arduino serial + laptop USB webcam."""

import time
from typing import Optional

from python.config.settings import CameraConfig, HardwareConfig
from python.hardware.arduino_bridge import ArduinoBridge
from python.hardware.camera import CameraInterface
from python.perception.sensor_data import SensorReading


class HardwareSensorPipeline:
    """Reads physical Arduino Mega sensors and laptop webcam into SensorReading.

    Does NOT use simulated sensor values, does NOT fabricate left/right
    ultrasonic distances, and requires HardwareConfig.enabled=True.
    """

    def __init__(
        self,
        hardware_config: Optional[HardwareConfig] = None,
        camera_config: Optional[CameraConfig] = None,
        bridge: Optional[ArduinoBridge] = None,
        camera: Optional[CameraInterface] = None,
    ) -> None:
        self.hardware_config = hardware_config or HardwareConfig()
        if not self.hardware_config.enabled:
            raise RuntimeError(
                "HardwareSensorPipeline cannot start while HardwareConfig.enabled is False."
            )

        self.bridge = bridge or ArduinoBridge(config=self.hardware_config)
        self.camera = camera or CameraInterface(
            config=camera_config or CameraConfig(prefer_hardware=True)
        )
        if not self.bridge.is_connected:
            self.bridge.connect()

    def read_forward_step(
        self, include_camera: bool = True, now_timestamp: Optional[float] = None
    ) -> SensorReading:
        """Read one cycle from real Arduino sensors + laptop webcam."""
        now_ts = now_timestamp if now_timestamp is not None else time.time()
        pkt = self.bridge.read_latest_sensor(now_timestamp=now_ts)

        if include_camera:
            frame, cam_valid, cam_source = self.camera.read()
            # Never treat synthetic fallback frames as real hardware camera frames
            if cam_source != "webcam":
                frame, cam_valid, cam_source = None, False, "none"
        else:
            frame, cam_valid, cam_source = None, False, "none"

        if pkt is None:
            # Missing or stale Arduino packet -> explicit invalid SensorReading
            return SensorReading.from_hardware(
                servo_angle_deg=90,
                ultrasonic_distance_cm=None,
                ambient_temp_c=None,
                object_temp_c=None,
                servo_position_label="forward",
                camera_frame=frame if cam_valid else None,
                camera_source=cam_source if cam_valid else "none",
                scan_distances_cm={},
                timestamp=now_ts - (self.hardware_config.sensor_stale_timeout_s + 1.0),
            )

        return SensorReading.from_hardware(
            servo_angle_deg=90,
            ultrasonic_distance_cm=pkt.distance_cm if pkt.ultrasonic_valid else None,
            ambient_temp_c=pkt.ambient_temp_c if pkt.thermal_valid else None,
            object_temp_c=pkt.object_temp_c if pkt.thermal_valid else None,
            servo_position_label="forward",
            camera_frame=frame if cam_valid else None,
            camera_source=cam_source if cam_valid else "none",
            scan_distances_cm={},
            timestamp=pkt.received_at,
        )

    def close(self) -> None:
        """Stop motors, close serial bridge, and release webcam."""
        self.bridge.disconnect()
        self.camera.release()

    def __enter__(self) -> "HardwareSensorPipeline":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
