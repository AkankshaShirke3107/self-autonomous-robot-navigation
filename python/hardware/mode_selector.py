"""Clean factory for selecting Simulation Mode (default) vs Hardware Mode."""

from typing import Optional, Union

from python.config.settings import CameraConfig, HardwareConfig
from python.hardware.hardware_sensor_pipeline import HardwareSensorPipeline
from python.simulation.sensor_pipeline import SimulatedSensorPipeline


def create_sensor_pipeline(
    hardware_config: Optional[HardwareConfig] = None,
    camera_config: Optional[CameraConfig] = None,
) -> Union[SimulatedSensorPipeline, HardwareSensorPipeline]:
    """Return SimulatedSensorPipeline by default, or HardwareSensorPipeline when enabled."""
    hw_cfg = hardware_config or HardwareConfig()
    if hw_cfg.enabled:
        return HardwareSensorPipeline(
            hardware_config=hw_cfg,
            camera_config=camera_config or CameraConfig(prefer_hardware=True),
        )
    return SimulatedSensorPipeline(camera_config=camera_config)
