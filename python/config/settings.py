"""Project-wide non-hardware-pin configuration defaults for Stage 2 simulation."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class UltrasonicConfig:
    """Configuration for ultrasonic distance sensing and simulation."""

    min_range_cm: float = 2.0
    max_range_cm: float = 400.0
    noise_std_cm: float = 1.5
    missing_prob: float = 0.05
    out_of_range_prob: float = 0.03


@dataclass(frozen=True)
class ServoConfig:
    """Configuration for SG90 servo scanning angles (in degrees, 0-180)."""

    min_angle_deg: int = 0
    max_angle_deg: int = 180
    scan_angles_deg: tuple[int, ...] = (150, 90, 30)  # Left, Center, Right
    angle_labels: dict[int, str] = field(
        default_factory=lambda: {150: "left", 90: "center", 30: "right"}
    )


@dataclass(frozen=True)
class ThermalConfig:
    """Configuration for GY-906 (MLX90614) thermal sensor simulation."""

    ambient_temp_c: float = 26.0
    base_object_temp_c: float = 28.0
    noise_std_c: float = 0.25
    fault_prob: float = 0.02
    min_ambient_c: float = -40.0
    max_ambient_c: float = 125.0
    min_object_c: float = -70.0
    max_object_c: float = 380.0


@dataclass(frozen=True)
class CameraConfig:
    """Configuration for OpenCV webcam and simulated fallback."""

    camera_index: int = 0
    frame_width: int = 320
    frame_height: int = 240
    prefer_hardware: bool = False


@dataclass(frozen=True)
class VisionConfig:
    """Configuration for OpenCV low-light preprocessing and feature extraction."""

    target_width: int = 160
    target_height: int = 120
    clahe_clip_limit: float = 2.0
    clahe_grid_size: tuple[int, int] = (8, 8)
    blur_kernel_size: int = 5
    canny_low: int = 50
    canny_high: int = 150
    low_light_threshold: float = 55.0


@dataclass(frozen=True)
class NavigationBaselineConfig:
    """Configuration for the Stage 3 rule-based navigation baseline."""

    stop_distance_cm: float = 25.0
    caution_distance_cm: float = 60.0
    forward_speed: int = 150
    turn_speed: int = 140
    reverse_speed: int = 120
    max_sensor_age_s: float = 1.0
    high_temp_alert_c: float = 45.0
