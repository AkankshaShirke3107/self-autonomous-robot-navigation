"""Project-wide non-hardware-pin configuration defaults for Stage 2 simulation."""

from dataclasses import dataclass, field
from typing import Literal, Optional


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
    allow_reverse: bool = True


@dataclass(frozen=True)
class SafetyConfig:
    """Configuration for the independent Stage 4/7.1 safety override controller."""

    emergency_stop_distance_cm: float = 20.0
    obstacle_stop_distance_cm: float = 35.0
    caution_distance_cm: float = 55.0
    max_sensor_age_s: float = 1.0
    max_time_skew_s: float = 1.0
    allow_reverse: bool = False


@dataclass(frozen=True)
class RLConfig:
    """Configuration for Stage 4 Gymnasium environment and PPO training."""

    seed: int = 42
    max_steps_per_episode: int = 120
    total_timesteps: int = 50000
    learning_rate: float = 3e-4
    n_steps: int = 256
    batch_size: int = 64
    gamma: float = 0.99
    model_save_path: str = "models/ppo_mine_inspector_tuned"


@dataclass(frozen=True)
class HardwareConfig:
    """Configuration for Stage 5 Arduino Mega serial & hardware integration.

    Hardware mode is disabled by default so software-first simulation remains safe.
    """

    enabled: bool = False
    motors_armed: bool = False
    serial_port: Optional[str] = None
    baud_rate: int = 115200
    serial_timeout_s: float = 0.2
    sensor_stale_timeout_s: float = 0.75
    heartbeat_interval_s: float = 0.15
    forward_pwm: int = 120
    turn_pwm: int = 115
    max_pwm: int = 160


@dataclass(frozen=True)
class InspectionConfig:
    """Configuration for Stage 6 inspection, hazard assessment, and reporting."""

    # Visual inspection thresholds
    low_light_threshold: float = 55.0
    min_contrast_std: float = 12.0
    min_clarity_laplacian_var: float = 20.0
    high_center_edge_density: float = 0.12
    scene_change_threshold: float = 12.0

    # GY-906 temperature assessment thresholds (Celsius)
    object_temp_warning_c: float = 45.0
    object_temp_critical_c: float = 70.0
    ambient_temp_warning_c: float = 40.0
    temp_delta_warning_c: float = 15.0

    # Fixed forward-facing HC-SR04 distance thresholds (cm)
    critical_distance_cm: float = 20.0
    obstacle_distance_cm: float = 35.0
    caution_distance_cm: float = 60.0

    # Reliability / freshness thresholds (seconds)
    max_sensor_age_s: float = 1.0
    max_time_skew_s: float = 1.0

    # Inspection history storage
    history_file_path: str = "logs/inspection_history.json"


@dataclass(frozen=True)
class SystemConfig:
    """Configuration for Stage 7 central system integration and evaluation."""

    mode: Literal["simulation", "hardware"] = "simulation"
    navigation_controller: Literal["rule_based", "ppo"] = "rule_based"
    ppo_model_path: str = "models/ppo_mine_inspector_tuned.zip"
    save_history: bool = True
    history_file_path: str = "logs/inspection_history.json"
    evaluation_episodes: int = 10
    evaluation_seed: int = 100
