"""Simulated SG90 servo motor scanner (decoupled from Arduino hardware)."""

from typing import Dict, Optional, Sequence, Tuple

from python.config.settings import ServoConfig


class ServoSimulator:
    """Simulates directional scanning across configurable angles (e.g., left/center/right)."""

    def __init__(self, config: Optional[ServoConfig] = None) -> None:
        self.config = config or ServoConfig()
        if not self.config.scan_angles_deg:
            raise ValueError("scan_angles_deg must contain at least one angle.")

        self._scan_angles: Tuple[int, ...] = tuple(
            self._clamp_angle(a) for a in self.config.scan_angles_deg
        )
        self._index: int = 0
        self._direction: int = 1  # +1 forward through tuple, -1 backward (ping-pong sweep)
        self._current_angle: int = self._scan_angles[0]
        self._last_scan_distances: Dict[int, Optional[float]] = {
            angle: None for angle in self._scan_angles
        }

    def _clamp_angle(self, angle_deg: int) -> int:
        if not (self.config.min_angle_deg <= angle_deg <= self.config.max_angle_deg):
            raise ValueError(
                f"Servo angle {angle_deg} out of bounds "
                f"[{self.config.min_angle_deg}, {self.config.max_angle_deg}]."
            )
        return int(angle_deg)

    @property
    def current_angle(self) -> int:
        """Current simulated servo angle in degrees."""
        return self._current_angle

    @property
    def scan_angles(self) -> Tuple[int, ...]:
        """Configured scan angles in degrees."""
        return self._scan_angles

    def get_position_label(self, angle_deg: Optional[int] = None) -> str:
        """Return human-readable label ('left', 'center', 'right', or 'custom')."""
        target = self._current_angle if angle_deg is None else angle_deg
        return self.config.angle_labels.get(target, f"{target}deg")

    def set_scan_angles(self, angles_deg: Sequence[int]) -> None:
        """Update configurable scan angles and reset sweep state."""
        if not angles_deg:
            raise ValueError("angles_deg must not be empty.")
        self._scan_angles = tuple(self._clamp_angle(a) for a in angles_deg)
        self._index = 0
        self._direction = 1
        self._current_angle = self._scan_angles[0]
        self._last_scan_distances = {angle: None for angle in self._scan_angles}

    def move_to(self, angle_deg: int) -> int:
        """Move simulated servo to an explicit angle within [min, max] bounds."""
        self._current_angle = self._clamp_angle(angle_deg)
        return self._current_angle

    def step_scan(self) -> int:
        """Advance to the next scan angle using a smooth back-and-forth sweep."""
        self._current_angle = self._scan_angles[self._index]
        if len(self._scan_angles) > 1:
            next_idx = self._index + self._direction
            if next_idx >= len(self._scan_angles) or next_idx < 0:
                self._direction *= -1
                next_idx = self._index + self._direction
            self._index = next_idx
        return self._current_angle

    def record_distance(self, angle_deg: int, distance_cm: Optional[float]) -> None:
        """Associate a distance reading (or None if invalid) with a scan angle."""
        self._last_scan_distances[int(angle_deg)] = distance_cm

    def get_scan_map(self) -> Dict[int, Optional[float]]:
        """Return a copy of the latest angle -> distance_cm mapping."""
        return dict(self._last_scan_distances)
