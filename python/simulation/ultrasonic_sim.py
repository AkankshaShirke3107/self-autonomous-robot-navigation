"""Simulated ultrasonic distance sensor module."""

from typing import Literal, Optional, Tuple
import numpy as np

from python.config.settings import UltrasonicConfig

ObstacleZone = Literal["near", "medium", "far", "mixed"]

_ZONE_RANGES_CM: dict[str, Tuple[float, float]] = {
    "near": (8.0, 30.0),
    "medium": (35.0, 120.0),
    "far": (130.0, 320.0),
}


class UltrasonicSimulator:
    """Simulates a single ultrasonic distance sensor with noise and faults."""

    def __init__(
        self,
        config: Optional[UltrasonicConfig] = None,
        zone: ObstacleZone = "mixed",
        seed: Optional[int] = None,
    ) -> None:
        self.config = config or UltrasonicConfig()
        if self.config.min_range_cm <= 0 or self.config.min_range_cm >= self.config.max_range_cm:
            raise ValueError("Invalid ultrasonic range configuration.")
        if zone not in ("near", "medium", "far", "mixed"):
            raise ValueError(f"Unsupported obstacle zone: {zone}")

        self.zone: ObstacleZone = zone
        self._rng = np.random.default_rng(seed)
        self._angle_distances_cm: dict[int, float] = {}

    def set_zone(self, zone: ObstacleZone) -> None:
        """Change the active obstacle distance zone ('near', 'medium', 'far', 'mixed')."""
        if zone not in ("near", "medium", "far", "mixed"):
            raise ValueError(f"Unsupported obstacle zone: {zone}")
        self.zone = zone
        self._angle_distances_cm.clear()

    def set_true_distance(self, angle_deg: int, distance_cm: float) -> None:
        """Pin a specific true obstacle distance (cm) for a given servo angle."""
        if distance_cm < 0:
            raise ValueError("Distance cannot be negative.")
        self._angle_distances_cm[angle_deg] = float(distance_cm)

    def _sample_true_distance(self, angle_deg: int) -> float:
        if angle_deg in self._angle_distances_cm:
            return self._angle_distances_cm[angle_deg]

        if self.zone == "mixed":
            chosen_zone = str(self._rng.choice(["near", "medium", "far"]))
        else:
            chosen_zone = self.zone

        low, high = _ZONE_RANGES_CM[chosen_zone]
        return float(self._rng.uniform(low, high))

    def read_distance(self, angle_deg: int = 90) -> Tuple[Optional[float], bool]:
        """Return (distance_cm, is_valid) for the requested scan angle.

        Simulates:
        - Missing readings (timeout -> None, False)
        - Out-of-range readings (< min_range_cm or > max_range_cm -> None, False)
        - Gaussian sensor noise on valid readings
        """
        if self._rng.random() < self.config.missing_prob:
            return None, False

        if self._rng.random() < self.config.out_of_range_prob:
            # Simulate an echo beyond sensor max range or too close
            return None, False

        true_distance = self._sample_true_distance(angle_deg)
        noisy_distance = true_distance + float(
            self._rng.normal(0.0, self.config.noise_std_cm)
        )

        if (
            noisy_distance < self.config.min_range_cm
            or noisy_distance > self.config.max_range_cm
        ):
            return None, False

        return round(noisy_distance, 2), True
