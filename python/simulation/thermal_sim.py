"""Simulated GY-906 (MLX90614) non-contact infrared thermal sensor module."""

from typing import Optional, Tuple
import numpy as np

from python.config.settings import ThermalConfig


class ThermalSimulator:
    """Simulates ambient and object temperature readings for a GY-906 sensor.

    All outputs are explicitly simulated and intended for software-first testing
    prior to connecting the physical Arduino Mega + MLX90614.
    """

    def __init__(
        self,
        config: Optional[ThermalConfig] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.config = config or ThermalConfig()
        self._rng = np.random.default_rng(seed)
        self._ambient_c: float = float(self.config.ambient_temp_c)
        self._object_c: float = float(self.config.base_object_temp_c)
        self._heat_delta_c: float = 0.0
        self.is_simulated: bool = True

    def set_ambient_temperature(self, temp_c: float) -> None:
        """Set the simulated ambient temperature in Celsius."""
        if not (self.config.min_ambient_c <= temp_c <= self.config.max_ambient_c):
            raise ValueError("Ambient temperature outside MLX90614 valid range.")
        self._ambient_c = float(temp_c)

    def set_heat_source(self, delta_c: float) -> None:
        """Simulate approaching or leaving a warm/cold object (+delta above base)."""
        target = self.config.base_object_temp_c + delta_c
        if not (self.config.min_object_c <= target <= self.config.max_object_c):
            raise ValueError("Resulting object temperature outside MLX90614 valid range.")
        self._heat_delta_c = float(delta_c)

    def read_temperatures(self) -> Tuple[Optional[float], Optional[float], bool]:
        """Return (ambient_temp_c, object_temp_c, is_valid) with measurement noise."""
        if self._rng.random() < self.config.fault_prob:
            return None, None, False

        ambient = self._ambient_c + float(
            self._rng.normal(0.0, self.config.noise_std_c)
        )
        obj = (
            self._object_c
            + self._heat_delta_c
            + float(self._rng.normal(0.0, self.config.noise_std_c))
        )

        valid = (
            self.config.min_ambient_c <= ambient <= self.config.max_ambient_c
            and self.config.min_object_c <= obj <= self.config.max_object_c
        )
        if not valid:
            return None, None, False

        return round(ambient, 2), round(obj, 2), True
