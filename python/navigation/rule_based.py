"""Deterministic rule-based navigation baseline (NOT Reinforcement Learning)."""

from dataclasses import dataclass
import time
from typing import Literal, Optional

from python.config.settings import NavigationBaselineConfig
from python.perception.sensor_fusion import NavigationObservation

MovementAction = Literal["FORWARD", "LEFT", "RIGHT", "BACKWARD", "STOP"]


@dataclass
class NavigationCommand:
    """Output command produced by the rule-based baseline navigator."""

    action: MovementAction
    speed: int
    reason: str
    safety_override: bool
    thermal_alert: bool
    controller_type: str = "rule_based_baseline"


class RuleBasedNavigator:
    """Rule-based baseline controller with an independent safety override layer.

    This is a deterministic baseline used to validate perception and safety
    before developing the Stage 4+ Reinforcement Learning controller.
    """

    def __init__(self, config: Optional[NavigationBaselineConfig] = None) -> None:
        self.config = config or NavigationBaselineConfig()
        self.emergency_stop: bool = False

    def trigger_estop(self) -> None:
        """Activate software emergency stop."""
        self.emergency_stop = True

    def clear_estop(self) -> None:
        """Clear software emergency stop."""
        self.emergency_stop = False

    def _check_thermal_alert(self, obs: NavigationObservation) -> bool:
        """Evaluate GY-906 thermal alert independently of obstacle distances."""
        if not obs.thermal_valid or obs.object_temp_c is None:
            return False
        return obs.object_temp_c >= self.config.high_temp_alert_c

    def decide(
        self,
        obs: NavigationObservation,
        now_timestamp: Optional[float] = None,
    ) -> NavigationCommand:
        """Choose a movement command from a fused NavigationObservation."""
        thermal_alert = self._check_thermal_alert(obs)
        now_ts = now_timestamp if now_timestamp is not None else time.time()

        # 1. Safety layer: software emergency stop
        if self.emergency_stop:
            return NavigationCommand(
                action="STOP",
                speed=0,
                reason="Emergency stop active",
                safety_override=True,
                thermal_alert=thermal_alert,
            )

        # 2. Safety layer: stale sensor check
        if obs.arduino_timestamp is not None and (
            now_ts - obs.arduino_timestamp > self.config.max_sensor_age_s
        ):
            return NavigationCommand(
                action="STOP",
                speed=0,
                reason="Stale sensor observation - conservative stop",
                safety_override=True,
                thermal_alert=thermal_alert,
            )

        # Determine best available front/active distance
        front_dist = obs.center_distance_cm
        if front_dist is None and obs.ultrasonic_valid:
            front_dist = obs.ultrasonic_distance_cm

        # 3. Safety layer: conservative stop when ultrasonic distance is missing/invalid
        if front_dist is None:
            return NavigationCommand(
                action="STOP",
                speed=0,
                reason="Missing or invalid ultrasonic reading - conservative stop",
                safety_override=True,
                thermal_alert=thermal_alert,
            )

        # 4. Safety layer: immediate obstacle collision guard
        if front_dist < self.config.stop_distance_cm:
            if self.config.allow_reverse:
                return NavigationCommand(
                    action="BACKWARD",
                    speed=self.config.reverse_speed,
                    reason=f"Obstacle too close ({front_dist:.1f} cm < {self.config.stop_distance_cm} cm)",
                    safety_override=True,
                    thermal_alert=thermal_alert,
                )
            return NavigationCommand(
                action="STOP",
                speed=0,
                reason=f"Obstacle too close ({front_dist:.1f} cm < {self.config.stop_distance_cm} cm) - no rear sensor",
                safety_override=True,
                thermal_alert=thermal_alert,
            )

        # 5. Normal rule-based navigation: caution zone -> choose clearer side
        if front_dist < self.config.caution_distance_cm:
            left = obs.left_distance_cm
            right = obs.right_distance_cm

            if left is not None and right is not None:
                if left > right:
                    return NavigationCommand(
                        action="LEFT",
                        speed=self.config.turn_speed,
                        reason=f"Caution front ({front_dist:.1f} cm); left clearer ({left:.1f} > {right:.1f} cm)",
                        safety_override=False,
                        thermal_alert=thermal_alert,
                    )
                if right > left:
                    return NavigationCommand(
                        action="RIGHT",
                        speed=self.config.turn_speed,
                        reason=f"Caution front ({front_dist:.1f} cm); right clearer ({right:.1f} > {left:.1f} cm)",
                        safety_override=False,
                        thermal_alert=thermal_alert,
                    )
            elif left is not None and left >= self.config.caution_distance_cm:
                return NavigationCommand(
                    action="LEFT",
                    speed=self.config.turn_speed,
                    reason=f"Caution front ({front_dist:.1f} cm); left clear ({left:.1f} cm)",
                    safety_override=False,
                    thermal_alert=thermal_alert,
                )
            elif right is not None and right >= self.config.caution_distance_cm:
                return NavigationCommand(
                    action="RIGHT",
                    speed=self.config.turn_speed,
                    reason=f"Caution front ({front_dist:.1f} cm); right clear ({right:.1f} cm)",
                    safety_override=False,
                    thermal_alert=thermal_alert,
                )

            # Note: visual_direction_hint is NOT a distance measurement and cannot
            # justify a turn when directional clearance is unmeasured.
            # Autonomous corner navigation is limited without side-facing sensors.
            return NavigationCommand(
                action="STOP",
                speed=0,
                reason=f"Caution front ({front_dist:.1f} cm) and no measured side clearance",
                safety_override=True,
                thermal_alert=thermal_alert,
            )

        # 6. Path ahead is clear only if visual observation is also valid
        if not obs.visual_valid:
            return NavigationCommand(
                action="STOP",
                speed=0,
                reason="Invalid camera frame - cannot verify clear forward path",
                safety_override=True,
                thermal_alert=thermal_alert,
            )

        return NavigationCommand(
            action="FORWARD",
            speed=self.config.forward_speed,
            reason=f"Path clear ({front_dist:.1f} cm >= {self.config.caution_distance_cm} cm)",
            safety_override=False,
            thermal_alert=thermal_alert,
        )
