"""Independent safety controller that overrides RL or baseline actions when unsafe."""

from dataclasses import dataclass
import time
from typing import Dict, Optional

from python.config.settings import SafetyConfig
from python.perception.sensor_fusion import NavigationObservation

ACTION_STOP = 0
ACTION_FORWARD = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3

ACTION_NAMES: Dict[int, str] = {
    ACTION_STOP: "STOP",
    ACTION_FORWARD: "MOVE_FORWARD",
    ACTION_LEFT: "TURN_LEFT",
    ACTION_RIGHT: "TURN_RIGHT",
}


@dataclass(frozen=True)
class SafetyDecision:
    """Result of evaluating a proposed action against safety rules."""

    action: int
    action_name: str
    overridden: bool
    reason: str
    proposed_action: int


class SafetyController:
    """Independent safety layer for the 4-action fixed-forward-sensor robot.

    Never allows blind reversing and cannot be overridden by the RL policy.
    """

    def __init__(self, config: Optional[SafetyConfig] = None) -> None:
        self.config = config or SafetyConfig()
        self.emergency_stop: bool = False

    def trigger_estop(self) -> None:
        """Engage emergency stop; RL policy cannot clear or bypass this."""
        self.emergency_stop = True

    def clear_estop(self) -> None:
        """Manually clear emergency stop."""
        self.emergency_stop = False

    def filter_action(
        self,
        proposed_action: int,
        obs: NavigationObservation,
        now_timestamp: Optional[float] = None,
    ) -> SafetyDecision:
        """Validate proposed discrete action [0..3] and override to STOP if unsafe."""
        now_ts = now_timestamp if now_timestamp is not None else time.time()

        # 1. Hardware/software emergency stop cannot be overridden by RL
        if self.emergency_stop:
            return SafetyDecision(
                action=ACTION_STOP,
                action_name=ACTION_NAMES[ACTION_STOP],
                overridden=(proposed_action != ACTION_STOP),
                reason="Emergency stop active",
                proposed_action=proposed_action,
            )

        # 2. Reject invalid/unsupported actions (e.g., no rear sensor -> no reverse)
        if proposed_action not in ACTION_NAMES:
            return SafetyDecision(
                action=ACTION_STOP,
                action_name=ACTION_NAMES[ACTION_STOP],
                overridden=True,
                reason=f"Unsupported action {proposed_action} overridden to STOP",
                proposed_action=proposed_action,
            )

        # 3. Stale or missing timestamp check
        if obs.arduino_timestamp is None or (
            now_ts - obs.arduino_timestamp > self.config.max_sensor_age_s
        ):
            return SafetyDecision(
                action=ACTION_STOP,
                action_name=ACTION_NAMES[ACTION_STOP],
                overridden=(proposed_action != ACTION_STOP),
                reason="Stale or missing sensor timestamp",
                proposed_action=proposed_action,
            )

        # 4. Unreliable sensor synchronization skew
        if (
            obs.sensor_time_skew_s is not None
            and obs.sensor_time_skew_s > self.config.max_time_skew_s
        ):
            return SafetyDecision(
                action=ACTION_STOP,
                action_name=ACTION_NAMES[ACTION_STOP],
                overridden=(proposed_action != ACTION_STOP),
                reason="Sensor time skew exceeded safety limit",
                proposed_action=proposed_action,
            )

        # 5. Missing or invalid forward ultrasonic reading
        if not obs.ultrasonic_valid or obs.ultrasonic_distance_cm is None:
            return SafetyDecision(
                action=ACTION_STOP,
                action_name=ACTION_NAMES[ACTION_STOP],
                overridden=(proposed_action != ACTION_STOP),
                reason="Invalid or missing forward ultrasonic reading",
                proposed_action=proposed_action,
            )

        # 6. Emergency obstacle distance threshold
        if obs.ultrasonic_distance_cm < self.config.emergency_stop_distance_cm:
            return SafetyDecision(
                action=ACTION_STOP,
                action_name=ACTION_NAMES[ACTION_STOP],
                overridden=(proposed_action != ACTION_STOP),
                reason=(
                    f"Forward obstacle within emergency threshold "
                    f"({obs.ultrasonic_distance_cm:.1f} cm < "
                    f"{self.config.emergency_stop_distance_cm:.1f} cm)"
                ),
                proposed_action=proposed_action,
            )

        # 7. Turn actions require genuine measured clearance in that direction
        if proposed_action == ACTION_LEFT and obs.left_distance_cm is None:
            return SafetyDecision(
                action=ACTION_STOP,
                action_name=ACTION_NAMES[ACTION_STOP],
                overridden=True,
                reason="TURN_LEFT overridden: left-side clearance is unmeasured",
                proposed_action=proposed_action,
            )
        if proposed_action == ACTION_RIGHT and obs.right_distance_cm is None:
            return SafetyDecision(
                action=ACTION_STOP,
                action_name=ACTION_NAMES[ACTION_STOP],
                overridden=True,
                reason="TURN_RIGHT overridden: right-side clearance is unmeasured",
                proposed_action=proposed_action,
            )

        # 8. Invalid or unavailable camera frame prohibits all movement
        if not obs.visual_valid:
            return SafetyDecision(
                action=ACTION_STOP,
                action_name=ACTION_NAMES[ACTION_STOP],
                overridden=(proposed_action != ACTION_STOP),
                reason="Invalid or unavailable camera frame - movement disabled",
                proposed_action=proposed_action,
            )

        # 9. Forward obstacle stop threshold (below 35 cm)
        if obs.ultrasonic_distance_cm < self.config.obstacle_stop_distance_cm:
            return SafetyDecision(
                action=ACTION_STOP,
                action_name=ACTION_NAMES[ACTION_STOP],
                overridden=(proposed_action != ACTION_STOP),
                reason=(
                    f"Forward obstacle detected "
                    f"({obs.ultrasonic_distance_cm:.1f} cm < "
                    f"{self.config.obstacle_stop_distance_cm:.1f} cm)"
                ),
                proposed_action=proposed_action,
            )

        # 10. Poor-quality (low-light) visual observation requires >= caution_distance_cm (55 cm)
        if (
            obs.is_low_light
            and obs.ultrasonic_distance_cm < self.config.caution_distance_cm
        ):
            return SafetyDecision(
                action=ACTION_STOP,
                action_name=ACTION_NAMES[ACTION_STOP],
                overridden=(proposed_action != ACTION_STOP),
                reason=(
                    f"Low-light visibility with distance below caution threshold "
                    f"({obs.ultrasonic_distance_cm:.1f} cm < "
                    f"{self.config.caution_distance_cm:.1f} cm)"
                ),
                proposed_action=proposed_action,
            )

        return SafetyDecision(
            action=proposed_action,
            action_name=ACTION_NAMES[proposed_action],
            overridden=False,
            reason="Action permitted by safety layer",
            proposed_action=proposed_action,
        )
