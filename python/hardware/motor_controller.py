"""Safe hardware motor controller gated by SafetyController and arming flags."""

from dataclasses import dataclass
from typing import Optional

from python.config.settings import HardwareConfig
from python.hardware.arduino_bridge import ArduinoBridge
from python.navigation.safety import (
    ACTION_FORWARD,
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_STOP,
    SafetyController,
    SafetyDecision,
)
from python.perception.sensor_fusion import NavigationObservation

_ACTION_TO_SERIAL = {
    ACTION_STOP: "STOP",
    ACTION_FORWARD: "FORWARD",
    ACTION_LEFT: "LEFT",
    ACTION_RIGHT: "RIGHT",
}


@dataclass(frozen=True)
class MotorDispatchResult:
    """Outcome of passing a proposed action through SafetyController and serial."""

    safety_decision: SafetyDecision
    serial_sent: bool
    motors_armed: bool
    command_sent: str
    pwm_sent: int


class MotorController:
    """Dispatches validated motor commands to Arduino Mega via ArduinoBridge.

    All physical motor commands MUST pass through SafetyController.
    Motors remain disarmed unless HardwareConfig.enabled and motors_armed are True.
    """

    def __init__(
        self,
        bridge: ArduinoBridge,
        safety: SafetyController,
        hardware_config: Optional[HardwareConfig] = None,
    ) -> None:
        self.bridge = bridge
        self.safety = safety
        self.hardware_config = hardware_config or HardwareConfig()

    def dispatch(
        self,
        proposed_action: int,
        obs: NavigationObservation,
        now_timestamp: Optional[float] = None,
    ) -> MotorDispatchResult:
        """Filter proposed action via SafetyController and send safe serial command."""
        decision = self.safety.filter_action(
            proposed_action, obs, now_timestamp=now_timestamp
        )

        # If hardware mode or motors are disarmed, only STOP is ever permitted
        if not self.hardware_config.enabled or not self.hardware_config.motors_armed:
            sent = self.bridge.send_stop() if self.bridge.is_connected else False
            return MotorDispatchResult(
                safety_decision=decision,
                serial_sent=sent,
                motors_armed=False,
                command_sent="STOP",
                pwm_sent=0,
            )

        if self.safety.emergency_stop:
            sent = self.bridge.send_estop() if self.bridge.is_connected else False
            return MotorDispatchResult(
                safety_decision=decision,
                serial_sent=sent,
                motors_armed=True,
                command_sent="ESTOP",
                pwm_sent=0,
            )

        serial_cmd = _ACTION_TO_SERIAL.get(decision.action, "STOP")
        if serial_cmd == "STOP":
            pwm = 0
        elif serial_cmd == "FORWARD":
            pwm = min(self.hardware_config.forward_pwm, self.hardware_config.max_pwm)
        else:
            pwm = min(self.hardware_config.turn_pwm, self.hardware_config.max_pwm)

        sent = self.bridge.send_command(serial_cmd, pwm)
        if not sent:
            # Connection failure -> attempt immediate STOP on safety fallback
            self.bridge.send_stop()

        return MotorDispatchResult(
            safety_decision=decision,
            serial_sent=sent,
            motors_armed=True,
            command_sent=serial_cmd,
            pwm_sent=pwm,
        )

    def emergency_stop(self) -> bool:
        """Engage SafetyController E-stop and transmit ESTOP to Arduino."""
        self.safety.trigger_estop()
        if self.bridge.is_connected:
            return self.bridge.send_estop()
        return False
