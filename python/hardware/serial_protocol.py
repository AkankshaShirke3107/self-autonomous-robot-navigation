"""Serial communication protocol encoding, parsing, and validation.

Protocol format (newline-terminated ASCII CSV with 2-hex-digit XOR checksum):
- Arduino -> Laptop:
  SENS,<seq>,<arduino_ms>,<dist_cm>,<us_valid>,<amb_c>,<obj_c>,<th_valid>,<estop>,<status>*<HH>
- Laptop -> Arduino:
  CMD,<seq>,<action>,<speed_pwm>*<HH>
"""

from dataclasses import dataclass
import time
from typing import Optional

VALID_COMMANDS = frozenset({"STOP", "FORWARD", "LEFT", "RIGHT", "ESTOP", "PING"})
ZERO_SPEED_COMMANDS = frozenset({"STOP", "ESTOP", "PING"})


class ProtocolError(ValueError):
    """Raised when a serial frame is malformed, corrupted, or unsupported."""


@dataclass(frozen=True)
class ArduinoSensorPacket:
    """Validated sensor packet received from the Arduino Mega."""

    seq: int
    arduino_ms: int
    distance_cm: Optional[float]
    ultrasonic_valid: bool
    ambient_temp_c: Optional[float]
    object_temp_c: Optional[float]
    thermal_valid: bool
    estop_active: bool
    status_code: str
    received_at: float


def compute_checksum(payload: str) -> str:
    """Compute 2-character uppercase hex XOR checksum over ASCII payload."""
    checksum = 0
    for byte in payload.encode("ascii"):
        checksum ^= byte
    return f"{checksum:02X}"


def encode_command(seq: int, action: str, speed_pwm: int = 0) -> str:
    """Encode a validated Laptop -> Arduino command packet with newline terminator.

    Rejects unsupported actions (including BACKWARD/REVERSE) and invalid PWM values.
    """
    if seq < 0:
        raise ProtocolError("Sequence number must be non-negative.")

    action_norm = action.strip().upper()
    if action_norm not in VALID_COMMANDS:
        raise ProtocolError(
            f"Unsupported command '{action}'. Allowed: {sorted(VALID_COMMANDS)}"
        )

    if not isinstance(speed_pwm, int) or speed_pwm < 0 or speed_pwm > 255:
        raise ProtocolError(f"speed_pwm must be an integer in [0, 255], got {speed_pwm}")

    pwm = 0 if action_norm in ZERO_SPEED_COMMANDS else speed_pwm
    payload = f"CMD,{seq},{action_norm},{pwm}"
    return f"{payload}*{compute_checksum(payload)}\n"


def parse_sensor_line(
    raw_line: str, received_at: Optional[float] = None
) -> ArduinoSensorPacket:
    """Parse and validate an Arduino -> Laptop SENS packet."""
    if not raw_line or not isinstance(raw_line, str):
        raise ProtocolError("Empty serial line.")

    line = raw_line.strip()
    if "*" not in line:
        raise ProtocolError("Missing checksum delimiter '*'.")

    payload, cs_hex = line.rsplit("*", 1)
    if len(cs_hex) != 2:
        raise ProtocolError("Checksum must be 2 hex characters.")

    expected_cs = compute_checksum(payload)
    if cs_hex.upper() != expected_cs:
        raise ProtocolError(
            f"Checksum mismatch: expected {expected_cs}, got {cs_hex.upper()}"
        )

    parts = payload.split(",")
    if len(parts) != 10 or parts[0] != "SENS":
        raise ProtocolError(f"Invalid SENS field count or header: {payload}")

    try:
        seq = int(parts[1])
        arduino_ms = int(parts[2])
        raw_dist = float(parts[3])
        us_flag = int(parts[4])
        raw_amb = float(parts[5])
        raw_obj = float(parts[6])
        th_flag = int(parts[7])
        estop_flag = int(parts[8])
        status_code = parts[9].strip() or "UNKNOWN"
    except ValueError as exc:
        raise ProtocolError(f"Non-numeric field in SENS packet: {payload}") from exc

    if seq < 0 or arduino_ms < 0:
        raise ProtocolError("Negative sequence or timestamp in SENS packet.")
    if us_flag not in (0, 1) or th_flag not in (0, 1) or estop_flag not in (0, 1):
        raise ProtocolError("Validity/estop flags must be 0 or 1.")

    us_valid = us_flag == 1 and (2.0 <= raw_dist <= 400.0)
    th_valid = (
        th_flag == 1
        and (-40.0 <= raw_amb <= 125.0)
        and (-70.0 <= raw_obj <= 380.0)
    )

    return ArduinoSensorPacket(
        seq=seq,
        arduino_ms=arduino_ms,
        distance_cm=raw_dist if us_valid else None,
        ultrasonic_valid=us_valid,
        ambient_temp_c=raw_amb if th_valid else None,
        object_temp_c=raw_obj if th_valid else None,
        thermal_valid=th_valid,
        estop_active=(estop_flag == 1),
        status_code=status_code,
        received_at=received_at if received_at is not None else time.time(),
    )
