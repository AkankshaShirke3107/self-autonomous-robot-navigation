"""PySerial communication bridge between laptop Python and Arduino Mega."""

import time
from typing import Callable, List, Optional, Tuple
import serial
from serial import SerialException
import serial.tools.list_ports

from python.config.settings import HardwareConfig
from python.hardware.serial_protocol import (
    ArduinoSensorPacket,
    ProtocolError,
    encode_command,
    parse_sensor_line,
)


def discover_serial_ports() -> List[Tuple[str, str]]:
    """Return available serial ports as [(device, description), ...]."""
    return [(p.device, p.description) for p in serial.tools.list_ports.comports()]


class ArduinoBridge:
    """Manages USB serial connection, sensor parsing, and safe motor commands."""

    def __init__(
        self,
        config: Optional[HardwareConfig] = None,
        serial_factory: Optional[Callable[..., serial.Serial]] = None,
    ) -> None:
        self.config = config or HardwareConfig()
        self._serial_factory = serial_factory or serial.Serial
        self._conn: Optional[serial.Serial] = None
        self._tx_seq: int = 0
        self._last_rx_seq: Optional[int] = None
        self._last_packet: Optional[ArduinoSensorPacket] = None
        self._last_tx_time: float = 0.0
        self.last_error: Optional[str] = None

    @property
    def is_connected(self) -> bool:
        """True if serial transport is open."""
        return self._conn is not None and bool(getattr(self._conn, "is_open", True))

    def resolve_port(self) -> Optional[str]:
        """Return configured serial port, or auto-detect a likely Arduino port."""
        if self.config.serial_port:
            return self.config.serial_port
        for device, desc in discover_serial_ports():
            desc_low = desc.lower()
            if "arduino" in desc_low or "ch340" in desc_low or "usb serial" in desc_low:
                return device
        return None

    def connect(self) -> bool:
        """Open USB serial port to Arduino Mega safely."""
        port = self.resolve_port()
        if not port:
            self.last_error = "No Arduino serial port configured or discovered."
            return False

        try:
            self._conn = self._serial_factory(
                port=port,
                baudrate=self.config.baud_rate,
                timeout=self.config.serial_timeout_s,
            )
            self._last_rx_seq = None
            self._last_packet = None
            self.last_error = None
            # Send immediate STOP on link establishment
            self.send_stop()
            return True
        except SerialException as exc:
            self._conn = None
            self.last_error = f"Serial connection failed: {exc}"
            return False

    def disconnect(self) -> None:
        """Send STOP if possible and close the serial connection cleanly."""
        if self._conn is not None:
            try:
                if getattr(self._conn, "is_open", True):
                    self.send_stop()
            except Exception:
                pass
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def reconnect(self) -> bool:
        """Close any stale handle and attempt reconnection."""
        self.disconnect()
        return self.connect()

    def _next_tx_seq(self) -> int:
        seq = self._tx_seq
        self._tx_seq += 1
        return seq

    def send_command(self, action: str, speed_pwm: int = 0) -> bool:
        """Encode, validate, and transmit a command over serial."""
        if not self.is_connected or self._conn is None:
            self.last_error = "Cannot send command: serial not connected."
            return False

        capped_pwm = min(int(speed_pwm), self.config.max_pwm)
        try:
            frame = encode_command(self._next_tx_seq(), action, capped_pwm)
            self._conn.write(frame.encode("ascii"))
            self._conn.flush()
            self._last_tx_time = time.time()
            self.last_error = None
            return True
        except (ProtocolError, SerialException, OSError) as exc:
            self.last_error = f"Serial send failed: {exc}"
            if isinstance(exc, (SerialException, OSError)):
                self._conn = None
            return False

    def send_stop(self) -> bool:
        """Send STOP command to halt all motors."""
        return self.send_command("STOP", 0)

    def send_estop(self) -> bool:
        """Send hardware ESTOP command."""
        return self.send_command("ESTOP", 0)

    def send_heartbeat(self) -> bool:
        """Send PING heartbeat to keep Arduino watchdog alive when idle."""
        return self.send_command("PING", 0)

    def read_latest_sensor(
        self, now_timestamp: Optional[float] = None
    ) -> Optional[ArduinoSensorPacket]:
        """Drain buffered lines and return the freshest valid, non-stale sensor packet."""
        if not self.is_connected or self._conn is None:
            return None

        now_ts = now_timestamp if now_timestamp is not None else time.time()
        freshest: Optional[ArduinoSensorPacket] = None

        try:
            # Read up to 16 pending lines to clear backlog without blocking forever
            for _ in range(16):
                waiting = getattr(self._conn, "in_waiting", None)
                if waiting is not None and waiting == 0 and freshest is not None:
                    break
                raw_bytes = self._conn.readline()
                if not raw_bytes:
                    break
                line = raw_bytes.decode("ascii", errors="replace")
                try:
                    pkt = parse_sensor_line(line, received_at=now_ts)
                except ProtocolError as exc:
                    self.last_error = str(exc)
                    continue

                if self._last_rx_seq is not None and pkt.seq <= self._last_rx_seq:
                    # Reject duplicate or out-of-order stale sequence numbers
                    continue

                self._last_rx_seq = pkt.seq
                self._last_packet = pkt
                freshest = pkt
                if waiting is not None and getattr(self._conn, "in_waiting", 0) == 0:
                    break
        except (SerialException, OSError) as exc:
            self.last_error = f"Serial read failed: {exc}"
            self._conn = None
            return None

        if freshest is not None:
            return freshest

        if self._last_packet is not None:
            age = now_ts - self._last_packet.received_at
            if age <= self.config.sensor_stale_timeout_s:
                return self._last_packet
            self.last_error = (
                f"Sensor packet stale ({age:.2f}s > {self.config.sensor_stale_timeout_s}s)"
            )
            return None

        return None

    def __enter__(self) -> "ArduinoBridge":
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.disconnect()
