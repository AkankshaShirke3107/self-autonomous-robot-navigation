"""Unit tests for Stage 5 serial protocol, hardware bridge, motor safety, and mode separation."""

import time
import unittest
from serial import SerialException

from python.config.settings import CameraConfig, HardwareConfig, SafetyConfig
from python.hardware.arduino_bridge import ArduinoBridge
from python.hardware.hardware_sensor_pipeline import HardwareSensorPipeline
from python.hardware.mode_selector import create_sensor_pipeline
from python.hardware.motor_controller import MotorController
from python.hardware.serial_protocol import (
    ProtocolError,
    compute_checksum,
    encode_command,
    parse_sensor_line,
)
from python.navigation.safety import ACTION_FORWARD, ACTION_STOP, SafetyController
from python.perception.sensor_fusion import SensorFusion
from python.simulation.sensor_pipeline import SimulatedSensorPipeline


class FakeSerial:
    """In-memory mock serial port for deterministic Test A protocol & bridge tests."""

    def __init__(self, rx_lines: list[bytes] | None = None, fail_write: bool = False) -> None:
        self.rx_lines = list(rx_lines or [])
        self.tx_lines: list[str] = []
        self.is_open = True
        self.fail_write = fail_write

    @property
    def in_waiting(self) -> int:
        return len(self.rx_lines)

    def readline(self) -> bytes:
        if not self.rx_lines:
            return b""
        return self.rx_lines.pop(0)

    def write(self, data: bytes) -> int:
        if self.fail_write:
            raise SerialException("Simulated USB disconnect")
        self.tx_lines.append(data.decode("ascii"))
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.is_open = False


def _make_sens_line(
    seq: int = 1,
    arduino_ms: int = 1000,
    dist_cm: float = 85.0,
    us_valid: int = 1,
    amb_c: float = 25.0,
    obj_c: float = 27.5,
    th_valid: int = 1,
    estop: int = 0,
    status: str = "OK",
) -> bytes:
    payload = f"SENS,{seq},{arduino_ms},{dist_cm:.2f},{us_valid},{amb_c:.2f},{obj_c:.2f},{th_valid},{estop},{status}"
    return f"{payload}*{compute_checksum(payload)}\n".encode("ascii")


class TestSerialProtocol(unittest.TestCase):
    def test_valid_sensor_parsing_and_command_encoding(self) -> None:
        raw = _make_sens_line(seq=5, arduino_ms=2500, dist_cm=72.4, us_valid=1)
        pkt = parse_sensor_line(raw.decode("ascii"), received_at=100.0)
        self.assertEqual(pkt.seq, 5)
        self.assertEqual(pkt.arduino_ms, 2500)
        self.assertAlmostEqual(pkt.distance_cm or 0.0, 72.4)
        self.assertTrue(pkt.ultrasonic_valid)
        self.assertTrue(pkt.thermal_valid)
        self.assertFalse(pkt.estop_active)
        self.assertEqual(pkt.status_code, "OK")

        cmd = encode_command(3, "FORWARD", 120)
        self.assertTrue(cmd.startswith("CMD,3,FORWARD,120*"))
        self.assertTrue(cmd.endswith("\n"))

    def test_malformed_and_corrupted_messages_rejected(self) -> None:
        bad_lines = [
            "",
            "SENS,1,1000,50.0,1,25.0,26.0,1,0,OK",  # missing checksum
            "SENS,1,1000,50.0,1,25.0,26.0,1,0,OK*00",  # wrong checksum
            "SENS,1,1000,50.0*FF",  # wrong field count
            "OTHER,1,1000,50.0,1,25.0,26.0,1,0,OK*AA",  # wrong header
            "SENS,abc,1000,50.0,1,25.0,26.0,1,0,OK*00",  # non-numeric
        ]
        for line in bad_lines:
            with self.assertRaises(ProtocolError):
                parse_sensor_line(line)

    def test_unsupported_motor_commands_rejected(self) -> None:
        for bad_cmd in ("BACKWARD", "REVERSE", "RUN_ARBITRARY_CODE", ""):
            with self.assertRaises(ProtocolError):
                encode_command(1, bad_cmd, 100)
        with self.assertRaises(ProtocolError):
            encode_command(1, "FORWARD", 300)  # PWM > 255

    def test_invalid_sensor_flags_preserved(self) -> None:
        raw = _make_sens_line(
            seq=2, dist_cm=-1.0, us_valid=0, amb_c=-999.0, obj_c=-999.0, th_valid=0, status="US_INVALID"
        )
        pkt = parse_sensor_line(raw.decode("ascii"))
        self.assertFalse(pkt.ultrasonic_valid)
        self.assertIsNone(pkt.distance_cm)
        self.assertFalse(pkt.thermal_valid)
        self.assertIsNone(pkt.ambient_temp_c)


class TestArduinoBridgeAndModeSeparation(unittest.TestCase):
    def test_stale_and_duplicate_sequence_rejected(self) -> None:
        fake = FakeSerial(
            rx_lines=[
                _make_sens_line(seq=10, dist_cm=90.0),
                _make_sens_line(seq=10, dist_cm=15.0),  # duplicate seq ignored
            ]
        )
        cfg = HardwareConfig(
            enabled=True, serial_port="COM_FAKE", sensor_stale_timeout_s=0.5
        )
        bridge = ArduinoBridge(config=cfg, serial_factory=lambda **kw: fake)
        self.assertTrue(bridge.connect())

        pkt1 = bridge.read_latest_sensor(now_timestamp=100.0)
        self.assertIsNotNone(pkt1)
        assert pkt1 is not None
        self.assertEqual(pkt1.seq, 10)
        self.assertEqual(pkt1.distance_cm, 90.0)

        # Within stale timeout returns cached valid packet
        pkt2 = bridge.read_latest_sensor(now_timestamp=100.2)
        self.assertIsNotNone(pkt2)

        # Beyond stale timeout returns None (stale!)
        pkt3 = bridge.read_latest_sensor(now_timestamp=101.0)
        self.assertIsNone(pkt3)
        bridge.disconnect()

    def test_hardware_disabled_by_default_and_mode_selector(self) -> None:
        default_cfg = HardwareConfig()
        self.assertFalse(default_cfg.enabled)
        self.assertFalse(default_cfg.motors_armed)

        pipeline = create_sensor_pipeline(default_cfg)
        self.assertIsInstance(pipeline, SimulatedSensorPipeline)
        pipeline.close()

        with self.assertRaises(RuntimeError):
            HardwareSensorPipeline(hardware_config=HardwareConfig(enabled=False))

    def test_hardware_pipeline_never_fabricates_side_distances(self) -> None:
        fake = FakeSerial(rx_lines=[_make_sens_line(seq=1, dist_cm=65.0, us_valid=1)])
        hw_cfg = HardwareConfig(enabled=True, serial_port="COM_FAKE")
        bridge = ArduinoBridge(config=hw_cfg, serial_factory=lambda **kw: fake)
        bridge.connect()
        pipeline = HardwareSensorPipeline(
            hardware_config=hw_cfg,
            camera_config=CameraConfig(prefer_hardware=False),
            bridge=bridge,
        )
        reading = pipeline.read_forward_step(include_camera=True, now_timestamp=200.0)
        self.assertFalse(reading.is_simulated)
        self.assertEqual(reading.scan_distances_cm, {})
        self.assertFalse(reading.camera_valid)  # No synthetic fallback allowed in hardware mode
        self.assertEqual(reading.ultrasonic_distance_cm, 65.0)
        pipeline.close()


class TestMotorControllerAndSafetyIntegration(unittest.TestCase):
    def _build_obs(self, bridge: ArduinoBridge, now_ts: float):
        hw_cfg = bridge.config
        pipeline = HardwareSensorPipeline(
            hardware_config=hw_cfg,
            camera_config=CameraConfig(prefer_hardware=False),
            bridge=bridge,
        )
        reading = pipeline.read_forward_step(include_camera=False, now_timestamp=now_ts)
        return SensorFusion().fuse(reading, None, now_timestamp=now_ts)

    def test_disarmed_motors_always_send_stop(self) -> None:
        fake = FakeSerial(rx_lines=[_make_sens_line(seq=1, dist_cm=120.0, us_valid=1)])
        hw_cfg = HardwareConfig(enabled=True, motors_armed=False, serial_port="COM_FAKE")
        bridge = ArduinoBridge(config=hw_cfg, serial_factory=lambda **kw: fake)
        bridge.connect()
        motors = MotorController(bridge, SafetyController(SafetyConfig()), hw_cfg)

        obs = self._build_obs(bridge, now_ts=100.0)
        res = motors.dispatch(ACTION_FORWARD, obs, now_timestamp=100.0)
        self.assertFalse(res.motors_armed)
        self.assertEqual(res.command_sent, "STOP")
        self.assertEqual(res.pwm_sent, 0)
        bridge.disconnect()

    def test_safety_controller_overrides_close_obstacle_and_estop(self) -> None:
        fake = FakeSerial(rx_lines=[_make_sens_line(seq=1, dist_cm=12.0, us_valid=1)])
        hw_cfg = HardwareConfig(enabled=True, motors_armed=True, serial_port="COM_FAKE")
        bridge = ArduinoBridge(config=hw_cfg, serial_factory=lambda **kw: fake)
        bridge.connect()
        safety = SafetyController(SafetyConfig(emergency_stop_distance_cm=20.0))
        motors = MotorController(bridge, safety, hw_cfg)

        obs = self._build_obs(bridge, now_ts=100.0)
        res = motors.dispatch(ACTION_FORWARD, obs, now_timestamp=100.0)
        self.assertTrue(res.safety_decision.overridden)
        self.assertEqual(res.command_sent, "STOP")

        # E-stop cannot be bypassed even if distance becomes large
        fake.rx_lines.append(_make_sens_line(seq=2, dist_cm=150.0, us_valid=1))
        motors.emergency_stop()
        obs2 = self._build_obs(bridge, now_ts=100.1)
        res2 = motors.dispatch(ACTION_FORWARD, obs2, now_timestamp=100.1)
        self.assertEqual(res2.command_sent, "ESTOP")
        self.assertTrue(any("ESTOP" in line for line in fake.tx_lines))
        bridge.disconnect()

    def test_serial_disconnect_failure_handled_safely(self) -> None:
        fake = FakeSerial(rx_lines=[_make_sens_line(seq=1, dist_cm=120.0, us_valid=1)])
        hw_cfg = HardwareConfig(enabled=True, motors_armed=True, serial_port="COM_FAKE")
        bridge = ArduinoBridge(config=hw_cfg, serial_factory=lambda **kw: fake)
        bridge.connect()
        motors = MotorController(bridge, SafetyController(SafetyConfig()), hw_cfg)

        obs = self._build_obs(bridge, now_ts=100.0)
        fake.fail_write = True
        res = motors.dispatch(ACTION_FORWARD, obs, now_timestamp=100.0)
        self.assertFalse(res.serial_sent)
        self.assertFalse(bridge.is_connected)


if __name__ == "__main__":
    unittest.main()
