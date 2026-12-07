"""Stage 5 safe hardware integration check script (motors DISABLED by default)."""

import argparse
import time
from typing import Optional

from python.config.settings import HardwareConfig, SafetyConfig
from python.hardware.arduino_bridge import ArduinoBridge, discover_serial_ports
from python.hardware.hardware_sensor_pipeline import HardwareSensorPipeline
from python.hardware.motor_controller import MotorController
from python.hardware.serial_protocol import encode_command, parse_sensor_line
from python.navigation.safety import ACTION_STOP, SafetyController
from python.perception.sensor_fusion import SensorFusion
from python.perception.vision import VisualPerception


def run_protocol_simulation_check() -> None:
    """Run Test A: offline serial protocol parsing and validation check."""
    print("=== Test A: Serial Protocol Simulation Check ===")
    sample_payload = "SENS,1,1050,82.40,1,25.50,27.80,1,0,OK"
    from python.hardware.serial_protocol import compute_checksum

    line = f"{sample_payload}*{compute_checksum(sample_payload)}\n"
    pkt = parse_sensor_line(line)
    cmd = encode_command(1, "FORWARD", 120)
    print(f"Parsed packet: seq={pkt.seq}, dist={pkt.distance_cm}cm, obj={pkt.object_temp_c}C")
    print(f"Encoded command: {cmd.strip()}")
    print("Test A result: PASS\n")


def run_sensor_only_check(port: Optional[str], samples: int = 10) -> None:
    """Run Test C: read real Arduino ultrasonic + GY-906 sensors with motors disarmed."""
    print("=== Test C: Sensor-Only Hardware Check (Motors DISARMED) ===")
    hw_cfg = HardwareConfig(enabled=True, motors_armed=False, serial_port=port)
    safety = SafetyController(SafetyConfig())
    fusion = SensorFusion()
    vision = VisualPerception()

    with HardwareSensorPipeline(hardware_config=hw_cfg) as pipeline:
        if not pipeline.bridge.is_connected:
            print(f"Could not connect to Arduino: {pipeline.bridge.last_error}")
            return

        motors = MotorController(pipeline.bridge, safety, hw_cfg)
        for idx in range(1, samples + 1):
            reading = pipeline.read_forward_step(include_camera=True)
            vis = vision.extract_features(reading.camera_frame, source=reading.camera_source)
            obs = fusion.fuse(reading, vis)
            res = motors.dispatch(ACTION_STOP, obs)
            print(
                f"[{idx:02d}] us_ok={obs.ultrasonic_valid} dist={obs.ultrasonic_distance_cm} | "
                f"th_ok={obs.thermal_valid} amb={obs.ambient_temp_c} obj={obs.object_temp_c} | "
                f"cmd={res.command_sent} armed={res.motors_armed}"
            )
            time.sleep(0.2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5 Safe Hardware Integration Check")
    parser.add_argument(
        "--mode",
        choices=("list-ports", "sim-protocol", "sensor-only"),
        default="sim-protocol",
    )
    parser.add_argument("--port", default=None, help="Serial port (e.g. COM3)")
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args()

    if args.mode == "list-ports":
        print("Available serial ports:", discover_serial_ports())
    elif args.mode == "sim-protocol":
        run_protocol_simulation_check()
    elif args.mode == "sensor-only":
        run_sensor_only_check(args.port, samples=args.samples)


if __name__ == "__main__":
    main()
