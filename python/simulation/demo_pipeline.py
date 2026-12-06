"""Demonstration script for Stage 2 simulated sensor pipeline."""

from datetime import datetime
import time

from python.simulation.sensor_pipeline import SimulatedSensorPipeline


def run_demo(steps: int = 9, delay_s: float = 0.1) -> None:
    """Print simulated ultrasonic, servo, thermal, and camera readings."""
    print("=== Stage 2: Simulated Sensor Pipeline Demo ===")
    print("Note: All readings below are SIMULATED (no physical Arduino/sensors).\n")

    with SimulatedSensorPipeline(zone="mixed", seed=42) as pipeline:
        # Pin distinct obstacle distances at Left (150), Center (90), Right (30)
        pipeline.ultrasonic.set_true_distance(150, 22.0)   # Near obstacle on left
        pipeline.ultrasonic.set_true_distance(90, 85.0)    # Medium obstacle center
        pipeline.ultrasonic.set_true_distance(30, 210.0)   # Far clearance on right

        for step in range(1, steps + 1):
            if step == 5:
                print("\n--- Simulating warm object approaching (+14.0 C) ---")
                pipeline.thermal.set_heat_source(14.0)

            reading = pipeline.read_step(include_camera=True)
            ts_str = datetime.fromtimestamp(reading.timestamp).strftime("%H:%M:%S.%f")[:-3]
            dist_str = (
                f"{reading.ultrasonic_distance_cm:6.2f} cm"
                if reading.ultrasonic_valid and reading.ultrasonic_distance_cm is not None
                else "INVALID  "
            )
            if reading.thermal_valid:
                temp_str = (
                    f"Amb={reading.ambient_temp_c:5.2f}C, "
                    f"Obj={reading.object_temp_c:5.2f}C"
                )
            else:
                temp_str = "THERMAL INVALID"

            cam_shape = (
                tuple(reading.camera_frame.shape)
                if reading.camera_frame is not None
                else None
            )

            print(
                f"[{step:02d}] {ts_str} | {reading.source_label} | "
                f"Servo={reading.servo_angle_deg:3d}deg ({reading.servo_position_label:<6}) | "
                f"Dist={dist_str} (ok={reading.ultrasonic_valid}) | "
                f"{temp_str} (ok={reading.thermal_valid}) | "
                f"Cam={reading.camera_source} {cam_shape}"
            )
            time.sleep(delay_s)

        print("\nLatest Servo Scan Map (angle_deg -> distance_cm):")
        print(pipeline.servo.get_scan_map())


if __name__ == "__main__":
    run_demo()
