# Hardware Configuration, Inspection, and Staged Testing Guide (Stage 5)

> [!CAUTION]
> **Safety & Capabilities Disclaimer:**
> 1. Do NOT wire or power motors until every placeholder in `config/hardware_config.template.json` and `arduino/robot_controller/hardware_pins.h` is confirmed against your physical components.
> 2. The current sensors (1x forward ultrasonic, 1x GY-906 thermal, 1x USB webcam) **cannot** detect methane, carbon monoxide, oxygen deficiency, or structural/roof instability. This prototype must **never** be used to certify a mine as safe for human entry.

---

## 1. Mandatory Pre-Wiring Physical Inspections

Before assigning pins or connecting power, inspect and record:

1. **L298N Motor Driver Module:**
   - Verify exact silkscreen labels: `ENA`, `IN1`, `IN2`, `IN3`, `IN4`, `ENB`, `+12V` (or `VMS`), `GND`, `+5V` (and whether the onboard 5V regulator jumper is installed or removed).
2. **Fixed Forward-Facing Ultrasonic Sensor:**
   - Confirm exact model (e.g., `HC-SR04` 5V vs `HC-SR04P` 3.3–5V) and pin order (`VCC`, `TRIG`, `ECHO`, `GND`).
3. **GY-906 (MLX90614) Thermal Breakout:**
   - Confirm whether your breakout is `3.3V`-only (`MLX90614ESF-BAA`) or has an onboard `5V → 3.3V` LDO regulator (`VCC` tolerance) and I2C pull-up resistors (`SDA`, `SCL`). Connecting 5V directly to a 3.3V-only MLX90614 can permanently damage it.
4. **DC Motors (4x, rated 3–6 V):**
   - Measure or obtain the **stall current** per motor at your operating voltage.
5. **Battery / Power Supply:**
   - Confirm chemistry, nominal/fully-charged voltage (e.g., 2S Li-ion `7.4 V` nominal / `8.4 V` peak), and maximum continuous discharge current (`A`), plus a physical power switch / fuse.

---

## 2. L298N Current, Voltage Drop, and Thermal Considerations

- **Internal Voltage Drop (~1.5 V – 2.0 V, up to ~3 V+ under heavy load):**
  The L298N uses bipolar Darlington transistors, so it drops roughly **1.5 V to 2.0 V** across the driver before reaching your 3–6 V DC motors. For example, a `7.4 V` battery delivers roughly `5.4 V – 5.9 V` to the motors (matching a 3–6 V motor rating safely), whereas a `5 V` supply may leave motors weak or stalled.
- **Combined 4-Motor Current vs. L298N Limit (`2 A` continuous per channel):**
  Wiring 2 left motors in parallel on Channel A and 2 right motors in parallel on Channel B doubles the current per channel. You **must** verify that `2 × (single motor stall current)` does not exceed the L298N channel limit (`2 A` continuous / `2.5–3 A` brief peak) or overheat the heatsink.
- **Heat Dissipation:**
  At `2 A` with a `2 V` drop, each channel dissipates `~4 W` of heat (`P = I × V_drop`). Ensure the L298N heatsink has airflow and never run stalled motors continuously.

---

## 3. Common Ground & Logic vs. Motor Power Separation

- **Separate Supplies:**
  - **Arduino Mega logic:** Powered safely via **laptop USB cable** (which also carries USB serial).
  - **L298N motor power (`VMS` / `+12V` terminal):** Powered from your dedicated **motor battery** through a physical ON/OFF switch.
  - Do **not** power DC motors from the Arduino Mega `5V` pin (motor inductive spikes and current draw will brown-out or damage the Mega).
- **Mandatory Common Ground (`GND`):**
  - Connect the battery negative / L298N `GND` directly to an Arduino Mega `GND` pin so logic signals (`IN1..IN4`, `ENA`, `ENB`) share a common reference voltage.

---

## 4. Staged Integration Test Plan (Tests A – F)

Do **not** connect everything and run the robot at once. Execute strictly in order:

- **Test A – Protocol Simulation (No Hardware Needed):**
  Run `.\venv\Scripts\python.exe -m python.hardware.integration_check --mode sim-protocol` and unit tests.
- **Test B – Arduino Firmware Compilation:**
  Install Arduino IDE 2.x (or `arduino-cli`), open `arduino/robot_controller/robot_controller.ino`, select **Arduino Mega or Mega 2560**, and compile (`Verify`).
- **Test C – Sensor-Only Hardware Test (Motors Disconnected / `MOTORS_ENABLED = 0`):**
  1. Confirm ultrasonic & GY-906 pins in `hardware_pins.h` (`HARDWARE_PINS_CONFIRMED 1`, keep `MOTORS_ENABLED 0`).
  2. Upload firmware, keep L298N motor battery **OFF/disconnected**.
  3. Run `.\venv\Scripts\python.exe -m python.hardware.integration_check --mode sensor-only --port <COM_PORT>`.
  4. Place hand at known distances and cover/uncover sensor to verify both valid distances and `US_INVALID`, plus GY-906 ambient/object temperatures.
- **Test D – Motor-Driver Test (One Motor at a Time, Robot Raised on Stand):**
  1. Confirm L298N pins, battery, and motor current ratings first.
  2. Test one motor channel at a conservative PWM (`<= 120`), verify spin direction and `STOP`.
- **Test E – Communication-Loss Watchdog Test (Robot Raised on Stand):**
  1. Command a slow wheel spin in a controlled test, then unplug the USB cable.
  2. Confirm Arduino stops all motors within `500 ms` (`CMD_TIMEOUT`).
- **Test F – Supervised Low-Speed Movement Test (No PPO Autonomy):**
  Only after Tests A–E pass, test in a clear indoor corridor with low PWM and an accessible physical battery cutoff switch.
