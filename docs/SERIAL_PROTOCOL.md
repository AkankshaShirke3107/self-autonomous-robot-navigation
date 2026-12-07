# Serial Communication Protocol (Stage 5)

## 1. Transport Settings & Baud Rate Justification
- **Baud Rate:** `115200` bps (`8N1`, no hardware flow control)
- **Terminator:** `\n` (LF)
- **Encoding:** Plain ASCII

**Why `115200` bps?**
- Each `SENS` frame is ~45–60 bytes (~5 ms at 115200 bps), leaving generous margin for a 10–20 Hz control loop without blocking Arduino `loop()` execution.
- `9600` bps is unnecessarily slow (~60 ms per packet), while higher rates (`>= 500000`) can experience framing errors over cheap USB-serial cables. `115200` is the standard sweet spot for Arduino Mega (`ATmega2560`).

---

## 2. Checksum Calculation
Every message ends with `*<HH>\n`, where `<HH>` is the 2-digit uppercase hexadecimal XOR of all ASCII bytes **before** `*`.

Example in Python:
```python
checksum = 0
for b in payload.encode("ascii"):
    checksum ^= b
```

---

## 3. Arduino Mega → Laptop (`SENS`)
Published every `100 ms` (`10 Hz`):

```text
SENS,<seq>,<arduino_ms>,<dist_cm>,<us_valid>,<amb_c>,<obj_c>,<th_valid>,<estop>,<status>*<HH>\n
```

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `seq` | `int >= 0` | Monotonic packet counter for detecting duplicates/drops |
| `arduino_ms` | `int >= 0` | Arduino `millis()` timestamp |
| `dist_cm` | `float` | Fixed forward ultrasonic distance (`2.0..400.0` cm, `-1.00` when invalid) |
| `us_valid` | `0` or `1` | `1` only when echo succeeded within valid range |
| `amb_c` | `float` | GY-906 ambient temperature (°C, `-999.00` when invalid) |
| `obj_c` | `float` | GY-906 object temperature (°C, `-999.00` when invalid) |
| `th_valid` | `0` or `1` | `1` only when I2C read succeeded within MLX90614 range |
| `estop` | `0` or `1` | `1` if Arduino emergency stop is latched |
| `status` | `string` | `OK`, `READY`, `PINS_UNCONFIRMED`, `MOTORS_DISABLED`, `US_INVALID`, `ESTOP_OBSTACLE`, `ESTOP_LATCHED`, `CMD_TIMEOUT`, `BAD_CS`, `BAD_FMT`, `UNSUPPORTED_CMD` |

**Example (valid reading):**
```text
SENS,42,12540,84.50,1,26.10,28.45,1,0,OK*3C
```

**Example (ultrasonic timeout — never treated as clear space):**
```text
SENS,43,12640,-1.00,0,26.10,28.45,1,0,US_INVALID*2B
```

---

## 4. Laptop → Arduino Mega (`CMD`)
```text
CMD,<seq>,<action>,<speed_pwm>*<HH>\n
```

- **Allowed `<action>` tokens ONLY:** `STOP`, `FORWARD`, `LEFT`, `RIGHT`, `ESTOP`, `PING`
- **`BACKWARD` / `REVERSE` is strictly rejected** (no rear distance sensor).
- **`speed_pwm`:** integer `0..255` (forced to `0` for `STOP`, `ESTOP`, `PING`; capped conservatively by `HardwareConfig.max_pwm` and Arduino `MAX_SAFE_PWM`).

**Examples:**
- Move forward at PWM 120: `CMD,10,FORWARD,120*63\n`
- Heartbeat keepalive: `CMD,11,PING,0*50\n`
- Emergency stop: `CMD,12,ESTOP,0*23\n`

---

## 5. Timeouts & Fault Handling
- **Arduino Watchdog (`500 ms`):** If no valid `CMD` or `PING` arrives within `500 ms`, Arduino automatically stops all motors (`CMD_TIMEOUT`).
- **Python Stale Sensor Timeout (`0.75 s`):** If no valid increasing-`seq` `SENS` packet arrives within `0.75 s`, Python converts the reading to invalid (`ultrasonic_valid=False`) so `SafetyController` issues `STOP`.
- **Checksum / Format Rejection:** Any malformed line, bad checksum, or unallowlisted command immediately stops motors on Arduino and is discarded by Python.
