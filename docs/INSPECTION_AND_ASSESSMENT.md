# Stage 6: Inspection and Hazard Assessment Logic

## 1. Purpose & Sensor Boundaries
The robot's objective is **underground mine-like inspection and condition reporting**, not goal-reaching or certifying a mine as safe for human entry.

Confirmed sensors and strict boundaries:
- **USB Webcam (Laptop):** Estimates brightness, low-light status, contrast, Laplacian clarity, center/sector edge density, and frame-to-frame scene change. Cannot detect gas, smoke reliability, or structural integrity.
- **Fixed Forward HC-SR04 Ultrasonic (Arduino):** Measures forward distance (`2.0–400.0 cm`) only. Never produces side/rear measurements; missing or stale readings map to `UNKNOWN_INVALID` (never clear space).
- **GY-906 / MLX90614 Thermal (Arduino):** Point object & ambient temperature only. Not a thermal camera and cannot independently confirm fire.
- **External Torch:** Illumination only, not a sensor.

---

## 2. Modules (`python/inspection/`)
- `visual_inspector.py`: Classifies frames into `VALID_VISUAL`, `POOR_QUALITY`, `POSSIBLE_VISUAL_OBSTRUCTION`, `UNCERTAIN`, or `INVALID_FRAME`.
- `temperature_assessor.py`: Classifies GY-906 readings into `NORMAL`, `ELEVATED`, `HIGH_ANOMALY`, or `UNAVAILABLE`.
- `obstacle_assessor.py`: Classifies fixed forward HC-SR04 readings into `CLEAR`, `CAUTION`, `OBSTACLE_DETECTED`, `CRITICAL_STOP`, or `UNKNOWN_INVALID`.
- `reliability_assessor.py`: Distinguishes `KNOWN`, `UNCERTAIN`, and `UNKNOWN` across modalities, checking freshness, timestamp skew, unavailable sensors, and ultrasonic-vs-visual conflicts.
- `assessment_engine.py`: Combines all assessors using deterministic priority rules:
  1. `CRITICAL` (emergency stop, `< 20 cm` obstacle, or `>= 70 °C` object anomaly)
  2. `INSUFFICIENT DATA` (forward ultrasonic missing/invalid/stale, or both camera and thermal unavailable)
  3. `WARNING` (`< 35 cm` obstacle, elevated temperature/delta, or sensor conflict)
  4. `CAUTION` (`< 60 cm` forward object, poor/uncertain visibility, or missing auxiliary sensor)
  5. `NORMAL OBSERVATIONS` (all available sensors valid, fresh, consistent, and clear)
- `report_generator.py`: Generates structured reports (`to_text()` and `to_json()`) including the permanent limitation statement.
- `history_store.py`: Appends records to `logs/inspection_history.json` safely without overwriting valid records, backing up corrupted files before recovery.
- `inspector_pipeline.py`: Integrates assessment with `SensorFusion` and `SafetyController`, preserving `SafetyController` as final authority over movement actions.
