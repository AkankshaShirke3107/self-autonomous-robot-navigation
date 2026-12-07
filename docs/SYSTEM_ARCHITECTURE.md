# Stage 7: Integrated System Architecture

## 1. End-to-End 11-Step Workflow
`MineInspectionSystem` (`python/system/controller.py`) orchestrates existing modular components without duplicating logic:

1. **Sensor Acquisition:** `SimulatedSensorPipeline` (default) or `HardwareSensorPipeline` (when `HardwareConfig.enabled=True`) produces `SensorReading`.
2. **Visual Perception:** `VisualInspector` reuses Stage 3 `VisualPerception` to extract brightness, low-light status, contrast, Laplacian clarity, center/side edge densities, and scene change.
3. **Sensor Fusion:** `SensorFusion.fuse()` produces `NavigationObservation` with timestamps, validity flags, and skew.
4. **Observation Reliability:** `ReliabilityAssessor` classifies `KNOWN`, `UNCERTAIN`, or `UNKNOWN` across modalities and detects conflicts.
5. **Forward Obstacle Assessment:** `ForwardObstacleAssessor` evaluates fixed forward HC-SR04 distance only (`CLEAR`, `CAUTION`, `OBSTACLE_DETECTED`, `CRITICAL_STOP`, `UNKNOWN_INVALID`).
6. **Temperature Assessment:** `TemperatureAssessor` evaluates GY-906 object & ambient temperatures (`NORMAL`, `ELEVATED`, `HIGH_ANOMALY`, `UNAVAILABLE`).
7. **Inspection Assessment:** `InspectionAssessmentEngine` combines Steps 2–6 into an overall status (`CRITICAL`, `INSUFFICIENT DATA`, `WARNING`, `CAUTION`, `NORMAL OBSERVATIONS`) with permanent limitation notices.
8. **Navigation Decision:** Configurable selector chooses `RuleBasedNavigator` (`allow_reverse=False`) or pre-trained `PPO` (`models/ppo_mine_inspector_tuned.zip`).
9. **Safety Authority:** `SafetyController.filter_action()` retains final authority over every action (`STOP`, `MOVE_FORWARD`, `TURN_LEFT`, `TURN_RIGHT`; no blind reverse, no PPO override of E-stop).
10. **Actuation Sink:** In simulation mode, forwards the validated action to the simulation callback/environment; hardware mode stays disabled by default.
11. **Reporting & History:** `InspectionReportGenerator` formats JSON/text reports and `InspectionHistoryStore` appends records safely to `logs/inspection_history.json`.

---

## 2. Mode Separation & Safety Boundaries
- **Simulation Default:** `SystemConfig.mode = "simulation"`, `HardwareConfig.enabled = False`, `HardwareConfig.motors_armed = False`.
- **Hardware Isolation:** Requesting `SystemConfig(mode="hardware")` while `HardwareConfig.enabled` is `False` raises `RuntimeError`.
- **Inspection vs. Safety:** The inspection engine never issues motor commands; `SafetyController` can override any navigation request (`Rule-Based` or `PPO`).
- **Sensor & Assessment Boundaries:** The system does not measure methane, carbon monoxide, oxygen deficiency, or structural stability, and never certifies a mine as safe for human entry.

---

## 3. Stage 7.1 Safety Policy (Forward-Only Ultrasonic & Visual Reliability)
- **Turn Actions (`TURN_LEFT`, `TURN_RIGHT`):** Because the robot has only a single fixed forward-facing HC-SR04 sensor (`left_distance_cm = None`, `right_distance_cm = None`), `SafetyController` overrides any turn without measured clearance in that direction to `STOP` (even if forward distance `> 35 cm`). `RuleBasedNavigator` also does not use OpenCV `visual_direction_hint` to justify blind turns. Autonomous corner navigation is currently limited by the absence of side-facing sensors.
- **Forward Obstacle Thresholds:** `emergency_stop_distance_cm = 20.0` (preserved) and `obstacle_stop_distance_cm = 35.0` both override `MOVE_FORWARD` to `STOP`.
- **Invalid vs. Low-Light Camera Handling:**
  - `visual_valid = False` (invalid/unavailable camera frame) overrides **all** movement to `STOP`.
  - `visual_valid = True` and `is_low_light = True` permits `MOVE_FORWARD` only when forward ultrasonic is valid, fresh, and `>= 55.0 cm` (`caution_distance_cm`), while inspection reports `CAUTION` (`Visual: UNCERTAIN`).
  - Missing, invalid, or stale ultrasonic data or excessive timestamp skew always overrides movement to `STOP`.
