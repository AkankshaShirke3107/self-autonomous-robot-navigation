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

---

## 4. Stage 7.2: Fair Evaluation, Navigation Limitations, and Safety Disclosures

### Hardware Sensing Constraint & Why Blind Turning/Reversing Are Blocked
- The robot carries **one fixed forward-facing HC-SR04 ultrasonic sensor** (`left_distance_cm = None`, `right_distance_cm = None`) and **no rear distance sensor**.
- OpenCV `visual_direction_hint` is an edge-density heuristic only, never a metric distance measurement.
- Consequently, `SafetyController` blocks **all** `TURN_LEFT`/`TURN_RIGHT` requests without genuine side-clearance measurements (`STOP`) and blocks **all** backward/reverse commands (`allow_reverse=False`).

### Requested vs. Executed Actions & Legacy PPO Override Behaviour
- Every cycle records **`requested_action`** (proposed by `RuleBasedNavigator` or `PPO`) separately from **`executed_action`** (approved or overridden by `SafetyController`).
- The saved PPO policy (`models/ppo_mine_inspector_tuned.zip`) was trained for 50,000 steps **before** Stage 7.1 rules (`models/ppo_mine_inspector_tuned_config.json` lacks `obstacle_stop_distance_cm`, blind-turn blocking, and invalid-camera gating). Under Stage 7.1 enforcement in `MineInspectionEnv`, that pre-7.1 policy continues requesting `TURN_LEFT` at obstacles (`85.67%` turn requests in cluttered runs; `75.42%` in clear-corridor runs), which `SafetyController` overrides to `STOP` (`85.75%` / `75.67%` override rate).
- Because `MineInspectionEnv` deducts `-0.3` reward per safety override, PPO records `-32.471` mean reward (`0` collisions) against the rule-based baseline (`5.437` mean reward, `0.0%` overrides, `0` collisions). Mean reward under this legacy model-policy mismatch must not be interpreted as collision danger or learning failure on clear paths.

### Navigation Performance Findings
- **Obstacle-Induced Permanent Stop:** Because forward distance drops below `55 cm` (or `< 35 cm`) after encountering random arena obstacles and no turning/reversing is safe without side/rear sensors, both controllers stop permanently for the remainder of the 120-step episode (`4.40` vs. `3.70` visited cells in cluttered `MineInspectionEnv`, `0` collisions).
- **Clear-Corridor Baseline:** In an obstacle-free `400 cm` corridor benchmark, `RuleBasedNavigator` traverses `11.00` cells before halting safely ahead of the end wall (`54.0` mean last forward step), while pre-7.1 `PPO` reaches `9.00` cells before requesting cautious `TURN_LEFT` in low-light segments (overridden to `STOP`).
- **Corner Navigation Limit:** Autonomous corner turning and obstacle circumvention are fundamentally impossible on the current hardware until validated side-facing distance sensors are added.
- **Future Retraining Proposal (Not Executed):** If Stage 7.1-aligned PPO training is approved later, the reward function (`MineInspectionEnv`) and `SafetyController` coupling should be aligned via explicit user sign-off without weakening safety rules.

### Mine Safety & Simulation Boundaries
- The current sensor suite **cannot detect methane, carbon monoxide, oxygen deficiency, toxic/explosive gases, or roof/structural instability**.
- Simulation scenarios and metrics **do not prove real-world mine safety**, and the system **never certifies an underground mine as safe for human entry**.
- `HardwareConfig.enabled` and `HardwareConfig.motors_armed` remain `False` throughout simulation evaluation.
