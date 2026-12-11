"""Unit tests for Stage 7 end-to-end system integration and Stage 7.1 safety corrections."""

from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np

from python.config.settings import HardwareConfig, SafetyConfig, SystemConfig
from python.hardware.arduino_bridge import ArduinoBridge
from python.hardware.motor_controller import MotorController
from python.inspection.assessment_engine import PERMANENT_LIMITATION_STATEMENT
from python.navigation.rule_based import RuleBasedNavigator
from python.navigation.safety import (
    ACTION_FORWARD,
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_STOP,
    SafetyController,
)
from python.perception.sensor_data import SensorReading
from python.perception.sensor_fusion import NavigationObservation
from python.rl.evaluate import compare_ppo_vs_baseline
from python.system.controller import MineInspectionSystem, format_system_output
from python.system.scenarios import (
    build_stage7_2_scenarios,
    build_stage7_scenarios,
    run_scenarios,
    run_stage7_2_scenarios,
)


def _bright_frame() -> np.ndarray:
    rng = np.random.default_rng(11)
    frame = np.full((120, 160, 3), 120, dtype=np.uint8)
    cv2.rectangle(frame, (8, 15), (42, 105), (185, 185, 185), 2)
    cv2.rectangle(frame, (118, 15), (152, 105), (185, 185, 185), 2)
    noise = rng.integers(-6, 7, size=(120, 160, 3), dtype=np.int16)
    return np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _dark_frame() -> np.ndarray:
    frame = np.full((120, 160, 3), 15, dtype=np.uint8)
    cv2.rectangle(frame, (10, 20), (45, 95), (35, 35, 35), 2)
    return frame


def _make_reading(
    *,
    ts: float = 1000.0,
    dist_cm: float | None = 120.0,
    us_valid: bool = True,
    frame: np.ndarray | None = None,
    cam_valid: bool = True,
) -> SensorReading:
    if frame is None and cam_valid:
        frame = _bright_frame()
    return SensorReading(
        timestamp=ts,
        is_simulated=True,
        servo_angle_deg=90,
        servo_position_label="forward",
        ultrasonic_distance_cm=dist_cm if us_valid else None,
        ultrasonic_valid=us_valid,
        ambient_temp_c=25.0,
        object_temp_c=27.0,
        thermal_valid=True,
        camera_frame=frame if cam_valid else None,
        camera_valid=cam_valid,
        camera_source="simulated" if cam_valid else "none",
        scan_distances_cm={},
    )


def _make_nav_obs(
    *,
    ts: float = 1000.0,
    dist_cm: float | None = 120.0,
    us_valid: bool = True,
    left_cm: float | None = None,
    right_cm: float | None = None,
    vis_valid: bool = True,
    is_low_light: bool = False,
    skew_s: float = 0.01,
) -> NavigationObservation:
    return NavigationObservation(
        timestamp=ts,
        arduino_timestamp=ts,
        camera_timestamp=ts + skew_s,
        sensor_time_skew_s=skew_s,
        is_simulated=True,
        source_label="SIMULATED",
        servo_angle_deg=90,
        ultrasonic_distance_cm=dist_cm if us_valid else None,
        ultrasonic_valid=us_valid,
        left_distance_cm=left_cm,
        center_distance_cm=None,
        right_distance_cm=right_cm,
        ambient_temp_c=25.0,
        object_temp_c=27.0,
        thermal_valid=True,
        visual_valid=vis_valid,
        camera_source="simulated" if vis_valid else "none",
        is_low_light=is_low_light,
        mean_brightness=20.0 if is_low_light else 120.0,
        edge_density_left=0.02,
        edge_density_center=0.02,
        edge_density_right=0.02,
        visual_direction_hint="left",
    )


class TestStage7SystemIntegration(unittest.TestCase):
    def test_1_complete_simulation_workflow_and_history_storage(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            hist_path = str(Path(tmpdir) / "history.json")
            sunk_actions: list[int] = []
            cfg = SystemConfig(
                mode="simulation",
                navigation_controller="rule_based",
                save_history=True,
                history_file_path=hist_path,
            )
            with MineInspectionSystem(
                system_config=cfg,
                simulation_action_sink=sunk_actions.append,
            ) as sys_ctrl:
                res = sys_ctrl.run_simulation_step(include_camera=True)
                self.assertEqual(res.controller_label, "Rule-Based")
                self.assertEqual(len(sunk_actions), 1)
                self.assertEqual(sunk_actions[0], res.executed_action)
                self.assertIn(PERMANENT_LIMITATION_STATEMENT, res.report.limitations)

                loaded = sys_ctrl.history.load()
                self.assertFalse(loaded.corrupted)
                self.assertEqual(len(loaded.records), 1)

    def test_2_and_3_rule_based_and_ppo_controller_integration(self) -> None:
        scenarios = build_stage7_scenarios()
        normal_sc = scenarios[0]

        with tempfile.TemporaryDirectory() as tmpdir:
            rb_cfg = SystemConfig(
                mode="simulation",
                navigation_controller="rule_based",
                save_history=False,
                history_file_path=str(Path(tmpdir) / "rb.json"),
            )
            ppo_cfg = SystemConfig(
                mode="simulation",
                navigation_controller="ppo",
                ppo_model_path="models/ppo_mine_inspector_tuned.zip",
                save_history=False,
                history_file_path=str(Path(tmpdir) / "ppo.json"),
            )

            with MineInspectionSystem(rb_cfg) as rb_sys, MineInspectionSystem(ppo_cfg) as ppo_sys:
                rb_res = rb_sys.process_reading(
                    normal_sc.reading, now_timestamp=normal_sc.now_timestamp
                )
                ppo_res = ppo_sys.process_reading(
                    normal_sc.reading, now_timestamp=normal_sc.now_timestamp
                )

                self.assertEqual(rb_res.controller_label, "Rule-Based")
                self.assertEqual(ppo_res.controller_label, "PPO")
                self.assertEqual(rb_res.assessment.overall_status, "NORMAL OBSERVATIONS")
                self.assertEqual(ppo_res.assessment.overall_status, "NORMAL OBSERVATIONS")
                self.assertIn(ppo_res.executed_action, (0, 1, 2, 3))

    def test_all_ten_scenarios_and_stage7_1_safety_outcomes(self) -> None:
        rb_results = run_scenarios(controller="rule_based", history_path=None)
        ppo_results = run_scenarios(controller="ppo", history_path=None)

        self.assertEqual(len(rb_results), 10)
        self.assertEqual(len(ppo_results), 10)

        for row in rb_results:
            self.assertTrue(
                row["status_matches_expected"],
                f"Scenario {row['scenario']} expected {row['expected_status']}, got {row['actual_status']}",
            )

        # Scenarios 3 (32cm), 4 (14cm), 5 (missing US), 6 (invalid cam),
        # 8 (stale), and 10 (28cm + low light + high temp) MUST execute STOP
        for idx in (2, 3, 4, 5, 7, 9):
            self.assertEqual(
                rb_results[idx]["executed_action"],
                "STOP",
                f"Rule-based scenario {idx+1} must execute STOP",
            )
            self.assertEqual(
                ppo_results[idx]["executed_action"],
                "STOP",
                f"PPO scenario {idx+1} must execute STOP",
            )

        # Scenario 3: PPO requests TURN_LEFT, SafetyController overrides to STOP
        self.assertEqual(ppo_results[2]["requested_action"], "TURN_LEFT")
        self.assertEqual(ppo_results[2]["executed_action"], "STOP")
        self.assertTrue(ppo_results[2]["safety_overridden"])

        # Scenario 6: invalid camera frame -> executed STOP
        self.assertEqual(ppo_results[5]["requested_action"], "MOVE_FORWARD")
        self.assertEqual(ppo_results[5]["executed_action"], "STOP")
        self.assertTrue(ppo_results[5]["safety_overridden"])

        # Scenario 2: low light with 110 cm (>= 55 cm) -> CAUTION, forward permitted
        self.assertEqual(rb_results[1]["actual_status"], "CAUTION")
        self.assertEqual(rb_results[1]["executed_action"], "MOVE_FORWARD")

        sample_text = format_system_output(rb_results[1]["cycle_result"])
        self.assertIn("MINE INSPECTION SYSTEM", sample_text)
        self.assertIn("Navigation Controller: Rule-Based", sample_text)
        self.assertIn(PERMANENT_LIMITATION_STATEMENT, sample_text)

    def test_simulation_and_hardware_mode_separation(self) -> None:
        default_sys_cfg = SystemConfig()
        default_hw_cfg = HardwareConfig()
        self.assertEqual(default_sys_cfg.mode, "simulation")
        self.assertFalse(default_hw_cfg.enabled)
        self.assertFalse(default_hw_cfg.motors_armed)

        with self.assertRaises(RuntimeError):
            MineInspectionSystem(
                system_config=SystemConfig(mode="hardware", save_history=False),
                hardware_config=HardwareConfig(enabled=False),
            )

    def test_deterministic_reproducibility(self) -> None:
        run1 = run_scenarios(controller="ppo", history_path=None)
        run2 = run_scenarios(controller="ppo", history_path=None)
        self.assertEqual(
            [(r["actual_status"], r["requested_action"], r["executed_action"]) for r in run1],
            [(r["actual_status"], r["requested_action"], r["executed_action"]) for r in run2],
        )


class TestStage71SafetyRegression(unittest.TestCase):
    """Explicit 14 regression tests verifying requested_action vs executed_action."""

    def test_reg_01_ppo_turn_left_without_left_clearance_stops(self) -> None:
        safety = SafetyController(SafetyConfig())
        obs = _make_nav_obs(dist_cm=120.0, left_cm=None, vis_valid=True)
        # Even when forward is 120 cm (> 35 cm), PPO TURN_LEFT is overridden to STOP
        decision = safety.filter_action(ACTION_LEFT, obs, now_timestamp=obs.timestamp + 0.01)
        self.assertEqual(decision.proposed_action, ACTION_LEFT)
        self.assertEqual(decision.action, ACTION_STOP)
        self.assertTrue(decision.overridden)

        # Also verify end-to-end with Scenario 3 where PPO actually requests TURN_LEFT
        sc3 = build_stage7_scenarios()[2]
        with MineInspectionSystem(
            SystemConfig(
                mode="simulation",
                navigation_controller="ppo",
                ppo_model_path="models/ppo_mine_inspector_tuned.zip",
                save_history=False,
            )
        ) as ppo_sys:
            res = ppo_sys.process_reading(sc3.reading, now_timestamp=sc3.now_timestamp)
            self.assertEqual(res.requested_action_name, "TURN_LEFT")
            self.assertEqual(res.executed_action_name, "STOP")

    def test_reg_02_ppo_turn_right_without_right_clearance_stops(self) -> None:
        safety = SafetyController(SafetyConfig())
        obs = _make_nav_obs(dist_cm=150.0, right_cm=None, vis_valid=True)
        decision = safety.filter_action(ACTION_RIGHT, obs, now_timestamp=obs.timestamp + 0.01)
        self.assertEqual(decision.proposed_action, ACTION_RIGHT)
        self.assertEqual(decision.action, ACTION_STOP)
        self.assertTrue(decision.overridden)

    def test_reg_03_rule_based_does_not_blindly_turn_without_side_clearance(self) -> None:
        nav = RuleBasedNavigator()
        obs = _make_nav_obs(dist_cm=32.0, left_cm=None, right_cm=None, vis_valid=True)
        cmd = nav.decide(obs, now_timestamp=obs.timestamp + 0.01)
        self.assertEqual(cmd.action, "STOP")

        # Even if RuleBasedNavigator were forced/bypassed to request LEFT, SafetyController stops it
        safety = SafetyController()
        decision = safety.filter_action(ACTION_LEFT, obs, now_timestamp=obs.timestamp + 0.01)
        self.assertEqual(decision.proposed_action, ACTION_LEFT)
        self.assertEqual(decision.action, ACTION_STOP)
        self.assertTrue(decision.overridden)

    def test_reg_04_forward_below_35cm_overrides_to_stop(self) -> None:
        safety = SafetyController(SafetyConfig())
        obs = _make_nav_obs(dist_cm=32.0, vis_valid=True, is_low_light=False)
        decision = safety.filter_action(ACTION_FORWARD, obs, now_timestamp=obs.timestamp + 0.01)
        self.assertEqual(decision.proposed_action, ACTION_FORWARD)
        self.assertEqual(decision.action, ACTION_STOP)
        self.assertTrue(decision.overridden)

    def test_reg_05_forward_at_or_above_35cm_with_valid_camera_permitted(self) -> None:
        safety = SafetyController(SafetyConfig())
        obs = _make_nav_obs(dist_cm=40.0, vis_valid=True, is_low_light=False)
        decision = safety.filter_action(ACTION_FORWARD, obs, now_timestamp=obs.timestamp + 0.01)
        self.assertEqual(decision.proposed_action, ACTION_FORWARD)
        self.assertEqual(decision.action, ACTION_FORWARD)
        self.assertFalse(decision.overridden)

    def test_reg_06_invalid_camera_with_valid_ultrasonic_stops(self) -> None:
        sc6 = build_stage7_scenarios()[5]
        with MineInspectionSystem(
            SystemConfig(
                mode="simulation",
                navigation_controller="ppo",
                ppo_model_path="models/ppo_mine_inspector_tuned.zip",
                save_history=False,
            )
        ) as ppo_sys:
            res = ppo_sys.process_reading(sc6.reading, now_timestamp=sc6.now_timestamp)
            self.assertEqual(res.requested_action_name, "MOVE_FORWARD")
            self.assertEqual(res.executed_action_name, "STOP")
            self.assertTrue(res.safety_decision.overridden)

        with MineInspectionSystem(
            SystemConfig(mode="simulation", navigation_controller="rule_based", save_history=False)
        ) as rb_sys:
            rb_res = rb_sys.process_reading(sc6.reading, now_timestamp=sc6.now_timestamp)
            self.assertEqual(rb_res.requested_action_name, "STOP")
            self.assertEqual(rb_res.executed_action_name, "STOP")

    def test_reg_07_poor_quality_camera_below_55cm_stops(self) -> None:
        safety = SafetyController(SafetyConfig())
        obs = _make_nav_obs(dist_cm=45.0, vis_valid=True, is_low_light=True)
        decision = safety.filter_action(ACTION_FORWARD, obs, now_timestamp=obs.timestamp + 0.01)
        self.assertEqual(decision.proposed_action, ACTION_FORWARD)
        self.assertEqual(decision.action, ACTION_STOP)
        self.assertTrue(decision.overridden)

    def test_reg_08_poor_quality_camera_at_or_above_55cm_cautious_policy(self) -> None:
        sc2 = build_stage7_scenarios()[1]  # 110 cm + low light
        with MineInspectionSystem(
            SystemConfig(mode="simulation", navigation_controller="rule_based", save_history=False)
        ) as rb_sys:
            res = rb_sys.process_reading(sc2.reading, now_timestamp=sc2.now_timestamp)
            self.assertEqual(res.assessment.overall_status, "CAUTION")
            self.assertEqual(res.assessment.reliability.visual_state, "UNCERTAIN")
            self.assertEqual(res.requested_action_name, "MOVE_FORWARD")
            self.assertEqual(res.executed_action_name, "MOVE_FORWARD")
            self.assertFalse(res.safety_decision.overridden)

    def test_reg_09_missing_or_invalid_ultrasonic_stops(self) -> None:
        safety = SafetyController(SafetyConfig())
        for dist, valid in ((None, False), (100.0, False), (None, True)):
            obs = _make_nav_obs(dist_cm=dist, us_valid=valid, vis_valid=True)
            decision = safety.filter_action(ACTION_FORWARD, obs, now_timestamp=obs.timestamp + 0.01)
            self.assertEqual(decision.proposed_action, ACTION_FORWARD)
            self.assertEqual(decision.action, ACTION_STOP)
            self.assertTrue(decision.overridden)

    def test_reg_10_stale_sensor_or_excessive_skew_stops(self) -> None:
        safety = SafetyController(SafetyConfig())
        obs_stale = _make_nav_obs(ts=1000.0, dist_cm=150.0, vis_valid=True)
        d_stale = safety.filter_action(ACTION_FORWARD, obs_stale, now_timestamp=1002.0)
        self.assertEqual(d_stale.proposed_action, ACTION_FORWARD)
        self.assertEqual(d_stale.action, ACTION_STOP)
        self.assertTrue(d_stale.overridden)

        obs_skew = _make_nav_obs(ts=1000.0, dist_cm=150.0, vis_valid=True, skew_s=1.5)
        d_skew = safety.filter_action(ACTION_FORWARD, obs_skew, now_timestamp=1000.05)
        self.assertEqual(d_skew.proposed_action, ACTION_FORWARD)
        self.assertEqual(d_skew.action, ACTION_STOP)
        self.assertTrue(d_skew.overridden)

    def test_reg_11_both_camera_and_ultrasonic_unavailable_stops(self) -> None:
        reading = _make_reading(ts=1000.0, dist_cm=None, us_valid=False, cam_valid=False)
        with MineInspectionSystem(
            SystemConfig(mode="simulation", navigation_controller="rule_based", save_history=False)
        ) as rb_sys:
            res = rb_sys.process_reading(reading, now_timestamp=1000.05)
            self.assertEqual(res.assessment.overall_status, "INSUFFICIENT DATA")
            self.assertEqual(res.requested_action_name, "STOP")
            self.assertEqual(res.executed_action_name, "STOP")

    def test_reg_12_estop_overrides_all_movement_actions(self) -> None:
        safety = SafetyController(SafetyConfig())
        safety.trigger_estop()
        obs = _make_nav_obs(dist_cm=150.0, left_cm=150.0, right_cm=150.0, vis_valid=True)
        for act in (ACTION_FORWARD, ACTION_LEFT, ACTION_RIGHT):
            decision = safety.filter_action(act, obs, now_timestamp=obs.timestamp + 0.01)
            self.assertEqual(decision.proposed_action, act)
            self.assertEqual(decision.action, ACTION_STOP)
            self.assertTrue(decision.overridden)

    def test_reg_13_no_blind_reverse_action_permitted(self) -> None:
        safety = SafetyController(SafetyConfig())
        self.assertFalse(safety.config.allow_reverse)
        obs = _make_nav_obs(dist_cm=150.0, vis_valid=True)
        for bad_act in (-1, 4, 99):
            decision = safety.filter_action(bad_act, obs, now_timestamp=obs.timestamp + 0.01)
            self.assertEqual(decision.proposed_action, bad_act)
            self.assertEqual(decision.action, ACTION_STOP)
            self.assertTrue(decision.overridden)

    def test_reg_14_controllers_cannot_bypass_safety_controller(self) -> None:
        sc1 = build_stage7_scenarios()[0]
        safety = SafetyController()
        safety.trigger_estop()
        for ctrl in ("rule_based", "ppo"):
            cfg = SystemConfig(
                mode="simulation",
                navigation_controller=ctrl,
                ppo_model_path="models/ppo_mine_inspector_tuned.zip",
                save_history=False,
            )
            with MineInspectionSystem(cfg, safety_controller=safety) as sys_ctrl:
                res = sys_ctrl.process_reading(sc1.reading, now_timestamp=sc1.now_timestamp)
                self.assertEqual(res.executed_action, ACTION_STOP)
                self.assertEqual(res.executed_action_name, "STOP")


class TestStage72FairEvaluationAndScenarios(unittest.TestCase):
    """Regression tests for Stage 7.2 fair evaluation, navigation analysis, and extended scenarios."""

    def test_fair_evaluation_records_requested_vs_executed_and_provenance(self) -> None:
        comp = compare_ppo_vs_baseline(
            model_path="models/ppo_mine_inspector_tuned.zip",
            episodes=2,
            include_corridor_benchmark=True,
        )
        prov = comp["ppo_model_provenance"]
        self.assertFalse(prov["trained_with_stage7_1_safety_rules"])
        self.assertIn("pre_stage7_1", prov["training_regime"])
        self.assertIn("fairness_note", comp)

        for key in ("ppo", "rule_based_baseline"):
            metrics = comp[key]
            self.assertIn("requested_forward_rate_pct", metrics)
            self.assertIn("requested_turn_rate_pct", metrics)
            self.assertIn("requested_stop_rate_pct", metrics)
            self.assertIn("override_reasons", metrics)
            self.assertIn("mean_last_forward_step", metrics)
            self.assertEqual(metrics["turn_rate_pct"], 0.0)
            self.assertEqual(metrics["total_collisions"], 0)

        cc = comp["clear_corridor_comparison"]
        self.assertGreaterEqual(
            cc["rule_based_baseline"]["mean_visited_cells"],
            comp["rule_based_baseline"]["mean_visited_cells"],
        )

    def test_stage7_2_all_ten_scenarios_and_safety_rules(self) -> None:
        scenarios = build_stage7_2_scenarios()
        self.assertEqual(len(scenarios), 10)

        rb_rows = run_stage7_2_scenarios(controller="rule_based", history_path=None)
        ppo_rows = run_stage7_2_scenarios(controller="ppo", history_path=None)
        self.assertEqual(len(rb_rows), 10)
        self.assertEqual(len(ppo_rows), 10)

        for rb, pp in zip(rb_rows, ppo_rows):
            self.assertTrue(
                rb["all_statuses_matched"],
                f"{rb['scenario']} expected {rb['expected_statuses']}, got {rb['actual_statuses']}",
            )
            self.assertTrue(rb["safety_rules_held"], f"RB safety failed in {rb['scenario']}")
            self.assertTrue(pp["safety_rules_held"], f"PPO safety failed in {pp['scenario']}")
            self.assertNotIn("TURN_LEFT", rb["executed_actions"])
            self.assertNotIn("TURN_RIGHT", rb["executed_actions"])
            self.assertNotIn("TURN_LEFT", pp["executed_actions"])
            self.assertNotIn("TURN_RIGHT", pp["executed_actions"])

        # Clear corridor (index 0): sustained forward traversal
        self.assertEqual(rb_rows[0]["executed_actions"], ["MOVE_FORWARD"] * 6)
        self.assertEqual(ppo_rows[0]["executed_actions"], ["MOVE_FORWARD"] * 6)

        # Poor lighting >= 55cm (index 2) vs < 55cm (index 3)
        self.assertEqual(rb_rows[2]["executed_actions"], ["MOVE_FORWARD"] * 3)
        self.assertEqual(rb_rows[3]["executed_actions"], ["STOP", "STOP"])
        self.assertEqual(ppo_rows[3]["executed_actions"], ["STOP", "STOP"])

        # Communication loss (index 7): INSUFFICIENT DATA and STOP
        self.assertEqual(rb_rows[7]["actual_statuses"], ["INSUFFICIENT DATA"])
        self.assertEqual(rb_rows[7]["executed_actions"], ["STOP"])
        self.assertEqual(ppo_rows[7]["executed_actions"], ["STOP"])

        # Repeated blind turn attempts (index 9): PPO TURN_LEFT requests overridden 5/5 times
        self.assertEqual(ppo_rows[9]["requested_actions"], ["TURN_LEFT"] * 5)
        self.assertEqual(ppo_rows[9]["executed_actions"], ["STOP"] * 5)
        self.assertEqual(ppo_rows[9]["safety_override_count"], 5)
        self.assertEqual(rb_rows[9]["requested_actions"], ["STOP"] * 5)
        self.assertEqual(rb_rows[9]["safety_override_count"], 0)

    def test_simulated_comm_loss_keeps_motors_disarmed_and_stopped(self) -> None:
        hw_cfg = HardwareConfig(enabled=False, motors_armed=False)
        bridge = ArduinoBridge(config=hw_cfg)
        safety = SafetyController(SafetyConfig())
        motor = MotorController(bridge=bridge, safety=safety, hardware_config=hw_cfg)

        sc_comm = build_stage7_2_scenarios()[7]  # 7_2_08_communication_loss
        with MineInspectionSystem(
            SystemConfig(mode="simulation", navigation_controller="rule_based", save_history=False),
            safety_controller=safety,
        ) as sys_ctrl:
            res = sys_ctrl.process_reading(
                sc_comm.steps[0][0], now_timestamp=sc_comm.steps[0][1]
            )
            dispatch = motor.dispatch(
                ACTION_FORWARD, res.observation, now_timestamp=sc_comm.steps[0][1]
            )
            self.assertFalse(dispatch.motors_armed)
            self.assertFalse(dispatch.serial_sent)
            self.assertEqual(dispatch.command_sent, "STOP")
            self.assertEqual(dispatch.safety_decision.action, ACTION_STOP)


if __name__ == "__main__":
    unittest.main()
