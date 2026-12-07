"""Unit tests for Stage 4 Gymnasium environment, safety layer, and PPO pipeline."""

from pathlib import Path
import tempfile
import time
import unittest
import numpy as np

from python.config.settings import RLConfig, SafetyConfig, UltrasonicConfig
from python.navigation.safety import (
    ACTION_FORWARD,
    ACTION_LEFT,
    ACTION_NAMES,
    ACTION_RIGHT,
    ACTION_STOP,
    SafetyController,
)
from python.perception.sensor_fusion import NavigationObservation
from python.rl.mine_env import INVALID_SENTINEL, MineInspectionEnv
from python.rl.train_ppo import train_ppo
from python.rl.evaluate import evaluate_controller
from stable_baselines3 import PPO


def _make_nav_obs(
    dist_cm: float | None = 100.0,
    us_valid: bool = True,
    age_s: float = 0.02,
    skew_s: float = 0.01,
    is_low_light: bool = False,
    vis_valid: bool = True,
) -> tuple[NavigationObservation, float]:
    now = time.time()
    obs = NavigationObservation(
        timestamp=now,
        arduino_timestamp=now - age_s,
        camera_timestamp=now - age_s + skew_s,
        sensor_time_skew_s=skew_s,
        is_simulated=True,
        source_label="SIMULATED",
        servo_angle_deg=90,
        ultrasonic_distance_cm=dist_cm if us_valid else None,
        ultrasonic_valid=us_valid,
        left_distance_cm=None,
        center_distance_cm=None,
        right_distance_cm=None,
        ambient_temp_c=25.0,
        object_temp_c=28.0,
        thermal_valid=True,
        visual_valid=vis_valid,
        camera_source="simulated" if vis_valid else "none",
        is_low_light=is_low_light,
        mean_brightness=20.0 if is_low_light else 110.0,
        edge_density_left=0.02,
        edge_density_center=0.03,
        edge_density_right=0.02,
        visual_direction_hint="center",
    )
    return obs, now


class TestSafetyController(unittest.TestCase):
    def test_emergency_distance_overrides_forward_to_stop(self) -> None:
        safety = SafetyController(SafetyConfig(emergency_stop_distance_cm=20.0))
        obs, now = _make_nav_obs(dist_cm=15.0, us_valid=True)
        decision = safety.filter_action(ACTION_FORWARD, obs, now_timestamp=now)
        self.assertEqual(decision.action, ACTION_STOP)
        self.assertTrue(decision.overridden)

    def test_invalid_or_stale_ultrasonic_forces_stop(self) -> None:
        safety = SafetyController(SafetyConfig(max_sensor_age_s=0.5))
        obs_invalid, now = _make_nav_obs(dist_cm=None, us_valid=False)
        d1 = safety.filter_action(ACTION_FORWARD, obs_invalid, now_timestamp=now)
        self.assertEqual(d1.action, ACTION_STOP)
        self.assertTrue(d1.overridden)

        obs_stale, now2 = _make_nav_obs(dist_cm=120.0, us_valid=True, age_s=1.2)
        d2 = safety.filter_action(ACTION_LEFT, obs_stale, now_timestamp=now2)
        self.assertEqual(d2.action, ACTION_STOP)
        self.assertTrue(d2.overridden)

    def test_estop_cannot_be_overridden_and_no_blind_reverse(self) -> None:
        safety = SafetyController()
        obs, now = _make_nav_obs(dist_cm=150.0, us_valid=True)
        safety.trigger_estop()
        d1 = safety.filter_action(ACTION_FORWARD, obs, now_timestamp=now)
        self.assertEqual(d1.action, ACTION_STOP)
        self.assertTrue(d1.overridden)

        safety.clear_estop()
        d_invalid_action = safety.filter_action(99, obs, now_timestamp=now)
        self.assertEqual(d_invalid_action.action, ACTION_STOP)
        self.assertTrue(d_invalid_action.overridden)


class TestMineInspectionEnv(unittest.TestCase):
    def test_action_and_observation_spaces(self) -> None:
        env = MineInspectionEnv(seed=42)
        self.assertEqual(env.action_space.n, 4)
        self.assertEqual(
            set(ACTION_NAMES.keys()),
            {ACTION_STOP, ACTION_FORWARD, ACTION_LEFT, ACTION_RIGHT},
        )

        obs, info = env.reset(seed=42)
        self.assertEqual(obs.shape, (13,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(env.observation_space.contains(obs))

        next_obs, reward, terminated, truncated, step_info = env.step(ACTION_FORWARD)
        self.assertTrue(env.observation_space.contains(next_obs))
        self.assertIsInstance(reward, float)
        self.assertIn("reward_breakdown", step_info)
        env.close()

    def test_invalid_sensor_encoding_uses_sentinel_not_zero_cm(self) -> None:
        env = MineInspectionEnv(seed=42)
        obs, _ = _make_nav_obs(dist_cm=None, us_valid=False, vis_valid=False)
        vec = env.encode_observation(obs, sensor_age_s=0.05)
        self.assertEqual(vec[0], INVALID_SENTINEL)  # ultrasonic_dist_norm
        self.assertEqual(vec[1], 0.0)               # ultrasonic_valid
        self.assertEqual(vec[2], INVALID_SENTINEL)  # mean_brightness_norm
        self.assertEqual(vec[4], 0.0)               # visual_valid
        env.close()

    def test_reward_design_components(self) -> None:
        env = MineInspectionEnv(seed=42)
        # Clear conditions -> stopping unnecessarily is penalized
        clear_obs, _ = _make_nav_obs(dist_cm=150.0, us_valid=True, is_low_light=False, vis_valid=True)
        r_stop, b_stop = env._compute_reward(
            obs=clear_obs,
            executed_action=ACTION_STOP,
            overridden=False,
            collided=False,
            new_cell_visited=False,
            confidence=0.95,
        )
        self.assertLess(b_stop["unnecessary_stop"], 0.0)
        self.assertLess(r_stop, 0.0)

        # Unreliable ultrasonic -> stopping is rewarded
        bad_obs, _ = _make_nav_obs(dist_cm=None, us_valid=False)
        r_safe_stop, b_safe_stop = env._compute_reward(
            obs=bad_obs,
            executed_action=ACTION_STOP,
            overridden=True,
            collided=False,
            new_cell_visited=False,
            confidence=0.3,
        )
        self.assertGreater(b_safe_stop["unreliable_handling"], 0.0)

        # Collision incurs strong penalty
        _, b_col = env._compute_reward(
            obs=clear_obs,
            executed_action=ACTION_FORWARD,
            overridden=False,
            collided=True,
            new_cell_visited=False,
            confidence=0.95,
        )
        self.assertEqual(b_col["collision"], -10.0)
        env.close()

    def test_clearance_only_for_valid_safe_forward(self) -> None:
        env = MineInspectionEnv(seed=42)
        clear_obs, _ = _make_nav_obs(dist_cm=150.0, us_valid=True, is_low_light=False, vis_valid=True)

        # Turning must NOT receive clearance reward
        _, b_turn = env._compute_reward(
            obs=clear_obs,
            executed_action=ACTION_LEFT,
            overridden=False,
            collided=False,
            new_cell_visited=False,
            confidence=0.95,
        )
        self.assertEqual(b_turn["clearance"], 0.0)

        # Forward under invalid ultrasonic must NOT receive clearance reward
        bad_obs, _ = _make_nav_obs(dist_cm=None, us_valid=False)
        _, b_bad_fwd = env._compute_reward(
            obs=bad_obs,
            executed_action=ACTION_FORWARD,
            overridden=False,
            collided=False,
            new_cell_visited=True,
            confidence=0.35,
        )
        self.assertEqual(b_bad_fwd["clearance"], 0.0)
        self.assertEqual(b_bad_fwd["exploration"], 0.0)
        self.assertLess(b_bad_fwd["unreliable_handling"], 0.0)

        # Forward in safe clear corridor gets positive clearance
        _, b_good_fwd = env._compute_reward(
            obs=clear_obs,
            executed_action=ACTION_FORWARD,
            overridden=False,
            collided=False,
            new_cell_visited=True,
            confidence=0.95,
        )
        self.assertGreater(b_good_fwd["clearance"], 0.0)
        self.assertEqual(b_good_fwd["exploration"], 0.6)
        env.close()

    def test_repeated_turning_and_oscillation_penalized(self) -> None:
        env = MineInspectionEnv(seed=42)
        clear_obs, _ = _make_nav_obs(dist_cm=150.0, us_valid=True, is_low_light=False)

        # First unseen-viewpoint turn within <=2 turns gets small exploration bonus,
        # while repeated turns in place (consecutive_turns > 2 or unseen=False) are penalized.
        r_first, b_first = env._compute_reward(
            obs=clear_obs,
            executed_action=ACTION_LEFT,
            overridden=False,
            collided=False,
            new_cell_visited=False,
            confidence=0.95,
            new_viewpoint=True,
            consecutive_turns=1,
            is_oscillating=False,
        )
        self.assertGreater(b_first["exploration"], 0.0)
        self.assertGreater(r_first, 0.0)

        spin_rewards = []
        turn_penalties = []
        for turn_idx in range(3, 11):
            r_spin, b_spin = env._compute_reward(
                obs=clear_obs,
                executed_action=ACTION_LEFT,
                overridden=False,
                collided=False,
                new_cell_visited=False,
                confidence=0.95,
                new_viewpoint=False,
                consecutive_turns=turn_idx,
                is_oscillating=False,
            )
            spin_rewards.append(r_spin)
            turn_penalties.append(b_spin["turn_penalty"])

        # Repeated turning in place must incur turn penalties and net negative reward
        self.assertLess(sum(spin_rewards), 0.0)
        self.assertLess(sum(turn_penalties), 0.0)

        # Left-right oscillation also penalized
        _, b_osc = env._compute_reward(
            obs=clear_obs,
            executed_action=ACTION_RIGHT,
            overridden=False,
            collided=False,
            new_cell_visited=False,
            confidence=0.95,
            new_viewpoint=False,
            consecutive_turns=2,
            is_oscillating=True,
        )
        self.assertLess(b_osc["turn_penalty"], 0.0)
        env.close()


class TestPPOTrainingAndEvaluationSmoke(unittest.TestCase):
    def test_short_ppo_train_save_and_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model_base = str(Path(tmpdir) / "test_ppo")
            cfg = RLConfig(
                seed=7,
                max_steps_per_episode=30,
                total_timesteps=256,
                n_steps=64,
                batch_size=32,
                model_save_path=model_base,
            )
            summary = train_ppo(rl_config=cfg, save_path=model_base)
            self.assertTrue(Path(f"{model_base}.zip").is_file())
            self.assertIn("mean_episode_reward", summary)

            loaded = PPO.load(f"{model_base}.zip")
            eval_res = evaluate_controller("PPO-test", episodes=2, base_seed=50, model=loaded)
            self.assertEqual(eval_res["episodes"], 2)


if __name__ == "__main__":
    unittest.main()
