"""Evaluate trained PPO policy against the Stage 3 rule-based baseline."""

import json
from typing import Any, Dict, List
import numpy as np
from stable_baselines3 import PPO

from python.config.settings import NavigationBaselineConfig, RLConfig, SafetyConfig
from python.navigation.rule_based import RuleBasedNavigator
from python.navigation.safety import (
    ACTION_FORWARD,
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_STOP,
)
from python.rl.mine_env import MineInspectionEnv

_RULE_TO_DISCRETE = {
    "STOP": ACTION_STOP,
    "FORWARD": ACTION_FORWARD,
    "LEFT": ACTION_LEFT,
    "RIGHT": ACTION_RIGHT,
}


def evaluate_controller(
    controller_name: str,
    episodes: int = 10,
    base_seed: int = 100,
    model: PPO | None = None,
) -> Dict[str, Any]:
    """Run fixed-seed evaluation episodes and collect safety & navigation metrics."""
    env = MineInspectionEnv(
        rl_config=RLConfig(seed=base_seed),
        safety_config=SafetyConfig(),
        seed=base_seed,
    )
    baseline = RuleBasedNavigator(
        NavigationBaselineConfig(
            stop_distance_cm=SafetyConfig().emergency_stop_distance_cm,
            caution_distance_cm=SafetyConfig().caution_distance_cm,
            allow_reverse=False,
        )
    )

    ep_rewards: List[float] = []
    ep_lengths: List[int] = []
    ep_collisions: List[int] = []
    ep_stops: List[int] = []
    ep_turns: List[int] = []
    ep_forwards: List[int] = []
    ep_overrides: List[int] = []
    ep_cells: List[int] = []
    ep_viewpoints: List[int] = []

    for ep in range(episodes):
        obs_vec, info = env.reset(seed=base_seed + ep)
        done = False
        total_reward = 0.0
        steps = 0
        collisions = 0
        stops = 0
        turns = 0
        forwards = 0
        overrides = 0

        while not done:
            if model is not None:
                action, _ = model.predict(obs_vec, deterministic=True)
                proposed = int(action)
            else:
                nav_obs = info["navigation_observation"]
                cmd = baseline.decide(nav_obs)
                proposed = _RULE_TO_DISCRETE.get(cmd.action, ACTION_STOP)

            obs_vec, reward, terminated, truncated, info = env.step(proposed)
            total_reward += float(reward)
            steps += 1
            exec_act = info.get("executed_action")
            if info.get("collided", False):
                collisions += 1
            if exec_act == ACTION_STOP:
                stops += 1
            elif exec_act in (ACTION_LEFT, ACTION_RIGHT):
                turns += 1
            elif exec_act == ACTION_FORWARD:
                forwards += 1
            sd = info.get("safety_decision")
            if sd is not None and getattr(sd, "overridden", False):
                overrides += 1
            done = terminated or truncated

        ep_rewards.append(total_reward)
        ep_lengths.append(steps)
        ep_collisions.append(collisions)
        ep_stops.append(stops)
        ep_turns.append(turns)
        ep_forwards.append(forwards)
        ep_overrides.append(overrides)
        ep_cells.append(int(info.get("visited_cells", 0)))
        ep_viewpoints.append(int(info.get("visited_viewpoints", 0)))

    env.close()
    total_steps = max(1, sum(ep_lengths))
    return {
        "controller": controller_name,
        "episodes": episodes,
        "mean_reward": round(float(np.mean(ep_rewards)), 3),
        "mean_episode_length": round(float(np.mean(ep_lengths)), 2),
        "total_collisions": int(sum(ep_collisions)),
        "forward_rate_pct": round(100.0 * sum(ep_forwards) / total_steps, 2),
        "turn_rate_pct": round(100.0 * sum(ep_turns) / total_steps, 2),
        "stop_rate_pct": round(100.0 * sum(ep_stops) / total_steps, 2),
        "safety_override_rate_pct": round(100.0 * sum(ep_overrides) / total_steps, 2),
        "mean_visited_cells": round(float(np.mean(ep_cells)), 2),
        "mean_visited_viewpoints": round(float(np.mean(ep_viewpoints)), 2),
    }


def compare_ppo_vs_baseline(
    model_path: str = "models/ppo_mine_inspector_tuned.zip",
    episodes: int = 10,
) -> Dict[str, Any]:
    """Compare saved PPO model against the deterministic rule-based baseline."""
    model = PPO.load(model_path)
    ppo_metrics = evaluate_controller("PPO (Tuned 50k)", episodes=episodes, model=model)
    baseline_metrics = evaluate_controller(
        "Rule-Based Baseline (Stage 3, no reverse)", episodes=episodes, model=None
    )
    return {"ppo": ppo_metrics, "rule_based_baseline": baseline_metrics}


if __name__ == "__main__":
    results = compare_ppo_vs_baseline()
    print("=== Stage 4 Evaluation: PPO vs Rule-Based Baseline ===")
    print(json.dumps(results, indent=2))
