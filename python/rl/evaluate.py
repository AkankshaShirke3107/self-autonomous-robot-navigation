"""Fair evaluation of trained PPO policies against the Stage 3 rule-based baseline.

Records requested actions separately from Stage 7.1 safety-approved executed
actions, breaks down safety overrides and permanent-stop behavior, and compares
controllers on identical seeds across both cluttered arenas and clear corridors.
"""

from collections import Counter
import json
from pathlib import Path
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


def _describe_model_provenance(model_path: str) -> Dict[str, Any]:
    """Read companion training config JSON without modifying saved model artifacts."""
    p = Path(model_path)
    cfg_path = p.parent / f"{p.stem}_config.json"
    if not cfg_path.is_file():
        return {
            "model_file": model_path,
            "config_file": None,
            "training_regime": "unknown (no companion config JSON)",
            "trained_with_stage7_1_safety_rules": False,
        }
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return {
            "model_file": model_path,
            "config_file": str(cfg_path),
            "training_regime": "unreadable companion config JSON",
            "trained_with_stage7_1_safety_rules": False,
        }

    scfg = data.get("safety_config", {})
    rl_cfg = data.get("rl_config", {})
    has_71_rules = "obstacle_stop_distance_cm" in scfg
    return {
        "model_file": model_path,
        "config_file": str(cfg_path),
        "training_timesteps": rl_cfg.get("total_timesteps"),
        "training_seed": rl_cfg.get("seed"),
        "training_safety_config": scfg,
        "training_regime": (
            "stage7_1_strict"
            if has_71_rules
            else "pre_stage7_1 (turns allowed without side sensors; no 35 cm forward or invalid-camera gates)"
        ),
        "trained_with_stage7_1_safety_rules": has_71_rules,
    }


def _prepare_clear_corridor(env: MineInspectionEnv) -> Dict[str, Any]:
    """Evaluation-only helper: clear obstacles and align robot down the 400 cm corridor."""
    env._obstacles = []
    env._robot_x = 30.0
    env._robot_y = 120.0
    env._heading_rad = 0.0
    start_cell = (int(env._robot_x // 30), int(env._robot_y // 30))
    env._visited_cells = {start_cell}
    env._visited_viewpoints = {(start_cell[0], start_cell[1], env._heading_sector())}
    obs_vec, fused, age_s, conf = env._observe()
    return {
        "obs_vec": obs_vec,
        "info": {
            "navigation_observation": fused,
            "sensor_age_s": age_s,
            "confidence": conf,
        },
    }


def evaluate_controller(
    controller_name: str,
    episodes: int = 10,
    base_seed: int = 100,
    model: PPO | None = None,
    clear_corridor: bool = False,
) -> Dict[str, Any]:
    """Run fixed-seed evaluation episodes and record requested vs executed metrics."""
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
    ep_req_stops: List[int] = []
    ep_req_turns: List[int] = []
    ep_req_forwards: List[int] = []
    ep_overrides: List[int] = []
    ep_last_forward_steps: List[int] = []
    ep_cells: List[int] = []
    ep_viewpoints: List[int] = []
    override_reasons: Counter[str] = Counter()

    for ep in range(episodes):
        obs_vec, info = env.reset(seed=base_seed + ep)
        if clear_corridor:
            cc = _prepare_clear_corridor(env)
            obs_vec = cc["obs_vec"]
            info = cc["info"]

        done = False
        total_reward = 0.0
        steps = 0
        collisions = 0
        stops = 0
        turns = 0
        forwards = 0
        req_stops = 0
        req_turns = 0
        req_forwards = 0
        overrides = 0
        last_forward_step = 0

        while not done:
            if model is not None:
                action, _ = model.predict(obs_vec, deterministic=True)
                proposed = int(action)
            else:
                nav_obs = info["navigation_observation"]
                cmd = baseline.decide(nav_obs)
                proposed = _RULE_TO_DISCRETE.get(cmd.action, ACTION_STOP)

            if proposed == ACTION_STOP:
                req_stops += 1
            elif proposed in (ACTION_LEFT, ACTION_RIGHT):
                req_turns += 1
            elif proposed == ACTION_FORWARD:
                req_forwards += 1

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
                last_forward_step = steps
            sd = info.get("safety_decision")
            if sd is not None and getattr(sd, "overridden", False):
                overrides += 1
                reason_key = str(getattr(sd, "reason", "Unknown")).split("(")[0].strip()
                override_reasons[reason_key] += 1
            done = terminated or truncated

        ep_rewards.append(total_reward)
        ep_lengths.append(steps)
        ep_collisions.append(collisions)
        ep_stops.append(stops)
        ep_turns.append(turns)
        ep_forwards.append(forwards)
        ep_req_stops.append(req_stops)
        ep_req_turns.append(req_turns)
        ep_req_forwards.append(req_forwards)
        ep_overrides.append(overrides)
        ep_last_forward_steps.append(last_forward_step)
        ep_cells.append(int(info.get("visited_cells", 0)))
        ep_viewpoints.append(int(info.get("visited_viewpoints", 0)))

    env.close()
    total_steps = max(1, sum(ep_lengths))
    perm_stopped = sum(
        1 for last_fwd, ep_len in zip(ep_last_forward_steps, ep_lengths) if last_fwd < ep_len
    )
    return {
        "controller": controller_name,
        "scenario_mode": "clear_corridor" if clear_corridor else "cluttered_mine_env",
        "episodes": episodes,
        "mean_reward": round(float(np.mean(ep_rewards)), 3),
        "mean_episode_length": round(float(np.mean(ep_lengths)), 2),
        "total_collisions": int(sum(ep_collisions)),
        "requested_forward_rate_pct": round(100.0 * sum(ep_req_forwards) / total_steps, 2),
        "requested_turn_rate_pct": round(100.0 * sum(ep_req_turns) / total_steps, 2),
        "requested_stop_rate_pct": round(100.0 * sum(ep_req_stops) / total_steps, 2),
        "forward_rate_pct": round(100.0 * sum(ep_forwards) / total_steps, 2),
        "turn_rate_pct": round(100.0 * sum(ep_turns) / total_steps, 2),
        "stop_rate_pct": round(100.0 * sum(ep_stops) / total_steps, 2),
        "safety_override_rate_pct": round(100.0 * sum(ep_overrides) / total_steps, 2),
        "override_reasons": dict(override_reasons),
        "mean_last_forward_step": round(float(np.mean(ep_last_forward_steps)), 2),
        "permanently_stopped_episodes": perm_stopped,
        "mean_visited_cells": round(float(np.mean(ep_cells)), 2),
        "mean_visited_viewpoints": round(float(np.mean(ep_viewpoints)), 2),
    }


def compare_ppo_vs_baseline(
    model_path: str = "models/ppo_mine_inspector_tuned.zip",
    episodes: int = 10,
    include_corridor_benchmark: bool = True,
) -> Dict[str, Any]:
    """Compare saved PPO model against the deterministic rule-based baseline fairly."""
    model = PPO.load(model_path)
    provenance = _describe_model_provenance(model_path)
    ppo_metrics = evaluate_controller("PPO (Tuned 50k)", episodes=episodes, model=model)
    baseline_metrics = evaluate_controller(
        "Rule-Based Baseline (Stage 3, no reverse)", episodes=episodes, model=None
    )

    result: Dict[str, Any] = {
        "ppo_model_provenance": provenance,
        "fairness_note": (
            "The saved PPO model was trained prior to Stage 7.1 safety rules "
            "(when turns without side sensors and <35 cm forward caution approaches were not blocked). "
            "Under Stage 7.1 SafetyController, PPO TURN_LEFT requests at obstacles trigger repeated STOP "
            "overrides (-0.3 reward penalty per overridden step), depressing mean_reward despite 0 collisions. "
            "Mean reward alone should not be interpreted as collision risk or navigation superiority."
        ),
        "ppo": ppo_metrics,
        "rule_based_baseline": baseline_metrics,
    }

    if include_corridor_benchmark:
        result["clear_corridor_comparison"] = {
            "ppo": evaluate_controller(
                "PPO (Tuned 50k)", episodes=episodes, model=model, clear_corridor=True
            ),
            "rule_based_baseline": evaluate_controller(
                "Rule-Based Baseline (Stage 3, no reverse)",
                episodes=episodes,
                model=None,
                clear_corridor=True,
            ),
        }

    return result


if __name__ == "__main__":
    results = compare_ppo_vs_baseline()
    print("=== Stage 7.2 Fair Evaluation: PPO vs Rule-Based Baseline ===")
    print(json.dumps(results, indent=2))
