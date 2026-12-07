"""PPO training script for Stage 4 underground mine inspection."""

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from python.config.settings import RLConfig, SafetyConfig
from python.navigation.safety import ACTION_STOP
from python.rl.mine_env import MineInspectionEnv


class InspectionMetricsCallback(BaseCallback):
    """Records per-episode rewards, collisions, stop counts, and safety overrides."""

    def __init__(self) -> None:
        super().__init__()
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.episode_collisions: List[int] = []
        self.episode_stops: List[int] = []
        self.episode_overrides: List[int] = []

        self._cur_reward = 0.0
        self._cur_len = 0
        self._cur_collisions = 0
        self._cur_stops = 0
        self._cur_overrides = 0

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards", [])
        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])

        if len(rewards) > 0:
            self._cur_reward += float(rewards[0])
            self._cur_len += 1
            info = infos[0] if len(infos) > 0 else {}
            if info.get("collided", False):
                self._cur_collisions += 1
            if info.get("executed_action") == ACTION_STOP:
                self._cur_stops += 1
            sd = info.get("safety_decision")
            if sd is not None and getattr(sd, "overridden", False):
                self._cur_overrides += 1

            if len(dones) > 0 and bool(dones[0]):
                self.episode_rewards.append(round(self._cur_reward, 3))
                self.episode_lengths.append(self._cur_len)
                self.episode_collisions.append(self._cur_collisions)
                self.episode_stops.append(self._cur_stops)
                self.episode_overrides.append(self._cur_overrides)
                self._cur_reward = 0.0
                self._cur_len = 0
                self._cur_collisions = 0
                self._cur_stops = 0
                self._cur_overrides = 0
        return True


def train_ppo(
    rl_config: Optional[RLConfig] = None,
    safety_config: Optional[SafetyConfig] = None,
    save_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Train a PPO policy in MineInspectionEnv and save model + config."""
    cfg = rl_config or RLConfig()
    scfg = safety_config or SafetyConfig()
    target_path = Path(save_path or cfg.model_save_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    env = Monitor(MineInspectionEnv(rl_config=cfg, safety_config=scfg, seed=cfg.seed))
    callback = InspectionMetricsCallback()

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=cfg.learning_rate,
        n_steps=cfg.n_steps,
        batch_size=cfg.batch_size,
        gamma=cfg.gamma,
        seed=cfg.seed,
        verbose=0,
    )
    model.learn(total_timesteps=cfg.total_timesteps, callback=callback)
    model.save(str(target_path))
    env.close()

    summary: Dict[str, Any] = {
        "rl_config": asdict(cfg),
        "safety_config": asdict(scfg),
        "episodes_completed": len(callback.episode_rewards),
        "mean_episode_reward": (
            round(float(np.mean(callback.episode_rewards)), 3)
            if callback.episode_rewards
            else 0.0
        ),
        "last_10_mean_reward": (
            round(float(np.mean(callback.episode_rewards[-10:])), 3)
            if callback.episode_rewards
            else 0.0
        ),
        "total_collisions": int(sum(callback.episode_collisions)),
        "total_stops": int(sum(callback.episode_stops)),
        "total_safety_overrides": int(sum(callback.episode_overrides)),
        "model_file": f"{target_path}.zip",
    }

    config_path = target_path.parent / f"{target_path.name}_config.json"
    config_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = train_ppo()
    print("=== Stage 4: PPO Training Summary ===")
    print(json.dumps(result, indent=2))
