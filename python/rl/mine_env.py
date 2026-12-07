"""Gymnasium environment for underground mine inspection using fixed forward ultrasonic + OpenCV + thermal."""

import math
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from python.config.settings import (
    RLConfig,
    SafetyConfig,
    ThermalConfig,
    UltrasonicConfig,
    VisionConfig,
)
from python.navigation.safety import (
    ACTION_FORWARD,
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_STOP,
    SafetyController,
)
from python.perception.sensor_data import SensorReading
from python.perception.sensor_fusion import NavigationObservation, SensorFusion
from python.perception.vision import VisualPerception
from python.simulation.thermal_sim import ThermalSimulator
from python.simulation.ultrasonic_sim import UltrasonicSimulator

INVALID_SENTINEL = -1.0


class MineInspectionEnv(gym.Env):
    """2D underground corridor inspection environment for PPO training.

    Simulates:
    - Fixed forward-facing ultrasonic distance (no rotating servo, no rear sensor)
    - Low-light camera frames processed by Stage 3 VisualPerception
    - GY-906 ambient & object temperatures (with simulated warm spots)
    - Sensor dropouts, noise, and freshness/confidence indicators
    - Independent SafetyController overriding unsafe actions
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        rl_config: Optional[RLConfig] = None,
        safety_config: Optional[SafetyConfig] = None,
        ultrasonic_config: Optional[UltrasonicConfig] = None,
        thermal_config: Optional[ThermalConfig] = None,
        vision_config: Optional[VisionConfig] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.rl_config = rl_config or RLConfig()
        self.safety_config = safety_config or SafetyConfig()
        self.ultrasonic_config = ultrasonic_config or UltrasonicConfig(
            noise_std_cm=2.0, missing_prob=0.06, out_of_range_prob=0.02
        )
        self.thermal_config = thermal_config or ThermalConfig()
        self.vision_config = vision_config or VisionConfig()

        # 4 discrete actions: 0=STOP, 1=MOVE_FORWARD, 2=TURN_LEFT, 3=TURN_RIGHT
        self.action_space = spaces.Discrete(4)

        # 13-dim normalized observation vector; invalid values use -1.0 sentinel
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(13,), dtype=np.float32
        )

        self._seed = seed if seed is not None else self.rl_config.seed
        self._rng = np.random.default_rng(self._seed)

        self.ultrasonic_sim = UltrasonicSimulator(
            config=self.ultrasonic_config, seed=self._seed
        )
        self.thermal_sim = ThermalSimulator(config=self.thermal_config, seed=self._seed)
        self.vision = VisualPerception(config=self.vision_config)
        self.fusion = SensorFusion()
        self.safety = SafetyController(config=self.safety_config)

        # Corridor dimensions in cm (400 cm x 240 cm)
        self.arena_width_cm = 400.0
        self.arena_height_cm = 240.0
        self.robot_radius_cm = 12.0
        self.forward_step_cm = 14.0
        self.turn_step_rad = math.radians(20.0)

        self._obstacles: List[Tuple[float, float, float]] = []  # (x, y, radius)
        self._robot_x = 40.0
        self._robot_y = 120.0
        self._heading_rad = 0.0
        self._step_count = 0
        self._visited_cells: set[Tuple[int, int]] = set()
        self._visited_viewpoints: set[Tuple[int, int, int]] = set()
        self._consecutive_turns: int = 0
        self._last_turn_action: Optional[int] = None
        self._last_obs: Optional[NavigationObservation] = None
        self._last_sensor_age_s: float = 0.0
        self._last_confidence: float = 1.0

    def _generate_obstacles(self) -> None:
        self._obstacles = []
        num_obs = int(self._rng.integers(3, 6))
        for _ in range(num_obs):
            ox = float(self._rng.uniform(95.0, 340.0))
            oy = float(self._rng.uniform(40.0, 200.0))
            orad = float(self._rng.uniform(14.0, 24.0))
            self._obstacles.append((ox, oy, orad))

    def _raycast_forward_cm(self, max_cm: float = 400.0) -> float:
        """Compute true forward distance to nearest wall or circular obstacle."""
        dx = math.cos(self._heading_rad)
        dy = math.sin(self._heading_rad)
        step = 2.0
        dist = 0.0
        while dist < max_cm:
            dist += step
            px = self._robot_x + dx * dist
            py = self._robot_y + dy * dist
            if (
                px <= self.robot_radius_cm
                or px >= self.arena_width_cm - self.robot_radius_cm
                or py <= self.robot_radius_cm
                or py >= self.arena_height_cm - self.robot_radius_cm
            ):
                return dist
            for ox, oy, orad in self._obstacles:
                if math.hypot(px - ox, py - oy) <= (orad + self.robot_radius_cm):
                    return dist
        return max_cm

    def _check_collision(self) -> bool:
        if (
            self._robot_x <= self.robot_radius_cm
            or self._robot_x >= self.arena_width_cm - self.robot_radius_cm
            or self._robot_y <= self.robot_radius_cm
            or self._robot_y >= self.arena_height_cm - self.robot_radius_cm
        ):
            return True
        for ox, oy, orad in self._obstacles:
            if math.hypot(self._robot_x - ox, self._robot_y - oy) <= (
                orad + self.robot_radius_cm
            ):
                return True
        return False

    def _render_synthetic_camera(
        self, true_front_cm: float, is_dark_zone: bool
    ) -> Optional[np.ndarray]:
        """Generate a compact BGR frame reflecting visibility and obstacle proximity."""
        if self._rng.random() < 0.02:  # Occasional dropped camera frame
            return None
        base_val = 22 if is_dark_zone else 110
        frame = np.full((120, 160, 3), base_val, dtype=np.uint8)
        if true_front_cm < 140.0:
            box_size = int(np.clip(140.0 - true_front_cm, 16, 70))
            x1 = max(10, 80 - box_size // 2)
            y1 = max(10, 60 - box_size // 2)
            cv2.rectangle(
                frame,
                (x1, y1),
                (x1 + box_size, y1 + box_size),
                (base_val + 45, base_val + 45, base_val + 55),
                2,
            )
        return frame

    def _compute_confidence(
        self, obs: NavigationObservation, sensor_age_s: float
    ) -> float:
        score = 0.0
        if obs.ultrasonic_valid:
            score += 0.50
        if obs.visual_valid:
            score += 0.25 if not obs.is_low_light else 0.12
        if obs.thermal_valid:
            score += 0.10
        freshness = max(0.0, 1.0 - sensor_age_s / self.safety_config.max_sensor_age_s)
        score += 0.15 * freshness
        return float(np.clip(score, 0.0, 1.0))

    def _observe(self) -> Tuple[np.ndarray, NavigationObservation, float, float]:
        """Sample simulated sensors, fuse them, and return normalized RL observation."""
        now_ts = time.time()
        true_front_cm = self._raycast_forward_cm()
        self.ultrasonic_sim.set_true_distance(90, true_front_cm)
        dist_cm, us_valid = self.ultrasonic_sim.read_distance(90)

        # Simulate occasional thermal hotspot near obstacles
        heat_delta = 18.0 if true_front_cm < 45.0 else 0.0
        self.thermal_sim.set_heat_source(heat_delta)
        amb_c, obj_c, th_valid = self.thermal_sim.read_temperatures()

        is_dark_zone = self._robot_x > 160.0 or bool(self._rng.random() < 0.35)
        frame = self._render_synthetic_camera(true_front_cm, is_dark_zone)
        vis_features = self.vision.extract_features(
            frame, source="simulated" if frame is not None else "none", timestamp=now_ts
        )

        # Simulate minor sensor latency/staleness occasionally
        sensor_age_s = float(self._rng.uniform(0.01, 0.08))
        if self._rng.random() < 0.02:
            sensor_age_s = 1.25  # Stale spike

        reading = SensorReading(
            timestamp=now_ts - sensor_age_s,
            is_simulated=True,
            servo_angle_deg=90,
            servo_position_label="forward",
            ultrasonic_distance_cm=dist_cm,
            ultrasonic_valid=us_valid,
            ambient_temp_c=amb_c,
            object_temp_c=obj_c,
            thermal_valid=th_valid,
            camera_frame=frame,
            camera_valid=frame is not None,
            camera_source="simulated" if frame is not None else "none",
            scan_distances_cm={},
        )
        fused = self.fusion.fuse(reading, vis_features, now_timestamp=now_ts)
        confidence = self._compute_confidence(fused, sensor_age_s)
        vec = self.encode_observation(fused, sensor_age_s, confidence)
        self._last_obs = fused
        self._last_sensor_age_s = sensor_age_s
        self._last_confidence = confidence
        return vec, fused, sensor_age_s, confidence

    def encode_observation(
        self,
        obs: NavigationObservation,
        sensor_age_s: float = 0.0,
        confidence: Optional[float] = None,
    ) -> np.ndarray:
        """Convert NavigationObservation into a 13-element float32 vector safely."""
        if confidence is None:
            confidence = self._compute_confidence(obs, sensor_age_s)

        us_norm = (
            float(np.clip(obs.ultrasonic_distance_cm / 400.0, 0.0, 1.0))
            if obs.ultrasonic_valid and obs.ultrasonic_distance_cm is not None
            else INVALID_SENTINEL
        )
        us_valid_f = 1.0 if obs.ultrasonic_valid else 0.0

        if obs.visual_valid:
            bright_norm = float(np.clip(obs.mean_brightness / 255.0, 0.0, 1.0))
            low_light_f = 1.0 if obs.is_low_light else 0.0
            vis_valid_f = 1.0
            e_l = float(np.clip(obs.edge_density_left, 0.0, 1.0))
            e_c = float(np.clip(obs.edge_density_center, 0.0, 1.0))
            e_r = float(np.clip(obs.edge_density_right, 0.0, 1.0))
        else:
            bright_norm = INVALID_SENTINEL
            low_light_f = 1.0
            vis_valid_f = 0.0
            e_l = INVALID_SENTINEL
            e_c = INVALID_SENTINEL
            e_r = INVALID_SENTINEL

        if obs.thermal_valid and obs.ambient_temp_c is not None and obs.object_temp_c is not None:
            amb_norm = float(np.clip((obs.ambient_temp_c + 40.0) / 165.0, 0.0, 1.0))
            obj_norm = float(np.clip((obs.object_temp_c + 70.0) / 450.0, 0.0, 1.0))
            th_valid_f = 1.0
        else:
            amb_norm = INVALID_SENTINEL
            obj_norm = INVALID_SENTINEL
            th_valid_f = 0.0

        freshness = float(
            np.clip(1.0 - sensor_age_s / self.safety_config.max_sensor_age_s, 0.0, 1.0)
        )

        return np.array(
            [
                us_norm,
                us_valid_f,
                bright_norm,
                low_light_f,
                vis_valid_f,
                e_l,
                e_c,
                e_r,
                amb_norm,
                obj_norm,
                th_valid_f,
                freshness,
                float(np.clip(confidence, 0.0, 1.0)),
            ],
            dtype=np.float32,
        )

    def _heading_sector(self) -> int:
        """Quantize heading into eight 45-degree sectors for viewpoint tracking."""
        return int((math.degrees(self._heading_rad) % 360.0) // 45.0)

    def _compute_reward(
        self,
        obs: NavigationObservation,
        executed_action: int,
        overridden: bool,
        collided: bool,
        new_cell_visited: bool,
        confidence: float,
        new_viewpoint: bool = False,
        consecutive_turns: int = 0,
        is_oscillating: bool = False,
    ) -> Tuple[float, Dict[str, float]]:
        """Compute documented reward components for cautious mine inspection.

        Key anti-exploitation rules:
        - Clearance reward applies ONLY to safe, valid MOVE_FORWARD actions.
        - Turning in place does not earn clearance reward; repeated or
          oscillating turns without new viewpoint gain are penalized.
        - Spatial exploration (+0.6) and viewpoint gain (+0.06) require valid,
          sufficiently confident observations and cannot be farmed in place.
        """
        breakdown: Dict[str, float] = {
            "collision": 0.0,
            "clearance": 0.0,
            "unreliable_handling": 0.0,
            "visibility_caution": 0.0,
            "exploration": 0.0,
            "turn_penalty": 0.0,
            "unnecessary_stop": 0.0,
            "safety_override": 0.0,
        }

        if collided:
            breakdown["collision"] = -10.0

        us_ok = obs.ultrasonic_valid and obs.ultrasonic_distance_cm is not None
        dist = obs.ultrasonic_distance_cm if us_ok else None

        # Clearance reward ONLY for valid, safe forward movement (never for turning)
        if us_ok and dist is not None and executed_action == ACTION_FORWARD:
            if dist < self.safety_config.caution_distance_cm:
                breakdown["clearance"] = -0.4
            elif not collided and confidence >= 0.45:
                breakdown["clearance"] = 0.06 if obs.is_low_light else 0.12

        unreliable = (not us_ok) or (confidence < 0.45)
        if unreliable:
            if executed_action == ACTION_STOP:
                breakdown["unreliable_handling"] = 0.35
            else:
                breakdown["unreliable_handling"] = -0.5

        if obs.is_low_light and executed_action == ACTION_FORWARD and (
            not us_ok or (dist is not None and dist < self.safety_config.caution_distance_cm)
        ):
            breakdown["visibility_caution"] = -0.25

        # Measurable exploration / information-gain reward (requires valid reliable sensing)
        if not collided and us_ok and confidence >= 0.45:
            if new_cell_visited:
                breakdown["exploration"] = 0.6
            elif (
                new_viewpoint
                and executed_action in (ACTION_LEFT, ACTION_RIGHT)
                and consecutive_turns <= 2
            ):
                breakdown["exploration"] = 0.06

        # Penalize repeated turning in place or left-right oscillation
        if executed_action in (ACTION_LEFT, ACTION_RIGHT):
            if is_oscillating:
                breakdown["turn_penalty"] = -0.18
            elif (not new_viewpoint) or consecutive_turns > 2:
                breakdown["turn_penalty"] = -0.12
            if (
                us_ok
                and dist is not None
                and dist >= self.safety_config.caution_distance_cm
                and not obs.is_low_light
                and not new_viewpoint
            ):
                breakdown["turn_penalty"] -= 0.08

        # Prevent permanent-stopping local optimum when conditions are clearly safe
        clearly_safe = (
            us_ok
            and dist is not None
            and dist >= self.safety_config.caution_distance_cm
            and obs.visual_valid
            and not obs.is_low_light
            and confidence >= 0.6
        )
        if clearly_safe and executed_action == ACTION_STOP:
            breakdown["unnecessary_stop"] = -0.2

        if overridden:
            breakdown["safety_override"] = -0.3

        total = float(sum(breakdown.values()))
        return total, breakdown

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.ultrasonic_sim = UltrasonicSimulator(
                config=self.ultrasonic_config, seed=seed
            )
            self.thermal_sim = ThermalSimulator(config=self.thermal_config, seed=seed)

        self._generate_obstacles()
        self._robot_x = 40.0
        self._robot_y = float(self._rng.uniform(70.0, 170.0))
        self._heading_rad = float(self._rng.uniform(-0.25, 0.25))
        self._step_count = 0
        start_cell = (int(self._robot_x // 30), int(self._robot_y // 30))
        self._visited_cells = {start_cell}
        self._visited_viewpoints = {(start_cell[0], start_cell[1], self._heading_sector())}
        self._consecutive_turns = 0
        self._last_turn_action = None
        self.safety.clear_estop()

        obs_vec, fused, age_s, conf = self._observe()
        return obs_vec, {
            "navigation_observation": fused,
            "sensor_age_s": age_s,
            "confidence": conf,
        }

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self._last_obs is not None, "Call reset() before step()."
        self._step_count += 1

        pre_obs = self._last_obs
        pre_conf = self._last_confidence

        # Independent safety layer filters the proposed RL action deterministically
        safety_decision = self.safety.filter_action(
            int(action), pre_obs, now_timestamp=pre_obs.timestamp
        )
        exec_action = safety_decision.action

        if exec_action in (ACTION_LEFT, ACTION_RIGHT):
            is_oscillating = (
                self._last_turn_action is not None
                and self._last_turn_action != exec_action
                and self._consecutive_turns >= 1
            )
            self._consecutive_turns += 1
            self._last_turn_action = exec_action
        else:
            is_oscillating = False
            self._consecutive_turns = 0
            self._last_turn_action = None

        if exec_action == ACTION_FORWARD:
            self._robot_x += math.cos(self._heading_rad) * self.forward_step_cm
            self._robot_y += math.sin(self._heading_rad) * self.forward_step_cm
        elif exec_action == ACTION_LEFT:
            self._heading_rad += self.turn_step_rad
        elif exec_action == ACTION_RIGHT:
            self._heading_rad -= self.turn_step_rad

        collided = self._check_collision()
        cell = (int(self._robot_x // 30), int(self._robot_y // 30))
        new_cell = cell not in self._visited_cells
        if new_cell and not collided:
            self._visited_cells.add(cell)

        viewpoint = (cell[0], cell[1], self._heading_sector())
        new_viewpoint = viewpoint not in self._visited_viewpoints
        if (
            new_viewpoint
            and not collided
            and pre_obs.ultrasonic_valid
            and pre_conf >= 0.45
        ):
            self._visited_viewpoints.add(viewpoint)

        reward, breakdown = self._compute_reward(
            obs=pre_obs,
            executed_action=exec_action,
            overridden=safety_decision.overridden,
            collided=collided,
            new_cell_visited=new_cell,
            confidence=pre_conf,
            new_viewpoint=new_viewpoint,
            consecutive_turns=self._consecutive_turns,
            is_oscillating=is_oscillating,
        )

        obs_vec, fused, age_s, conf = self._observe()

        terminated = collided
        truncated = self._step_count >= self.rl_config.max_steps_per_episode
        info = {
            "navigation_observation": fused,
            "safety_decision": safety_decision,
            "executed_action": exec_action,
            "collided": collided,
            "reward_breakdown": breakdown,
            "visited_cells": len(self._visited_cells),
            "visited_viewpoints": len(self._visited_viewpoints),
            "consecutive_turns": self._consecutive_turns,
            "sensor_age_s": age_s,
            "confidence": conf,
        }
        return obs_vec, reward, terminated, truncated, info
