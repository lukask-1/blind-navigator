"""
Gymnasium wrapper around RobotEnv for use with stable-baselines3.

Observation (85 floats, all in [-1, 1]):
    72 LiDAR distances + laser + vx + vy + angular_velocity
    + exists/bearing/distance for the 3 nearest uncollected coins (9 floats)
    exists: 1.0 if slot is occupied, 0.0 if no coin (unambiguous sentinel)
    bearing is relative to robot heading, normalised to [-1, 1] (÷π)
    distance normalised to [0, 1] (÷ world diagonal)

Action (2 floats in [-1, 1]):
    [forward, turn]

Reward (per step):
    +0.2 * forward_speed / VEL_MAX   — forward motion (reduced weight vs. coins)
    -circle_penalty                   — fast EMA (α=0.1): penalises tight spinning
    -proximity_penalty                — penalises charging toward obstacles
    +approach_reward                  — potential-based: reward for getting closer to nearest coin
    +COIN_REWARD * coins_collected    — on collection
    +ALL_COINS_BONUS                  — one-time bonus + episode ends when all coins collected
    -STEP_PENALTY                     — per-step time pressure (makes circling costly)
    -UNCOLLECTED_PENALTY * n          — at truncation: penalty for each missed coin
    -10.0                             — on collision (episode terminates)
"""
from __future__ import annotations

import math
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sim.env import RobotEnv, Action, Observation

NUM_LIDAR_RAYS      = 72
LIDAR_MAX           = 150.0
LASER_MAX           = 250.0
VEL_MAX             = 300.0
ANG_VEL_MAX         = 3.5
COIN_MAX_DIST       = math.hypot(900, 700)   # world diagonal ≈ 1140 px
NUM_COINS_OBS       = 3                       # nearest N coins in observation
IN_DIM              = NUM_LIDAR_RAYS + 4 + NUM_COINS_OBS * 3  # 85

FORWARD_WEIGHT      = 0.2    # enough to reward motion without overshadowing approach reward
BRAKE_WEIGHT        = 0.5    # halved: still discourages wall-charging, but doesn't freeze the robot
DANGER_DIST         = 0.35   # ~52 px — only penalise when genuinely close to an obstacle
FORWARD_SECTOR      = 6      # rays on each side = ±30° (72 rays × 5°/ray)

COIN_REWARD         = 40.0   # sparse reward on collection
APPROACH_WEIGHT     = 10.0   # slightly increased to compensate for lower forward weight
UNCOLLECTED_PENALTY = 8.0    # penalty per uncollected coin at episode truncation
ALL_COINS_BONUS     = 50.0   # one-time bonus when all coins collected (success termination)
STEP_PENALTY        = 0.01   # halved: less punishing for exploration


def _nearest_uncollected_dist(obs: Observation) -> float:
    """Euclidean distance to the nearest uncollected coin; 0 if all collected."""
    dists = [
        math.hypot(c["x"] - obs.x, c["y"] - obs.y)
        for c in obs.coins if not c["collected"]
    ]
    return min(dists) if dists else 0.0


def obs_to_array(obs: Observation) -> np.ndarray:
    """Shared feature extraction used by both training and inference."""
    lidar = [d / LIDAR_MAX if d is not None else 1.0 for _, d in obs.lidar]
    laser = obs.laser_distance / LASER_MAX if obs.laser_distance is not None else 1.0

    # Sort uncollected coins by distance, take nearest NUM_COINS_OBS
    uncollected = [(c["x"], c["y"]) for c in obs.coins if not c["collected"]]
    uncollected.sort(key=lambda c: math.hypot(c[0] - obs.x, c[1] - obs.y))

    coin_feats: list[float] = []
    for i in range(NUM_COINS_OBS):
        if i < len(uncollected):
            cx, cy = uncollected[i]
            dx, dy = cx - obs.x, cy - obs.y
            dist = math.hypot(dx, dy)
            coin_angle = math.atan2(dy, dx)
            bearing = (coin_angle - obs.angle + math.pi) % (2 * math.pi) - math.pi
            coin_feats.extend([
                1.0,
                float(np.clip(bearing / math.pi, -1.0, 1.0)),
                float(np.clip(dist / COIN_MAX_DIST, 0.0, 1.0)),
            ])
        else:
            coin_feats.extend([0.0, 0.0, 0.0])

    return np.array(lidar + [
        laser,
        np.clip(obs.vx  / VEL_MAX,     -1.0, 1.0),
        np.clip(obs.vy  / VEL_MAX,     -1.0, 1.0),
        np.clip(obs.angular_velocity / ANG_VEL_MAX, -1.0, 1.0),
    ] + coin_feats, dtype=np.float32)


class RobotGymEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode: Optional[str] = None, max_steps: int = 6000,
                 random_spawn: bool = True, reload_obstacles_on_reset: bool = False):
        super().__init__()
        self.render_mode                = render_mode
        self._max_steps                 = max_steps
        self._step_count                = 0
        self._av_ema                    = 0.0
        self._prev_coin_dist            = 0.0   # for potential-based approach reward
        self._reload_obstacles_on_reset = reload_obstacles_on_reset

        self._env = RobotEnv(headless=(render_mode != "human"), random_spawn=random_spawn)

        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(IN_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step_count     = 0
        self._av_ema         = 0.0
        if self._reload_obstacles_on_reset:
            self._env.reload_obstacles_from_file()
        obs = self._env.reset()
        self._prev_coin_dist = _nearest_uncollected_dist(obs)
        return obs_to_array(obs), {}

    def step(self, action: np.ndarray):
        obs = self._env.step(Action(forward=float(action[0]), turn=float(action[1])))
        self._step_count += 1

        curr_coin_dist = _nearest_uncollected_dist(obs)
        all_collected  = all(c["collected"] for c in obs.coins)
        terminated     = self._env.collided
        truncated      = self._step_count >= self._max_steps
        reward         = self._reward(
            obs, terminated, truncated,
            new_coins     = self._env.coins_collected_this_step,
            prev_coin_dist= self._prev_coin_dist,
            curr_coin_dist= curr_coin_dist,
            all_collected = all_collected,
        )

        if all_collected and not terminated and not truncated:
            self._env.resample_coins()
            rx, ry = self._env._robot.body.position
            self._prev_coin_dist = min(
                math.hypot(c["x"] - rx, c["y"] - ry) for c in self._env._coins
            )
        else:
            self._prev_coin_dist = curr_coin_dist

        return obs_to_array(obs), reward, terminated, truncated, {}

    def render(self):
        if self.render_mode == "human":
            self._env.render()

    def close(self):
        self._env.close()

    # ------------------------------------------------------------------
    def _reward(self, obs: Observation, collided: bool, truncated: bool = False,
                new_coins: int = 0,
                prev_coin_dist: float = 0.0,
                curr_coin_dist: float = 0.0,
                all_collected: bool = False) -> float:
        if collided:
            return -10.0

        fwd = obs.vx * math.cos(obs.angle) + obs.vy * math.sin(obs.angle)
        base = FORWARD_WEIGHT * float(np.clip(fwd / VEL_MAX, -1.0, 1.0))

        # EMA angular velocity — penalises tight on-the-spot spinning.
        self._av_ema   = 0.9 * self._av_ema + 0.1 * obs.angular_velocity
        circle_penalty = 0.3 * (self._av_ema / ANG_VEL_MAX) ** 2

        # Proximity-speed penalty: only penalises charging toward obstacles.
        min_dist          = self._min_forward_dist(obs)
        danger            = max(0.0, 1.0 - min_dist / DANGER_DIST)
        proximity_penalty = BRAKE_WEIGHT * danger * max(0.0, fwd / VEL_MAX)

        # Potential-based approach reward: positive when closing in on nearest coin,
        # negative when drifting away. Zero when all coins collected.
        approach_reward = (
            APPROACH_WEIGHT * (prev_coin_dist - curr_coin_dist) / COIN_MAX_DIST
            if (prev_coin_dist > 0 or curr_coin_dist > 0) else 0.0
        )

        reward = (base - circle_penalty - proximity_penalty
                  + approach_reward
                  + COIN_REWARD * new_coins
                  - STEP_PENALTY)

        if all_collected:
            reward += ALL_COINS_BONUS

        if truncated:
            uncollected = sum(1 for c in obs.coins if not c["collected"])
            reward -= UNCOLLECTED_PENALTY * uncollected

        return reward

    def _min_forward_dist(self, obs: Observation) -> float:
        """Minimum normalised LiDAR distance in the forward ±30° sector."""
        indices = list(range(FORWARD_SECTOR)) + list(range(NUM_LIDAR_RAYS - FORWARD_SECTOR, NUM_LIDAR_RAYS))
        dists = [obs.lidar[i][1] / LIDAR_MAX if obs.lidar[i][1] is not None else 1.0
                 for i in indices]
        return min(dists)
