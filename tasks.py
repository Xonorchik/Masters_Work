"""Task wrappers used to train progressively harder quadcopter policies."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from quadcopter_env import QuadcopterEnv


class CurriculumQuadcopterEnv(QuadcopterEnv):
    """Full-action task with progressively broader reset states for PPO."""

    task_name = "full_state_curriculum"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.curriculum_level = 0

    def set_curriculum_level(self, level: int) -> None:
        self.curriculum_level = int(np.clip(level, 0, 2))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        ranges = (
            (0.10, 0.10, 0.05, 0.05, 0.10, 0.05),
            (0.50, 0.50, 0.15, 0.30, 0.50, 0.20),
            (1.00, 1.00, 0.35, np.pi, 1.00, 0.50),
        )[self.curriculum_level]
        position_xy, height, tilt, yaw, speed, rate = ranges
        state = np.zeros(12, dtype=np.float64)
        state[0] = self.np_random.uniform(-position_xy, position_xy)
        state[1] = self.np_random.uniform(-position_xy, position_xy)
        state[2] = self.target_pos[2] + self.np_random.uniform(-height, height)
        state[3] = self.np_random.uniform(-tilt, tilt)
        state[4] = self.np_random.uniform(-tilt, tilt)
        state[5] = self.np_random.uniform(-yaw, yaw)
        state[6:9] = self.np_random.uniform(-speed, speed, size=3)
        state[9:12] = self.np_random.uniform(-rate, rate, size=3)
        self.state = state
        self._step_count = 0
        return self._get_obs(), {}


class AltitudeControlEnv(gym.Env):
    """Vertical-axis task with a 12-state observation and thrust-only action.

    The base rigid-body model is retained. Reset starts at the target horizontal
    coordinates and level attitude; only height and vertical speed are varied.
    Roll, pitch and yaw moments are fixed at zero so PPO first learns the
    altitude channel before the complete position-and-attitude task.
    """

    metadata = {"render_modes": []}
    task_name = "altitude"

    def __init__(self, **env_kwargs):
        super().__init__()
        self.base_env = QuadcopterEnv(**env_kwargs)
        self.observation_space = self.base_env.observation_space
        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float64),
            high=np.array([2.0 * self.base_env.hover_thrust], dtype=np.float64),
            dtype=np.float64,
        )
        self.target_pos = self.base_env.target_pos
        self.hover_thrust = self.base_env.hover_thrust
        self.max_steps = self.base_env.max_steps

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.base_env.reset(seed=seed, options=options)
        state = np.zeros(12, dtype=np.float64)
        state[:3] = self.target_pos
        state[2] = self.np_random.uniform(1.0, 3.0)
        state[8] = self.np_random.uniform(-0.05, 0.05)
        self.base_env.state = state
        self.base_env._step_count = 0
        return self.base_env._get_obs(), {}

    def step(self, action):
        thrust = float(np.asarray(action, dtype=np.float64).reshape(-1)[0])
        thrust = float(np.clip(thrust, self.action_space.low[0], self.action_space.high[0]))
        return self.base_env.step(np.array([thrust, 0.0, 0.0, 0.0], dtype=np.float64))

    def close(self):
        self.base_env.close()
