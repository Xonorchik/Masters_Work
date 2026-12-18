"""Classical reference controller for the quadcopter hovering task."""

from __future__ import annotations

import numpy as np


class PositionPDController:
    """Cascaded position/attitude PD controller used as a comparison baseline."""

    def __init__(
        self,
        env,
        position_kp: float = 1.5,
        position_kd: float = 2.0,
        attitude_kp: float = 8.0,
        attitude_kd: float = 3.5,
        yaw_kp: float = 2.0,
        yaw_kd: float = 2.0,
        max_horizontal_accel: float = 3.0,
        max_vertical_accel: float = 3.0,
        max_tilt_deg: float = 30.0,
        target_yaw: float = 0.0,
    ):
        self.mass = env.m
        self.inertia = env.J.copy()
        self.gravity = env.g
        self.target = env.target_pos.copy()
        self.low = env.action_space.low.copy()
        self.high = env.action_space.high.copy()
        self.rotation_matrix = env._rotation_matrix
        self.position_kp = position_kp
        self.position_kd = position_kd
        self.attitude_kp = attitude_kp
        self.attitude_kd = attitude_kd
        self.yaw_kp = yaw_kp
        self.yaw_kd = yaw_kd
        self.max_horizontal_accel = max_horizontal_accel
        self.max_vertical_accel = max_vertical_accel
        self.max_tilt = np.deg2rad(max_tilt_deg)
        self.target_yaw = target_yaw

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        p_n, p_e, h, phi, theta, psi, u, v, w, p, q, r = obs
        rotation = self.rotation_matrix(phi, theta, psi)
        velocity_down = rotation.T @ np.array([u, v, w], dtype=np.float64)
        velocity_nav = np.array(
            [velocity_down[0], velocity_down[1], -velocity_down[2]], dtype=np.float64
        )
        position_error = self.target - np.array([p_n, p_e, h])
        accel_cmd = self.position_kp * position_error - self.position_kd * velocity_nav
        accel_cmd[:2] = np.clip(
            accel_cmd[:2], -self.max_horizontal_accel, self.max_horizontal_accel
        )
        accel_cmd[2] = np.clip(
            accel_cmd[2], -self.max_vertical_accel, self.max_vertical_accel
        )

        desired_phi = np.clip(
            np.arctan2(accel_cmd[1], self.gravity), -self.max_tilt, self.max_tilt
        )
        desired_theta = np.clip(
            -np.arctan2(accel_cmd[0], self.gravity), -self.max_tilt, self.max_tilt
        )
        thrust = self.mass * (self.gravity + accel_cmd[2]) / (
            max(np.cos(phi) * np.cos(theta), 0.25)
        )
        yaw_error = np.arctan2(
            np.sin(self.target_yaw - psi), np.cos(self.target_yaw - psi)
        )
        moments = np.array(
            [
                self.inertia[0] * (self.attitude_kp * (desired_phi - phi) - self.attitude_kd * p),
                self.inertia[1] * (self.attitude_kp * (desired_theta - theta) - self.attitude_kd * q),
                self.inertia[2] * (self.yaw_kp * yaw_error - self.yaw_kd * r),
            ],
            dtype=np.float64,
        )
        action = np.concatenate(([thrust], moments))
        return np.clip(action, self.low, self.high)
