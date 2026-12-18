"""
Кастомная Gymnasium-среда квадрокоптера.

Физика шага реализует полную нелинейную модель (17.1)-(17.4) из главы 2
диссертации: углы Эйлера, интегрирование методом Эйлера (форвард).
Обозначения переменных состояния — как в Таблице 1 главы 2.

ВАЖНО — расхождение в исходном тексте, исправленное здесь:
При выводе уравнения (17.2) (= уравнение (12) в тексте) первый член записан
как (p*v - q*w). Это не совпадает ни с уравнением (8) того же раздела
(rv - qw), ни со стандартным выводом через теорему о переносе:

    m * (dV/dt|body + omega x V) = F
    omega x V = (p,q,r) x (u,v,w) = (qw - rv, ru - pw, pv - qu)
    => dV/dt|body = F/m - (omega x V) = F/m + (rv - qw, pw - ru, qu - pv)

Корректная форма — (rv - qw, pw - ru, qu - pv), она и совпадает с (8).
Здесь используется корректная форма. В тексте диссертации стоит поправить
первый член в (12) и (17.2) с "p*v - q*w" на "r*v - q*w" для внутренней
согласованности с (8) — правка на два слова, смысл вывода не меняется.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class QuadcopterEnv(gym.Env):
    """
    Наблюдение (12,): [p_n, p_e, h, phi, theta, psi, u, v, w, p, q, r]
      p_n, p_e, h      -- положение: север, восток, высота (м), h > 0 вверх
      phi, theta, psi  -- крен, тангаж, рыскание (рад)
      u, v, w          -- скорости в связанной СК (м/с)
      p, q, r          -- угловые скорости в связанной СК (рад/с)

    Действие (4,): [F, tau_phi, tau_theta, tau_psi]
      F                -- суммарная тяга роторов (Н), вдоль -z корпуса
      tau_phi/theta/psi -- моменты крена/тангажа/рыскания (Н*м)
      (виртуальные управления, см. гл. 3.2 — альтернатива тягам 4 роторов
      по отдельности; смешивающая матрица для реальных 4 роторов
      добавляется поверх этого слоя, если понадобится позже)

    Задача по умолчанию: удержание висения в точке target_pos.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        mass=1.0,
        Jxx=0.011,
        Jyy=0.011,
        Jzz=0.021,
        g=9.81,
        dt=0.02,
        max_steps=500,
        target_pos=(0.0, 0.0, 2.0),
        angle_limit_deg=60.0,
        pos_limit=10.0,
        crash_penalty=200.0,
        max_torque=0.1,
    ):
        super().__init__()
        self.m = mass
        self.J = np.array([Jxx, Jyy, Jzz], dtype=np.float64)
        self.g = g
        self.dt = dt
        self.max_steps = max_steps
        self.target_pos = np.array(target_pos, dtype=np.float64)
        self.angle_limit = np.deg2rad(angle_limit_deg)
        self.pos_limit = pos_limit
        self.crash_penalty = float(crash_penalty)
        self.max_torque = float(max_torque)

        # тяга на висении -- точка отсчёта для нормировки действия и штрафа
        self.hover_thrust = self.m * self.g

        high_obs = np.array(
            [pos_limit, pos_limit, pos_limit,
             np.pi, np.pi / 2 * 0.999, np.pi,
             10.0, 10.0, 10.0,
             20.0, 20.0, 20.0],
            dtype=np.float64,
        )
        self.observation_space = spaces.Box(-high_obs, high_obs, dtype=np.float64)

        self.action_space = spaces.Box(
            low=np.array([0.0, -max_torque, -max_torque, -max_torque], dtype=np.float64),
            high=np.array([2 * self.hover_thrust, max_torque, max_torque, max_torque], dtype=np.float64),
            dtype=np.float64,
        )

        self.state = None
        self._step_count = 0

    def _rotation_matrix(self, phi, theta, psi):
        """R_i^b = R_v^b, уравнение (3)."""
        cphi, sphi = np.cos(phi), np.sin(phi)
        cth, sth = np.cos(theta), np.sin(theta)
        cpsi, spsi = np.cos(psi), np.sin(psi)
        R = np.array([
            [cth * cpsi, cth * spsi, -sth],
            [sphi * sth * cpsi - cphi * spsi, sphi * sth * spsi + cphi * cpsi, sphi * cth],
            [cphi * sth * cpsi + sphi * spsi, cphi * sth * spsi - sphi * cpsi, cphi * cth],
        ])
        return R

    def _dynamics(self, state, action):
        p_n, p_e, h, phi, theta, psi, u, v, w, p, q, r = state
        F, tau_phi, tau_theta, tau_psi = action

        R = self._rotation_matrix(phi, theta, psi)

        # (17.1) кинематика трансляции: (p_n., p_e., -h.) = R^T @ (u,v,w)
        vel_i = R.T @ np.array([u, v, w])
        p_n_dot, p_e_dot = vel_i[0], vel_i[1]
        h_dot = -vel_i[2]

        # (17.2) динамика трансляции -- первый член исправлен на (r*v - q*w)
        u_dot = (r * v - q * w) - self.g * np.sin(theta)
        v_dot = (p * w - r * u) + self.g * np.cos(theta) * np.sin(phi)
        w_dot = (q * u - p * v) + self.g * np.cos(theta) * np.cos(phi) - F / self.m

        # (17.3) кинематика вращения
        tan_th = np.tan(theta)
        sec_th = 1.0 / np.cos(theta)
        phi_dot = p + q * np.sin(phi) * tan_th + r * np.cos(phi) * tan_th
        theta_dot = q * np.cos(phi) - r * np.sin(phi)
        psi_dot = q * np.sin(phi) * sec_th + r * np.cos(phi) * sec_th

        # (17.4) динамика вращения
        Jxx, Jyy, Jzz = self.J
        p_dot = (Jyy - Jzz) / Jxx * q * r + tau_phi / Jxx
        q_dot = (Jzz - Jxx) / Jyy * p * r + tau_theta / Jyy
        r_dot = (Jxx - Jyy) / Jzz * p * q + tau_psi / Jzz

        return np.array([
            p_n_dot, p_e_dot, h_dot,
            phi_dot, theta_dot, psi_dot,
            u_dot, v_dot, w_dot,
            p_dot, q_dot, r_dot,
        ])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._step_count = 0
        state = np.zeros(12)
        state[2] = 1.0  # h = 1 м на старте
        noise = self.np_random.uniform(-0.05, 0.05, size=12)
        self.state = state + noise
        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        d = self._dynamics(self.state, action)
        self.state = self.state + self.dt * d
        self._step_count += 1

        obs = self._get_obs()
        reward, terminated = self._compute_reward(action)
        truncated = self._step_count >= self.max_steps

        return obs, reward, terminated, truncated, {}

    def _compute_reward(self, action):
        p_n, p_e, h, phi, theta, psi, u, v, w, p, q, r = self.state
        pos = np.array([p_n, p_e, h])

        pos_cost = np.sum((pos - self.target_pos) ** 2)
        yaw_error = np.arctan2(np.sin(psi), np.cos(psi))
        ang_cost = phi ** 2 + theta ** 2 + 0.25 * yaw_error ** 2
        vel_cost = u ** 2 + v ** 2 + w ** 2
        rate_cost = p ** 2 + q ** 2 + r ** 2
        ctrl_err = (action - np.array([self.hover_thrust, 0, 0, 0])) / self.action_space.high
        ctrl_cost = np.sum(ctrl_err ** 2)

        reward = 1.0 - (
            1.0 * pos_cost
            + 0.5 * ang_cost
            + 0.1 * vel_cost
            + 0.05 * rate_cost
            + 0.1 * ctrl_cost
        )

        crashed = (
            h < 0.0
            or abs(phi) > self.angle_limit
            or abs(theta) > self.angle_limit
            or np.any(np.abs(pos) > self.pos_limit)
        )
        if crashed:
            reward -= self.crash_penalty

        return reward, crashed

    def _get_obs(self):
        return self.state.astype(np.float64)
