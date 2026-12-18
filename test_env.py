"""
Быстрая проверка физики среды до всякого RL.

1. Свободное падение (F=0): высота должна убывать.
2. Вис (F=mg, без моментов): высота и углы должны оставаться примерно
   постоянными -- это простейшая проверка, что уравнения (17.1)-(17.4)
   реализованы без грубых ошибок знака.
"""

import numpy as np
from quadcopter_env import QuadcopterEnv


def run_episode(env, action, n_steps, seed=0):
    obs, _ = env.reset(seed=seed)
    heights = [obs[2]]
    angles = [obs[3:6].copy()]
    for _ in range(n_steps):
        obs, reward, terminated, truncated, _ = env.step(action)
        heights.append(obs[2])
        angles.append(obs[3:6].copy())
        if terminated or truncated:
            break
    return np.array(heights), np.array(angles)


def test_free_fall():
    env = QuadcopterEnv(max_steps=200)
    zero_action = np.array([0.0, 0.0, 0.0, 0.0])
    heights, _ = run_episode(env, zero_action, n_steps=15)
    assert heights[-1] < heights[0], "При F=0 высота должна убывать (свободное падение)"
    print(f"[OK] Свободное падение: h(0)={heights[0]:.3f} -> h(t)={heights[-1]:.3f}")


def test_hover():
    env = QuadcopterEnv(max_steps=300)
    hover_action = np.array([env.hover_thrust, 0.0, 0.0, 0.0])
    heights, angles = run_episode(env, hover_action, n_steps=150)
    h_drift = abs(heights[-1] - heights[0])
    ang_drift = np.abs(angles[-1]).max()
    assert h_drift < 0.5, f"На висении высота не должна сильно уходить (дрейф={h_drift:.3f})"
    assert ang_drift < 0.2, f"На висении углы не должны сильно уходить (макс={ang_drift:.3f} рад)"
    print(f"[OK] Вис на F=mg: h(0)={heights[0]:.3f} -> h(t)={heights[-1]:.3f}, "
          f"дрейф высоты={h_drift:.3f}, макс. угол={ang_drift:.3f} рад")


def test_spaces():
    env = QuadcopterEnv()
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs), "Начальное наблюдение вне observation_space"
    assert obs.shape == (12,), f"Ожидалась размерность 12, получено {obs.shape}"
    assert env.action_space.shape == (4,), f"Ожидалась размерность действия 4, получено {env.action_space.shape}"
    print(f"[OK] Размерности: obs={obs.shape}, action={env.action_space.shape}, "
          f"hover_thrust={env.hover_thrust:.3f} Н")


if __name__ == "__main__":
    test_spaces()
    test_free_fall()
    test_hover()
    print("Все проверки пройдены.")
