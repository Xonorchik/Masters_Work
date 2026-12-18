"""Shared rollout evaluation and small result-reporting helpers."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def evaluate_policy(env_factory, policy, episodes: int = 10, seed_start: int = 10_000):
    returns, lengths, final_errors, successes, crashes = [], [], [], [], []
    for episode in range(episodes):
        env = env_factory()
        obs, _ = env.reset(seed=seed_start + episode)
        total_reward = 0.0
        terminated = truncated = False
        steps = 0
        while not (terminated or truncated):
            action = policy(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            steps += 1

        pos_error = float(np.linalg.norm(obs[:3] - env.target_pos))
        velocity_norm = float(np.linalg.norm(obs[6:9]))
        angle_norm = float(np.linalg.norm(obs[3:6]))
        crashed = bool(terminated)
        success = (
            not crashed and pos_error < 0.5 and velocity_norm < 0.5 and angle_norm < 0.25
        )
        returns.append(total_reward)
        lengths.append(steps)
        final_errors.append(pos_error)
        successes.append(success)
        crashes.append(crashed)
        env.close()

    return {
        "episodes": episodes,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_length": float(np.mean(lengths)),
        "mean_final_position_error_m": float(np.mean(final_errors)),
        "success_rate": float(np.mean(successes)),
        "crash_rate": float(np.mean(crashes)),
        "episode_returns": [float(x) for x in returns],
    }


def write_csv(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_reward_svg(path: str | Path, rows: list[dict]) -> None:
    """Write a dependency-free SVG chart of recent training episode return."""
    samples = [
        (int(row["total_steps"]), float(row["mean_recent_return"]))
        for row in rows if row["mean_recent_return"] != ""
    ]
    width, height = 900, 520
    left, right, top, bottom = 82, 28, 38, 72
    if not samples:
        samples = [(0, 0.0)]
    xs, ys = [x for x, _ in samples], [y for _, y in samples]
    x_min, x_max = min(xs), max(xs)
    if x_min == x_max:
        x_max = x_min + 1
    y_min, y_max = min(ys), max(ys)
    if y_min == y_max:
        y_max = y_min + 1
    y_pad = max((y_max - y_min) * 0.08, 1.0)
    y_min -= y_pad
    y_max += y_pad
    plot_w, plot_h = width - left - right, height - top - bottom
    point_string = " ".join(
        f"{left + (x - x_min) / (x_max - x_min) * plot_w:.1f},"
        f"{top + (y_max - y) / (y_max - y_min) * plot_h:.1f}"
        for x, y in samples
    )
    grid = []
    for i in range(5):
        frac = i / 4
        y = top + frac * plot_h
        value = y_max - frac * (y_max - y_min)
        grid.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" '
            f'stroke="#d8dee9"/><text x="{left-10}" y="{y+5:.1f}" '
            f'text-anchor="end" font-size="13">{value:.1f}</text>'
        )
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="#ffffff"/>
<text x="{width/2}" y="24" text-anchor="middle" font-family="sans-serif" font-size="18">PPO: средняя награда завершённых эпизодов</text>
{''.join(grid)}
<polyline points="{point_string}" fill="none" stroke="#2563eb" stroke-width="2.5"/>
<text x="{width/2}" y="{height-18}" text-anchor="middle" font-family="sans-serif" font-size="14">Шаги обучения</text>
<text transform="translate(20 {height/2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="14">Вознаграждение за эпизод</text>
<text x="{left}" y="{height-bottom+24}" font-family="sans-serif" font-size="12">{x_min}</text>
<text x="{width-right}" y="{height-bottom+24}" text-anchor="end" font-family="sans-serif" font-size="12">{x_max}</text>
</svg>'''
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")
