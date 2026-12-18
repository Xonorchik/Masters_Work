"""Train a PPO hovering policy directly on the custom Gymnasium environment."""

from __future__ import annotations

import argparse
import json
import math
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ppo_agent import PPOAgent, PPOConfig
from controller_baselines import PositionPDController
from quadcopter_env import QuadcopterEnv
from rl_utils import evaluate_policy, write_csv, write_reward_svg
from tasks import AltitudeControlEnv


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--rollout-steps", type=int, default=1_024)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--task", choices=("altitude", "full_state"), default="altitude")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--minibatch-size", type=int, default=256)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.timesteps < 1 or args.rollout_steps < 1:
        raise SystemExit("timesteps and rollout-steps must be positive")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rng = np.random.default_rng(args.seed)

    env_factory = AltitudeControlEnv if args.task == "altitude" else QuadcopterEnv
    env = env_factory()
    env.action_space.seed(args.seed)
    config = PPOConfig(update_epochs=args.epochs, minibatch_size=args.minibatch_size)
    agent = PPOAgent(env, config=config)
    out = args.output_dir or Path("outputs") / args.task
    out.mkdir(parents=True, exist_ok=True)

    hover_action = (
        np.array([env.hover_thrust], dtype=np.float32)
        if args.task == "altitude"
        else np.array([env.hover_thrust, 0.0, 0.0, 0.0], dtype=np.float32)
    )
    open_loop = evaluate_policy(
        env_factory,
        lambda _obs: hover_action,
        episodes=args.eval_episodes,
        seed_start=20_000,
    )
    pd_result = None
    if args.task == "full_state":
        pd_controller = PositionPDController(env)
        pd_result = evaluate_policy(
            env_factory,
            pd_controller,
            episodes=args.eval_episodes,
            seed_start=20_000,
        )
    print("Контрольные политики до обучения:")
    initial_baselines = [("F=mg", open_loop)]
    if pd_result is not None:
        initial_baselines.append(("PD", pd_result))
    for name, result in initial_baselines:
        print(
            f"  {name:5s}: return={result['mean_return']:.2f} ± {result['std_return']:.2f}; "
            f"ошибка позиции={result['mean_final_position_error_m']:.3f} м; "
            f"успех={result['success_rate']:.0%}; падения={result['crash_rate']:.0%}"
        )

    obs, _ = env.reset(seed=args.seed)
    episode_return = 0.0
    episode_length = 0
    recent_returns: deque[float] = deque(maxlen=30)
    recent_lengths: deque[int] = deque(maxlen=30)
    completed_episodes = 0
    history: list[dict] = []
    steps_done = 0
    update = 0

    print(f"Начинаю PPO: {args.timesteps:,} шагов, seed={args.seed}")
    while steps_done < args.timesteps:
        update += 1
        n_steps = min(args.rollout_steps, args.timesteps - steps_done)
        obs_buf = np.zeros((n_steps, *env.observation_space.shape), dtype=np.float32)
        latent_buf = np.zeros((n_steps, *env.action_space.shape), dtype=np.float32)
        logprob_buf = np.zeros(n_steps, dtype=np.float32)
        reward_buf = np.zeros(n_steps, dtype=np.float32)
        value_buf = np.zeros(n_steps, dtype=np.float32)
        next_value_buf = np.zeros(n_steps, dtype=np.float32)
        bootstrap_buf = np.zeros(n_steps, dtype=np.float32)
        trace_buf = np.zeros(n_steps, dtype=np.float32)

        for step in range(n_steps):
            obs_buf[step] = agent.features(obs)
            action, latent, logprob, value = agent.act(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            latent_buf[step] = latent
            logprob_buf[step] = logprob
            reward_buf[step] = reward
            value_buf[step] = value
            bootstrap_buf[step] = 0.0 if terminated else 1.0
            trace_buf[step] = 0.0 if done else 1.0
            if not terminated:
                with torch.no_grad():
                    next_value_buf[step] = float(
                        agent.model.value(agent._tensor(next_obs)).cpu()
                    )

            episode_return += float(reward)
            episode_length += 1
            obs = next_obs
            if done:
                recent_returns.append(episode_return)
                recent_lengths.append(episode_length)
                completed_episodes += 1
                obs, _ = env.reset()
                episode_return = 0.0
                episode_length = 0

        advantages = np.zeros(n_steps, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n_steps)):
            delta = (
                reward_buf[t]
                + config.gamma * next_value_buf[t] * bootstrap_buf[t]
                - value_buf[t]
            )
            gae = delta + config.gamma * config.gae_lambda * trace_buf[t] * gae
            advantages[t] = gae
        returns = advantages + value_buf

        obs_t = torch.as_tensor(obs_buf, device=agent.device)
        latent_t = torch.as_tensor(latent_buf, device=agent.device)
        old_logprob_t = torch.as_tensor(logprob_buf, device=agent.device)
        adv_t = torch.as_tensor(advantages, device=agent.device)
        returns_t = torch.as_tensor(returns, device=agent.device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)

        policy_losses, value_losses, entropies = [], [], []
        batch_size = min(config.minibatch_size, n_steps)
        for _ in range(config.update_epochs):
            indices = rng.permutation(n_steps)
            for start in range(0, n_steps, batch_size):
                mb = indices[start:start + batch_size]
                new_logprob, entropy, new_value = agent.evaluate_latent(
                    obs_t[mb], latent_t[mb]
                )
                log_ratio = new_logprob - old_logprob_t[mb]
                ratio = log_ratio.exp()
                pg_loss1 = -adv_t[mb] * ratio
                pg_loss2 = -adv_t[mb] * torch.clamp(
                    ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef
                )
                policy_loss = torch.maximum(pg_loss1, pg_loss2).mean()
                value_loss = 0.5 * (new_value - returns_t[mb]).square().mean()
                entropy_mean = entropy.mean()
                loss = (
                    policy_loss
                    + config.value_coef * value_loss
                    - config.entropy_coef * entropy_mean
                )
                agent.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn_utils = torch.nn.utils
                nn_utils.clip_grad_norm_(agent.model.parameters(), config.max_grad_norm)
                agent.optimizer.step()
                policy_losses.append(float(policy_loss.detach().cpu()))
                value_losses.append(float(value_loss.detach().cpu()))
                entropies.append(float(entropy_mean.detach().cpu()))

        steps_done += n_steps
        mean_recent = float(np.mean(recent_returns)) if recent_returns else math.nan
        history.append({
            "update": update,
            "total_steps": steps_done,
            "episodes_completed": completed_episodes,
            "mean_recent_return": "" if math.isnan(mean_recent) else mean_recent,
            "mean_recent_episode_length": "" if not recent_lengths else float(np.mean(recent_lengths)),
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
        })
        if update == 1 or update % 5 == 0 or steps_done >= args.timesteps:
            recent_text = "n/a" if math.isnan(mean_recent) else f"{mean_recent:.2f}"
            print(
                f"update {update:03d} | steps {steps_done:>7,} | "
                f"episodes {completed_episodes:>4} | return(30) {recent_text}"
            )
            write_csv(out / "training_history.csv", history)
            write_reward_svg(out / "training_reward.svg", history)
            agent.save(out / "quadcopter_ppo.pt")

    final = evaluate_policy(
        env_factory,
        lambda observation: agent.predict(observation, deterministic=True),
        episodes=args.eval_episodes,
        seed_start=20_000,
    )
    report = {
        "task": args.task,
        "policy": "PPO with tanh-squashed diagonal Gaussian actor",
        "timesteps": steps_done,
        "training_seed": args.seed,
        "evaluation_seed_start": 20_000,
        "ppo_config": asdict(config),
        "baseline_open_loop_hover": open_loop,
        "baseline_position_pd": pd_result,
        "trained_policy": final,
        "success_definition": (
            "episode reaches the time limit without termination; final position error < 0.5 m, "
            "linear speed norm < 0.5 m/s, and Euler-angle norm < 0.25 rad"
        ),
        "limitations": [
            "single fixed target and ideal rigid-body dynamics",
            "virtual thrust and moments; no individual motor or actuator dynamics",
            "no wind, sensor noise, or sim-to-real validation",
        ],
    }
    (out / "evaluation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    env.close()

    print("\nИтоговая оценка на одинаковых seed:")
    comparisons = [("F=mg", open_loop)]
    if pd_result is not None:
        comparisons.append(("PD", pd_result))
    comparisons.append(("PPO", final))
    for name, result in comparisons:
        print(
            f"  {name:5s}: return={result['mean_return']:.2f} ± {result['std_return']:.2f}; "
            f"ошибка={result['mean_final_position_error_m']:.3f} м; "
            f"успех={result['success_rate']:.0%}; падения={result['crash_rate']:.0%}"
        )
    print(f"Сохранены модель, CSV, SVG и JSON в: {out.resolve()}")


if __name__ == "__main__":
    main()
