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
from behavior_cloning import behavior_clone
from controller_baselines import PositionPDController
from quadcopter_env import QuadcopterEnv
from rl_utils import evaluate_policy, write_csv, write_reward_svg
from tasks import AltitudeControlEnv, CurriculumQuadcopterEnv


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--rollout-steps", type=int, default=1_024)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--task",
        choices=("altitude", "full_state", "full_state_curriculum"),
        default="altitude",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--bc-episodes", type=int, default=0,
                        help="behavior-clone the actor from PD before PPO (curriculum task only)")
    parser.add_argument("--bc-seed-start", type=int, default=50_000)
    parser.add_argument("--bc-epochs", type=int, default=50)
    parser.add_argument("--bc-dagger-iterations", type=int, default=3)
    parser.add_argument("--bc-dagger-episodes", type=int, default=20)
    parser.add_argument("--bc-curriculum-level", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--eval-curriculum-level", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--curriculum-max-level", type=int, choices=(1, 2), default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-seed-start", type=int, default=20_000)
    parser.add_argument("--init-checkpoint", type=Path, default=None,
                        help="optional actor-critic checkpoint used before PPO updates")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.timesteps < 1 or args.rollout_steps < 1:
        raise SystemExit("timesteps and rollout-steps must be positive")
    if args.bc_episodes and args.task != "full_state_curriculum":
        raise SystemExit("--bc-episodes requires --task full_state_curriculum")
    if args.bc_episodes and args.init_checkpoint is not None:
        raise SystemExit("choose either --bc-episodes or --init-checkpoint")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rng = np.random.default_rng(args.seed)

    if args.task == "altitude":
        env_factory = AltitudeControlEnv
        evaluation_factory = AltitudeControlEnv
    elif args.task == "full_state_curriculum":
        env_factory = CurriculumQuadcopterEnv
        def evaluation_factory():
            evaluation_env = CurriculumQuadcopterEnv()
            evaluation_env.set_curriculum_level(args.eval_curriculum_level)
            return evaluation_env
    else:
        env_factory = QuadcopterEnv
        evaluation_factory = QuadcopterEnv
    env = env_factory()
    env.action_space.seed(args.seed)
    config = PPOConfig(
        learning_rate=args.learning_rate,
        update_epochs=args.epochs,
        minibatch_size=args.minibatch_size,
    )
    agent = PPOAgent(env, config=config)
    if args.init_checkpoint is not None:
        if not args.init_checkpoint.is_file():
            raise SystemExit(f"initial checkpoint not found: {args.init_checkpoint}")
        agent.load(args.init_checkpoint)
    out = args.output_dir or Path("outputs") / args.task
    out.mkdir(parents=True, exist_ok=True)

    bc_report = None
    bc_result = None
    if args.bc_episodes:
        bc_report = behavior_clone(
            agent, env, episodes=args.bc_episodes, seed_start=args.bc_seed_start,
            epochs=args.bc_epochs, minibatch_size=args.minibatch_size,
            dagger_iterations=args.bc_dagger_iterations,
            dagger_episodes=args.bc_dagger_episodes,
            curriculum_level=args.bc_curriculum_level,
        )
        agent.save(out / "quadcopter_bc.pt")
    elif args.init_checkpoint is not None:
        bc_report = {
            "method": "loaded warm-start checkpoint before PPO fine-tuning",
            "initial_checkpoint": str(args.init_checkpoint),
        }

    hover_action = (
        np.array([env.hover_thrust], dtype=np.float32)
        if args.task == "altitude"
        else np.array([env.hover_thrust, 0.0, 0.0, 0.0], dtype=np.float32)
    )
    baseline_factory = evaluation_factory
    open_loop = evaluate_policy(
        baseline_factory,
        lambda _obs: hover_action,
        episodes=args.eval_episodes,
        seed_start=args.eval_seed_start,
    )
    pd_result = None
    if args.task != "altitude":
        controller_env = baseline_factory()
        pd_controller = PositionPDController(controller_env)
        pd_result = evaluate_policy(
            baseline_factory,
            pd_controller,
            episodes=args.eval_episodes,
            seed_start=args.eval_seed_start,
        )
        controller_env.close()
    if bc_report is not None:
        bc_result = evaluate_policy(
            evaluation_factory,
            lambda observation: agent.predict(observation, deterministic=True),
            episodes=args.eval_episodes,
            seed_start=args.eval_seed_start,
        )
    print("Контрольные политики до обучения:")
    initial_baselines = [("F=mg", open_loop)]
    if pd_result is not None:
        initial_baselines.append(("PD", pd_result))
    if bc_result is not None:
        initial_baselines.append(("BC", bc_result))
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
        curriculum_level = None
        if args.task == "full_state_curriculum":
            progress = steps_done / args.timesteps
            if args.curriculum_max_level == 1:
                curriculum_level = 0 if progress < 0.20 else 1
            else:
                curriculum_level = 0 if progress < 0.20 else (1 if progress < 0.50 else 2)
            env.set_curriculum_level(curriculum_level)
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
            "curriculum_level": "" if curriculum_level is None else curriculum_level,
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
        })
        if update == 1 or update % 5 == 0 or steps_done >= args.timesteps:
            recent_text = "n/a" if math.isnan(mean_recent) else f"{mean_recent:.2f}"
            print(
                f"update {update:03d} | steps {steps_done:>7,} | "
                f"episodes {completed_episodes:>4} | return(30) {recent_text}"
                + (" | curriculum=" + str(curriculum_level) if curriculum_level is not None else "")
            )
            write_csv(out / "training_history.csv", history)
            write_reward_svg(out / "training_reward.svg", history)
            agent.save(out / "quadcopter_ppo.pt")

    final = evaluate_policy(
        evaluation_factory,
        lambda observation: agent.predict(observation, deterministic=True),
        episodes=args.eval_episodes,
        seed_start=args.eval_seed_start,
    )
    report = {
        "task": args.task,
        "policy": (
            "PPO fine-tuned from PD behavior cloning and DAgger initialization"
            if args.bc_episodes else
            "PPO fine-tuning from supplied checkpoint"
            if args.init_checkpoint is not None else
            "PPO with tanh-squashed diagonal Gaussian actor"
        ),
        "timesteps": steps_done,
        "training_seed": args.seed,
        "evaluation_seed_start": args.eval_seed_start,
        "evaluation_curriculum_level": (
            args.eval_curriculum_level if args.task == "full_state_curriculum" else None
        ),
        "curriculum_schedule": (
            (
                "level 0 for first 20%, level 1 for final 80%"
                if args.curriculum_max_level == 1 else
                "level 0 for first 20%, level 1 until 50%, level 2 for final 50%"
            ) if args.task == "full_state_curriculum" else None
        ),
        "behavior_cloning": bc_report,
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
    if bc_result is not None:
        comparisons.append(("BC", bc_result))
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
