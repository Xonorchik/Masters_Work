"""Evaluate a saved PPO checkpoint on fixed, reproducible reset seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ppo_agent import PPOAgent, PPOConfig
from quadcopter_env import QuadcopterEnv
from rl_utils import evaluate_policy
from tasks import AltitudeControlEnv, CurriculumQuadcopterEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path("outputs/altitude/quadcopter_ppo.pt"),
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20_000)
    parser.add_argument("--curriculum-level", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--output", type=Path, default=Path("outputs/evaluation_standalone.json"))
    parser.add_argument(
        "--task",
        choices=("auto", "altitude", "full_state", "full_state_curriculum"),
        default="auto",
    )
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    task = checkpoint.get("task", "full_state") if args.task == "auto" else args.task
    if task == "altitude":
        env_factory = AltitudeControlEnv
    elif task == "full_state_curriculum":
        def env_factory():
            env = CurriculumQuadcopterEnv()
            env.set_curriculum_level(args.curriculum_level)
            return env
    else:
        env_factory = QuadcopterEnv
    env = env_factory()
    agent = PPOAgent(env, config=PPOConfig())
    agent.load(args.checkpoint)
    result = evaluate_policy(
        env_factory,
        lambda obs: agent.predict(obs, deterministic=True),
        episodes=args.episodes,
        seed_start=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result["task"] = task
    if task == "full_state_curriculum":
        result["curriculum_level"] = args.curriculum_level
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved evaluation to {args.output.resolve()}")
    env.close()


if __name__ == "__main__":
    main()
