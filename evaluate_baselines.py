"""Reproduce the open-loop and cascaded-PD reference comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from controller_baselines import PositionPDController
from quadcopter_env import QuadcopterEnv
from rl_utils import evaluate_policy
from tasks import AltitudeControlEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20_000)
    parser.add_argument("--task", choices=("altitude", "full_state"), default="full_state")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    env_factory = AltitudeControlEnv if args.task == "altitude" else QuadcopterEnv
    env = env_factory()
    hover_action = (
        np.array([env.hover_thrust], dtype=np.float32)
        if args.task == "altitude"
        else np.array([env.hover_thrust, 0.0, 0.0, 0.0], dtype=np.float32)
    )
    open_loop = evaluate_policy(
        env_factory,
        lambda _obs: hover_action,
        episodes=args.episodes,
        seed_start=args.seed,
    )
    pd_result = None
    if args.task == "full_state":
        pd_controller = PositionPDController(env)
        pd_result = evaluate_policy(
            env_factory,
            pd_controller,
            episodes=args.episodes,
            seed_start=args.seed,
        )
    report = {
        "task": args.task,
        "seed_start": args.seed,
        "success_definition": (
            "reaches the 500-step limit; final position error < 0.5 m, linear speed norm < 0.5 m/s, "
            "and Euler-angle norm < 0.25 rad"
        ),
        "open_loop_hover": open_loop,
        "cascaded_position_pd": pd_result,
    }
    output = args.output or Path("outputs") / args.task / "baselines.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved baseline comparison to {output.resolve()}")
    env.close()


if __name__ == "__main__":
    main()
