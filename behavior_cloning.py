"""Behavior-cloning warm start from the cascaded PD reference controller."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from controller_baselines import PositionPDController


def behavior_clone(
    agent,
    env,
    episodes: int,
    seed_start: int = 50_000,
    epochs: int = 50,
    minibatch_size: int = 256,
    learning_rate: float = 1e-3,
    dagger_iterations: int = 3,
    dagger_episodes: int = 20,
    curriculum_level: int = 1,
) -> dict:
    """Fit the actor to PD actions, then correct covariate shift with DAgger."""
    if episodes < 1 or epochs < 1:
        raise ValueError("episodes and epochs must be positive")
    if dagger_iterations < 0 or dagger_episodes < 1:
        raise ValueError("dagger_iterations must be nonnegative and dagger_episodes positive")

    if hasattr(env, "set_curriculum_level"):
        env.set_curriculum_level(curriculum_level)
    teacher = PositionPDController(env)
    observations, target_latents = [], []
    teacher_successes, episode_lengths = [], []

    def label(obs):
        action = teacher(obs)
        normalized = (action - agent.action_center) / agent.action_scale
        normalized = np.clip(normalized, -0.995, 0.995)
        observations.append(agent.features(obs))
        target_latents.append(np.arctanh(normalized).astype(np.float32))
        return action

    def summarize_episode(obs, terminated):
        position_error = float(np.linalg.norm(obs[:3] - env.target_pos))
        speed = float(np.linalg.norm(obs[6:9]))
        attitude = float(np.linalg.norm(obs[3:6]))
        teacher_successes.append(
            not terminated and position_error < 0.5 and speed < 0.5 and attitude < 0.25
        )
        episode_lengths.append(env._step_count)

    def fit_actor(fit_epochs):
        obs_tensor = torch.as_tensor(np.asarray(observations), device=agent.device)
        latent_tensor = torch.as_tensor(np.asarray(target_latents), device=agent.device)
        batch_size = min(minibatch_size, len(observations))
        losses = []
        for _ in range(fit_epochs):
            permutation = torch.randperm(len(observations), device=agent.device)
            epoch_losses = []
            for start in range(0, len(observations), batch_size):
                indices = permutation[start:start + batch_size]
                prediction = agent.model.actor(obs_tensor[indices])
                loss = F.mse_loss(prediction, latent_tensor[indices])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.model.actor.parameters(), 1.0)
                optimizer.step()
                epoch_losses.append(float(loss.detach().cpu()))
            losses.append(float(np.mean(epoch_losses)))
        return losses[-1]

    optimizer = torch.optim.Adam(agent.model.actor.parameters(), lr=learning_rate)
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed_start + episode)
        done = False
        while not done:
            label(obs)
            teacher_action = teacher(obs)
            obs, _, terminated, truncated, _ = env.step(teacher_action)
            done = terminated or truncated
        summarize_episode(obs, terminated)

    final_actor_mse = fit_actor(epochs)
    dagger_successes = []
    beta_schedule = (0.5, 0.25, 0.0)
    for iteration in range(dagger_iterations):
        teacher_mix = beta_schedule[min(iteration, len(beta_schedule) - 1)]
        successes_before = len(teacher_successes)
        for episode in range(dagger_episodes):
            episode_seed = seed_start + episodes + iteration * dagger_episodes + episode
            obs, _ = env.reset(seed=episode_seed)
            done = False
            while not done:
                teacher_action = label(obs)
                student_action = agent.predict(obs, deterministic=True)
                action = teacher_mix * teacher_action + (1.0 - teacher_mix) * student_action
                obs, _, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
            summarize_episode(obs, terminated)
        dagger_successes.append(float(np.mean(teacher_successes[successes_before:])))
        final_actor_mse = fit_actor(max(1, epochs // 2))

    with torch.no_grad():
        # PD labels are deterministic; smaller exploration noise limits damage
        # while PPO fine-tunes the already stable behavior.
        target_std = np.array([0.10, 0.08, 0.08, 0.08], dtype=np.float32)
        agent.model.log_std.copy_(torch.as_tensor(np.log(target_std), device=agent.device))

    return {
        "method": "PD behavior cloning followed by DAgger with teacher/student action mixtures",
        "teacher": "cascaded position-attitude PD",
        "training_episodes": episodes,
        "training_steps": len(observations),
        "training_seed_start": seed_start,
        "curriculum_level": curriculum_level,
        "epochs": epochs,
        "dagger_iterations": dagger_iterations,
        "dagger_episodes_per_iteration": dagger_episodes,
        "dagger_success_rates": dagger_successes,
        "mean_teacher_or_mixture_success_rate": float(np.mean(teacher_successes)),
        "mean_episode_length": float(np.mean(episode_lengths)),
        "final_actor_mse": final_actor_mse,
    }
