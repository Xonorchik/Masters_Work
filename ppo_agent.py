"""Small, readable PPO implementation for continuous quadcopter controls."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 0.5
    update_epochs: int = 10
    minibatch_size: int = 256
    hidden_size: int = 128


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_size: int = 128):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        initial_log_std = np.full(action_dim, -1.8, dtype=np.float32)
        if action_dim:
            initial_log_std[0] = -1.4
        self.log_std = nn.Parameter(torch.as_tensor(initial_log_std))

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def distribution(self, obs: torch.Tensor) -> Normal:
        mean = self.actor(obs)
        std = self.log_std.exp().expand_as(mean)
        return Normal(mean, std)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


class PPOAgent:
    """PPO with a tanh-squashed Gaussian policy and bounded Box actions."""

    def __init__(self, env, config: PPOConfig | None = None, device: str = "cpu"):
        self.config = config or PPOConfig()
        self.device = torch.device(device)
        self.task_name = getattr(env, "task_name", "full_state")
        self.obs_high = np.asarray(env.observation_space.high, dtype=np.float32)
        self.obs_high = np.maximum(self.obs_high, 1e-6)
        self.target_pos = np.asarray(env.target_pos, dtype=np.float32)
        self.action_low = np.asarray(env.action_space.low, dtype=np.float32)
        self.action_high = np.asarray(env.action_space.high, dtype=np.float32)
        self.action_center = (self.action_low + self.action_high) / 2
        self.action_scale = (self.action_high - self.action_low) / 2
        self.action_center_tensor = torch.as_tensor(self.action_center, device=self.device)
        self.action_scale_tensor = torch.as_tensor(self.action_scale, device=self.device)
        self.model = ActorCritic(
            env.observation_space.shape[0], env.action_space.shape[0],
            self.config.hidden_size,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)

    def features(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).copy()
        x[:3] -= self.target_pos
        return np.clip(x / self.obs_high, -5.0, 5.0)

    def _tensor(self, obs: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(self.features(obs), dtype=torch.float32, device=self.device)

    @staticmethod
    def _log_prob(distribution: Normal, latent: torch.Tensor) -> torch.Tensor:
        squashed = torch.tanh(latent)
        correction = torch.log(1.0 - squashed.square() + 1e-6)
        return (distribution.log_prob(latent) - correction).sum(dim=-1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False):
        x = self._tensor(obs)
        distribution = self.model.distribution(x)
        latent = distribution.mean if deterministic else distribution.sample()
        normalized_action = torch.tanh(latent)
        action = self.action_center_tensor + self.action_scale_tensor * normalized_action
        log_prob = self._log_prob(distribution, latent)
        value = self.model.value(x)
        return (
            action.cpu().numpy().astype(np.float32),
            latent.cpu().numpy().astype(np.float32),
            float(log_prob.cpu()),
            float(value.cpu()),
        )

    @torch.no_grad()
    def predict(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        return self.act(obs, deterministic=deterministic)[0]

    def evaluate_latent(self, obs: torch.Tensor, latent: torch.Tensor):
        distribution = self.model.distribution(obs)
        log_prob = self._log_prob(distribution, latent)
        entropy = distribution.entropy().sum(dim=-1)
        value = self.model.value(obs)
        return log_prob, entropy, value

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "config": asdict(self.config),
                "task": self.task_name,
                "obs_high": torch.as_tensor(self.obs_high),
                "target_pos": torch.as_tensor(self.target_pos),
                "action_low": torch.as_tensor(self.action_low),
                "action_high": torch.as_tensor(self.action_high),
            },
            path,
        )

    def load(self, path: str | Path, load_optimizer: bool = False) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model"])
        if load_optimizer and "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
