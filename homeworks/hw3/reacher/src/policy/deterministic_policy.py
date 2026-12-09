"""Deterministic MLP policy: observation -> action in [-1, 1]."""

import numpy as np
import torch
import torch.nn as nn

from src.utils.config import PolicyConfig


class DeterministicPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, cfg: PolicyConfig | None = None):
        super().__init__()
        cfg = cfg or PolicyConfig()
        self.obs_dim, self.act_dim = obs_dim, act_dim
        layers, in_dim = [], obs_dim
        for h in cfg.hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.SiLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, act_dim))
        self.net = nn.Sequential(*layers)
        with torch.no_grad():  # an untrained policy acts near zero
            self.net[-1].weight.mul_(cfg.final_scale)
            self.net[-1].bias.zero_()
        # observations are standardised with fixed statistics (set once, from data)
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

    def set_normalizer(self, obs: np.ndarray) -> None:
        flat = obs.reshape(-1, self.obs_dim)
        self.obs_mean.copy_(torch.as_tensor(flat.mean(0), dtype=torch.float32))
        self.obs_std.copy_(torch.as_tensor(flat.std(0) + 1e-6, dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net((obs - self.obs_mean) / self.obs_std))

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        """numpy in, numpy out. obs (..., obs_dim) -> actions (..., act_dim)."""
        return self(torch.as_tensor(obs, dtype=torch.float32)).double().numpy()
