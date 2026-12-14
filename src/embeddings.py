import math

import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    """Maps scalar timesteps (B,) to sinusoidal embeddings projected via a 2-layer MLP."""

    def __init__(self, time_dim: int):
        super().__init__()
        self.time_dim = time_dim
        self.mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.time_dim // 2
        exponent = -math.log(10000.0) * torch.arange(
            half_dim, device=timesteps.device, dtype=torch.float32
        ) / max(half_dim - 1, 1)
        freqs = torch.exp(exponent)
        args = timesteps[:, None].float() * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)