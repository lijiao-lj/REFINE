"""Dynamic normalisation and decoder blocks for M3T-HG V25.7."""
from __future__ import annotations

import math
import torch
import torch.nn as nn


class DynamicRevIN(nn.Module):
    """Normal-anchored reversible normalisation for dynamic channel counts.

    With normal reference statistics (mu_N, sigma_N), the effective statistics are

        mu*        = (1-rho) mu_N + rho mu_W
        log sigma* = (1-rho) log sigma_N + rho log sigma_W,

    where rho controls how much current-window adaptation is allowed.  This keeps
    domain adaptation while preventing a test anomaly from fully normalising itself
    away.  Before a normal reference is available, the legacy partial-window form is
    retained as a safe bootstrap fallback.
    """

    def __init__(self, eps: float = 1e-5, strength: float = 0.30):
        super().__init__()
        self.eps = float(eps)
        self.strength = float(strength)
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError("revin strength/window blend must be in [0,1]")

    def normalize(self, x: torch.Tensor, normal_stats=None):
        mean_w = x.mean(dim=1, keepdim=True)
        std_w = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
        rho = self.strength

        if normal_stats is None:
            # Bootstrap fallback used only before strict TRAIN anchors are fitted.
            scale = (1.0 - rho) + rho * std_w
            mean_star = rho * mean_w
        else:
            mean_n, std_n = normal_stats
            mean_n = torch.as_tensor(mean_n, device=x.device, dtype=x.dtype)
            std_n = torch.as_tensor(std_n, device=x.device, dtype=x.dtype).clamp_min(self.eps)
            if mean_n.dim() == 1:
                mean_n = mean_n.view(1, 1, -1)
            elif mean_n.dim() == 2:
                mean_n = mean_n.unsqueeze(0)
            if std_n.dim() == 1:
                std_n = std_n.view(1, 1, -1)
            elif std_n.dim() == 2:
                std_n = std_n.unsqueeze(0)
            if mean_n.size(-1) != x.size(-1) or std_n.size(-1) != x.size(-1):
                raise ValueError(
                    f"normal RevIN channel mismatch: x={x.size(-1)} mean={mean_n.size(-1)} std={std_n.size(-1)}"
                )
            mean_star = (1.0 - rho) * mean_n + rho * mean_w
            log_std = (1.0 - rho) * torch.log(std_n) + rho * torch.log(std_w.clamp_min(self.eps))
            scale = torch.exp(log_std).clamp_min(self.eps)

        return (x - mean_star) / scale, (mean_star, scale)

    @staticmethod
    def denormalize(x: torch.Tensor, stats):
        mean, scale = stats
        return x * scale + mean


class DynamicConditionalDecoder(nn.Module):
    """Reconstruct an arbitrary current channel count from time/channel tokens."""

    def __init__(self, latent_dim: int, channel_dim: int, hidden: int = 128):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.time_proj = nn.Sequential(
            nn.LayerNorm(latent_dim), nn.Linear(latent_dim, hidden), nn.GELU(), nn.Linear(hidden, latent_dim)
        )
        self.channel_proj = nn.Sequential(
            nn.LayerNorm(channel_dim), nn.Linear(channel_dim, hidden), nn.GELU(), nn.Linear(hidden, latent_dim)
        )
        self.time_bias = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, 1))
        self.channel_bias = nn.Sequential(nn.LayerNorm(channel_dim), nn.Linear(channel_dim, 1))
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, latent: torch.Tensor, channel_tokens: torch.Tensor) -> torch.Tensor:
        z = self.time_proj(latent)
        c = self.channel_proj(channel_tokens)
        interaction = torch.einsum("btd,bcd->btc", z, c) / math.sqrt(max(1, self.latent_dim))
        return self.scale * interaction + self.time_bias(latent) + self.channel_bias(channel_tokens).transpose(1, 2)
