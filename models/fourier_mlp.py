"""Fourier-feature MLP mapping `f_theta: [0, 1] -> R^n` to overcome spectral bias."""

from __future__ import annotations

import math
import torch
import torch.nn as nn

from models.heads import OutputHead
from models.mlp import _make_activation


class FourierFeatures(nn.Module):
    """Encodes scalar `u in [0, 1]` with dyadic or Gaussian Fourier basis functions."""

    def __init__(
        self,
        num_bands: int = 8,
        feature_type: str = "dyadic",
        scale: float = 8.0,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.feature_type = feature_type

        if feature_type == "dyadic":
            freqs = (2.0 ** torch.arange(num_bands, dtype=torch.float32)) * math.pi
        elif feature_type == "gaussian":
            freqs = torch.randn(num_bands, dtype=torch.float32) * (2.0 * math.pi * scale)
        else:
            raise ValueError(f"Unsupported fourier_type={feature_type!r}")

        self.register_buffer("freqs", freqs)
        self.out_dim = 1 + 2 * num_bands

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        if u.ndim == 1:
            u = u.unsqueeze(-1)
        angles = u * self.freqs.unsqueeze(0)
        return torch.cat([u, torch.sin(angles), torch.cos(angles)], dim=-1)


class FourierMLP(nn.Module):
    """Fourier-encoded MLP for high-frequency continuous space-filling curves."""

    def __init__(
        self,
        out_dim: int = 2,
        hidden_dim: int = 256,
        num_layers: int = 4,
        activation: str = "gelu",
        head_type: str = "linear",
        num_bands: int = 8,
        fourier_type: str = "dyadic",
        fourier_scale: float = 8.0,
    ) -> None:
        super().__init__()
        self.encoding = FourierFeatures(
            num_bands=num_bands,
            feature_type=fourier_type,
            scale=fourier_scale,
        )
        layers: list[nn.Module] = [
            nn.Linear(self.encoding.out_dim, hidden_dim),
            _make_activation(activation),
        ]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), _make_activation(activation)])
        layers.append(nn.Linear(hidden_dim, out_dim))

        self.net = nn.Sequential(*layers)
        self.head = OutputHead(head_type)

        last_linear = self.net[-1]
        if isinstance(last_linear, nn.Linear) and head_type == "linear":
            nn.init.constant_(last_linear.bias, 0.5)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        if u.ndim == 1:
            u = u.unsqueeze(-1)
        return self.head(self.net(self.encoding(u)))
