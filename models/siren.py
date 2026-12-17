"""SIREN architecture with Sitzmann et al. (2020) sinusoidal initialization."""

from __future__ import annotations

import math
import torch
import torch.nn as nn

from models.heads import OutputHead


class SineLayer(nn.Module):
    """Linear layer followed by `sin(omega_0 * x)` with SIREN weight initialization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        omega_0: float = 30.0,
        is_first: bool = False,
    ) -> None:
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features)
        self._init_weights(in_features)

    def _init_weights(self, in_features: int) -> None:
        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / in_features
            else:
                bound = math.sqrt(6.0 / in_features) / self.omega_0
            self.linear.weight.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class SIREN(nn.Module):
    """Sinusoidal representation network mapping `[0, 1] -> R^n`."""

    def __init__(
        self,
        out_dim: int = 2,
        hidden_dim: int = 256,
        num_layers: int = 4,
        omega_0: float = 30.0,
        head_type: str = "linear",
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [SineLayer(1, hidden_dim, omega_0=omega_0, is_first=True)]
        for _ in range(num_layers - 1):
            layers.append(SineLayer(hidden_dim, hidden_dim, omega_0=omega_0, is_first=False))

        final = nn.Linear(hidden_dim, out_dim)
        with torch.no_grad():
            bound = math.sqrt(6.0 / hidden_dim) / omega_0
            final.weight.uniform_(-bound, bound)
            if head_type == "linear":
                final.bias.fill_(0.5)
        layers.append(final)

        self.net = nn.Sequential(*layers)
        self.head = OutputHead(head_type)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        if u.ndim == 1:
            u = u.unsqueeze(-1)
        # Map u in [0, 1] to [-1, 1] for symmetric sinusoidal phase coverage
        u_scaled = 2.0 * u - 1.0
        return self.head(self.net(u_scaled))
