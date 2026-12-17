"""Standard MLP neural mapping `f_theta: [0, 1] -> R^n`."""

from __future__ import annotations

import torch
import torch.nn as nn

from models.heads import OutputHead


def _make_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU()
    if name == "silu":
        return nn.SiLU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name!r}")


class NeuralSFCMLP(nn.Module):
    """Feedforward MLP mapping scalar `u in [0, 1]` to `n`-D coordinates."""

    def __init__(
        self,
        out_dim: int = 2,
        hidden_dim: int = 256,
        num_layers: int = 4,
        activation: str = "gelu",
        head_type: str = "linear",
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(1, hidden_dim), _make_activation(activation)]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), _make_activation(activation)])
        layers.append(nn.Linear(hidden_dim, out_dim))

        self.net = nn.Sequential(*layers)
        self.head = OutputHead(head_type)

        # Initialize final layer near domain center (0.5) when using linear/scaled_tanh
        last_linear = self.net[-1]
        if isinstance(last_linear, nn.Linear) and head_type == "linear":
            nn.init.constant_(last_linear.bias, 0.5)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        if u.ndim == 1:
            u = u.unsqueeze(-1)
        return self.head(self.net(u))
