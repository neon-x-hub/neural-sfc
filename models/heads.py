"""Output head parameterizations for bounded `[0, 1]^n` spatial mappings."""

from __future__ import annotations

import torch
import torch.nn as nn


class OutputHead(nn.Module):
    """Maps unconstrained network logits to spatial coordinates."""

    def __init__(self, head_type: str = "linear") -> None:
        super().__init__()
        if head_type not in {"linear", "scaled_tanh", "sigmoid"}:
            raise ValueError(f"Unsupported head_type={head_type!r}")
        self.head_type = head_type

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.head_type == "linear":
            return x
        if self.head_type == "scaled_tanh":
            return 0.5 + 0.55 * torch.tanh(x)
        return torch.sigmoid(x)
