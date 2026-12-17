"""Multiscale locality regularization in the pre-saturation scaling regime."""

from __future__ import annotations

import math
import torch
import torch.nn as nn


def multiscale_loss(
    model: nn.Module,
    dim: int,
    min_delta: float = 1e-3,
    max_delta: float = 0.1,
    num_scales: int = 8,
    batch_pairs: int = 1024,
    mode: str = "var_log",
    eps_log: float = 1e-4,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Evaluate multiscale locality objective across log-spaced parameter offsets.

    Modes:
    - `var_log`: `Var_j(log(s_j + eps_log))` where `s_j = E[||f(u+d_j)-f(u)||] / d_j^(1/dim)`.
    - `energy`: mean over scales of `E[||f(u+d_j)-f(u)||^2] / d_j^(2/dim)`.
    """
    deltas = torch.logspace(
        math.log10(min_delta),
        math.log10(max_delta),
        steps=num_scales,
        device=device,
    )

    # Sample u in [0, 1 - delta_j] for all scales in one vectorized forward pass
    u_base = torch.rand(num_scales, batch_pairs, 1, device=device) * (1.0 - deltas.view(-1, 1, 1))
    u_shift = u_base + deltas.view(-1, 1, 1)

    flat_inputs = torch.cat([u_base.reshape(-1, 1), u_shift.reshape(-1, 1)], dim=0)
    flat_outputs = model(flat_inputs)
    half = num_scales * batch_pairs
    p1 = flat_outputs[:half].view(num_scales, batch_pairs, dim)
    p2 = flat_outputs[half:].view(num_scales, batch_pairs, dim)
    diff_sq = (p2 - p1).pow(2).sum(dim=-1)

    if mode == "var_log":
        dists = torch.sqrt(diff_sq + 1e-12).mean(dim=1)  # (num_scales,)
        s_j = dists / deltas.pow(1.0 / float(dim))
        return torch.var(torch.log(s_j + eps_log), unbiased=False)
    if mode == "energy":
        scale_energy = diff_sq.mean(dim=1) / deltas.pow(2.0 / float(dim))
        return scale_energy.mean()

    raise ValueError(f"Unknown multiscale mode: {mode!r}")
