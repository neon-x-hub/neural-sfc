"""Consecutive-point continuity / constant-speed regularization."""

from __future__ import annotations

import torch


def continuity_loss(
    points: torch.Tensor,
    dim: int | None = None,
    normalize: bool = True,
) -> torch.Tensor:
    """Compute mean squared consecutive step distance along ordered points `(N, dim)`.

    When `normalize=True`, scales by `N^(2/dim)` so an ideal constant-speed
    space-filling step `d_i ~ N^(-1/dim)` has O(1) loss regardless of `N`.
    """
    n_pts, d = points.shape
    dim_val = dim if dim is not None else d
    diffs = points[1:] - points[:-1]
    sq_step = diffs.pow(2).sum(dim=-1).mean()
    if normalize:
        sq_step = sq_step * (float(n_pts) ** (2.0 / float(dim_val)))
    return sq_step
