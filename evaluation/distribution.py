"""Spatial distribution matching and grid occupancy metrics."""

from __future__ import annotations

import numpy as np
import torch

from losses.distribution import sinkhorn_divergence


def compute_occupancy_metrics(points: np.ndarray, grid_size: int = 32) -> dict[str, float]:
    """Compute spatial cell occupancy statistics on a `grid_size^dim` partition."""
    n_pts, dim = points.shape
    clipped = np.clip(points, 0.0, 1.0 - 1e-9)
    cell_coords = np.floor(clipped * grid_size).astype(np.int64)

    # Compute flat cell index without instantiating huge dense arrays for dim >= 4
    strides = grid_size ** np.arange(dim - 1, -1, -1, dtype=np.int64)
    flat_idx = np.sum(cell_coords * strides, axis=1)
    total_cells = int(grid_size**dim)

    unique_cells, counts = np.unique(flat_idx, return_counts=True)
    num_occupied = len(unique_cells)
    num_empty = total_cells - num_occupied
    expected = n_pts / float(total_cells)

    # Exact variance across all total_cells including zeros
    mean_c = expected
    sum_sq = float(np.sum((counts - mean_c) ** 2)) + num_empty * (mean_c**2)
    occ_var = sum_sq / float(total_cells)

    # Total variation discrepancy on cells: 0.5 * sum |p_c - 1/C|
    probs = counts / float(n_pts)
    tv_occupied = float(np.sum(np.abs(probs - 1.0 / total_cells)))
    tv_empty = num_empty * (1.0 / total_cells)
    cell_tv = 0.5 * (tv_occupied + tv_empty)

    out_of_bounds = float(np.mean(np.any((points < 0.0) | (points > 1.0), axis=-1)))

    return {
        "empty_cell_pct": 100.0 * num_empty / float(total_cells),
        "occupancy_var": occ_var,
        "occupancy_norm_var": occ_var / max(expected**2, 1e-12),
        "cell_tv": cell_tv,
        "out_of_bounds_pct": 100.0 * out_of_bounds,
    }


def compute_sinkhorn_eval(
    points: np.ndarray,
    reference: np.ndarray,
    eps: float = 0.01,
    n_iters: int = 80,
    max_samples: int = 2048,
    seed: int = 0,
) -> float:
    """Evaluate debiased Sinkhorn divergence on CPU/GPU (subsampling if > `max_samples`)."""
    rng = np.random.default_rng(seed)
    p = points
    q = reference
    if len(p) > max_samples:
        p = p[rng.choice(len(p), size=max_samples, replace=False)]
    if len(q) > max_samples:
        q = q[rng.choice(len(q), size=max_samples, replace=False)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        tp = torch.tensor(p, dtype=torch.float32, device=device)
        tq = torch.tensor(q, dtype=torch.float32, device=device)
        val = sinkhorn_divergence(tp, tq, eps=eps, n_iters=n_iters, p=2)
    return float(val.item())
