"""Empirical fill distance metric for spatial coverage."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def build_eval_grid(grid_size: int = 128, dim: int = 2, domain_mask=None) -> np.ndarray:
    """Build a uniform cell-center evaluation grid in `[0, 1]^dim` (optionally masked)."""
    if dim <= 3:
        axes = [np.linspace(0.5 / grid_size, 1.0 - 0.5 / grid_size, grid_size) for _ in range(dim)]
        mesh = np.meshgrid(*axes, indexing="ij")
        pts = np.stack([m.reshape(-1) for m in mesh], axis=-1)
    else:
        # For dim >= 4, dense Cartesian grid is exponential; use Halton/uniform dense probe
        rng = np.random.default_rng(12345)
        pts = rng.uniform(0.0, 1.0, size=(min(grid_size**2, 20000), dim))

    if domain_mask is not None:
        pts = pts[domain_mask(pts)]
    return pts


def compute_fill_distance(
    points: np.ndarray,
    eval_grid_size: int = 128,
    domain_mask=None,
) -> dict[str, float]:
    """Estimate empirical fill distance `h(P, Omega) = sup_{x in Omega} min_{p in P} ||x - p||`."""
    dim = points.shape[1]
    probe = build_eval_grid(grid_size=eval_grid_size, dim=dim, domain_mask=domain_mask)
    tree = cKDTree(points)
    dists, _ = tree.query(probe, k=1)
    return {
        "fill_distance_max": float(np.max(dists)),
        "fill_distance_mean": float(np.mean(dists)),
        "fill_distance_p95": float(np.quantile(dists, 0.95)),
    }
