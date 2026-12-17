"""Unified evaluation harness for classical curves and learned models."""

from __future__ import annotations

import numpy as np

from evaluation.continuity import compute_continuity_metrics
from evaluation.distribution import compute_occupancy_metrics, compute_sinkhorn_eval
from evaluation.fill_distance import compute_fill_distance
from evaluation.locality import compute_inverse_locality, compute_multiscale_locality


def evaluate_traversal(
    points: np.ndarray,
    reference: np.ndarray | None = None,
    grid_size: int = 32,
    fill_grid_size: int = 128,
    sinkhorn_eps: float = 0.01,
    sinkhorn_max_samples: int = 2048,
    domain_mask=None,
    seed: int = 0,
) -> tuple[dict[str, float], dict[str, object]]:
    """Run full quantitative evaluation on an ordered point sequence `(N, dim)`."""
    n_pts, dim = points.shape
    if reference is None:
        rng = np.random.default_rng(seed)
        reference = rng.uniform(0.0, 1.0, size=(min(max(n_pts, 1024), sinkhorn_max_samples), dim))

    cont = compute_continuity_metrics(points)
    occ = compute_occupancy_metrics(points, grid_size=grid_size)
    fill = compute_fill_distance(points, eval_grid_size=fill_grid_size, domain_mask=domain_mask)
    inv_loc = compute_inverse_locality(points, grid_size=grid_size)
    ms = compute_multiscale_locality(points)
    sinkhorn_val = compute_sinkhorn_eval(
        points,
        reference,
        eps=sinkhorn_eps,
        max_samples=sinkhorn_max_samples,
        seed=seed,
    )

    metrics: dict[str, float] = {
        "n_points": float(n_pts),
        "sinkhorn": sinkhorn_val,
        **occ,
        **cont,
        **fill,
        "locality_alpha": float(ms["locality_alpha"]),
        "locality_r2": float(ms["locality_r2"]),
        **inv_loc,
    }
    return metrics, ms
