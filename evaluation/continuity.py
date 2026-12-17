"""Continuity and constant-speed traversal metrics."""

from __future__ import annotations

import numpy as np


def compute_continuity_metrics(points: np.ndarray) -> dict[str, float]:
    """Compute consecutive-point jump statistics for an ordered curve `(N, dim)`."""
    if points.ndim != 2 or points.shape[0] < 2:
        raise ValueError(f"Expected points of shape (N>=2, dim), got {points.shape}")

    diffs = points[1:] - points[:-1]
    dists = np.linalg.norm(diffs, axis=-1)

    j_mean = float(np.mean(dists))
    j_std = float(np.std(dists))
    return {
        "j_mean": j_mean,
        "j_std": j_std,
        "j_cv": float(j_std / max(j_mean, 1e-12)),
        "j_median": float(np.median(dists)),
        "j_95": float(np.quantile(dists, 0.95)),
        "j_99": float(np.quantile(dists, 0.99)),
        "j_max": float(np.max(dists)),
        "l_curve": float(np.sum(dists)),
    }


def step_distances(points: np.ndarray) -> np.ndarray:
    """Return consecutive Euclidean step lengths of shape `(N - 1,)`."""
    return np.linalg.norm(points[1:] - points[:-1], axis=-1)
