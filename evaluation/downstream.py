"""Downstream application metrics: spatial range-query indexing and non-convex toolpath crossings."""

from __future__ import annotations

from typing import Callable
import numpy as np


def compute_range_query_metrics(
    points: np.ndarray,
    query_centers: np.ndarray,
    radius: float = 0.08,
    window_frac: float = 0.05,
) -> dict[str, float]:
    """Measure spatial-index cache/seek locality and 1D-interval compactness.

    1. **2D Range-Query Seek Count:** For each query ball `B(c, r)`, count how many
       contiguous index runs `[i_start, i_end]` in the 1D ordering are required to retrieve
       all points inside `B(c, r)` (fewer runs = fewer disk seeks / higher cache locality).
    2. **1D Window Diameter:** Mean spatial diameter of contiguous 1D slices `[u, u+w]`.
    """
    n_pts = len(points)
    runs_list = []
    span_list = []

    for center in query_centers:
        dists = np.linalg.norm(points - center[None, :], axis=-1)
        hits = np.flatnonzero(dists <= radius)
        if len(hits) == 0:
            continue
        # Count contiguous index runs in hits
        num_runs = 1 + int(np.sum(np.diff(hits) > 1))
        runs_list.append(num_runs)
        span_list.append(float(len(hits)) / float(hits[-1] - hits[0] + 1))

    # 1D contiguous window spatial compactness
    win_len = max(2, int(round(window_frac * n_pts)))
    stride = max(1, win_len // 2)
    win_diams = []
    for start in range(0, n_pts - win_len + 1, stride):
        seg = points[start : start + win_len]
        bbox = np.max(seg, axis=0) - np.min(seg, axis=0)
        win_diams.append(float(np.linalg.norm(bbox)))

    return {
        "rq_mean_runs": float(np.mean(runs_list)) if runs_list else float("nan"),
        "rq_p95_runs": float(np.quantile(runs_list, 0.95)) if runs_list else float("nan"),
        "rq_span_purity": float(np.mean(span_list)) if span_list else float("nan"),
        "win_mean_diam": float(np.mean(win_diams)) if win_diams else float("nan"),
    }


def compute_toolpath_metrics(
    points: np.ndarray,
    domain_mask: Callable[[np.ndarray], np.ndarray],
    subsamples: int = 16,
) -> dict[str, float]:
    """Measure non-convex toolpath feasibility (void/obstacle travel crossings).

    Samples `subsamples` points along each consecutive segment `(p_i, p_{i+1})`.
    A segment is counted as a void crossing if any interior sample leaves `domain_mask`.
    """
    p0 = points[:-1]
    p1 = points[1:]
    seg_lens = np.linalg.norm(p1 - p0, axis=-1)

    alphas = np.linspace(0.0, 1.0, subsamples, dtype=np.float64)[None, :, None]
    interp = p0[:, None, :] * (1.0 - alphas) + p1[:, None, :] * alphas  # (N-1, S, dim)
    flat_valid = domain_mask(interp.reshape(-1, points.shape[1])).reshape(len(p0), subsamples)
    segment_valid = np.all(flat_valid, axis=1)
    crossings = ~segment_valid

    return {
        "void_crossings": float(np.sum(crossings)),
        "void_crossing_pct": 100.0 * float(np.mean(crossings)),
        "void_travel_length": float(np.sum(seg_lens[crossings])),
    }
