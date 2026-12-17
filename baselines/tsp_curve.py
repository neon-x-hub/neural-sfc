"""Open Traveling Salesman Path (Nearest-Neighbor + 2-opt) baseline over N target points."""

from __future__ import annotations

import numpy as np


def fit_tsp_path(
    points: np.ndarray,
    max_2opt_passes: int = 40,
) -> np.ndarray:
    """Order an arbitrary point set `(N, dim)` into a short continuous open path via NN + 2-opt."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n <= 2:
        return pts.copy()

    # Pairwise Euclidean distance matrix (for N~1024 this is ~8 MB)
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))

    # Nearest-neighbor initialization starting from bottom-left-most point
    start = int(np.argmin(np.sum(pts, axis=1)))
    visited = np.zeros(n, dtype=bool)
    order = np.empty(n, dtype=np.int64)
    curr = start
    visited[curr] = True
    order[0] = curr

    for idx in range(1, n):
        d_row = dist[curr].copy()
        d_row[visited] = np.inf
        nxt = int(np.argmin(d_row))
        order[idx] = nxt
        visited[nxt] = True
        curr = nxt

    # Fast open-path 2-opt local search
    for _ in range(max_2opt_passes):
        improved = False
        for i in range(n - 2):
            a, b = order[i], order[i + 1]
            d_ab = dist[a, b]
            # Vectorized candidate check for j in [i+2, n-1]
            c = order[i + 2 : n - 1]
            d = order[i + 3 : n]
            if len(c) > 0:
                gain = (d_ab + dist[c, d]) - (dist[a, c] + dist[b, d])
                best_k = int(np.argmax(gain))
                if gain[best_k] > 1e-12:
                    j = i + 2 + best_k
                    order[i + 1 : j + 1] = order[i + 1 : j + 1][::-1]
                    improved = True
                    continue
            # Also check reversing suffix [i+1 .. n-1] (open path end move)
            last = order[n - 1]
            if dist[a, last] + 1e-12 < d_ab:
                order[i + 1 :] = order[i + 1 :][::-1]
                improved = True
        if not improved:
            break

    return pts[order]
