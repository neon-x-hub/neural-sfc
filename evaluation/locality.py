"""Multiscale forward locality and spatial-neighbor inverse locality metrics."""

from __future__ import annotations

import numpy as np


def compute_multiscale_locality(
    points: np.ndarray,
    deltas: np.ndarray | None = None,
    fit_range: tuple[float, float] = (1e-3, 0.1),
) -> dict[str, object]:
    """Compute `D(delta) = E_u[||f(u+delta) - f(u)||]` and fit log-log exponent alpha.

    Expects `points` ordered uniformly along `u in [0, 1]`.
    """
    n_pts, dim = points.shape
    if deltas is None:
        min_d = max(1.0 / max(n_pts - 1, 1), 1e-3)
        deltas = np.geomspace(min_d, 0.4, num=16)

    valid_deltas = []
    mean_dists = []
    rms_dists = []

    for delta in deltas:
        step = int(round(float(delta) * (n_pts - 1)))
        step = max(step, 1)
        if step >= n_pts:
            continue
        actual_delta = step / float(n_pts - 1)
        if valid_deltas and abs(actual_delta - valid_deltas[-1]) < 1e-12:
            continue
        diffs = points[step:] - points[:-step]
        norms = np.linalg.norm(diffs, axis=-1)
        valid_deltas.append(actual_delta)
        mean_dists.append(float(np.mean(norms)))
        rms_dists.append(float(np.sqrt(np.mean(norms**2))))

    d_arr = np.asarray(valid_deltas, dtype=np.float64)
    m_arr = np.asarray(mean_dists, dtype=np.float64)
    r_arr = np.asarray(rms_dists, dtype=np.float64)

    # Fit log(D(delta)) = alpha * log(delta) + c within pre-saturation window
    lo, hi = fit_range
    mask = (d_arr >= lo) & (d_arr <= hi) & (m_arr > 0)
    if np.sum(mask) < 2:
        mask = (d_arr <= 0.15) & (m_arr > 0)
    if np.sum(mask) >= 2:
        slope, intercept = np.polyfit(np.log(d_arr[mask]), np.log(m_arr[mask]), 1)
        alpha = float(slope)
        fit_r2 = float(
            1.0
            - np.sum((np.log(m_arr[mask]) - (slope * np.log(d_arr[mask]) + intercept)) ** 2)
            / max(np.sum((np.log(m_arr[mask]) - np.mean(np.log(m_arr[mask]))) ** 2), 1e-12)
        )
    else:
        alpha = float("nan")
        fit_r2 = float("nan")

    return {
        "deltas": d_arr,
        "mean_dists": m_arr,
        "rms_dists": r_arr,
        "locality_alpha": alpha,
        "locality_alpha_target": 1.0 / dim,
        "locality_r2": fit_r2,
    }


def compute_inverse_locality(points: np.ndarray, grid_size: int = 32) -> dict[str, float]:
    """Measure average normalized parameter gap between spatially adjacent grid cells.

    For each occupied cell `c`, let `u(c) in [0, 1]` be the mean normalized traversal index
    of points inside `c`. Over all 4/2n-connected occupied neighbor pairs `(c_a, c_b)`,
    report mean and 95th-percentile `|u(c_a) - u(c_b)|` and index gap `|idx_a - idx_b|`.
    """
    n_pts, dim = points.shape
    clipped = np.clip(points, 0.0, 1.0 - 1e-9)
    cell_coords = np.floor(clipped * grid_size).astype(np.int64)
    u_vals = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)

    cell_sums: dict[tuple[int, ...], float] = {}
    cell_counts: dict[tuple[int, ...], int] = {}
    for idx in range(n_pts):
        key = tuple(int(v) for v in cell_coords[idx])
        cell_sums[key] = cell_sums.get(key, 0.0) + float(u_vals[idx])
        cell_counts[key] = cell_counts.get(key, 0) + 1

    cell_mean_u = {k: cell_sums[k] / cell_counts[k] for k in cell_sums}

    gaps = []
    for key, u_a in cell_mean_u.items():
        for axis in range(dim):
            if key[axis] + 1 < grid_size:
                nbr = list(key)
                nbr[axis] += 1
                nbr_key = tuple(nbr)
                if nbr_key in cell_mean_u:
                    gaps.append(abs(u_a - cell_mean_u[nbr_key]))

    if not gaps:
        return {
            "inv_loc_mean_u_gap": float("nan"),
            "inv_loc_p95_u_gap": float("nan"),
            "inv_loc_max_u_gap": float("nan"),
            "inv_loc_mean_idx_gap": float("nan"),
        }

    gaps_arr = np.asarray(gaps, dtype=np.float64)
    return {
        "inv_loc_mean_u_gap": float(np.mean(gaps_arr)),
        "inv_loc_p95_u_gap": float(np.quantile(gaps_arr, 0.95)),
        "inv_loc_max_u_gap": float(np.max(gaps_arr)),
        "inv_loc_mean_idx_gap": float(np.mean(gaps_arr) * max(n_pts - 1, 1)),
    }
