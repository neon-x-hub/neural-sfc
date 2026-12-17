"""Random traversal baselines (permuted grid and i.i.d. uniform)."""

from __future__ import annotations

import numpy as np


def random_grid_traversal(
    grid_size: int,
    dim: int = 2,
    seed: int = 0,
    center_cells: bool = True,
) -> np.ndarray:
    """Return a uniformly random permutation of all `grid_size^dim` cell centers."""
    rng = np.random.default_rng(seed)
    axes = [np.arange(grid_size, dtype=np.int64) for _ in range(dim)]
    mesh = np.meshgrid(*axes, indexing="ij")
    coords = np.stack([m.reshape(-1) for m in mesh], axis=-1).astype(np.float64)
    perm = rng.permutation(len(coords))
    coords = coords[perm]
    if center_cells:
        return (coords + 0.5) / float(grid_size)
    return coords / float(grid_size - 1)


def random_uniform_traversal(num_points: int, dim: int = 2, seed: int = 0) -> np.ndarray:
    """Return `num_points` i.i.d. uniform points in `[0, 1]^dim`."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=(num_points, dim))
