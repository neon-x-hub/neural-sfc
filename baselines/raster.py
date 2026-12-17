"""Raster (row-major) and snake (boustrophedon) baseline traversals."""

from __future__ import annotations

import numpy as np


def raster_curve(
    grid_size: int,
    dim: int = 2,
    snake: bool = False,
    center_cells: bool = True,
) -> np.ndarray:
    """Generate an n-D raster or boustrophedon (snake) grid traversal in `[0, 1]^dim`."""
    if grid_size < 2:
        raise ValueError(f"grid_size must be >= 2, got {grid_size}")
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")

    axes = [np.arange(grid_size, dtype=np.int64) for _ in range(dim)]
    mesh = np.meshgrid(*axes, indexing="ij")
    coords = np.stack([m.reshape(-1) for m in mesh], axis=-1)

    if snake and dim >= 2:
        # Flip coordinate d whenever the parity of preceding coordinates is odd.
        for d in range(1, dim):
            parity = np.sum(coords[:, :d], axis=1) % 2 == 1
            coords[parity, d] = (grid_size - 1) - coords[parity, d]

    coords_f = coords.astype(np.float64)
    if center_cells:
        return (coords_f + 0.5) / float(grid_size)
    return coords_f / float(grid_size - 1)
