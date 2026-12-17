"""2D and n-dimensional Morton (Z-order) space-filling curve."""

from __future__ import annotations

import math
import numpy as np


def morton_grid_coords(order: int, dim: int = 2) -> np.ndarray:
    """Return integer grid coordinates of shape `(2**(order*dim), dim)` in Z-order."""
    if order < 1:
        raise ValueError(f"Morton order must be >= 1, got {order}")
    if dim < 1:
        raise ValueError(f"Dimension must be >= 1, got {dim}")

    num_points = 1 << (order * dim)
    indices = np.arange(num_points, dtype=np.int64)
    coords = np.zeros((num_points, dim), dtype=np.int64)

    for bit in range(order):
        for d in range(dim):
            src_bit = bit * dim + d
            coords[:, d] |= ((indices >> src_bit) & 1) << bit

    return coords


def morton_curve(order: int, dim: int = 2, center_cells: bool = True) -> np.ndarray:
    """Return normalized Z-order coordinates in `[0, 1]^dim`."""
    coords = morton_grid_coords(order=order, dim=dim).astype(np.float64)
    side = float(1 << order)
    if center_cells:
        return (coords + 0.5) / side
    return coords / max(side - 1.0, 1.0)


def morton_from_grid_size(grid_size: int, dim: int = 2, center_cells: bool = True) -> np.ndarray:
    """Generate a Morton curve for a power-of-two `grid_size` per axis."""
    if grid_size < 2 or (grid_size & (grid_size - 1)) != 0:
        raise ValueError(f"Morton curve requires power-of-two grid_size >= 2, got {grid_size}")
    order = int(round(math.log2(grid_size)))
    return morton_curve(order=order, dim=dim, center_cells=center_cells)
