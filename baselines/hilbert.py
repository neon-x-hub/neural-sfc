"""2D and n-dimensional Hilbert space-filling curve via Skilling's algorithm."""

from __future__ import annotations

import math
import numpy as np


def _deinterleave_bits(indices: np.ndarray, bits: int, dim: int) -> np.ndarray:
    """Unpack `bits * dim`-bit integers into `(len(indices), dim)` transposed coordinates."""
    coords = np.zeros((len(indices), dim), dtype=np.int64)
    total_bits = bits * dim
    for b_idx in range(bits):
        bit_pos_out = bits - 1 - b_idx
        for d in range(dim):
            bit_pos_in = total_bits - 1 - (b_idx * dim + d)
            coords[:, d] |= ((indices >> bit_pos_in) & 1) << bit_pos_out
    return coords


def hilbert_grid_coords(order: int, dim: int = 2) -> np.ndarray:
    """Return integer coordinates of shape `(2**(order*dim), dim)` along the n-D Hilbert curve.

    Uses Skilling's (2004) TransposetoAxes algorithm. Every consecutive pair
    of points has Manhattan distance 1, and all `2**(order*dim)` grid cells
    are visited bijectively.
    """
    if order < 1:
        raise ValueError(f"Hilbert order must be >= 1, got {order}")
    if dim < 1:
        raise ValueError(f"Dimension must be >= 1, got {dim}")

    num_points = 1 << (order * dim)
    indices = np.arange(num_points, dtype=np.int64)
    x = _deinterleave_bits(indices, order, dim)

    # Gray decode across dimensions
    t = x[:, dim - 1] >> 1
    for i in range(dim - 1, 0, -1):
        x[:, i] ^= x[:, i - 1]
    x[:, 0] ^= t

    # Undo excess rotations / reflections
    n_side = 1 << order
    q = 2
    while q != n_side:
        p = q - 1
        for i in range(dim - 1, -1, -1):
            mask = (x[:, i] & q) != 0
            x[mask, 0] ^= p
            inv_mask = ~mask
            if np.any(inv_mask):
                swap_t = (x[inv_mask, 0] ^ x[inv_mask, i]) & p
                x[inv_mask, 0] ^= swap_t
                x[inv_mask, i] ^= swap_t
        q <<= 1

    return x


def hilbert_curve(order: int, dim: int = 2, center_cells: bool = True) -> np.ndarray:
    """Return normalized coordinates in `[0, 1]^dim` of shape `(2**(order*dim), dim)`."""
    coords = hilbert_grid_coords(order=order, dim=dim).astype(np.float64)
    side = float(1 << order)
    if center_cells:
        return (coords + 0.5) / side
    return coords / max(side - 1.0, 1.0)


def hilbert_from_grid_size(grid_size: int, dim: int = 2, center_cells: bool = True) -> np.ndarray:
    """Generate a Hilbert curve for a power-of-two `grid_size` per axis."""
    if grid_size < 2 or (grid_size & (grid_size - 1)) != 0:
        raise ValueError(f"Hilbert curve requires power-of-two grid_size >= 2, got {grid_size}")
    order = int(round(math.log2(grid_size)))
    return hilbert_curve(order=order, dim=dim, center_cells=center_cells)
