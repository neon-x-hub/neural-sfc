"""Unit tests for classical space-filling curves and evaluation metrics."""

from __future__ import annotations

import unittest
import numpy as np

from baselines.hilbert import hilbert_curve, hilbert_grid_coords
from baselines.morton import morton_grid_coords
from baselines.raster import raster_curve
from baselines.tsp_curve import fit_tsp_path
from evaluation.continuity import compute_continuity_metrics
from evaluation.downstream import compute_range_query_metrics, compute_toolpath_metrics
from evaluation.locality import compute_multiscale_locality
from evaluation.distribution import compute_occupancy_metrics


class TestBaselines(unittest.TestCase):
    def test_hilbert_bijective_and_continuous_2d_3d_4d(self) -> None:
        for dim, order in [(2, 4), (3, 3), (4, 2)]:
            coords = hilbert_grid_coords(order=order, dim=dim)
            side = 1 << order
            expected_n = side**dim
            self.assertEqual(coords.shape, (expected_n, dim))
            # Bijective coverage of all grid cells
            unique = np.unique(coords, axis=0)
            self.assertEqual(len(unique), expected_n)
            # Every consecutive step is an axis-aligned unit step (L1 == 1)
            l1_steps = np.abs(coords[1:] - coords[:-1]).sum(axis=-1)
            self.assertTrue(np.all(l1_steps == 1), f"Non-unit step in dim={dim}: {l1_steps}")

    def test_morton_bijective(self) -> None:
        coords = morton_grid_coords(order=4, dim=2)
        self.assertEqual(len(np.unique(coords, axis=0)), 256)

    def test_snake_continuous(self) -> None:
        pts = raster_curve(grid_size=8, dim=2, snake=True)
        cont = compute_continuity_metrics(pts)
        self.assertAlmostEqual(cont["j_max"], 1.0 / 8.0, places=6)
        self.assertAlmostEqual(cont["j_cv"], 0.0, places=6)

    def test_hilbert_scaling_and_occupancy(self) -> None:
        pts = hilbert_curve(order=5, dim=2)
        occ = compute_occupancy_metrics(pts, grid_size=32)
        self.assertAlmostEqual(occ["empty_cell_pct"], 0.0, places=6)
        self.assertAlmostEqual(occ["occupancy_var"], 0.0, places=6)
        ms = compute_multiscale_locality(pts)
        self.assertGreater(ms["locality_alpha"], 0.42)
        self.assertLess(ms["locality_alpha"], 0.58)

    def test_tsp_and_downstream_metrics(self) -> None:
        rng = np.random.default_rng(0)
        pts = rng.uniform(0.0, 1.0, size=(64, 2))
        ordered = fit_tsp_path(pts, max_2opt_passes=20)
        self.assertEqual(ordered.shape, (64, 2))
        self.assertLess(compute_continuity_metrics(ordered)["l_curve"], compute_continuity_metrics(pts)["l_curve"])

        rq = compute_range_query_metrics(ordered, pts[:10], radius=0.15)
        self.assertGreaterEqual(rq["rq_mean_runs"], 1.0)
        self.assertGreater(rq["win_mean_diam"], 0.0)

        # Two points on opposite sides of an L-shape cutout should trigger a void crossing
        jump = np.array([[0.25, 0.8], [0.8, 0.25]])
        mask = lambda p: ~((p[:, 0] > 0.5) & (p[:, 1] > 0.5))
        tp = compute_toolpath_metrics(jump, mask)
        self.assertEqual(tp["void_crossings"], 1.0)


if __name__ == "__main__":
    unittest.main()
