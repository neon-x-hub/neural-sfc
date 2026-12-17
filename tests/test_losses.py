"""Unit tests for Sinkhorn divergence, continuity, and multiscale losses."""

from __future__ import annotations

import unittest
import torch

from losses.continuity import continuity_loss
from losses.distribution import (
    _entropic_ot,
    box_boundary_loss,
    sinkhorn_divergence,
    sliced_wasserstein_distance,
)
from losses.multiscale import multiscale_loss
from models.mlp import NeuralSFCMLP


class TestLosses(unittest.TestCase):
    def test_sinkhorn_zero_on_identical_distributions(self) -> None:
        torch.manual_seed(0)
        x = torch.rand(64, 2)
        val = sinkhorn_divergence(x, x.clone(), eps=0.05, n_iters=60)
        self.assertLess(abs(float(val.item())), 1e-5)

    def test_sinkhorn_positive_and_decreases_under_shift(self) -> None:
        torch.manual_seed(0)
        y = torch.rand(64, 2)
        x_far = y + 0.5
        x_near = y + 0.1
        d_far = float(sinkhorn_divergence(x_far, y, eps=0.02, n_iters=60).item())
        d_near = float(sinkhorn_divergence(x_near, y, eps=0.02, n_iters=60).item())
        self.assertGreater(d_far, d_near)
        self.assertGreater(d_near, 0.0)

    def test_sinkhorn_gradient_matches_finite_differences(self) -> None:
        torch.manual_seed(1)
        x = torch.rand(12, 2, dtype=torch.float64, requires_grad=True)
        y = torch.rand(12, 2, dtype=torch.float64)

        def func(inp: torch.Tensor) -> torch.Tensor:
            return _entropic_ot(inp, y, eps=0.2, n_iters=120, p=2)

        self.assertTrue(torch.autograd.gradcheck(func, (x,), eps=1e-6, atol=1e-4, rtol=1e-3))

    def test_continuity_and_multiscale_and_box(self) -> None:
        line = torch.stack([torch.linspace(0, 1, 100), torch.zeros(100)], dim=-1)
        c_norm = float(continuity_loss(line, dim=2, normalize=True).item())
        self.assertGreater(c_norm, 0.0)

        model = NeuralSFCMLP(out_dim=2, hidden_dim=32, num_layers=2)
        ms_var = multiscale_loss(model, dim=2, mode="var_log", batch_pairs=64)
        ms_eng = multiscale_loss(model, dim=2, mode="energy", batch_pairs=64)
        self.assertTrue(torch.isfinite(ms_var))
        self.assertTrue(torch.isfinite(ms_eng))

        pts = torch.tensor([[-0.1, 0.5], [0.5, 1.2]])
        self.assertAlmostEqual(float(box_boundary_loss(pts).item()), (0.01 + 0.04) / 2.0, places=6)

        swd = sliced_wasserstein_distance(torch.rand(64, 2), torch.rand(64, 2), num_projections=32)
        self.assertGreater(float(swd.item()), 0.0)


if __name__ == "__main__":
    unittest.main()
