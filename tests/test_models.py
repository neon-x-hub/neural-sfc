"""Unit tests for neural SFC architectures and output heads."""

from __future__ import annotations

import unittest
import torch

from models.fourier_mlp import FourierMLP
from models.mlp import NeuralSFCMLP
from models.siren import SIREN


class TestModels(unittest.TestCase):
    def test_architectures_shapes_and_heads(self) -> None:
        u = torch.linspace(0.0, 1.0, 32).unsqueeze(-1)
        for dim in (2, 3):
            for head in ("linear", "scaled_tanh", "sigmoid"):
                for model in (
                    NeuralSFCMLP(out_dim=dim, hidden_dim=32, num_layers=2, head_type=head),
                    FourierMLP(out_dim=dim, hidden_dim=32, num_layers=2, num_bands=4, head_type=head),
                    SIREN(out_dim=dim, hidden_dim=32, num_layers=2, head_type=head),
                ):
                    out = model(u)
                    self.assertEqual(out.shape, (32, dim))
                    self.assertTrue(torch.all(torch.isfinite(out)))
                    if head == "sigmoid":
                        self.assertTrue(bool((out >= 0.0).all() and (out <= 1.0).all()))


if __name__ == "__main__":
    unittest.main()
