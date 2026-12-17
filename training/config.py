"""Configuration loading, model factory, and domain target samplers."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
import yaml

from models.fourier_mlp import FourierMLP
from models.mlp import NeuralSFCMLP
from models.siren import SIREN


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML experiment config dictionary."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def apply_ablation_mode(cfg: dict[str, Any], mode: str | None) -> dict[str, Any]:
    """Apply Config A/B/C/D ablation toggles without mutating the input config."""
    out = copy.deepcopy(cfg)
    if mode is None:
        return out
    mode = mode.upper()
    if mode == "A":
        out["loss"]["lambda_continuity"] = 0.0
        out["loss"]["lambda_multiscale"] = 0.0
    elif mode == "B":
        out["loss"]["lambda_multiscale"] = 0.0
    elif mode == "C":
        out["loss"]["lambda_continuity"] = 0.0
    elif mode == "D":
        pass
    else:
        raise ValueError(f"Unsupported ablation mode={mode!r}; expected A, B, C, or D.")
    return out


def build_model(cfg: dict[str, Any]) -> torch.nn.Module:
    """Instantiate the configured neural mapping `f_theta: [0, 1] -> R^n`."""
    dim = int(cfg["domain"]["dim"])
    mcfg = cfg["model"]
    arch = mcfg["arch"].lower()
    if arch == "mlp":
        return NeuralSFCMLP(
            out_dim=dim,
            hidden_dim=int(mcfg["hidden_dim"]),
            num_layers=int(mcfg["num_layers"]),
            activation=str(mcfg.get("activation", "gelu")),
            head_type=str(mcfg.get("head", "linear")),
        )
    if arch == "fourier_mlp":
        return FourierMLP(
            out_dim=dim,
            hidden_dim=int(mcfg["hidden_dim"]),
            num_layers=int(mcfg["num_layers"]),
            activation=str(mcfg.get("activation", "gelu")),
            head_type=str(mcfg.get("head", "linear")),
            num_bands=int(mcfg.get("fourier_num_bands", 8)),
            fourier_type=str(mcfg.get("fourier_type", "dyadic")),
            fourier_scale=float(mcfg.get("fourier_scale", 8.0)),
        )
    if arch == "siren":
        return SIREN(
            out_dim=dim,
            hidden_dim=int(mcfg["hidden_dim"]),
            num_layers=int(mcfg["num_layers"]),
            omega_0=float(mcfg.get("siren_omega0", 30.0)),
            head_type=str(mcfg.get("head", "linear")),
        )
    raise ValueError(f"Unknown model architecture: {arch!r}")


def sample_parameters(
    num_samples: int,
    strategy: str = "jittered",
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Sample ordered parameter values `u in [0, 1]` of shape `(num_samples, 1)`."""
    if strategy == "grid":
        return torch.linspace(0.0, 1.0, num_samples, device=device).unsqueeze(-1)
    if strategy == "jittered":
        edges = torch.arange(num_samples, device=device, dtype=torch.float32)
        u = (edges + torch.rand(num_samples, device=device)) / float(num_samples)
        return u.unsqueeze(-1)
    if strategy == "uniform":
        u, _ = torch.sort(torch.rand(num_samples, device=device))
        return u.unsqueeze(-1)
    raise ValueError(f"Unknown u_sampling strategy: {strategy!r}")


def sample_target_domain(
    num_samples: int,
    dim: int = 2,
    distribution: str = "uniform",
    q_sampling: str = "stratified",
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Sample reference points from target distribution `Q` in `[0, 1]^dim`."""
    if distribution == "uniform":
        if q_sampling == "stratified":
            side = round(num_samples ** (1.0 / dim))
            if side**dim == num_samples:
                axes = [torch.arange(side, device=device, dtype=torch.float32) for _ in range(dim)]
                mesh = torch.meshgrid(*axes, indexing="ij")
                base = torch.stack([m.reshape(-1) for m in mesh], dim=-1)
                return (base + torch.rand_like(base)) / float(side)
        return torch.rand(num_samples, dim, device=device)

    if distribution == "gmm" and dim == 2:
        centers = torch.tensor(
            [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]],
            device=device,
        )
        idx = torch.randint(0, len(centers), (num_samples,), device=device)
        pts = centers[idx] + 0.08 * torch.randn(num_samples, 2, device=device)
        return torch.clamp(pts, 0.0, 1.0)

    if distribution == "l_shape" and dim == 2:
        # Rejection sample [0, 1]^2 \ [0.5, 1]^2
        collected = []
        total = 0
        while total < num_samples:
            cand = torch.rand(num_samples * 2, 2, device=device)
            mask = ~((cand[:, 0] > 0.5) & (cand[:, 1] > 0.5))
            valid = cand[mask]
            collected.append(valid)
            total += valid.shape[0]
        return torch.cat(collected, dim=0)[:num_samples]

    if distribution == "annulus" and dim == 2:
        theta = 2.0 * torch.pi * torch.rand(num_samples, device=device)
        # Uniform area in radius [0.2, 0.45]
        r_sq = 0.2**2 + (0.45**2 - 0.2**2) * torch.rand(num_samples, device=device)
        r = torch.sqrt(r_sq)
        x = 0.5 + r * torch.cos(theta)
        y = 0.5 + r * torch.sin(theta)
        return torch.stack([x, y], dim=-1)

    raise ValueError(f"Unsupported distribution={distribution!r} for dim={dim}")
