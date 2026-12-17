"""Capacity scaling (SWD N=4096 across K, W) and learned inverse mapping g_phi: [0,1]^2 -> [0,1]."""

from __future__ import annotations

from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from evaluation.continuity import compute_continuity_metrics
from evaluation.distribution import compute_occupancy_metrics
from evaluation.downstream import compute_range_query_metrics
from evaluation.fill_distance import compute_fill_distance
from evaluation.locality import compute_multiscale_locality
from models.fourier_mlp import FourierFeatures
from training.config import apply_ablation_mode, build_model, load_config
from training.train import resolve_device, run_training


class InverseEncoder(nn.Module):
    """2D->1D Fourier MLP predicting approximate inverse parameter u_hat in [0, 1]."""

    def __init__(self, num_bands: int = 8, hidden_dim: int = 256, num_layers: int = 4) -> None:
        super().__init__()
        freqs = (2.0 ** torch.arange(num_bands, dtype=torch.float32)) * torch.pi
        self.register_buffer("freqs", freqs)
        in_dim = 2 + 4 * num_bands
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.GELU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        ang_x = xy[:, 0:1] * self.freqs.unsqueeze(0)
        ang_y = xy[:, 1:2] * self.freqs.unsqueeze(0)
        feats = torch.cat([xy, torch.sin(ang_x), torch.cos(ang_x), torch.sin(ang_y), torch.cos(ang_y)], dim=-1)
        return torch.sigmoid(self.net(feats))


def run_capacity_scaling(out_dir: Path) -> None:
    base_cfg = load_config("configs/base.yaml")
    device = resolve_device("auto")
    specs = [
        ("cap_K4_W128", 4, 128, 4),
        ("cap_K8_W256", 8, 256, 4),
        ("cap_K12_W384", 12, 384, 5),
    ]
    rows = []
    for tag, bands, width, layers in specs:
        for seed in (0, 1):
            cfg = apply_ablation_mode(base_cfg, "D")
            cfg["model"]["arch"] = "fourier_mlp"
            cfg["model"]["fourier_num_bands"] = bands
            cfg["model"]["hidden_dim"] = width
            cfg["model"]["num_layers"] = layers
            cfg["loss"]["distribution_type"] = "sliced_wasserstein"
            cfg["loss"]["lambda_continuity"] = 0.001
            cfg["loss"]["lambda_multiscale"] = 0.001
            cfg["sampling"]["num_samples"] = 4096
            cfg["training"]["iterations"] = 4000
            cfg["training"]["eval_interval"] = 4000
            cfg["training"]["vis_interval"] = 4000
            cfg["training"]["checkpoint_interval"] = 4000
            cfg["experiment"]["seed"] = seed
            cfg["experiment"]["name"] = f"{tag}_s{seed}"
            cfg["experiment"]["output_dir"] = str(out_dir / "capacity")

            run_dir = out_dir / "capacity" / cfg["experiment"]["name"]
            summary = run_training(cfg, run_dir=run_dir)

            # Evaluate at 64x64 (4096) matching training sample count
            model = build_model(cfg).to(device)
            model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True))
            model.eval()
            with torch.no_grad():
                u64 = torch.linspace(0.0, 1.0, 4096, device=device).unsqueeze(-1)
                pts64 = model(u64).cpu().numpy()
            occ64 = compute_occupancy_metrics(pts64, grid_size=64)
            fill64 = compute_fill_distance(pts64, eval_grid_size=128)
            cont64 = compute_continuity_metrics(pts64)
            ms64 = compute_multiscale_locality(pts64)
            n_params = sum(p.numel() for p in model.parameters())
            rows.append(
                {
                    "capacity": tag,
                    "params": n_params,
                    "seed": seed,
                    "elapsed_s": summary["elapsed_s"],
                    "empty_64x64_pct": occ64["empty_cell_pct"],
                    "fill_max": fill64["fill_distance_max"],
                    "fill_mean": fill64["fill_distance_mean"],
                    "j_95": cont64["j_95"],
                    "j_max": cont64["j_max"],
                    "l_curve": cont64["l_curve"],
                    "alpha": float(ms64["locality_alpha"]),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "capacity_scaling.csv", index=False)
    print("\n=== Capacity Scaling (SWD N=4096, eval 64x64) ===")
    cols = ["params", "empty_64x64_pct", "fill_max", "fill_mean", "j_95", "j_max", "l_curve", "alpha"]
    print(df.groupby("capacity")[cols].mean().round(5).to_string())


def run_inverse_mapping(out_dir: Path) -> None:
    device = resolve_device("auto")
    fwd_dir = Path("results/ablation_w1/fourier_mlp_modeD_seed0")
    cfg = load_config(fwd_dir / "config.yaml")
    fwd = build_model(cfg).to(device)
    fwd.load_state_dict(torch.load(fwd_dir / "best_model.pt", map_location=device, weights_only=True))
    fwd.eval()
    for p in fwd.parameters():
        p.requires_grad_(False)

    inv = InverseEncoder(num_bands=8, hidden_dim=256, num_layers=4).to(device)
    opt = torch.optim.Adam(inv.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=3000, eta_min=5e-5)

    t0 = time.time()
    for _ in range(3000):
        u = torch.rand(1024, 1, device=device)
        with torch.no_grad():
            xy = fwd(u)
        u_hat = inv(xy)
        loss = (u_hat - u).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    train_s = time.time() - t0

    inv.eval()
    with torch.no_grad():
        u_eval = torch.linspace(0.0, 1.0, 1024, device=device).unsqueeze(-1)
        xy_eval = fwd(u_eval)
        u_pred = inv(xy_eval)
        param_mae = float((u_pred - u_eval).abs().mean().item())
        param_p95 = float(torch.quantile((u_pred - u_eval).abs(), 0.95).item())

        # Sort random uniform points in [0,1]^2 by predicted inverse key g_phi(x)
        torch.manual_seed(0)
        q_pts = torch.rand(1024, 2, device=device)
        q_keys = inv(q_pts).squeeze(-1)
        order = torch.argsort(q_keys)
        q_sorted = q_pts[order].cpu().numpy()

        # Spatial reconstruction error on image points
        xy_recon = fwd(u_pred)
        recon_l2 = float(torch.norm(xy_recon - xy_eval, dim=-1).mean().item())

    rng = np.random.default_rng(0)
    queries = rng.uniform(0.0, 1.0, size=(200, 2))
    rq_inv = compute_range_query_metrics(q_sorted, queries, radius=0.08)
    cont_inv = compute_continuity_metrics(q_sorted)

    res = {
        "train_s": train_s,
        "param_mae": param_mae,
        "param_p95": param_p95,
        "recon_l2": recon_l2,
        "sorted_j_mean": cont_inv["j_mean"],
        "sorted_j_max": cont_inv["j_max"],
        "sorted_rq_runs": rq_inv["rq_mean_runs"],
        "sorted_win_diam": rq_inv["win_mean_diam"],
    }
    pd.DataFrame([res]).to_csv(out_dir / "inverse_mapping_eval.csv", index=False)
    print("\n=== Learned Inverse Mapping g_phi: [0,1]^2 -> [0,1] ===")
    for k, v in res.items():
        print(f"  {k}: {v:.5f}")


def main() -> None:
    out_dir = Path("results/reviewer_rebuttal")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_capacity_scaling(out_dir)
    run_inverse_mapping(out_dir)


if __name__ == "__main__":
    main()
