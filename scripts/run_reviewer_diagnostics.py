"""Reviewer diagnostics: resolution-matched Hilbert vs Neural & dense Phase G void checks."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from baselines.hilbert import hilbert_curve
from evaluation.continuity import compute_continuity_metrics
from evaluation.downstream import compute_toolpath_metrics
from evaluation.fill_distance import compute_fill_distance
from evaluation.locality import compute_multiscale_locality
from training.config import build_model, load_config
from training.train import resolve_device


def run_resolution_matched_comparison(out_dir: Path) -> None:
    device = resolve_device("auto")
    rows = []
    for order in (5, 6, 7, 8):
        res = 1 << order
        n_pts = res * res
        # 1. Resolution-matched Hilbert curve
        h_pts = hilbert_curve(order=order, dim=2)
        cont = compute_continuity_metrics(h_pts)
        fill = compute_fill_distance(h_pts, eval_grid_size=max(res * 2, 128))
        ms = compute_multiscale_locality(h_pts)
        rows.append(
            {
                "method": "Hilbert_Matched",
                "seed": -1,
                "eval_grid": res,
                "n_eval": n_pts,
                "fill_distance_max": fill["fill_distance_max"],
                "fill_distance_mean": fill["fill_distance_mean"],
                "j_mean": cont["j_mean"],
                "j_max": cont["j_max"],
                "l_curve": cont["l_curve"],
                "locality_alpha": float(ms["locality_alpha"]),
            }
        )

        # 2. Fixed-capacity trained Neural SFC (3 seeds of varlog_lam002)
        for seed in (0, 1, 2):
            run_dir = Path(f"results/phase_ce_3seed/fourier_mlp_varlog_lam002_s{seed}")
            cfg = load_config(run_dir / "config.yaml")
            model = build_model(cfg).to(device)
            model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True))
            model.eval()
            with torch.no_grad():
                u = torch.linspace(0.0, 1.0, n_pts, device=device).unsqueeze(-1)
                pts = torch.cat([model(u[i : i + 8192]) for i in range(0, n_pts, 8192)], dim=0).cpu().numpy()
            cont_n = compute_continuity_metrics(pts)
            fill_n = compute_fill_distance(pts, eval_grid_size=max(res * 2, 128))
            ms_n = compute_multiscale_locality(pts)
            rows.append(
                {
                    "method": "Neural_FixedCap",
                    "seed": seed,
                    "eval_grid": res,
                    "n_eval": n_pts,
                    "fill_distance_max": fill_n["fill_distance_max"],
                    "fill_distance_mean": fill_n["fill_distance_mean"],
                    "j_mean": cont_n["j_mean"],
                    "j_max": cont_n["j_max"],
                    "l_curve": cont_n["l_curve"],
                    "locality_alpha": float(ms_n["locality_alpha"]),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "resolution_matched_comparison.csv", index=False)
    print("=== Resolution-Matched Hilbert vs Fixed-Capacity Neural ===")
    cols = ["fill_distance_max", "fill_distance_mean", "j_mean", "j_max", "l_curve", "locality_alpha"]
    print(df.groupby(["method", "eval_grid", "n_eval"])[cols].mean().round(5).to_string())


def run_dense_phase_g_validation(out_dir: Path) -> None:
    device = resolve_device("auto")
    masks = {
        "l_shape": lambda pts: ~((pts[:, 0] > 0.5) & (pts[:, 1] > 0.5)),
        "annulus": lambda pts: ((pts[:, 0] - 0.5) ** 2 + (pts[:, 1] - 0.5) ** 2 >= 0.2**2)
        & ((pts[:, 0] - 0.5) ** 2 + (pts[:, 1] - 0.5) ** 2 <= 0.45**2),
    }

    rows = []
    for dist, mask_fn in masks.items():
        for mode in ("A", "D"):
            for seed in (0, 1, 2):
                run_dir = Path(f"results/phase_g_full/{dist}_fourier_mlp_mode{mode}_s{seed}")
                cfg = load_config(run_dir / "config.yaml")
                model = build_model(cfg).to(device)
                model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True))
                model.eval()
                for n_dense in (1024, 16384):
                    with torch.no_grad():
                        u = torch.linspace(0.0, 1.0, n_dense, device=device).unsqueeze(-1)
                        pts = torch.cat([model(u[i : i + 8192]) for i in range(0, n_dense, 8192)], dim=0).cpu().numpy()
                    in_dom = 100.0 * float(np.mean(mask_fn(pts)))
                    tp = compute_toolpath_metrics(pts, mask_fn, subsamples=16)
                    cont = compute_continuity_metrics(pts)
                    rows.append(
                        {
                            "domain": dist,
                            "mode": mode,
                            "seed": seed,
                            "n_eval": n_dense,
                            "in_domain_pct": in_dom,
                            "j_max": cont["j_max"],
                            **tp,
                        }
                    )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "dense_phase_g_validation.csv", index=False)
    print("\n=== Dense Domain-Membership & Void-Crossing Validation (1024 vs 16384) ===")
    cols = ["in_domain_pct", "void_crossings", "void_crossing_pct", "void_travel_length", "j_max"]
    print(df.groupby(["domain", "mode", "n_eval"])[cols].mean().round(4).to_string())


def main() -> None:
    out_dir = Path("results/reviewer_rebuttal")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_resolution_matched_comparison(out_dir)
    run_dense_phase_g_validation(out_dir)


if __name__ == "__main__":
    main()
