"""Phase C/E script (multi-seed): continuity tuning, var_log vs energy, and resolution generalization."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch

from evaluation.continuity import compute_continuity_metrics
from evaluation.distribution import compute_occupancy_metrics
from evaluation.fill_distance import compute_fill_distance
from evaluation.locality import compute_multiscale_locality
from evaluation.visualization import plot_traversal
from training.config import apply_ablation_mode, build_model, load_config
from training.train import resolve_device, run_training


def evaluate_at_resolutions(
    model: torch.nn.Module,
    resolutions: list[int],
    dim: int,
    device: torch.device,
) -> list[dict[str, float]]:
    """Evaluate a trained continuous mapping across increasing grid resolutions without retraining."""
    model.eval()
    rows = []
    with torch.no_grad():
        for res in resolutions:
            n_pts = res**dim
            u = torch.linspace(0.0, 1.0, n_pts, device=device).unsqueeze(-1)
            chunks = [model(u[i : i + 8192]) for i in range(0, n_pts, 8192)]
            pts = torch.cat(chunks, dim=0).cpu().numpy()

            cont = compute_continuity_metrics(pts)
            occ = compute_occupancy_metrics(pts, grid_size=min(res, 64))
            fill = compute_fill_distance(pts, eval_grid_size=min(max(res * 2, 128), 256))
            ms = compute_multiscale_locality(pts)
            rows.append(
                {
                    "eval_grid": res,
                    "n_eval": n_pts,
                    "occ_grid": min(res, 64),
                    "empty_cell_pct": occ["empty_cell_pct"],
                    "fill_distance_max": fill["fill_distance_max"],
                    "fill_distance_mean": fill["fill_distance_mean"],
                    "j_mean": cont["j_mean"],
                    "j_95": cont["j_95"],
                    "j_max": cont["j_max"],
                    "l_curve": cont["l_curve"],
                    "locality_alpha": float(ms["locality_alpha"]),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed Phase C/E experiments.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--arch", type=str, default="fourier_mlp", choices=["mlp", "fourier_mlp", "siren"])
    parser.add_argument("--iterations", type=int, default=2500)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--output-dir", type=str, default="results/phase_ce_3seed")
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    device = resolve_device("auto")

    experiments = [
        ("varlog_lam002", dict(ms_type="var_log", lam_c=0.002, lam_m=0.003, dist="sinkhorn", n=1024)),
        ("energy_lam002", dict(ms_type="energy", lam_c=0.002, lam_m=0.002, dist="sinkhorn", n=1024)),
    ]

    summary_rows = []
    res_rows = []
    for tag, spec in experiments:
        for seed in args.seeds:
            cfg = apply_ablation_mode(base_cfg, "D")
            cfg["model"]["arch"] = args.arch
            cfg["experiment"]["seed"] = seed
            cfg["experiment"]["name"] = f"{args.arch}_{tag}_s{seed}"
            cfg["experiment"]["output_dir"] = str(out_root)
            cfg["training"]["iterations"] = args.iterations
            cfg["loss"]["distribution_type"] = spec["dist"]
            cfg["loss"]["multiscale_type"] = spec["ms_type"]
            cfg["loss"]["lambda_continuity"] = spec["lam_c"]
            cfg["loss"]["lambda_multiscale"] = spec["lam_m"]
            cfg["sampling"]["num_samples"] = spec["n"]

            run_dir = out_root / cfg["experiment"]["name"]
            summary = run_training(cfg, run_dir=run_dir)
            summary_rows.append(
                {"variant": tag, "seed": seed, "elapsed_s": summary["elapsed_s"], **summary["final_metrics"]}
            )

            model = build_model(cfg).to(device)
            model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True))
            for r in evaluate_at_resolutions(model, [32, 64, 128, 256], dim=int(cfg["domain"]["dim"]), device=device):
                res_rows.append({"variant": tag, "seed": seed, **r})

            if seed == args.seeds[0]:
                with torch.no_grad():
                    u64 = torch.linspace(0.0, 1.0, 64 * 64, device=device).unsqueeze(-1)
                    pts64 = model(u64).cpu().numpy()
                plot_traversal(pts64, title=f"{tag} (64x64)", save_path=run_dir / "traversal_64x64.png")

    df_sum = pd.DataFrame(summary_rows)
    df_res = pd.DataFrame(res_rows)
    df_sum.to_csv(out_root / "phase_ce_all_runs.csv", index=False)
    df_res.to_csv(out_root / "phase_e_all_resolutions.csv", index=False)

    cols = ["sinkhorn", "empty_cell_pct", "fill_distance_max", "j_95", "j_max", "l_curve", "locality_alpha"]
    print("Phase C/E (Mean across seeds):")
    print(df_sum.groupby("variant")[cols].mean().round(5).to_string())
    print("\nPhase E resolution generalization (Mean across seeds):")
    res_cols = ["empty_cell_pct", "fill_distance_max", "j_mean", "j_95", "j_max", "l_curve", "locality_alpha"]
    print(df_res.groupby(["variant", "eval_grid"])[res_cols].mean().round(5).to_string())


if __name__ == "__main__":
    main()
