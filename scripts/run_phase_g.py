"""Phase G script (multi-seed + classical TSP/ElasticNet/Hilbert-rejection + downstream tasks)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from baselines.elastic_net import fit_elastic_net
from baselines.hilbert import hilbert_from_grid_size
from baselines.morton import morton_from_grid_size
from baselines.tsp_curve import fit_tsp_path
from evaluation.continuity import compute_continuity_metrics
from evaluation.distribution import compute_sinkhorn_eval
from evaluation.downstream import compute_range_query_metrics, compute_toolpath_metrics
from evaluation.fill_distance import compute_fill_distance
from evaluation.locality import compute_multiscale_locality
from evaluation.visualization import plot_occupancy_heatmap, plot_traversal
from training.config import apply_ablation_mode, build_model, load_config, sample_target_domain
from training.train import resolve_device, run_training


def _domain_mask(name: str):
    if name == "l_shape":
        return lambda pts: ~((pts[:, 0] > 0.5) & (pts[:, 1] > 0.5))
    if name == "annulus":
        return lambda pts: ((pts[:, 0] - 0.5) ** 2 + (pts[:, 1] - 0.5) ** 2 >= 0.2**2) & (
            (pts[:, 0] - 0.5) ** 2 + (pts[:, 1] - 0.5) ** 2 <= 0.45**2
        )
    return None


def _morton_index_2d(pts: np.ndarray, bits: int = 10) -> np.ndarray:
    """Compute integer Z-order keys for arbitrary 2D points in [0, 1]^2."""
    scale = (1 << bits) - 1
    q = np.clip((pts * scale).astype(np.int64), 0, scale)
    code = np.zeros(len(pts), dtype=np.int64)
    for b in range(bits):
        code |= ((q[:, 0] >> b) & 1) << (2 * b)
        code |= ((q[:, 1] >> b) & 1) << (2 * b + 1)
    return code


def _evaluate_domain_curve(
    pts: np.ndarray,
    ref: np.ndarray,
    query_centers: np.ndarray,
    mask_fn,
    sinkhorn_eps: float,
) -> dict[str, float]:
    cont = compute_continuity_metrics(pts)
    ms = compute_multiscale_locality(pts)
    sk = compute_sinkhorn_eval(pts, ref, eps=sinkhorn_eps)
    fill = compute_fill_distance(pts, eval_grid_size=128, domain_mask=mask_fn)
    rq = compute_range_query_metrics(pts, query_centers, radius=0.08, window_frac=0.05)

    if mask_fn is not None:
        in_domain_pct = 100.0 * float(np.mean(mask_fn(pts)))
        tp = compute_toolpath_metrics(pts, mask_fn, subsamples=16)
    else:
        in_domain_pct = 100.0
        tp = {"void_crossings": 0.0, "void_crossing_pct": 0.0, "void_travel_length": 0.0}

    return {
        "n_points": float(len(pts)),
        "sinkhorn": sk,
        "in_domain_pct": in_domain_pct,
        "fill_distance_max": fill["fill_distance_max"],
        "fill_distance_mean": fill["fill_distance_mean"],
        "j_mean": cont["j_mean"],
        "j_95": cont["j_95"],
        "j_max": cont["j_max"],
        "j_cv": cont["j_cv"],
        "l_curve": cont["l_curve"],
        "locality_alpha": float(ms["locality_alpha"]),
        **rq,
        **tp,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed Phase G with classical & downstream benchmarks.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--arch", type=str, default="fourier_mlp", choices=["mlp", "fourier_mlp", "siren"])
    parser.add_argument("--iterations", type=int, default=2500)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--output-dir", type=str, default="results/phase_g_full")
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    device = resolve_device("auto")

    rows = []
    for dist in ("gmm", "l_shape", "annulus"):
        mask_fn = _domain_mask(dist)
        torch.manual_seed(100)
        ref = sample_target_domain(2048, dim=2, distribution=dist, device=device).cpu().numpy()
        query_centers = sample_target_domain(200, dim=2, distribution=dist, device=device).cpu().numpy()

        # 1. Neural baselines: Mode A and Mode D across seeds
        for mode in ("A", "D"):
            for seed in args.seeds:
                cfg = apply_ablation_mode(base_cfg, mode)
                cfg["domain"]["distribution"] = dist
                cfg["model"]["arch"] = args.arch
                cfg["experiment"]["seed"] = seed
                cfg["experiment"]["name"] = f"{dist}_{args.arch}_mode{mode}_s{seed}"
                cfg["experiment"]["output_dir"] = str(out_root)
                cfg["training"]["iterations"] = args.iterations
                if mode == "D":
                    cfg["loss"]["lambda_continuity"] = 0.0025
                    cfg["loss"]["lambda_multiscale"] = 0.0025

                run_dir = out_root / cfg["experiment"]["name"]
                summary = run_training(cfg, run_dir=run_dir)

                model = build_model(cfg).to(device)
                model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True))
                model.eval()
                with torch.no_grad():
                    u = torch.linspace(0.0, 1.0, 1024, device=device).unsqueeze(-1)
                    pts = model(u).cpu().numpy()

                metrics = _evaluate_domain_curve(
                    pts, ref, query_centers, mask_fn, sinkhorn_eps=float(cfg["loss"]["sinkhorn_eps"])
                )
                if seed == args.seeds[0]:
                    plot_traversal(pts, title=f"{dist} Neural Mode {mode}", save_path=run_dir / "domain_traversal.png")
                    plot_occupancy_heatmap(pts, grid_size=32, title=f"{dist} Occupancy (Mode {mode})", save_path=run_dir / "domain_occupancy.png")

                rows.append({"domain": dist, "method": f"Neural_Mode{mode}", "seed": seed, "elapsed_s": summary["elapsed_s"], **metrics})

        # 2. Classical & Non-Neural Continuous Baselines (across seeds)
        for seed in args.seeds:
            torch.manual_seed(seed)
            sampled_pts = sample_target_domain(1024, dim=2, distribution=dist, device="cpu").numpy()

            # 2a. Tuned 1D Elastic Net / SOM
            en_pts = fit_elastic_net(
                num_nodes=1024,
                dim=2,
                iterations=2500,
                alpha_elastic=0.0008,
                seed=seed,
                device=device,
                target_sampler=lambda n, dev, d=dist: sample_target_domain(n, dim=2, distribution=d, device=dev),
            )
            en_metrics = _evaluate_domain_curve(en_pts, ref, query_centers, mask_fn, sinkhorn_eps=0.005)
            rows.append({"domain": dist, "method": "ElasticNet_Tuned", "seed": seed, "elapsed_s": 0.0, **en_metrics})
            if seed == args.seeds[0]:
                plot_traversal(en_pts, title=f"{dist} ElasticNet (tuned)", save_path=out_root / f"{dist}_elasticnet_traversal.png")

            # 2b. TSP Open Path (NN + 2-opt) over N=1024 sampled points
            tsp_pts = fit_tsp_path(sampled_pts, max_2opt_passes=40)
            tsp_metrics = _evaluate_domain_curve(tsp_pts, ref, query_centers, mask_fn, sinkhorn_eps=0.005)
            rows.append({"domain": dist, "method": "TSP_2opt", "seed": seed, "elapsed_s": 0.0, **tsp_metrics})
            if seed == args.seeds[0]:
                plot_traversal(tsp_pts, title=f"{dist} TSP (2-opt)", save_path=out_root / f"{dist}_tsp_traversal.png")

            # 2c. Morton-ordered samples (Z-order over sampled points)
            morton_pts = sampled_pts[np.argsort(_morton_index_2d(sampled_pts))]
            m_metrics = _evaluate_domain_curve(morton_pts, ref, query_centers, mask_fn, sinkhorn_eps=0.005)
            rows.append({"domain": dist, "method": "Morton_Sorted", "seed": seed, "elapsed_s": 0.0, **m_metrics})

        # 2d. Deterministic Hilbert-with-rejection on 64x64 grid (for non-convex domains)
        if mask_fn is not None:
            h64 = hilbert_from_grid_size(64, dim=2)
            h_masked = h64[mask_fn(h64)]
            h_metrics = _evaluate_domain_curve(h_masked, ref, query_centers, mask_fn, sinkhorn_eps=0.005)
            rows.append({"domain": dist, "method": "Hilbert64_Masked", "seed": 0, "elapsed_s": 0.0, **h_metrics})
            plot_traversal(h_masked, title=f"{dist} Hilbert64 Masked", save_path=out_root / f"{dist}_hilbert_masked.png")

    df = pd.DataFrame(rows)
    df.to_csv(out_root / "phase_g_all_runs.csv", index=False)

    cols = [
        "sinkhorn",
        "fill_distance_max",
        "j_95",
        "j_max",
        "l_curve",
        "locality_alpha",
        "rq_mean_runs",
        "win_mean_diam",
        "void_crossings",
        "void_travel_length",
    ]
    mean_df = df.groupby(["domain", "method"])[cols].mean().round(4)
    std_df = df.groupby(["domain", "method"])[cols].std().round(4)
    mean_df.to_csv(out_root / "phase_g_mean.csv")
    std_df.to_csv(out_root / "phase_g_std.csv")
    print("=== PHASE G MEAN ===")
    print(mean_df.to_string())


if __name__ == "__main__":
    main()
