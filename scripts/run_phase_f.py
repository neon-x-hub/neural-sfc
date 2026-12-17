"""Phase F script: higher-dimensional extension (n = 2, 3, 4) vs n-D Hilbert curves."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from baselines.hilbert import hilbert_curve
from evaluation.suite import evaluate_traversal
from training.config import apply_ablation_mode, load_config
from training.train import run_training


DIM_SPECS = {
    2: {"num_samples": 1024, "eval_grid": 32, "fill_grid": 128, "hilbert_order": 5, "eps": 0.005},
    3: {"num_samples": 1000, "eval_grid": 10, "fill_grid": 32, "hilbert_order": 3, "eps": 0.015},
    4: {"num_samples": 1296, "eval_grid": 6, "fill_grid": 16, "hilbert_order": 3, "eps": 0.025},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase F higher-dimensional experiments (n=2,3,4).")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--dims", nargs="+", type=int, default=[2, 3, 4])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--iterations", type=int, default=2500)
    parser.add_argument("--output-dir", type=str, default="results/phase_f")
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for dim in args.dims:
        spec = DIM_SPECS[dim]
        # 1. Classical n-D Hilbert reference
        h_pts = hilbert_curve(order=spec["hilbert_order"], dim=dim)
        rng = np.random.default_rng(42 + dim)
        ref = rng.uniform(0.0, 1.0, size=(2048, dim))
        h_metrics, _ = evaluate_traversal(
            h_pts,
            reference=ref,
            grid_size=1 << spec["hilbert_order"],
            fill_grid_size=spec["fill_grid"],
            sinkhorn_eps=spec["eps"],
        )
        rows.append(
            {
                "dim": dim,
                "method": f"Hilbert(ord={spec['hilbert_order']})",
                "mode": "Hilbert",
                "seed": -1,
                "elapsed_s": 0.0,
                "target_alpha": 1.0 / dim,
                **h_metrics,
            }
        )

        # 2. Neural Mode A vs Mode D
        for mode in ("A", "D"):
            for seed in args.seeds:
                cfg = apply_ablation_mode(base_cfg, mode)
                cfg["domain"]["dim"] = dim
                cfg["sampling"]["num_samples"] = spec["num_samples"]
                cfg["evaluation"]["eval_grid_size"] = spec["eval_grid"]
                cfg["evaluation"]["fill_grid_size"] = spec["fill_grid"]
                cfg["loss"]["sinkhorn_eps"] = spec["eps"]
                cfg["experiment"]["seed"] = seed
                cfg["experiment"]["output_dir"] = str(out_root)
                cfg["experiment"]["name"] = f"dim{dim}_mode{mode}_s{seed}"
                cfg["training"]["iterations"] = args.iterations
                cfg["training"]["eval_interval"] = args.iterations
                cfg["training"]["vis_interval"] = args.iterations
                cfg["training"]["checkpoint_interval"] = args.iterations

                summary = run_training(cfg, run_dir=out_root / cfg["experiment"]["name"])
                rows.append(
                    {
                        "dim": dim,
                        "method": f"FourierMLP_Mode{mode}",
                        "mode": mode,
                        "seed": seed,
                        "elapsed_s": summary["elapsed_s"],
                        "target_alpha": 1.0 / dim,
                        **summary["final_metrics"],
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_root / "phase_f_all_runs.csv", index=False)

    cols = [
        "sinkhorn",
        "empty_cell_pct",
        "fill_distance_max",
        "j_mean",
        "j_95",
        "j_max",
        "j_cv",
        "l_curve",
        "locality_alpha",
        "target_alpha",
        "inv_loc_mean_u_gap",
    ]
    summary_df = df.groupby(["dim", "method"])[cols].mean().round(5)
    summary_df.to_csv(out_root / "phase_f_summary.csv")
    print(summary_df.to_string())


if __name__ == "__main__":
    main()
