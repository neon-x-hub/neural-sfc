"""Pareto frontier & multiscale sensitivity study (lambda_c, lambda_m, var_log vs energy, offsets)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from training.config import apply_ablation_mode, load_config
from training.train import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Run continuity-multiscale Pareto and sensitivity study.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--iterations", type=int, default=2500)
    parser.add_argument("--output-dir", type=str, default="results/pareto_study")
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    rows = []

    # 1. Mode B Pareto frontier (continuity only, lambda_m = 0)
    for lam_c in (0.0005, 0.001, 0.002, 0.008):
        for seed in (0, 1):
            cfg = apply_ablation_mode(base_cfg, "B")
            cfg["loss"]["lambda_continuity"] = lam_c
            cfg["experiment"]["seed"] = seed
            cfg["experiment"]["name"] = f"modeB_lc{lam_c}_s{seed}"
            cfg["experiment"]["output_dir"] = str(out_root)
            cfg["training"]["iterations"] = args.iterations
            cfg["training"]["eval_interval"] = args.iterations
            cfg["training"]["vis_interval"] = args.iterations
            cfg["training"]["checkpoint_interval"] = args.iterations
            s = run_training(cfg, run_dir=out_root / cfg["experiment"]["name"])
            rows.append(
                {
                    "group": "pareto_modeB",
                    "ms_type": "none",
                    "lambda_c": lam_c,
                    "lambda_m": 0.0,
                    "num_scales": 0,
                    "max_delta": 0.0,
                    "seed": seed,
                    **s["final_metrics"],
                }
            )

    # 2. Mode D var_log lambda_m sweep (at lambda_c = 0.002)
    for lam_m in (0.001, 0.01):
        for seed in (0, 1):
            cfg = apply_ablation_mode(base_cfg, "D")
            cfg["loss"]["lambda_continuity"] = 0.002
            cfg["loss"]["lambda_multiscale"] = lam_m
            cfg["loss"]["multiscale_type"] = "var_log"
            cfg["experiment"]["seed"] = seed
            cfg["experiment"]["name"] = f"modeD_varlog_lm{lam_m}_s{seed}"
            cfg["experiment"]["output_dir"] = str(out_root)
            cfg["training"]["iterations"] = args.iterations
            cfg["training"]["eval_interval"] = args.iterations
            cfg["training"]["vis_interval"] = args.iterations
            cfg["training"]["checkpoint_interval"] = args.iterations
            s = run_training(cfg, run_dir=out_root / cfg["experiment"]["name"])
            rows.append(
                {
                    "group": "pareto_varlog",
                    "ms_type": "var_log",
                    "lambda_c": 0.002,
                    "lambda_m": lam_m,
                    "num_scales": 8,
                    "max_delta": 0.1,
                    "seed": seed,
                    **s["final_metrics"],
                }
            )

    # 3. Mode D energy lambda_m sweep (at lambda_c = 0.002)
    for lam_m in (0.0005, 0.005):
        for seed in (0, 1):
            cfg = apply_ablation_mode(base_cfg, "D")
            cfg["loss"]["lambda_continuity"] = 0.002
            cfg["loss"]["lambda_multiscale"] = lam_m
            cfg["loss"]["multiscale_type"] = "energy"
            cfg["experiment"]["seed"] = seed
            cfg["experiment"]["name"] = f"modeD_energy_lm{lam_m}_s{seed}"
            cfg["experiment"]["output_dir"] = str(out_root)
            cfg["training"]["iterations"] = args.iterations
            cfg["training"]["eval_interval"] = args.iterations
            cfg["training"]["vis_interval"] = args.iterations
            cfg["training"]["checkpoint_interval"] = args.iterations
            s = run_training(cfg, run_dir=out_root / cfg["experiment"]["name"])
            rows.append(
                {
                    "group": "pareto_energy",
                    "ms_type": "energy",
                    "lambda_c": 0.002,
                    "lambda_m": lam_m,
                    "num_scales": 8,
                    "max_delta": 0.1,
                    "seed": seed,
                    **s["final_metrics"],
                }
            )

    # 4. Multiscale offset & band-count sensitivity (at lambda_c=0.002, lambda_m=0.003, var_log)
    for num_scales, max_delta in [(4, 0.1), (16, 0.1), (8, 0.05), (8, 0.25)]:
        cfg = apply_ablation_mode(base_cfg, "D")
        cfg["loss"]["lambda_continuity"] = 0.002
        cfg["loss"]["lambda_multiscale"] = 0.003
        cfg["loss"]["multiscale_type"] = "var_log"
        cfg["loss"]["multiscale_num_scales"] = num_scales
        cfg["loss"]["multiscale_max_delta"] = max_delta
        cfg["experiment"]["seed"] = 0
        cfg["experiment"]["name"] = f"ms_sens_k{num_scales}_d{max_delta}_s0"
        cfg["experiment"]["output_dir"] = str(out_root)
        cfg["training"]["iterations"] = args.iterations
        cfg["training"]["eval_interval"] = args.iterations
        cfg["training"]["vis_interval"] = args.iterations
        cfg["training"]["checkpoint_interval"] = args.iterations
        s = run_training(cfg, run_dir=out_root / cfg["experiment"]["name"])
        rows.append(
            {
                "group": "ms_sensitivity",
                "ms_type": "var_log",
                "lambda_c": 0.002,
                "lambda_m": 0.003,
                "num_scales": num_scales,
                "max_delta": max_delta,
                "seed": 0,
                **s["final_metrics"],
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_root / "pareto_all_runs.csv", index=False)
    cols = ["sinkhorn", "empty_cell_pct", "fill_distance_max", "j_95", "j_max", "l_curve", "locality_alpha"]
    print(df.groupby(["group", "ms_type", "lambda_c", "lambda_m", "num_scales", "max_delta"])[cols].mean().round(5).to_string())


if __name__ == "__main__":
    main()
