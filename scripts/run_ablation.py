"""Multi-seed ablation runner for Configs A, B, C, D and architectures."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from training.config import apply_ablation_mode, load_config
from training.train import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed ablations (A/B/C/D).")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--modes", nargs="+", default=["A", "B", "C", "D"])
    parser.add_argument("--archs", nargs="+", default=["mlp", "fourier_mlp"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="results/ablations")
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for arch in args.archs:
        for mode in args.modes:
            for seed in args.seeds:
                cfg = apply_ablation_mode(base_cfg, mode)
                cfg["model"]["arch"] = arch
                cfg["experiment"]["seed"] = seed
                cfg["experiment"]["output_dir"] = str(out_root)
                cfg["experiment"]["name"] = f"{arch}_mode{mode}_seed{seed}"
                if args.iterations is not None:
                    cfg["training"]["iterations"] = args.iterations

                summary = run_training(cfg, run_dir=out_root / cfg["experiment"]["name"])
                rows.append(
                    {
                        "arch": arch,
                        "mode": mode,
                        "seed": seed,
                        "elapsed_s": summary["elapsed_s"],
                        **summary["final_metrics"],
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_root / "ablation_all_runs.csv", index=False)
    agg = df.groupby(["arch", "mode"]).agg(["mean", "std"]).reset_index()
    agg.to_csv(out_root / "ablation_summary.csv", index=False)
    print(f"Saved ablation results to {out_root}")


if __name__ == "__main__":
    main()
