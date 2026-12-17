"""Phase 0 script: benchmark classical curves & 1D Elastic Net across all metrics."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from baselines.elastic_net import fit_elastic_net
from baselines.hilbert import hilbert_from_grid_size
from baselines.morton import morton_from_grid_size
from baselines.random_curve import random_grid_traversal
from baselines.raster import raster_curve
from evaluation.suite import evaluate_traversal
from evaluation.visualization import (
    plot_multiscale_profiles,
    plot_occupancy_heatmap,
    plot_traversal,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate classical space-filling baselines.")
    parser.add_argument("--grid-size", type=int, default=32, help="Power-of-two grid size per axis.")
    parser.add_argument("--dim", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="results/baselines")
    parser.add_argument("--with-elastic-net", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    curves: dict[str, np.ndarray] = {
        "Hilbert": hilbert_from_grid_size(args.grid_size, dim=args.dim),
        "Morton": morton_from_grid_size(args.grid_size, dim=args.dim),
        "Snake": raster_curve(args.grid_size, dim=args.dim, snake=True),
        "Raster": raster_curve(args.grid_size, dim=args.dim, snake=False),
        "RandomGrid": random_grid_traversal(args.grid_size, dim=args.dim, seed=0),
    }
    if args.with_elastic_net:
        curves["ElasticNet"] = fit_elastic_net(
            num_nodes=args.grid_size**args.dim,
            dim=args.dim,
            iterations=1500,
            seed=0,
        )

    rng = np.random.default_rng(42)
    ref = rng.uniform(0.0, 1.0, size=(2048, args.dim))

    rows = []
    profiles = {}
    for name, pts in curves.items():
        metrics, ms = evaluate_traversal(
            pts,
            reference=ref,
            grid_size=args.grid_size,
            fill_grid_size=min(128, args.grid_size * 4),
        )
        rows.append({"baseline": name, **metrics})
        profiles[name] = ms
        if args.dim == 2:
            plot_traversal(pts, title=name, save_path=out_dir / f"{name.lower()}_traversal.png")
            plot_occupancy_heatmap(
                pts,
                grid_size=args.grid_size,
                title=f"{name} Occupancy",
                save_path=out_dir / f"{name.lower()}_occupancy.png",
            )

    plot_multiscale_profiles(
        profiles,
        dim=args.dim,
        title=f"Baseline Multiscale Locality (grid={args.grid_size}, dim={args.dim})",
        save_path=out_dir / "baselines_multiscale.png",
    )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "baselines_metrics.csv", index=False)
    cols = [
        "baseline",
        "sinkhorn",
        "empty_cell_pct",
        "fill_distance_max",
        "j_mean",
        "j_95",
        "j_max",
        "j_cv",
        "locality_alpha",
        "inv_loc_mean_u_gap",
    ]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
