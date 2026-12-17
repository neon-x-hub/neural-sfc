"""Generate clean publication-quality figures for the LaTeX manuscript."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd
import torch

from baselines.elastic_net import fit_elastic_net
from baselines.hilbert import hilbert_from_grid_size
from baselines.tsp_curve import fit_tsp_path
from evaluation.locality import compute_multiscale_locality
from training.config import build_model, load_config, sample_target_domain


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    }
)


def _load_model_pts(run_dir: Path, n_pts: int = 1024) -> np.ndarray:
    cfg = load_config(run_dir / "config.yaml")
    model = build_model(cfg)
    state = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        u = torch.linspace(0.0, 1.0, n_pts).unsqueeze(-1)
        return model(u).numpy()


def _draw_curve(ax, pts: np.ndarray, title: str, cmap: str = "viridis", lw: float = 0.85) -> None:
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    u = np.linspace(0.0, 1.0, len(pts) - 1)
    lc = LineCollection(segs, cmap=cmap, array=u, linewidths=lw)
    ax.add_collection(lc)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_aspect("equal")
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_title(title, pad=4)


def _save_both(fig: plt.Figure, out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", dpi=220)
    fig.savefig(out_stem.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def make_fig1_hero(out_dir: Path) -> None:
    pts_a = _load_model_pts(Path("results/ablation_w1/fourier_mlp_modeA_seed0"))
    pts_d = _load_model_pts(Path("results/ablation_w1/fourier_mlp_modeD_seed0"))

    h64 = hilbert_from_grid_size(64, dim=2)
    ann_mask = ((h64[:, 0] - 0.5) ** 2 + (h64[:, 1] - 0.5) ** 2 >= 0.2**2) & (
        (h64[:, 0] - 0.5) ** 2 + (h64[:, 1] - 0.5) ** 2 <= 0.45**2
    )
    pts_h_ann = h64[ann_mask]
    pts_n_ann = _load_model_pts(Path("results/phase_g_full/annulus_fourier_mlp_modeD_s0"))

    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.05))
    _draw_curve(axes[0], pts_a, "(a) Dist-Only (Mode A)\n$J_{\\max}=0.096$, $L=48.2$")
    _draw_curve(axes[1], pts_d, "(b) Full Reg. (Mode D)\n$J_{\\max}=0.044$, $L=24.0$")
    _draw_curve(axes[2], pts_h_ann, "(c) Masked Hilbert (Annulus)\n$J_{\\max}=0.422$, $5$ void jumps")
    _draw_curve(axes[3], pts_n_ann, "(d) Neural Mode D (Annulus)\n$J_{\\max}=0.044$, $0$ void jumps")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.subplots_adjust(wspace=0.14)
    _save_both(fig, out_dir / "fig1_hero")


def make_fig2_ablations(out_dir: Path) -> None:
    specs = [
        ("A", "results/ablation_w1/fourier_mlp_modeA_seed0", "(a) Mode A: Dist Only\n$J_{\\max}=0.096$, $\\alpha=0.36$"),
        ("B", "results/ablation_w1/fourier_mlp_modeB_seed0", "(b) Mode B: +Continuity\n$J_{\\max}=0.041$, $\\alpha=0.54$"),
        ("C", "results/ablation_w1/fourier_mlp_modeC_seed0", "(c) Mode C: +Multiscale\n$J_{\\max}=0.091$, $\\alpha=0.41$"),
        ("D", "results/ablation_w1/fourier_mlp_modeD_seed0", "(d) Mode D: Full Objective\n$J_{\\max}=0.044$, $\\alpha=0.57$"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.05))
    for i, (_, path, title) in enumerate(specs):
        _draw_curve(axes[i], _load_model_pts(Path(path)), title)
        if i > 0:
            axes[i].set_yticklabels([])
    fig.subplots_adjust(wspace=0.14)
    _save_both(fig, out_dir / "fig2_ablations")


def make_fig3_architectures(out_dir: Path) -> None:
    specs = [
        ("results/arch_study/mlp_modeD_seed0", "(a) Standard GELU MLP\nEmpty $=75.0\\%$, $L=7.0$"),
        ("results/ablation_w1/fourier_mlp_modeD_seed0", "(b) Dyadic Fourier MLP\nEmpty $=32.0\\%$, $J_{\\max}=0.044$"),
        ("results/arch_study_siren_3seed/siren_tuned_modeD_s0", "(c) Tuned SIREN ($\\mathrm{lr}=2{\\cdot}10^{-4}$)\nEmpty $=30.6\\%$, $S_\\varepsilon=0.00009$"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.15))
    for i, (path, title) in enumerate(specs):
        _draw_curve(axes[i], _load_model_pts(Path(path)), title)
        if i > 0:
            axes[i].set_yticklabels([])
    fig.subplots_adjust(wspace=0.14)
    _save_both(fig, out_dir / "fig3_architectures")


def make_fig4_multiscale_res(out_dir: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.0, 3.55))

    curves = {
        "Hilbert ($32{\\times}32$)": hilbert_from_grid_size(32, dim=2),
        "Mode A (Dist)": _load_model_pts(Path("results/ablation_w1/fourier_mlp_modeA_seed0")),
        "Mode B (+Cont)": _load_model_pts(Path("results/ablation_w1/fourier_mlp_modeB_seed0")),
        "Mode D (Full)": _load_model_pts(Path("results/ablation_w1/fourier_mlp_modeD_seed0")),
    }
    colors = ["black", "#d95f02", "#1b9e77", "#7570b3"]
    for (name, pts), col in zip(curves.items(), colors):
        ms = compute_multiscale_locality(pts)
        ax1.loglog(ms["deltas"], ms["mean_dists"], marker="o", markersize=3, lw=1.4, color=col,
                   label=f"{name} ($\\alpha={ms['locality_alpha']:.2f}$)")

    d_ref = np.geomspace(1e-3, 0.4, 50)
    ax1.loglog(d_ref, 0.9 * (d_ref ** 0.5), "k--", alpha=0.5, lw=1.0, label="Slope $1/2$")
    ax1.set_xlabel(r"Parameter offset $\delta$")
    ax1.set_ylabel(r"Mean spatial distance $D(\delta)$")
    ax1.set_title("(a) Multiscale Locality Profile")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="lower right", frameon=True, fontsize=6.8)

    df_match = pd.read_csv("results/reviewer_rebuttal/resolution_matched_comparison.csv")
    h_grp = df_match[df_match["method"] == "Hilbert_Matched"].groupby("eval_grid").mean(numeric_only=True)
    n_grp = df_match[df_match["method"] == "Neural_FixedCap"].groupby("eval_grid").mean(numeric_only=True)
    ax2.loglog(n_grp["n_eval"], n_grp["j_max"], "o-", color="#7570b3", lw=1.5, label=r"Neural $J_{\max}\propto N^{-1}$")
    ax2.loglog(n_grp["n_eval"], n_grp["fill_distance_max"], "^--", color="#d95f02", lw=1.5, label=r"Neural Fill $h_{\max}$")
    ax2.loglog(h_grp["n_eval"], h_grp["j_max"], "s-", color="black", lw=1.4, label=r"Hilbert $J_{\max}\propto N^{-1/2}$")
    ax2.loglog(h_grp["n_eval"], h_grp["fill_distance_max"], "v--", color="gray", lw=1.4, label=r"Hilbert Fill $h_{\max}$")
    ax2.set_xlabel("Evaluation sample count $N$")
    ax2.set_ylabel("Spatial distance")
    ax2.set_title("(b) Resolution Scaling vs. Hilbert")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="lower left", frameon=True, fontsize=6.8)

    df_cap = pd.read_csv("results/reviewer_rebuttal/capacity_scaling.csv")
    cap_order = ["cap_K4_W128", "cap_K8_W256", "cap_K12_W384"]
    cap_mean = df_cap.groupby("capacity").mean(numeric_only=True).loc[cap_order]
    ax3.plot(cap_mean["params"] / 1000.0, cap_mean["fill_max"], "o-", color="#d95f02", lw=1.6, label=r"Fill dist. $h_{\max}$")
    ax3.plot(cap_mean["params"] / 1000.0, cap_mean["fill_mean"], "s--", color="#1b9e77", lw=1.5, label=r"Fill dist. $h_{\mathrm{mean}}$")
    ax3.set_xlabel("Model parameters (thousands)")
    ax3.set_ylabel(r"Fill distance ($64{\times}64$ probe)")
    ax3.set_title("(c) Capacity Scaling (SWD $N=4{,}096$)")
    ax3.grid(True, alpha=0.25)
    ax3.legend(loc="upper right", frameon=True, fontsize=7.2)

    fig.tight_layout()
    _save_both(fig, out_dir / "fig4_multiscale_res")


def make_fig6_pareto(out_dir: Path) -> None:
    df_p = pd.read_csv("results/pareto_study/pareto_all_runs.csv")
    df_5 = pd.read_csv("results/ablation_w1/ablation_5seed_combined.csv")
    df_ce = pd.read_csv("results/phase_ce_3seed/phase_ce_all_runs.csv")

    # Assemble Mode B curve (0.0005, 0.001, 0.002, 0.004, 0.008)
    b_rows = df_p[df_p["group"] == "pareto_modeB"].groupby("lambda_c").mean(numeric_only=True).reset_index()
    b004 = df_5[df_5["mode"] == "B"].mean(numeric_only=True)
    b_all = pd.concat(
        [b_rows, pd.DataFrame([{"lambda_c": 0.004, **b004.to_dict()}])],
        ignore_index=True,
    ).sort_values("lambda_c")

    # Assemble var_log curve at lc=0.002 (lm = 0.001, 0.003, 0.01)
    v_rows = df_p[df_p["group"] == "pareto_varlog"].groupby("lambda_m").mean(numeric_only=True).reset_index()
    v003 = df_ce[df_ce["variant"] == "varlog_lam002"].mean(numeric_only=True)
    v_all = pd.concat(
        [v_rows, pd.DataFrame([{"lambda_m": 0.003, **v003.to_dict()}])],
        ignore_index=True,
    ).sort_values("lambda_m")

    # Assemble energy curve at lc=0.002 (lm = 0.0005, 0.002, 0.005)
    e_rows = df_p[df_p["group"] == "pareto_energy"].groupby("lambda_m").mean(numeric_only=True).reset_index()
    e002 = df_ce[df_ce["variant"] == "energy_lam002"].mean(numeric_only=True)
    e_all = pd.concat(
        [e_rows, pd.DataFrame([{"lambda_m": 0.002, **e002.to_dict()}])],
        ignore_index=True,
    ).sort_values("lambda_m")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6))
    ax1.plot(b_all["j_max"], b_all["empty_cell_pct"], "o-", color="#1b9e77", lw=1.6, label=r"Mode B ($\lambda_c$ sweep, $\lambda_m=0$)")
    ax1.plot(v_all["j_max"], v_all["empty_cell_pct"], "s--", color="#7570b3", lw=1.6, label=r"Mode D var_log ($\lambda_c=0.002$, $\lambda_m$ sweep)")
    ax1.plot(e_all["j_max"], e_all["empty_cell_pct"], "^:", color="#d95f02", lw=1.6, label=r"Mode D energy ($\lambda_c=0.002$, $\lambda_m$ sweep)")
    ax1.set_xlabel(r"Maximum jump $J_{\max}$ $\downarrow$")
    ax1.set_ylabel(r"Empty cells (%) $\downarrow$")
    ax1.set_title(r"(a) Jump Continuity vs. Occupancy Pareto")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", frameon=True, fontsize=7.2)

    ax2.plot(b_all["j_max"], b_all["sinkhorn"] * 1e4, "o-", color="#1b9e77", lw=1.6, label=r"Mode B ($\lambda_m=0$)")
    ax2.plot(v_all["j_max"], v_all["sinkhorn"] * 1e4, "s--", color="#7570b3", lw=1.6, label=r"Mode D var_log")
    ax2.plot(e_all["j_max"], e_all["sinkhorn"] * 1e4, "^:", color="#d95f02", lw=1.6, label=r"Mode D energy")
    ax2.set_xlabel(r"Maximum jump $J_{\max}$ $\downarrow$")
    ax2.set_ylabel(r"Sinkhorn divergence ($\times 10^{-4}$) $\downarrow$")
    ax2.set_title(r"(b) Jump Continuity vs. Distribution Match")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", frameon=True, fontsize=7.2)

    fig.tight_layout()
    _save_both(fig, out_dir / "fig6_pareto")


def make_fig5_phase_g(out_dir: Path) -> None:
    torch.manual_seed(0)
    gmm_samp = sample_target_domain(1024, 2, "gmm", device="cpu").numpy()
    gmm_tsp = fit_tsp_path(gmm_samp, max_2opt_passes=40)
    gmm_en = fit_elastic_net(1024, 2, 2500, alpha_elastic=0.0008, seed=0, device="cpu",
                             target_sampler=lambda n, d: sample_target_domain(n, 2, "gmm", device=d))
    gmm_a = _load_model_pts(Path("results/phase_g_full/gmm_fourier_mlp_modeA_s0"))
    gmm_d = _load_model_pts(Path("results/phase_g_full/gmm_fourier_mlp_modeD_s0"))

    l_samp = sample_target_domain(1024, 2, "l_shape", device="cpu").numpy()
    l_tsp = fit_tsp_path(l_samp, max_2opt_passes=40)
    l_en = fit_elastic_net(1024, 2, 2500, alpha_elastic=0.0008, seed=0, device="cpu",
                           target_sampler=lambda n, d: sample_target_domain(n, 2, "l_shape", device=d))
    h64 = hilbert_from_grid_size(64, dim=2)
    l_hilb = h64[~((h64[:, 0] > 0.5) & (h64[:, 1] > 0.5))]
    l_d = _load_model_pts(Path("results/phase_g_full/l_shape_fourier_mlp_modeD_s0"))

    fig, axes = plt.subplots(2, 4, figsize=(12.2, 6.1))
    top = [
        (gmm_a, "GMM: Neural Mode A\n$J_{\\max}=0.233$, Runs $=13.7$"),
        (gmm_en, "GMM: Elastic Net\n$S_\\varepsilon=0.0014$, $J_{\\max}=0.066$"),
        (gmm_tsp, "GMM: TSP (2-opt)\n$J_{\\max}=0.244$, Runs $=5.3$"),
        (gmm_d, "GMM: Neural Mode D\n$J_{\\max}=0.076$, $S_\\varepsilon=0.0003$"),
    ]
    bot = [
        (l_hilb, "L-shape: Masked Hilbert\n$J_{\\max}=0.500$, Void $=0.500$"),
        (l_en, "L-shape: Elastic Net\n$S_\\varepsilon=0.0004$, Void $=0.075$"),
        (l_tsp, "L-shape: TSP (2-opt)\n$J_{\\max}=0.093$, Void $=0.009$"),
        (l_d, "L-shape: Neural Mode D\n$J_{\\max}=0.046$, Void $=0.025$"),
    ]
    for col_idx, (pts, title) in enumerate(top):
        _draw_curve(axes[0, col_idx], pts, title, lw=0.75)
        axes[0, col_idx].set_xticklabels([])
        if col_idx > 0:
            axes[0, col_idx].set_yticklabels([])
    for col_idx, (pts, title) in enumerate(bot):
        _draw_curve(axes[1, col_idx], pts, title, lw=0.75)
        if col_idx > 0:
            axes[1, col_idx].set_yticklabels([])
    fig.subplots_adjust(wspace=0.14, hspace=0.26)
    _save_both(fig, out_dir / "fig5_phase_g")


def main() -> None:
    out_dir = Path("paper/figures")
    make_fig1_hero(out_dir)
    make_fig2_ablations(out_dir)
    make_fig3_architectures(out_dir)
    make_fig4_multiscale_res(out_dir)
    make_fig5_phase_g(out_dir)
    make_fig6_pareto(out_dir)
    print(f"Generated all paper figures in {out_dir}")


if __name__ == "__main__":
    main()
