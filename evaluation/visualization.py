"""Diagnostic visualizations for space-filling curves and learned traversals."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np


def plot_traversal(
    points: np.ndarray,
    title: str = "Traversal",
    save_path: str | Path | None = None,
    show_jumps: bool = True,
) -> None:
    """Plot 2D parameter-colored traversal (or 2D projection for dim > 2)."""
    pts = points[:, :2]
    n_pts = len(pts)
    segments = np.stack([pts[:-1], pts[1:]], axis=1)
    u = np.linspace(0.0, 1.0, n_pts - 1)

    fig, axes = plt.subplots(1, 2 if show_jumps else 1, figsize=(11 if show_jumps else 5.5, 5.2))
    if not show_jumps:
        axes = [axes]

    ax = axes[0]
    lc = LineCollection(segments, cmap="viridis", array=u, linewidths=0.9)
    ax.add_collection(lc)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_aspect("equal")
    ax.set_title(f"{title}\n(parameter u)", fontsize=10)
    fig.colorbar(lc, ax=ax, fraction=0.046, pad=0.04, label="u")

    if show_jumps:
        ax2 = axes[1]
        dists = np.linalg.norm(points[1:] - points[:-1], axis=-1)
        vmax = max(float(np.quantile(dists, 0.99)), 1e-6)
        lc2 = LineCollection(segments, cmap="inferno", array=np.clip(dists, 0, vmax), linewidths=0.9)
        ax2.add_collection(lc2)
        ax2.set_xlim(-0.03, 1.03)
        ax2.set_ylim(-0.03, 1.03)
        ax2.set_aspect("equal")
        ax2.set_title(f"{title}\n(step ||dp||, max={dists.max():.4f})", fontsize=10)
        fig.colorbar(lc2, ax=ax2, fraction=0.046, pad=0.04, label="||dp||")

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160)
    plt.close(fig)


def plot_occupancy_heatmap(
    points: np.ndarray,
    grid_size: int = 32,
    title: str = "Spatial Occupancy",
    save_path: str | Path | None = None,
) -> None:
    """Plot 2D spatial cell-count heatmap."""
    pts = np.clip(points[:, :2], 0.0, 1.0 - 1e-9)
    hist, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=grid_size, range=[[0, 1], [0, 1]])

    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    im = ax.imshow(hist.T, origin="lower", extent=[0, 1, 0, 1], cmap="magma")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Points per cell")
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160)
    plt.close(fig)


def plot_multiscale_profiles(
    profiles: dict[str, dict[str, object]],
    dim: int = 2,
    title: str = "Multiscale Locality Profile",
    save_path: str | Path | None = None,
) -> None:
    """Plot `log D(delta)` vs `log delta` across multiple curves with `delta^(1/dim)` guide."""
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    all_deltas = []
    for name, prof in profiles.items():
        d = np.asarray(prof["deltas"])
        m = np.asarray(prof["mean_dists"])
        alpha = prof.get("locality_alpha", float("nan"))
        all_deltas.append(d)
        ax.loglog(d, m, marker="o", markersize=3.5, label=f"{name} (alpha={alpha:.2f})")

    if all_deltas:
        d_ref = np.geomspace(min(d.min() for d in all_deltas), max(d.max() for d in all_deltas), 50)
        ax.loglog(d_ref, 0.9 * (d_ref ** (1.0 / dim)), "k--", alpha=0.6, label=f"slope 1/{dim}")

    ax.set_xlabel(r"Parameter offset $\delta$")
    ax.set_ylabel(r"Mean spatial distance $D(\delta)$")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160)
    plt.close(fig)
