"""Main training script for geometric optimization of neural space-filling mappings."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import yaml

from evaluation.suite import evaluate_traversal
from evaluation.visualization import (
    plot_multiscale_profiles,
    plot_occupancy_heatmap,
    plot_traversal,
)
from losses.continuity import continuity_loss
from losses.distribution import (
    box_boundary_loss,
    sinkhorn_divergence,
    sliced_wasserstein_distance,
)
from losses.multiscale import multiscale_loss
from training.callbacks import MetricsLogger, compute_grad_norm
from training.config import (
    apply_ablation_mode,
    build_model,
    load_config,
    sample_parameters,
    sample_target_domain,
)


def resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _current_sinkhorn_eps(cfg: dict[str, Any], step: int, total_steps: int) -> float:
    lcfg = cfg["loss"]
    eps_end = float(lcfg["sinkhorn_eps"])
    if not bool(lcfg.get("sinkhorn_anneal", False)):
        return eps_end
    eps_start = float(lcfg.get("sinkhorn_eps_start", eps_end))
    # Anneal exponentially over first 60% of training, then hold at eps_end
    progress = min(step / max(0.6 * total_steps, 1.0), 1.0)
    return eps_start * ((eps_end / eps_start) ** progress)


def evaluate_model(
    model: torch.nn.Module,
    cfg: dict[str, Any],
    device: torch.device,
) -> tuple[np.ndarray, dict[str, float], dict[str, object]]:
    """Sample the trained continuous model on an independent uniform evaluation grid."""
    model.eval()
    eval_cfg = cfg["evaluation"]
    dim = int(cfg["domain"]["dim"])
    dist_name = str(cfg["domain"]["distribution"])
    grid_size = int(eval_cfg["eval_grid_size"])
    n_eval = grid_size**dim

    with torch.no_grad():
        u = torch.linspace(0.0, 1.0, n_eval, device=device).unsqueeze(-1)
        pts = model(u).detach().cpu().numpy()
        ref = (
            sample_target_domain(
                int(eval_cfg["sinkhorn_eval_samples"]),
                dim=dim,
                distribution=dist_name,
                q_sampling="uniform",
                device=device,
            )
            .cpu()
            .numpy()
        )

    metrics, ms_profile = evaluate_traversal(
        points=pts,
        reference=ref,
        grid_size=grid_size,
        fill_grid_size=int(eval_cfg["fill_grid_size"]),
        sinkhorn_eps=float(cfg["loss"]["sinkhorn_eps"]),
        sinkhorn_max_samples=int(eval_cfg["sinkhorn_eval_samples"]),
        seed=int(cfg["experiment"]["seed"]),
    )
    model.train()
    return pts, metrics, ms_profile


def run_training(cfg: dict[str, Any], run_dir: Path | None = None) -> dict[str, Any]:
    """Execute one full training run and return final evaluation metrics."""
    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)
    device = resolve_device(str(cfg["experiment"].get("device", "auto")))

    if run_dir is None:
        run_dir = Path(cfg["experiment"]["output_dir"]) / str(cfg["experiment"]["name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)

    logger = MetricsLogger(run_dir)
    model = build_model(cfg).to(device)

    tcfg = cfg["training"]
    lcfg = cfg["loss"]
    scfg = cfg["sampling"]
    dcfg = cfg["domain"]

    total_iters = int(tcfg["iterations"])
    lr = float(tcfg["lr"])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_iters, eta_min=float(tcfg.get("min_lr", 5e-5))
        )
        if str(tcfg.get("lr_schedule", "cosine")) == "cosine"
        else None
    )

    dim = int(dcfg["dim"])
    dist_name = str(dcfg["distribution"])
    n_samples = int(scfg["num_samples"])
    u_strat = str(scfg["u_sampling"])
    q_strat = str(scfg["q_sampling"])

    lam_d = float(lcfg["lambda_distribution"])
    lam_c = float(lcfg["lambda_continuity"])
    lam_m = float(lcfg["lambda_multiscale"])
    lam_b = float(lcfg.get("lambda_box", 10.0))
    head_type = str(cfg["model"].get("head", "linear"))

    start_time = time.time()
    best_sinkhorn = float("inf")

    for step in range(1, total_iters + 1):
        u = sample_parameters(n_samples, strategy=u_strat, device=device)
        points = model(u)
        ref = sample_target_domain(
            n_samples,
            dim=dim,
            distribution=dist_name,
            q_sampling=q_strat,
            device=device,
        )

        # Distribution loss
        dist_type = str(lcfg.get("distribution_type", "sinkhorn"))
        if dist_type == "sinkhorn":
            eps_curr = _current_sinkhorn_eps(cfg, step - 1, total_iters)
            loss_d = sinkhorn_divergence(
                points,
                ref,
                eps=eps_curr,
                n_iters=int(lcfg.get("sinkhorn_iters", 60)),
                p=int(lcfg.get("sinkhorn_p", 2)),
            )
        elif dist_type == "sliced_wasserstein":
            loss_d = sliced_wasserstein_distance(
                points,
                ref,
                num_projections=int(lcfg.get("swd_projections", 128)),
                p=int(lcfg.get("sinkhorn_p", 2)),
            )
        else:
            raise ValueError(f"Unknown distribution_type={dist_type!r}")

        # Continuity loss
        if lam_c > 0.0:
            loss_c = continuity_loss(
                points,
                dim=dim,
                normalize=bool(lcfg.get("continuity_normalize", True)),
            )
        else:
            loss_c = torch.zeros((), device=device)

        # Multiscale locality loss
        if lam_m > 0.0:
            loss_m = multiscale_loss(
                model=model,
                dim=dim,
                min_delta=float(lcfg.get("multiscale_min_delta", 1e-3)),
                max_delta=float(lcfg.get("multiscale_max_delta", 0.1)),
                num_scales=int(lcfg.get("multiscale_num_scales", 8)),
                batch_pairs=int(lcfg.get("multiscale_batch_pairs", 1024)),
                mode=str(lcfg.get("multiscale_type", "var_log")),
                device=device,
            )
        else:
            loss_m = torch.zeros((), device=device)

        # Soft box penalty for linear / scaled_tanh heads
        if head_type in {"linear", "scaled_tanh"} and lam_b > 0.0:
            loss_b = box_boundary_loss(points)
        else:
            loss_b = torch.zeros((), device=device)

        total_loss = lam_d * loss_d + lam_c * loss_c + lam_m * loss_m + lam_b * loss_b

        if step % int(tcfg["log_interval"]) == 0 or step == 1:
            g_d = compute_grad_norm(lam_d * loss_d, model) if lam_d > 0 else 0.0
            g_c = compute_grad_norm(lam_c * loss_c, model) if lam_c > 0 else 0.0
            g_m = compute_grad_norm(lam_m * loss_m, model) if lam_m > 0 else 0.0
            logger.log_train(
                {
                    "step": step,
                    "loss_total": float(total_loss.item()),
                    "loss_dist": float(loss_d.item()),
                    "loss_cont": float(loss_c.item()),
                    "loss_ms": float(loss_m.item()),
                    "loss_box": float(loss_b.item()),
                    "grad_dist": g_d,
                    "grad_cont": g_c,
                    "grad_ms": g_m,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "elapsed_s": time.time() - start_time,
                }
            )

        optimizer.zero_grad()
        total_loss.backward()
        grad_clip = float(tcfg.get("grad_clip", 0.0))
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        if step % int(tcfg["eval_interval"]) == 0 or step == total_iters:
            pts, metrics, ms_profile = evaluate_model(model, cfg, device)
            logger.log_eval({"step": step, **metrics})
            if metrics["sinkhorn"] < best_sinkhorn:
                best_sinkhorn = metrics["sinkhorn"]
                torch.save(model.state_dict(), run_dir / "best_model.pt")

            if step % int(tcfg["vis_interval"]) == 0 or step == total_iters:
                plot_traversal(
                    pts,
                    title=f"{cfg['experiment']['name']} (step {step})",
                    save_path=run_dir / f"traversal_step_{step}.png",
                )
                plot_occupancy_heatmap(
                    pts,
                    grid_size=int(cfg["evaluation"]["eval_grid_size"]),
                    title=f"Occupancy (step {step})",
                    save_path=run_dir / f"occupancy_step_{step}.png",
                )
                plot_multiscale_profiles(
                    {cfg["experiment"]["name"]: ms_profile},
                    dim=dim,
                    save_path=run_dir / f"multiscale_step_{step}.png",
                )

        if step % int(tcfg["checkpoint_interval"]) == 0 or step == total_iters:
            torch.save(
                {
                    "step": step,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": cfg,
                },
                run_dir / f"checkpoint_{step}.pt",
            )

    _, final_metrics, _ = evaluate_model(model, cfg, device)
    summary = {
        "experiment": cfg["experiment"]["name"],
        "device": str(device),
        "elapsed_s": time.time() - start_time,
        "final_metrics": final_metrics,
    }
    logger.save_summary(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a neural space-filling mapping.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--mode", type=str, default=None, choices=["A", "B", "C", "D"])
    parser.add_argument("--arch", type=str, default=None, choices=["mlp", "fourier_mlp", "siren"])
    parser.add_argument("--head", type=str, default=None, choices=["linear", "scaled_tanh", "sigmoid"])
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = apply_ablation_mode(cfg, args.mode)
    if args.arch is not None:
        cfg["model"]["arch"] = args.arch
    if args.head is not None:
        cfg["model"]["head"] = args.head
    if args.iterations is not None:
        cfg["training"]["iterations"] = args.iterations
    if args.seed is not None:
        cfg["experiment"]["seed"] = args.seed
    if args.name is not None:
        cfg["experiment"]["name"] = args.name
    elif args.mode is not None or args.arch is not None:
        cfg["experiment"]["name"] = f"mode_{args.mode or 'custom'}_{cfg['model']['arch']}_s{cfg['experiment']['seed']}"
    if args.output_dir is not None:
        cfg["experiment"]["output_dir"] = args.output_dir

    summary = run_training(cfg)
    print(f"Finished {summary['experiment']} in {summary['elapsed_s']:.1f}s")
    for k, v in summary["final_metrics"].items():
        print(f"  {k}: {v:.5f}")


if __name__ == "__main__":
    main()
