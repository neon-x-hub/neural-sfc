"""1D Elastic Net / Self-Organizing Map continuous non-neural baseline."""

from __future__ import annotations

from typing import Callable
import numpy as np
import torch


def fit_elastic_net(
    num_nodes: int = 1024,
    dim: int = 2,
    iterations: int = 2500,
    lr: float = 0.04,
    alpha_elastic: float = 0.005,
    sigma_start: float = 0.20,
    sigma_end: float = 0.015,
    batch_size: int = 1024,
    seed: int = 0,
    device: str | torch.device = "cpu",
    target_sampler: Callable[[int, torch.device], torch.Tensor] | None = None,
) -> np.ndarray:
    """Fit an open 1D elastic chain of `num_nodes` points to a target distribution `Q`.

    Minimizes soft attraction to target samples (Gaussian kernel width `sigma` annealed
    from `sigma_start` to `sigma_end`) plus consecutive spring tension `alpha_elastic`.
    """
    torch.manual_seed(seed)
    dev = torch.device(device)

    # Initialize along a small jittered circle/diagonal inside the domain center
    if target_sampler is not None:
        with torch.no_grad():
            init_pts = target_sampler(num_nodes, dev)
            center = init_pts.mean(dim=0, keepdim=True)
        t = torch.linspace(0.0, 2.0 * torch.pi, num_nodes, device=dev)
        if dim == 2:
            nodes = center + 0.15 * torch.stack([torch.cos(t), torch.sin(t)], dim=-1)
        else:
            u = torch.linspace(-0.15, 0.15, num_nodes, device=dev).unsqueeze(-1)
            nodes = center + u.expand(num_nodes, dim)
    else:
        t = torch.linspace(0.0, 1.0, num_nodes, device=dev).unsqueeze(-1)
        nodes = 0.25 + 0.5 * t.expand(num_nodes, dim)

    nodes = (nodes + 0.005 * torch.randn_like(nodes)).clamp(0.0, 1.0).detach().requires_grad_(True)
    optimizer = torch.optim.Adam([nodes], lr=lr)

    for step in range(iterations):
        frac = step / max(iterations - 1, 1)
        sigma = sigma_start * ((sigma_end / sigma_start) ** frac)
        if target_sampler is not None:
            targets = target_sampler(batch_size, dev)
        else:
            targets = torch.rand(batch_size, dim, device=dev)

        d2 = torch.cdist(targets, nodes, p=2.0).pow(2)
        weights = torch.softmax(-d2 / (2.0 * sigma * sigma), dim=1)
        loss_attract = (weights * d2).sum(dim=1).mean()

        diffs = nodes[1:] - nodes[:-1]
        loss_elastic = (num_nodes ** (2.0 / dim)) * diffs.pow(2).sum(dim=-1).mean()

        loss = loss_attract + alpha_elastic * loss_elastic
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            nodes.clamp_(0.0, 1.0)

    return nodes.detach().cpu().numpy()
