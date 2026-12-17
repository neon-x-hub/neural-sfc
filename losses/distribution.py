"""Debiased log-domain Sinkhorn divergence, Sliced Wasserstein, and box penalty."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def _pairwise_cost(x: torch.Tensor, y: torch.Tensor, p: int = 2) -> torch.Tensor:
    """Compute smooth pairwise transport cost between `x: (N, D)` and `y: (M, D)`."""
    diff = x.unsqueeze(1) - y.unsqueeze(0)
    sq_dist = diff.pow(2).sum(dim=-1)
    if p == 2:
        return 0.5 * sq_dist
    if p == 1:
        return torch.sqrt(sq_dist + 1e-12)
    raise ValueError(f"Unsupported cost order p={p}; expected 1 or 2.")


def _sinkhorn_potentials_fast(
    cost: torch.Tensor,
    eps: float,
    n_iters: int,
    symmetric: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fast matvec Sinkhorn in kernel domain when `max(cost)/eps <= 75`; returns None on underflow."""
    if float(cost.max().item()) / eps > 75.0:
        return None

    n, m = cost.shape
    a = 1.0 / n
    b = 1.0 / m
    k_mat = torch.exp(-cost / eps)

    if symmetric:
        u = torch.full((n,), a, device=cost.device, dtype=cost.dtype)
        for _ in range(n_iters):
            kv = k_mat @ u
            if not torch.all(kv > 1e-30):
                return None
            u = 0.5 * (u + a / kv)
        kv = k_mat @ u
        if not torch.all(kv > 1e-30):
            return None
        u = a / kv
        f = eps * (torch.log(u) + math.log(n))
        return f, f

    u = torch.full((n,), a, device=cost.device, dtype=cost.dtype)
    v = torch.full((m,), b, device=cost.device, dtype=cost.dtype)
    k_t = k_mat.t()
    for _ in range(n_iters):
        kv = k_mat @ v
        if not torch.all(kv > 1e-30):
            return None
        u = a / kv
        ku = k_t @ u
        if not torch.all(ku > 1e-30):
            return None
        v = b / ku
    f = eps * (torch.log(u) + math.log(n))
    g = eps * (torch.log(v) + math.log(m))
    return f, g


def _sinkhorn_potentials_log(
    cost: torch.Tensor,
    eps: float,
    n_iters: int,
    symmetric: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve log-domain Sinkhorn dual potentials `(f, g)` for uniform marginals."""
    fast = _sinkhorn_potentials_fast(cost, eps=eps, n_iters=n_iters, symmetric=symmetric)
    if fast is not None:
        return fast

    n, m = cost.shape
    log_a = -math.log(n)
    log_b = -math.log(m)

    f = torch.zeros(n, device=cost.device, dtype=cost.dtype)
    g = torch.zeros(m, device=cost.device, dtype=cost.dtype)

    if symmetric:
        # Symmetric damped updates converge ~2x faster for auto-correlation OT(P, P)
        for _ in range(n_iters):
            f_next = -eps * torch.logsumexp((f.unsqueeze(0) - cost) / eps + log_a, dim=1)
            f = 0.5 * (f + f_next)
        # One final undamped projection to ensure marginal accuracy
        f = -eps * torch.logsumexp((f.unsqueeze(0) - cost) / eps + log_a, dim=1)
        return f, f

    for _ in range(n_iters):
        f = -eps * torch.logsumexp((g.unsqueeze(0) - cost) / eps + log_b, dim=1)
        g = -eps * torch.logsumexp((f.unsqueeze(1) - cost) / eps + log_a, dim=0)
    return f, g


def _entropic_ot(
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float = 0.01,
    n_iters: int = 60,
    p: int = 2,
    symmetric: bool = False,
) -> torch.Tensor:
    """Compute entropic OT with Envelope-Theorem gradient wrt `(x, y)`."""
    n = x.shape[0]
    m = y.shape[0]
    with torch.no_grad():
        c_det = _pairwise_cost(x.detach(), y.detach(), p=p)
        f_det, g_det = _sinkhorn_potentials_log(c_det, eps=eps, n_iters=n_iters, symmetric=symmetric)
        pi_det = torch.exp((f_det.unsqueeze(1) + g_det.unsqueeze(0) - c_det) / eps) / (n * m)
        dual_val = f_det.mean() + g_det.mean()
        primal_det = (pi_det * c_det).sum()

    c = _pairwise_cost(x, y, p=p)
    primal = (pi_det * c).sum()
    return primal + (dual_val - primal_det)


def sinkhorn_divergence(
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float = 0.01,
    n_iters: int = 60,
    p: int = 2,
) -> torch.Tensor:
    """Compute debiased Sinkhorn divergence `S_eps(P, Q) = OT(P,Q) - 0.5*OT(P,P) - 0.5*OT(Q,Q)`."""
    ot_xy = _entropic_ot(x, y, eps=eps, n_iters=n_iters, p=p, symmetric=False)
    ot_xx = _entropic_ot(x, x, eps=eps, n_iters=n_iters, p=p, symmetric=True)
    if x.data_ptr() == y.data_ptr() and x.shape == y.shape:
        ot_yy = ot_xx
    else:
        with torch.no_grad():
            c_yy = _pairwise_cost(y.detach(), y.detach(), p=p)
            f_yy, _ = _sinkhorn_potentials_log(c_yy, eps=eps, n_iters=n_iters, symmetric=True)
            ot_yy = 2.0 * f_yy.mean()
    return torch.clamp(ot_xy - 0.5 * ot_xx - 0.5 * ot_yy, min=0.0)


def sliced_wasserstein_distance(
    x: torch.Tensor,
    y: torch.Tensor,
    num_projections: int = 128,
    p: int = 2,
) -> torch.Tensor:
    """Compute O(K N log N) Sliced Wasserstein distance for large-N multiresolution runs."""
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"SWD requires equal sample counts, got {x.shape[0]} vs {y.shape[0]}")
    dim = x.shape[1]
    proj = torch.randn(dim, num_projections, device=x.device, dtype=x.dtype)
    proj = F.normalize(proj, dim=0)

    x_proj, _ = torch.sort(x @ proj, dim=0)
    y_proj, _ = torch.sort(y @ proj, dim=0)
    diff = x_proj - y_proj
    if p == 2:
        return 0.5 * diff.pow(2).mean()
    if p == 1:
        return diff.abs().mean()
    raise ValueError(f"Unsupported order p={p}")


def box_boundary_loss(points: torch.Tensor) -> torch.Tensor:
    """Quadratic hinge penalty keeping unconstrained outputs inside `[0, 1]^n`."""
    below = F.relu(-points)
    above = F.relu(points - 1.0)
    return (below.pow(2) + above.pow(2)).sum(dim=-1).mean()
