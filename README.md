# Geometric Optimization of Continuous Neural Space-Filling Mappings

PyTorch implementation and experimental suite for learning continuous, locality-preserving neural space-filling approximations $f_\theta: [0,1] \to \Omega \subseteq [0,1]^n$ from target spatial samples—without discrete grid graphs or recursive geometric rules.

- **Paper:** [paper/main.pdf](paper/main.pdf) ([LaTeX source](paper/main.tex))
- **Author:** Abderrahmane Memmou (`abderrahmane.memmou@ensia.edu.dz`), National Higher School of Artificial Intelligence (ENSIA), Algeria

---

## Overview

Distribution matching alone ($P_\theta = (f_\theta)_\# U[0,1] \approx Q$) does not determine traversal geometry: distinct smooth parameterizations can induce nearly identical finite-resolution distributions while producing tangled, self-crossing paths with large spatial jumps.

This repository optimizes a composite geometric objective:

$$\mathcal{L}_{\text{total}} = \lambda_d \mathcal{L}_{\text{dist}} + \lambda_c \mathcal{L}_{\text{cont}} + \lambda_m \mathcal{L}_{\text{ms}} + \lambda_b \mathcal{L}_{\text{box}}$$

combining:
1. **Debiased Wasserstein-1 Sinkhorn divergence** (`losses/distribution.py`) — stabilized log-domain & fast matvec kernel-scaling OT with $\varepsilon$-annealing (plus Sliced Wasserstein for $N=4{,}096$ scaling).
2. **Constant-speed continuity regularization** (`losses/continuity.py`) — $N^{2/n}$-normalized consecutive squared step loss.
3. **Multiscale locality regularization** (`losses/multiscale.py`) — pre-saturation offset scaling ($\delta \in [10^{-3}, 0.1]$) via `var_log` and scale-normalized `energy` formulations.
4. **Boundary-safe parameterization & spectral-bias mitigation** (`models/`) — unconstrained linear output + quadratic box-hinge penalty (`heads.py`), evaluated across GELU MLPs, dyadic Fourier MLPs, and gradient-clipped SIRENs.

---

## Key Empirical Highlights

- **Traversal Continuity (5 seeds on $[0,1]^2$, `fourier_mlp`):** Continuity regularization reduces $J_{\max}$ from `0.1212 ± 0.0353` (Mode A) to `0.0439 ± 0.0034` (Mode B) / `0.0437 ± 0.0058` (Mode D) and $J_{95}$ from `0.0933` to `0.0329` (`~2.8×` reduction), while tuned SIREN (`lr=2e-4, grad_clip=1.0`, 3 seeds) reduces $J_{\max}$ by `11.5×` (`0.4755 → 0.0415`) and $J_{95}$ by `7.4×` (`0.2230 → 0.0300`).
- **Pareto Isolation:** $\mathcal{L}_{\text{cont}}$ drives the jump–occupancy frontier, while multiscale regularization consistently lowers Sinkhorn discrepancy by `18%–33%` (`1.15–1.30 × 10^-4` vs. `1.41–1.79 × 10^-4` for Mode B) at matched $J_{\max}$.
- **Resolution & Capacity Scaling:** Fixed-capacity smooth maps exhibit $J_{\max} = O(N^{-1})$ with a finite-length fill-distance floor (`~0.042–0.045`), contrasting with resolution-matched Hilbert curves ($J_{\max}, h_{\max} \propto N^{-1/2}$). Scaling capacity (`51k → 602k` params under $N=4{,}096$ SWD) lowers $h_{\max}$ from `0.0960` to `0.0312`.
- **Higher Dimensions ($n \in \{2, 3, 4\}$):** Mode D recovers the theoretical $1/n$ locality exponent (`0.560`, `0.400`, `0.253`) and improves $J_{\max}$, $J_{95}$, and inverse-locality gaps across 2D–4D.
- **Non-Uniform & Non-Convex Domains (`gmm`, `l_shape`, `annulus`):** On domains where masked Hilbert curves jump across voids (`void_travel=0.7925` on annulus, `0.5002` on L-shape), `Neural_ModeD` cuts void travel by `20×–108×` at $N=1{,}024$ (`34×–215×` vs. Mode A at dense $N=16{,}384$ validation), reduces 2D range-query seek runs by `2.1×–2.4×` over Mode A, and outperforms 2-opt TSP on worst-case jump $J_{\max}$ across all three domains while evaluating in $2.55\text{ ms}$ for $N=16{,}384$ on GPU.

---

## Repository Structure

```text
.
├── configs/
│   └── base.yaml                  # Default hyperparameters & loss weights
├── models/
│   ├── heads.py                   # linear+box, scaled_tanh, sigmoid output heads
│   ├── mlp.py                     # Standard GELU MLP
│   ├── fourier_mlp.py             # Dyadic / Gaussian Fourier-feature MLP
│   └── siren.py                   # Sinusoidal SIREN network
├── losses/
│   ├── distribution.py            # Stabilized debiased Sinkhorn, SWD, box loss
│   ├── continuity.py              # Normalized consecutive-step loss
│   └── multiscale.py              # var_log & scale-normalized energy losses
├── baselines/
│   ├── hilbert.py                 # 2D and n-D Hilbert curve (Skilling algorithm)
│   ├── morton.py                  # 2D and n-D Morton (Z-order) curve
│   ├── raster.py                  # Row-major raster & snake traversals
│   ├── random_curve.py            # Random grid/uniform baselines
│   ├── elastic_net.py             # Tuned 1D Elastic Net / SOM chain
│   └── tsp_curve.py               # Open Hamiltonian path via NN + 2-opt
├── evaluation/
│   ├── continuity.py              # J_mean, J_95, J_max, step CV, L_curve
│   ├── distribution.py            # Sinkhorn eval, occupancy variance, empty-cell %
│   ├── fill_distance.py           # Empirical fill distance h(P, Omega)
│   ├── locality.py                # D(delta), slope alpha, inverse neighbor gap
│   ├── downstream.py              # 2D range-query seeks & non-convex void crossings
│   ├── suite.py                   # Unified evaluation harness
│   └── visualization.py           # Traversal, occupancy, and multiscale plots
├── training/
│   ├── config.py                  # Config loader, model factory, domain samplers
│   ├── callbacks.py               # CSV/JSON logging & gradient-norm diagnostics
│   └── train.py                   # Single-run CLI trainer
├── scripts/
│   ├── eval_baselines.py          # Classical & Elastic Net baseline benchmark
│   ├── run_ablation.py            # Multi-seed Mode A/B/C/D & architecture runner
│   ├── run_phase_ce.py            # Multiscale variants & resolution scaling
│   ├── run_phase_f.py             # Higher-dimensional benchmark (n = 2, 3, 4)
│   ├── run_phase_g.py             # GMM, L-shape, Annulus + downstream benchmarks
│   ├── run_pareto_study.py        # Continuity-multiscale Pareto & sensitivity sweep
│   ├── run_capacity_and_inverse.py# Capacity scaling (SWD) & inverse mapper g_phi
│   ├── run_reviewer_diagnostics.py# Resolution-matched Hilbert & dense N=16384 checks
│   └── make_paper_figures.py      # Regenerates publication figures in paper/figures/
├── paper/
│   ├── main.tex
│   ├── main.pdf
│   ├── references.bib
│   └── figures/
└── tests/
    ├── test_baselines.py
    ├── test_losses.py
    └── test_models.py
```

---

## Setup

Tested with **Python 3.12**, **PyTorch 2.5.1+cu121** (CUDA GPU recommended; runs on CPU for small tests), `numpy`, `scipy`, `matplotlib`, `pandas`, `pyyaml`, and `tqdm`:

```bash
pip install torch numpy scipy matplotlib pandas pyyaml tqdm
```

Run the unit test suite (`gradcheck` on entropic OT, 2D/3D/4D Hilbert bijectivity & unit steps, TSP/downstream metrics, and model shapes):

```bash
python -m unittest discover -s tests -v
```

---

## Reproducing Experiments

```bash
# 1. Classical baselines (Hilbert, Morton, Snake, Raster, Random, Elastic Net)
python scripts/eval_baselines.py --grid-size 32 --with-elastic-net

# 2. Single training run (Modes A/B/C/D; architectures: mlp, fourier_mlp, siren)
python -m training.train --config configs/base.yaml --mode D --arch fourier_mlp --iterations 2500

# 3. Multi-seed ablation across Modes A, B, C, D
python scripts/run_ablation.py --modes A B C D --archs fourier_mlp --seeds 0 1 2 3 4 --iterations 2500

# 4. Multiscale variants & zero-retraining resolution generalization (32^2 -> 256^2)
python scripts/run_phase_ce.py --arch fourier_mlp --iterations 2500 --seeds 0 1 2

# 5. Higher-dimensional scaling (n = 2, 3, 4)
python scripts/run_phase_f.py --dims 2 3 4 --seeds 0 1 --iterations 2500

# 6. Non-uniform & non-convex domains (GMM, L-shape, Annulus + TSP/ElasticNet/Hilbert + downstream tasks)
python scripts/run_phase_g.py --arch fourier_mlp --iterations 2500 --seeds 0 1 2

# 7. Continuity-multiscale Pareto & sensitivity study
python scripts/run_pareto_study.py

# 8. Capacity scaling (SWD N=4096), inverse mapper g_phi, and dense N=16384 diagnostics
python scripts/run_reviewer_diagnostics.py
python scripts/run_capacity_and_inverse.py

# 9. Regenerate paper figures and compile LaTeX PDF
python scripts/make_paper_figures.py
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
