# Geometric Optimization of Neural Space-Filling Mappings
## Learning locality-preserving continuous traversals through distribution matching and geometric regularization

**Research specification — Version 2.1 (Refined Design)**

**Research status:** Experimental implementation & validation  
**Primary domain:** Machine Learning / Neural Generative Models / Geometric Optimization  
**Initial target:** Two-dimensional unit square (with non-uniform & non-convex extensions)  
**Framework:** PyTorch (CUDA)  
**Research approach:** Unsupervised neural optimization  

---

## Summary of Design Refinements (v2.0 → v2.1)

Based on mathematical and empirical analysis of [IDEAv1.md](IDEAv1.md), this specification incorporates six concrete refinements before implementation:

1. **Boundary Parameterization (Replacing Sigmoid-Only):** Standard `Sigmoid` saturates near $0$ and $1$, starving gradients at the edges/corners where $U([0,1]^n)$ has full density. We make **Unconstrained Linear + Soft Box Penalty** and **Scaled Tanh** ($0.5 + 0.55\tanh(\cdot)$) the primary output parameterizations, keeping `Sigmoid` as a controlled ablation.
2. **Debiased Log-Domain Sinkhorn & Reference Sampling:** Naive entropic OT suffers from shrinkage toward the mean. We specify **debiased Sinkhorn divergence** $S_\varepsilon(P, Q) = \mathrm{OT}_\varepsilon(P,Q) - \tfrac{1}{2}\mathrm{OT}_\varepsilon(P,P) - \tfrac{1}{2}\mathrm{OT}_\varepsilon(Q,Q)$ in log-domain, **jittered stratified / QMC reference grids** to cut Poisson clumping variance, and **Sliced Wasserstein** as a scalable $O(N\log N)$ alternative for large-$N$ ($N > 2048$) multiresolution runs.
3. **Early Spectral-Bias Mitigation:** A plain GELU MLP faces severe spectral bias (Wang et al., 2025; Rahaman et al., 2019), which can confound loss ablations. We introduce **Fourier-feature MLPs** alongside standard MLPs early (Phases B–C), rather than deferring all architecture tests until Phase D.
4. **Refined Multiscale Regularization & Scale Window:** Bounded domain diameter ($\sqrt{n}$) causes $D(\delta)$ to saturate for large $\delta$ ($\delta \gtrsim 0.25$ in 2D) even on an exact Hilbert curve. We restrict $\delta_j$ to the **pre-saturation scaling regime** $\delta_j \in [1/N, 0.1]$ and evaluate a **scale-normalized energy** baseline alongside `Var(log(s_j + eps))`.
5. **Resolution Generalization Reframing:** A curve trained purely at $N=1024$ only requires arc length $L \approx 32$ to cover $[0,1]^2$, imposing a hard geometric lower bound on fill distance ($\gtrsim 1/64$) regardless of denser test sampling. Phase E explicitly separates **fixed-scale capacity limits** from **multiresolution training** (variable $\delta$ and larger-$N$ Sliced Wasserstein / mini-batch Sinkhorn).
6. **Motivating Beyond Uniform $[0,1]^2$ + Classical Continuous Baseline:** On uniform $[0,1]^n$, Hilbert/Morton curves are exact and $O(1)$. To establish clear practical utility, we add a **1D Elastic Net / Self-Organizing Map** classical continuous baseline and **Phase G (Non-Uniform Densities & Non-Convex Domains)** where recursive grid curves cannot directly apply.

---

# 1. Abstract

This experiment investigates whether explicit geometric optimization can improve the traversal properties of neural space-filling mappings.

Recent research has demonstrated that neural networks can approximate higher-dimensional spatial distributions using lower-dimensional input distributions, including mappings from a one-dimensional uniform distribution to higher-dimensional spaces (Wang et al., 2025).

However, distribution matching and traversal optimization are not equivalent objectives. If $f_\theta:[0,1]\to[0,1]^n$ achieves $(f_\theta)_\# U[0,1] = Q$, composing $f_\theta$ with any measure-preserving bijection on $[0,1]$ yields the exact same pushforward distribution while arbitrarily scrambling traversal order.

We propose a continuous neural mapping:

\[
f_\theta:[0,1]\rightarrow \Omega \subseteq [0,1]^n
\]

trained with a composite objective combining:
1. **Debiased spatial distribution matching** (Sinkhorn divergence / Sliced Wasserstein).
2. **Consecutive-point continuity / constant-speed regularization**.
3. **Multiscale locality regularization** in the pre-saturation scaling regime.

The resulting mappings are benchmarked against classical space-filling curves (Hilbert, Morton, Raster), continuous chain optimization (1D Elastic Net / SOM), and distribution-only neural baselines.

**Primary research question:**  
*Can explicit geometric and multiscale locality objectives improve the traversal quality, resolution scalability, and locality properties of neural space-filling mappings learned through distribution matching—and extend naturally to non-uniform or non-convex domains where classical recursive curves fail?*

---

# 2. Research Background & Literature Context

## 2.1 Classical space-filling curves
Classical constructions establish $1/n$-Hölder continuous surjections $H:[0,1]\to[0,1]^n$ via recursive geometric rules:
- **Hilbert curve:** Optimal or near-optimal spatial locality; continuous with constant grid step size.
- **Peano curve:** 3-adic continuous recursive traversal.
- **Morton (Z-order) curve:** Bit-interleaving; $O(1)$ indexing, but contains periodic spatial jumps.

## 2.2 Continuous non-recursive & neural baselines
- **Elastic Net / 1D Self-Organizing Map (SOM):** Classical continuous optimization of a 1D chain of prototypes covering a 2D distribution via attraction to data samples and spring forces between consecutive chain nodes (Durbin & Willshaw, 1987; Kohonen, 1982). Serves as an important non-neural continuous baseline.
- **Discrete Graph Neural SFCs:** Wang et al. (ECCV 2022) and Chen et al. (ICCV 2023) learn edge weights on discrete grid graphs to extract Hamiltonian traversals. Our work differs by learning a *continuous* parametric map $f_\theta:[0,1]\to\Omega$ without a fixed graph discretization.
- **Low-Dimensional Deep Generative Models:** Wang, Niu, Wang, and Li (JMLR 2025) prove that 1D latent generative networks can approximate $d$-dimensional manifold distributions via space-filling mechanisms, at super-exponential network complexity. This establishes existence under distribution matching, leaving *traversal geometry* unoptimized.

---

# 3. Research Problem & Questions

Given a target distribution $Q$ over $\Omega \subseteq \mathbb{R}^n$, learn $f_\theta:[0,1]\to\Omega$ such that $P_\theta = (f_\theta)_\# U[0,1] \approx Q$ while optimizing traversal continuity and multiscale locality.

**RQ1 — Distribution vs. traversal quality:** Does explicit consecutive-point regularization eliminate large jumps and induce constant-speed traversal without degrading distribution coverage?  
**RQ2 — Multiscale locality:** Does multiscale regularization in $\delta \in [1/N, 0.1]$ improve $D(\delta)$ scaling and spatial-neighbor inverse locality beyond local continuity alone?  
**RQ3 — Architecture & spectral bias:** How strongly do Fourier features and sinusoidal activations (SIREN) mitigate the spectral bias bottleneck compared to standard GELU MLPs?  
**RQ4 — Resolution & capacity frontier:** When evaluated at finer sampling resolutions ($64^2$–$256^2$), how do fixed-resolution models compare against multiresolution-trained models?  
**RQ5 — Generalization beyond uniform cubes:** Does the formulation transfer seamlessly to $n\in\{3,4\}$, non-uniform densities (e.g., Gaussian mixtures), and non-convex domains (e.g., L-shape / annulus)?

---

# 4. Mathematical Formulation & Parameterization

## 4.1 Domain & Boundary Parameterization
A standard `Sigmoid` output head $\sigma(z)\in(0,1)^n$ suffers from vanishing derivatives $\sigma'(z) = \sigma(z)(1-\sigma(z))\to 0$ near boundaries, causing under-coverage along edges and corners of $[0,1]^n$. We therefore evaluate three output parameterizations:

1. **Linear + Soft Box Penalty (Default):** $f_\theta(u) = \hat{x}_\theta(u)\in\mathbb{R}^n$, plus boundary hinge loss:
   \[
   \mathcal{L}_{\text{box}} = \frac{1}{N}\sum_{i=1}^N \left(\|\operatorname{ReLU}(-\hat{x}_i)\|_2^2 + \|\operatorname{ReLU}(\hat{x}_i - 1)\|_2^2\right)
   \]
   with projection/clamping to $[0,1]^n$ only at evaluation if needed.
2. **Scaled Tanh:** $f_\theta(u) = 0.5 + 0.55\tanh(\hat{x}_\theta(u))$ plus $\mathcal{L}_{\text{box}}$, keeping gradients healthy across all of $[0,1]^n$.
3. **Sigmoid (Ablation):** $f_\theta(u) = \sigma(\hat{x}_\theta(u))$ to empirically verify boundary starvation.

## 4.2 Parameter & Reference Sampling
To prevent grid overfitting while preserving sequential ordering for continuity:
- **Jittered stratified parameter grid:** Partition $[0,1]$ into $N$ strata and sample:
  \[
  u_i = \frac{i + \xi_i}{N}, \quad \xi_i \sim U(0,1), \quad i=0,\dots,N-1
  \]
  giving ordered samples $u_0 < u_1 < \dots < u_{N-1}$ with expected spacing $\Delta u \approx 1/N$.
- **Reference target samples $y_1,\dots,y_N \sim Q$:** Compare pure i.i.d. uniform sampling against **stratified jittered grid** (or Sobol QMC) sampling on $[0,1]^2$ to eliminate Poisson clumping noise in $\mathcal{L}_{\text{distribution}}$.

---

# 5. Optimization Objective

\[
\mathcal{L}_{\text{total}} =
\lambda_d \mathcal{L}_{\text{distribution}}
+ \lambda_c \mathcal{L}_{\text{continuity}}
+ \lambda_m \mathcal{L}_{\text{multiscale}}
+ \lambda_b \mathcal{L}_{\text{box}}
\]

## 5.1 Distribution Matching: Debiased Log-Domain Sinkhorn & Sliced Wasserstein
For $N \le 2048$, we use the **debiased Sinkhorn divergence** with squared Euclidean cost $c(x,y) = \tfrac{1}{2}\|x-y\|_2^2$ (or Euclidean $\|x-y\|_2$):

\[
S_\varepsilon(P_\theta, Q) = \mathrm{OT}_\varepsilon(P_\theta, Q) - \frac{1}{2}\mathrm{OT}_\varepsilon(P_\theta, P_\theta) - \frac{1}{2}\mathrm{OT}_\varepsilon(Q, Q)
\]

computed via stabilized log-domain Sinkhorn updates so $S_\varepsilon(P, P) = 0$ and entropic inward-shrinkage bias is removed. We also support **$\varepsilon$-annealing** (e.g., $\varepsilon: 0.05 \to 0.005$) and **Sliced Wasserstein Distance (SWD)** ($K$ random 1D projections, $O(KN\log N)$) for large-$N$ ($N \ge 4096$) multiresolution training.

## 5.2 Consecutive-Point Continuity (Constant-Speed Regularizer)
For ordered points $p_i = f_\theta(u_i)$ with $d_i = \|p_{i+1}-p_i\|_2$:

\[
\mathcal{L}_{\text{continuity}} = N^{2/n - 1} \sum_{i=0}^{N-2} \frac{d_i^2}{(N\Delta u_i)}
\quad\text{or discrete average}\quad
\tilde{\mathcal{L}}_{\text{continuity}} = N^{2/n} \cdot \frac{1}{N-1}\sum_{i=0}^{N-2} d_i^2
\]

Multiplying the mean squared jump by $N^{2/n}$ normalizes the expected ideal step ($d_i \sim N^{-1/n}$) to $\mathcal{O}(1)$ across resolutions $N$, keeping $\lambda_c$ scale-invariant. Together with $\mathcal{L}_{\text{distribution}}$, Cauchy–Schwarz drives equal step sizes ($d_i \approx \text{const}$), preventing both long jumps and stalled clusters.

## 5.3 Multiscale Locality Regularization
Let $\Delta = \{\delta_1, \dots, \delta_k\}$ be logarithmically spaced offsets strictly inside the **pre-saturation regime** $\delta_j \in [\max(1/N, 10^{-3}), 0.1]$, evaluated on random pairs $(u, u+\delta_j)\subset[0,1]$. Define the normalized scale ratio:

\[
s_j = \frac{\mathbb{E}_u[\|f_\theta(u+\delta_j)-f_\theta(u)\|_2]}{\delta_j^{1/n}}
\]

We compare two formulations:
1. **Scale-Consistency (Variance of Log-Ratios):**
   \[
   \mathcal{L}_{\text{ms-var}} = \operatorname{Var}_j\big(\log(s_j + \varepsilon_s)\big)
   \]
   Note: Because a collapsed constant map also gives $\operatorname{Var}=0$, $\lambda_d$ must remain dominant and gradient magnitudes must be logged.
2. **Scale-Normalized Energy (Baseline Variant):**
   \[
   \mathcal{L}_{\text{ms-energy}} = \frac{1}{k}\sum_{j=1}^k \frac{\mathbb{E}_u[\|f_\theta(u+\delta_j)-f_\theta(u)\|_2^2]}{\delta_j^{2/n}}
   \]
   which directly penalizes large jumps at every scale $\delta_j$ proportionally to the theoretical $1/n$-Hölder scaling.

---

# 6. Model Architectures

All architectures accept $u\in[0,1]$ and output $x\in\mathbb{R}^n$ (with configurable head: `linear`, `scaled_tanh`, or `sigmoid`):

1. **Standard MLP:** 4 hidden layers, width 256, GELU activation.
2. **Fourier-Feature MLP:** Deterministic dyadic features $\gamma(u) = [u, \sin(2\pi u), \cos(2\pi u), \dots, \sin(2^K \pi u), \cos(2^K \pi u)]$ (plus optional random Gaussian Fourier features $\sin(2\pi B u)$) fed into a 4×256 GELU MLP. Tested early in Phases B–C to overcome spectral bias.
3. **SIREN:** Sinusoidal activations $\sin(\omega_0(Wx+b))$ with Sitzmann et al. (2020) initialization ($\omega_0 \in \{10, 30, 60\}$).

---

# 7. Baselines & Evaluation Suite

## 7.1 Baselines
- **Classical SFCs:** 2D/nD Hilbert curve (Skilling/Butz algorithm), Morton (Z-order) curve, Raster & Snake (boustrophedon) scans, Random traversal.
- **Continuous Classical Baseline:** 1D Elastic Net / Self-Organizing Map (SOM) chain of $N$ nodes fitted to $Q$.
- **Neural Ablations:**
  - **Config A:** Distribution only ($\lambda_d=1, \lambda_c=0, \lambda_m=0$).
  - **Config B:** Distribution + Continuity.
  - **Config C:** Distribution + Multiscale.
  - **Config D:** Distribution + Continuity + Multiscale.

## 7.2 Quantitative Metrics
1. **Distribution Quality:** Debiased Sinkhorn divergence $S_\varepsilon(P_\theta, Q)$, grid occupancy variance, empty-cell percentage (on $M\times M$ cells, $M=\sqrt{N}$), and empirical fill distance:
   \[
   h(P, \Omega) = \sup_{x\in \Omega_{\text{eval}}} \min_{p\in P} \|x - p\|_2
   \]
2. **Traversal Continuity:** $J_{\text{mean}}$, $J_{95}$, $J_{99}$, $J_{\max}$, total curve length $L_{\text{curve}} = \sum d_i$, and step-length coefficient of variation $\mathrm{CV}(d) = \mathrm{std}(d)/\mathrm{mean}(d)$ (measures constant-speed quality).
3. **Multiscale & Inverse Locality:**
   - Forward locality profile $D(\delta)$ for $\delta \in [10^{-3}, 0.5]$ and fitted log-log slope $\alpha$ on $[10^{-3}, 0.1]$ (Hilbert target $\alpha \approx 1/n$).
   - **Spatial-neighbor inverse locality:** On an $M\times M$ cell grid, average $|t(c_a) - t(c_b)| / N$ over 4-connected neighboring cells $(c_a, c_b)$, where $t(c)$ is the mean parameter/index of points landing in cell $c$.

---

# 8. Experimental Phases (Revised Order)

- **Phase 0 (Calibration & Verification):** Verify Hilbert, Morton, Raster, Random, and 1D Elastic Net on all metrics ($32\times 32$ and $64\times 64$). Confirm Hilbert gives $\alpha \approx 0.50$, $J_{\max} = 1/M$, and $0\%$ empty cells.
- **Phase A (Distribution-Only Baseline):** Train Config A ($N=1024$, 20k iters, 5 seeds) with MLP & Fourier MLP. Compare `sigmoid` vs `linear+box` vs `scaled_tanh` and i.i.d. vs stratified $Q$.
- **Phase B (Continuity Regularization + Early Architecture):** Train Config B across $\lambda_c$ sweep and both MLP and Fourier MLP. Measure Pareto frontier of (Fill Distance / Occupancy) vs. ($J_{\max}, J_{95}$).
- **Phase C (Multiscale Locality):** Train Configs C & D comparing $\mathcal{L}_{\text{ms-var}}$ vs $\mathcal{L}_{\text{ms-energy}}$ over $\delta_j \in [1/N, 0.1]$.
- **Phase D (Full Architecture & Capacity Study):** Head-to-head MLP vs Fourier MLP (varying $K$) vs SIREN (varying $\omega_0$) on winning objective.
- **Phase E (Resolution Generalization & Multiresolution Training):** Evaluate $N=1024$-trained checkpoints at $64^2, 128^2, 256^2$, and compare against models trained with multiresolution sampling ($N=4096$ via Sliced Wasserstein / mini-batch Sinkhorn + multi-scale $\delta$).
- **Phase F (Higher Dimensions):** $n \in \{2, 3, 4\}$ comparing scaling exponent $\alpha$ vs $1/n$ and required Fourier bandwidth.
- **Phase G (Beyond Uniform Cubes):** Evaluate Config D on a **2D Gaussian mixture** and a **non-convex L-shaped / annular domain**, demonstrating continuous adaptive space-filling traversals where classical Hilbert curves cannot directly operate.

---

# 9. Initial Hardware & Implementation Specification

Targeted for local execution on **NVIDIA RTX 3050 Ti Laptop GPU (4 GB VRAM)** with `PyTorch 2.5.1+cu121`:

| Parameter | Initial Value | Notes |
|---|---|---|
| Target dimension $n$ | 2 | Extends to 3, 4 in Phase F |
| Training samples $N$ | 1,024 | $1024\times 1024$ Sinkhorn matrix $\approx 4$ MB VRAM |
| Parameter sampling | Jittered stratified | Preserves order while avoiding grid overfitting |
| Reference sampling $Q$ | Stratified jittered grid | Ablated against i.i.d. uniform |
| Output head | `linear` + soft box loss | Ablated against `scaled_tanh` and `sigmoid` |
| Initial architectures | MLP & Fourier MLP ($K=8$) | SIREN added in Phase D |
| Optimizer & LR | Adam ($10^{-3}$), cosine/step decay | Gradient norm clipping optional |
| Iterations | 20,000 | ~1–3 min per run on RTX 3050 Ti |
| Seeds per config | 5 | Mean $\pm$ std reported |

---

# 10. Project Structure

```text
Neural SFC/
├── IDEAv1.md
├── IDEAv2.md
├── README.md
├── configs/
│   └── base.yaml
├── models/
│   ├── __init__.py
│   ├── heads.py          # linear+box, scaled_tanh, sigmoid output parameterizations
│   ├── mlp.py
│   ├── fourier_mlp.py
│   └── siren.py
├── losses/
│   ├── __init__.py
│   ├── distribution.py   # stabilized debiased Sinkhorn + Sliced Wasserstein
│   ├── continuity.py     # normalized consecutive-step continuity loss
│   └── multiscale.py     # Var(log s_j) + scale-normalized energy
├── baselines/
│   ├── __init__.py
│   ├── hilbert.py        # 2D and general nD Hilbert curve
│   ├── morton.py         # 2D and general nD Z-order curve
│   ├── raster.py         # row-major and boustrophedon snake scans
│   ├── random_curve.py
│   └── elastic_net.py    # 1D Elastic Net / SOM continuous baseline
├── evaluation/
│   ├── __init__.py
│   ├── distribution.py   # Sinkhorn eval, occupancy variance, empty-cell %
│   ├── continuity.py     # J_mean, J_95, J_99, J_max, L_curve, step CV
│   ├── locality.py       # D(delta), log-log slope alpha, spatial-neighbor inverse locality
│   ├── fill_distance.py  # empirical fill distance h(P, Omega)
│   ├── suite.py          # unified evaluation harness across baselines & models
│   └── visualization.py  # curves, jump heatmaps, occupancy, multiscale plots
├── training/
│   ├── __init__.py
│   ├── config.py
│   ├── callbacks.py
│   └── train.py
├── scripts/
│   ├── eval_baselines.py
│   └── run_ablation.py
└── tests/
    ├── test_baselines.py
    ├── test_losses.py
    └── test_models.py
```

---

# 11. References

1. Wang, H., Gupta, K., Davis, L., & Shrivastava, A. (2022). *Neural Space-Filling Curves*. ECCV.
2. Chen, W., Yao, X., Zhang, X., & Yu, B. (2023). *Efficient Deep Space Filling Curve*. ICCV.
3. Wang, K., Niu, H., Wang, Y., & Li, D. (2025). *Deep Generative Models: Complexity, Dimensionality, and Approximation*. JMLR, 26(143), 1–37.
4. Feydy, J., Séjourné, T., Vialard, F.-X., Amari, S., Trouvé, A., & Peyré, G. (2019). *Interpolating between Optimal Transport and MMD using Sinkhorn Divergences*. AISTATS.
5. Tancik, M., et al. (2020). *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains*. NeurIPS.
6. Sitzmann, V., Martel, J., Bergman, A., Lindell, D., & Wetzstein, G. (2020). *Implicit Neural Representations with Periodic Activation Functions (SIREN)*. NeurIPS.
7. Durbin, R., & Willshaw, D. (1987). *An analogue approach to the travelling salesman problem using an elastic net method*. Nature, 326, 689–691.
