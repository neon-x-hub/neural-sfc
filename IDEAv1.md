# Geometric Optimization of Neural Space-Filling Mappings
## Learning locality-preserving continuous traversals through distribution matching and geometric regularization

**Research specification — Version 2.0**

**Research status:** Proposed experimental study
**Primary domain:** Machine Learning / Neural Generative Models / Geometric Optimization
**Initial target:** Two-dimensional unit square
**Framework:** PyTorch
**Research approach:** Unsupervised neural optimization

---

# 1. Abstract

This experiment investigates whether explicit geometric optimization can improve the traversal properties of neural space-filling mappings.

Recent research has demonstrated that neural networks can approximate higher-dimensional spatial distributions using lower-dimensional input distributions, including mappings from a one-dimensional uniform distribution to higher-dimensional spaces.

In particular, *Deep Generative Models: Complexity, Dimensionality, and Approximation* (Wang et al., 2025) establishes a theoretical and empirical foundation for this capability.

However, distribution matching and traversal optimization are not equivalent objectives.

A neural generator can approximate a uniform spatial distribution without necessarily producing an optimal traversal in terms of consecutive-point distances, maximum discontinuities, or multiscale locality.

This experiment investigates whether explicitly incorporating geometric constraints into the training objective can improve these properties.

We propose a neural mapping:

\[
f_\theta:[0,1]\rightarrow[0,1]^n
\]

The network receives a scalar parameter and produces a point in an n-dimensional spatial domain.

The training objective combines:

1. Spatial distribution matching.
2. Consecutive-point continuity.
3. Multiscale locality regularization.

The resulting mappings will be evaluated against classical space-filling curves and existing neural approaches.

The primary research question is:

**Can explicit geometric and multiscale locality objectives improve the traversal quality, resolution scalability, and locality properties of neural space-filling mappings learned through distribution matching?**

---

# 2. Research background

## 2.1 Classical space-filling curves

Space-filling curves establish a relationship between a one-dimensional parameter space and a multidimensional spatial domain.

A classical example is the Hilbert curve:

\[
H:[0,1]\rightarrow[0,1]^n
\]

Its construction produces a continuous traversal with increasingly intricate spatial organization.

Other established constructions include:

- Hilbert curves.
- Peano curves.
- Morton (Z-order) curves.

These methods have applications in:

- Spatial indexing.
- Database locality optimization.
- Cache-efficient memory layouts.
- Image and signal processing.
- Multidimensional data organization.

Their constructions rely on mathematical or recursive rules rather than learned representations.

## 2.2 Neural space-filling mappings

Recent work has investigated the possibility of learning space-filling structures using neural networks.

Three papers are particularly relevant.

### A. Neural Space-Filling Curves (ECCV 2022)

Wang et al. introduce a data-driven method for learning spatially coherent pixel orderings using graph-based neural networks.

The method learns a traversal adapted to image content rather than relying exclusively on fixed scanning algorithms.

However, its formulation is based on discrete spatial orderings and graph structures.

Reference:

Wang et al., 2022.

https://mlanthology.org/eccv/2022/wang2022eccv-neural-a/

### B. Efficient Deep Space Filling Curve (ICCV 2023)

Chen et al. investigate neural optimization of space-filling traversals using graph-based representations.

Their approach predicts graph edge weights and uses a specialized procedure to construct Hamiltonian traversals.

It also introduces a Siamese learning scheme for optimizing the learned model.

This work demonstrates that neural optimization can produce spatial traversals with favorable locality properties.

However, its formulation remains based on discrete grid graphs.

Reference:

Chen et al., 2023.

https://openaccess.thecvf.com/content/ICCV2023/papers/Chen_Efficient_Deep_Space_Filling_Curve_ICCV_2023_paper.pdf

### C. Deep Generative Models: Complexity, Dimensionality, and Approximation (JMLR 2025)

Wang, Niu, Wang, and Li investigate the approximation capabilities of deep generative networks when the input dimension is smaller than the dimensionality of the target manifold.

Their work demonstrates that neural networks can approximate distributions on higher-dimensional manifolds using input distributions of arbitrary dimensions, including one-dimensional uniform distributions.

The authors explicitly draw inspiration from space-filling curves.

Their work includes examples of one-dimensional neural inputs producing increasingly intricate structures that approximate higher-dimensional spatial distributions.

They also investigate the theoretical relationship between approximation error, input dimensionality, and network complexity.

This is the closest predecessor to the proposed forward mapping.

Reference:

Wang et al., 2025.

https://www.jmlr.org/papers/v26/24-1335.html

## 2.3 Identified research gap

The existence of neural space-filling mappings is already established.

Consequently, simply demonstrating that a neural network can learn:

\[
f_\theta:[0,1]\rightarrow[0,1]^n
\]

would not constitute a sufficiently differentiated contribution.

The proposed experiment instead focuses on the geometric properties of the learned traversal.

The central distinction is between:

**Distribution matching**

Ensuring that generated spatial points approximate the desired target distribution.

**Traversal optimization**

Ensuring that the order in which those points are generated has desirable geometric properties.

These objectives are related but not interchangeable.

A generator can produce an excellent approximation of a uniform spatial distribution while exhibiting unnecessarily large jumps between consecutive parameter values.

The proposed research investigates whether explicit geometric optimization can improve this behavior.

This is a proposed research gap, not a claim that no previous work has investigated continuity or locality regularization. A broader literature review is required before making a novelty claim.

---

# 3. Research problem

Given a target spatial distribution \(Q\) over an n-dimensional domain, learn a continuous neural mapping:

\[
f_\theta:[0,1]\rightarrow\Omega
\]

such that its generated distribution approximates \(Q\), while its induced traversal exhibits favorable geometric properties.

For the initial experiment:

\[
\Omega=[0,1]^2
\]

and:

\[
Q=\operatorname{Uniform}([0,1]^2)
\]

The generator receives:

\[
u\sim\operatorname{Uniform}(0,1)
\]

and produces:

\[
x=f_\theta(u)
\]

The generated distribution is the pushforward measure:

\[
P_\theta=(f_\theta)_\#U[0,1]
\]

The primary objective is:

\[
P_\theta\approx Q
\]

while additionally optimizing the geometry of the mapping itself.

## 3.1 Research questions

**RQ1 — Distribution versus traversal quality**

Does explicitly optimizing consecutive-point distances improve traversal quality beyond distribution matching alone?

**RQ2 — Multiscale locality**

Can multiscale geometric regularization improve the relationship between parameter-space distances and spatial distances?

**RQ3 — Trade-offs**

What trade-offs emerge between distribution approximation, traversal continuity, and model complexity?

**RQ4 — Resolution generalization**

Do the learned geometric properties persist when the continuous mapping is sampled at resolutions not encountered during training?

**RQ5 — Alternative structures**

Can the optimization discover traversals that differ from classical Hilbert and Morton constructions while achieving competitive geometric properties?

---

# 4. Mathematical formulation

## 4.1 Neural mapping

Define:

\[
\boxed{
f_\theta:[0,1]\rightarrow[0,1]^n
}
\]

For the initial two-dimensional experiment:

\[
f_\theta(u)=
\begin{bmatrix}
x(u)\\
y(u)
\end{bmatrix}
\]

The output should remain within the spatial domain.

A sigmoid output activation can enforce:

\[
0\leq x(u),y(u)\leq1
\]

## 4.2 Parameter sampling

Sample:

\[
u_i=\frac{i}{N-1}
\]

for:

\[
i=0,\ldots,N-1
\]

The generated points are:

\[
p_i=f_\theta(u_i)
\]

The ordered sequence:

\[
P=(p_0,p_1,\ldots,p_{N-1})
\]

represents a finite-resolution approximation of the learned traversal.

We should also use randomly jittered and uniformly sampled parameter values during training to avoid overfitting to a fixed sampling grid.

---

# 5. Proposed optimization objective

The proposed objective is:

\[
\boxed{
\mathcal L_{\text{total}}=
\lambda_d\mathcal L_{\text{distribution}}
+
\lambda_c\mathcal L_{\text{continuity}}
+
\lambda_m\mathcal L_{\text{multiscale}}
}
\]

Each component addresses a different property.

## 5.1 Distribution matching

The first objective reproduces the central idea of neural generative modeling.

The generated distribution should approximate the target distribution.

Let:

\[
P_\theta=(f_\theta)_\#U[0,1]
\]

and:

\[
Q=U([0,1]^n)
\]

Then:

\[
\boxed{
\mathcal L_{\text{distribution}}
=
D(P_\theta,Q)
}
\]

where \(D\) is a distribution discrepancy.

### Preferred implementation: Wasserstein distance

A suitable starting point is the Wasserstein-1 distance:

\[
W_1(P_\theta,Q)
=
\inf_{\gamma\in\Gamma(P_\theta,Q)}
\mathbb E_{(x,y)\sim\gamma}
[\|x-y\|_2]
\]

This measures the cost of transporting one distribution into another.

The JMLR 2025 paper provides a particularly relevant foundation for this choice.

Possible implementations:

- Sinkhorn divergence.
- Entropically regularized optimal transport.
- A differentiable Wasserstein-1 estimator using the Kantorovich-Rubinstein dual formulation.

The initial implementation should use Sinkhorn divergence for simplicity and stability.

Important: finite-sample distribution matching is an approximation. A low empirical discrepancy does not establish exact uniform coverage in the continuous limit.

## 5.2 Consecutive-point continuity

This is the first major extension beyond ordinary distribution matching.

For consecutive parameter samples:

\[
d_i=\|p_{i+1}-p_i\|_2
\]

Define:

\[
\boxed{
\mathcal L_{\text{continuity}}
=
\frac{1}{N-1}
\sum_{i=0}^{N-2}d_i^2
}
\]

This explicitly penalizes large transitions between consecutive points.

However, this objective alone encourages collapse.

The distribution loss is therefore essential.

### Important sampling consideration

The continuity loss depends on the sampling interval:

\[
\Delta u=\frac{1}{N-1}
\]

Consequently, raw loss values should not be compared across resolutions without accounting for this difference.

The theoretical scaling relationship provides a useful diagnostic:

\[
\|f(u+\delta)-f(u)\|
\sim \delta^{1/n}
\]

For a two-dimensional space-filling traversal:

\[
d_i\sim N^{-1/2}
\]

up to finite-resolution effects and geometric variation.

We should investigate this scaling empirically rather than impose it as an exact requirement.

## 5.3 Multiscale locality regularization

The second major extension is to investigate locality at multiple parameter scales.

For a parameter offset \(\delta\):

\[
D(\delta)=
\mathbb E_u
\left[
\|f_\theta(u+\delta)-f_\theta(u)\|_2
\right]
\]

where both parameter values lie inside the valid domain.

For an ideal n-dimensional space-filling curve, a characteristic scaling relationship is:

\[
D(\delta)\propto\delta^{1/n}
\]

This suggests a useful way to investigate whether the learned mapping exhibits space-filling-like behavior.

Define a collection of parameter offsets:

\[
\Delta=\{\delta_1,\delta_2,\ldots,\delta_k\}
\]

For each scale:

\[
\mathcal L_{\delta_j}
=
\mathbb E_u
\left[
\|f_\theta(u+\delta_j)-f_\theta(u)\|_2^2
\right]
\]

A basic multiscale objective is:

\[
\mathcal L_{\text{multiscale}}
=
\sum_{j=1}^{k}w_j\mathcal L_{\delta_j}
\]

However, minimizing all these distances indiscriminately would simply encourage collapse or excessive smoothness.

Therefore, the more interesting formulation is to regularize the observed distance scaling.

Define:

\[
s_j=
\frac{
\mathbb E_u[\|f_\theta(u+\delta_j)-f_\theta(u)\|]
}{
\delta_j^{1/n}
}
\]

Then investigate a scale-consistency objective:

\[
\boxed{
\mathcal L_{\text{multiscale}}
=
\operatorname{Var}
\left(
\log(s_j+\varepsilon)
\right)
}
\]

This encourages a consistent scaling relationship across parameter intervals.

It is a proposed regularizer, not a known necessary condition for every useful space-filling curve.

We should compare it against the simpler locality loss through ablations.

## 5.4 Contrastive learning: optional extension

The original idea involved contrastive learning.

It remains worth investigating, but should not be part of the first implementation.

A positive pair consists of nearby parameter values:

\[
(u,u+\delta)
\]

The corresponding spatial points should exhibit locality.

However, globally pushing distant parameter values apart spatially is undesirable.

Different segments of a Hilbert curve can be spatially adjacent even when their parameter values are far apart.

Therefore, conventional global negative sampling could introduce an undesirable constraint.

A future experiment could investigate contrastive objectives with carefully constructed negatives that account for the topology and multiscale geometry of the traversal.

---

# 6. Model architecture

## 6.1 Initial architecture

Start with a relatively small multilayer perceptron.

| Component | Configuration |
|---|---|
| Input dimension | 1 |
| Hidden layers | 4 |
| Hidden width | 256 |
| Activation | GELU |
| Output dimension | 2 |
| Output activation | Sigmoid |
| Optimizer | Adam |
| Learning rate | \(10^{-3}\) |

The initial objective is to establish whether the optimization formulation works.

We should avoid introducing excessive architectural complexity before establishing a reliable baseline.

## 6.2 Fourier positional encoding

Ordinary MLPs can exhibit spectral bias toward low-frequency functions.

This could limit their ability to represent intricate spatial traversals.

Investigate Fourier features:

\[
\gamma(u)=
[
u,
\sin(2\pi u),
\cos(2\pi u),
\ldots,
\sin(2^k\pi u),
\cos(2^k\pi u)
]
\]

Then:

\[
f_\theta(u)=MLP_\theta(\gamma(u))
\]

Compare different frequency ranges.

## 6.3 Architecture comparison

The architecture study should include:

1. Standard MLP.
2. Fourier-feature MLP.
3. SIREN with sinusoidal activations.

Keep the optimization objective constant when comparing architectures.

---

# 7. Experimental baselines

The most important baseline is a reproduction of distribution-matching neural generation without the proposed geometric regularizers.

This allows us to isolate the contribution of the new objectives.

## 7.1 Baseline A — Distribution matching only

Train:

\[
\mathcal L=\mathcal L_{\text{distribution}}
\]

This is the principal neural baseline.

Its purpose is to establish what traversal properties emerge without explicit continuity or multiscale locality optimization.

It should be inspired by the methodology of Wang et al. (2025), while recognizing that a small experimental reproduction is not necessarily a reproduction of their complete theoretical or empirical setup.

## 7.2 Baseline B — Distribution + continuity

Train:

\[
\mathcal L=
\mathcal L_{\text{distribution}}
+
\lambda_c\mathcal L_{\text{continuity}}
\]

This isolates the impact of consecutive-point regularization.

## 7.3 Baseline C — Distribution + multiscale locality

Train:

\[
\mathcal L=
\mathcal L_{\text{distribution}}
+
\lambda_m\mathcal L_{\text{multiscale}}
\]

This isolates the impact of multiscale regularization.

## 7.4 Proposed model

Train:

\[
\mathcal L=
\mathcal L_{\text{distribution}}
+
\lambda_c\mathcal L_{\text{continuity}}
+
\lambda_m\mathcal L_{\text{multiscale}}
\]

This is the principal experimental configuration.

## 7.5 Classical baselines

Compare the learned traversal against:

- Hilbert curve.
- Morton curve.
- Raster scan.
- Random traversal.

For fair comparisons, use equivalent spatial resolutions and evaluate the same geometric metrics.

The graph-based neural methods from ECCV 2022 and ICCV 2023 should also be included in the literature comparison. A direct numerical comparison requires reproducing their task-specific setup or adapting them carefully to a common benchmark.

---

# 8. Evaluation methodology

The evaluation must distinguish between distribution quality and traversal quality.

## 8.1 Distribution discrepancy

Measure:

\[
D(P_\theta,Q)
\]

using the same discrepancy estimator across neural configurations.

Also evaluate spatial occupancy.

Metrics:

- Sinkhorn divergence.
- Occupancy variance.
- Empty-cell percentage.
- Spatial distribution discrepancy.

## 8.2 Mean consecutive-point distance

\[
J_{\text{mean}}
=
\frac{1}{N-1}
\sum_i d_i
\]

This measures the average transition distance.

## 8.3 Maximum consecutive-point distance

\[
J_{\max}=\max_i d_i
\]

This measures the largest discontinuity.

It is particularly important because an excellent average can conceal a few very large jumps.

## 8.4 High-percentile jump distance

Measure:

\[
J_{95}=Q_{0.95}(\{d_i\})
\]

Also consider the 99th percentile.

These metrics provide a more robust picture of traversal quality.

## 8.5 Total traversal length

\[
L_{\text{curve}}=\sum_i d_i
\]

This measures the total length of the discretized traversal.

It should be interpreted together with coverage. A short curve that fails to cover the domain is not a successful result.

## 8.6 Multiscale locality profile

Calculate:

\[
D(\delta)=
\mathbb E_u[
\|f(u+\delta)-f(u)\|
]
\]

across logarithmically spaced parameter offsets.

Plot:

\[
\log D(\delta)
\quad\text{against}\quad
\log\delta
\]

Estimate the slope.

For an idealized n-dimensional space-filling scaling relationship, the expected characteristic exponent is:

\[
\alpha\approx\frac{1}{n}
\]

This is a diagnostic rather than a universal acceptance criterion.

## 8.7 Spatial-neighbor locality

For a discretized spatial grid, identify neighboring cells and measure the difference between their traversal indices.

This captures the inverse locality property.

It is especially useful for comparing Hilbert and Morton curves against learned mappings.

## 8.8 Fill distance

Distribution matching alone does not fully characterize spatial coverage.

Define the empirical fill distance:

\[
h(P,\Omega)=
\sup_{x\in\Omega}
\min_{p\in P}\|x-p\|
\]

A low fill distance indicates that every region of the spatial domain lies close to at least one generated point.

Estimate this metric using a sufficiently dense independent evaluation grid.

## 8.9 Visualization

Generate:

- Complete curve plots.
- Parameter-colored traversals.
- Jump-magnitude heatmaps.
- Spatial occupancy maps.
- Multiscale locality plots.
- Training progression visualizations.
- Resolution comparisons.

Visualizations are important for diagnosing structures that numerical metrics might obscure.

---

# 9. Experimental design

## Phase A — Reproduce distribution-based neural generation

**Objective:** Establish a neural space-filling baseline.

Configuration:

- 2D unit square.
- 1D uniform latent input.
- MLP.
- Wasserstein or Sinkhorn distribution matching.
- No explicit geometric regularization.

Questions:

1. Does the network approximate the uniform spatial distribution?
2. What traversal structures emerge?
3. How large are the consecutive-point jumps?
4. Does the result vary substantially across random seeds?

Deliverable: Distribution-matching baseline and evaluation report.

## Phase B — Introduce continuity optimization

**Objective:** Determine whether explicit consecutive-point optimization improves traversal quality.

Add:

\[
\lambda_c\mathcal L_{\text{continuity}}
\]

Questions:

1. Does the maximum jump decrease?
2. Does the 95th-percentile jump decrease?
3. Is distribution matching preserved?
4. Does the curve collapse or develop excessive regularity?
5. What is the effect of changing \(\lambda_c\)?

Deliverable: Distribution-only versus distribution-plus-continuity comparison.

## Phase C — Multiscale locality

**Objective:** Investigate whether locality regularization improves the geometric organization of the traversal.

Introduce the proposed multiscale objective.

Questions:

1. Does the scaling profile approach the expected behavior?
2. Does locality improve across multiple parameter scales?
3. Does multiscale optimization introduce undesirable artifacts?
4. Does it improve the maximum jump beyond continuity regularization alone?

Deliverable: Multiscale locality ablation.

## Phase D — Architecture investigation

**Objective:** Determine the effect of model representation on learned traversal geometry.

Compare:

- Standard MLP.
- Fourier-feature MLP.
- SIREN.

Questions:

1. Which architecture achieves better coverage?
2. Which produces fewer discontinuities?
3. Which handles finer structures?
4. Which generalizes better?

Deliverable: Architecture comparison.

## Phase E — Resolution generalization

**Objective:** Evaluate whether the learned continuous mapping retains its properties under increasingly dense sampling.

Train initially at a moderate resolution, then evaluate at:

- 64 × 64.
- 128 × 128.
- 256 × 256.
- 512 × 512, if computationally practical.

Do not retrain the network for every evaluation resolution.

Questions:

1. Does distribution discrepancy remain acceptable?
2. Does the maximum jump decrease at the expected rate?
3. Does the scaling profile remain consistent?
4. Does the curve exhibit unresolved high-frequency artifacts?

Deliverable: Resolution-generalization report.

## Phase F — Higher-dimensional extension

**Objective:** Investigate whether the proposed geometric optimization generalizes beyond two dimensions.

Evaluate:

\[
f_\theta:[0,1]\rightarrow[0,1]^n
\]

for:

\[
n\in\{2,3,4\}
\]

Questions:

1. Does optimization become substantially more difficult?
2. How does the scaling exponent change?
3. Does distribution matching remain stable?
4. How does model complexity grow with dimensionality?

Deliverable: Dimensionality comparison.

---

# 10. Ablation study

The following experiments isolate the contribution of each objective.

| Configuration | Distribution | Continuity | Multiscale |
|---|---|---|---|
| A | Yes | No | No |
| B | Yes | Yes | No |
| C | Yes | No | Yes |
| D | Yes | Yes | Yes |

Additionally, investigate:

- Different continuity weights.
- Different multiscale weights.
- Different frequency ranges.
- Different network widths.
- Different numbers of training samples.
- Different random seeds.

All configurations should use identical evaluation procedures.

For statistical reliability, use at least five independent seeds initially and report mean and standard deviation.

---

# 11. Expected failure modes

## 11.1 Distribution collapse

The network maps most inputs to a small spatial region.

Cause: Geometric continuity dominates distribution matching.

Mitigation: Increase distribution matching strength and inspect gradient magnitudes.

## 11.2 Uniform distribution without good traversal

The network approximates the target distribution but produces large consecutive jumps.

Cause: Distribution matching does not constrain the ordering sufficiently.

This is precisely the failure mode the experiment is designed to investigate.

## 11.3 Excessive smoothness

The network learns a simple curve that cannot represent sufficient spatial complexity.

Cause: Continuity regularization dominates.

Mitigation: Tune regularization and investigate higher-frequency representations.

## 11.4 Oscillatory behavior

The network develops unnecessarily complicated high-frequency trajectories.

Cause: Excessive model capacity, poorly controlled Fourier features, or unstable loss balancing.

Mitigation: Investigate architecture and frequency ablations.

## 11.5 Resolution overfitting

The network performs well at training resolution but poorly at finer sampling resolutions.

Cause: The model has learned a finite-resolution approximation without stable multiscale behavior.

Mitigation: Randomized sampling, multiresolution training, and explicit generalization testing.

## 11.6 Metric exploitation

The model improves the selected continuity metric while producing undesirable spatial artifacts.

Cause: The optimization objective does not fully capture the desired geometric properties.

Mitigation: Evaluate coverage, fill distance, jump distributions, and locality together.

---

# 12. Hypotheses

The experiment investigates the following hypotheses.

**H1 — Continuity improvement**

Adding explicit consecutive-point regularization reduces traversal discontinuities compared with distribution matching alone.

**H2 — Distribution preservation**

The proposed combined objective can improve traversal quality without substantially degrading spatial distribution matching.

**H3 — Multiscale locality**

Multiscale geometric regularization improves the locality profile of the learned mapping across multiple parameter scales.

**H4 — Resolution generalization**

The learned mapping preserves favorable geometric properties when sampled at resolutions not encountered during training.

**H5 — Architecture influence**

Fourier-feature and sinusoidal architectures improve the representation of intricate traversal structures compared with conventional MLPs.

**H6 — Dimensionality dependence**

The effectiveness of geometric regularization and the complexity of the learned traversal vary with the dimensionality of the target domain.

These are hypotheses to be tested, not expected results to be assumed.

---

# 13. Initial implementation specification

The first implementation should remain deliberately small.

| Parameter | Initial configuration |
|---|---:|
| Target dimension | 2 |
| Spatial domain | [0,1]² |
| Latent dimension | 1 |
| Training resolution | 32 × 32 |
| Initial samples | 1,024 |
| Hidden layers | 4 |
| Hidden width | 256 |
| Activation | GELU |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Initial training iterations | 20,000 |
| Random seeds | 5 |

These are starting values, not optimized hyperparameters.

## 13.1 Training procedure

```python
for iteration in range(num_iterations):

    u = sample_parameters(N)

    points = model(u)

    reference = sample_uniform_domain(N)

    loss_distribution = sinkhorn_divergence(
        points,
        reference
    )

    loss_continuity = continuity_loss(
        model,
        u
    )

    loss_multiscale = multiscale_loss(
        model,
        u,
        offsets
    )

    loss = (
        lambda_distribution * loss_distribution
        + lambda_continuity * loss_continuity
        + lambda_multiscale * loss_multiscale
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

Implementation requirements:

- Use independent uniform reference samples.
- Avoid training exclusively on a fixed parameter grid.
- Log every individual loss.
- Monitor gradient magnitudes.
- Save checkpoints periodically.
- Evaluate using independent samples.
- Record the random seed and configuration for every run.

---

# 14. Project structure

```text
neural-space-filling/
│
├── models/
│   ├── mlp.py
│   ├── fourier_mlp.py
│   └── siren.py
│
├── losses/
│   ├── distribution.py
│   ├── continuity.py
│   └── multiscale.py
│
├── baselines/
│   ├── hilbert.py
│   ├── morton.py
│   ├── raster.py
│   └── random_curve.py
│
├── training/
│   ├── train.py
│   ├── config.py
│   └── callbacks.py
│
├── evaluation/
│   ├── distribution.py
│   ├── continuity.py
│   ├── locality.py
│   ├── fill_distance.py
│   └── visualization.py
│
├── experiments/
│   ├── baseline/
│   ├── continuity/
│   ├── multiscale/
│   ├── architecture/
│   └── resolution/
│
├── checkpoints/
├── results/
├── reports/
└── README.md
```

---

# 15. Success criteria

The experiment should not be considered successful merely because the generated curve looks similar to a Hilbert curve.

The primary success criteria are:

1. The combined model produces a valid approximation of the target spatial distribution.
2. It demonstrates measurable improvement in traversal continuity compared with the distribution-only baseline.
3. Its maximum and high-percentile jumps improve without unacceptable coverage degradation.
4. The multiscale objective produces measurable changes in locality behavior.
5. The improvements are reproducible across multiple random seeds.

A stronger result would demonstrate that the learned mapping approaches or surpasses classical curves on selected geometric metrics at comparable resolutions.

Importantly, different curves may have different trade-offs. No single scalar metric should determine the winner.

---

# 16. Potential research contributions

The possible contributions depend on the experimental results.

### Contribution A — Geometric regularization

A systematic investigation of explicit continuity regularization in neural space-filling mappings.

### Contribution B — Multiscale locality

A proposed geometric regularizer that investigates scale consistency in learned traversals.

### Contribution C — Empirical characterization

An evaluation of how distribution matching and traversal quality interact, including their trade-offs.

### Contribution D — Resolution generalization

An investigation of whether neural space-filling mappings preserve useful geometric properties beyond their training resolution.

### Contribution E — Alternative learned traversals

Potential discovery of neural mappings with different geometric structures and favorable locality properties.

These contributions should only be claimed if supported by empirical evidence and a sufficiently comprehensive literature comparison.

---

# 17. Future research directions

The following extensions are outside the initial experiment.

## 17.1 Inverse mapping

Train a second neural model:

\[
g_\phi:[0,1]^n\rightarrow[0,1]
\]

to approximate the inverse of the learned mapping.

Potential applications include:

- Spatial indexing.
- Multidimensional-to-one-dimensional encoding.
- Locality-preserving data layouts.

The inverse is generally approximate because the forward mapping need not be injective.

## 17.2 Adaptive sampling

Allocate additional parameter samples to regions with large jumps or poor spatial coverage.

This could improve training efficiency.

## 17.3 Learned recursive structure

Investigate whether the learned mapping exhibits self-similar or hierarchical spatial organization.

This could help explain how geometric structure emerges during optimization.

## 17.4 Alternative target domains

Extend the experiment to:

- Disks.
- Spheres.
- Periodic domains.
- Nonuniform spatial distributions.
- Embedded manifolds.

## 17.5 Alternative optimization objectives

Investigate:

- Contrastive learning.
- Adversarial distribution matching.
- Alternative optimal transport objectives.
- Spectral regularization.
- Hierarchical locality objectives.

---

# 18. Conclusion

This experiment builds upon established research demonstrating the ability of neural networks to approximate higher-dimensional distributions using lower-dimensional inputs.

Rather than treating the generation of space-filling mappings as the primary research contribution, it investigates the geometric properties of the resulting mappings.

The central proposition is that distribution matching alone does not necessarily produce an optimal spatial traversal.

By explicitly incorporating consecutive-point continuity and multiscale locality into the optimization objective, we aim to investigate whether neural space-filling mappings can achieve improved traversal properties without sacrificing their ability to cover the target domain.

The primary research question is:

**Can explicit geometric and multiscale locality objectives improve the traversal quality, resolution scalability, and locality properties of neural space-filling mappings learned through distribution matching?**

The initial implementation will focus on a two-dimensional unit square, followed by controlled ablations, resolution-generalization experiments, and higher-dimensional extensions.

The intended outcome is a rigorous empirical characterization of the relationship between neural distribution learning and geometric traversal optimization.

---

# 19. References

1. Wang, H., Gupta, K., Davis, L., and Shrivastava, A. (2022). *Neural Space-Filling Curves*. European Conference on Computer Vision (ECCV).
   https://mlanthology.org/eccv/2022/wang2022eccv-neural-a/

2. Chen, W., Yao, X., Zhang, X., and Yu, B. (2023). *Efficient Deep Space Filling Curve*. International Conference on Computer Vision (ICCV).
   https://openaccess.thecvf.com/content/ICCV2023/papers/Chen_Efficient_Deep_Space_Filling_Curve_ICCV_2023_paper.pdf

3. Wang, K., Niu, H., Wang, Y., and Li, D. (2025). *Deep Generative Models: Complexity, Dimensionality, and Approximation*. Journal of Machine Learning Research, 26(143), 1–37.
   https://www.jmlr.org/papers/v26/24-1335.html

---

**Document version:** 2.0
**Research direction:** Geometric optimization of neural space-filling mappings
**Next milestone:** Reproduce the distribution-matching baseline and establish the first quantitative traversal-quality measurements.

**End of research specification.**
