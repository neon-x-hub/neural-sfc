# Neural Space-Filling Curves (Neural SFC)

Geometric optimization of continuous neural space-filling mappings $f_\theta: [0,1] \to [0,1]^n$ combining debiased optimal transport distribution matching, consecutive-point constant-speed continuity, and multiscale locality regularization.

See [IDEAv2.md](IDEAv2.md) for the full research specification.

## Quick Start

```bash
# 1. Run unit tests
python -m unittest discover -s tests -v

# 2. Evaluate classical baselines (Hilbert, Morton, Raster, Snake, Random, Elastic Net)
python scripts/eval_baselines.py --grid-size 32

# 3. Train a single experiment (e.g., Config A/B/C/D)
python -m training.train --config configs/base.yaml --mode D --arch fourier_mlp
```
