# SpecGate: Don't Fill Every Dimension

Official code and reproducibility repository for **"Don't Fill Every Dimension: Spectral Anisotropic Anti-Collapse for Unknown-K Self-Supervised Clustering"**.

- **Paper:** [Original PDF](https://huggingface.co/datasets/Zihan-Zoe/SpecGate/blob/main/paper/specgate_preprint.pdf) · [alphaXiv](https://www.alphaxiv.org/abs/2612.spectral-anticollapse-self-supervised-clustering)
- **Code (GitHub):** https://github.com/spike-sorting-END2END/SpecGate
- **Artifacts, Checkpoints & Results (Hugging Face):** https://huggingface.co/datasets/Zihan-Zoe/SpecGate
- **Related Benchmark Release (`spikessl`):** https://github.com/spike-sorting-END2END/spikessl · https://huggingface.co/datasets/Zihan-Zoe/spikessl

---

## Core Idea

Isotropic anti-collapse objectives (VICReg, SIGReg, TCR) push representation variance to fill all *d* dimensions. When the number of true classes *K* is unknown and *d* > *K* − 1, excess dimensions can only be filled by **within-class nuisance** H(h | Y), which linear probes ignore but density clustering (HDBSCAN) is acutely sensitive to.

**SpecGate** replaces coordinate-wise variance + covariance penalties with a single-line spectral hinge in the stop-gradient eigenbasis U = sg(eigh(Σ₁₁)):

1. **`SpecVar`** (unweighted variance hinge, Eq. 6): drops the square root so each eigenmode switches sharply at cross-view correlation ρ* = 1 − μ/2 (Proposition 1).
2. **`SpecGate`** (relative-R² gated std hinge, Eq. 7–8, **default, zero added hyperparameters**): weights each eigenmode by its detached relative cross-view R², w<sub>j</sub> = sg( clip(ρ<sub>j</sub>, 0, 1) / (max<sub>k</sub> clip(ρ<sub>k</sub>, 0, 1) + 10⁻⁴) )², giving clean signal modes full anti-collapse while letting noise modes collapse freely.
3. **Linear-complexity scaling** (`basis="auto"` / `"power"`): exact Dual-Gram when d > VB, or an Online Block-Power Rayleigh–Ritz tracker in O(Bdr + dr² + r³) time — **471× faster** than exact `eigh` and **13.4× faster** than VICReg at (B = 2048, d = 8192) with lower VRAM than SIGReg.

---

## Quickstart (Drop-In PyTorch Loss — Pure MIT)

```bash
git clone https://github.com/spike-sorting-END2END/SpecGate.git
cd SpecGate
pip install -e .
```

`SpecGateLoss` and `SpecVarLoss` live in `specgate.losses` (pure MIT, zero third-party dependencies beyond PyTorch) and drop directly into any multi-view SSL or world-model loop:

```python
import torch
from specgate import SpecGateLoss, SpecVarLoss

# Multi-view representations z of shape [V, B, d] (e.g., 2 global + 4 local views)
z = torch.randn(6, 256, 512, requires_grad=True)

# 1. Proposed default: SpecGate (zero added hyperparameters, auto Dual-Gram when d > V*B)
criterion = SpecGateLoss(include_invariance=True)
loss, stats = criterion(z, n_global=2, return_stats=True)

# 2. Large-dimension bilinear O(B * d * r) mode (e.g., d = 8192, r = 128)
fast_criterion = SpecGateLoss(include_invariance=True, basis="power", dim=8192, power_rank=128)

# 3. Standalone regulariser only (for custom invariance or world-model prediction losses)
reg_only = SpecGateLoss(include_invariance=False)(z, n_global=2)
```

---

## Main Results (from the paper)

### 1. Unknown-K Spike Sorting (Table 1; same `SpikeEncoder`, views, and schedule)

| Setting / Objective (LV views unless noted) | HDB (PCA-10)\* | KM | Linear Probe | HDB<sub>hi</sub> |
|---|---:|---:|---:|---:|
| **Simulation (K = 91, 512-d projector)** | | | | *(all 128-d)* |
| SimCLR (τ = 0.1, standard views) | 2.6 | 25.6 | 0.953 | — |
| DINO (standard views) | 33.0 | 51.6 | 0.957 | — |
| SIGReg | 48.0 | **59.0** | 0.965 | — |
| TCR (K-free coding rate) | 50.3 | 47.0 | 0.969 | — |
| VICReg | 52.8 | 58.8 | 0.970 | 52.0 |
| MCR² (pseudo-labels, K given) | 56.3 | 55.3 | 0.966 | — |
| NMCE (Sinkhorn, K given) | 55.7 | 57.7 | 0.970 | — |
| **`SpecGate` (ours)** | **58.3** | 55.3 | **0.971** | **60.3** |
| **Simulation (K = 91, no projector)** | | | | *(all 128-d)* |
| VICReg (s0) | 34 | 46 | 0.953 | 39 |
| **`SpecVar` (μ = 1, ours)** | **56.0** | **57** | **0.970** | **59.7** |
| **Real IBL (K = 400, 512-d projector)** | | | | *(PCA-15)* |
| SIGReg | 23.0 | 41.0 | 0.864 | — |
| TCR (K-free coding rate) | 19.0 | 47.7 | 0.883 | — |
| VICReg | 50.7 | 58.7 | 0.855 | 54.0 |
| **`SpecGate` (ours)** | **59.7** | **65.0** | 0.848 | **64.3** |

\*Primary metric: units recovered by HDBSCAN on *h* with *K* unknown (3-seed means unless marked s0).

### 2. Scaling & Complexity at B = 2048, V = 2, d<sub>z</sub> = 8192 (Appendix D)

| Regulariser | Complexity | Time (ms/step) | Peak VRAM (MB) | Sim HDB<sub>all</sub> | IBL HDB<sub>10</sub> / +loc |
|---|---|---:|---:|---:|---:|
| Exact `eigh` SpecGate | O(B d<sub>z</sub>² + d<sub>z</sub>³) | 2720.2 | 3311 | 60.3 | 59.7 / 126.7 |
| VICReg | O(B d<sub>z</sub>²) | 77.5 | 1723 | 52.0 | 50.7 / 127.3 |
| SIGReg (M = 256) | O(B d<sub>z</sub> M) | 2.65 | 692 | 48.0 | 23.0 / 125.0 |
| **Online Power-128 `SpecGate`** | **O(B d<sub>z</sub> r)** | **5.77** | **660** | **60** | **59 / 129** |

### 3. One-Line Cross-Domain Transfer (Section 5.4)

- **CIFAR-10 Image SSL** (official `galilai-group/lejepa` SIGReg loss in our ResNet-18 pipeline, 200 ep): `SpecGate` leads online probe (**87.49%** vs 87.28% SIGReg / 86.32% VICReg), frozen 20-NN (**85.78%** across all 5 checkpoints), and k-means (**56.5%** / **64.4%**).
- **Actuated Pendulum World Model** (official `rominay/LeHami` modules, our training loop, 60-step rollout): on Clean, `SpecGate` + Hamiltonian beats official SIGReg at every horizon (angle MAE reduced 16–20%, spread@60 = **0.98**); on Noisy-TV, `SpecGate` filters i.i.d. snow (ρ ≡ 0) and improves 60-step rollout R² (**-0.372** vs **-1.091** SIGReg).

### 4. Supporting Analyses

- **IBL union** (`results/ibl_union.json`, `scripts/experiments/ibl_union.py`): of the 400 IBL units, 66 are recovered by any Table 1 objective; `SpecGate` recovers 59.7 (90%) against 50.7 (77%) for VICReg, more than the union of all 19 baseline runs (58), including 6–8 units per seed that no baseline run recovers.
- **Projector ablation** (`results/projector_ablation.json`, `scripts/experiments/agg_projector_ablation.py`; Appendix Table `tab:proj_k_sweep`, seed 0): without a projector VICReg loses up to 20 units on the simulation and `SpecGate` at most 5; on IBL (K − 1 > d<sub>h</sub>) both lose more than 20, and widening *h* to d<sub>h</sub> = 512 recovers 15 for `SpecGate` (34 → 49) and 6 for VICReg (24 → 30).

### 5. Code Provenance

In both cross-domain settings only the anti-collapse term differs between runs.

- **CIFAR-10:** the `SIGReg` loss is copied unchanged from `galilai-group/lejepa` `MINIMAL.md` (commit `c293d29`). The official repository has no CIFAR-10 script (`MINIMAL.md` is a ViT/Imagenette recipe), so the ResNet-18 pipeline, augmentations and evaluation are ours.
- **LeHami:** `ConvEncoder`, `HamiltonianPredictor`, the finite-difference momentum and `SIGReg` are imported unchanged from `rominay/LeHami` (commit `f90a3b1`); the training loop and evaluation are ours (25 epochs, batch 128, learning rate 2e-4; the official configuration uses 35 epochs, batch 32, learning rate 5e-5).
- **Spike-domain baselines:** our own implementations. `scripts/checks/check_official_equivalence.py` compares them with the official loss code on identical inputs: SIGReg (lejepa), TCR and MCR² (NMCE-release) are identical; VICReg (facebookresearch/vicreg) is identical except that we average the covariance term over views while the official code sums it over its two views (ours = ½ × official at V = 2).

Pinned commits and licences of all upstream code are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

Baseline checkpoints trained in the companion benchmark (VICReg / SIGReg / SimCLR on IBL and the simulation) live in [`Zihan-Zoe/spikessl`](https://huggingface.co/datasets/Zihan-Zoe/spikessl) (`runs/ibl_runs`, `runs_nc/ibl_runs`, `runs/runs`).

---

## Repository Layout

```text
SpecGate/
├── src/specgate/
│   ├── losses.py            # Pure MIT: SpecGateLoss, SpecVarLoss, OnlineBlockPowerBasis, FrobSpecLoss
│   ├── models.py            # Pure MIT: SpikeEncoder (with out_dim), SpecGateSSL, SpecVarSSL, VICReg, ...
│   ├── data.py, views.py    # Pure MIT: SpikeCache, SSLSpikeDataset, waveform augmentations
│   ├── evaluate.py, metrics.py, train.py
│   └── contrib_nc/lejepa.py # CC BY-NC 4.0 baseline only (lazy-loaded; never imported by MIT core)
├── scripts/
│   ├── experiments/         # Training & evaluation scripts for all tables and sweeps
│   ├── cross_domain/
│   │   ├── exp_lejepa_cifar10.py  # CC BY-NC 4.0 (CIFAR-10 ResNet-18 comparison)
│   │   └── exp_lehami_pendulum.py # MIT (imports official rominay/LeHami via --lehami-repo)
│   ├── figures/             # Scripts regenerating every PDF figure in the paper
│   ├── checks/              # Numerical equivalence of our baseline losses vs official code
│   └── upload_hf.py         # License-aware Hugging Face uploader
├── results/                 # Verified JSON summaries & cross-domain logs (~1.5 MB)
├── figures/                 # All 16 final PDF figures from the paper
└── tests/test_specgate.py   # Unit tests for losses, Dual-Gram, Online Power, SpikeEncoder
```

---

## Reproducing Figures & Experiments

### Regenerate Figures on a Laptop (from `results/`)

```bash
# Method, trap, filling, gap profiles, d_h sweep, min(K-1, d_h-1) bound, learning curve, transfer
python scripts/figures/fig_method.py figures/fig_method
python scripts/figures/fig_trap.py figures/fig_trap
python scripts/figures/fig_fill.py results figures/fig_fill
python scripts/figures/make_gap_fig.py results/gap_profiles.json figures/fig_gap_profiles
python scripts/figures/fig_dh.py results/dh_sweep_3seed.json figures/fig_dh
python scripts/figures/fig_bound.py results figures/fig_bound
python scripts/figures/fig_lc_short.py results/strong_view_lc_3seed.json figures/fig_lc_short
python scripts/figures/fig_transfer.py results figures/fig_transfer
python scripts/figures/make_appendix_figures.py  # phase transition + LeJEPA + LeHami appendix figures

# Intro & rotational mixing figures (download k10_emb.npz from Zihan-Zoe/SpecGate/results/ first)
python scripts/figures/make_intro_fig.py results/k10_emb.npz figures/fig_intro
python scripts/figures/fig_mix.py results/k10_emb.npz figures/fig_mix
```

### Run Training & Scaling Benchmarks

```bash
# Train SpecGate on Simulation (K=91, LV views)
python scripts/experiments/exp_specgate.py train \
    --dataset sim --views weak --gate-pairs gl --rel-norm --gate-power 2 \
    --seed 0 --out runs/specgate_sim_s0

# Train SpecVar without projector (exact phase transition rho* = 1 - mu/2)
python scripts/experiments/exp_specgate.py train \
    --dataset sim --views weak --no-projector --var-hinge --mu 1.0 \
    --seed 0 --out runs/specvar_noproj_s0

# Scaling & VRAM benchmark (128 -> 8192) + Online Block-Power SpecGate training
python scripts/experiments/exp_linear_complexity.py bench
python scripts/experiments/exp_linear_complexity.py train \
    --dataset ibl --views weak --method power_specgate --power-rank 128 --seed 0 --out runs/power128_ibl_s0

# Run unit tests
pytest -q
```

---

## Datasets & External Downloads

To strictly comply with upstream licences, **no third-party datasets are redistributed** in GitHub or Hugging Face:

1. **Synthetic Drifting Neuropixels Simulation (`sim/drifting/`, 91 active units, CC BY 4.0):**
   Generated by the authors with MEArec and hosted directly on Hugging Face at [`Zihan-Zoe/SpecGate/sim/drifting/`](https://huggingface.co/datasets/Zihan-Zoe/SpecGate) (and mirrored in [`Zihan-Zoe/spikessl`](https://huggingface.co/datasets/Zihan-Zoe/spikessl)).
2. **Real IBL 400-Unit Benchmark (`data/ibl/`):**
   Download from the CEED dataset release (Vishnubhotla et al., NeurIPS 2023; built on International Brain Laboratory Neuropixels recordings, CC BY 4.0) and convert using the preprocessing utilities in `spikessl`.
3. **CIFAR-10 (`data/cifar10/`):**
   Download once with `torchvision.datasets.CIFAR10(root="data/cifar10", download=True)` or from https://www.cs.toronto.edu/~kriz/cifar.html, then pass `--data-dir data/cifar10`.
4. **Actuated Pendulum (`pendulum_swingup.h5`):**
   Clone https://github.com/rominay/LeHami (`git clone --recursive`, Apache-2.0, commit `f90a3b1`), install its dependencies following its README (its `builders.py` imports `stable_pretraining`), and run its `prepare_actuated_data.sh` script, then pass `--lehami-repo` and `--data` to `scripts/cross_domain/exp_lehami_pendulum.py`.

---

## Licences & Third-Party Notices

- **MIT License** applies to the entire `specgate` core package (`src/specgate/losses.py`, `models.py`, `data.py`, `views.py`, `evaluate.py`, `train.py`), all spike-sorting experiment scripts, all figure scripts, and `scripts/cross_domain/exp_lehami_pendulum.py`.
- **CC BY-NC 4.0 Exception** applies *strictly* to the two SIGReg / LeJEPA baseline comparison files derived from `galilai-group/lejepa` (`src/specgate/contrib_nc/lejepa.py` and `scripts/cross_domain/exp_lejepa_cifar10.py`) and the `runs_nc/` folder on Hugging Face. They are never imported by the MIT core.
- See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for complete attributions.

---

## Citation

If you use SpecGate, please cite the [alphaXiv preprint](https://www.alphaxiv.org/abs/2612.spectral-anticollapse-self-supervised-clustering).

```bibtex
@misc{2612.spectral-anticollapse-self-supervised-clustering,
      title={Don't Fill Every Dimension: Spectral Anisotropic Anti-Collapse for Unknown-K Self-Supervised Clustering},
      author={Zihan Jin and Dongze Ye and Shawn Li and Yue Zhao and Dong Song},
      year={2026},
      publisher={alphaXiv},
      url={https://www.alphaxiv.org/abs/2612.spectral-anticollapse-self-supervised-clustering},
}
```
