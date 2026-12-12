"""
SpecGate: Spectral Anisotropic Anti-Collapse for Unknown-K Self-Supervised Clustering.

Core MIT-licensed modules:
  - SpecGateLoss          : Relative-R^2 gated spectral std hinge (zero added hyperparameters).
  - SpecVarLoss           : Unweighted spectral variance hinge (exact phase transition rho* = 1 - mu/2).
  - OnlineBlockPowerBasis : Bilinear O(B d r) Rayleigh-Ritz orthonormal eigenbasis tracker.
  - FrobSpecLoss          : Zero-eigh bilateral Frobenius ablation (exact U-statistic & Hutchinson sketch).
  - SpikeEncoder          : Spatiotemporal Transformer encoder for multi-channel spike waveforms.
"""
from .losses import (
    FrobSpecLoss,
    OnlineBlockPowerBasis,
    SpecGateLoss,
    SpecVarLoss,
    compute_eigenbasis,
    dual_gram_eigenbasis,
    relative_r2_weights,
    specgate_loss,
    specvar_loss,
)
from .models import METHODS, SpecGateSSL, SpecVarSSL, SpikeEncoder, build_model

__all__ = [
    "SpecGateLoss",
    "SpecVarLoss",
    "OnlineBlockPowerBasis",
    "FrobSpecLoss",
    "compute_eigenbasis",
    "dual_gram_eigenbasis",
    "relative_r2_weights",
    "specgate_loss",
    "specvar_loss",
    "SpikeEncoder",
    "SpecGateSSL",
    "SpecVarSSL",
    "METHODS",
    "build_model",
]
__version__ = "0.1.0"
