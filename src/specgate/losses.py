"""
Core Spectral Anisotropic Anti-Collapse regularisers (MIT License).

Implements the objectives and linear-complexity eigenbasis trackers from:
  "Don't Fill Every Dimension: Spectral Anisotropic Anti-Collapse for
   Unknown-K Self-Supervised Clustering".

All modules in this file are self-contained, depend only on PyTorch, and serve as
drop-in replacements for isotropic anti-collapse terms (e.g., VICReg var+cov or
SIGReg) across any multi-view SSL or world-model architecture:

  - SpecVarLoss           (Eq. 6, Proposition 1): zero-gate spectral variance hinge
                          ReLU(gamma - lambda_j) with analytical phase switch at
                          rho* = 1 - mu / 2.
  - SpecGateLoss          (Eq. 7-8): cross-view relative-R^2 gated spectral std hinge
                          w_j * ReLU(gamma - sqrt(lambda_j + eps)), zero added hyperparams.
  - OnlineBlockPowerBasis (Sec. 4, App. D): bilinear O(B d r + d r^2 + r^3) online
                          block-power + Rayleigh-Ritz subspace tracker.
  - FrobSpecLoss          (App. D ablation): zero-eigh bilateral Frobenius penalty
                          (1 / 2d) ||Sigma - I||_F^2 (unbiased Gram & Hutchinson sketch).
"""
from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

BasisMode = Literal["auto", "eigh", "dual_gram", "power"]


@torch.no_grad()
def dual_gram_eigenbasis(
    zflat: torch.Tensor,
    rank: int,
    denom: float,
    jitter: float = 1e-7,
) -> torch.Tensor:
    """Exact top-`rank` eigenvectors of (zflat^T zflat) / denom via the N x N dual Gram
    matrix G = (zflat zflat^T) / denom (Sirovich 1987). Complexity: O(N^2 d + N^3),
    linear in ambient dimension d when d > N.

    Args:
        zflat: Centered representations of shape [N, d].
        rank: Number of leading eigenvectors to return (r <= min(N, d)).
        denom: Normalisation denominator (e.g. V * (B - 1)).
        jitter: Small diagonal jitter for numerical stability.

    Returns:
        Orthonormal basis U of shape [d, rank] (ascending eigenvalue order).
    """
    N, d = zflat.shape
    r = min(rank, N, d)
    zf = zflat.float()
    G = (zf @ zf.t()) / denom
    G.diagonal().add_(jitter)
    evals, Q = torch.linalg.eigh(G)
    ev = evals[-r:].clamp_min(jitter)
    Q_r = Q[:, -r:]
    U = (zf.t() @ Q_r) / torch.sqrt(ev * denom).unsqueeze(0)
    U, _ = torch.linalg.qr(U)
    return U.to(dtype=zflat.dtype)


@torch.no_grad()
def compute_eigenbasis(
    zc: torch.Tensor,
    rank: Optional[int] = None,
    mode: Literal["auto", "eigh", "dual_gram"] = "auto",
    jitter: float = 1e-8,
) -> torch.Tensor:
    """Compute detached top-r orthonormal eigenvectors of the pooled covariance Sigma_11
    (Eq. 5). Gradients flow solely through the projections P = zc @ U, which yields
    exact eigenvalue gradients by the envelope theorem (Danskin / Hellmann-Feynman).

    Args:
        zc: Per-view centered tensor of shape [V, B, d].
        rank: Number of eigenvectors r; defaults to min(d, B - 2).
        mode:
            - "auto": uses Dual-Gram when d > V * B, else float64 d x d eigh.
            - "eigh": exact float64 eigh on d x d covariance.
            - "dual_gram": exact dual Gram eigh on (V * B) x (V * B) matrix.
        jitter: Small diagonal jitter breaking exact zero-eigenvalue degeneracy.

    Returns:
        Orthonormal matrix U of shape [d, r].
    """
    V, B, d = zc.shape
    r = min(d, max(1, B - 2)) if rank is None else min(rank, d, max(1, V * B - 1))
    N = V * B
    denom = float(V * max(1, B - 1))
    zflat = zc.reshape(N, d)

    use_dual = (mode == "dual_gram") or (mode == "auto" and d > N)
    if use_dual:
        return dual_gram_eigenbasis(zflat, rank=r, denom=denom, jitter=max(jitter, 1e-7))

    zf = zflat.double()
    S11 = (zf.t() @ zf) / denom
    S11.diagonal().add_(jitter)
    _, U_all = torch.linalg.eigh(S11)
    return U_all[:, -r:].to(dtype=zc.dtype)


@torch.no_grad()
def relative_r2_weights(
    zc: torch.Tensor,
    U: torch.Tensor,
    n_global: int = 2,
    gate_power: float = 2.0,
    gate_pairs: Literal["gl", "ll", "all"] = "gl",
    rel_norm: bool = True,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute detached cross-view correlation rho_j and relative-R^2 gate w_j (Eq. 8).

    Args:
        zc: Per-view centered representations of shape [V, B, d].
        U: Detached orthonormal basis of shape [d, r].
        n_global: Number of leading global views (first `n_global` entries of dim 0).
        gate_power: Exponent p in w_j = (rho_eff_j)^p (default 2.0, Gaussian MI order).
        gate_pairs: View pairs used to estimate rho_j:
            - "gl": global vs local views if V > n_global, else all pairs (paper default).
            - "ll": local vs local views (requires V - n_global >= 2).
            - "all": all unordered pairs (i < j).
        rel_norm: Divide clipped rho_j^+ by max_k rho_k^+ + eps so the cleanest mode
            receives weight 1 (paper default).
        eps: Numerical floor for max normalisation.

    Returns:
        (w, rho): Gate weights w [r] and raw mean cross-view correlations rho [r].
    """
    V = zc.shape[0]
    P = torch.einsum("vbd,dr->vbr", zc.detach(), U)          # [V, B, r]
    p_var = (P * P).mean(dim=1).clamp_min(1e-8)              # [V, r]

    rhos = []
    if gate_pairs == "ll" and (V - n_global) >= 2:
        pairs = [(a, b) for a in range(n_global, V) for b in range(a + 1, V)]
    elif gate_pairs == "gl" and V > n_global and n_global >= 1:
        pairs = [(i, j) for i in range(n_global) for j in range(n_global, V)]
    else:
        pairs = [(i, j) for i in range(V) for j in range(i + 1, V)]

    for i, j in pairs:
        cov_ij = (P[i] * P[j]).mean(dim=0)
        rhos.append(cov_ij / torch.sqrt(p_var[i] * p_var[j]))

    rho = torch.stack(rhos, dim=0).mean(dim=0)               # [r]
    rho_pos = rho.clamp(0.0, 1.0)
    if rel_norm:
        rho_eff = rho_pos / rho_pos.max().clamp_min(eps)
    else:
        rho_eff = rho_pos
    w = rho_eff.pow(gate_power)
    return w, rho


class OnlineBlockPowerBasis(nn.Module):
    """Stateful O(N d r + d r^2 + r^3) online block-power + Rayleigh-Ritz tracker.

    Eliminates both d x d and N x N matrix construction by maintaining a persistent
    orthonormal basis U in R^{d x r} updated via associative matmuls:
        Y = Z^T (Z U) / (N - 1),   U <- qr(Y),   U <- U @ eigh((Z U)^T (Z U) / (N - 1)).

    Matches exact SpecGate accuracy while scaling linearly in both batch size B and
    embedding dimension d (471x faster and 80% less VRAM than exact eigh at B=2048, d=8192).
    """

    def __init__(
        self,
        dim: int,
        rank: int = 128,
        n_power: int = 1,
        warmup_power: int = 4,
        update_every: int = 1,
        ema: float = 0.0,
        jitter: float = 1e-7,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.rank = min(int(dim), int(rank))
        self.n_power = int(n_power)
        self.warmup_power = int(warmup_power)
        self.update_every = max(1, int(update_every))
        self.ema = float(ema)
        self.jitter = float(jitter)
        self._step = 0
        U0 = torch.linalg.qr(torch.randn(self.dim, self.rank))[0]
        self.register_buffer("U", U0)

    @torch.no_grad()
    def update(self, zc: torch.Tensor) -> torch.Tensor:
        """Update basis from centered multi-view batch zc of shape [V, B, d]."""
        V, B, d = zc.shape
        if d != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {d}")
        if self._step % self.update_every == 0:
            zflat = zc.detach().reshape(V * B, d).float()
            N = zflat.shape[0]
            denom = float(max(1, N - 1))
            steps = self.warmup_power if self._step == 0 else self.n_power
            U = self.U.float()
            for _ in range(steps):
                P = zflat @ U                                # [N, r]
                Y = (zflat.t() @ P) / denom                  # [d, r]
                if self.ema > 0.0:
                    Y = (1.0 - self.ema) * Y + self.ema * U
                U, _ = torch.linalg.qr(Y)
            P = zflat @ U
            C_r = (P.t() @ P) / denom                        # [r, r]
            C_r.diagonal().add_(self.jitter)
            _, Q = torch.linalg.eigh(C_r)
            self.U.copy_((U @ Q).to(dtype=self.U.dtype))
        self._step += 1
        return self.U.to(dtype=zc.dtype)


def _view_invariance(z: torch.Tensor, n_global: int) -> torch.Tensor:
    """VICReg multi-view MSE invariance between global views and all other views."""
    V = z.shape[0]
    ng = min(max(1, n_global), V - 1) if V > 1 else 1
    if V <= 1:
        return z.new_zeros(())
    pairs = [F.mse_loss(z[i], z[j]) for i in range(ng) for j in range(V) if j != i]
    return torch.stack(pairs).mean()


class SpecVarLoss(nn.Module):
    """Unweighted Spectral Variance Hinge (Eq. 6, Proposition 1).

    Replaces VICReg's coordinate std hinge and covariance penalty with:
        L_reg = (1 / d) * sum_{j=1}^r ReLU(gamma - lambda_j)
    in the detached pooled eigenbasis U. Because d/d(lambda_j) ReLU(1 - lambda_j) = -1
    is bounded at lambda_j -> 0 (removing VICReg's -1 / (2 sqrt(lambda_j)) singularity),
    each mode switches sharply at cross-view correlation rho* = 1 - mu / 2.

    Args:
        gamma: Target variance floor per active mode (default 1.0).
        mu: Relative weight of variance hinge vs invariance (default 1.0 -> rho* = 0.5).
        sim_w: Invariance loss weight when `include_invariance=True` (default 25.0).
        reg_w: Base regulariser weight when `include_invariance=True` (default 25.0).
        include_invariance: If True, returns `sim_w * L_inv + (reg_w * mu) * L_reg`;
            if False, returns the regulariser `L_reg` alone (for drop-in use with custom
            invariance or world-model prediction losses).
        basis: Eigenbasis solver: "auto" (exact Dual-Gram if d > VB else eigh),
            "eigh", "dual_gram", or "power" (requires `dim` to be provided).
        dim: Embedding dimension (required only when `basis="power"`).
        power_rank: Tracked subspace rank r for `basis="power"` (default 128).
        power_steps: Power iterations per step when `basis="power"` (default 1).
    """

    def __init__(
        self,
        gamma: float = 1.0,
        mu: float = 1.0,
        sim_w: float = 25.0,
        reg_w: float = 25.0,
        include_invariance: bool = False,
        basis: BasisMode = "auto",
        dim: Optional[int] = None,
        power_rank: int = 128,
        power_steps: int = 1,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.mu = float(mu)
        self.sim_w = float(sim_w)
        self.reg_w = float(reg_w)
        self.include_invariance = bool(include_invariance)
        self.basis = basis
        self.tracker: Optional[OnlineBlockPowerBasis] = None
        if basis == "power":
            if dim is None:
                raise ValueError("`dim` must be specified when basis='power'.")
            self.tracker = OnlineBlockPowerBasis(dim=dim, rank=power_rank, n_power=power_steps)

    def forward(
        self,
        z: torch.Tensor,
        n_global: int = 2,
        return_stats: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, float]]:
        """Compute SpecVar regulariser (or full SSL loss if `include_invariance=True`).

        Args:
            z: Multi-view embeddings of shape [V, B, d] (or single-view [B, d] when
                `include_invariance=False`).
            n_global: Number of global views for invariance calculation.
            return_stats: If True, returns `(loss, stats_dict)`.
        """
        if z.ndim == 2:
            z = z.unsqueeze(0)
        V, B, d = z.shape
        zc = z - z.mean(dim=1, keepdim=True)

        if self.tracker is not None:
            U = self.tracker.update(zc)
        else:
            U = compute_eigenbasis(zc, mode=self.basis)  # type: ignore[arg-type]

        P = torch.einsum("vbd,dr->vbr", zc, U)
        lam = (P * P).sum(dim=1) / max(1, B - 1)             # [V, r]
        reg = F.relu(self.gamma - lam).sum(dim=-1).mean() / d

        if self.include_invariance:
            inv = _view_invariance(z, n_global=n_global)
            loss = self.sim_w * inv + (self.reg_w * self.mu) * reg
        else:
            inv = z.new_zeros(())
            loss = reg

        if not return_stats:
            return loss

        with torch.no_grad():
            lm = lam.mean(0)
            stats = dict(
                inv=float(inv.item()),
                spec_var=float(reg.item()),
                n_act=float((lm > 0.1).sum().item()),
                n_full=float((lm > 0.8).sum().item()),
                lam_top10=float(lm[-min(10, lm.numel()):].mean().item()),
            )
        return loss, stats


class SpecGateLoss(nn.Module):
    """Relative-R^2 Gated Spectral Anti-Collapse (Eq. 7-8).

    Proposed default method with ZERO added hyperparameters:
        L_reg = (1 / d) * sum_{j=1}^r w_j * ReLU(gamma - sqrt(lambda_j + eps))
        w_j   = sg( (clip(rho_j, 0, 1) / (max_k clip(rho_k, 0, 1) + 1e-4))^p )

    Modes consistent across views (high cross-view correlation rho_j) receive full
    anti-collapse weight w_j -> 1, while noise / nuisance modes receive w_j -> 0
    and are freely compressed by the invariance loss.

    Args:
        gamma: Target standard deviation floor for clean signal modes (default 1.0).
        eps: Stabiliser inside sqrt(lambda_j + eps) (default 1e-4).
        gate_power: Exponent p in w_j (default 2.0).
        gate_pairs: Which view pairs estimate rho_j ("gl", "ll", or "all"; default "gl").
        rel_norm: Normalise rho_j^+ by max_k rho_k^+ (default True).
        sim_w: Invariance loss weight when `include_invariance=True` (default 25.0).
        reg_w: Regulariser weight when `include_invariance=True` (default 25.0).
        include_invariance: If True, returns `sim_w * L_inv + reg_w * L_reg`;
            if False, returns the standalone regulariser `L_reg`.
        basis: Eigenbasis solver: "auto" (exact Dual-Gram if d > VB else eigh),
            "eigh", "dual_gram", or "power" (strictly bilinear O(B d r)).
        dim: Embedding dimension (required only when `basis="power"`).
        power_rank: Tracked subspace rank r for `basis="power"` (default 128).
        power_steps: Power iterations per step when `basis="power"` (default 1).
        update_every: Refresh interval for `basis="power"` (default 1).
    """

    def __init__(
        self,
        gamma: float = 1.0,
        eps: float = 1e-4,
        gate_power: float = 2.0,
        gate_pairs: Literal["gl", "ll", "all"] = "gl",
        rel_norm: bool = True,
        sim_w: float = 25.0,
        reg_w: float = 25.0,
        include_invariance: bool = False,
        basis: BasisMode = "auto",
        dim: Optional[int] = None,
        power_rank: int = 128,
        power_steps: int = 1,
        update_every: int = 1,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.gate_power = float(gate_power)
        self.gate_pairs = gate_pairs
        self.rel_norm = bool(rel_norm)
        self.sim_w = float(sim_w)
        self.reg_w = float(reg_w)
        self.include_invariance = bool(include_invariance)
        self.basis = basis
        self.tracker: Optional[OnlineBlockPowerBasis] = None
        if basis == "power":
            if dim is None:
                raise ValueError("`dim` must be specified when basis='power'.")
            self.tracker = OnlineBlockPowerBasis(
                dim=dim,
                rank=power_rank,
                n_power=power_steps,
                update_every=update_every,
            )

    def forward(
        self,
        z: torch.Tensor,
        n_global: int = 2,
        gate_alpha: float = 1.0,
        return_stats: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, float]]:
        """Compute SpecGate regulariser (or full SSL loss if `include_invariance=True`).

        Args:
            z: Multi-view embeddings of shape [V, B, d] with V >= 2.
            n_global: Number of leading global views (default 2; use 1 for 2-view setups).
            gate_alpha: Optional blend between uniform (0.0) and gated (1.0, default).
            return_stats: If True, returns `(loss, stats_dict)`.
        """
        if z.ndim != 3 or z.shape[0] < 2:
            raise ValueError(f"SpecGateLoss expects multi-view tensor [V>=2, B, d], got {tuple(z.shape)}")
        V, B, d = z.shape
        zc = z - z.mean(dim=1, keepdim=True)

        if self.tracker is not None:
            U = self.tracker.update(zc)
        else:
            U = compute_eigenbasis(zc, mode=self.basis)  # type: ignore[arg-type]

        w_sig, rho = relative_r2_weights(
            zc,
            U,
            n_global=n_global,
            gate_power=self.gate_power,
            gate_pairs=self.gate_pairs,
            rel_norm=self.rel_norm,
        )
        if gate_alpha < 1.0:
            w = (1.0 - gate_alpha) * torch.ones_like(w_sig) + gate_alpha * w_sig
        else:
            w = w_sig

        P = torch.einsum("vbd,dr->vbr", zc, U)
        lam = (P * P).sum(dim=1) / max(1, B - 1)             # [V, r]
        s = torch.sqrt(lam + self.eps)
        reg = (w.unsqueeze(0) * F.relu(self.gamma - s)).sum(dim=-1).mean() / d

        if self.include_invariance:
            inv = _view_invariance(z, n_global=n_global)
            loss = self.sim_w * inv + self.reg_w * reg
        else:
            inv = z.new_zeros(())
            loss = reg

        if not return_stats:
            return loss

        with torch.no_grad():
            s_mean = s.mean(0)
            stats = dict(
                inv=float(inv.item()),
                spec_var=float(reg.item()),
                n_sig=float((w_sig > 0.2).sum().item()),
                n_hi=float((w_sig > 0.5).sum().item()),
                rho_top10=float(rho[-min(10, rho.numel()):].mean().item()),
                s_sig=float((s_mean * w_sig).sum().item() / max(float(w_sig.sum().item()), 1e-6)),
                s_noise=float(
                    (s_mean * (1.0 - w_sig)).sum().item()
                    / max(float((1.0 - w_sig).sum().item()), 1e-6)
                ),
            )
        return loss, stats


class FrobSpecLoss(nn.Module):
    """Bilateral Frobenius Spectral Water-Filling ablation (Appendix D).

    Computes the orthogonally invariant Frobenius penalty:
        L_FrobSpec = (1 / 2d) * ||Sigma - I||_F^2 = (1 / 2d) * (tr(Sigma^2) - 2 tr(Sigma) + d)
    without eigendecomposition, via either:
      - mode="exact": unbiased U-statistic using associative Gram Z Z^T (d >= B) or Z^T Z (B > d).
      - mode="sketch": strictly bilinear O(V B d M) split-half Rademacher Hutchinson estimator.

    Included as the negative ablation showing that a cheap bilateral penalty collapses
    heavy-tailed real neural data (IBL), proving the unilateral spectral hinge is essential.
    """

    def __init__(self, mode: Literal["exact", "sketch"] = "exact", n_probes: int = 64) -> None:
        super().__init__()
        if mode not in ("exact", "sketch"):
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.n_probes = int(n_probes)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim == 2:
            z = z.unsqueeze(0)
        V, B, d = z.shape
        zc = z - z.mean(dim=1, keepdim=True)
        tr_s = (zc * zc).sum(dim=(1, 2)) / max(1, B - 1)

        if self.mode == "sketch":
            hb = B // 2
            zA = zc[:, :hb, :]
            zB = zc[:, hb : 2 * hb, :]
            W = torch.randint(0, 2, (V, d, self.n_probes), device=zc.device, dtype=zc.dtype) * 2.0 - 1.0
            YA = torch.bmm(zA.transpose(1, 2), torch.bmm(zA, W)) / max(1, hb)
            YB = torch.bmm(zB.transpose(1, 2), torch.bmm(zB, W)) / max(1, hb)
            tr_s2 = (YA * YB).sum(dim=(1, 2)) / self.n_probes
        elif d >= B:
            G = torch.bmm(zc, zc.transpose(1, 2))
            diag_sq = torch.diagonal(G, dim1=1, dim2=2).square().sum(dim=-1)
            tr_s2 = (G.square().sum(dim=(1, 2)) - diag_sq) / max(1, B * (B - 1))
        else:
            S = torch.bmm(zc.transpose(1, 2), zc) / max(1, B - 1)
            row_norm4 = (zc * zc).sum(dim=-1).square().sum(dim=-1)
            tr_s2 = (S.square().sum(dim=(1, 2)) * ((B - 1) ** 2) - row_norm4) / max(1, B * (B - 1))

        return (0.5 * (tr_s2 - 2.0 * tr_s + d) / d).mean()


def specgate_loss(
    z: torch.Tensor,
    n_global: int = 2,
    gamma: float = 1.0,
    gate_power: float = 2.0,
    basis: Literal["auto", "eigh", "dual_gram"] = "auto",
) -> torch.Tensor:
    """Functional drop-in SpecGate regulariser for multi-view batch z of shape [V, B, d]."""
    return SpecGateLoss(
        gamma=gamma,
        gate_power=gate_power,
        include_invariance=False,
        basis=basis,
    )(z, n_global=n_global)


def specvar_loss(
    z: torch.Tensor,
    gamma: float = 1.0,
    basis: Literal["auto", "eigh", "dual_gram"] = "auto",
) -> torch.Tensor:
    """Functional drop-in SpecVar regulariser for batch z of shape [V, B, d] or [B, d]."""
    return SpecVarLoss(
        gamma=gamma,
        include_invariance=False,
        basis=basis,
    )(z)
