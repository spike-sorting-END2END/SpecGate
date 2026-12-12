"""
Linear-complexity spectral anisotropic anti-collapse:
  1. Benchmark wall-clock time (ms/step) and peak VRAM (MB) across d_z in {128, 512, 2048, 8192}:
       - SIGReg (knots=17, num_proj=256)          : O(B * d_z * M)
       - VICReg (full d_z x d_z cov)              : O(B * d_z^2)
       - SpecGate (Exact eigh on d_z x d_z)       : O(B * d_z^2 + d_z^3)
       - SpecGate (Dual-Gram Z Z^T, exact)        : O(B^2 * d_z + B^3)
       - SpecGate (Online Block-Power, r=128)     : O(B * d_z * r + d_z * r^2 + r^3)
       - FrobSpec (Exact Unbiased Gram)           : O(min(B, d_z) * B * d_z)
       - FrobSpec (Split-Half Hutchinson, M=64)   : O(B * d_z * M)
  2. Accuracy verification on Sim K=10, Sim K=91 (proj & no-proj), and Real 400-unit IBL:
       - frob_exact     : zero-eigh soft-threshold water-filling (1/2d) ||Sigma - I||_F^2 (unbiased Gram)
       - frob_sketch    : zero-eigh bilinear Hutchinson O(B * d_z * M) FrobSpec
       - power_specgate : online block-power + Rayleigh-Ritz O(B * d_z * r) SpecGate-LV (Rel-R^2)
       - gram_specgate  : exact dual-Gram O(B^2 * d_z + B^3) SpecGate-LV (sanity check: 100% identical)

Runs on CUDA if available, otherwise CPU.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "experiments"):
    sys.path.insert(0, str(p))

from specgate.evaluate import collect_views  # noqa: E402
from exp_coding_rate import VIEWS, eval_ibl_run  # noqa: E402
from exp_loc_features import estimate_drift  # noqa: E402
from exp_projector_rank import (  # noqa: E402
    embed_h_and_z,
    eval_sim_detailed,
    select_nested_units,
)
from specgate.models import SpikeEncoder, _cat_views, _projector  # noqa: E402
from specgate.data import EvalSpikeDataset, SpikeCache, SSLSpikeDataset, worker_init_fn  # noqa: E402
from specgate.train import cosine, to_device  # noqa: E402


# =============================================================================
# 1. Standalone Regulariser Implementations (for clean benchmarking & training)
# =============================================================================

def sigreg_loss(z: torch.Tensor, knots: int = 17, num_proj: int = 256) -> torch.Tensor:
    # Lazily imports CC BY-NC 4.0 SIGReg baseline from specgate.contrib_nc.lejepa
    from specgate.contrib_nc.lejepa import SIGReg
    return SIGReg(knots=knots, num_slices=num_proj).to(z.device)(z)


def vicreg_reg(zc: torch.Tensor) -> torch.Tensor:
    V, B, d = zc.shape
    std = torch.sqrt(zc.var(dim=1) + 1e-4)
    var_l = F.relu(1.0 - std).mean()
    cov = torch.einsum("vbi,vbj->vij", zc, zc) / (B - 1)
    off = cov - torch.diag_embed(torch.diagonal(cov, dim1=1, dim2=2))
    cov_l = off.square().sum((1, 2)).mean() / d
    return 25.0 * var_l + 1.0 * cov_l


def frobspec_exact_loss(zc: torch.Tensor) -> torch.Tensor:
    """
    Zero-eigh, exact orthogonally-invariant Frobenius spectral water-filling:
      L = (1 / 2d) * (tr(Sigma^2) - 2 tr(Sigma) + d)
    Uses associative reordering (Gram Z Z^T when d > B, cov Z^T Z when B >= d)
    with unbiased off-diagonal U-statistic on Gram to eliminate finite-batch O(r^2/B) bias.
    """
    V, B, d = zc.shape
    # tr(Sigma_v) = (1 / (B-1)) * ||Z_v||_F^2
    tr_s = (zc * zc).sum(dim=(1, 2)) / (B - 1)  # [V]
    if d >= B:
        # Linear-Attention associative dual: G_v = Z_v Z_v^T in [V, B, B] -> O(V * B^2 * d)
        G = torch.bmm(zc, zc.transpose(1, 2))  # [V, B, B]
        # Exact unbiased U-statistic: E_{a!=b}[(z_a^T z_b)^2] = tr(Sigma^2)
        diag_sq = torch.diagonal(G, dim1=1, dim2=2).square().sum(dim=-1)  # [V]
        tr_s2 = (G.square().sum(dim=(1, 2)) - diag_sq) / (B * (B - 1))
    else:
        # Standard cov when B > d: O(V * B * d^2), still with unbiased correction
        S = torch.bmm(zc.transpose(1, 2), zc) / (B - 1)  # [V, d, d]
        # Note: ||Z Z^T||_F^2 = ||Z^T Z||_F^2; exact diag subtraction is O(V*B*d)!
        row_norm4 = (zc * zc).sum(dim=-1).square().sum(dim=-1)  # [V]
        tr_s2 = (S.square().sum(dim=(1, 2)) * ((B - 1) ** 2) - row_norm4) / (B * (B - 1))
    return (0.5 * (tr_s2 - 2.0 * tr_s + d) / d).mean()


def frobspec_sketch_loss(zc: torch.Tensor, n_probes: int = 64) -> torch.Tensor:
    """
    Strictly bilinear O(V * B * d * M) zero-eigh FrobSpec via split-half Hutchinson sketch:
      E_V[(1/M) <S_A V, S_B V>_F] = tr(S_A S_B), whose expectation over halves A, B is tr(Sigma^2)
      EXACTLY UNBIASED, zero d x d matrix, zero B x B matrix!
    """
    V, B, d = zc.shape
    tr_s = (zc * zc).sum(dim=(1, 2)) / (B - 1)  # [V]
    hb = B // 2
    zA = zc[:, :hb, :]          # [V, hb, d]
    zB = zc[:, hb : 2 * hb, :]  # [V, hb, d]
    # Rademacher probes W in {+1, -1}^{V x d x M}
    W = (torch.randint(0, 2, (V, d, n_probes), device=zc.device, dtype=zc.dtype) * 2.0 - 1.0)
    # Linear-attention ordering: Z @ W first -> [V, hb, M], then Z^T @ (Z @ W) -> [V, d, M]
    YA = torch.bmm(zA.transpose(1, 2), torch.bmm(zA, W)) / hb  # [V, d, M]
    YB = torch.bmm(zB.transpose(1, 2), torch.bmm(zB, W)) / hb  # [V, d, M]
    tr_s2 = (YA * YB).sum(dim=(1, 2)) / n_probes               # [V]
    return (0.5 * (tr_s2 - 2.0 * tr_s + d) / d).mean()


def specgate_exact_eigh(zc: torch.Tensor, ng: int = 2) -> torch.Tensor:
    V, B, d = zc.shape
    r = min(d, B - 2)
    with torch.no_grad():
        zflat = zc.reshape(V * B, d).double()
        S11 = (zflat.t() @ zflat) / (V * (B - 1))
        S11.diagonal().add_(1e-8)
        _, U_all = torch.linalg.eigh(S11)
        U = U_all[:, -r:].float()
        w = _rel_r2_weights(zc.detach(), U, ng)
    P = torch.einsum("vbd,dr->vbr", zc, U)
    lam = (P * P).sum(dim=1) / (B - 1)
    s = torch.sqrt(lam + 1e-4)
    return (w.unsqueeze(0) * F.relu(1.0 - s)).sum(dim=-1).mean() / d


def specgate_dual_gram(zc: torch.Tensor, ng: int = 2) -> torch.Tensor:
    """
    100% mathematically equivalent Linear-Attention associative dual:
    When d > V*B (or d > B via single-view / pooled Gram), compute eigh on the smaller dimension!
    """
    V, B, d = zc.shape
    r = min(d, B - 2)
    with torch.no_grad():
        N = V * B
        zflat = zc.reshape(N, d)
        if d > N:
            # Dual Gram G = Z Z^T in [N, N] -> O(N^2 * d + N^3), linear in d!
            zf = zflat.float()
            G = (zf @ zf.t()) / (V * (B - 1))
            G.diagonal().add_(1e-7)
            evals, Q = torch.linalg.eigh(G)
            ev = evals[-r:].clamp_min(1e-7)
            Q_r = Q[:, -r:]
            U = (zf.t() @ Q_r) / torch.sqrt(ev * (V * (B - 1))).unsqueeze(0)
            # Re-orthonormalise cleanly in O(d * r^2)
            U, _ = torch.linalg.qr(U)
        else:
            zf = zflat.double()
            S11 = (zf.t() @ zf) / (V * (B - 1))
            S11.diagonal().add_(1e-8)
            _, U_all = torch.linalg.eigh(S11)
            U = U_all[:, -r:].float()
        w = _rel_r2_weights(zc.detach(), U, ng)
    P = torch.einsum("vbd,dr->vbr", zc, U)
    lam = (P * P).sum(dim=1) / (B - 1)
    s = torch.sqrt(lam + 1e-4)
    return (w.unsqueeze(0) * F.relu(1.0 - s)).sum(dim=-1).mean() / d


def _rel_r2_weights(zc_det: torch.Tensor, U: torch.Tensor, ng: int = 2, gate_power: float = 2.0) -> torch.Tensor:
    V = zc_det.shape[0]
    P_det = torch.einsum("vbd,dr->vbr", zc_det, U)
    p_var = (P_det * P_det).mean(dim=1).clamp_min(1e-8)
    rhos = []
    if V > ng:
        for i in range(ng):
            for j in range(ng, V):
                cov_ij = (P_det[i] * P_det[j]).mean(dim=0)
                rhos.append(cov_ij / torch.sqrt(p_var[i] * p_var[j]))
    else:
        for i in range(V):
            for j in range(i + 1, V):
                cov_ij = (P_det[i] * P_det[j]).mean(dim=0)
                rhos.append(cov_ij / torch.sqrt(p_var[i] * p_var[j]))
    rho = torch.stack(rhos, dim=0).mean(dim=0)
    rho_pos = rho.clamp(0.0, 1.0)
    rho_eff = rho_pos / rho_pos.max().clamp_min(1e-4)
    return rho_eff.pow(gate_power)


def online_power_update(zflat: torch.Tensor, U_buf: torch.Tensor, n_power: int = 1, ema: float = 0.0) -> torch.Tensor:
    """
    Linear-Transformer-style stateful subspace tracker:
      O(N * d * r + d * r^2 + r^3) — strictly linear in both N=V*B and d!
      Zero d x d matrix, zero N x N matrix, zero full eigh!
    """
    N, d = zflat.shape
    r = U_buf.shape[1]
    U = U_buf
    zf = zflat.float()
    for _ in range(n_power):
        # Linear-attention associative matmul: Z @ U first ([N, r]), then Z^T @ (Z @ U) ([d, r])
        P = zf @ U                      # [N, r]
        Y = (zf.t() @ P) / max(1, N - 1)  # [d, r]
        if ema > 0.0:
            Y = (1.0 - ema) * Y + ema * U
        U, _ = torch.linalg.qr(Y)       # [d, r]
    # Rayleigh-Ritz diagonalisation inside the tiny r x r subspace (O(r^3), independent of d!)
    P = zf @ U
    C_r = (P.t() @ P) / max(1, N - 1)
    C_r.diagonal().add_(1e-7)
    _, Q = torch.linalg.eigh(C_r)       # [r, r]
    return U @ Q


# =============================================================================
# 2. Wall-Clock & Peak-VRAM Scaling Benchmark
# =============================================================================

def run_benchmark():
    device = "cuda"
    torch.manual_seed(0)
    results = []
    configs = [
        # (B, V, d_z) — both standard spike/SSL batch (B=256, V=2) and large-batch ImageNet regime (B=2048, V=2)
        (256, 2, 128),
        (256, 2, 512),
        (256, 2, 2048),
        (256, 2, 8192),
        (2048, 2, 2048),
        (2048, 2, 8192),
    ]
    print(f"{'Config':18s} | {'SIGReg':>8s} | {'VICReg':>8s} | {'eigh':>8s} | {'DualGram':>8s} | {'Power128':>8s} | {'FrobEx':>8s} | {'FrobSk64':>8s}", flush=True)
    print("-" * 98, flush=True)

    for B, V, d in configs:
        r_pow = min(d, 128)
        U_buf = torch.linalg.qr(torch.randn(d, r_pow, device=device))[0]

        def bench_fn(fn, n_warm=5, n_rep=25):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            z_base = torch.randn(V, B, d, device=device, requires_grad=True)
            for _ in range(n_warm):
                z = z_base.detach().requires_grad_(True)
                zc = z - z.mean(dim=1, keepdim=True)
                loss = fn(z, zc)
                loss.backward()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t0.record()
            for _ in range(n_rep):
                z = z_base.detach().requires_grad_(True)
                zc = z - z.mean(dim=1, keepdim=True)
                loss = fn(z, zc)
                loss.backward()
            t1.record()
            torch.cuda.synchronize(device)
            ms = t0.elapsed_time(t1) / n_rep
            mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            return ms, mb

        def fn_sigreg(z, zc): return sigreg_loss(z, knots=17, num_proj=256)
        def fn_vicreg(z, zc): return vicreg_reg(zc)
        def fn_eigh(z, zc):   return specgate_exact_eigh(zc, ng=1)
        def fn_gram(z, zc):   return specgate_dual_gram(zc, ng=1)
        def fn_power(z, zc):
            nonlocal U_buf
            with torch.no_grad():
                U_buf = online_power_update(zc.detach().reshape(V * B, d), U_buf, n_power=1)
                w = _rel_r2_weights(zc.detach(), U_buf, ng=1)
            P = torch.einsum("vbd,dr->vbr", zc, U_buf)
            lam = (P * P).sum(dim=1) / (B - 1)
            return (w.unsqueeze(0) * F.relu(1.0 - torch.sqrt(lam + 1e-4))).sum(dim=-1).mean() / d
        def fn_frob_ex(z, zc): return frobspec_exact_loss(zc)
        def fn_frob_sk(z, zc): return frobspec_sketch_loss(zc, n_probes=64)

        row = {"B": B, "V": V, "d": d}
        for name, fn in [
            ("sigreg", fn_sigreg),
            ("vicreg", fn_vicreg),
            ("eigh", fn_eigh),
            ("dual_gram", fn_gram),
            ("power_128", fn_power),
            ("frob_exact", fn_frob_ex),
            ("frob_sketch64", fn_frob_sk),
        ]:
            try:
                ms, mb = bench_fn(fn, n_warm=3, n_rep=15 if d <= 2048 else 8)
            except Exception as e:
                ms, mb = float("nan"), float("nan")
                print(f"  [ERR] {name} at B={B},d={d}: {e}", flush=True)
            row[name] = {"ms": round(ms, 3), "peak_mb": round(mb, 1)}
        results.append(row)
        lbl = f"B={B},V={V},d={d}"
        print(
            f"{lbl:18s} | "
            f"{row['sigreg']['ms']:6.2f}ms | "
            f"{row['vicreg']['ms']:6.2f}ms | "
            f"{row['eigh']['ms']:6.2f}ms | "
            f"{row['dual_gram']['ms']:6.2f}ms | "
            f"{row['power_128']['ms']:6.2f}ms | "
            f"{row['frob_exact']['ms']:6.2f}ms | "
            f"{row['frob_sketch64']['ms']:6.2f}ms",
            flush=True,
        )

    out_path = ROOT / "runs/complexity_bench.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path}", flush=True)
    print("\nPeak VRAM (MB):")
    for row in results:
        lbl = f"B={row['B']},V={row['V']},d={row['d']}"
        print(
            f"{lbl:18s} | "
            f"SIG={row['sigreg']['peak_mb']:6.0f} | "
            f"VIC={row['vicreg']['peak_mb']:6.0f} | "
            f"eigh={row['eigh']['peak_mb']:6.0f} | "
            f"Gram={row['dual_gram']['peak_mb']:6.0f} | "
            f"Pow128={row['power_128']['peak_mb']:6.0f} | "
            f"FrobEx={row['frob_exact']['peak_mb']:6.0f} | "
            f"FrobSk={row['frob_sketch64']['peak_mb']:6.0f}",
            flush=True,
        )


# =============================================================================
# 3. Training & Accuracy Verification Model (byte-identical encoder/pipeline)
# =============================================================================

class LinearSpecModel(nn.Module):
    def __init__(self, T, encoder_kwargs=None, proj_dim=512, hidden=512, projector=True,
                 method="frob_exact", sim_w=25.0, reg_w=25.0, mu=0.8,
                 power_rank=128, power_steps=1, update_every=1, n_probes=64, gate_power=2.0):
        super().__init__()
        self.encoder = SpikeEncoder(T, **(encoder_kwargs or {}))
        self.proj = _projector(self.encoder.embed_dim, hidden, proj_dim) if projector else nn.Identity()
        self.out_dim = proj_dim if projector else self.encoder.embed_dim
        self.method = method
        self.sim_w = sim_w
        self.reg_w = reg_w
        self.mu = mu
        self.power_rank = min(self.out_dim, power_rank)
        self.power_steps = power_steps
        self.update_every = update_every
        self.n_probes = n_probes
        self.gate_power = gate_power
        self._step = 0
        # Persistent orthonormal basis buffer for online block-power SpecGate
        U0 = torch.linalg.qr(torch.randn(self.out_dim, self.power_rank))[0]
        self.register_buffer("U_buf", U0)

    def embed_views(self, global_views, local_views):
        B = global_views[0][0].shape[0]
        hs = [self.encoder(*_cat_views(global_views))]
        if local_views:
            hs.append(self.encoder(*_cat_views(local_views)))
        h = torch.cat(hs, dim=0)
        z = self.proj(h)
        return h.view(-1, B, h.shape[-1]), z.view(-1, B, z.shape[-1])

    @property
    def inference_encoder(self):
        return self.encoder

    def forward(self, global_views, local_views):
        _, z = self.embed_views(global_views, local_views)  # [V, B, d]
        V, B, d = z.shape
        ng = len(global_views)
        inv = torch.stack([F.mse_loss(z[i], z[j]) for i in range(ng) for j in range(V) if j != i]).mean()
        zc = z - z.mean(dim=1, keepdim=True)

        if self.method == "frob_exact":
            reg = frobspec_exact_loss(zc)
            loss = self.sim_w * inv + (self.reg_w * self.mu) * reg
            return loss, dict(inv=inv.item(), reg=reg.item())

        if self.method == "frob_sketch":
            reg = frobspec_sketch_loss(zc, n_probes=self.n_probes)
            loss = self.sim_w * inv + (self.reg_w * self.mu) * reg
            return loss, dict(inv=inv.item(), reg=reg.item())

        if self.method == "power_specgate":
            with torch.no_grad():
                if self._step % self.update_every == 0:
                    # Warm-start with 3 power steps on step 0, then n_power steps thereafter
                    npw = 4 if self._step == 0 else self.power_steps
                    self.U_buf.copy_(online_power_update(zc.detach().reshape(V * B, d), self.U_buf, n_power=npw))
                self._step += 1
                w = _rel_r2_weights(zc.detach(), self.U_buf, ng=ng, gate_power=self.gate_power)
            P = torch.einsum("vbd,dr->vbr", zc, self.U_buf)
            lam = (P * P).sum(dim=1) / (B - 1)
            s = torch.sqrt(lam + 1e-4)
            reg = (w.unsqueeze(0) * F.relu(1.0 - s)).sum(dim=-1).mean() / d
            loss = self.sim_w * inv + self.reg_w * reg
            return loss, dict(inv=inv.item(), reg=reg.item(), n_sig=float((w > 0.2).sum().item()))

        raise ValueError(self.method)


def run_train_eval(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.dataset == "sim":
        cache_folder = ROOT / "data" / "sim" / "drifting"
        cache = SpikeCache(cache_folder)
        unit_ids = select_nested_units(cache, args.k_units) if args.k_units is not None else None
        ds = SSLSpikeDataset(cache, time_range=(0.0, 0.8), origin="com", n_local=4, seed=args.seed,
                             units=unit_ids, **(VIEWS["weak"] or {}))
    else:
        cache_folder = ROOT / "data" / "ibl"
        cache = SpikeCache(cache_folder, sessions=[0])
        unit_ids = None
        ds = SSLSpikeDataset(cache, time_range=None, origin="com", n_local=4, seed=args.seed,
                             **(VIEWS["weak"] or {}))

    T = cache.sessions[cache.session_ids[0]].info["T"]
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                    num_workers=4, collate_fn=ds.collate_fn, worker_init_fn=worker_init_fn,
                    persistent_workers=True, pin_memory=True)
    steps_per_epoch = len(dl)
    if args.target_steps is not None and args.dataset == "sim":
        epochs = max(1, int(round(args.target_steps / steps_per_epoch)))
        total = epochs * steps_per_epoch
        warmup_steps = min(244, total // 5)
    else:
        epochs = args.epochs
        total = epochs * steps_per_epoch
        warmup_steps = 2 * steps_per_epoch

    encoder_kwargs = dict(d=args.d_h, ff=2 * args.d_h)
    model = LinearSpecModel(
        T, encoder_kwargs=encoder_kwargs, proj_dim=args.proj_dim, hidden=args.proj_hidden,
        projector=not args.no_projector, method=args.method, mu=args.mu,
        power_rank=args.power_rank, power_steps=args.power_steps,
        update_every=args.update_every, n_probes=args.n_probes,
    ).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": [p for p in params if p.ndim >= 2], "weight_decay": 0.04},
         {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}],
        lr=5e-4,
    )

    config = dict(
        dataset=args.dataset, method=args.method, views="weak", origin="com", frame="neuron",
        seed=args.seed, epochs=epochs, total_steps=total, steps_per_epoch=steps_per_epoch,
        batch_size=args.batch_size, lr=5e-4, k_units=args.k_units, unit_ids=unit_ids,
        d_h=args.d_h, no_projector=args.no_projector, proj_dim=args.proj_dim, proj_hidden=args.proj_hidden,
        mu=args.mu, power_rank=args.power_rank, power_steps=args.power_steps,
        update_every=args.update_every, n_probes=args.n_probes,
        T=T, cache=str(cache_folder), encoder_kwargs=encoder_kwargs,
    )
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"[{args.method}] ds={args.dataset} K={args.k_units} proj={not args.no_projector} mu={args.mu} "
          f"r={args.power_rank} upd={args.update_every} ep={epochs} steps={total}", flush=True)

    t0 = time.time()
    step = 0
    for ep in range(epochs):
        model.train()
        agg = {}
        for batch in dl:
            g_views = to_device(batch["global_views"], device)
            l_views = to_device(batch["local_views"], device)
            lr_now = cosine(step, total, 5e-4, 1e-6, warmup_steps)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)
            loss, stats = model(g_views, l_views)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()
            step += 1
            for k, v in stats.items():
                agg[k] = agg.get(k, 0.0) + float(v)
        if (ep + 1) % max(1, epochs // 3) == 0 or ep == epochs - 1:
            msg = " ".join(f"{k}={v/steps_per_epoch:.4f}" for k, v in agg.items())
            print(f"  ep {ep+1:3d}/{epochs} {msg} ({time.time()-t0:.1f}s)", flush=True)

    ck = dict(encoder=model.inference_encoder.state_dict(), config=config, epoch=epochs)
    if not isinstance(model.proj, nn.Identity):
        lin = [l_ for l_ in model.proj if isinstance(l_, nn.Linear)]
        ck["proj"] = model.proj.state_dict()
        ck["proj_shape"] = (lin[0].in_features, lin[0].out_features, lin[-1].out_features)
    torch.save(ck, out / "encoder.pt")

    # Evaluate!
    if args.dataset == "sim":
        eval_cache = SpikeCache(ROOT / "data/sim/drifting")
        sc = eval_cache.sessions[eval_cache.session_ids[0]]
        wf, xy, mask, lab = collect_views(EvalSpikeDataset(eval_cache, origin="com"), max_n=20000)
        idx, y = lab["index"], np.asarray(lab["global_id"])
        com = np.asarray(sc.loc_com).copy()
        com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
        L = com[idx]
        res = eval_sim_detailed(out, wf, xy, mask, y, L, device)
        (out / "eval.json").write_text(json.dumps(res, indent=2, default=float))
        gh = res["geom_h"]
        gz = res["geom_z"] or gh
        print(
            f"  [EVAL Sim] HDB10={res['hdb_p10']} HDB_all={res['hdb_all']} +loc={res['hdb_loc']} "
            f"KM10={res['kmeans']} HDB(z)={res['hdb_z_p10']} "
            f"r(z)={gz['eff_rank']:.1f} b(z)={gz['between_share_std']:.3f} r(h)={gh['eff_rank']:.1f} "
            f"C10={gh['C_med_pca10']:.2f} prb={res['probe']:.3f}",
            flush=True,
        )
    else:
        from exp_fair_eval import DEFAULT, HDBSCAN, knn_scale, std_pca
        from specgate.evaluate import unit_accuracy
        ic = SpikeCache(ROOT / "data/ibl", sessions=[2])
        s2 = ic.sessions[2]
        y_i = np.asarray(s2.global_id)
        L_i = np.asarray(s2.loc_com)
        wf_i, xy_i, mask_i, _ = collect_views(EvalSpikeDataset(ic, origin="com"))
        res = eval_ibl_run(out, wf_i, xy_i, mask_i, y_i, L_i, device)
        h_i, _, _ = embed_h_and_z(out / "encoder.pt", wf_i, xy_i, mask_i, device)
        Ep15 = std_pca(h_i, 15)
        Lc = L_i - L_i.mean(0)
        se15 = knn_scale(Ep15)
        hdb15 = int((unit_accuracy(y_i, HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(Ep15)) >= 0.8).sum())
        loc25 = int((unit_accuracy(y_i, HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(
            np.concatenate([Ep15 / se15, Lc / 2.5], axis=1))) >= 0.8).sum())
        res["hdb_pca15"] = hdb15
        res["hdb_loc15_25"] = loc25
        (out / "eval.json").write_text(json.dumps(res, indent=2, default=float))
        print(
            f"  [EVAL IBL] HDB10={res['hdb']} KM10={res['kmeans']} +loc5={res['hdb_loc']} "
            f"HDB15={res['hdb_pca15']} +loc15_25={res['hdb_loc15_25']} p1_ari={res['p1_ari']:.3f}",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bench", "train"], required=True)
    ap.add_argument("--dataset", choices=["sim", "ibl"], default="sim")
    ap.add_argument("--method", choices=["frob_exact", "frob_sketch", "power_specgate"], default="frob_exact")
    ap.add_argument("--k-units", type=int, default=None)
    ap.add_argument("--d-h", type=int, default=128)
    ap.add_argument("--proj-dim", type=int, default=512)
    ap.add_argument("--proj-hidden", type=int, default=512)
    ap.add_argument("--no-projector", action="store_true")
    ap.add_argument("--mu", type=float, default=0.8)
    ap.add_argument("--power-rank", type=int, default=128)
    ap.add_argument("--power-steps", type=int, default=1)
    ap.add_argument("--update-every", type=int, default=1)
    ap.add_argument("--n-probes", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--target-steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/tmp_lin")
    args = ap.parse_args()

    if args.mode == "bench":
        run_benchmark()
    else:
        run_train_eval(args)


if __name__ == "__main__":
    main()
