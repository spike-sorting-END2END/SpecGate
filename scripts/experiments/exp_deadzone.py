"""
Causal counterfactual test of Dimension Filling (Lemma 1): dead-zone / truncated anti-collapse regularisers
that bound only the intrinsic signal subspace (top m directions / effective rank >= r_min / coding rate >= R_min)
and leave tail eigenvalues unconstrained (zero gradient on redundant directions).

Three designs (all drop-in replacements for VICReg's var+cov / TCR's -R on the exact same SpikeEncoder & views):
  topm  : Top-m Spectral Hinge (Design 3): mean_{j<=m} relu(gamma - sqrt(lambda_(j) + eps)) + VICReg MSE inv
  reff  : Hinged Effective Rank (Design 1): relu(r_min - r_eff(Sigma_Z))^2 on L2-normalised z + cosine inv
  htcr  : Hinged Total Coding Rate (Design 2): relu(R_min - R(Z, eps)) / d on L2-normalised z + cosine inv

Supports:
  --pk 8         : PK-sampling stress test (P=8 units x 32 spikes/batch; standard VICReg gets 0.0 units!)
  --no-projector : Apply loss directly on h (128-d; standard VICReg on h loses ~half of units: 43.4 -> 27.7!)
  --views default|weak

Usage (GPU 7 only):
  python \
      scripts/exp_deadzone.py train --method topm --m 6 --pk 8 --seed 0 --out runs/dz_topm_m6_P8_s0
"""
from __future__ import annotations

import argparse
import json
import math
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

from exp_coding_rate import VIEWS, coding_rate_torch, eval_sim_run  # noqa: E402
from exp_loc_features import estimate_drift  # noqa: E402
from specgate.evaluate import collect_views  # noqa: E402
from specgate.models import SIGReg, SpikeEncoder, _cat_views, _projector, effective_rank  # noqa: E402
from specgate.data import EvalSpikeDataset, SpikeCache, SSLSpikeDataset, worker_init_fn  # noqa: E402
from specgate.train import PKBatchSampler, cosine, to_device  # noqa: E402


def _cov_eigvals(z_view: torch.Tensor) -> torch.Tensor:
    """Ascending non-negative eigenvalues of sample covariance of z_view [B, d], computed via the
    smaller of B x B or d x d symmetric matrix in float64 with tiny degeneracy-breaking jitter."""
    B, d = z_view.shape
    zc = (z_view - z_view.mean(0, keepdim=True)).double()
    if B <= d:
        G = (zc @ zc.t()) / (B - 1)
        jitter = torch.arange(1, B + 1, device=G.device, dtype=torch.float64) * 1e-8
        ev = torch.linalg.eigvalsh(G + torch.diag(jitter))
    else:
        C = (zc.t() @ zc) / (B - 1)
        jitter = torch.arange(1, d + 1, device=C.device, dtype=torch.float64) * 1e-8
        ev = torch.linalg.eigvalsh(C + torch.diag(jitter))
    return ev.clamp(min=0.0).float()


def get_decayed_lam(step, total_steps, lam_0, warmup_frac=0.3, min_ratio=0.1):
    warmup_steps = int(total_steps * warmup_frac)
    if step < warmup_steps:
        return lam_0
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    scale = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return lam_0 * scale


class DeadZoneSSL(nn.Module):
    def __init__(self, T, method="topm", encoder_kwargs=None, proj_dim=512, hidden=512,
                 projector=True, m=6, gamma=1.0, sim_w=25.0, reg_w=25.0, cov_w=1.0,
                 r_min=6.0, eps=0.5, htcr_rmin=None, queue_size=4096, queue_scale=True,
                 var_only_scale=False, ema_alpha=0.9, n_views=6):
        super().__init__()
        self.encoder = SpikeEncoder(T, **(encoder_kwargs or {}))
        self.proj = _projector(self.encoder.embed_dim, hidden, proj_dim) if projector else nn.Identity()
        self.method = method
        self.m = m
        self.gamma = gamma
        self.sim_w = sim_w
        self.reg_w = reg_w
        self.cov_w = cov_w
        self.r_min = r_min
        self.eps = eps
        self.queue_size = queue_size
        self.queue_scale = queue_scale
        self.var_only_scale = var_only_scale
        self.ema_alpha = ema_alpha
        d_eff = proj_dim if projector else self.encoder.embed_dim
        self.d_eff = d_eff
        if method == "qvicreg":
            self.register_buffer("queue", torch.zeros(n_views, queue_size, d_eff))
            self.register_buffer("q_ptr", torch.zeros(1, dtype=torch.long))
            self.register_buffer("q_len", torch.zeros(1, dtype=torch.long))
        if method == "emavicreg":
            self.register_buffer("ema_mu", torch.zeros(n_views, d_eff))
            self.register_buffer("ema_m2", torch.zeros(n_views, d_eff, d_eff))
            self.register_buffer("ema_init", torch.zeros(1, dtype=torch.bool))
        if method == "lejepa":
            self.sigreg = SIGReg(num_slices=256)
        if htcr_rmin is not None:
            self.htcr_rmin = htcr_rmin
        else:
            # Exact coding rate of m equal orthogonal unit-norm directions: (m/2) * log(1 + d/(m*eps^2))
            self.htcr_rmin = 0.5 * m * math.log(1.0 + d_eff / (m * eps * eps))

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

    def forward(self, global_views, local_views, ac_scale=1.0):
        _, z = self.embed_views(global_views, local_views)
        V, B, d = z.shape
        ng = len(global_views)

        if self.method == "topm":
            # Exact VICReg MSE invariance + Top-m spectral hinge (tail eigenvalues unconstrained!)
            inv = torch.stack([F.mse_loss(z[i], z[j]) for i in range(ng) for j in range(V) if j != i]).mean()
            regs, top_stds, tail_stds = [], [], []
            for v in range(V):
                ev = _cov_eigvals(z[v])                     # ascending
                top_m = ev[-self.m:]
                s_top = torch.sqrt(top_m + 1e-4)
                regs.append(F.relu(self.gamma - s_top).mean())
                top_stds.append(s_top.mean().detach())
                tail_stds.append(torch.sqrt(ev[:-self.m] + 1e-8).mean().detach())
            reg = torch.stack(regs).mean()
            loss = self.sim_w * inv + self.reg_w * reg
            return loss, dict(
                inv=inv.item(), reg=reg.item(),
                top_std=torch.stack(top_stds).mean().item(),
                tail_std=torch.stack(tail_stds).mean().item(),
            )

        elif self.method == "reff":
            # L2-normalised z (fixes global scale) + cosine invariance + hinged effective rank
            zn = F.normalize(z, dim=-1)
            inv = torch.stack([(1.0 - (zn[i] * zn[j]).sum(-1)).mean()
                               for i in range(ng) for j in range(V) if j != i]).mean()
            regs, reffs = [], []
            for v in range(V):
                ev = _cov_eigvals(zn[v]).clamp(min=1e-7)
                p = ev / ev.sum()
                r_eff = torch.exp(-(p * torch.log(p)).sum())
                regs.append(F.relu(self.r_min - r_eff).pow(2))
                reffs.append(r_eff.detach())
            reg = torch.stack(regs).mean()
            loss = self.sim_w * inv + self.reg_w * reg
            return loss, dict(inv=inv.item(), reg=reg.item(), z_reff=torch.stack(reffs).mean().item())

        elif self.method == "htcr":
            # L2-normalised z + cosine invariance + hinged Total Coding Rate relu(R_min - R) / d
            zn = F.normalize(z, dim=-1)
            inv = torch.stack([(1.0 - (zn[i] * zn[j]).sum(-1)).mean()
                               for i in range(ng) for j in range(V) if j != i]).mean()
            regs, Rs = [], []
            for v in range(V):
                R = coding_rate_torch(zn[v], self.eps)
                regs.append(F.relu(self.htcr_rmin - R) / d)
                Rs.append(R.detach())
            reg = torch.stack(regs).mean()
            loss = self.sim_w * inv + self.reg_w * reg
            return loss, dict(inv=inv.item(), reg=reg.item(), R=torch.stack(Rs).mean().item(),
                              R_min=self.htcr_rmin)
        elif self.method == "qvicreg":
            # Exact VICReg MSE invariance on current batch + VICReg var/cov over [z_curr, queue.detach()]
            inv = torch.stack([F.mse_loss(z[i], z[j]) for i in range(ng) for j in range(V) if j != i]).mean()
            qlen = int(self.q_len.item())
            if qlen > 0:
                z_all = torch.cat([z, self.queue[:, :qlen].detach()], dim=1)   # [V, B + qlen, d]
            else:
                z_all = z
            N = z_all.shape[1]
            x = z_all - z_all.mean(1, keepdim=True)
            std = torch.sqrt(x.var(1) + 1e-4)                                  # [V, d]
            var_loss = F.relu(1.0 - std).mean()
            cov = torch.einsum("vni,vnj->vij", x, x) / (N - 1)                 # [V, d, d]
            off = cov - torch.diag_embed(torch.diagonal(cov, dim1=1, dim2=2))
            cov_loss = off.square().sum((1, 2)).mean() / d
            # Unbiased var scaling (linear hinge never oscillates), damped cov scaling
            vscale = (N / B) if (self.queue_scale or self.var_only_scale) else 1.0
            cscale = (N / B) if (self.queue_scale and not self.var_only_scale) else 1.0
            loss = self.sim_w * inv + ac_scale * (vscale * self.reg_w * var_loss + cscale * self.cov_w * cov_loss)
            # Update FIFO queue (detached)
            with torch.no_grad():
                ptr = int(self.q_ptr.item())
                end = ptr + B
                if end <= self.queue_size:
                    self.queue[:, ptr:end] = z.detach()
                else:
                    first = self.queue_size - ptr
                    self.queue[:, ptr:] = z[:, :first].detach()
                    self.queue[:, :B - first] = z[:, first:].detach()
                self.q_ptr.fill_(end % self.queue_size)
                self.q_len.fill_(min(self.queue_size, qlen + B))
            return loss, dict(inv=inv.item(), var=var_loss.item(), cov=cov_loss.item(),
                              mean_std=std.mean().item(), qlen=float(N))

        elif self.method == "emavicreg":
            # Exact cross-batch covariance via EMA of first moment mu and second moment E[z z^T]
            inv = torch.stack([F.mse_loss(z[i], z[j]) for i in range(ng) for j in range(V) if j != i]).mean()
            mu_b = z.mean(1)                                                    # [V, d]
            m2_b = torch.einsum("vbi,vbj->vij", z, z) / B                       # [V, d, d]
            if not bool(self.ema_init.item()):
                mu_mix, m2_mix = mu_b, m2_b
                vscale = 1.0
            else:
                a = self.ema_alpha
                mu_mix = (1.0 - a) * mu_b + a * self.ema_mu.detach()
                m2_mix = (1.0 - a) * m2_b + a * self.ema_m2.detach()
                vscale = 1.0 / (1.0 - a)
            cov = m2_mix - torch.einsum("vi,vj->vij", mu_mix, mu_mix)
            diag_var = torch.diagonal(cov, dim1=1, dim2=2).clamp(min=0.0)
            std = torch.sqrt(diag_var + 1e-4)
            var_loss = F.relu(1.0 - std).mean()
            off = cov - torch.diag_embed(torch.diagonal(cov, dim1=1, dim2=2))
            cov_loss = off.square().sum((1, 2)).mean() / d
            loss = self.sim_w * inv + ac_scale * (vscale * self.reg_w * var_loss + self.cov_w * cov_loss)
            with torch.no_grad():
                if not bool(self.ema_init.item()):
                    self.ema_mu.copy_(mu_b.detach())
                    self.ema_m2.copy_(m2_b.detach())
                    self.ema_init.fill_(True)
                else:
                    a = self.ema_alpha
                    self.ema_mu.mul_(a).add_(mu_b.detach(), alpha=1.0 - a)
                    self.ema_m2.mul_(a).add_(m2_b.detach(), alpha=1.0 - a)
            return loss, dict(inv=inv.item(), var=var_loss.item(), cov=cov_loss.item(),
                              mean_std=std.mean().item())

        elif self.method == "vicreg":
            inv = torch.stack([F.mse_loss(z[i], z[j]) for i in range(ng) for j in range(V) if j != i]).mean()
            x = z - z.mean(1, keepdim=True)
            std = torch.sqrt(x.var(1) + 1e-4)
            var_loss = F.relu(1.0 - std).mean()
            cov = torch.einsum("vbi,vbj->vij", x, x) / (B - 1)
            off = cov - torch.diag_embed(torch.diagonal(cov, dim1=1, dim2=2))
            cov_loss = off.square().sum((1, 2)).mean() / d
            loss = self.sim_w * inv + ac_scale * (self.reg_w * var_loss + self.cov_w * cov_loss)
            return loss, dict(inv=inv.item(), var=var_loss.item(), cov=cov_loss.item(),
                              mean_std=std.mean().item(), ac_scale=float(ac_scale))

        elif self.method == "lejepa":
            center = z[:ng].mean(0)
            inv = (center - z).square().mean()
            sig = self.sigreg(z)
            lam_t = self.reg_w * ac_scale
            loss = (1.0 - lam_t) * inv + lam_t * sig
            return loss, dict(inv=inv.item(), sigreg=sig.item(), lam_t=float(lam_t))
        else:
            raise ValueError(self.method)


def run_train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "encoder.pt").exists() and not args.retrain:
        print(f"{out} already exists; skipping")
        return

    cache = SpikeCache(ROOT / "data" / "sim" / "drifting")
    ds = SSLSpikeDataset(cache, time_range=(0.0, 0.8), origin="com", n_local=4, seed=args.seed,
                         **(VIEWS[args.views] or {}))
    T = cache.sessions[cache.session_ids[0]].info["T"]
    loader_kw = dict(num_workers=args.workers, collate_fn=ds.collate_fn,
                     worker_init_fn=worker_init_fn if args.workers > 0 else None,
                     persistent_workers=args.workers > 0, pin_memory=(device == "cuda"))
    if args.pk is not None:
        P = args.pk
        Kpk = args.batch_size // P
        assert P * Kpk == args.batch_size
        units = np.array([cache.sessions[int(s)].global_id[int(i)] for s, i in ds.index])
        dl = DataLoader(ds, batch_sampler=PKBatchSampler(units, P, Kpk, len(ds) // args.batch_size, args.seed),
                        **loader_kw)
    else:
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kw)

    model = DeadZoneSSL(
        T, method=args.method, proj_dim=args.proj_dim, hidden=512,
        projector=not args.no_projector, m=args.m, gamma=args.gamma,
        sim_w=args.sim_w, reg_w=args.reg_w, cov_w=args.cov_w, r_min=args.r_min, eps=args.eps,
        htcr_rmin=args.htcr_rmin, queue_size=args.queue_size, queue_scale=not args.no_queue_scale,
        var_only_scale=args.var_only_scale, ema_alpha=args.ema_alpha,
    ).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.04},
                             {"params": no_decay, "weight_decay": 0.0}], lr=5e-4)

    steps_per_epoch = len(dl)
    total = args.epochs * steps_per_epoch
    warmup_steps = 2 * steps_per_epoch

    config = dict(
        method=args.method, views=args.views, origin="com", frame="neuron", seed=args.seed,
        epochs=args.epochs, batch_size=args.batch_size, lr=5e-4, pk=args.pk,
        no_projector=args.no_projector, proj_dim=args.proj_dim, m=args.m, gamma=args.gamma,
        sim_w=args.sim_w, reg_w=args.reg_w, r_min=args.r_min, eps=args.eps,
        htcr_rmin=model.htcr_rmin, T=T, cache=str(ROOT / "data" / "sim" / "drifting"),
        encoder_kwargs={}, n_train_spikes=len(ds), view_kwargs=VIEWS[args.views] or {},
    )
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"[dz-{args.method}] views={args.views} pk={args.pk} noproj={args.no_projector} "
          f"m={args.m} r_min={args.r_min} sim_w={args.sim_w} reg_w={args.reg_w} seed={args.seed}", flush=True)

    history, step = [], 0
    for ep in range(args.epochs):
        model.train()
        t0, agg = time.time(), {}
        for batch in dl:
            g = to_device(batch["global_views"], device)
            l = to_device(batch["local_views"], device)
            cur_lr = cosine(step, total, 5e-4, 1e-6, warmup_steps)
            for grp in opt.param_groups:
                grp["lr"] = cur_lr
            ac_scale = get_decayed_lam(step, total, 1.0, args.decay_warmup, args.decay_min_ratio) if args.decay_ac else 1.0
            loss, stats = model(g, l, ac_scale=ac_scale)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()
            step += 1
            stats["loss"] = loss.item()
            for k, v in stats.items():
                agg[k] = agg.get(k, 0.0) + float(v)
        rec = {k: v / steps_per_epoch for k, v in agg.items()}
        enc = model.inference_encoder
        enc.eval()
        rec["eff_rank"] = effective_rank(enc(*g[0]))
        enc.train()
        rec.update(epoch=ep + 1, lr=cur_lr, seconds=time.time() - t0)
        if (ep + 1) in (1, 5, 10, 15, 20, 25, args.epochs):
            msg = "  ".join(f"{k} {v:.3f}" for k, v in rec.items() if k != "epoch")
            print(f"epoch {ep + 1:3d}  {msg}", flush=True)
        history.append(rec)

    ck = dict(encoder=model.inference_encoder.state_dict(), config=config, epoch=args.epochs)
    if not isinstance(model.proj, nn.Identity):
        lin = [l_ for l_ in model.proj if isinstance(l_, nn.Linear)]
        ck["proj"] = model.proj.state_dict()
        ck["proj_shape"] = (lin[0].in_features, lin[0].out_features, lin[-1].out_features)
    torch.save(ck, out / "encoder.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2, default=float))
    print(f"Saved {out / 'encoder.pt'}", flush=True)


def run_eval(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cache = SpikeCache(ROOT / "data" / "sim" / "drifting")
    sc = cache.sessions[cache.session_ids[0]]
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    idx, y = lab["index"], lab["global_id"]
    com = np.asarray(sc.loc_com).copy()
    com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
    L = com[idx]
    rng = np.random.default_rng(0)
    rand_mask = np.zeros(len(y), bool)
    for u in np.unique(y):
        i = np.flatnonzero(y == u)
        rand_mask[rng.permutation(i)[: len(i) // 2]] = True
    for p in args.runs:
        rp = Path(p)
        if not (rp / "encoder.pt").exists():
            continue
        r = eval_sim_run(rp, wf, xy, mask, y, L, rand_mask, device)
        print(f"[SIM] {r['name']:36s} probe={r['probe']:.3f} GMM={r['gmm']:3d} KM={r['kmeans']:3d} "
              f"HDB={r['hdb']:3d} +loc={r['hdb_loc']:3d} "
              f"dR(h,.5)={r['rates']['h_centered_l2']['eps0.5']['dR']:6.2f} "
              f"Cmed={r['rates']['C_med']:5.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--method", choices=["topm", "reff", "htcr", "qvicreg", "emavicreg", "vicreg", "lejepa"], required=True)
    tr.add_argument("--views", choices=["default", "weak"], default="default")
    tr.add_argument("--pk", type=int, default=None)
    tr.add_argument("--no-projector", action="store_true")
    tr.add_argument("--proj-dim", type=int, default=512)
    tr.add_argument("--m", type=int, default=6)
    tr.add_argument("--gamma", type=float, default=1.0)
    tr.add_argument("--sim-w", type=float, default=25.0)
    tr.add_argument("--reg-w", type=float, default=25.0)
    tr.add_argument("--cov-w", type=float, default=1.0)
    tr.add_argument("--queue-size", type=int, default=4096)
    tr.add_argument("--no-queue-scale", action="store_true")
    tr.add_argument("--var-only-scale", action="store_true")
    tr.add_argument("--ema-alpha", type=float, default=0.9)
    tr.add_argument("--decay-ac", action="store_true")
    tr.add_argument("--decay-warmup", type=float, default=0.3)
    tr.add_argument("--decay-min-ratio", type=float, default=0.1)
    tr.add_argument("--r-min", type=float, default=6.0)
    tr.add_argument("--eps", type=float, default=0.5)
    tr.add_argument("--htcr-rmin", type=float, default=None)
    tr.add_argument("--epochs", type=int, default=30)
    tr.add_argument("--batch-size", type=int, default=256)
    tr.add_argument("--workers", type=int, default=4)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--device", default=None)
    tr.add_argument("--out", required=True)
    tr.add_argument("--retrain", action="store_true")

    ev = sub.add_parser("eval")
    ev.add_argument("--device", default=None)
    ev.add_argument("runs", nargs="+")

    args = ap.parse_args()
    if args.cmd == "train":
        run_train(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
