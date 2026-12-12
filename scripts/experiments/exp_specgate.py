"""
Path B: Anisotropic Cross-View Signal-Subspace Anti-Collapse (SpecGate-VICReg).

Key principle:
  Single-view covariance Sigma_11 = Sigma_between + Sigma_within cannot separate
  signal axes from dimension-filling noise axes when K is unknown.
  In the eigenbasis U of Sigma_11 (detached, exact eigenvalue gradient by envelope theorem),
  the cross-view correlation rho_j between independent local views (l_a, l_b) estimates
  the signal-to-total variance ratio along mode u_j WITHOUT knowing K.

  Mode-by-mode decoupled objective (exact 1:1 per-mode match with F.mse_loss):
    L = sim_w * L_inv + reg_w * (1/d) * sum_{j=1}^r w_j * ReLU(gamma - sqrt(lam_j + eps))
  where:
    w_j = (1 - alpha(t)) * 1.0 + alpha(t) * clip(rho_j, 0, 1)^p  (detached!)
    - Signal modes (rho_j ~ 1): w_j ~ 1 -> full anti-collapse & automatic orthogonalisation.
    - Noise modes  (rho_j << 1): w_j -> 0 -> zero anti-collapse, compressed freely by L_inv!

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
    compute_geometry_metrics,
    embed_h_and_z,
    eval_sim_detailed,
    select_nested_units,
)
from specgate.models import SpikeEncoder, _cat_views, _projector, effective_rank  # noqa: E402
from specgate.data import EvalSpikeDataset, SpikeCache, SSLSpikeDataset, worker_init_fn  # noqa: E402
from specgate.train import cosine, to_device  # noqa: E402


class SpecGateVICReg(nn.Module):
    def __init__(self, T, encoder_kwargs=None, proj_dim=512, hidden=512, projector=True,
                 no_final_ln=False, sim_w=25.0, reg_w=25.0, cov_w=1.0, gamma=1.0, gate_power=8.0,
                 gate_pairs="ll", rel_norm=False, var_hinge=False, coord_nosqrt=False, mu=1.0):
        super().__init__()
        self.encoder = SpikeEncoder(T, **(encoder_kwargs or {}))
        if no_final_ln:
            self.encoder.norm = nn.Identity()
        self.proj = _projector(self.encoder.embed_dim, hidden, proj_dim) if projector else nn.Identity()
        self.sim_w = sim_w
        self.reg_w = reg_w
        self.cov_w = cov_w
        self.gamma = gamma
        self.gate_power = gate_power
        self.gate_pairs = gate_pairs
        self.rel_norm = rel_norm
        self.var_hinge = var_hinge
        self.coord_nosqrt = coord_nosqrt
        self.mu = mu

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

    def forward(self, global_views, local_views, gate_alpha: float = 1.0):
        _, z = self.embed_views(global_views, local_views)  # [V, B, d]
        V, B, d = z.shape
        ng = len(global_views)

        # 1. Exact VICReg MSE invariance (global vs all other views)
        inv = torch.stack([F.mse_loss(z[i], z[j]) for i in range(ng) for j in range(V) if j != i]).mean()

        if self.coord_nosqrt:
            # Ablation: coordinate-space VICReg with ONLY sqrt removed from the variance hinge
            zc = z - z.mean(dim=1, keepdim=True)
            v_coord = zc.var(dim=1)  # unbiased, [V, d]
            var_loss = F.relu(self.gamma - v_coord).mean()
            cov = torch.einsum("vbi,vbj->vij", zc, zc) / (B - 1)
            off = cov - torch.diag_embed(torch.diagonal(cov, dim1=1, dim2=2))
            cov_loss = off.square().sum((1, 2)).mean() / d
            loss = self.sim_w * inv + (self.reg_w * self.mu) * var_loss + self.cov_w * cov_loss
            with torch.no_grad():
                vm = v_coord.mean(0)
                return loss, dict(
                    inv=inv.item(), var=var_loss.item(), cov=cov_loss.item(),
                    mean_var=float(vm.mean().item()),
                    n_act=float((vm > 0.1).sum().item()),
                    n_full=float((vm > 0.8).sum().item()),
                )

        # 2. Detached eigenbasis U of pooled sample covariance Sigma_11 (envelope theorem -> exact eig grad)
        zc = z - z.mean(dim=1, keepdim=True)                # [V, B, d]
        r = min(d, B - 2)
        with torch.no_grad():
            zflat = zc.reshape(V * B, d).double()
            S11 = (zflat.t() @ zflat) / (V * (B - 1))
            # Tiny jitter breaks exact zero-eigenvalue degeneracy cleanly
            S11.diagonal().add_(1e-8)
            _, U_all = torch.linalg.eigh(S11)               # ascending
            U = U_all[:, -r:].float()                       # [d, r], top-r eigenvectors

            # Cross-view signal consistency rho_j along each eigenmode u_j (detached!)
            P_det = torch.einsum("vbd,dr->vbr", zc.detach(), U)  # [V, B, r]
            p_var = (P_det * P_det).mean(dim=1).clamp_min(1e-8)  # [V, r]
            rhos = []
            if self.gate_pairs == "ll" and (V - ng) >= 2:
                for a in range(ng, V):
                    for b in range(a + 1, V):
                        cov_ab = (P_det[a] * P_det[b]).mean(dim=0)
                        rhos.append(cov_ab / torch.sqrt(p_var[a] * p_var[b]))
            else:
                for i in range(ng):
                    for j in range(ng, V):
                        cov_ij = (P_det[i] * P_det[j]).mean(dim=0)
                        rhos.append(cov_ij / torch.sqrt(p_var[i] * p_var[j]))
            rho = torch.stack(rhos, dim=0).mean(dim=0)      # [r]
            rho_pos = rho.clamp(0.0, 1.0)
            if self.rel_norm:
                rho_eff = rho_pos / rho_pos.max().clamp_min(1e-4)
            else:
                rho_eff = rho_pos
            w_sig = rho_eff.pow(self.gate_power)
            w = (1.0 - gate_alpha) * torch.ones_like(w_sig) + gate_alpha * w_sig

        # 3. Spectral anti-collapse: either pure zero-gate variance hinge ReLU(1 - lam) or gated std hinge
        P = torch.einsum("vbd,dr->vbr", zc, U)              # [V, B, r] WITH grad!
        lam = (P * P).sum(dim=1) / (B - 1)                  # [V, r]
        if self.var_hinge:
            # Pure zero-gate, zero-warmup, zero-sqrt spectral variance hinge: exact phase switch at rho* = 1 - mu/2
            spec_var = F.relu(self.gamma - lam).sum(dim=-1).mean() / d
            loss = self.sim_w * inv + (self.reg_w * self.mu) * spec_var
            with torch.no_grad():
                lm = lam.mean(0)
                n_act = float((lm > 0.1).sum().item())
                n_full = float((lm > 0.8).sum().item())
                return loss, dict(
                    inv=inv.item(), spec_var=spec_var.item(),
                    n_act=n_act, n_full=n_full,
                    rho_top10=float(rho[-10:].mean().item()),
                    lam_top10=float(lm[-10:].mean().item()),
                    lam_tail=float(lm[:max(1, r // 2)].mean().item()),
                )

        s = torch.sqrt(lam + 1e-4)                          # [V, r]
        spec_var = (w.unsqueeze(0) * F.relu(self.gamma - s)).sum(dim=-1).mean() / d

        loss = self.sim_w * inv + self.reg_w * spec_var
        with torch.no_grad():
            n_sig = float((w_sig > 0.2).sum().item())
            n_hi = float((w_sig > 0.5).sum().item())
            mean_rho_top10 = float(rho[-10:].mean().item())
            mean_s_sig = float((s.mean(0) * w_sig).sum().item() / max(w_sig.sum().item(), 1e-6))
            mean_s_noise = float((s.mean(0) * (1.0 - w_sig)).sum().item() / max((1.0 - w_sig).sum().item(), 1e-6))
        return loss, dict(
            inv=inv.item(), spec_var=spec_var.item(),
            n_sig=n_sig, n_hi=n_hi, rho_top10=mean_rho_top10,
            s_sig=mean_s_sig, s_noise=mean_s_noise, alpha=float(gate_alpha),
        )


def run_train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "encoder.pt").exists() and not args.retrain:
        print(f"{out} already exists; skipping", flush=True)
        return

    if args.dataset == "sim":
        cache_folder = ROOT / "data" / "sim" / "drifting"
        cache = SpikeCache(cache_folder)
        unit_ids = select_nested_units(cache, args.k_units) if args.k_units is not None else None
        ds = SSLSpikeDataset(cache, time_range=(0.0, 0.8), origin="com", n_local=4, seed=args.seed,
                             units=unit_ids, **(VIEWS[args.views] or {}))
    else:
        cache_folder = ROOT / "data" / "ibl"
        cache = SpikeCache(cache_folder, sessions=[0])
        unit_ids = None
        ds = SSLSpikeDataset(cache, time_range=None, origin="com", n_local=4, seed=args.seed,
                             **(VIEWS[args.views] or {}))

    T = cache.sessions[cache.session_ids[0]].info["T"]
    loader_kw = dict(num_workers=args.workers, collate_fn=ds.collate_fn,
                     worker_init_fn=worker_init_fn if args.workers > 0 else None,
                     persistent_workers=args.workers > 0, pin_memory=(device == "cuda"))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kw)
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
    if args.out_dim is not None and args.out_dim != args.d_h:
        encoder_kwargs["out_dim"] = args.out_dim
    model = SpecGateVICReg(
        T, encoder_kwargs=encoder_kwargs,
        proj_dim=args.proj_dim, hidden=args.proj_hidden,
        projector=not args.no_projector, no_final_ln=args.no_final_ln,
        sim_w=args.sim_w, reg_w=args.reg_w, cov_w=args.cov_w, gamma=args.gamma,
        gate_power=args.gate_power, gate_pairs=args.gate_pairs, rel_norm=args.rel_norm,
        var_hinge=args.var_hinge, coord_nosqrt=args.coord_nosqrt, mu=args.mu,
    ).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.04},
                             {"params": no_decay, "weight_decay": 0.0}], lr=5e-4)

    method_name = ("coord_nosqrt_vicreg" if args.coord_nosqrt else
                   "specvar_lv" if args.var_hinge else "specgate_vicreg")
    config = dict(
        dataset=args.dataset, method=method_name,
        views=args.views, origin="com", frame="neuron",
        seed=args.seed, epochs=epochs, total_steps=total, steps_per_epoch=steps_per_epoch,
        batch_size=args.batch_size, lr=5e-4, k_units=args.k_units, unit_ids=unit_ids,
        d_h=args.d_h, no_projector=args.no_projector, no_final_ln=args.no_final_ln,
        proj_dim=args.proj_dim, proj_hidden=args.proj_hidden, sim_w=args.sim_w, reg_w=args.reg_w,
        cov_w=args.cov_w, gamma=args.gamma, var_hinge=args.var_hinge, coord_nosqrt=args.coord_nosqrt,
        rel_norm=args.rel_norm, mu=args.mu,
        gate_power=args.gate_power, gate_pairs=args.gate_pairs,
        gate_start=args.gate_start, gate_ramp=args.gate_ramp, T=T,
        cache=str(cache_folder), encoder_kwargs=encoder_kwargs,
        n_train_spikes=len(ds), view_kwargs=VIEWS[args.views] or {},
    )
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"[{method_name}] ds={args.dataset} K={args.k_units} d_h={args.d_h} proj={not args.no_projector} "
          f"p={args.gate_power} pairs={args.gate_pairs} rel={args.rel_norm} gamma={args.gamma} "
          f"epochs={epochs} steps={total} seed={args.seed}", flush=True)

    history, step = [], 0
    log_every = max(1, epochs // 6)
    t_start = time.time()
    s0_gate = int(total * args.gate_start)
    s1_gate = int(total * (args.gate_start + args.gate_ramp))

    for ep in range(epochs):
        model.train()
        agg = {}
        for batch in dl:
            g = to_device(batch["global_views"], device)
            l = to_device(batch["local_views"], device)
            cur_lr = cosine(step, total, 5e-4, 1e-6, warmup_steps)
            for grp in opt.param_groups:
                grp["lr"] = cur_lr
            if step < s0_gate:
                alpha = 0.0
            elif step >= s1_gate:
                alpha = 1.0
            else:
                alpha = (step - s0_gate) / max(1, s1_gate - s0_gate)
            loss, stats = model(g, l, gate_alpha=alpha)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()
            step += 1
            stats["loss"] = loss.item()
            for k, v in stats.items():
                agg[k] = agg.get(k, 0.0) + float(v)

        rec = {k: v / steps_per_epoch for k, v in agg.items()}
        if (ep + 1) in (1, epochs) or (ep + 1) % log_every == 0:
            model.eval()
            with torch.no_grad():
                hb = model.inference_encoder(*g[0])
                zb = model.proj(hb)
                rec["eff_rank_h"] = effective_rank(hb)
                rec["eff_rank_z"] = effective_rank(zb)
            model.train()
            rec.update(epoch=ep + 1, step=step, elapsed=time.time() - t_start)
            msg = "  ".join(f"{k}={v:.3f}" for k, v in rec.items() if k not in ("epoch", "step"))
            print(f"ep {ep + 1:3d}/{epochs} (step {step:4d})  {msg}", flush=True)
        else:
            rec.update(epoch=ep + 1, step=step)
        history.append(rec)

    ck = dict(encoder=model.inference_encoder.state_dict(), config=config, epoch=epochs)
    if not isinstance(model.proj, nn.Identity):
        lin = [l_ for l_ in model.proj if isinstance(l_, nn.Linear)]
        ck["proj"] = model.proj.state_dict()
        ck["proj_shape"] = (lin[0].in_features, lin[0].out_features, lin[-1].out_features)
    torch.save(ck, out / "encoder.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2, default=float))
    print(f"Saved {out / 'encoder.pt'} ({time.time() - t_start:.1f}s)", flush=True)


def run_eval(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    paths = [Path(p) for p in args.runs if (Path(p) / "encoder.pt").exists()]
    if args.dataset == "sim":
        cache = SpikeCache(ROOT / "data" / "sim" / "drifting")
        sc = cache.sessions[cache.session_ids[0]]
        wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
        idx, y = lab["index"], lab["global_id"]
        com = np.asarray(sc.loc_com).copy()
        com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
        L = com[idx]
        for p in paths:
            r = eval_sim_detailed(p, wf, xy, mask, y, L, device)
            gh, gz = r["geom_h"], r["geom_z"]
            z_str = (f"r(z)={gz['eff_rank']:5.1f} b(z)={gz['between_share_std']:.3f} "
                     f"HDB(z)={r['hdb_z_p10']:2d}") if gz else "no-proj"
            print(f"[SIM] {r['name']:34s} K={r['K']:3d} d={r['d_h']:3d} | "
                  f"r(h)={gh['eff_rank']:5.1f} b_std(h)={gh['between_share_std']:.3f} "
                  f"C10={gh['C_med_pca10']:5.2f} Call={gh['C_med_all']:5.2f} | "
                  f"HDB10={r['hdb_p10']:2d}/{r['K']:<3d} all={r['hdb_all']:2d} +loc={r['hdb_loc']:2d} "
                  f"prb={r['probe']:.3f} | {z_str}", flush=True)
    else:
        ic = SpikeCache(ROOT / "data" / "ibl", sessions=[2])
        isc = ic.sessions[2]
        y, L = np.asarray(isc.global_id), np.asarray(isc.loc_com, np.float64)
        wf, xy, mask, _ = collect_views(EvalSpikeDataset(ic, origin="com"))
        for p in paths:
            r = eval_ibl_run(p, wf, xy, mask, y, L, device)
            h, z, _ = embed_h_and_z(p / "encoder.pt", wf, xy, mask, device)
            gh = compute_geometry_metrics(h, y)
            gz = compute_geometry_metrics(z, y) if z is not None else None
            r["geom_h"] = gh
            r["geom_z"] = gz
            (p / "proj_rank_eval.json").write_text(json.dumps(r, indent=2, default=float))
            z_str = f"r(z)={gz['eff_rank']:5.1f} b(z)={gz['between_share_std']:.3f}" if gz else "no-proj"
            print(f"[IBL] {r['name']:34s} P1={r['p1_ari']:.3f} KM={r['kmeans']:3d} "
                  f"HDB={r['hdb']:3d} +loc={r['hdb_loc']:3d} | "
                  f"r(h)={gh['eff_rank']:5.1f} b_std(h)={gh['between_share_std']:.3f} "
                  f"C10={gh['C_med_pca10']:5.2f} dR={gh['dR_eps05']:5.2f} | {z_str}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--dataset", choices=["sim", "ibl"], default="sim")
    tr.add_argument("--views", choices=["default", "weak"], default="weak")
    tr.add_argument("--k-units", type=int, default=None)
    tr.add_argument("--d-h", type=int, default=128)
    tr.add_argument("--out-dim", type=int, default=None)
    tr.add_argument("--no-projector", action="store_true")
    tr.add_argument("--no-final-ln", action="store_true")
    tr.add_argument("--proj-dim", type=int, default=512)
    tr.add_argument("--proj-hidden", type=int, default=512)
    tr.add_argument("--sim-w", type=float, default=25.0)
    tr.add_argument("--reg-w", type=float, default=25.0)
    tr.add_argument("--cov-w", type=float, default=1.0)
    tr.add_argument("--gamma", type=float, default=1.0)
    tr.add_argument("--var-hinge", action="store_true")
    tr.add_argument("--coord-nosqrt", action="store_true")
    tr.add_argument("--rel-norm", action="store_true")
    tr.add_argument("--mu", type=float, default=1.0)
    tr.add_argument("--gate-power", type=float, default=8.0)
    tr.add_argument("--gate-pairs", choices=["ll", "gl"], default="ll")
    tr.add_argument("--gate-start", type=float, default=0.20)
    tr.add_argument("--gate-ramp", type=float, default=0.15)
    tr.add_argument("--epochs", type=int, default=30)
    tr.add_argument("--target-steps", type=int, default=3660)
    tr.add_argument("--batch-size", type=int, default=256)
    tr.add_argument("--workers", type=int, default=4)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--device", default=None)
    tr.add_argument("--out", required=True)
    tr.add_argument("--retrain", action="store_true")

    ev = sub.add_parser("eval")
    ev.add_argument("--dataset", choices=["sim", "ibl"], default="sim")
    ev.add_argument("--device", default=None)
    ev.add_argument("runs", nargs="+")

    args = ap.parse_args()
    if args.cmd == "train":
        run_train(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
