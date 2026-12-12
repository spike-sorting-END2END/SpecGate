"""
Controlled verification of:
  Exp 1: "Projector absorbs Lemma 1 Dimension Filling -> adaptive low-rank h"
         Fix d_h=128, d_z=512, vary K in {10, 30, 100} (equal gradient steps ~3660),
         compare VICReg-LV (with 512-d projector) vs VICReg-LV (no projector).
         Measure BOTH h and z: eff_rank, between-unit variance share, C_med (PCA-10 & full-d),
         Delta R, HDBSCAN (PCA-10, all-d, +loc), probe, GMM, KMeans.
  Exp 2: Real 400-unit IBL test of Decay-VICReg-LV (1 seed).
  Exp 3: Wide-encoder stress test d_h=512 vs d_h=128 across K in {10, 100},
         comparing VICReg-LV vs Decay-VICReg-LV.

Runs on CUDA if available, otherwise CPU.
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
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "experiments"):
    sys.path.insert(0, str(p))

from specgate.evaluate import collect_views, embed, unit_accuracy  # noqa: E402
from exp_coding_rate import VIEWS, eval_ibl_run  # noqa: E402
from exp_coding_rate_diag import compute_all_rates  # noqa: E402
from exp_deadzone import DeadZoneSSL, get_decayed_lam  # noqa: E402
from exp_fair_eval import DEFAULT, knn_scale, std_pca  # noqa: E402
from exp_loc_features import estimate_drift  # noqa: E402
from specgate.models import _projector, effective_rank  # noqa: E402
from specgate.data import EvalSpikeDataset, SpikeCache, SSLSpikeDataset, worker_init_fn  # noqa: E402
from specgate.train import cosine, load_encoder, to_device  # noqa: E402


def select_nested_units(cache: SpikeCache, k_units: int, seed: int = 42) -> list[int]:
    """Deterministically select nested unit subsets K=10 < K=30 < K=100."""
    sc = cache.sessions[cache.session_ids[0]]
    all_u = np.unique(np.asarray(sc.global_id))
    if k_units >= len(all_u):
        return [int(u) for u in all_u]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(all_u)
    return [int(u) for u in np.sort(perm[:k_units])]


def compute_geometry_metrics(X: np.ndarray, y: np.ndarray) -> dict:
    """Compute effective ranks, between/within variance shares, and compactness on embedding X [N, d]."""
    X = np.asarray(X, dtype=np.float64)
    Xc = X - X.mean(0, keepdims=True)
    # 1. Effective rank (singular value entropy, matching models.effective_rank & Paper 1)
    s = np.linalg.svd(Xc, compute_uv=False)
    p_sv = s / max(s.sum(), 1e-12)
    p_sv = np.clip(p_sv, 1e-12, 1.0)
    eff_rank_sv = float(np.exp(-(p_sv * np.log(p_sv)).sum()))
    # Also eigenvalue (variance) effective rank
    ev = s ** 2
    p_ev = ev / max(ev.sum(), 1e-12)
    p_ev = np.clip(p_ev, 1e-12, 1.0)
    eff_rank_eig = float(np.exp(-(p_ev * np.log(p_ev)).sum()))

    # 2. Between-unit vs within-unit variance share (raw centered AND per-dim standardized)
    units = np.unique(y)
    N = len(X)
    tot_raw = float(np.sum(Xc ** 2) / N)
    within_raw = 0.0
    for u in units:
        Xu = Xc[y == u]
        within_raw += float(np.sum((Xu - Xu.mean(0, keepdims=True)) ** 2) / N)
    between_share_raw = float(1.0 - within_raw / max(tot_raw, 1e-12))

    std = Xc.std(0, keepdims=True)
    Xs = Xc / np.where(std > 1e-6, std, 1.0)
    tot_std = float(np.sum(Xs ** 2) / N)
    within_std = 0.0
    mus_all = []
    trs_all = []
    for u in units:
        Xu = Xs[y == u]
        mu = Xu.mean(0)
        mus_all.append(mu)
        tr = float(np.sum((Xu - mu) ** 2) / len(Xu))
        trs_all.append(tr)
        within_std += float(np.sum((Xu - mu) ** 2) / N)
    between_share_std = float(1.0 - within_std / max(tot_std, 1e-12))

    # Full-dimensional compactness C_med_all on standardized X
    mus_all = np.asarray(mus_all)
    trs_all = np.asarray(trs_all)
    D2 = np.sum((mus_all[:, None, :] - mus_all[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(D2, np.inf)
    nn_d2 = D2.min(axis=1)
    c_med_all = float(np.median(nn_d2) / max(2.0 * np.median(trs_all), 1e-12))

    # Rates & PCA-10 C_med
    rates = compute_all_rates(X, y)
    return dict(
        dim=int(X.shape[1]),
        eff_rank=eff_rank_sv,
        eff_rank_eig=eff_rank_eig,
        between_share_raw=between_share_raw,
        between_share_std=between_share_std,
        C_med_pca10=float(rates["C_med"]),
        C_med_all=c_med_all,
        dR_eps05=float(rates["h_centered_l2"]["eps0.5"]["dR"]),
        R_eps05=float(rates["h_centered_l2"]["eps0.5"]["R"]),
        Rc_eps05=float(rates["h_centered_l2"]["eps0.5"]["Rc"]),
        dR_pca10_eps05=float(rates["pca10_l2"]["eps0.5"]["dR"]),
    )


@torch.no_grad()
def embed_h_and_z(ckpt_path: Path, wf, xy, mask, device: str, bs: int = 512):
    from specgate.models import SpikeEncoder
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    if cfg.get("no_final_ln", False):
        enc = SpikeEncoder(cfg["T"], **(cfg.get("encoder_kwargs") or {})).to(device)
        enc.norm = nn.Identity()
        enc.load_state_dict(ck["encoder"])
        enc.eval()
    else:
        enc, cfg = load_encoder(str(ckpt_path), device)
    h = np.asarray(embed(enc, wf, xy, mask, device), dtype=np.float64)
    z = None
    if "proj" in ck and "proj_shape" in ck:
        d_in, d_hid, d_out = ck["proj_shape"]
        proj = _projector(d_in, d_hid, d_out).to(device)
        proj.load_state_dict(ck["proj"])
        proj.eval()
        zs = []
        ht = torch.as_tensor(h, dtype=torch.float32)
        for i in range(0, len(ht), bs):
            zs.append(proj(ht[i:i + bs].to(device)).cpu().numpy())
        z = np.concatenate(zs, axis=0).astype(np.float64)
    return h, z, cfg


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
    assert steps_per_epoch > 0, f"Dataset too small ({len(ds)}) for batch_size {args.batch_size}"

    if args.target_steps is not None and args.dataset == "sim":
        epochs = max(1, int(round(args.target_steps / steps_per_epoch)))
        total = epochs * steps_per_epoch
        warmup_steps = min(244, total // 5)
    else:
        epochs = args.epochs
        total = epochs * steps_per_epoch
        warmup_steps = 2 * steps_per_epoch

    encoder_kwargs = dict(d=args.d_h, ff=2 * args.d_h)
    model = DeadZoneSSL(
        T, method="vicreg", encoder_kwargs=encoder_kwargs,
        proj_dim=args.proj_dim, hidden=args.proj_hidden,
        projector=not args.no_projector,
        sim_w=args.sim_w, reg_w=args.reg_w, cov_w=args.cov_w,
    ).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.04},
                             {"params": no_decay, "weight_decay": 0.0}], lr=5e-4)

    config = dict(
        dataset=args.dataset, method="vicreg", views=args.views, origin="com", frame="neuron",
        seed=args.seed, epochs=epochs, total_steps=total, steps_per_epoch=steps_per_epoch,
        batch_size=args.batch_size, lr=5e-4, k_units=args.k_units, unit_ids=unit_ids,
        d_h=args.d_h, no_projector=args.no_projector, proj_dim=args.proj_dim,
        proj_hidden=args.proj_hidden, decay_ac=args.decay_ac,
        decay_warmup=args.decay_warmup, decay_min_ratio=args.decay_min_ratio,
        sim_w=args.sim_w, reg_w=args.reg_w, cov_w=args.cov_w, T=T,
        cache=str(cache_folder), encoder_kwargs=encoder_kwargs,
        n_train_spikes=len(ds), view_kwargs=VIEWS[args.views] or {},
    )
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"[proj-rank] ds={args.dataset} K={args.k_units} d_h={args.d_h} proj={not args.no_projector} "
          f"decay={args.decay_ac} n_spikes={len(ds)} epochs={epochs} steps={total} seed={args.seed}",
          flush=True)

    history, step = [], 0
    log_every = max(1, epochs // 6)
    t_start = time.time()
    for ep in range(epochs):
        model.train()
        t0, agg = time.time(), {}
        for batch in dl:
            g = to_device(batch["global_views"], device)
            l = to_device(batch["local_views"], device)
            cur_lr = cosine(step, total, 5e-4, 1e-6, warmup_steps)
            for grp in opt.param_groups:
                grp["lr"] = cur_lr
            ac_scale = (get_decayed_lam(step, total, 1.0, args.decay_warmup, args.decay_min_ratio)
                        if args.decay_ac else 1.0)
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
        if (ep + 1) in (1, epochs) or (ep + 1) % log_every == 0:
            model.eval()
            with torch.no_grad():
                hb = model.inference_encoder(*g[0])
                zb = model.proj(hb)
                rec["eff_rank_h"] = effective_rank(hb)
                rec["eff_rank_z"] = effective_rank(zb)
            model.train()
            rec.update(epoch=ep + 1, step=step, lr=cur_lr, elapsed=time.time() - t_start)
            msg = "  ".join(f"{k}={v:.3f}" for k, v in rec.items() if k not in ("epoch", "step"))
            print(f"ep {ep + 1:3d}/{epochs} (step {step:4d})  {msg}", flush=True)
        else:
            rec.update(epoch=ep + 1, step=step, lr=cur_lr, seconds=time.time() - t0)
        history.append(rec)

    ck = dict(encoder=model.inference_encoder.state_dict(), config=config, epoch=epochs)
    if not isinstance(model.proj, nn.Identity):
        lin = [l_ for l_ in model.proj if isinstance(l_, nn.Linear)]
        ck["proj"] = model.proj.state_dict()
        ck["proj_shape"] = (lin[0].in_features, lin[0].out_features, lin[-1].out_features)
    torch.save(ck, out / "encoder.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2, default=float))
    print(f"Saved {out / 'encoder.pt'} ({time.time() - t_start:.1f}s)", flush=True)


def eval_sim_detailed(run_path: Path, wf_all, xy_all, mask_all, y_all, L_all, device: str) -> dict:
    ck = torch.load(str(run_path / "encoder.pt"), map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    unit_ids = cfg.get("unit_ids", None)
    if unit_ids is not None:
        sel = np.isin(y_all, np.asarray(unit_ids))
        wf, xy, mask, y, L = wf_all[sel], xy_all[sel], mask_all[sel], y_all[sel], L_all[sel]
    else:
        wf, xy, mask, y, L = wf_all, xy_all, mask_all, y_all, L_all

    K = int(len(np.unique(y)))
    h, z, cfg = embed_h_and_z(run_path / "encoder.pt", wf, xy, mask, device)

    # 1. Linear probe (50/50 per unit)
    rng = np.random.default_rng(0)
    rand_mask = np.zeros(len(y), bool)
    for u in np.unique(y):
        i = np.flatnonzero(y == u)
        rand_mask[rng.permutation(i)[: len(i) // 2]] = True
    H_std = StandardScaler().fit_transform(h)
    probe_acc = float(LogisticRegression(max_iter=3000).fit(H_std[rand_mask], y[rand_mask]).score(H_std[~rand_mask], y[~rand_mask]))

    # 2. HDBSCAN on PCA-10, PCA-10 + loc, and ALL standardized dimensions of h
    Ep = std_pca(h)
    Lc = L - L.mean(0)
    sE = knn_scale(Ep)
    X_loc = np.concatenate([Ep / sE, Lc / 5.0], axis=1)

    hdb_p10 = int((unit_accuracy(y, HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(Ep)) >= 0.8).sum())
    hdb_loc = int((unit_accuracy(y, HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(X_loc)) >= 0.8).sum())
    hdb_all = int((unit_accuracy(y, HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(H_std)) >= 0.8).sum())

    # 3. K-given baselines on PCA-10
    km_lab = KMeans(n_clusters=K, n_init=3, random_state=0).fit_predict(Ep)
    km_units = int((unit_accuracy(y, km_lab) >= 0.8).sum())
    gmm_lab = GaussianMixture(K, covariance_type="full", reg_covar=1e-4, random_state=0).fit_predict(Ep)
    gmm_units = int((unit_accuracy(y, gmm_lab) >= 0.8).sum())

    geom_h = compute_geometry_metrics(h, y)
    geom_z = None
    hdb_z_p10 = None
    if z is not None:
        geom_z = compute_geometry_metrics(z, y)
        Zp = std_pca(z)
        hdb_z_p10 = int((unit_accuracy(y, HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(Zp)) >= 0.8).sum())

    out = dict(
        name=run_path.name,
        K=K,
        n_eval=int(len(y)),
        d_h=int(h.shape[1]),
        has_proj=(z is not None),
        decay_ac=bool(cfg.get("decay_ac", False)),
        probe=probe_acc,
        gmm=gmm_units,
        kmeans=km_units,
        hdb_p10=hdb_p10,
        hdb_loc=hdb_loc,
        hdb_all=hdb_all,
        hdb_z_p10=hdb_z_p10,
        geom_h=geom_h,
        geom_z=geom_z,
    )
    (run_path / "proj_rank_eval.json").write_text(json.dumps(out, indent=2, default=float))
    return out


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
    tr.add_argument("--no-projector", action="store_true")
    tr.add_argument("--proj-dim", type=int, default=512)
    tr.add_argument("--proj-hidden", type=int, default=512)
    tr.add_argument("--sim-w", type=float, default=25.0)
    tr.add_argument("--reg-w", type=float, default=25.0)
    tr.add_argument("--cov-w", type=float, default=1.0)
    tr.add_argument("--decay-ac", action="store_true")
    tr.add_argument("--decay-warmup", type=float, default=0.3)
    tr.add_argument("--decay-min-ratio", type=float, default=0.1)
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
