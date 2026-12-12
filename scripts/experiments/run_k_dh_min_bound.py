"""
Direct Test of the Intrinsic-Dimension Upper Bound d* <= min(K - 1, d_h):
  - Data: Nested subsets of Sim recording, K in {10, 30, 91} (exact same nested subsets as tab:proj_k_sweep)
  - d_h in {8, 16, 32, 64, 128} (all <= Transformer width 128 -> true full rank, no linear expansion)
  - Methods: SpecVar (mu=1.0, default) vs VICReg, BOTH no-projector (measurement directly on h)
  - Views: Strong default views (VIEWS["default"] = None) -> prevents weak-view nuisance leakage
  - Training: Equal gradient steps (~3,660 steps = 30 ep at K=91, 89 ep at K=30, 261 ep at K=10), seed 0
  - Total: 3 (K) x 5 (d_h) x 2 (methods) = 30 runs (6-way parallel on GPU 7 -> ~50 min)
  - Measurements (matching tab:phase_transition):
      * n_full (held-out eigenmode variance > 0.8) and n_act (> 0.1) on pooled strong views & clean eval
      * n(rho >= rho*) where rho* = 1 - mu/2 = 0.50 (cross-view correlation in detached eigenbasis U)
      * mean_lam_above / mean_lam_below (eigenvalue cliff)
      * r(h), HDB_10, HDB_all, HDB_raw, +loc, KMeans, Probe, out_var_frac

Saves full results to runs/k_dh_min_bound_s0.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / "python")
SCRIPT = str(Path(__file__).resolve())
for p in (ROOT / "src", ROOT / "scripts" / "experiments"):
    sys.path.insert(0, str(p))


STEPS_PER_EP = {10: 14, 30: 41, 91: 122}
EP_BUDGET = {
    10: (261, 17),  # 261 * 14 = 3,654 steps
    30: (89, 6),    # 89  * 41 = 3,649 steps
    91: (30, 2),    # 30  * 122 = 3,660 steps
}


EP_OVERRIDE = 0  # >0: equal-epoch control (all K trained for this many epochs)


def ckpt_dir(method: str, K: int, dh: int, seed: int = 0) -> Path:
    tag = "specvar_mu1" if method == "specvar" else method
    sfx = f"_ep{EP_OVERRIDE}" if EP_OVERRIDE else ""
    return ROOT / "runs" / f"minb_strong_noproj_{tag}_K{K}_dh{dh}{sfx}_s{seed}"


def run_single_vicreg(args):
    from exp_projector_rank import select_nested_units
    from specgate.data import SpikeCache
    from specgate.train import train as train_legacy

    cache = SpikeCache(ROOT / "data/sim/drifting")
    unit_ids = select_nested_units(cache, args.K) if args.K < 91 else None
    epochs, wu = EP_BUDGET[args.K]
    if args.epochs:
        epochs, wu = args.epochs, max(1, round(args.epochs * wu / EP_BUDGET[args.K][0]))
    enc_kw = {"out_dim": args.dh} if args.dh != 128 else {}
    train_legacy(
        str(ROOT / "data/sim/drifting"),
        str(args.out),
        method="vicreg",
        origin="com",
        epochs=epochs,
        warmup_epochs=wu,
        batch_size=256,
        lr=5e-4,
        no_projector=True,
        n_local=4,
        num_workers=args.workers,
        device="cuda",
        encoder_kwargs=enc_kw,
        seed=args.seed,
        units=unit_ids,
        view_kwargs=None,  # strong default views
    )


def build_train_cmd(method: str, K: int, dh: int, seed: int, workers: int) -> tuple[Path, list[str]]:
    out_dir = ckpt_dir(method, K, dh, seed)
    if method == "vicreg":
        cmd = [
            PY, SCRIPT, "--single-vicreg",
            "--K", str(K), "--dh", str(dh), "--seed", str(seed),
            "--workers", str(workers), "--out", str(out_dir),
        ] + (["--epochs", str(EP_OVERRIDE)] if EP_OVERRIDE else [])
    elif method == "specvar":
        cmd = [
            PY, str(ROOT / "scripts/experiments/exp_specgate.py"),
            "train",
            "--dataset", "sim",
            "--views", "default",
            "--no-projector",
            "--var-hinge", "--mu", "1.0",
            *(["--target-steps", "3660"] if not EP_OVERRIDE else ["--target-steps", str(EP_OVERRIDE * STEPS_PER_EP[K])]),
            "--workers", str(workers),
            "--seed", str(seed),
            "--out", str(out_dir),
        ]
        if K < 91:
            cmd += ["--k-units", str(K)]
        if dh != 128:
            cmd += ["--out-dim", str(dh)]
    else:
        raise ValueError(method)
    return out_dir, cmd


@torch.no_grad()
def eval_spectral_heldout(enc, cache, unit_ids, device: str, rho_star: float = 0.50, max_n: int = 1024) -> dict:
    """
    Exact tab:phase_transition spectral counting on held-out time_range=(0.8, 1.0) under strong default views:
      - pooled covariance across all V=6 views -> eigenbasis U and eigenvalues lam
      - n_full = #(lam > 0.8), n_act = #(lam > 0.1)
      - cross-view correlation rho_j in eigenbasis U (averaged over all global-vs-other view pairs)
      - n_above_rho_star = #(rho_j >= rho_star)
      - mean_lam_above / mean_lam_below
    """
    from specgate.data import SSLSpikeDataset
    from specgate.train import to_device

    ds = SSLSpikeDataset(cache, time_range=(0.8, 1.0), origin="com", n_local=4, seed=0,
                         units=unit_ids)  # default strong views
    dl = DataLoader(ds, batch_size=256, shuffle=False, drop_last=False, num_workers=0, collate_fn=ds.collate_fn)

    views_h = None  # list of V lists of [b, d] tensors
    n_seen = 0
    for batch in dl:
        g = to_device(batch["global_views"], device)
        l = to_device(batch["local_views"], device)
        all_v = list(g) + list(l)
        if views_h is None:
            views_h = [[] for _ in range(len(all_v))]
        for vi, (wf, xy, mask) in enumerate(all_v):
            views_h[vi].append(enc(wf, xy, mask).cpu().float())
        n_seen += g[0][0].shape[0]
        if n_seen >= max_n:
            break

    # Stack [V, N, d]
    H = torch.stack([torch.cat(chunks, dim=0)[:max_n] for chunks in views_h], dim=0)
    V, N, d = H.shape
    ng = 2
    Hc = H - H.mean(dim=1, keepdim=True)  # [V, N, d]

    # Pooled covariance across all views
    cov = torch.einsum("vni,vnj->ij", Hc, Hc) / (V * (N - 1))
    cov = 0.5 * (cov + cov.t())
    lam, U = torch.linalg.eigh(cov)       # ascending
    lam = lam.flip(0)
    U = U.flip(1)

    # Project all views into eigenbasis U: P [V, N, d]
    P = torch.einsum("vnd,dk->vnk", Hc, U)
    v_var = P.var(dim=1, unbiased=True)   # [V, d]

    # Cross-view correlation rho_j averaged over all ng*(V-1) global-vs-other pairs (matches SpecVar L_inv)
    rhos = []
    for i in range(ng):
        for j in range(V):
            if j == i:
                continue
            cov_ij = (P[i] * P[j]).sum(dim=0) / (N - 1)
            denom = torch.sqrt((v_var[i] + 1e-8) * (v_var[j] + 1e-8))
            rhos.append(cov_ij / denom)
    rho = torch.stack(rhos, dim=0).mean(dim=0)  # [d]

    lam_np = lam.numpy()
    rho_np = rho.numpy()
    above = rho_np >= rho_star
    below = ~above
    mean_above = float(lam_np[above].mean()) if above.any() else 0.0
    mean_below = float(lam_np[below].mean()) if below.any() else 0.0
    cliff = float(mean_above / max(mean_below, 1e-12)) if (above.any() and below.any()) else 0.0

    return dict(
        N_views=int(N),
        d_h=int(d),
        rho_star=float(rho_star),
        n_full=int((lam_np > 0.8).sum()),
        n_act=int((lam_np > 0.1).sum()),
        n_above_rho_star=int(above.sum()),
        n_full_and_above=int(((lam_np > 0.8) & above).sum()),
        n_full_and_below=int(((lam_np > 0.8) & below).sum()),
        mean_lam_above=mean_above,
        mean_lam_below=mean_below,
        cliff_ratio=cliff,
        lam=[float(x) for x in lam_np],
        rho=[float(x) for x in rho_np],
    )


def run_eval_all(out_json: Path, K_list: list[int], dh_list: list[int], methods: list[str], seed: int = 0):
    from specgate.evaluate import collect_views, embed, unit_accuracy
    from exp_fair_eval import DEFAULT, knn_scale, std_pca
    from exp_loc_features import estimate_drift
    from exp_projector_rank import select_nested_units
    from run_k10_noproj_dose_response import subspace_metrics
    from specgate.data import EvalSpikeDataset, SpikeCache
    from specgate.train import load_encoder

    print("\n=== Evaluating all 30 K x d_h strong-view no-projector runs ===", flush=True)
    cache = SpikeCache(ROOT / "data/sim/drifting")
    sc = cache.sessions[cache.session_ids[0]]
    wf_all, xy_all, mask_all, lab_all = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    idx_all, y_all = lab_all["index"], np.asarray(lab_all["global_id"])
    com = np.asarray(sc.loc_com).copy()
    com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
    L_all = com[idx_all]

    results = {}
    for m in methods:
        results[m] = {}
        for K in K_list:
            results[m][str(K)] = {}
            unit_ids = select_nested_units(cache, K) if K < 91 else None
            if unit_ids is not None:
                keep = np.isin(y_all, unit_ids)
                wf, xy, mask, y, L = wf_all[keep], xy_all[keep], mask_all[keep], y_all[keep], L_all[keep]
            else:
                wf, xy, mask, y, L = wf_all, xy_all, mask_all, y_all, L_all
            K_eff = len(np.unique(y))

            for dh in dh_list:
                run_dir = ckpt_dir(m, K, dh, seed)
                if not (run_dir / "encoder.pt").exists():
                    continue
                enc, _ = load_encoder(str(run_dir / "encoder.pt"), "cuda")

                # 1. Held-out strong-view spectral counts (tab:phase_transition exact metric)
                spec = eval_spectral_heldout(enc, cache, unit_ids, "cuda", rho_star=0.50, max_n=1024)

                # 2. Clean eval embedding metrics
                h = np.asarray(embed(enc, wf, xy, mask, "cuda"), dtype=np.float64)
                hc = h - h.mean(0, keepdims=True)
                sd = hc.std(0, keepdims=True)
                hs = hc / np.where(sd > 1e-6, sd, 1.0)

                # Clean eval covariance eigenvalues
                cov_clean = (hc.T @ hc) / (len(hc) - 1)
                eigs_clean = np.linalg.eigvalsh(cov_clean)[::-1]
                n_full_clean = int((eigs_clean > 0.8).sum())
                n_act_clean = int((eigs_clean > 0.1).sum())

                sub_raw = subspace_metrics(hc, y)
                sub_std = subspace_metrics(hs, y)

                k_pca = min(10, dh)
                E10 = std_pca(h, k_pca)
                c_p10 = HDBSCAN(min_cluster_size=DEFAULT[0], min_samples=DEFAULT[1]).fit_predict(E10)
                hdb_p10 = int((unit_accuracy(y, c_p10) >= 0.8).sum())
                c_all = HDBSCAN(min_cluster_size=DEFAULT[0], min_samples=DEFAULT[1]).fit_predict(hs)
                hdb_all = int((unit_accuracy(y, c_all) >= 0.8).sum())
                c_raw = HDBSCAN(min_cluster_size=DEFAULT[0], min_samples=DEFAULT[1]).fit_predict(hc)
                hdb_raw = int((unit_accuracy(y, c_raw) >= 0.8).sum())
                sE = knn_scale(E10)
                Eloc = np.hstack([E10 / max(sE, 1e-8), (L - L.mean(0)) / 5.0])
                c_loc = HDBSCAN(min_cluster_size=DEFAULT[0], min_samples=DEFAULT[1]).fit_predict(Eloc)
                hdb_loc = int((unit_accuracy(y, c_loc) >= 0.8).sum())
                c_km = KMeans(n_clusters=K_eff, n_init=10, random_state=0).fit_predict(hs)
                kmeans = int((unit_accuracy(y, c_km) >= 0.8).sum())

                rng = np.random.default_rng(0)
                perm = rng.permutation(len(y))
                mid = len(y) // 2
                clf = LogisticRegression(max_iter=1000, C=1.0)
                clf.fit(hs[perm[:mid]], y[perm[:mid]])
                probe = float(clf.score(hs[perm[mid:]], y[perm[mid:]]))

                rec = dict(
                    K=K_eff,
                    d_h=dh,
                    min_bound=min(K_eff - 1, dh),
                    n_full=spec["n_full"],
                    n_act=spec["n_act"],
                    n_full_clean=n_full_clean,
                    n_act_clean=n_act_clean,
                    n_above_rho_star=spec["n_above_rho_star"],
                    n_full_and_above=spec["n_full_and_above"],
                    n_full_and_below=spec["n_full_and_below"],
                    mean_lam_above=spec["mean_lam_above"],
                    mean_lam_below=spec["mean_lam_below"],
                    cliff_ratio=spec["cliff_ratio"],
                    r_h=sub_raw["eff_rank"],
                    hdb_p10=hdb_p10,
                    hdb_all=hdb_all,
                    hdb_raw=hdb_raw,
                    hdb_loc=hdb_loc,
                    kmeans=kmeans,
                    probe=probe,
                    out_var_frac_raw=sub_raw["out_var_frac"],
                    out_var_frac_std=sub_std["out_var_frac"],
                    b_h_raw=sub_raw["between_frac"],
                    b_h_std=sub_std["between_frac"],
                    C_all_std=sub_std["C_med"],
                    lam=spec["lam"],
                    rho=spec["rho"],
                )
                results[m][str(K)][str(dh)] = rec
                print(
                    f"[{m:7s}] K={K_eff:2d} dh={dh:3d} (min={min(K_eff-1,dh):2d}) | "
                    f"n_full={spec['n_full']:3d} n_act={spec['n_act']:3d} n(rho>=.5)={spec['n_above_rho_star']:3d} "
                    f"cliff={spec['cliff_ratio']:6.1f}x | r(h)={sub_raw['eff_rank']:5.1f} "
                    f"HDB10={hdb_p10:2d} all={hdb_all:2d} raw={hdb_raw:2d} outVar={100*sub_raw['out_var_frac']:4.1f}%",
                    flush=True,
                )

    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full K x d_h min-bound summary -> {out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single-vicreg", action="store_true")
    ap.add_argument("--K", type=int, default=91)
    ap.add_argument("--dh", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=0, help="equal-epoch control: train every K for this many epochs")
    ap.add_argument("--K-list", default="10,30,91")
    args = ap.parse_args()

    if args.single_vicreg:
        run_single_vicreg(args)
        return

    global EP_OVERRIDE
    EP_OVERRIDE = args.epochs
    K_list = [int(k) for k in args.K_list.split(",")]
    dh_list = [8, 16, 32, 64, 128]
    methods = ["specvar", "vicreg"]
    sfx = f"_ep{EP_OVERRIDE}" if EP_OVERRIDE else ""
    out_json = ROOT / f"runs/k_dh_min_bound{sfx}_s{args.seed}.json"
    if args.eval_only:
        run_eval_all(out_json, K_list, dh_list, methods, seed=args.seed)
        return

    t0 = time.time()
    jobs = []
    for K in K_list:
        for dh in dh_list:
            for m in methods:
                out_dir, cmd = build_train_cmd(m, K, dh, args.seed, workers=args.workers)
                if (out_dir / "encoder.pt").exists():
                    print(f"[SKIP] {m:7s} K={K:2d} dh={dh:3d} s={args.seed}", flush=True)
                else:
                    jobs.append((m, K, dh, out_dir, cmd))

    total_jobs = len(jobs)
    print(f"=== Launching {total_jobs} K x d_h strong-view no-proj jobs (parallel={args.parallel}) on GPU 7 ===", flush=True)

    lock = threading.Lock()
    done_cnt = 0
    failed = []

    sub_env = os.environ.copy()
    sub_env["OPENBLAS_NUM_THREADS"] = "4"
    sub_env["OMP_NUM_THREADS"] = "4"
    sub_env["MKL_NUM_THREADS"] = "4"
    sub_env.pop("LD_LIBRARY_PATH", None)

    def run_one(job):
        nonlocal done_cnt
        m, K, dh, out_dir, cmd = job
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "train.log"
        jt0 = time.time()
        with lock:
            print(f"[START] {m:7s} K={K:2d} dh={dh:3d} -> {out_dir.name}", flush=True)
        with open(log_path, "w") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=sub_env)
        dt = time.time() - jt0
        with lock:
            done_cnt += 1
            elapsed = (time.time() - t0) / 60.0
            eta = (elapsed / done_cnt) * (total_jobs - done_cnt) if done_cnt > 0 else 0.0
            status = "OK" if proc.returncode == 0 else f"FAIL(rc={proc.returncode})"
            print(
                f"[{status}] ({done_cnt:2d}/{total_jobs}) {m:7s} K={K:2d} dh={dh:3d} "
                f"in {dt/60.0:.1f}m | elapsed={elapsed:.1f}m ETA={eta:.1f}m",
                flush=True,
            )
            if proc.returncode != 0:
                failed.append((out_dir.name, proc.returncode, str(log_path)))

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    if failed:
        print(f"\n!!! {len(failed)} jobs failed: {failed}", flush=True)

    run_eval_all(out_json, K_list, dh_list, methods, seed=args.seed)
    print(f"\nALL DONE in {(time.time() - t0)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
