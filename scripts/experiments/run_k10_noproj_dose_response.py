"""
K=10 No-Projector Dose-Response Sweep (Direct Test of Lemma 1 Dimension Filling):
  - Data: Sim K=10 nested subset (3,667 train spikes, 2,368 eval spikes; exact same subset as Fig 1b & Table 3)
  - Methods: VICReg-LV, SpecVar-LV (mu=1.0), SpecGate-LV (Rel-R^2, gl, 0-warmup)
  - Setting: No projector (d_z = d_h directly on clustered representation h), weak LV views,
             fixed Transformer width d=128 + Linear(128->d_h)+LN (skipped at d_h=128),
             d_h in {8, 16, 32, 64, 128} (all <= backbone width -> true full rank, no linear expansion),
             equal step budget (~3,654 steps = 261 epochs on K=10), 3 seeds (0, 1, 2) -> 45 runs.
  - Key Lemma 1 Measurements on K=10 eval spikes (2,368 spikes, K-1 = 9 signal subspace):
      * out_var_frac_raw / out_var_frac_std : fraction of total variance outside span(unit means) (pure within-unit noise!)
      * within_frac_raw  / within_frac_std  : total within-unit variance share (1 - between_share)
      * off_subspace_dist_med_raw / _std    : median orthogonal distance ||P_perp (h - mean)||_2
      * off_dist_over_nn_raw / _std         : median off-subspace distance / median nearest-centroid distance
      * hdb_p10 (PCA-min(10,d_h)), hdb_all (full-d_h std), hdb_raw (full-d_h centered), hdb_loc, kmeans, probe, r_h, C10, C_all

Runs 6 isolated subprocesses concurrently on GPU 7 ONLY (~12 GB / 49 GB VRAM -> ~1.2-1.4 h total).
Saves full per-seed + mean/std summary to runs/k10_noproj_dose_response.json.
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
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / "python")
SCRIPT = str(Path(__file__).resolve())
for p in (ROOT / "src", ROOT / "scripts" / "experiments"):
    sys.path.insert(0, str(p))


def ckpt_dir(method: str, dh: int, seed: int) -> Path:
    tag = "specvar_mu1" if method == "specvar" else method
    return ROOT / "runs" / f"k10dr_noproj_{tag}_dh{dh}_s{seed}"


def run_single_vicreg(args):
    from exp_coding_rate import VIEWS
    from exp_projector_rank import select_nested_units
    from specgate.data import SpikeCache
    from specgate.train import train as train_legacy

    cache = SpikeCache(ROOT / "data/sim/drifting")
    unit_ids = select_nested_units(cache, 10)
    enc_kw = {"out_dim": args.dh} if args.dh != 128 else {}
    train_legacy(
        str(ROOT / "data/sim/drifting"),
        str(args.out),
        method="vicreg",
        origin="com",
        epochs=261,           # 261 * 14 = 3,654 steps (exact match to target_steps=3660)
        warmup_epochs=17,     # 17 * 14 = 238 steps (matches warmup_steps=244)
        batch_size=256,
        lr=5e-4,
        no_projector=True,
        n_local=4,
        num_workers=args.workers,
        device="cuda",
        encoder_kwargs=enc_kw,
        seed=args.seed,
        units=unit_ids,
        view_kwargs=VIEWS["weak"],
    )


def build_train_cmd(method: str, dh: int, seed: int, workers: int) -> tuple[Path, list[str]]:
    out_dir = ckpt_dir(method, dh, seed)
    if method == "vicreg":
        cmd = [
            PY, SCRIPT, "--single-vicreg",
            "--dh", str(dh), "--seed", str(seed),
            "--workers", str(workers), "--out", str(out_dir),
        ]
    elif method == "specvar":
        cmd = [
            PY, str(ROOT / "scripts/experiments/exp_specgate.py"),
            "train",
            "--dataset", "sim",
            "--k-units", "10",
            "--views", "weak",
            "--no-projector",
            "--var-hinge", "--mu", "1.0",
            "--target-steps", "3660",
            "--workers", str(workers),
            "--seed", str(seed),
            "--out", str(out_dir),
        ]
        if dh != 128:
            cmd += ["--out-dim", str(dh)]
    elif method == "specgate":
        cmd = [
            PY, str(ROOT / "scripts/experiments/exp_specgate.py"),
            "train",
            "--dataset", "sim",
            "--k-units", "10",
            "--views", "weak",
            "--no-projector",
            "--rel-norm",
            "--gate-power", "2",
            "--gate-pairs", "gl",
            "--gate-start", "0",
            "--gate-ramp", "0",
            "--target-steps", "3660",
            "--workers", str(workers),
            "--seed", str(seed),
            "--out", str(out_dir),
        ]
        if dh != 128:
            cmd += ["--out-dim", str(dh)]
    else:
        raise ValueError(method)
    return out_dir, cmd


def subspace_metrics(X: np.ndarray, y: np.ndarray) -> dict:
    """
    Decompose X [N, d] with respect to the (K-1)-dimensional unit-centroid subspace S_sig.
    Returns exact out-of-subspace within-unit variance fraction and median off-subspace distance.
    """
    X = np.asarray(X, dtype=np.float64)
    N, d = X.shape
    mu_global = X.mean(0, keepdims=True)
    Xc = X - mu_global
    units = np.unique(y)
    K = len(units)

    # Unit means and within-unit residuals
    mus = []
    weights = []
    within_ss = 0.0
    for u in units:
        Xu = Xc[y == u]
        m = Xu.mean(0)
        mus.append(m)
        weights.append(len(Xu))
        within_ss += float(np.sum((Xu - m) ** 2))
    mus = np.asarray(mus)            # [K, d]
    w = np.asarray(weights, dtype=np.float64)
    tot_ss = float(np.sum(Xc ** 2))
    between_ss = float(np.sum(w[:, None] * (mus ** 2)))
    within_frac = float(within_ss / max(tot_ss, 1e-12))
    between_frac = float(between_ss / max(tot_ss, 1e-12))

    # Orthonormal basis Q for S_sig = span({mu_k - mu_global}), dim = min(d, K - 1)
    r_sig = min(d, K - 1)
    # Weighted SVD of centered means so basis spans exact between-class subspace
    Mw = mus * np.sqrt(w[:, None] / N)
    _, s_m, Vt = np.linalg.svd(Mw, full_matrices=False)
    # Keep top r_sig singular vectors (with non-zero singular value)
    r_eff = min(r_sig, int(np.sum(s_m > 1e-10)))
    Q = Vt[:r_eff].T                 # [d, r_eff]

    # Orthogonal component outside S_sig (note P_perp(mu_k) == 0, so this is 100% within-unit noise!)
    if r_eff >= d:
        X_out = np.zeros_like(Xc)
    else:
        X_out = Xc - (Xc @ Q) @ Q.T

    out_ss = float(np.sum(X_out ** 2))
    out_var_frac = float(out_ss / max(tot_ss, 1e-12))
    out_of_within_frac = float(out_ss / max(within_ss, 1e-12))

    off_dists = np.linalg.norm(X_out, axis=1)
    off_dist_med = float(np.median(off_dists))
    off_dist_mean = float(np.mean(off_dists))

    # Nearest-neighbour centroid distance for scale-free normalisation
    D2 = np.sum((mus[:, None, :] - mus[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(D2, np.inf)
    nn_d2 = D2.min(axis=1)
    nn_dist_med = float(np.median(np.sqrt(nn_d2)))
    off_dist_over_nn = float(off_dist_med / max(nn_dist_med, 1e-12))

    # Compactness C_med = med(min_{j!=k} ||mu_j - mu_k||^2) / (2 * med(tr Sigma_k))
    trs = []
    for idx_u, u in enumerate(units):
        Xu = Xc[y == u]
        trs.append(float(np.sum((Xu - mus[idx_u]) ** 2) / len(Xu)))
    c_med = float(np.median(nn_d2) / max(2.0 * np.median(trs), 1e-12))

    # Effective rank (singular value entropy)
    sv = np.linalg.svd(Xc, compute_uv=False)
    p_sv = sv / max(sv.sum(), 1e-12)
    p_sv = np.clip(p_sv, 1e-12, 1.0)
    eff_rank = float(np.exp(-(p_sv * np.log(p_sv)).sum()))

    return dict(
        out_var_frac=out_var_frac,
        out_of_within_frac=out_of_within_frac,
        within_frac=within_frac,
        between_frac=between_frac,
        off_dist_med=off_dist_med,
        off_dist_mean=off_dist_mean,
        nn_dist_med=nn_dist_med,
        off_dist_over_nn=off_dist_over_nn,
        C_med=c_med,
        eff_rank=eff_rank,
    )


def eval_one_k10(run_dir: Path, wf, xy, mask, y: np.ndarray, L: np.ndarray, device: str = "cuda") -> dict:
    from specgate.evaluate import embed, unit_accuracy
    from exp_fair_eval import DEFAULT, knn_scale, std_pca
    from specgate.train import load_encoder

    enc, cfg = load_encoder(str(run_dir / "encoder.pt"), device)
    h = np.asarray(embed(enc, wf, xy, mask, device), dtype=np.float64)
    d_h = h.shape[1]
    K = len(np.unique(y))

    # Standardised h (matching standard HDBSCAN protocol)
    hc = h - h.mean(0, keepdims=True)
    sd = hc.std(0, keepdims=True)
    hs = hc / np.where(sd > 1e-6, sd, 1.0)

    # 1. Subspace decomposition on BOTH raw centered h and per-dim standardised h
    sub_raw = subspace_metrics(hc, y)
    sub_std = subspace_metrics(hs, y)

    # 2. Clustering: HDB_p10 (min(10, d_h)), HDB_all (full d_h std), HDB_raw (full d_h centered), +loc, KMeans
    k_pca = min(10, d_h)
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

    c_km = KMeans(n_clusters=K, n_init=10, random_state=0).fit_predict(hs)
    kmeans = int((unit_accuracy(y, c_km) >= 0.8).sum())

    # 3. Linear probe (50/50 deterministic split)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(y))
    mid = len(y) // 2
    clf = LogisticRegression(max_iter=1000, C=1.0)
    clf.fit(hs[perm[:mid]], y[perm[:mid]])
    probe = float(clf.score(hs[perm[mid:]], y[perm[mid:]]))

    # PCA-10 compactness
    sub_p10 = subspace_metrics(E10, y)

    out = dict(
        d_h=d_h,
        hdb_p10=hdb_p10,
        hdb_all=hdb_all,
        hdb_raw=hdb_raw,
        hdb_loc=hdb_loc,
        kmeans=kmeans,
        probe=probe,
        # Primary Lemma 1 metrics (raw centered & standardised)
        out_var_frac_raw=sub_raw["out_var_frac"],
        out_var_frac_std=sub_std["out_var_frac"],
        out_of_within_raw=sub_raw["out_of_within_frac"],
        out_of_within_std=sub_std["out_of_within_frac"],
        within_frac_raw=sub_raw["within_frac"],
        within_frac_std=sub_std["within_frac"],
        off_dist_med_raw=sub_raw["off_dist_med"],
        off_dist_med_std=sub_std["off_dist_med"],
        off_dist_over_nn_raw=sub_raw["off_dist_over_nn"],
        off_dist_over_nn_std=sub_std["off_dist_over_nn"],
        r_h=sub_raw["eff_rank"],
        b_h_raw=sub_raw["between_frac"],
        b_h_std=sub_std["between_frac"],
        C10=sub_p10["C_med"],
        C_all_std=sub_std["C_med"],
        C_all_raw=sub_raw["C_med"],
    )
    (run_dir / "k10_dr_eval.json").write_text(json.dumps(out, indent=2))
    return out


def aggregate_seeds(seed_dicts: list[dict]) -> dict:
    keys = [k for k in seed_dicts[0].keys() if k != "d_h"]
    agg = {"d_h": seed_dicts[0]["d_h"]}
    for k in keys:
        vals = [d[k] for d in seed_dicts]
        agg[f"{k}_mean"] = float(np.mean(vals))
        agg[f"{k}_std"] = float(np.std(vals))
    agg["per_seed"] = seed_dicts
    return agg


def run_eval_all(out_json: Path, dh_list: list[int], methods: list[str]):
    from specgate.evaluate import collect_views
    from exp_loc_features import estimate_drift
    from exp_projector_rank import select_nested_units
    from specgate.data import EvalSpikeDataset, SpikeCache

    print("\n=== Evaluating all K=10 no-projector checkpoints (2,368 spikes) ===", flush=True)
    cache = SpikeCache(ROOT / "data/sim/drifting")
    sc = cache.sessions[cache.session_ids[0]]
    unit_ids = select_nested_units(cache, 10)
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    idx_all, y_all = lab["index"], np.asarray(lab["global_id"])
    keep = np.isin(y_all, unit_ids)
    wf = wf[keep]
    xy = xy[keep]
    mask = mask[keep]
    idx = idx_all[keep]
    y = y_all[keep]
    com = np.asarray(sc.loc_com).copy()
    com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
    L = com[idx]
    print(f"K=10 eval subset: N={len(y)} spikes, K={len(np.unique(y))} units", flush=True)

    results = {}
    for m in methods:
        results[m] = {}
        print(f"\n--- Method: {m} ---", flush=True)
        for dh in dh_list:
            s_list = []
            for s in (0, 1, 2):
                p = ckpt_dir(m, dh, s)
                if not (p / "encoder.pt").exists():
                    continue
                s_list.append(eval_one_k10(p, wf, xy, mask, y, L, "cuda"))
            if len(s_list) < 3:
                continue
            agg = aggregate_seeds(s_list)
            results[m][str(dh)] = agg
            print(
                f"[{m:8s}] dh={dh:3d} | outVar(raw/std)={100*agg['out_var_frac_raw_mean']:5.1f}%/{100*agg['out_var_frac_std_mean']:5.1f}% "
                f"| offDist(raw/std)={agg['off_dist_med_raw_mean']:.2f}/{agg['off_dist_med_std_mean']:.2f} "
                f"(overNN={agg['off_dist_over_nn_raw_mean']:.2f}/{agg['off_dist_over_nn_std_mean']:.2f}) "
                f"| HDB10={agg['hdb_p10_mean']:4.1f}±{agg['hdb_p10_std']:.1f} "
                f"HDBall={agg['hdb_all_mean']:4.1f}±{agg['hdb_all_std']:.1f} "
                f"HDBraw={agg['hdb_raw_mean']:4.1f} r(h)={agg['r_h_mean']:4.1f}",
                flush=True,
            )

    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full summary -> {out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single-vicreg", action="store_true")
    ap.add_argument("--dh", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    if args.single_vicreg:
        run_single_vicreg(args)
        return

    dh_list = [8, 16, 32, 64, 128]
    methods = ["vicreg", "specvar", "specgate"]
    out_json = ROOT / "runs/k10_noproj_dose_response.json"
    if args.eval_only:
        run_eval_all(out_json, dh_list, methods)
        return

    t0 = time.time()
    jobs = []
    for dh in dh_list:
        for m in methods:
            for s in (0, 1, 2):
                out_dir, cmd = build_train_cmd(m, dh, s, workers=args.workers)
                if (out_dir / "encoder.pt").exists():
                    print(f"[SKIP] {m:8s} dh={dh:3d} s={s}", flush=True)
                else:
                    jobs.append((m, dh, s, out_dir, cmd))

    total_jobs = len(jobs)
    print(f"=== Launching {total_jobs} K=10 no-proj jobs (parallel={args.parallel}) on GPU 7 ===", flush=True)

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
        m, dh, s, out_dir, cmd = job
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "train.log"
        jt0 = time.time()
        with lock:
            print(f"[START] {m:8s} dh={dh:3d} s={s} -> {out_dir.name}", flush=True)
        with open(log_path, "w") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=sub_env)
        dt = time.time() - jt0
        with lock:
            done_cnt += 1
            elapsed = (time.time() - t0) / 60.0
            eta = (elapsed / done_cnt) * (total_jobs - done_cnt) if done_cnt > 0 else 0.0
            status = "OK" if proc.returncode == 0 else f"FAIL(rc={proc.returncode})"
            print(
                f"[{status}] ({done_cnt:2d}/{total_jobs}) {m:8s} dh={dh:3d} s={s} "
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

    run_eval_all(out_json, dh_list, methods)
    print(f"\nALL DONE in {(time.time() - t0)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
