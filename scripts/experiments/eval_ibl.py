"""
Evaluate representations on the IBL test split (data/ibl/session_02: 400 units x 200 spikes).

Protocols
  P1 CEED (Vishnubhotla et al. 2023, notebooks/paper_experiments.ipynb): the 10 fixed test units,
     GMM(10, full) with random_state 0..99, mean ARI.
  P2 HuiduRep (arXiv:2507.17224, validate.ipynb): 100 draws (random.seed(i)) of 10 or 15 units,
     GMM(K, full) fitted n_gmm times per draw, mean ARI per draw; mean +- SEM over draws.
  P3 K sweep (ours): K in 10..400 random units, 10 draws: GMM(K) ARI (K given) and HDBSCAN (K unknown)
     ARI over all spikes and units with accuracy >= 0.8.
  P4 all 400 units, K unknown (ours, as on the simulation): 18-setting HDBSCAN sweep, units >= 0.8,
     AUC of the coverage-ARI frontier; embedding alone and + location block (iter3, knn).
Every representation is clustered in the same space: std -> PCA-10 (no-op for <= 10 dims).

Representations
  runs   data/ibl_runs/<name>/encoder.pt       (ours; embedded here)
  ext    data/ibl/emb_<name>.npy               (CEED, HuiduRep; same spike order as session_02)

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 python scripts/ibl/eval_ibl.py [names ...]
Output: stageA/analysis/ibl_eval.json (one entry per name; existing entries are kept)
"""
from __future__ import annotations

import fcntl
import json
import random
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments")); sys.path.insert(0, str(ROOT / "scripts"))
from specgate.evaluate import collect_views, embed, unit_accuracy  # noqa: E402
from exp_fair_eval import std_pca, build, evaluate_features  # noqa: E402
from specgate.data import SpikeCache, EvalSpikeDataset  # noqa: E402
from specgate.train import load_encoder  # noqa: E402

CACHE = ROOT / "data" / "ibl"
RUNS = ROOT / "stageA" / "ibl_runs"
OUT = ROOT / "stageA" / "analysis" / "ibl_eval.json"
CEED_UNITS = [11, 13, 16, 69, 84, 89, 277, 267, 332, 343]
KS = [10, 20, 50, 100, 200, 400]


def gmm_ari(X, y, k, seed):
    try:
        g = GaussianMixture(k, covariance_type="full", random_state=seed, max_iter=100).fit(X)
    except ValueError:      # collapsed points (e.g. SimSort's batch-SVD embeddings): retry with more regularisation
        g = GaussianMixture(k, covariance_type="full", random_state=seed, max_iter=100, reg_covar=1e-3).fit(X)
    return adjusted_rand_score(y, g.predict(X))


def subset(y, units):
    return np.where(np.isin(y, units))[0]


def p1(E, y):
    i = subset(y, CEED_UNITS)
    X, yy = std_pca(E[i]), y[i]
    a = Parallel(n_jobs=20)(delayed(gmm_ari)(X, yy, 10, s) for s in range(100))
    lab = HDBSCAN(min_cluster_size=20, min_samples=20).fit_predict(X)
    return dict(gmm_ari=float(np.mean(a)), gmm_ari_std=float(np.std(a)),
                hdbscan_ari=float(adjusted_rand_score(yy, lab)))


def p2_draw(E, y, k, d, n_gmm):
    labels = np.unique(y)
    random.seed(d)
    units = labels[random.sample(range(len(labels)), k)]
    i = subset(y, units)
    X, yy = std_pca(E[i]), y[i]
    g = float(np.mean([gmm_ari(X, yy, k, s) for s in range(n_gmm)]))
    lab = HDBSCAN(min_cluster_size=20).fit_predict(X)
    return g, float(adjusted_rand_score(yy, lab))


def p2(E, y, k, n_draws=100, n_gmm=10):
    r = np.array(Parallel(n_jobs=20)(delayed(p2_draw)(E, y, k, d, n_gmm) for d in range(n_draws)))
    sem = lambda v: float(v.std(ddof=1) / np.sqrt(len(v)))
    return dict(gmm_ari=float(r[:, 0].mean()), gmm_ari_sem=sem(r[:, 0]),
                hdbscan_ari=float(r[:, 1].mean()), hdbscan_ari_sem=sem(r[:, 1]))


def p3_draw(E, L, y, k, d, how):
    rng = np.random.default_rng(1000 + d)
    units = rng.choice(np.unique(y), k, replace=False)
    i = subset(y, units)
    X = build(std_pca(E[i]), L[i], how)
    yy = y[i]
    lab = HDBSCAN(min_cluster_size=20).fit_predict(X)
    acc = unit_accuracy(yy, lab)
    g = gmm_ari(X, yy, k, 0) if k <= 100 else np.nan        # full-covariance GMM(K) is slow for large K
    return g, adjusted_rand_score(yy, lab), (acc >= 0.8).mean()


def p3(E, L, y, how):
    out = {}
    for k in KS:
        nd = 10 if k < 400 else 1
        r = np.array(Parallel(n_jobs=10)(delayed(p3_draw)(E, L, y, k, d, how) for d in range(nd)))
        out[k] = dict(gmm_ari=float(np.nanmean(r[:, 0])) if k <= 100 else None,
                      hdbscan_ari=float(r[:, 1].mean()), frac_units_ge80=float(r[:, 2].mean()))
    return out


def representations(names):
    ds = EvalSpikeDataset(SpikeCache(CACHE, sessions=[2]), origin="com")
    views = None
    for n in names:
        f = CACHE / f"emb_{n}.npy"
        if f.exists():
            yield n, np.load(f)
            continue
        if views is None:
            views = collect_views(ds)
        wf, xy, mask, _ = views
        enc, _ = load_encoder(str(RUNS / n / "encoder.pt"), "cuda")
        yield n, embed(enc, wf, xy, mask, "cuda")


def main():
    sc = SpikeCache(CACHE, sessions=[2]).sessions[2]
    y = np.asarray(sc.global_id)
    L = np.asarray(sc.loc_com, np.float32)
    names = sys.argv[1:] or sorted(p.name for p in RUNS.iterdir() if (p / "encoder.pt").exists())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lock = open(OUT.with_suffix(".lock"), "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for n, E in representations([n for n in names if n not in out]):
        assert len(E) == len(y), (n, E.shape)
        r = dict(p1=p1(E, y), p2_10=p2(E, y, 10), p2_15=p2(E, y, 15))
        Ep = std_pca(E)
        for how in ("base", "loc_iter3", "loc_knn"):
            r[f"p4_{how}"] = evaluate_features(build(Ep, L, how), y)["summary"]
            r[f"p3_{how}"] = p3(E, L, y, how) if how != "loc_knn" else None
        out[n] = r
        OUT.write_text(json.dumps(out, indent=1, default=float))
        s = lambda h: r[f"p4_{h}"]
        print(f"{n:28s} P1 GMM {r['p1']['gmm_ari']:.3f} HDB {r['p1']['hdbscan_ari']:.3f} | "
              f"P2-10 {r['p2_10']['gmm_ari']:.3f}+-{r['p2_10']['gmm_ari_sem']:.3f} "
              f"P2-15 {r['p2_15']['gmm_ari']:.3f} | P4 units emb {s('base')['units_ge80_default']}/"
              f"{s('base')['units_ge80_best']} AUC {s('base')['auc']:.3f} | +loc iter3 "
              f"{s('loc_iter3')['units_ge80_default']}/{s('loc_iter3')['units_ge80_best']} knn "
              f"{s('loc_knn')['units_ge80_default']}/{s('loc_knn')['units_ge80_best']}", flush=True)


if __name__ == "__main__":
    main()
