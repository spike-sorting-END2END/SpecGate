"""
Location features without retraining the encoder (drifting session, frozen VICReg encoders).

Question: the learned embedding is fixed; how much does the clustering gain from
  (a) a better location estimate      : COM (x, y)  ->  monopole fit (x, y, z)
  (b) drift correction                : loc_y - d(t), d(t) rigid, estimated from the data
                                        (DREDge-like histogram registration) or the true d(t)
  (c) block scale alignment           : each block standardised (current `combine`)
                                        vs each block divided by its within-cluster std
                                        (clusters from a first HDBSCAN pass, unsupervised)
Upper references: true d(t) (oracle drift) and the GT 3D location.

Usage:  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 python scripts/exp_loc_features.py
"""
from __future__ import annotations

import json
import warnings
warnings.filterwarnings("ignore")
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from specgate import evaluate as ev  # noqa: E402
from specgate.evaluate import collect_views, embed, knn_accuracy  # noqa: E402
from specgate.data import SpikeCache, EvalSpikeDataset  # noqa: E402
from specgate.train import load_encoder  # noqa: E402

FS = 30000.0


# --------------------------------------------------------------------------
# Rigid drift estimate: register per-time-bin depth histograms (DREDge-like, simplified)
# --------------------------------------------------------------------------
def estimate_drift(y, amp, frame, bin_s=4.0, dy=1.0, max_shift=40, n_iter=5, smooth_bins=1.0):
    """Returns d(t) per spike (um). Histogram of y weighted by log amplitude per time bin;
    each bin is shifted to best match the (iteratively updated) mean histogram."""
    t = frame / FS
    tb = np.floor((t - t.min()) / bin_s).astype(int)
    nb = tb.max() + 1
    edges = np.arange(y.min() - max_shift - 5, y.max() + max_shift + 5, dy)
    w = np.log1p(np.maximum(amp, 0))
    H = np.stack([np.histogram(y[tb == b], edges, weights=w[tb == b])[0] for b in range(nb)])
    H = gaussian_filter1d(H.astype(float), 2.0, axis=1)
    shifts = np.arange(-max_shift, max_shift + 1)
    d = np.zeros(nb)
    for _ in range(n_iter):
        ref = np.mean([np.roll(H[b], -int(round(d[b] / dy))) for b in range(nb)], 0)
        for b in range(nb):
            cc = [np.dot(np.roll(H[b], -s), ref) for s in shifts]
            d[b] = shifts[int(np.argmax(cc))] * dy
        d = gaussian_filter1d(d, smooth_bins) if smooth_bins else d
        d -= np.median(d)
    return d[tb]


# --------------------------------------------------------------------------
# Feature assembly
# --------------------------------------------------------------------------
def emb_block(Z, n=10):
    Z = StandardScaler().fit_transform(Z)
    return StandardScaler().fit_transform(PCA(n, random_state=0).fit_transform(Z))


def within_std(X, lab):
    """sqrt(mean within-cluster variance) over clustered points (noise excluded)."""
    m = lab >= 0
    if m.sum() == 0:
        return X.std()
    v = 0.0
    for c in np.unique(lab[m]):
        Xi = X[lab == c]
        v += ((Xi - Xi.mean(0)) ** 2).sum()
    return np.sqrt(v / (m.sum() * X.shape[1]))


def assemble(E, L, scale):
    """E: embedding block (already PCA-10 standardised). L: raw location (um)."""
    if L is None:
        return E
    if scale == "std":                         # current pipeline: every dim unit variance
        return np.concatenate([E, StandardScaler().fit_transform(L)], 1)
    if scale == "within":                      # each block / its within-cluster std
        X0 = np.concatenate([E, StandardScaler().fit_transform(L)], 1)
        lab = HDBSCAN(min_cluster_size=20).fit_predict(X0)
        Lc = L - L.mean(0)                     # isotropic: keep um geometry between x, y, z
        return np.concatenate([E / within_std(E, lab), Lc / within_std(Lc, lab)], 1)
    raise ValueError(scale)


def clustering_metrics(X, y, scale):
    """evaluate.clustering_metrics standardises every dim, which would undo the block scaling;
    skip that step for the 'within' features (already in common units)."""
    if scale == "within":
        orig = ev.StandardScaler
        class _Id:
            def fit_transform(self, X): return X
        ev.StandardScaler = _Id
        try:
            return ev.clustering_metrics(X, y)
        finally:
            ev.StandardScaler = orig
    return ev.clustering_metrics(X, y)


def main():
    cache = SpikeCache(ROOT / "data" / "sim" / "drifting")
    sc = cache.sessions[cache.session_ids[0]]
    ds = EvalSpikeDataset(cache, origin="com")
    wf, xy, mask, lab = collect_views(ds, max_n=20000)
    idx, y, frame = lab["index"], lab["global_id"], lab["frame"]
    q80, q30 = np.quantile(frame, [0.8, 0.3])
    ref, qry, ref_early = frame < q80, frame >= q80, frame < q30

    # locations, all spikes of the session (drift is estimated on all of them)
    com = np.asarray(sc.loc_com)
    mono = np.asarray(sc.loc_mono)[:, :3].copy()
    amp = np.asarray(np.load(Path(sc.folder) / "amp.npy")) if not hasattr(sc, "amp") else np.asarray(sc.amp)
    gt = np.asarray(sc.gt_loc)
    gid_all, fr_all = np.asarray(sc.global_id), np.asarray(sc.frame)
    mu = {u: gt[gid_all == u].mean(0) for u in np.unique(gid_all)}
    d_true = (gt - np.stack([mu[u] for u in gid_all]))[:, 1]
    d_est = estimate_drift(mono[:, 1], amp, fr_all)
    d_est_com = estimate_drift(com[:, 1], amp, fr_all)
    drift_err = dict(mono=float(np.sqrt(np.mean((d_est - d_true - np.mean(d_est - d_true)) ** 2))),
                     com=float(np.sqrt(np.mean((d_est_com - d_true - np.mean(d_est_com - d_true)) ** 2))),
                     true_std=float(d_true.std()))
    print("drift RMSE (um):", drift_err, flush=True)

    def reg(L, d):
        L = L.copy(); L[:, 1] -= d; return L

    locs = {
        "none": None,
        "com": com,
        "mono": mono,
        "com_reg": reg(com, d_est_com),
        "mono_reg": reg(mono, d_est),
        "mono_xy": mono[:, :2],
        "mono_xy_reg": reg(mono[:, :2], d_est),
        "mono_reg_oracle": reg(mono, d_true),
        "gt_loc_reg": reg(gt, d_true),          # upper bound: true position, true drift removed
    }
    locs = {k: (None if v is None else v[idx]) for k, v in locs.items()}

    runs = sorted((ROOT / "stageA" / "runs").glob("vicreg_com_neuron_s[0-4]_cmp6"))
    out = {"drift_rmse": drift_err, "seeds": {}}
    for run in runs:
        enc, _ = load_encoder(str(run / "encoder.pt"), "cuda")
        E = emb_block(embed(enc, wf, xy, mask, "cuda"))
        res = {}
        # location only (no embedding) as a reference
        for lname, L in locs.items():
            for scale in (["std"] if L is None else ["std", "within"]):
                X = assemble(E, L, scale)
                r = dict(knn_xtime=knn_accuracy(X[ref_early], y[ref_early], X[qry], y[qry]))
                r.update(clustering_metrics(X, y, scale))
                res[f"{lname}|{scale}"] = r
                print(f"{run.name} {lname:16s} {scale:6s} xknn {r['knn_xtime']:.3f} "
                      f"ari {r['hdbscan_ari']:.3f} ncl {r['hdbscan_nclusters']:3d} "
                      f"noise {r['hdbscan_noise_frac']:.3f} gmm {r['gmm_ari']:.3f}", flush=True)
        for lname in ("mono_xy_reg", "mono_reg", "gt_loc_reg"):   # location alone
            X = StandardScaler().fit_transform(locs[lname])
            r = clustering_metrics(X, y, 'std')
            res[f"{lname}_only|std"] = r
            print(f"{run.name} {lname+'_only':16s} ari {r['hdbscan_ari']:.3f} noise {r['hdbscan_noise_frac']:.3f}")
        out["seeds"][run.name] = res
        (ROOT / "stageA" / "analysis" / "loc_features.json").write_text(json.dumps(out, indent=2, default=float))

    # summary
    keys = list(next(iter(out["seeds"].values())).keys())
    print("\nmean over seeds")
    for k in keys:
        rs = [s[k] for s in out["seeds"].values()]
        f = lambda m: (np.mean([r[m] for r in rs]), np.std([r[m] for r in rs]))
        print(f"{k:26s} ari {f('hdbscan_ari')[0]:.3f}±{f('hdbscan_ari')[1]:.3f} "
              f"ncl {f('hdbscan_nclusters')[0]:5.1f} noise {f('hdbscan_noise_frac')[0]:.3f} "
              f"gmm {f('gmm_ari')[0]:.3f}" + (f" xknn {f('knn_xtime')[0]:.3f}" if 'knn_xtime' in rs[0] else ""))


if __name__ == "__main__":
    main()
