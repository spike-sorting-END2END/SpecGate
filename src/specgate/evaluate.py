"""
Stage A evaluation (single session): does a representation separate GT units,
is it robust to noise, and does it survive drift?

Feature sets compared
  pca        classic spike-sorting features in absolute channel space (temporal PCA per
             channel -> PCA), Kilosort-like; encodes position, hence drift-sensitive
  pca+loc    + estimated absolute location
  emb        learned embedding (teacher encoder)
  emb+loc    + estimated absolute location

Metrics
  knn          5-NN accuracy, reference = early spikes, query = held-out late spikes
  knn_xtime    same, but reference only from the first 30% of the session, query from the
               last 20%: the largest time gap -> most drift between reference and query
  hdbscan_*    unsupervised clustering (no number of units given): per-unit accuracy after
               Hungarian matching (SpikeInterface-style TP / (TP + FN + FP)), ARI, n clusters
  gmm_*        GMM with the TRUE number of units (oracle K): separability upper reference
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------------------------------
# Feature extraction
# --------------------------------------------------------------------------
def collect_views(dataset, max_n=None, seed=0):
    """Un-augmented views + labels from an EvalSpikeDataset (numpy, padded)."""
    from .views import collate
    idx = np.arange(len(dataset))
    if max_n is not None and len(idx) > max_n:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_n, replace=False))
    items = [dataset[int(k)] for k in idx]
    wf, xy, mask = collate([it["view"] for it in items], dataset.C_global)
    lab = {k: np.array([it[k] for it in items]) for k in ("global_id", "session", "frame", "index")}
    return wf, xy, mask, lab


def embed(encoder, wf, xy, mask, device="cpu", batch=1024):
    import torch
    encoder.eval().to(device)
    out = []
    with torch.no_grad():
        for s in range(0, len(wf), batch):
            h = encoder(torch.from_numpy(wf[s:s + batch]).to(device),
                        torch.from_numpy(xy[s:s + batch]).to(device),
                        torch.from_numpy(mask[s:s + batch]).to(device))
            out.append(h.cpu().numpy())
    return np.concatenate(out)


def pca_features(cache_session, index, fit_mask, n_temporal=3, n=10):
    """Classic spike-sorting baseline in ABSOLUTE channel space (Kilosort-like):
    temporal PCA (fit on peak-channel waveforms) applied to every channel around the spike,
    scattered into a [n_channels * n_temporal] vector, then PCA to n dims.
    Encodes waveform shape AND position on the probe, so it is drift-sensitive by design."""
    sc = cache_session
    J, T = sc.info["jitter"], sc.info["T"]
    W = np.asarray(sc.wf[np.sort(index)], np.float32)
    W = W[np.argsort(np.argsort(index))][:, J:J + T]          # back to the order of `index`
    ch = np.asarray(sc.chan_idx)[index]
    nch = np.asarray(sc.n_ch)[index]
    peak = np.asarray(sc.peak_ch)[index]
    pk_col = np.array([np.where(ch[i] == peak[i])[0][0] for i in range(len(index))])
    tpca = PCA(n_temporal, random_state=0).fit(W[np.arange(len(W)), :, pk_col][fit_mask])
    nC = len(sc.channel_locations)
    F = np.zeros((len(W), nC * n_temporal), np.float32)
    for i in range(len(W)):
        c = ch[i, :nch[i]]
        F[i, (c[:, None] * n_temporal + np.arange(n_temporal)).ravel()] = \
            tpca.transform(W[i, :, :nch[i]].T).ravel()
    return PCA(n, random_state=0).fit(F[fit_mask]).transform(F)


def location_features(cache_session, index, estimator="mono"):
    loc = cache_session.abs_location(estimator)[index]
    if estimator == "mono":
        z = np.asarray(cache_session.loc_mono)[index, 2:3]
        z = np.where(np.isfinite(z), z, np.nanmedian(z))      # failed fits fall back to COM, z = NaN
        loc = np.concatenate([loc, z], 1)
    return loc


def combine(*blocks, max_dims=10):
    """Each block -> PCA to <= max_dims and standardise, then concatenate, so a 3-d location
    block is not drowned by a 128-d embedding."""
    out = []
    for b in blocks:
        b = StandardScaler().fit_transform(b)
        if b.shape[1] > max_dims:
            b = StandardScaler().fit_transform(PCA(max_dims, random_state=0).fit_transform(b))
        out.append(b)
    return np.concatenate(out, 1)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def knn_accuracy(Z_ref, y_ref, Z_q, y_q, k=5, chunk=4096):
    A = Z_ref / (np.linalg.norm(Z_ref, axis=1, keepdims=True) + 1e-8)
    correct = 0
    for s in range(0, len(Z_q), chunk):
        q = Z_q[s:s + chunk]
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
        nn_idx = np.argpartition(-(q @ A.T), k, axis=1)[:, :k]
        votes = y_ref[nn_idx]
        pred = np.array([np.bincount(v).argmax() for v in votes])
        correct += (pred == y_q[s:s + chunk]).sum()
    return correct / len(Z_q)


def unit_accuracy(y_true, y_pred):
    """Hungarian-matched per-unit accuracy (noise label -1 counts as a miss)."""
    gt_units = np.unique(y_true)
    cl = np.unique(y_pred[y_pred >= 0])
    if len(cl) == 0:
        return np.zeros(len(gt_units))
    C = np.zeros((len(gt_units), len(cl)))
    gi = {g: i for i, g in enumerate(gt_units)}
    ci = {c: j for j, c in enumerate(cl)}
    for t, p in zip(y_true, y_pred):
        if p >= 0:
            C[gi[t], ci[p]] += 1
    n_gt = np.array([(y_true == g).sum() for g in gt_units])
    n_cl = np.array([(y_pred == c).sum() for c in cl])
    r, c = linear_sum_assignment(-C)
    acc = np.zeros(len(gt_units))
    acc[r] = C[r, c] / (n_gt[r] + n_cl[c] - C[r, c])
    return acc


def clustering_metrics(X, y, min_cluster_size=20, seed=0):
    X = StandardScaler().fit_transform(X)
    out = {}
    lab = HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(X)
    acc = unit_accuracy(y, lab)
    out.update(hdbscan_acc=acc.mean(), hdbscan_units_ge80=int((acc >= 0.8).sum()),
               hdbscan_ari=adjusted_rand_score(y, lab), hdbscan_nclusters=int(lab.max() + 1),
               hdbscan_noise_frac=float((lab < 0).mean()))
    K = len(np.unique(y))
    lab = GaussianMixture(K, covariance_type="full", random_state=seed, reg_covar=1e-4).fit_predict(X)
    acc = unit_accuracy(y, lab)
    out.update(gmm_acc=acc.mean(), gmm_units_ge80=int((acc >= 0.8).sum()),
               gmm_ari=adjusted_rand_score(y, lab))
    out["n_units"] = K
    return out


# --------------------------------------------------------------------------
# One condition (e.g. static or drifting)
# --------------------------------------------------------------------------
def evaluate_condition(cache, encoder=None, origin="mono", loc_estimator=None,
                       device="cpu", max_spikes=20000, verbose=True):
    """cache: SpikeCache with ONE session. Returns {feature_set: metrics}."""
    from .data import EvalSpikeDataset
    loc_estimator = loc_estimator or origin
    ds = EvalSpikeDataset(cache, origin=origin)
    wf, xy, mask, lab = collect_views(ds, max_n=max_spikes)
    y, frame = lab["global_id"], lab["frame"]
    sc = cache.sessions[cache.session_ids[0]]

    q_lo, q_80, q_30 = np.quantile(frame, [0.0, 0.8, 0.3])
    ref = frame < q_80                      # same split as training (0-80% train period)
    qry = frame >= q_80
    ref_early = frame < q_30

    feats = {"pca": pca_features(sc, lab["index"], ref)}
    loc = location_features(sc, lab["index"], loc_estimator)
    feats["pca+loc"] = combine(feats["pca"], loc)
    if encoder is not None:
        feats["emb"] = embed(encoder, wf, xy, mask, device)
        feats["emb+loc"] = combine(feats["emb"], loc)

    results = {}
    for name, X in feats.items():
        r = dict(knn=knn_accuracy(X[ref], y[ref], X[qry], y[qry]),
                 knn_xtime=knn_accuracy(X[ref_early], y[ref_early], X[qry], y[qry]))
        r.update(clustering_metrics(X if name.endswith("loc") else combine(X, max_dims=10), y))
        results[name] = r
        if verbose:
            print(f"    {name:8s} knn {r['knn']:.3f}  knn_xtime {r['knn_xtime']:.3f}  "
                  f"hdbscan acc {r['hdbscan_acc']:.3f} ({r['hdbscan_units_ge80']}/{r['n_units']} units >=0.8, "
                  f"{r['hdbscan_nclusters']} clusters)  gmm acc {r['gmm_acc']:.3f}")
    return results


def print_table(all_results):
    """all_results: {condition: {feature_set: metrics}}"""
    keys = ["knn", "knn_xtime", "hdbscan_acc", "hdbscan_units_ge80", "gmm_acc"]
    print(f"\n{'condition':10s} {'features':9s} " + " ".join(f"{k:>18s}" for k in keys))
    for cond, res in all_results.items():
        for feat, r in res.items():
            print(f"{cond:10s} {feat:9s} " + " ".join(f"{float(r[k]):18.3f}" for k in keys))
    conds = list(all_results)
    if len(conds) == 2:
        a, b = conds
        print(f"\ndrift robustness ({b} - {a}):")
        for feat in all_results[a]:
            d = {k: float(all_results[b][feat][k]) - float(all_results[a][feat][k]) for k in keys[:3] + ["gmm_acc"]}
            print(f"  {feat:9s} " + "  ".join(f"{k} {v:+.3f}" for k, v in d.items()))
