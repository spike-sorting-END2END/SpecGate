"""
Evaluation protocol of the paper: units recovered with accuracy >= 0.8 (clusters matched to units with the
Hungarian algorithm, accuracy = TP / (TP + FN + FP), noise points counted as misses), with K unknown (HDBSCAN at
its default setting and best of 18 settings, the latter chosen with labels as an upper bound) and with K given
(Gaussian mixture, k-means); and the linear probe.
"""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .evaluate import unit_accuracy

SWEEP = [(mcs, ms) for mcs in (10, 20, 40) for ms in (1, 3, 5, 10, 20, None)]
DEFAULT = (20, None)


def units_recovered(y, labels, threshold=0.8):
    """Number of ground-truth units recovered with accuracy >= threshold."""
    return int((unit_accuracy(np.asarray(y), np.asarray(labels)) >= threshold).sum())


def _one_setting(X, y, mcs, ms):
    lab = HDBSCAN(min_cluster_size=mcs, min_samples=ms).fit_predict(X)
    m = lab >= 0
    acc = unit_accuracy(y, lab)
    return dict(mcs=mcs, ms=ms, coverage=float(m.mean()), n_clusters=int(len(np.unique(lab[m]))),
                ari_all=float(adjusted_rand_score(y, lab)), units_ge80=int((acc >= 0.8).sum()))


def hdbscan_units(X, y, sweep=True, n_jobs=18):
    """Units recovered by HDBSCAN at the default setting and (sweep=True) at the best of 18 settings."""
    y = np.asarray(y)
    if not sweep:
        return dict(default=_one_setting(X, y, *DEFAULT)["units_ge80"])
    rows = Parallel(n_jobs=n_jobs)(delayed(_one_setting)(X, y, mcs, ms) for mcs, ms in SWEEP)
    d = next(r for r in rows if (r["mcs"], r["ms"]) == DEFAULT)
    return dict(default=d["units_ge80"], best=max(r["units_ge80"] for r in rows), sweep=rows)


def kmeans_units(X, y, seed=0):
    """Units recovered by k-means given the true K (n_init 10)."""
    y = np.asarray(y)
    return units_recovered(y, KMeans(len(np.unique(y)), n_init=10, random_state=seed).fit_predict(X))


def gmm_units(X, y, seed=0):
    """Units recovered by a full-covariance Gaussian mixture given the true K."""
    y = np.asarray(y)
    return units_recovered(y, GaussianMixture(len(np.unique(y)), covariance_type="full",
                                              random_state=seed).fit(X).predict(X))


def linear_probe(h, y, seed=0):
    """Logistic regression on standardised h, trained on a random half of every unit's spikes."""
    h, y = np.asarray(h, np.float64), np.asarray(y)
    rng = np.random.default_rng(seed)
    tr = np.zeros(len(y), bool)
    for u in np.unique(y):
        i = np.flatnonzero(y == u)
        tr[rng.permutation(i)[: len(i) // 2]] = True
    Xs = StandardScaler().fit_transform(h)
    return float(LogisticRegression(max_iter=3000).fit(Xs[tr], y[tr]).score(Xs[~tr], y[~tr]))
