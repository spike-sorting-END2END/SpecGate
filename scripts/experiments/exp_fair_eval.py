"""
Fair clustering evaluation (drifting session, frozen encoders, cmp6 / com origin / neuron frame, 5 seeds).

Why: the reported HDBSCAN ARI counts noise (-1) as one class, so a method that labels fewer
points as noise wins even when its clusters are less pure (VICReg vs LeJEPA / DINO).

Protocol
  features   pca (classic, absolute channel space) and 7 SSL encoders; each as
               base         embedding PCA-10, standardised (current pipeline)
               loc_within   + drift-registered COM location, blocks scaled by within-cluster std
                            from ONE unsupervised HDBSCAN pass (no GT labels)
               loc_iter3    same, scales re-estimated over 3 rounds of HDBSCAN
               loc_knn      same, scales from the median 10-NN distance per block (no clustering)
  sweep      HDBSCAN min_cluster_size x min_samples (18 settings)
  metrics    per setting: coverage (fraction not noise), ARI on non-noise points, ARI with noise
             as a class, per-unit accuracy (Hungarian, TP/(TP+FN+FP), noise = miss) and the
             number of units with accuracy >= 0.8
  summary    ARI@cov90 : best non-noise ARI among settings with coverage >= 0.9
             AUC       : area under the coverage-ARI Pareto frontier over coverage [0.5, 1], / 0.5
             units>=0.8: at the default setting (mcs 20) and best over the sweep
Merge diagnosis (VICReg / DINO / LeJEPA, loc_within, default HDBSCAN): every unit with
accuracy < 0.8 is classified as merged / noise / split; merged pairs get GT 3-D distance,
spatial-template cosine and peak-channel shape cosine.

Usage:  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 python scripts/exp_fair_eval.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments")); sys.path.insert(0, str(ROOT / "scripts"))
from specgate.evaluate import collect_views, embed, pca_features, unit_accuracy  # noqa: E402
from exp_loc_features import estimate_drift, within_std  # noqa: E402
from specgate.data import SpikeCache, EvalSpikeDataset  # noqa: E402
from specgate.train import load_encoder  # noqa: E402

METHODS = ["vicreg", "lejepa", "dino-sk", "dino", "simclr", "dcl", "dinov2", "vicreg-weak",
           "mocov3", "simclr-oracle", "simclr-tau0.05", "simclr-tau0.2", "simclr-tau0.5",
           "vicreg-locallarge", "vicreg-mild",
           "localejepa-K1", "localejepa-K4", "localejepa-K16", "localejepa-K16-b1024"]
RUN = {m: (m, "cmp6") for m in METHODS}
RUN["vicreg-weak"] = ("vicreg", "cmp6weak")      # weaker local-view augmentation (stage_a --aug-weak)
RUN["vicreg-locallarge"] = ("vicreg", "cmp6locL")  # 2x2 ablation: larger local views only (--aug-local-large)
RUN["vicreg-mild"] = ("vicreg", "cmp6mild")        # 2x2 ablation: milder drift / origin noise only (--aug-mild)
for _k in ("K1", "K4", "K16"):                     # LocaLeJEPA (stage_a --method localejepa --loca-k K)
    RUN[f"localejepa-{_k}"] = ("localejepa", f"cmp6loca{_k}")
RUN["localejepa-K16-b1024"] = ("localejepa", "cmp6locaK16b1024")   # + --batch-size 1024
# augmentation x objective (stage_a --aug-set nopos|ceed) and leave-one-out (stage_a --aug-drop X)
for _m, _t in (("vicreg", "cmp6"), ("lejepa", "cmp6"), ("dino", "cmp6"), ("simclr", "cmp6"), ("simclr-tau0.5", "cmp6tau05")):
    for _a in ("nopos", "ceed"):
        RUN[f"{_m}-aug{_a}"] = (_m.split("-")[0], f"{_t}aug{_a}")
        METHODS.append(f"{_m}-aug{_a}")
# the same without channel-coordinate input (stage_a --no-coords): full / nopos / ceed
for _m, _t in (("vicreg", "cmp6"), ("lejepa", "cmp6"), ("dino", "cmp6"), ("simclr", "cmp6"), ("simclr-tau0.5", "cmp6tau05")):
    for _a in ("", "augnopos", "augceed"):
        RUN[f"{_m}-nc{_a}"] = (_m.split("-")[0], f"{_t}nc{_a}")
        METHODS.append(f"{_m}-nc{_a}")
for _m in ("vicreg", "lejepa", "simclr"):
    for _d in ("drift", "originnoise", "noise", "amp", "jitter", "collision", "cropoffset"):
        RUN[f"{_m}-drop{_d}"] = (_m, f"cmp6drop{_d}")
        METHODS.append(f"{_m}-drop{_d}")
for _t in ("0.05", "0.2", "0.5"):                # SimCLR temperature sweep (tau = 0.1 is "simclr")
    RUN[f"simclr-tau{_t}"] = ("simclr", "cmp6tau" + _t.replace(".", ""))
for _l in ("0.01", "0.02", "0.1", "0.2", "0.5", "1.0"):   # SIGReg weight sweep (lambda = 0.05 is "lejepa")
    RUN[f"lejepa-lam{_l}"] = ("lejepa", "cmp6lam" + _l.replace(".", ""))
    METHODS.append(f"lejepa-lam{_l}")
# 3x longer training (stage_a --epochs 90): saturation check for the main comparison
for _m, _t in (("vicreg", "cmp6"), ("vicreg-weak", "cmp6weak"), ("lejepa", "cmp6"), ("dino", "cmp6"),
               ("simclr", "cmp6"), ("simclr-tau0.5", "cmp6tau05"), ("mocov3", "cmp6"), ("dcl", "cmp6")):
    RUN[f"{_m}-e90"] = (_m.split("-")[0], f"{_t}e90")
    METHODS.append(f"{_m}-e90")
# learning curves as separate runs (plan 2026-11-22 (a)): 3 and 10 epochs for every objective (warm-up
# min(2, 0.2 x epochs)), 270 epochs for every objective except MoCo v3 (saturation; LeJEPA, DINO and SimCLR
# added 2026-11-29, stageA/logs/curves_e270)
for _m, _t in (("vicreg", "cmp6"), ("vicreg-weak", "cmp6weak"), ("lejepa", "cmp6"), ("dino", "cmp6"),
               ("simclr", "cmp6"), ("simclr-tau0.5", "cmp6tau05"), ("mocov3", "cmp6")):
    for _e in ((3, 10) if _m == "mocov3" else (3, 10, 270)):
        RUN[f"{_m}-e{_e}"] = (_m.split("-")[0], f"{_t}e{_e}")
        METHODS.append(f"{_m}-e{_e}")

# LeJEPA with the VICReg-LV views (stage_a --aug-weak; tab:cluster row "with larger local views", 3 seeds)
RUN["lejepa-weak"] = ("lejepa", "cmp6weak")
METHODS.append("lejepa-weak")

# Noise As Targets (stage_a --method nat --nat-targets K', VICReg-LV augmentations): one target per spike (N)
# or K' shared targets
for _k in ("N", "1000", "400", "100"):
    RUN[f"nat-{_k}"] = ("nat", f"nat{_k}")
    METHODS.append(f"nat-{_k}")
# where the loss terms act (stage_a --no-projector / --reg-on emb / --inv-on emb): noproj = both on h,
# regh = anti-collapse term on h and invariance on z, invh = invariance on h and anti-collapse term on z
for _m in ("vicreg", "lejepa"):
    for _c in ("noproj", "regh", "invh"):
        RUN[f"{_m}-{_c}"] = (_m, f"cmp6{_c}")
        METHODS.append(f"{_m}-{_c}")
RUN["nat-sup"] = ("fpr-sphere", "natsup")          # supervised NAT: one fixed sphere target per GT unit (labels)
METHODS.append("nat-sup")


def run_dir(meth, s):
    m_, tag = RUN[meth]
    return ROOT / "stageA" / "runs" / f"{m_}_com_neuron_s{s}_{tag}"


def seeds_of(meth):
    """Seeds whose encoder exists (3-seed ablations, runs still in the queue)."""
    return [s for s in range(5) if (run_dir(meth, s) / "stage_a_results.json").exists()]
FEATS = ("base", "loc_within", "loc_within_w2", "loc_iter3", "loc_knn")
AMP_BINS = [(5, 8), (8, 12), (12, 20), (20, 40), (40, np.inf)]
SWEEP = [(mcs, ms) for mcs in (10, 20, 40) for ms in (1, 3, 5, 10, 20, None)]
DEFAULT = (20, None)
OUT = ROOT / "stageA" / "analysis" / "fair_eval.json"


# ---------------------------------------------------------------- features
def std_pca(Z, n=10):
    Z = StandardScaler().fit_transform(Z)
    if Z.shape[1] > n:
        Z = PCA(n, random_state=0).fit_transform(Z)
    return StandardScaler().fit_transform(Z)


def knn_scale(B, k=10):
    d, _ = NearestNeighbors(n_neighbors=k + 1).fit(B).kneighbors(B)
    return np.median(d[:, -1]) / np.sqrt(B.shape[1])


def build(E, L, how):
    if how == "base":
        return E
    Lc = L - L.mean(0)
    if how == "loc_knn":
        return np.concatenate([E / knn_scale(E), Lc / knn_scale(Lc)], 1)
    X = np.concatenate([E, StandardScaler().fit_transform(L)], 1)
    w = 2.0 if how == "loc_within_w2" else 1.0       # relative weight of the location block
    for _ in range(3 if how == "loc_iter3" else 1):
        lab = HDBSCAN(min_cluster_size=20).fit_predict(X)
        X = np.concatenate([E / within_std(E, lab), w * Lc / within_std(Lc, lab)], 1)
    return X


# ---------------------------------------------------------------- metrics
def one_setting(X, y, mcs, ms):
    lab = HDBSCAN(min_cluster_size=mcs, min_samples=ms).fit_predict(X)
    m = lab >= 0
    acc = unit_accuracy(y, lab)
    return dict(mcs=mcs, ms=ms, coverage=float(m.mean()), n_clusters=int(len(np.unique(lab[m]))),
                ari_nonnoise=float(adjusted_rand_score(y[m], lab[m])) if m.sum() > 1 else 0.0,
                ari_all=float(adjusted_rand_score(y, lab)),
                acc_mean=float(acc.mean()), units_ge80=int((acc >= 0.8).sum()))


def summarise(rows):
    cov = np.array([r["coverage"] for r in rows]); ari = np.array([r["ari_nonnoise"] for r in rows])
    ok = cov >= 0.9
    o = np.argsort(-cov)
    front_c, front_a, best = [], [], 0.0
    for i in o:                                   # Pareto frontier: best ARI at >= this coverage
        best = max(best, ari[i]); front_c.append(cov[i]); front_a.append(best)
    grid = np.linspace(0.5, 1.0, 101)
    fa = np.array([max([a for c, a in zip(front_c, front_a) if c >= g], default=0.0) for g in grid])
    d = next(r for r in rows if (r["mcs"], r["ms"]) == DEFAULT)
    return dict(ari_at_cov90=float(ari[ok].max()) if ok.any() else 0.0, auc=float(fa.mean()),
                units_ge80_default=d["units_ge80"], units_ge80_best=max(r["units_ge80"] for r in rows),
                ari_all_default=d["ari_all"], ari_nonnoise_default=d["ari_nonnoise"],
                coverage_default=d["coverage"], n_clusters_default=d["n_clusters"])


def evaluate_features(X, y):
    rows = Parallel(n_jobs=18)(delayed(one_setting)(X, y, mcs, ms) for mcs, ms in SWEEP)
    lab = HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(X)    # per-unit accuracy at the default
    acc = unit_accuracy(y, lab)
    return dict(sweep=rows, summary=summarise(rows),
                unit_acc_default={str(int(u)): float(a) for u, a in zip(np.unique(y), acc)})


# ---------------------------------------------------------------- merge diagnosis
def unit_templates(sc, units, n_per=300, seed=0):
    rng = np.random.default_rng(seed)
    J, T = sc.info["jitter"], sc.info["T"]
    nC = len(sc.channel_locations)
    gid = np.asarray(sc.global_id)
    tmpl = {}
    for u in units:
        idx = np.where(gid == u)[0]
        idx = np.sort(rng.choice(idx, min(n_per, len(idx)), replace=False))
        W = np.asarray(sc.wf[idx], np.float32)[:, J:J + T]
        ch, nch = np.asarray(sc.chan_idx)[idx], np.asarray(sc.n_ch)[idx]
        acc, cnt = np.zeros((T, nC)), np.zeros(nC)
        for i in range(len(idx)):
            acc[:, ch[i, :nch[i]]] += W[i, :, :nch[i]]; cnt[ch[i, :nch[i]]] += 1
        tmpl[u] = acc / np.maximum(cnt, 1)
    return tmpl


def shape_cos(a, b, max_lag=2):
    pa, pb = a[:, np.argmax(np.ptp(a, 0))], b[:, np.argmax(np.ptp(b, 0))]
    pa, pb = pa / np.linalg.norm(pa), pb / np.linalg.norm(pb)
    return max(float(np.dot(np.roll(pa, s), pb)) for s in range(-max_lag, max_lag + 1))


def merge_diagnosis(X, y, tmpl, gt_mu, amp_u):
    lab = HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(X)
    acc = unit_accuracy(y, lab)
    units = np.unique(y)
    dom = {}                                      # cluster -> dominant unit
    for c in np.unique(lab[lab >= 0]):
        v, n = np.unique(y[lab == c], return_counts=True); dom[c] = v[np.argmax(n)]
    out = []
    for u, a in zip(units, acc):
        if a >= 0.8:
            continue
        lu = lab[y == u]
        noise = float((lu < 0).mean())
        if noise > 0.5:
            kind, partner = "noise", None
        else:
            c, n = np.unique(lu[lu >= 0], return_counts=True)
            main = c[np.argmax(n)]
            if dom[main] != u:
                kind, partner = "merged", int(dom[main])
            elif n.max() / n.sum() < 0.8:
                kind, partner = "split", None
            else:
                kind, partner = "low_acc", None     # own cluster, but polluted by others
                ys, ns = np.unique(y[lab == main], return_counts=True)
                others = [(k, m) for k, m in zip(ys, ns) if k != u]
                if others:
                    partner = int(max(others, key=lambda t: t[1])[0])
        r = dict(unit=int(u), acc=float(a), kind=kind, noise_frac=noise, amp=float(amp_u[u]),
                 partner=partner)
        if partner is not None:
            r.update(gt_dist=float(np.linalg.norm(gt_mu[u] - gt_mu[partner])),
                     tmpl_cos=float(np.sum(tmpl[u] * tmpl[partner]) /
                                    (np.linalg.norm(tmpl[u]) * np.linalg.norm(tmpl[partner]))),
                     shape_cos=shape_cos(tmpl[u], tmpl[partner]), partner_amp=float(amp_u[partner]))
        out.append(r)
    return out


# ---------------------------------------------------------------- main
def main():
    # several queued invocations share fair_eval.json: serialise them (the results file is read
    # only after the lock is held, so a later run adds to what the earlier one wrote)
    import fcntl
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lock = open(OUT.with_suffix(".lock"), "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    cache = SpikeCache(ROOT / "data" / "sim" / "drifting")
    sc = cache.sessions[cache.session_ids[0]]
    ds = EvalSpikeDataset(cache, origin="com")
    wf, xy, mask, lab = collect_views(ds, max_n=20000)
    idx, y, frame = lab["index"], lab["global_id"], lab["frame"]
    ref = frame < np.quantile(frame, 0.8)

    com = np.asarray(sc.loc_com).copy()
    amp_all = np.asarray(sc.amp)
    com[:, 1] -= estimate_drift(com[:, 1], amp_all, np.asarray(sc.frame))
    L = com[idx]

    gid_all, gt = np.asarray(sc.global_id), np.asarray(sc.gt_loc)
    units = np.unique(gid_all)
    gt_mu = {u: gt[gid_all == u].mean(0) for u in units}
    amp_u = {u: float(np.median(amp_all[gid_all == u])) for u in units}
    tmpl = unit_templates(sc, units)

    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    # external representations: zero-shot (emb_ceed*, emb_huidurep*) and retrained on our simulation
    # (emb_ceedsim_s<seed>, emb_huidurepsim_s<seed>), all aligned with eval_spikes.npz
    EXTERNAL = sorted(p.stem[4:] for p in (ROOT / "stageA" / "raw").glob("emb_*.npy"))
    if EXTERNAL:                                   # external embeddings must follow the same spike order
        assert np.array_equal(np.load(ROOT / "stageA" / "raw" / "eval_spikes.npz")["index"], idx)
    jobs = [("pca", None)] + [(m, s) for m in METHODS for s in seeds_of(m)] + [(n, None) for n in EXTERNAL]
    for meth, s in jobs:
        key = meth if s is None else f"{meth}_s{s}"
        if key in out:
            continue
        if meth == "pca":
            E = std_pca(pca_features(sc, idx, ref))
        elif meth in EXTERNAL:
            E = std_pca(np.load(ROOT / "stageA" / "raw" / f"emb_{meth}.npy"))
        else:
            enc, _ = load_encoder(str(run_dir(meth, s) / "encoder.pt"), "cuda")
            E = std_pca(embed(enc, wf, xy, mask, "cuda"))
        res = {}
        for how in FEATS:
            res[how] = evaluate_features(build(E, L, how), y)
            sm = res[how]["summary"]
            print(f"{key:10s} {how:10s} ARI@cov90 {sm['ari_at_cov90']:.3f} AUC {sm['auc']:.3f} "
                  f"units>=0.8 {sm['units_ge80_default']:3d}/{sm['units_ge80_best']:3d} "
                  f"default: ARI_all {sm['ari_all_default']:.3f} ARI_nn {sm['ari_nonnoise_default']:.3f} "
                  f"cov {sm['coverage_default']:.3f} ncl {sm['n_clusters_default']}", flush=True)
        res["merges"] = merge_diagnosis(build(E, L, "loc_within"), y, tmpl, gt_mu, amp_u)
        out[key] = res
        OUT.write_text(json.dumps(out, indent=1, default=float))

    # ------------------------------------------------ summary tables
    print("\n== mean over seeds ==")
    keys = ["ari_at_cov90", "auc", "units_ge80_default", "units_ge80_best", "ari_all_default",
            "ari_nonnoise_default", "coverage_default", "n_clusters_default"]
    print(f"{'method':11s} {'features':13s} " + " ".join(f"{k[:14]:>14s}" for k in keys))
    for meth in ["pca"] + [m for m in METHODS if seeds_of(m)] + EXTERNAL:
        ks = [meth] if meth in ["pca"] + EXTERNAL else [f"{meth}_s{s}" for s in seeds_of(meth)]
        ks = [k for k in ks if k in out]          # runs that finished after this evaluation started
        for how in FEATS:
            vals = [[out[k][how]["summary"][m] for k in ks] for m in keys]
            print(f"{meth:11s} {how:13s} " + " ".join(f"{np.mean(v):8.3f}±{np.std(v):5.3f}" for v in vals))

    print("\n== merge diagnosis (loc_within, default HDBSCAN) ==")
    loc_err = json.loads((ROOT / "stageA" / "localization.json").read_text())["drifting"]
    print("localization error (um):", loc_err)
    for meth in ["pca"] + [m for m in METHODS if seeds_of(m)] + EXTERNAL:
        ks = [meth] if meth in ["pca"] + EXTERNAL else [f"{meth}_s{s}" for s in seeds_of(meth)]
        ks = [k for k in ks if k in out]          # runs that finished after this evaluation started
        rs = [r for k in ks for r in out[k]["merges"]]
        n = len(ks)
        if n == 0:
            continue
        kinds = {kd: sum(r["kind"] == kd for r in rs) / n for kd in ("merged", "noise", "split", "low_acc")}
        mg = [r for r in rs if r.get("gt_dist") is not None]
        print(f"{meth:8s} units<0.8 per seed {len(rs)/n:5.1f}  " +
              " ".join(f"{k} {v:4.1f}" for k, v in kinds.items()))
        if mg:
            dist = np.array([r["gt_dist"] for r in mg]); sh = np.array([r["shape_cos"] for r in mg])
            tc = np.array([r["tmpl_cos"] for r in mg])
            print(f"         partner pairs: GT dist median {np.median(dist):.1f} um "
                  f"(<10: {np.mean(dist < 10):.2f}, 10-25: {np.mean((dist >= 10) & (dist < 25)):.2f}, "
                  f">=25: {np.mean(dist >= 25):.2f}); shape cos median {np.median(sh):.3f} "
                  f"(>0.95: {np.mean(sh > 0.95):.2f}); spatial template cos median {np.median(tc):.3f}")
            print(f"         amp of failing unit median {np.median([r['amp'] for r in mg]):.1f} "
                  f"vs all units {np.median(list(amp_u.values())):.1f}")
            near = dist < 25.0                     # ~ COM localization error (17.6 um) + margin
            similar = sh > 0.95
            print(f"         pairs per seed: near+similar shape {np.sum(near & similar)/n:4.1f} | "
                  f"near+different shape {np.sum(near & ~similar)/n:4.1f} | far {np.sum(~near)/n:4.1f}")

    # ------------------------------------------------ units >= 0.8 by unit amplitude (SNR)
    print("\n== units with accuracy >= 0.8 by unit amplitude (default HDBSCAN), mean over seeds ==")
    ua = np.array([amp_u[u] for u in units])
    print("bins (x noise sd): " + "  ".join(f"{lo}-{hi}: n={int(((ua >= lo) & (ua < hi)).sum())}" for lo, hi in AMP_BINS))
    for meth in ["pca"] + [m for m in METHODS if seeds_of(m)] + EXTERNAL:
        ks = [meth] if meth in ["pca"] + EXTERNAL else [f"{meth}_s{s}" for s in seeds_of(meth)]
        ks = [k for k in ks if k in out]          # runs that finished after this evaluation started
        for how in ("base", "loc_within", "loc_within_w2"):
            row = []
            for lo, hi in AMP_BINS:
                us = [u for u in units if lo <= amp_u[u] < hi]
                row.append(np.mean([sum(out[k][how]["unit_acc_default"][str(u)] >= 0.8 for u in us) for k in ks]) if us else 0)
            print(f"{meth:11s} {how:13s} " + "  ".join(f"{v:5.1f}" for v in row))


if __name__ == "__main__":
    main()
