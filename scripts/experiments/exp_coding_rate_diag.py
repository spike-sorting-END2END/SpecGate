"""
Diagnostic coding-rate reduction Delta R (Yu et al., NeurIPS 2020) of learned representations h,
computed with ground-truth unit labels as a diagnostic only (never used for training or clustering).

For features Z in R^{d x N} with unit-norm columns (standard MCR^2 convention):
  R(Z, eps)     = 0.5 * log det(I_d + (d / (N * eps^2)) * Z Z^T)
  R_c(Z, Pi, e) = sum_k (N_k / (2 N)) * log det(I_d + (d / (N_k * eps^2)) * Z_k Z_k^T)
  Delta R       = R(Z, eps) - R_c(Z, Pi, eps)

We compute (R, R_c, Delta R) on:
  - h_norm   : 128-d encoder output h, centred and L2-normalised per spike (MCR^2 convention)
  - h_raw_n  : 128-d encoder output h, L2-normalised per spike without centring
  - pca10_n  : standardised first 10 principal components of h (clustering space), L2-normalised
across eps in {0.1, 0.2, 0.5, 1.0}, plus Spearman / Kendall rank correlation with HDBSCAN units
and linear probe accuracy across all controlled-comparison objectives.

Usage:
  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=4 python scripts/exp_coding_rate_diag.py
Output: stageA/analysis/coding_rate_diag.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, kendalltau
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "experiments"):
    sys.path.insert(0, str(p))
from specgate.evaluate import collect_views, embed  # noqa: E402
from exp_fair_eval import std_pca, run_dir  # noqa: E402
from specgate.data import SpikeCache, EvalSpikeDataset  # noqa: E402
from specgate.train import load_encoder  # noqa: E402

OUT = ROOT / "stageA" / "analysis" / "coding_rate_diag.json"
EPS_LIST = [0.1, 0.2, 0.5, 1.0]

# Controlled comparison objectives (all share encoder & optimiser on sim drifting)
BASE_METHODS = [
    "simclr", "simclr-tau0.05", "simclr-tau0.2", "simclr-tau0.5",
    "mocov3", "dino", "dino-sk", "dinov2",
    "lejepa", "lejepa-lam0.01", "lejepa-lam0.02", "lejepa-lam0.1", "lejepa-lam0.2", "lejepa-lam0.5",
    "lejepa-weak", "vicreg", "vicreg-weak",
    "vicreg-noproj", "lejepa-noproj",
    "nat-N", "nat-1000", "nat-400", "nat-100", "nat-sup",
    "simclr-oracle",
]


def coding_rate(Z: np.ndarray, eps: float) -> float:
    """Z: [N, d] array (rows are samples). Returns 0.5 * log det(I_d + d / (N * eps^2) * Z^T Z)."""
    N, d = Z.shape
    cov = (d / (N * eps * eps)) * (Z.T @ Z)
    sign, logdet = np.linalg.slogdet(np.eye(d, dtype=np.float64) + cov)
    return float(0.5 * logdet) if sign > 0 else float("nan")


def delta_r(Z: np.ndarray, y: np.ndarray, eps: float) -> dict:
    """Compute R, R_c, Delta R (nats) for features Z [N, d] and labels y [N]."""
    N = len(Z)
    R = coding_rate(Z, eps)
    Rc = 0.0
    for u in np.unique(y):
        Zu = Z[y == u]
        Rc += (len(Zu) / N) * coding_rate(Zu, eps)
    return dict(R=R, Rc=Rc, dR=R - Rc)


def l2_norm(X: np.ndarray, center: bool = True) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if center:
        X = X - X.mean(0, keepdims=True)
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(nrm, 1e-12)


def compute_all_rates(h: np.ndarray, y: np.ndarray) -> dict:
    spaces = {
        "h_centered_l2": l2_norm(h, center=True),
        "h_l2": l2_norm(h, center=False),
        "pca10_l2": l2_norm(std_pca(h), center=False),
    }
    res = {}
    for sp_name, Z in spaces.items():
        res[sp_name] = {f"eps{eps:g}": delta_r(Z, y, eps) for eps in EPS_LIST}
    # Also compute clusterability C on PCA-10 (Eq. 1 in paper)
    Xp = std_pca(h)
    units = np.unique(y)
    mus = np.array([Xp[y == u].mean(0) for u in units])
    trs = np.array([np.var(Xp[y == u], axis=0).sum() for u in units])
    D2 = np.sum((mus[:, None, :] - mus[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(D2, np.inf)
    nn_d2 = D2.min(axis=1)
    res["C_min"] = float(nn_d2.min() / (2.0 * trs.max()))
    res["C_med"] = float(np.median(nn_d2) / (2.0 * np.median(trs)))
    return res


def eval_run(ckpt: Path, wf, xy, mask, y, device="cuda") -> dict:
    enc, _ = load_encoder(str(ckpt), device)
    h = np.asarray(embed(enc, wf, xy, mask, device), dtype=np.float64)
    return compute_all_rates(h, y)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = json.loads(OUT.read_text()) if OUT.exists() else {}

    cache = SpikeCache(ROOT / "data" / "sim" / "drifting")
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    y = lab["global_id"]

    # Extra runs passed on CLI as name=ckpt_path
    extra = []
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1)
        extra.append((name, Path(path)))

    if extra:
        for name, ckpt in extra:
            res[name] = eval_run(ckpt, wf, xy, mask, y, device)
            print(name, f"dR(h,0.5)={res[name]['h_centered_l2']['eps0.5']['dR']:.3f}",
                  f"dR(pca10,0.5)={res[name]['pca10_l2']['eps0.5']['dR']:.3f}", flush=True)
        OUT.write_text(json.dumps(res, indent=1))
        return

    for m in BASE_METHODS:
        for s in range(5):
            key = f"{m}_s{s}"
            try:
                rd = run_dir(m, s)
            except KeyError:
                continue
            ckpt = rd / "encoder.pt"
            if key in res or not ckpt.exists():
                continue
            res[key] = eval_run(ckpt, wf, xy, mask, y, device)
            print(f"{key:24s} dR(h,0.5)={res[key]['h_centered_l2']['eps0.5']['dR']:6.3f} "
                  f"dR(h,0.2)={res[key]['h_centered_l2']['eps0.2']['dR']:6.3f} "
                  f"dR(p10,0.5)={res[key]['pca10_l2']['eps0.5']['dR']:6.3f}", flush=True)
            OUT.write_text(json.dumps(res, indent=1))

    # Print summary table & rank correlations with fair_eval HDBSCAN units
    fair = json.loads((ROOT / "stageA" / "analysis" / "fair_eval.json").read_text())
    probe = json.loads((ROOT / "stageA" / "analysis" / "linear_probe.json").read_text())

    print("\n=== Summary (mean over seeds) ===")
    rows = []
    for m in BASE_METHODS:
        keys = [f"{m}_s{s}" for s in range(5) if f"{m}_s{s}" in res and f"{m}_s{s}" in fair]
        if not keys:
            continue
        hdb = np.mean([fair[k]["base"]["summary"]["units_ge80_default"] for k in keys])
        pkeys = [k for k in keys if k in probe]
        prb = np.mean([probe[k]["raw_random"] for k in pkeys]) if pkeys else np.nan
        dr_h05 = np.mean([res[k]["h_centered_l2"]["eps0.5"]["dR"] for k in keys])
        dr_h02 = np.mean([res[k]["h_centered_l2"]["eps0.2"]["dR"] for k in keys])
        dr_p05 = np.mean([res[k]["pca10_l2"]["eps0.5"]["dR"] for k in keys])
        dr_p02 = np.mean([res[k]["pca10_l2"]["eps0.2"]["dR"] for k in keys])
        c_med = np.mean([res[k]["C_med"] for k in keys])
        rows.append((m, len(keys), prb, hdb, dr_h05, dr_h02, dr_p05, dr_p02, c_med))
        print(f"{m:20s} n={len(keys)} probe={prb:5.3f} HDB={hdb:5.1f} | "
              f"dR_h(.5)={dr_h05:6.2f} dR_h(.2)={dr_h02:6.2f} dR_p10(.5)={dr_p05:5.2f} dR_p10(.2)={dr_p02:5.2f} C_med={c_med:6.2f}")

    # Rank correlations across all methods and across the core 8 SSL methods
    for subset_name, sub in [
        ("ALL_METHODS", rows),
        ("MAIN_SSL_8", [r for r in rows if r[0] in ("simclr", "simclr-tau0.5", "mocov3", "dino", "lejepa", "vicreg", "lejepa-weak", "vicreg-weak")]),
    ]:
        hdb_v = np.array([r[3] for r in sub])
        prb_v = np.array([r[2] for r in sub])
        print(f"\n--- Rank correlations ({subset_name}, N={len(sub)}) ---")
        for col, name in [(2, "Linear Probe"), (4, "dR(h, eps=0.5)"), (5, "dR(h, eps=0.2)"),
                          (6, "dR(pca10, eps=0.5)"), (7, "dR(pca10, eps=0.2)"), (8, "C_med")]:
            v = np.array([r[col] for r in sub])
            ok = ~np.isnan(v)
            if ok.sum() < 3:
                continue
            rho, p = spearmanr(v[ok], hdb_v[ok])
            tau, pt = kendalltau(v[ok], hdb_v[ok])
            print(f"  {name:20s}: Spearman rho = {rho:+.3f} (p={p:.2e}), Kendall tau = {tau:+.3f} (p={pt:.2e})")


if __name__ == "__main__":
    main()
