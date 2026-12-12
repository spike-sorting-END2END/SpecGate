"""Aggregate k_dh_min_bound_{s0,s1,s2}.json and k_dh_min_bound_ep30_s*.json -> summary + LaTeX rows."""
import json, sys, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2] / "results"
DH = [8, 16, 32, 64, 128]
def load(pat): return [json.load(open(p)) for p in sorted(R.glob(pat))]
def cell(runs, m, K, dh, key, scale=1.0):
    v = [r[m][str(K)][str(dh)][key] * scale for r in runs if str(dh) in r[m].get(str(K), {})]
    return np.mean(v), np.std(v), len(v)
def fmt(mu, sd, n, d=0):
    return f"${mu:.{d}f}$" if n < 2 else f"${mu:.{d}f}{{\\pm}}{sd:.{d}f}$"
full = load("k_dh_min_bound_s[0-9].json"); ep30 = load("k_dh_min_bound_ep30_s[0-9].json")
print(f"% grid seeds={len(full)} ep30 seeds={len(ep30)}")
for K in (10, 30, 91):
    print(f"% K={K} bound", [min(K - 1, d - 1) for d in DH])
    for m in ("specvar", "vicreg"):
        for key, sc, d in (("n_full", 1, 1), ("n_act", 1, 1), ("out_var_frac_raw", 100, 1), ("hdb_all", 1, 1)):
            print(f"{K} {m:8s} {key:17s}", " & ".join(fmt(*cell(full, m, K, dh, key, sc), d) for dh in DH))
print("% K=10 equal-epoch (30 ep)")
for m in ("specvar", "vicreg"):
    for key, sc, d in (("n_full", 1, 1), ("n_act", 1, 1), ("out_var_frac_raw", 100, 1), ("hdb_all", 1, 1)):
        print(f"ep30 {m:8s} {key:17s}", " & ".join(fmt(*cell(ep30, m, 10, dh, key, sc), d) for dh in DH))
