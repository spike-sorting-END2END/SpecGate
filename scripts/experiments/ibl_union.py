"""
Per-unit IBL recovery and union across objectives (Section 5.1: "Only 66 of the 400 IBL units ...").

For every Table 1 IBL run, embeds session 2, clusters PCA-10 of h with HDBSCAN(min_cluster_size=20)
and records the per-unit accuracy; a unit counts as recovered at accuracy >= 0.8. The summary reports
the units recovered by any run, the union of the 19 baseline runs (all objectives except SpecGate and
SpecVar), and the SpecGate units that no baseline run recovers.

Checkpoints:
  * SpecGate / SpecVar / TCR / MCR2 / NMCE / Decay-VICReg: Zihan-Zoe/SpecGate  (runs/)
  * VICReg / SIGReg / SimCLR (weak views):                 Zihan-Zoe/spikessl  (runs/ibl_runs, runs_nc/ibl_runs)

Usage:
  python scripts/experiments/ibl_union.py \
      --specgate-runs runs --spikessl-runs spikessl_runs/ibl_runs --spikessl-runs-nc spikessl_runs_nc/ibl_runs \
      --ibl-cache stageA/ibl --out results/ibl_union.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "experiments"):
    sys.path.insert(0, str(p))

from sklearn.cluster import HDBSCAN  # noqa: E402

from exp_fair_eval import DEFAULT, std_pca  # noqa: E402
from exp_projector_rank import embed_h_and_z  # noqa: E402
from specgate.data import EvalSpikeDataset, SpikeCache  # noqa: E402
from specgate.evaluate import collect_views, unit_accuracy  # noqa: E402

OURS = ("SpecGate", "SpecVar")


def run_table(sg: Path, ss: Path, ss_nc: Path) -> dict[str, list[Path]]:
    return {
        "SpecGate": [sg / f"pb_r2_gl_rel_ibl_d128_proj_s{s}" for s in range(3)],
        "VICReg": [ss / f"vicreg_weak_s{s}" for s in range(3)],
        "SIGReg": [ss_nc / f"lejepa_weak_s{s}" for s in range(3)],
        "SimCLR": [ss / f"simclr_weak_tau05_s{s}" for s in range(3)],
        "TCR": [sg / f"ibl_tcr_e05_w1_s{s}" for s in range(3)],
        "MCR2": [sg / f"ibl_mcr2_e05_w1_k400_s{s}" for s in range(3)],
        "NMCE": [sg / f"ibl_mlc_e05_w1_k400_s{s}" for s in range(3)],
        "DecayVICReg": [sg / "ibl_decay_vicreg_lv_s0"],
        "SpecVar": [sg / "sv_mu1_ibl_d128_proj_s0"],
    }


def summarise(units: list[int], runs: dict[str, list[float]], thr: float = 0.8) -> dict:
    rec = {k: np.asarray(v) >= thr for k, v in runs.items()}
    base = [k for k in rec if k.split("|")[0] not in OURS]
    base_union = np.any([rec[k] for k in base], 0)
    methods = sorted({k.split("|")[0] for k in rec})
    per = {m: [int(rec[k].sum()) for k in rec if k.split("|")[0] == m] for m in methods}
    return dict(
        threshold=thr,
        protocol="IBL session 2, std_pca (PCA-10) of h, HDBSCAN(min_cluster_size=20), per-unit accuracy >= 0.8",
        n_units=len(units),
        recovered_by_any_run=int(np.any(list(rec.values()), 0).sum()),
        baseline_runs=len(base),
        baseline_union=int(base_union.sum()),
        per_method={m: dict(per_run=v, mean=float(np.mean(v))) for m, v in per.items()},
        specgate_units_missed_by_all_baselines={
            k.split("|")[1]: int((rec[k] & ~base_union).sum()) for k in rec if k.startswith("SpecGate|")},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specgate-runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--spikessl-runs", type=Path, default=ROOT / "spikessl_runs" / "ibl_runs")
    ap.add_argument("--spikessl-runs-nc", type=Path, default=ROOT / "spikessl_runs_nc" / "ibl_runs")
    ap.add_argument("--ibl-cache", type=Path, default=ROOT / "stageA" / "ibl")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "ibl_union.json")
    args = ap.parse_args()

    cache = SpikeCache(args.ibl_cache, sessions=[2])
    y = np.asarray(cache.sessions[2].global_id)
    wf, xy, mask, _ = collect_views(EvalSpikeDataset(cache, origin="com"))
    units = np.unique(y).tolist()
    runs: dict[str, list[float]] = {}
    for name, paths in run_table(args.specgate_runs, args.spikessl_runs, args.spikessl_runs_nc).items():
        for p in paths:
            if not (p / "encoder.pt").exists():
                print("missing", p, flush=True)
                continue
            h, _, _ = embed_h_and_z(p / "encoder.pt", wf, xy, mask, args.device)
            lab = HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(std_pca(h))
            acc = np.asarray(unit_accuracy(y, lab), dtype=float)
            runs[f"{name}|{p.name}"] = acc.tolist()
            print(f"{name:12s} {p.name:40s} {int((acc >= 0.8).sum()):3d}", flush=True)
    out = dict(summary=summarise(units, runs), units=units, runs=runs)
    args.out.write_text(json.dumps(out))
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
