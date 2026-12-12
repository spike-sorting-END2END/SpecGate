"""
Aggregate the projector ablation (Appendix Table `tab:proj_k_sweep`) from per-run eval JSONs.

Each run directory holds `proj_rank_eval.json` (written by `exp_projector_rank.py eval` or
`exp_specgate.py eval`); IBL runs additionally hold `hdb_eval.json` with the HDB count.
All runs are seed 0, d_z = 512; simulation runs use ~3,660 steps on nested unit subsets.

Usage:
  python scripts/experiments/agg_projector_ablation.py --runs runs --spikessl-runs spikessl_runs/ibl_runs \
      --out results/projector_ablation.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# (method, K, projector, d_h, run directory name, source)  source: "sg" = Zihan-Zoe/SpecGate, "ss" = spikessl
ROWS = [
    ("VICReg", 10, True, 128, "pr_K10_d128_proj_s0", "sg"),
    ("VICReg", 10, False, 128, "pr_K10_d128_noproj_s0", "sg"),
    ("SpecGate", 10, True, 128, "pb_r2_gl_rel_k10_d128_proj_s0", "sg"),
    ("SpecGate", 10, False, 128, "k10dr_noproj_specgate_dh128_s0", "sg"),
    ("VICReg", 30, True, 128, "pr_K30_d128_proj_s0", "sg"),
    ("VICReg", 30, False, 128, "pr_K30_d128_noproj_s0", "sg"),
    ("SpecGate", 30, True, 128, "projk_sg_K30_d128_proj_s0", "sg"),
    ("SpecGate", 30, False, 128, "projk_sg_K30_d128_noproj_s0", "sg"),
    ("VICReg", 91, True, 128, "pr_K100_d128_proj_s0", "sg"),
    ("VICReg", 91, False, 128, "pr_K100_d128_noproj_s0", "sg"),
    ("SpecGate", 91, True, 128, "pb_r2_gl_rel_sim_d128_proj_s0", "sg"),
    ("SpecGate", 91, False, 128, "pb_r2_gl_rel_sim_d128_noproj_s0", "sg"),
    ("VICReg", 400, True, 128, "vicreg_weak_s0", "ss"),
    ("VICReg", 400, False, 128, "pr_ibl_d128_noproj_s0", "sg"),
    ("SpecGate", 400, True, 128, "pb_r2_gl_rel_ibl_d128_proj_s0", "sg"),
    ("SpecGate", 400, False, 128, "pb_r2_gl_rel_ibl_d128_noproj_s0", "sg"),
    ("VICReg", 400, False, 512, "dh512_ibl_vicreg_noproj_s0", "sg"),
    ("SpecGate", 400, False, 512, "dh512_ibl_specgate_noproj_s0", "sg"),
]


def row(run: Path, method: str, K: int, proj: bool, d_h: int) -> dict:
    ev = json.loads((run / "proj_rank_eval.json").read_text())
    gh, gz = ev["geom_h"], ev.get("geom_z") or {}
    hdb10 = ev.get("hdb_p10")
    if hdb10 is None:                                  # IBL runs: HDB from hdb_eval.json
        hdb10 = json.loads((run / "hdb_eval.json").read_text())["hdb"]
    return dict(
        method=method, dataset="ibl" if K == 400 else "sim", K=K, projector=proj, d_h=d_h, run=run.name,
        r_h=gh["eff_rank"], b_h=gh["between_share_std"], C10_h=gh["C_med_pca10"], Call_h=gh["C_med_all"],
        hdb10=hdb10, hdb_all=ev.get("hdb_all"),
        r_z=gz.get("eff_rank"), b_z=gz.get("between_share_std"), hdb_z=ev.get("hdb_z_p10"),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--spikessl-runs", type=Path, default=ROOT / "spikessl_runs" / "ibl_runs")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "projector_ablation.json")
    args = ap.parse_args()
    rows = []
    for method, K, proj, d_h, name, src in ROWS:
        run = (args.runs if src == "sg" else args.spikessl_runs) / name
        rows.append(row(run, method, K, proj, d_h))
        r = rows[-1]
        print(f"{method:8s} K={K:3d} proj={proj!s:5s} d_h={d_h:3d}  r(h)={r['r_h']:6.1f}  "
              f"C10={r['C10_h']:5.2f}  HDB10={r['hdb10']}", flush=True)
    args.out.write_text(json.dumps(dict(
        note="seed 0, d_z=512; Appendix Table tab:proj_k_sweep. IBL HDB on PCA-10 of 400 units.",
        rows=rows), indent=1))


if __name__ == "__main__":
    main()
