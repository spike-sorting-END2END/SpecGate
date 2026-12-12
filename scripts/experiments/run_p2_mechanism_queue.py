"""
Sequential GPU-7 runner for P2a / P2b / P2c long-horizon mechanism experiments on Sim K=91:
  - P2a (2 new runs): SIGReg (LeJEPA, weak LV views) with proj_dim=512 at 90 ep and 270 ep.
  - P2b (2 new runs): SpecGate-LV (Rel-R^2, gl, 0-warmup, weak LV views) with proj_dim=64 and 128 at 270 ep.
  - P2c (1 new run + uniform eval of existing 3-seed VICReg & SIGReg standard-view 270-ep runs):
        SpecGate (Rel-R^2, gl, 0-warmup, standard/strong `default` views, proj_dim=512) at 270 ep,
        plus uniform `eval_sim_detailed` on stageA/runs/{vicreg,lejepa}_com_neuron_s{0,1,2}_cmp6e270.

Saves full structured summary to runs/p2_mechanism_summary.json.
Runs on CUDA if available, otherwise CPU.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / "python")
for p in (ROOT / "src", ROOT / "scripts" / "experiments"):
    sys.path.insert(0, str(p))

from specgate.evaluate import collect_views  # noqa: E402
from exp_coding_rate import VIEWS  # noqa: E402
from exp_loc_features import estimate_drift  # noqa: E402
from exp_projector_rank import eval_sim_detailed  # noqa: E402
from specgate.data import EvalSpikeDataset, SpikeCache  # noqa: E402
from specgate.train import train as train_legacy  # noqa: E402


def eval_all(paths: list[Path], device: str = "cuda") -> dict:
    cache = SpikeCache(ROOT / "data/sim/drifting")
    sc = cache.sessions[cache.session_ids[0]]
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    idx, y = lab["index"], np.asarray(lab["global_id"])
    com = np.asarray(sc.loc_com).copy()
    com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
    L = com[idx]

    out = {}
    for p in paths:
        if not (p / "encoder.pt").exists():
            print(f"[SKIP eval] missing {p / 'encoder.pt'}", flush=True)
            continue
        r = eval_sim_detailed(p, wf, xy, mask, y, L, device)
        gh = r["geom_h"]
        gz = r["geom_z"] or gh
        out[p.name] = {
            "hdb_p10": r["hdb_p10"],
            "hdb_all": r["hdb_all"],
            "hdb_loc": r["hdb_loc"],
            "kmeans": r["kmeans"],
            "hdb_z_p10": r["hdb_z_p10"],
            "probe": r["probe"],
            "r_h": gh["eff_rank"],
            "b_h": gh["between_share_std"],
            "C10": gh["C_med_pca10"],
            "C_all": gh["C_med_all"],
            "r_z": gz["eff_rank"],
            "b_z": gz["between_share_std"],
        }
        s = out[p.name]
        print(
            f"[EVAL] {p.name:34s} | HDB10={s['hdb_p10']:2d} all={s['hdb_all']:2d} +loc={s['hdb_loc']:2d} "
            f"KM={s['kmeans']:2d} HDBz={s['hdb_z_p10']} prb={s['probe']:.3f} | "
            f"r(z)={s['r_z']:5.1f} b(z)={s['b_z']:.3f} C10={s['C10']:.2f} Call={s['C_all']:.2f}",
            flush=True,
        )
    return out


def run_pathb(out_dir: Path, views: str, proj_dim: int, epochs: int):
    if (out_dir / "encoder.pt").exists():
        print(f"[SKIP train] {out_dir} already exists", flush=True)
        return
    cmd = [
        PY, str(ROOT / "scripts/experiments/exp_specgate.py"),
        "train",
        "--dataset", "sim",
        "--views", views,
        "--rel-norm",
        "--gate-power", "2",
        "--gate-pairs", "gl",
        "--gate-start", "0",
        "--gate-ramp", "0",
        "--proj-dim", str(proj_dim),
        "--epochs", str(epochs),
        "--target-steps", str(epochs * 122),
        "--seed", "0",
        "--out", str(out_dir),
    ]
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def run_sigreg_p512(out_dir: Path, epochs: int):
    if (out_dir / "encoder.pt").exists():
        print(f"[SKIP train] {out_dir} already exists", flush=True)
        return
    print(f"[RUN] SIGReg (LeJEPA) weak LV views, proj_dim=512, epochs={epochs} -> {out_dir}", flush=True)
    train_legacy(
        str(ROOT / "data/sim/drifting"),
        str(out_dir),
        method="lejepa",
        origin="com",
        epochs=epochs,
        batch_size=256,
        lr=5e-4,
        lamb=0.05,
        sigreg_on="proj",
        proj_dim=512,
        n_local=4,
        num_workers=4,
        device="cuda",
        seed=0,
        view_kwargs=VIEWS["weak"],
    )


def main():
    t0 = time.time()
    runs_root = ROOT / "runs"
    runs = ROOT / "stageA/runs"

    p2a_90  = runs_root / "p2a_sigreg_p512_weak_ep90_s0"
    p2a_270 = runs_root / "p2a_sigreg_p512_weak_ep270_s0"
    p2b_64  = runs_root / "p2b_sg_rel_p64_weak_ep270_s0"
    p2b_128 = runs_root / "p2b_sg_rel_p128_weak_ep270_s0"
    p2c_sg  = runs_root / "p2c_sg_rel_p512_default_ep270_s0"

    # 1. P2a: SIGReg proj_dim=512 (90 ep & 270 ep)
    run_sigreg_p512(p2a_90, epochs=90)
    run_sigreg_p512(p2a_270, epochs=270)
    eval_all([p2a_90, p2a_270], device="cuda")

    # 2. P2b: SpecGate proj_dim=64 & 128 (270 ep)
    run_pathb(p2b_64, views="weak", proj_dim=64, epochs=270)
    run_pathb(p2b_128, views="weak", proj_dim=128, epochs=270)

    # 3. P2c: SpecGate standard/strong `default` views (270 ep)
    run_pathb(p2c_sg, views="default", proj_dim=512, epochs=270)

    # 4. Evaluate ALL 5 new runs + existing standard-view 270-ep VICReg & SIGReg (3 seeds each)
    all_paths = [
        p2a_90, p2a_270,
        p2b_64, p2b_128,
        p2c_sg,
        runs / "vicreg_com_neuron_s0_cmp6e270",
        runs / "vicreg_com_neuron_s1_cmp6e270",
        runs / "vicreg_com_neuron_s2_cmp6e270",
        runs / "lejepa_com_neuron_s0_cmp6e270",
        runs / "lejepa_com_neuron_s1_cmp6e270",
        runs / "lejepa_com_neuron_s2_cmp6e270",
    ]
    summary = eval_all(all_paths, device="cuda")
    out_json = runs_root / "p2_mechanism_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_json} in {(time.time() - t0)/60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
