"""
Complete 3-seed strong-view (`default` views) learning curve across ep in {3, 10, 30, 90, 270}
on Sim K=91 (d_h=128):
  - Reuses existing 3-seed VICReg (d_z=512) and SIGReg/LeJEPA (d_z=64) strong-view checkpoints
    in stageA/runs/{vicreg,lejepa}_com_neuron_s{0,1,2}_cmp6{e3,e10,,e90,e270}.
  - Trains missing SpecGate-LV (Rel-R^2, gl, 0-warmup, proj_dim=512, default views) runs:
      ep in {3, 10, 30, 90} x seeds {0, 1, 2}  (12 runs)
      ep = 270 x seeds {1, 2}                  (2 runs; reuses p2c_sg_rel_p512_default_ep270_s0 for s0)
  - Runs uniform `eval_sim_detailed` incrementally after each epoch tier (3/10/30 -> 90 -> 270)
    and saves complete per-seed + mean/std summary to runs/strong_view_lc_3seed.json.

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
from exp_loc_features import estimate_drift  # noqa: E402
from exp_projector_rank import eval_sim_detailed  # noqa: E402
from specgate.data import EvalSpikeDataset, SpikeCache  # noqa: E402


def sg_dir(ep: int, seed: int) -> Path:
    runs_root = ROOT / "runs"
    if ep == 270 and seed == 0:
        return runs_root / "p2c_sg_rel_p512_default_ep270_s0"
    return runs_root / f"lc_strong_sg_rel_p512_ep{ep}_s{seed}"


def base_dir(method: str, ep: int, seed: int) -> Path:
    suf = "" if ep == 30 else f"e{ep}"
    return ROOT / "stageA/runs" / f"{method}_com_neuron_s{seed}_cmp6{suf}"


def train_specgate(ep: int, seed: int):
    out_dir = sg_dir(ep, seed)
    if (out_dir / "encoder.pt").exists():
        print(f"[SKIP train] {out_dir.name} already exists", flush=True)
        return
    cmd = [
        PY, str(ROOT / "scripts/experiments/exp_specgate.py"),
        "train",
        "--dataset", "sim",
        "--views", "default",
        "--rel-norm",
        "--gate-power", "2",
        "--gate-pairs", "gl",
        "--gate-start", "0",
        "--gate-ramp", "0",
        "--proj-dim", "512",
        "--epochs", str(ep),
        "--target-steps", str(ep * 122),
        "--seed", str(seed),
        "--out", str(out_dir),
    ]
    print(f"[RUN] ep={ep:3d} s={seed} -> {out_dir.name}", flush=True)
    subprocess.run(cmd, check=True)


def extract_metrics(r: dict) -> dict:
    gh = r["geom_h"]
    gz = r["geom_z"] or gh
    return {
        "hdb_p10": int(r["hdb_p10"]),
        "hdb_all": int(r["hdb_all"]),
        "hdb_loc": int(r["hdb_loc"]),
        "kmeans": int(r["kmeans"]),
        "hdb_z_p10": int(r["hdb_z_p10"]) if r["hdb_z_p10"] is not None else -1,
        "probe": float(r["probe"]),
        "r_h": float(gh["eff_rank"]),
        "b_h": float(gh["between_share_std"]),
        "C10": float(gh["C_med_pca10"]),
        "C_all": float(gh["C_med_all"]),
        "r_z": float(gz["eff_rank"]),
        "b_z": float(gz["between_share_std"]),
    }


def load_or_eval(run_path: Path, eval_ctx: tuple, device: str = "cuda") -> dict:
    cached = run_path / "proj_rank_eval.json"
    if cached.exists():
        try:
            r = json.loads(cached.read_text())
            if "hdb_p10" in r and "geom_h" in r and "geom_z" in r:
                return extract_metrics(r)
        except Exception:
            pass
    wf, xy, mask, y, L = eval_ctx
    r = eval_sim_detailed(run_path, wf, xy, mask, y, L, device)
    return extract_metrics(r)


def aggregate_seeds(seed_dicts: list[dict]) -> dict:
    keys = list(seed_dicts[0].keys())
    agg = {}
    for k in keys:
        vals = [d[k] for d in seed_dicts]
        agg[f"{k}_mean"] = float(np.mean(vals))
        agg[f"{k}_std"] = float(np.std(vals))
    agg["per_seed"] = seed_dicts
    return agg


def main():
    t0 = time.time()
    out_json = ROOT / "runs/strong_view_lc_3seed.json"

    # Prepare eval context lazily once needed
    eval_ctx = None
    def get_eval_ctx():
        nonlocal eval_ctx
        if eval_ctx is None:
            cache = SpikeCache(ROOT / "data/sim/drifting")
            sc = cache.sessions[cache.session_ids[0]]
            wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
            idx, y = lab["index"], np.asarray(lab["global_id"])
            com = np.asarray(sc.loc_com).copy()
            com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
            L = com[idx]
            eval_ctx = (wf, xy, mask, y, L)
        return eval_ctx

    results = {"vicreg": {}, "sigreg": {}, "specgate": {}}

    def eval_epoch_tier(eps_done: list[int]):
        ctx = get_eval_ctx()
        print(f"\n=== Evaluating strong-view checkpoints for epochs {eps_done} ===", flush=True)
        for ep in eps_done:
            se = str(ep)
            for m_key, dir_fn in [
                ("vicreg",   lambda s: base_dir("vicreg", ep, s)),
                ("sigreg",   lambda s: base_dir("lejepa", ep, s)),
                ("specgate", lambda s: sg_dir(ep, s)),
            ]:
                if se in results[m_key]:
                    continue
                s_list = []
                for s in (0, 1, 2):
                    p = dir_fn(s)
                    assert (p / "encoder.pt").exists(), f"Missing {p / 'encoder.pt'}"
                    s_list.append(load_or_eval(p, ctx, device="cuda"))
                agg = aggregate_seeds(s_list)
                results[m_key][se] = agg
                print(
                    f"  ep={ep:3d} {m_key:8s} | "
                    f"HDB10={agg['hdb_p10_mean']:5.1f}±{agg['hdb_p10_std']:.1f} "
                    f"all={agg['hdb_all_mean']:5.1f}±{agg['hdb_all_std']:.1f} "
                    f"+loc={agg['hdb_loc_mean']:5.1f}±{agg['hdb_loc_std']:.1f} "
                    f"KM={agg['kmeans_mean']:5.1f} HDBz={agg['hdb_z_p10_mean']:5.1f} "
                    f"r(z)={agg['r_z_mean']:5.1f} b(z)={agg['b_z_mean']:.3f} "
                    f"C10={agg['C10_mean']:.2f} prb={agg['probe_mean']:.3f}",
                    flush=True,
                )
        out_json.write_text(json.dumps(results, indent=2))
        print(f"Saved checkpointed summary -> {out_json} ({(time.time()-t0)/60.0:.1f} min)\n", flush=True)

    # Tier 1: Fast early budgets (3, 10, 30 ep x 3 seeds -> ~25 min!)
    for ep in (3, 10, 30):
        for s in (0, 1, 2):
            train_specgate(ep, s)
    eval_epoch_tier([3, 10, 30])

    # Tier 2: 90 ep x 3 seeds (~50 min)
    for s in (0, 1, 2):
        train_specgate(90, s)
    eval_epoch_tier([90])

    # Tier 3: 270 ep x seeds 1, 2 (~98 min; s0 already exists!)
    for s in (0, 1, 2):
        train_specgate(270, s)
    eval_epoch_tier([270])

    print(f"ALL DONE! Complete 3-seed strong-view learning curve saved to {out_json} in {(time.time()-t0)/60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
