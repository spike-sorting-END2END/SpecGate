"""
Decoupled d_h Sweep (Parallel 4-way on GPU 7 ONLY):
  - Main Scan (With 512-d projector, fixed Transformer width d=128 + Linear(128->d_h)+LN when d_h!=128):
      d_h in {16, 32, 64, 128, 256, 512} x {VICReg, SIGReg, SpecGate} x 3 seeds (0, 1, 2),
      30 epochs (3660 steps), weak LV views, proj_dim=512.
      Reuses verified d_h=128, d_z=512 checkpoints for VICReg (s0..2) and SpecGate (s0..2).
  - No-Projector Supplement (d_z = d_h directly):
      d_h in {16, 32, 64, 128, 256, 512} x {VICReg, SpecVar(mu=1.0)} x 1 seed (s0),
      30 epochs (3660 steps), weak LV views, no_projector=True.
      Reuses verified d_h=128 s0 checkpoints for VICReg and SpecVar.

Runs 4 isolated subprocesses concurrently on GPU 7 (~12 GB / 49 GB VRAM -> ~4x faster).
Saves full results to runs/dh_sweep_3seed.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / "python")
SCRIPT = str(Path(__file__).resolve())
for p in (ROOT / "src", ROOT / "scripts" / "experiments"):
    sys.path.insert(0, str(p))


# ---------------------------------------------------------------------------
# Checkpoint directory mapping
# ---------------------------------------------------------------------------
def main_ckpt_dir(method: str, dh: int, seed: int) -> Path:
    runs_root = ROOT / "runs"
    runs = ROOT / "stageA/runs"
    if method == "vicreg" and dh == 128:
        return runs / f"vicreg_com_neuron_s{seed}_cmp6weak"
    if method == "specgate" and dh == 128:
        return runs_root / f"pb_r2_gl_rel_sim_d128_proj_s{seed}"
    return runs_root / f"dhsw_p512_{method}_dh{dh}_s{seed}"


def noproj_ckpt_dir(method: str, dh: int, seed: int) -> Path:
    runs_root = ROOT / "runs"
    if method == "vicreg" and dh == 128 and seed == 0:
        return runs_root / "pr_K100_d128_noproj_s0"
    if method == "specvar" and dh == 128 and seed == 0:
        return runs_root / "sv_mu1_K100_d128_noproj_s0"
    return runs_root / f"dhsw_noproj_{method}_dh{dh}_s{seed}"


# ---------------------------------------------------------------------------
# Single-job worker entrypoint (for VICReg / SIGReg via train.py)
# ---------------------------------------------------------------------------
def run_single_legacy(args):
    from exp_coding_rate import VIEWS
    from specgate.train import train as train_legacy

    enc_kw = {"out_dim": args.dh} if args.dh != 128 else {}
    m_name = "lejepa" if args.method == "sigreg" else "vicreg"
    train_legacy(
        str(ROOT / "data/sim/drifting"),
        str(args.out),
        method=m_name,
        origin="com",
        epochs=30,
        batch_size=256,
        lr=5e-4,
        lamb=0.05,
        sigreg_on="proj",
        proj_dim=None if args.no_projector else 512,
        no_projector=args.no_projector,
        n_local=4,
        num_workers=args.workers,
        device="cuda",
        encoder_kwargs=enc_kw,
        seed=args.seed,
        view_kwargs=VIEWS["weak"],
    )


# ---------------------------------------------------------------------------
# Build training command for each job
# ---------------------------------------------------------------------------
def build_train_cmd(scan: str, method: str, dh: int, seed: int, workers: int) -> tuple[Path, list[str]]:
    if scan == "main":
        out_dir = main_ckpt_dir(method, dh, seed)
        if method in ("vicreg", "sigreg"):
            cmd = [
                PY, SCRIPT, "--single-legacy",
                "--method", method, "--dh", str(dh), "--seed", str(seed),
                "--workers", str(workers), "--out", str(out_dir),
            ]
        else:  # specgate, proj_dim=512
            cmd = [
                PY, str(ROOT / "scripts/experiments/exp_specgate.py"),
                "train",
                "--dataset", "sim",
                "--views", "weak",
                "--rel-norm",
                "--gate-power", "2",
                "--gate-pairs", "gl",
                "--gate-start", "0",
                "--gate-ramp", "0",
                "--proj-dim", "512",
                "--epochs", "30",
                "--target-steps", "3660",
                "--workers", str(workers),
                "--seed", str(seed),
                "--out", str(out_dir),
            ]
            if dh != 128:
                cmd += ["--out-dim", str(dh)]
        return out_dir, cmd
    else:  # noproj
        out_dir = noproj_ckpt_dir(method, dh, seed)
        if method == "vicreg":
            cmd = [
                PY, SCRIPT, "--single-legacy",
                "--method", "vicreg", "--dh", str(dh), "--seed", str(seed),
                "--no-projector", "--workers", str(workers), "--out", str(out_dir),
            ]
        else:  # specvar (mu=1.0, no-proj)
            cmd = [
                PY, str(ROOT / "scripts/experiments/exp_specgate.py"),
                "train",
                "--dataset", "sim",
                "--views", "weak",
                "--no-projector",
                "--var-hinge", "--mu", "1.0",
                "--epochs", "30",
                "--target-steps", "3660",
                "--workers", str(workers),
                "--seed", str(seed),
                "--out", str(out_dir),
            ]
            if dh != 128:
                cmd += ["--out-dim", str(dh)]
        return out_dir, cmd


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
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


def aggregate_seeds(seed_dicts: list[dict]) -> dict:
    keys = list(seed_dicts[0].keys())
    agg = {}
    for k in keys:
        vals = [d[k] for d in seed_dicts]
        agg[f"{k}_mean"] = float(np.mean(vals))
        agg[f"{k}_std"] = float(np.std(vals))
    agg["per_seed"] = seed_dicts
    return agg


def run_eval_all(out_json: Path, dh_list: list[int]):
    from specgate.evaluate import collect_views
    from exp_loc_features import estimate_drift
    from exp_projector_rank import eval_sim_detailed
    from specgate.data import EvalSpikeDataset, SpikeCache

    print("\n=== Evaluating all completed checkpoints ===", flush=True)
    cache = SpikeCache(ROOT / "data/sim/drifting")
    sc = cache.sessions[cache.session_ids[0]]
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    idx, y = lab["index"], np.asarray(lab["global_id"])
    com = np.asarray(sc.loc_com).copy()
    com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
    L = com[idx]

    def load_or_eval(run_path: Path) -> dict:
        cached = run_path / "proj_rank_eval.json"
        if cached.exists():
            try:
                r = json.loads(cached.read_text())
                if "hdb_p10" in r and "geom_h" in r:
                    return extract_metrics(r)
            except Exception:
                pass
        r = eval_sim_detailed(run_path, wf, xy, mask, y, L, "cuda")
        return extract_metrics(r)

    results = {"main_proj512": {}, "noproj_s0": {}}
    print("\n--- MAIN SCAN (proj_dim=512, 3 seeds) ---", flush=True)
    for m in ("vicreg", "sigreg", "specgate"):
        results["main_proj512"][m] = {}
        for dh in dh_list:
            paths = [main_ckpt_dir(m, dh, s) for s in (0, 1, 2)]
            if not all((p / "encoder.pt").exists() for p in paths):
                continue
            s_list = [load_or_eval(p) for p in paths]
            agg = aggregate_seeds(s_list)
            results["main_proj512"][m][str(dh)] = agg
            print(
                f"[MAIN] dh={dh:3d} {m:8s} | HDB10={agg['hdb_p10_mean']:5.1f}±{agg['hdb_p10_std']:.1f} "
                f"all={agg['hdb_all_mean']:5.1f}±{agg['hdb_all_std']:.1f} "
                f"+loc={agg['hdb_loc_mean']:5.1f} prb={agg['probe_mean']:.3f} "
                f"r(h)={agg['r_h_mean']:5.1f} b(h)={agg['b_h_mean']:.3f} "
                f"r(z)={agg['r_z_mean']:5.1f} b(z)={agg['b_z_mean']:.3f} C10={agg['C10_mean']:.2f}",
                flush=True,
            )

    print("\n--- NO-PROJECTOR SUPPLEMENT (d_z = d_h, seed 0) ---", flush=True)
    for m in ("vicreg", "specvar"):
        results["noproj_s0"][m] = {}
        for dh in dh_list:
            p = noproj_ckpt_dir(m, dh, 0)
            if not (p / "encoder.pt").exists():
                continue
            d = load_or_eval(p)
            results["noproj_s0"][m][str(dh)] = d
            print(
                f"[NOPR] dh={dh:3d} {m:8s} | HDB10={d['hdb_p10']:3d} all={d['hdb_all']:3d} "
                f"+loc={d['hdb_loc']:3d} prb={d['probe']:.3f} "
                f"r(h)={d['r_h']:5.1f} b(h)={d['b_h']:.3f} C10={d['C10']:.2f}",
                flush=True,
            )

    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full summary -> {out_json}", flush=True)


# ---------------------------------------------------------------------------
# Parallel orchestrator
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single-legacy", action="store_true")
    ap.add_argument("--method", default="vicreg")
    ap.add_argument("--dh", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-projector", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    if args.single_legacy:
        run_single_legacy(args)
        return

    dh_list = [16, 32, 64, 128, 256, 512]
    out_json = ROOT / "runs/dh_sweep_3seed.json"
    if args.eval_only:
        run_eval_all(out_json, dh_list)
        return

    t0 = time.time()
    jobs = []
    # 1) Main Scan: d_h in {16, 32, 64, 128, 256, 512} x {vicreg, sigreg, specgate} x 3 seeds, proj_dim=512
    for dh in dh_list:
        for m in ("vicreg", "sigreg", "specgate"):
            for s in (0, 1, 2):
                out_dir, cmd = build_train_cmd("main", m, dh, s, workers=args.workers)
                if (out_dir / "encoder.pt").exists():
                    print(f"[SKIP] main   {m:8s} dh={dh:3d} s={s} ({out_dir.name})", flush=True)
                else:
                    jobs.append(("main", m, dh, s, out_dir, cmd))

    # 2) No-Projector Supplement: d_h in {16, 32, 64, 128, 256, 512} x {vicreg, specvar} x 1 seed (s0)
    for dh in dh_list:
        for m in ("vicreg", "specvar"):
            out_dir, cmd = build_train_cmd("noproj", m, dh, 0, workers=args.workers)
            if (out_dir / "encoder.pt").exists():
                print(f"[SKIP] noproj {m:8s} dh={dh:3d} s=0 ({out_dir.name})", flush=True)
            else:
                jobs.append(("noproj", m, dh, 0, out_dir, cmd))

    total_jobs = len(jobs)
    print(f"\n=== Launching {total_jobs} training jobs with parallel={args.parallel} on GPU 7 ===", flush=True)

    lock = threading.Lock()
    done_cnt = 0
    failed = []

    sub_env = os.environ.copy()
    sub_env["OPENBLAS_NUM_THREADS"] = "4"
    sub_env["OMP_NUM_THREADS"] = "4"
    sub_env["MKL_NUM_THREADS"] = "4"
    sub_env.pop("LD_LIBRARY_PATH", None)

    def run_one(job):
        nonlocal done_cnt
        scan, m, dh, s, out_dir, cmd = job
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "train.log"
        jt0 = time.time()
        with lock:
            print(f"[START] {scan:6s} {m:8s} dh={dh:3d} s={s} -> {out_dir.name}", flush=True)
        with open(log_path, "w") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=sub_env)
        dt = time.time() - jt0
        with lock:
            done_cnt += 1
            elapsed = (time.time() - t0) / 60.0
            eta = (elapsed / done_cnt) * (total_jobs - done_cnt) if done_cnt > 0 else 0.0
            status = "OK" if proc.returncode == 0 else f"FAIL(rc={proc.returncode})"
            print(
                f"[{status}] ({done_cnt:2d}/{total_jobs}) {scan:6s} {m:8s} dh={dh:3d} s={s} "
                f"in {dt/60.0:.1f}m | elapsed={elapsed:.1f}m ETA={eta:.1f}m",
                flush=True,
            )
            if proc.returncode != 0:
                failed.append((out_dir.name, proc.returncode, str(log_path)))

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    if failed:
        print(f"\n!!! {len(failed)} jobs failed: {failed}", flush=True)

    run_eval_all(out_json, dh_list)
    print(f"\nALL DONE in {(time.time() - t0)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
