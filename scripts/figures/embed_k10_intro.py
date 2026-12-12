import sys, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "experiments"): sys.path.insert(0, str(p))
from specgate.evaluate import collect_views
from exp_projector_rank import embed_h_and_z, select_nested_units
from specgate.data import EvalSpikeDataset, SpikeCache
out = sys.argv[1]
c = SpikeCache(ROOT / "data" / "sim" / "drifting")
wf, xy, mask, lab = collect_views(EvalSpikeDataset(c, origin="com"), max_n=20000)
y = np.asarray(lab["global_id"]); keep = select_nested_units(c, 10); s = np.isin(y, keep)
runs = {"vicreg": "pr_K10_d128_proj_s0", "specgate": "pb_r2_gl_rel_k10_d128_proj_s0", "specvar04": "sv_mu04_K10_d128_proj_s0", "vicreg_np": "pr_K10_d128_noproj_s0"}
res = {"y": y[s]}
for k, r in runs.items():
    h, z, _ = embed_h_and_z(ROOT / "runs"/r/"encoder.pt", wf[s], xy[s], mask[s], "cpu")
    res[k+"_z"] = np.asarray(z); res[k+"_h"] = np.asarray(h)
    print(k, np.asarray(z).shape, np.asarray(h).shape)
np.savez_compressed(out, **res)
