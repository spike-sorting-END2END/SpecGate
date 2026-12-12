"""Dimension filling (Lemma 1). (a) VICReg units recovered vs units per batch P (PK sampling; mechanism.json x3,
random batches from fair_eval.json). (b) Between-unit variance share vs K (tab:proj_k_sweep, seed 0)."""
import sys, json, numpy as np
from collections import defaultdict
from pathlib import Path
from style import *
setup(); A, out = Path(sys.argv[1]), sys.argv[2]
m = json.load(open(A / "mechanism.json")); fe = json.load(open(A / "fair_eval.json"))
by = defaultdict(list)
for v in m.values():
    if v.get("exp") == "x3": by[(v["obj"], v["P"])].append(v["units_default"])
def fe_units(r): return [fe[k]["base"]["summary"]["units_ge80_default"] for k in fe if k.rsplit("_s", 1)[0] == r]
fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.0))
fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.36, wspace=0.30)
V = C["vicreg"]
a = axs[0]; Ps = [8, 32, 64]; xr = 150
for obj, ref, ls, mfc in (("vicreg", "vicreg", "-", "white"), ("vicregh", "vicreg-noproj", "--", "white")):
    vals = [by[(obj, P)] for P in Ps] + [fe_units(ref)]
    a.errorbar(Ps + [xr], [np.mean(v) for v in vals], [np.std(v) for v in vals], color=V, ls=ls, marker="o",
               mfc=mfc, ms=3.2, lw=1.2, capsize=1.5, elinewidth=0.6)
a.set_xscale("log"); a.set_xticks(Ps + [xr]); a.set_xticklabels(["8", "32", "64", "random\n(≈91)"]); a.minorticks_off()
a.set_ylim(0, 50); a.set_xlabel("units per batch $P$", labelpad=1, color=INK); a.set_ylabel("units recovered (of 91)", labelpad=1, color=INK)
a.set_title("(a) Fewer units per batch", color=INK); clean(a)
b = axs[1]; Ks = [10, 30, 91]
b.plot(Ks, [0.262, 0.709, 0.913], color=V, ls="-", marker="o", ms=3.2, lw=1.2)
b.plot(Ks, [0.564, 0.858, 0.917], color=V, ls="-", marker="o", mfc="white", ms=3.2, lw=1.2)
b.plot(Ks, [0.635, 0.912, 0.941], color=V, ls="--", marker="o", mfc="white", ms=3.2, lw=1.2)
b.set_xscale("log"); b.set_xticks(Ks); b.set_xticklabels([str(k) for k in Ks]); b.minorticks_off()
b.set_ylim(0, 1); b.set_xlabel("units in the data $K$", labelpad=1, color=INK); b.set_ylabel("between-unit variance share", labelpad=1, color=INK)
b.set_title("(b) Fewer units in the data", color=INK); clean(b)
from matplotlib.lines import Line2D
H = [Line2D([], [], color=V, ls="-", marker="o", ms=3.2, lw=1.2),
     Line2D([], [], color=V, ls="-", marker="o", mfc="white", ms=3.2, lw=1.2),
     Line2D([], [], color=V, ls="--", marker="o", mfc="white", ms=3.2, lw=1.2)]
fig.legend(H, ["VICReg with 512-d projector, measured on $z$", "with projector, on $h$", "without projector, on $h$"],
           loc="lower center", bbox_to_anchor=(0.53, 0.0), ncol=3, frameon=False, fontsize=6, handlelength=2.4, columnspacing=1.6)
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
