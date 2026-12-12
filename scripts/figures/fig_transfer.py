"""Transfer beyond spike sorting: official SIGReg code on CIFAR-10 and LeHami pendulum world model (seed 0).
Swaps only the anti-collapse term. Data: results/{lejepa_official,lehami_official}."""
import sys, json, numpy as np
from pathlib import Path
from style import *
setup(); root, out = Path(sys.argv[1]), sys.argv[2]
fig, axs = plt.subplots(1, 3, figsize=(5.5, 1.75), gridspec_kw={"width_ratios": [1.15, 1, 1]})
fig.subplots_adjust(left=0.07, right=0.995, top=0.86, bottom=0.36, wspace=0.36)
STY = {"specgate": ("SpecGate (ours)", "-", 1.6), "specvar": ("SpecVar (ours)", "-", 1.1),
       "sigreg": ("SIGReg (official)", (0, (5, 1.5, 1, 1.5)), 1.2), "vicreg": ("VICReg", (0, (4, 1.6)), 1.2)}
a = axs[0]
for m in ("vicreg", "sigreg", "specvar", "specgate"):
    h = json.load(open(root / f"lejepa_official/cifar10_r18_p128_{m}_s0/history.json"))
    a.plot([r["epoch"] for r in h], [100 * r["online_acc"] for r in h], color=C[m], ls=STY[m][1], lw=STY[m][2])
a.set_xlim(0, 200); a.set_ylim(60, 89); a.set_xticks([0, 50, 100, 150, 200])
a.set_xlabel("epoch", labelpad=1, color=INK); a.set_ylabel("online probe (%)", labelpad=1, color=INK)
a.set_title("(a) CIFAR-10, SIGReg code", color=INK); clean(a)
ks = [1, 10, 20, 40, 60]
def r2(name): e = json.load(open(root / f"lehami_official/{name}/eval_results.json"))["eval_last"]; return [e["horizons"][str(k)]["r2_mlp"] for k in ks]
for ax, cond, title, ms in [(axs[1], "clean", "(b) LeHami pendulum", ("sigreg", "specgate")),
                            (axs[2], "noisytv", "(c) LeHami + frame noise", ("sigreg", "specgate"))]:
    for m in ms:
        y = r2(f"{cond}_ham_{m}_s0"); ax.plot(ks, y, color=C[m], ls=STY[m][1], lw=STY[m][2], marker="o", ms=2.2)
        print(cond, m, [round(v, 3) for v in y])
    ax.axhline(0, color=GRID, lw=0.6, zorder=0); ax.set_xticks(ks); ax.set_ylim(-2.45, 1.08)
    ax.set_xlabel("rollout horizon (steps)", labelpad=1, color=INK); ax.set_title(title, color=INK); clean(ax)
axs[1].set_ylabel("state $R^2$", labelpad=1, color=INK)
from matplotlib.lines import Line2D
order = ("specgate", "specvar", "sigreg", "vicreg")
fig.legend([Line2D([], [], color=C[m], ls=STY[m][1], lw=STY[m][2]) for m in order], [STY[m][0] for m in order],
           loc="lower center", ncol=4, fontsize=6, frameon=False, handlelength=2.4, columnspacing=1.8, bbox_to_anchor=(0.53, 0.0))
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
