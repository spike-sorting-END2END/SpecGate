"""Representation width d_h (Sim K=91, LV views, 30 ep), 512-d projector, 3 seeds.
Data: results/dh_sweep_3seed.json."""
import sys, json, numpy as np
from style import *
setup(); d = json.load(open(sys.argv[1])); out = sys.argv[2]
P = d["main_proj512"]; DH = [16, 32, 64, 128, 256, 512]
fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.8))
fig.subplots_adjust(left=0.075, right=0.76, top=0.87, bottom=0.21, wspace=0.28)
STY = {"specgate": ("SpecGate (ours)", "-", "o"), "vicreg": ("VICReg", (0, (4, 1.6)), "^"),
       "sigreg": ("SIGReg (512-d\nprojector)", (0, (5, 1.5, 1, 1.5)), "s")}
for ax, key, title in ((axs[0], "hdb_p10", "(a) PCA-10"), (axs[1], "hdb_all", "(b) All dimensions")):
    for m in ("sigreg", "vicreg", "specgate"):
        mu = np.array([P[m][str(h)][key + "_mean"] for h in DH]); sd = np.array([P[m][str(h)][key + "_std"] for h in DH])
        ax.fill_between(DH, mu - sd, mu + sd, color=C[m], alpha=0.15, lw=0)
        ax.plot(DH, mu, color=C[m], ls=STY[m][1], marker=STY[m][2], ms=2.6, lw=1.3 if m == "specgate" else 1.0)
    ax.set_ylim(40, 66); ax.set_title(title, color=INK)
    ax.set_xscale("log", base=2); ax.set_xticks(DH); ax.set_xticklabels([str(h) for h in DH]); ax.minorticks_off()
    ax.axvline(90, color=MUTED, ls=(0, (1, 2)), lw=0.6); ax.text(92, 41, "$K{-}1$", fontsize=5.5, color=MUTED)
    ax.set_xlabel("representation width $d_h$", labelpad=1, color=INK); clean(ax)
axs[0].set_ylabel("units recovered (of 91)", labelpad=1, color=INK)
from matplotlib.lines import Line2D
o = ("specgate", "vicreg", "sigreg")
fig.legend([Line2D([], [], color=C[m], ls=STY[m][1], marker=STY[m][2], ms=2.6, lw=1.2) for m in o], [STY[m][0] for m in o],
           loc="center left", frameon=False, fontsize=6, handlelength=2.4, labelspacing=1.0, bbox_to_anchor=(0.775, 0.55))
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
