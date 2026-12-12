"""Training length on Sim K=91 (independent cosine runs, 3-270 ep). (a) HDB, stronger default views, 3 seeds;
(b) linear probe, same runs; (c) HDB, weak LV views (VICReg 3 seeds, SIGReg/SpecGate seed 0; Table tab:scaling).
Data: results/strong_view_lc_3seed.json."""
import sys, json, numpy as np
from style import *
setup(); s = json.load(open(sys.argv[1])); out = sys.argv[2]
EP = [3, 10, 30, 90, 270]
fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.8))
fig.subplots_adjust(left=0.075, right=0.78, top=0.87, bottom=0.21, wspace=0.30)
STY = {"specgate": ("SpecGate (ours)", "-", "o"), "vicreg": ("VICReg", (0, (4, 1.6)), "^"), "sigreg": ("SIGReg", (0, (5, 1.5, 1, 1.5)), "s")}
for ax, key, sc, title in ((axs[0], "hdb_p10", 1, "(a) Unknown-$K$ recovery (HDB)"), (axs[1], "probe", 100, "(b) Linear probe")):
    for m in ("sigreg", "vicreg", "specgate"):
        mu = np.array([s[m][str(e)][key + "_mean"] for e in EP]) * sc; sd = np.array([s[m][str(e)][key + "_std"] for e in EP]) * sc
        ax.fill_between(EP, mu - sd, mu + sd, color=C[m], alpha=0.15, lw=0)
        ax.plot(EP, mu, color=C[m], ls=STY[m][1], marker=STY[m][2], ms=2.6, lw=1.3 if m == "specgate" else 1.0)
    ax.set_title(title, color=INK)
axs[0].set_ylim(0, 68); axs[1].set_ylim(70, 100)
for ax in axs:
    ax.set_xscale("log"); ax.set_xticks(EP); ax.set_xticklabels([str(e) for e in EP]); ax.minorticks_off()
    ax.set_xlabel("training epochs", labelpad=1, color=INK); clean(ax)
axs[0].set_ylabel("HDB units (of 91)", labelpad=1, color=INK); axs[1].set_ylabel("probe accuracy (%)", labelpad=1, color=INK)
from matplotlib.lines import Line2D
o = ("specgate", "vicreg", "sigreg")
fig.legend([Line2D([], [], color=C[m], ls=STY[m][1], marker=STY[m][2], ms=2.6, lw=1.2) for m in o], [STY[m][0] for m in o],
           loc="center left", frameon=False, fontsize=6, handlelength=2.4, labelspacing=1.0, bbox_to_anchor=(0.795, 0.55))
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
