"""K x d_h no-projector runs (strong default views, ~3,660 steps, 3 seeds). (a) full-variance modes n_full of h
against min(K-1, d_h-1); (b) HDB on all dimensions. Data: results/k_dh_min_bound_s{0,1,2}.json."""
import sys, json, glob, numpy as np
from style import *
setup(); R, out = sys.argv[1], sys.argv[2]
runs = [json.load(open(p)) for p in sorted(glob.glob(R + "/k_dh_min_bound_s[0-9].json"))]
DH = [8, 16, 32, 64, 128]; KS = [(10, "#9AA3AE"), (30, "#5C6670"), (91, INK)]
def get(m, K, key): return np.array([[r[m][str(K)][str(h)][key] for h in DH] for r in runs])
fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.9))
fig.subplots_adjust(left=0.08, right=0.80, top=0.87, bottom=0.22, wspace=0.30)
a = axs[0]
for K, kc in KS:
    a.plot(DH, [min(K - 1, h - 1) for h in DH], color=kc, ls=(0, (1, 1.5)), lw=0.9)
    for m in ("vicreg", "specvar"):
        v = get(m, K, "n_full"); mk = {10: "s", 30: "^", 91: "o"}[K]
        a.errorbar(DH, v.mean(0), v.std(0), color=C[m], ls="-" if m == "specvar" else (0, (4, 1.6)), marker=mk,
                   ms=2.8, lw=1.1, capsize=1.2, elinewidth=0.5, mfc=C[m] if m == "specvar" else "white")
a.set_xlim(7, 128 * 1.75); a.set_ylim(0, 60)
for y, lab in [(9, "$K{-}1{=}9$"), (29, "$K{-}1{=}29$")]:
    a.text(142, y, lab, fontsize=5.6, color=MUTED, va="center", ha="left")
a.text(11, 18, "$d_h{-}1$", fontsize=5.6, color=MUTED, ha="center", va="center")
a.text(66, 57.5, "$\\uparrow K{-}1{=}90$", fontsize=5.6, color=MUTED, ha="left", va="center")
a.set_ylabel("full-variance modes $n_{\\mathrm{full}}$", labelpad=1, color=INK)
a.set_title("(a) Retained dimensions", color=INK)
b = axs[1]
for K, kc in KS:
    for m in ("vicreg", "specvar"):
        v = get(m, K, "hdb_all"); mk = {10: "s", 30: "^", 91: "o"}[K]
        b.errorbar(DH, v.mean(0), v.std(0), color=C[m], ls="-" if m == "specvar" else (0, (4, 1.6)), marker=mk,
                   ms=2.8, lw=1.1, capsize=1.2, elinewidth=0.5, mfc=C[m] if m == "specvar" else "white")
b.set_ylim(0, 47); b.set_ylabel("units recovered (HDB, all dims)", labelpad=1, color=INK); b.set_title("(b) Unknown-$K$ recovery", color=INK)
for ax in axs:
    ax.set_xscale("log", base=2); ax.set_xticks(DH); ax.set_xticklabels([str(h) for h in DH]); ax.minorticks_off()
    ax.set_xlabel("width $d_h$ (no projector)", labelpad=1, color=INK); clean(ax)
from matplotlib.lines import Line2D
H = [Line2D([], [], color=C["specvar"], ls="-", lw=1.1), Line2D([], [], color=C["vicreg"], ls=(0, (4, 1.6)), lw=1.1),
     Line2D([], [], color=INK, ls=(0, (1, 1.5)), lw=0.9),
     Line2D([], [], color=MUTED, ls="none", marker="s", ms=3), Line2D([], [], color=MUTED, ls="none", marker="^", ms=3),
     Line2D([], [], color=MUTED, ls="none", marker="o", ms=3)]
fig.legend(H, ["SpecVar ($\\mu{=}1$)", "VICReg", "$\\min(K{-}1, d_h{-}1)$", "$K=10$", "$K=30$", "$K=91$"],
           loc="center left", bbox_to_anchor=(0.805, 0.55), frameon=False, fontsize=6, handlelength=2.2, labelspacing=0.9)
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
