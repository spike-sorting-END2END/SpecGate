"""Gap-profile figure, redrawn from results/gap_profiles.json with one fixed
colour + line style per method across panels. (a) no-projector simulation (2x2 ablation), (b) real IBL PCA-15."""
import sys, json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
src, out = sys.argv[1], sys.argv[2]
G = json.load(open(src)); T = np.array(G["sim_sg_s0"]["t"])
INK, MUTED, GRID = "#222222", "#666666", "#E3E3E3"
STY = {  # method -> (label, colour, linestyle, linewidth)
    "simclr":   ("SimCLR",                 "#8A8F98", (0, (1, 1.4)), 1.3),
    "sigreg":   ("SIGReg",                 "#6F42C1", (0, (5, 1.5, 1, 1.5)), 1.3),
    "vicreg":   ("VICReg",                 "#D95F02", (0, (4, 1.6)), 1.4),
    "coord":    ("VICReg, no square root", "#C44E52", (0, (1.5, 1.2)), 1.4),
    "specvar":  ("SpecVar (ours)",         "#0F8B6D", "-", 1.5),
    "specgate": ("SpecGate (ours)",        "#0B5ED7", "-", 1.9),
}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 6.5,
    "axes.linewidth": 0.5, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})
panels = [
    ("(a) Simulation, no projector", (-7.4, 0.5), [
        ("vicreg", ["sim_np_vicreg_s0"]), ("coord", ["sim_np_coord_s0"]),
        ("specvar", [f"sim_np_sv_s{i}" for i in range(3)]), ("specgate", ["sim_np_sg_s0"])]),
    ("(b) Real IBL, PCA-15", (-0.42, 0.06), [
        ("simclr", [f"ibl_simclr_s{i}_p15" for i in range(3)]), ("sigreg", [f"ibl_sigreg_s{i}_p15" for i in range(3)]),
        ("vicreg", [f"ibl_vicreg_s{i}_p15" for i in range(3)]), ("specgate", [f"ibl_sg_s{i}_p15" for i in range(3)])]),
]
fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.7))
fig.subplots_adjust(left=0.085, right=0.70, top=0.88, bottom=0.17, wspace=0.32)
for ax, (title, ylim, specs) in zip(axes, panels):
    for m, keys in specs:
        lab, c, ls, lw = STY[m]
        A = np.stack([G[k]["median"] for k in keys]); mu = A.mean(0)
        if len(keys) > 1: ax.fill_between(T, mu - A.std(0), mu + A.std(0), color=c, alpha=0.15, lw=0)
        ax.plot(T, mu, color=c, ls=ls, lw=lw)
        print(title, m, len(keys), round(float(mu[len(T) // 2]), 2))
    for x in (0, 1): ax.axvline(x, color=GRID, lw=0.6, zorder=0)
    ax.axhline(0, color=GRID, lw=0.6, zorder=0)
    ax.set_xlim(-0.25, 1.25); ax.set_ylim(*ylim); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["unit A", "mid", "unit B"])
    ax.set_title(title, fontsize=6.5, color=INK, pad=2); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel(r"$\log_{10}\rho(t)/\sqrt{\rho(0)\rho(1)}$", color=INK, labelpad=1)
from matplotlib.lines import Line2D
order = ["simclr", "sigreg", "vicreg", "coord", "specvar", "specgate"]
fig.legend([Line2D([], [], color=STY[m][1], ls=STY[m][2], lw=STY[m][3]) for m in order], [STY[m][0] for m in order],
           loc="center left", ncol=1, fontsize=6, frameon=False, handlelength=2.6, labelspacing=0.55, bbox_to_anchor=(0.715, 0.53))
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
