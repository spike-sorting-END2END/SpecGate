"""Method schematic: what is floored -> per-direction weight -> resulting spectrum."""
import sys, numpy as np
from style import *
from matplotlib.patches import FancyBboxPatch, Rectangle
setup(); out = sys.argv[1]
fig = plt.figure(figsize=(5.4, 1.75)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 108); ax.set_ylim(-1.5, 35); ax.axis("off")
SIG, NOI, WC, FS = "#0F8B6D", "#C3C9D1", "#7A8594", 8.3
def box(x, y, w, h, l1, l2, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.4", ec=ec, fc="white", lw=1.0))
    ax.text(x + w / 2, y + h * 0.70, l1, ha="center", va="center", fontsize=FS, color=INK)
    ax.text(x + w / 2, y + h * 0.28, l2, ha="center", va="center", fontsize=FS, color=INK)
def bars(x, y, w, h, a, b=None, ca=SIG, cb=NOI):
    n = len(a); bw = w / n
    for i in range(n):
        ax.add_patch(Rectangle((x + i * bw + 0.14 * bw, y), 0.72 * bw, a[i] * h, fc=ca, ec="none"))
        if b is not None:
            ax.add_patch(Rectangle((x + i * bw + 0.14 * bw, y + a[i] * h), 0.72 * bw, b[i] * h, fc=cb, ec="none"))
    ax.plot([x, x + w], [y, y], color=MUTED, lw=0.6)
def arrow(x0, x1, y):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.0, mutation_scale=9))
# column headers
for x, t in [(32, "variance floor on"), (64.5, "weight per direction"), (94, "learned spectrum")]:
    ax.text(x, 33, t, ha="center", va="center", fontsize=FS - 0.3, color=MUTED, style="italic")
rows = [(22.5, "VICReg", C["vicreg"], "each coordinate $i$", "$\\mathrm{ReLU}(1-\\sigma_i)$"),
        (7.5, "Ours", C["specgate"], "each eigenmode $j$ of $\\Sigma$", "$w_j\\,\\mathrm{ReLU}(1-\\sqrt{\\lambda_j})$")]
for y, name, col, l1, l2 in rows:
    ax.text(1, y, name, fontsize=FS + 0.6, color=col, weight="bold", va="center")
    box(15, y - 5, 34, 10, l1, l2, col)
    arrow(49.8, 54.3, y); arrow(74.6, 79.8, y)
# weights
n = 12
bars(55, 18.5, 19, 7, np.ones(n), ca=WC); ax.text(64.5, 15.6, "all equal", ha="center", va="center", fontsize=FS - 0.6, color=INK)
rho = np.array([.97, .95, .93, .9, .45, .3, .22, .15, .1, .08, .05, .04]); w = (rho / rho.max()) ** 2
bars(55, 3.5, 19, 7, w, ca=WC); ax.text(64.5, 0.9, "$w_j=(\\rho_j/\\max\\rho)^2$", ha="center", va="center", fontsize=FS - 0.6, color=INK)
# results
rng = np.random.default_rng(1); s = 0.3 + 0.15 * rng.random(n)
bars(80.5, 18.5, 26, 7, s, 1 - s); ax.text(93.5, 15.6, "all filled, mixed", ha="center", va="center", fontsize=FS - 0.6, color=INK)
bars(80.5, 3.5, 26, 7, np.array([.95, .9, .92, .88] + [0] * 8), np.array([.05, .1, .08, .12] + [.02] * 8))
ax.text(93.5, 0.9, "invariant modes only", ha="center", va="center", fontsize=FS - 0.6, color=INK)
# legend
ax.add_patch(Rectangle((83, 28.6), 2, 1.5, fc=SIG, ec="none")); ax.text(86, 29.35, "signal", fontsize=FS - 1, color=INK, va="center")
ax.add_patch(Rectangle((95, 28.6), 2, 1.5, fc=NOI, ec="none")); ax.text(98, 29.35, "noise", fontsize=FS - 1, color=INK, va="center")
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
