"""Square-Root Trap, analytical (Eq. sqrt_trap, Prop. 1-2): per-mode loss and equilibrium std vs cross-view correlation."""
import sys, numpy as np
from style import *
setup(); out = sys.argv[1]
lam = np.linspace(0, 1.25, 600); mu = 1.0
def vic(l, r): return 2 * (1 - r) * l + np.maximum(0, 1 - np.sqrt(l))
def svar(l, r): return 2 * (1 - r) * l + mu * np.maximum(0, 1 - l)
fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.75), gridspec_kw={"width_ratios": [1, 1]})
fig.subplots_adjust(left=0.075, right=0.78, top=0.86, bottom=0.21, wspace=0.32)
lam2 = np.linspace(0, 1.1, 600)
curves = [("vicreg", vic(lam2, 0.0)), ("specvar", svar(lam2, 0.0)), ("specgate", 2 * lam2)]
for m, y in curves:
    a.plot(lam2, y, color=C[m], lw=1.3)
    i = np.argmin(y); a.plot(lam2[i], y[i], "o", color=C[m], ms=3.4, zorder=5, clip_on=False)
a.annotate(r"minimum at $\hat\lambda=1/16$" + "\n" + r"($\sigma=0.25$)", xy=(1 / 16, vic(1 / 16, 0)), xytext=(0.10, 1.62),
           fontsize=5.6, color=C["vicreg"], arrowprops=dict(arrowstyle="-", color=C["vicreg"], lw=0.5), linespacing=1.0)
a.text(0.42, 0.22, "SpecVar, SpecGate:\nminimum at $0$", fontsize=5.6, color=INK, linespacing=1.0)
a.set_xlim(0, 1.1); a.set_ylim(0, 2.3); a.set_xlabel(r"mode variance $\hat\lambda_j$", labelpad=1, color=INK)
a.set_ylabel(r"per-mode loss $/\,25$", labelpad=1, color=INK); a.set_title(r"(a) Loss of a noise mode ($\rho_j=0$)", color=INK); clean(a)
rho = np.linspace(0, 0.999, 800)
sv_v = np.minimum(1, 1 / (4 * (1 - rho)))
sv_s = np.where(rho > 1 - mu / 2, 1.0, 0.0)
sv_g = np.minimum(1, rho ** 2 / (4 * (1 - rho)))
b.plot(rho, sv_v, color=C["vicreg"], lw=1.3)
b.plot(rho, sv_s, color=C["specvar"], lw=1.3)
b.plot(rho, sv_g, color=C["specgate"], lw=1.3)
b.axhline(0.25, color=C["vicreg"], ls=(0, (1, 1.5)), lw=0.6)
b.text(0.985, 0.29, "floor 0.25", fontsize=5.5, color=C["vicreg"], ha="right")
b.axvline(0.5, color=MUTED, ls=(0, (2, 2)), lw=0.5); b.text(0.485, 0.93, r"$\rho^\ast$", fontsize=5.8, color=MUTED, ha="right")
b.set_xlim(0, 1); b.set_ylim(-0.03, 1.08); b.set_xlabel(r"cross-view correlation $\rho_j$", labelpad=1, color=INK)
b.set_ylabel(r"equilibrium std $\sigma_j^\ast$", labelpad=1, color=INK); b.set_title("(b) Variance kept per mode", color=INK); clean(b)
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=C[m], lw=1.4) for m in ("vicreg", "specvar", "specgate")],
           ["VICReg\n" + r"ReLU$(1-\sqrt{\hat\lambda})$", "SpecVar ($\mu{=}1$)\n" + r"ReLU$(1-\hat\lambda)$",
            "SpecGate\n" + r"$w_j\,$ReLU$(1-\sqrt{\hat\lambda})$"],
           loc="center left", bbox_to_anchor=(0.79, 0.55), fontsize=5.8, frameon=False, handlelength=1.6, labelspacing=0.9)
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
