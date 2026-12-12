"""Rotational mixing in a trained VICReg model (K=10 simulation, 512-d projector space z, seed 0).
Between-unit share of variance per coordinate vs per eigenmode of the covariance. Data: introfig/k10_emb.npz."""
import sys, numpy as np
from style import *
setup(); d = np.load(sys.argv[1], allow_pickle=True); out = sys.argv[2]
y = d["y"]; U = np.unique(y); w = np.array([(y == u).mean() for u in U])
def shares(P):
    P = P - P.mean(0); var = P.var(0); mu = np.stack([P[y == u].mean(0) for u in U])
    return var, (w[:, None] * mu ** 2).sum(0) / np.maximum(var, 1e-12)
X = d["vicreg_z"]
vc, bc = shares(X)
lam, V = np.linalg.eigh(np.cov((X - X.mean(0)).T)); o = lam.argsort()[::-1]; V = V[:, o]
ve, be = shares(X @ V)
act = vc > 0.1 * vc.max()
print("coords: n=%d active=%d share range (active, 5-95%%) %.2f-%.2f median %.2f" % (len(bc), act.sum(), *np.percentile(bc[act], [5, 95]), np.median(bc[act])))
print("eig: top9 share %.2f-%.2f ; modes15-100 %.3f-%.3f" % (be[:9].min(), be[:9].max(), be[14:100].min(), be[14:100].max()))
NJ = 100
fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.75), sharey=True)
fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.25, wspace=0.08)
oc = np.argsort(-vc)[:NJ]
axs[0].bar(np.arange(1, NJ + 1), bc[oc], color=C["vicreg"], width=0.8, lw=0)
axs[0].set_title("(a) Coordinates of $z$ (by variance)", color=INK); axs[0].set_xlabel("coordinate", labelpad=1, color=INK)
axs[0].set_ylabel("between-unit share", labelpad=1, color=INK)
axs[1].bar(np.arange(1, NJ + 1), be[:NJ], color=C["vicreg"], width=0.8, lw=0)
axs[1].axvline(len(U) - 0.5, color=INK, ls=(0, (2, 2)), lw=0.6); axs[1].text(len(U) + 1, 0.95, "$K{-}1$", fontsize=6, color=INK, va="top")
axs[1].set_title("(b) Eigenmodes of the batch covariance", color=INK); axs[1].set_xlabel("eigenmode", labelpad=1, color=INK)
for ax in axs: ax.set_xlim(0.3, NJ + 0.7); ax.set_ylim(0, 1); ax.set_xticks([1, 25, 50, 75, 100]); clean(ax)
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
