"""Intro figure (real data). (a) main table, sim K=91, 512-d projector: probe vs HDBSCAN.
(b) K=10 simulation, 512-d projector space z, seed 0, VICReg (pr_K10_d128_proj_s0) vs SpecVar mu=0.4
(sv_mu04_K10_d128_proj_s0). Top: per-eigendirection between/within variance. Bottom: three units along their
between-unit direction vs distance from the (K-1)-dim span of unit means, in units of nearest-unit distance.
Usage: python scripts/figures/embed_k10_intro.py  (writes k10_emb.npz), then
       python scripts/figures/make_intro_fig.py k10_emb.npz figures/fig_intro"""
import sys, itertools, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
emb, out = sys.argv[1], sys.argv[2]
INK, MUTED, GRID = "#222222", "#666666", "#DDDDDD"
BLUE, ORANGE, TEAL, BASE = "#0B5ED7", "#D95F02", "#0F8B6D", "#9AA3AE"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 6.5,
                     "axes.linewidth": 0.5, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "xtick.labelcolor": INK, "ytick.labelcolor": INK,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})
rows = [("SimCLR", 0.953, 2.6), ("DINO", 0.957, 33.0), ("SIGReg", 0.965, 48.0),
        ("VICReg", 0.970, 52.8), ("SpecGate (ours)", 0.971, 58.3)]
names = [r[0] for r in rows]
cols = [BLUE if "ours" in n else (ORANGE if n == "VICReg" else BASE) for n in names]
fig = plt.figure(figsize=(5.5, 2.05))
gs = GridSpec(1, 2, width_ratios=[0.74, 1.26], wspace=0.30, left=0.155, right=0.975, top=0.86, bottom=0.2)
ga = GridSpecFromSubplotSpec(1, 2, gs[0], wspace=0.24)
yy = np.arange(len(rows))
for k, (vals, xmax, title, fmt, ticks) in enumerate([([r[1] for r in rows], 1.0, "Linear probe", "{:.3f}", [0, 0.5, 1]),
                                                     ([r[2] for r in rows], 100, "HDBSCAN units", "{:.1f}", [0, 50, 100])]):
    ax = fig.add_subplot(ga[k])
    ax.barh(yy, vals, color=cols, height=0.64, edgecolor="white", linewidth=0.6)
    for yi, v in zip(yy, vals):
        if k == 0: ax.text(v - 0.03, yi, fmt.format(v), va="center", ha="right", fontsize=5.5, color="white")
        else: ax.text(v + xmax * 0.02, yi, fmt.format(v), va="center", fontsize=5.5, color=INK)
    ax.set_xlim(0, xmax * (1.0 if k == 0 else 1.3)); ax.set_ylim(-0.6, len(rows) - 0.4); ax.set_xticks(ticks)
    if k == 0: ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_yticks(yy); ax.set_yticklabels(names if k == 0 else [])
    ax.set_title(title, fontsize=6.5, color=INK, pad=2)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.4); ax.set_axisbelow(True)
fig.text(0.005, 0.95, "(a)", fontsize=7.5, weight="bold", color=INK)
# (b) real K=10 data
d = np.load(emb); y = d["y"]; U = np.unique(y); w = np.array([(y == u).mean() for u in U]); Km1 = len(U) - 1
SIG, NOISE, NJ = "#0F8B6D", "#C3C9D1", 30
_b = gs[1].get_position(fig)                            # (b) spans the same visual height as (a): its bottom x-label sits at (a)'s tick labels
gb = GridSpec(2, 2, left=_b.x0, right=_b.x1, top=0.86, bottom=0.13, height_ratios=[1.2, 1.0], hspace=0.55, wspace=0.1)
rng = np.random.default_rng(0)
for c, (key, title, tc) in enumerate([("vicreg_z", "VICReg", ORANGE), ("specvar04_z", "SpecVar (ours)", TEAL)]):
    X = d[key] - d[key].mean(0)
    lam, V = np.linalg.eigh(np.cov(X.T)); o = lam.argsort()[::-1]; lam, V = lam[o], V[:, o]
    P = X @ V; mu = np.stack([P[y == u].mean(0) for u in U]); btw = (w[:, None] * mu ** 2).sum(0); wit = lam - btw
    sc = lam[:Km1].mean()                                   # scale: mean of top K-1 eigenvalues
    ax = fig.add_subplot(gb[0, c]); j = np.arange(1, NJ + 1)
    if c == 0: axb0 = ax
    ax.bar(j, btw[:NJ] / sc, color=SIG, width=0.8, edgecolor="white", linewidth=0.3, label="between-unit")
    ax.bar(j, wit[:NJ] / sc, bottom=btw[:NJ] / sc, color=NOISE, width=0.8, edgecolor="white", linewidth=0.3, label="within-unit")
    ax.axvline(Km1 + 0.5, color=INK, ls=(0, (2, 2)), lw=0.6)
    ax.set_xlim(0.3, NJ + 0.7); ax.set_ylim(0, 1.8); ax.set_xticks([1, Km1, NJ]); ax.set_xticklabels(["1", "$K{-}1$", str(NJ)])
    ax.set_yticks([0, 1]); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, fontsize=6.5, color=tc, pad=2)
    ex = wit[Km1:].sum() / lam.sum()
    ax.text(Km1 + 3.5, 1.75 if c == 0 else 0.75, f"within-unit\nbeyond $K{{-}}1$: {100*ex:.0f}%", ha="left", va="top", fontsize=5.5, color=INK, linespacing=1.1)
    if c == 0:
        ax.set_ylabel("variance", color=INK, labelpad=1)
    else:
        ax.set_yticklabels([])
        ax.legend(loc="upper right", bbox_to_anchor=(1.02, 1.0), fontsize=5.2, frameon=False, handlelength=0.9, borderaxespad=0.1)
    ax.set_xlabel("eigendirection of $z$", fontsize=5.8, color=INK, labelpad=0)
    # scatter: three roughly collinear, evenly spaced units; x = their between-unit direction,
    # y = distance of each spike from the K-1 unit-mean subspace; both in units of the mean nearest-unit separation
    iy = np.searchsorted(U, y); M = np.stack([X[y == u].mean(0) for u in U]); Q, _ = np.linalg.qr((M - M.mean(0)).T)
    E = X - M[iy]; off = np.linalg.norm(E - (E @ Q) @ Q.T, axis=1)
    best = None
    for tri in itertools.combinations(range(len(U)), 3):
        Cm = M[list(tri)] - M[list(tri)].mean(0); _, sv, Vt = np.linalg.svd(Cm, full_matrices=False)
        Dm = np.linalg.norm(Cm[:, None] - Cm[None], axis=-1); nnm = np.sort(Dm, 1)[:, 1].mean()
        score = np.diff(np.sort(Cm @ Vt[0])).min() / nnm * sv[0] / sv.sum()
        if best is None or score > best[0]: best = (score, list(tri), Vt[0], nnm)
    _, tri, xdir, nnm = best
    px = (X - M[tri].mean(0)) @ xdir / nnm; py = off / nnm
    ax2 = fig.add_subplot(gb[1, c])
    for t in tri:
        idx = np.flatnonzero(iy == t); idx = rng.choice(idx, min(80, len(idx)), replace=False)
        hi = py[idx] > 3.2
        ax2.scatter(px[idx][~hi], py[idx][~hi], s=2.5, color=SIG, alpha=0.7, lw=0)
        ax2.scatter(px[idx][hi], np.full(hi.sum(), 3.25), s=5, marker="^", color=SIG, alpha=0.7, lw=0)
    ax2.axhline(1.0, color=MUTED, ls=(0, (2, 2)), lw=0.5)
    ax2.set_xlim(-1.2, 1.2); ax2.set_ylim(-0.12, 3.4); ax2.set_xticks([]); ax2.set_yticks([0, 1, 2, 3])
    if c: ax2.set_yticklabels([]); ax2.text(1.15, 1.08, "nearest-unit\ndistance", fontsize=5.2, color=MUTED, va="bottom", ha="right", linespacing=1.0)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.set_xlabel("between-unit direction", fontsize=5.8, color=INK, labelpad=1)
    if c == 0: ax2.set_ylabel("off-subspace\ndistance", fontsize=5.8, color=INK, labelpad=1, linespacing=1.0)
    print(key, "units", U[tri], "median off/nn", [round(float(np.median(py[iy == t])), 2) for t in tri])
    print(key, "excess within share", round(ex, 3))
fig.text(axb0.get_position().x0 - 0.075, 0.95, "(b)", fontsize=7.5, weight="bold", color=INK)
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
