"""
Generate the high-contrast publication-grade representation geometry figure
(fig_repr_maps.pdf) on Sim K=10 full 512-d z (all 10 units, 2,368 spikes,
zero truncation, zero unit cherry-picking):
  - Row 1: t-SNE of full 512-d z  (hollow rings/arcs in VICReg & Coord no-sqrt -> tight solid balls in SpecVar)
  - Row 2: UMAP  of full 512-d z  (independent manifold confirmation)
  - Row 3: Signal-normalised Linear PC13 vs PC14 of z (divided by std(PC1), identical shared axes)
           showing giant ambient noise clouds in VICReg / Coord no-sqrt vs microscopic pinpoint collapse in SpecVar.


"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_specgate")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "experiments"):
    sys.path.insert(0, str(p))

from specgate.evaluate import collect_views  # noqa: E402
from exp_projector_rank import embed_h_and_z, select_nested_units  # noqa: E402
from specgate.data import EvalSpikeDataset, SpikeCache  # noqa: E402

FIG_PDF_DIR = ROOT / "figures"
FIG_PNG_DIR = ROOT / "figures" / "png"
FIG_PDF_DIR.mkdir(parents=True, exist_ok=True)
FIG_PNG_DIR.mkdir(parents=True, exist_ok=True)

COL = {
    "specgate": "#0B5ED7",
    "specvar":  "#0F8B6D",
    "dark":     "#222222",
}

PAL = [
    "#E63946", "#1D3557", "#2A9D8F", "#E9C46A", "#F4A261",
    "#8338EC", "#3A86FF", "#FF006E", "#06D6A0", "#8D5B4C",
]


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5,
        "axes.titlesize": 8.6,
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })


def main():
    t0 = time.time()
    set_style()
    device = "cuda"

    sim_cache = SpikeCache(ROOT / "data" / "sim" / "drifting")
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(sim_cache, origin="com"), max_n=20000)
    y_all = np.asarray(lab["global_id"])
    keep_units = select_nested_units(sim_cache, 10)
    sel = np.isin(y_all, keep_units)
    wf10, xy10, mask10, y10 = wf[sel], xy[sel], mask[sel], y_all[sel]
    units_sorted = np.unique(y10)
    print(f"Sim K=10: {len(y10)} spikes across {len(units_sorted)} units ({units_sorted.tolist()})", flush=True)

    cols_cfg = [
        (
            "VICReg-LV (coord + sqrt)\n$r(z){=}89.1$ · HDB$(z){=}4/10$",
            ROOT / "runs/pr_K10_d128_proj_s0/encoder.pt",
            None,
        ),
        (
            "Coord no-sqrt (ablation)\n$512/512$ act. · HDB$(z){=}3/10$",
            ROOT / "runs/cnosqrt_k10_d128_proj_s0/encoder.pt",
            None,
        ),
        (
            "SpecGate-LV (Rel-$R^2$, ours)\n$r(z){=}85.6$ · HDB$(z){=}6/10$",
            ROOT / "runs/pb_r2_gl_rel_k10_d128_proj_s0/encoder.pt",
            COL["specgate"],
        ),
        (
            "SpecVar-LV ($\\mu{=}0.4$, ours)\n$n_{\\mathrm{full}}{=}9$ · $r(z){=}21.7$ · $9{,}720\\times$",
            ROOT / "runs/sv_mu04_K10_d128_proj_s0/encoder.pt",
            COL["specvar"],
        ),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(11.8, 8.2))
    fig.subplots_adjust(wspace=0.11, hspace=0.22)

    allp = []
    for ci, (title, ckpt, hl_col) in enumerate(cols_cfg):
        _, z, _ = embed_h_and_z(ckpt, wf10, xy10, mask10, device)
        zc = z - z.mean(0, keepdims=True)

        # Row 0: t-SNE of full 512-d z
        t2 = TSNE(n_components=2, init="pca", perplexity=35, random_state=0, n_jobs=8).fit_transform(z)
        # Row 1: UMAP of full 512-d z
        u2 = umap.UMAP(n_neighbors=25, min_dist=0.15, random_state=0, n_jobs=8).fit_transform(z)
        # Row 2: Signal-normalised linear PC13 vs PC14 (first excess axes past n_act=11)
        pca = PCA(n_components=16, random_state=0).fit_transform(zc)
        s1 = float(pca[:, 0].std())
        p13_14 = pca[:, 12:14] / s1
        ratio = float(p13_14.std()); allp.append(p13_14)
        np.save(FIG_PDF_DIR / f"p1314_{ci}.npy", p13_14)
        var_pct = float(100.0 * (pca[:, 12:14].var() / pca[:, 0].var()))
        print(f"Col {ci}: std(PC1)={s1:.3f}, std(PC13-14)/std(PC1)={ratio:.4f}, var_ratio={var_pct:.3f}%", flush=True)

        # Plot Row 0 (t-SNE) & Row 1 (UMAP)
        for ri, pts in [(0, t2), (1, u2)]:
            ax = axes[ri, ci]
            for ui, u_id in enumerate(units_sorted):
                m = y10 == u_id
                ax.scatter(pts[m, 0], pts[m, 1], s=5.2, c=PAL[ui], alpha=0.78, lw=0, rasterized=True)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#CCCCCC")
                sp.set_linewidth(0.75)
            if ri == 0:
                ax.set_title(title, fontsize=7.8, fontweight="bold" if hl_col else "normal",
                             color=hl_col if hl_col else COL["dark"], pad=5)

        # Plot Row 2 (Signal-normalised Linear PC13 vs PC14 on IDENTICAL shared scale)
        ax = axes[2, ci]
        ax.axhline(0.0, color="#E0E0E0", lw=0.7, zorder=0)
        ax.axvline(0.0, color="#E0E0E0", lw=0.7, zorder=0)
        for ui, u_id in enumerate(units_sorted):
            m = y10 == u_id
            ax.scatter(p13_14[m, 0], p13_14[m, 1], s=5.2, c=PAL[ui], alpha=0.76, lw=0, rasterized=True)
        ax.set_xticks([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
        ax.set_yticks([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0] if ci == 0 else [])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#CCCCCC")
            sp.set_linewidth(0.75)
        badge_fc = "#EEF5FF" if ci == 2 else ("#ECFDF5" if ci == 3 else "#FFF8F3")
        badge_ec = hl_col if hl_col else "#D95F02"
        ax.text(
            0.04, 0.93,
            f"$\\sigma_{{13,14}} / \\sigma_1 = {ratio:.4f}$",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.6,
            fontweight="bold", color=badge_ec,
            bbox=dict(boxstyle="round,pad=0.25", fc=badge_fc, ec=badge_ec, lw=0.8, alpha=0.95),
        )
        ax.set_xlabel("PC13 / $\\sigma_1$", fontsize=7.6, labelpad=2)

    A = np.abs(np.concatenate(allp)); lim = float(np.quantile(A.max(1), 0.995)) * 1.05
    print("lim", lim, "frac outside 1.65:", [float((np.abs(p).max(1) > 1.65).mean()) for p in allp], "outside lim:", [float((np.abs(p).max(1) > lim).mean()) for p in allp], flush=True)
    for ax in axes[2]:
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    axes[0, 0].set_ylabel("t-SNE of full 512-d $z$\n(rings/arcs $\\to$ solid balls)", fontsize=8.2, fontweight="bold")
    axes[1, 0].set_ylabel("UMAP of full 512-d $z$\n(all 10 units coloured)", fontsize=8.2, fontweight="bold")
    axes[2, 0].set_ylabel("Linear PC14 / $\\sigma_1$\n(excess noise axes, shared scale)", fontsize=8.2, fontweight="bold")

    pdf_path = FIG_PDF_DIR / "fig_repr_maps.pdf"
    png_path = FIG_PNG_DIR / "fig_repr_maps.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    print(f"Saved {pdf_path} & {png_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
