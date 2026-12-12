"""
Generate the appendix figures (phase transition, IBL + learning curve, LeJEPA CIFAR-10,
LeHami rollout) directly from
verified on-disk experiment JSON files.

Outputs vector PDFs into figures/ and
high-DPI PNG previews into figures/png/ for visual inspection.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_specgate")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG_PDF_DIR = ROOT / "figures"
FIG_PNG_DIR = ROOT / "figures" / "png"
FIG_PDF_DIR.mkdir(parents=True, exist_ok=True)
FIG_PNG_DIR.mkdir(parents=True, exist_ok=True)

# Consistent publication palette
COL = {
    "specgate": "#0B5ED7",    # strong royal blue
    "specvar":  "#0F8B6D",    # rich teal-green
    "specvar_np": "#17A2B8",  # cyan-teal
    "vicreg":   "#D95F02",    # warm orange-vermilion
    "sigreg":   "#6F42C1",    # refined purple
    "gray":     "#555555",
    "light":    "#B0B8C4",
}


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })


def save_fig(fig, stem: str):
    pdf_path = FIG_PDF_DIR / f"{stem}.pdf"
    png_path = FIG_PNG_DIR / f"{stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    print(f"Saved {pdf_path} & {png_path}")


# =============================================================================
# FIGURE 1: Analytical Phase Transition rho* = 1 - mu/2
# =============================================================================
def make_fig_phase_transition():
    data = json.loads((ROOT / "results/specvar_phase_transition_sweep.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.15), gridspec_kw={"width_ratios": [1.22, 1.0, 1.0]})
    fig.subplots_adjust(wspace=0.32)

    # Panel (a): Eigenvalue lam_j vs cross-view correlation rho_j on Sim K=91 & K=10 (mu=0.4, 0.8)
    ax = axes[0]
    curves = [
        ("sv_mu04_K10_d128_proj_s0",  r"$K{=}10,\;\mu{=}0.4\;(\rho^\ast{=}0.80)$", "#0B5ED7", "o", 0.80),
        ("sv_mu04_K100_d128_proj_s0", r"$K{=}91,\;\mu{=}0.4\;(\rho^\ast{=}0.80)$", "#6F42C1", "^", 0.80),
        ("sv_mu08_K100_d128_proj_s0", r"$K{=}91,\;\mu{=}0.8\;(\rho^\ast{=}0.60)$", "#0F8B6D", "s", 0.60),
    ]
    for key, label, c, mk, rho_star in curves:
        sp = data[key]["spectral"]
        rho = np.asarray(sp["rho_top254"])
        lam = np.asarray(sp["lam_top254"])
        ax.scatter(rho, lam, s=14, alpha=0.72, color=c, marker=mk, edgecolors="none", label=label, zorder=3)

    ax.axvline(0.80, color="#0B5ED7", ls="--", lw=1.2, alpha=0.85, zorder=2)
    ax.axvline(0.60, color="#0F8B6D", ls="--", lw=1.2, alpha=0.85, zorder=2)
    ax.axhline(1.0, color="#888888", ls=":", lw=0.9, zorder=1)
    ax.text(0.785, 1.28, r"$\rho^\ast{=}0.80$" + "\n(9,720× cliff)", fontsize=6.9, color="#0B5ED7", ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    ax.text(0.585, 1.78, r"$\rho^\ast{=}0.60$" + "\n(407× cliff)", fontsize=6.9, color="#0F8B6D", ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(0.25, 1.02)
    ax.set_ylim(-0.08, 1.95)
    ax.set_xlabel(r"Cross-view eigenmode correlation $\rho_j$")
    ax.set_ylabel(r"Held-out eigenmode variance $\hat{\lambda}_j$")
    ax.set_title(r"(a) Exact Bang–Bang Cliff at $\rho^\ast = 1 - \mu/2$")
    ax.grid(True)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.9, handletextpad=0.3)

    # Panel (b): Retained dimensions vs mu (K=10 and K=91)
    ax = axes[1]
    mus = [0.4, 0.8, 1.0, 1.4]
    tags = ["04", "08", "1", "14"]
    k10_full = [data[f"sv_mu{t}_K10_d128_proj_s0"]["spectral"]["n_full_pooled"] for t in tags]
    k10_act  = [data[f"sv_mu{t}_K10_d128_proj_s0"]["spectral"]["n_act_pooled"] for t in tags]
    k91_full = [data[f"sv_mu{t}_K100_d128_proj_s0"]["spectral"]["n_full_pooled"] for t in tags]
    k91_act  = [data[f"sv_mu{t}_K100_d128_proj_s0"]["spectral"]["n_act_pooled"] for t in tags]

    ax.plot(mus, k10_full, "-o", color=COL["specgate"], lw=1.8, ms=5.5, label=r"$K{=}10\;\;n_{\mathrm{full}}$ ($\hat{\lambda}{>}0.8$)")
    ax.plot(mus, k10_act,  "--o", color=COL["specgate"], lw=1.2, ms=4.2, alpha=0.65, label=r"$K{=}10\;\;n_{\mathrm{act}}$ ($\hat{\lambda}{>}0.1$)")
    ax.plot(mus, k91_full, "-s", color=COL["specvar"], lw=1.8, ms=5.5, label=r"$K{=}91\;\;n_{\mathrm{full}}$ ($\hat{\lambda}{>}0.8$)")
    ax.plot(mus, k91_act,  "--s", color=COL["specvar"], lw=1.2, ms=4.2, alpha=0.65, label=r"$K{=}91\;\;n_{\mathrm{act}}$ ($\hat{\lambda}{>}0.1$)")
    ax.axhline(254, color="#999999", ls=":", lw=0.9)
    ax.text(1.41, 259, r"Rank cap $r{=}254$", fontsize=6.7, color="#666666", ha="right", va="bottom")
    ax.annotate(r"$n_{\mathrm{full}}{=}9 = d^\ast$", xy=(0.4, 9), xytext=(0.56, 7),
                fontsize=7.0, fontweight="bold", color=COL["specgate"],
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
                arrowprops=dict(arrowstyle="->", color=COL["specgate"], lw=0.9))
    ax.annotate(r"$n_{\mathrm{full}}{=}96 \approx d^\ast$", xy=(0.8, 96), xytext=(0.94, 126),
                fontsize=7.0, fontweight="bold", color=COL["specvar"],
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color=COL["specvar"], lw=0.9))
    ax.set_xticks(mus)
    ax.set_xticklabels([f"{m}\n({1-m/2:.1f})" for m in mus], fontsize=7.5)
    ax.set_xlabel(r"Hinge slope $\mu$  (threshold $\rho^\ast = 1-\mu/2$)")
    ax.set_ylabel(r"Retained eigenmodes (out of $d_z{=}512$)")
    ax.set_ylim(-6, 282)
    ax.set_title(r"(b) Monotonic Dimension Control vs. $\mu$")
    ax.grid(True)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.6)

    # Panel (c): Inverted-U clustering quality on Sim K=91 vs mu
    ax = axes[2]
    hdb10  = [data[f"sv_mu{t}_K100_d128_proj_s0"]["eval"]["hdb_p10"] for t in tags]
    hdball = [data[f"sv_mu{t}_K100_d128_proj_s0"]["eval"]["hdb_all"] for t in tags]
    hdbz   = [data[f"sv_mu{t}_K100_d128_proj_s0"]["eval"]["hdb_z_p10"] for t in tags]

    ax.plot(mus, hdball, "-s", color=COL["specvar"], lw=2.0, ms=6, label=r"HDB$_{\mathrm{all}}$ (128-d $h$)")
    ax.plot(mus, hdb10,  "-o", color=COL["specgate"], lw=1.9, ms=5.8, label=r"HDB$_{10}$ (PCA-10 $h$)")
    ax.plot(mus, hdbz,   "-^", color=COL["vicreg"], lw=1.8, ms=5.8, label=r"HDB$(z)$ (projector)")
    ax.axvline(0.8, color="#333333", ls=":", lw=1.0, alpha=0.6)
    ax.annotate("Sweet spot\n(56 / 60 / 43)", xy=(0.8, 60), xytext=(0.95, 61.5),
                fontsize=7.1, fontweight="bold", color="#222222",
                arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9))
    ax.set_xticks(mus)
    ax.set_xticklabels([f"{m}\n({1-m/2:.1f})" for m in mus], fontsize=7.5)
    ax.set_xlabel(r"Hinge slope $\mu$  (threshold $\rho^\ast = 1-\mu/2$)")
    ax.set_ylabel(r"Recovered units (Sim $K{=}91$, $\geq 80\%$ acc)")
    ax.set_ylim(10, 68)
    ax.set_title(r"(c) Inverted-U Clustering Peak ($K{=}91$)")
    ax.grid(True)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.2)

    save_fig(fig, "fig_phase_transition")


# =============================================================================
# FIGURE 2: 3-Seed IBL PCA Sweep + Complete 3-270 ep Learning Curve + Mechanism
# =============================================================================
def make_fig_ibl_and_lc():
    ibl = json.loads((ROOT / "results/ibl_pca_sweep_3seed.json").read_text())["summary"]
    lc = json.loads((ROOT / "results/learning_curve_complete.json").read_text())
    p64 = json.loads((ROOT / "results/lc_sg_rel_p64_ep90_s0/proj_rank_eval.json").read_text())
    p128 = json.loads((ROOT / "results/lc_sg_rel_p128_ep90_s0/proj_rank_eval.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.25), gridspec_kw={"width_ratios": [0.98, 1.12, 1.05]})
    fig.subplots_adjust(wspace=0.46)

    # Panel (a): 3-seed IBL PCA-10 / 12 / 15 sweep
    ax = axes[0]
    dims = [10, 12, 15]
    v_h = [ibl["vicreg_lv_proj"][str(d)]["hdb_mean"] for d in dims]
    v_hs = [ibl["vicreg_lv_proj"][str(d)]["hdb_std"] for d in dims]
    s_h = [ibl["specgate_rel_r2_gl_proj"][str(d)]["hdb_mean"] for d in dims]
    s_hs = [ibl["specgate_rel_r2_gl_proj"][str(d)]["hdb_std"] for d in dims]

    v_l = [ibl["vicreg_lv_proj"][str(d)]["loc25_mean"] for d in dims]
    v_ls = [ibl["vicreg_lv_proj"][str(d)]["loc25_std"] for d in dims]
    s_l = [ibl["specgate_rel_r2_gl_proj"][str(d)]["loc25_mean"] for d in dims]
    s_ls = [ibl["specgate_rel_r2_gl_proj"][str(d)]["loc25_std"] for d in dims]

    ax.errorbar(dims, s_h, yerr=s_hs, fmt="-o", color=COL["specgate"], lw=2.0, ms=6, capsize=3,
                label="SpecGate-LV (HDB)")
    ax.errorbar(dims, v_h, yerr=v_hs, fmt="--s", color=COL["vicreg"], lw=1.8, ms=5.5, capsize=3,
                label="VICReg-LV (HDB)")
    ax.set_ylabel("Pure waveform HDB units (3 seeds)")
    ax.set_ylim(45, 71)
    ax.set_xticks(dims)
    ax.set_xticklabels(["PCA-10", "PCA-12", "PCA-15"])
    ax.set_xlabel("IBL 400-unit evaluation PCA dimension")
    ax.annotate("+10.3\n(>4σ)", xy=(15, 64.3), xytext=(12.6, 66.2),
                fontsize=7.4, fontweight="bold", color=COL["specgate"],
                arrowprops=dict(arrowstyle="->", color=COL["specgate"], lw=1.0))

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#666666")
    ax2.errorbar([d + 0.15 for d in dims], s_l, yerr=s_ls, fmt="-^", color=COL["specvar"], lw=1.5, ms=5.2, capsize=2.5,
                 label=r"SpecGate ($+L_{2.5}$)")
    ax2.errorbar([d + 0.15 for d in dims], v_l, yerr=v_ls, fmt=":v", color="#8C564B", lw=1.5, ms=5.2, capsize=2.5,
                 label=r"VICReg ($+L_{2.5}$)")
    ax2.set_ylabel(r"$+$loc ($s_L{=}2.5\,\mu$m) units", color="#444444")
    ax2.set_ylim(123, 136)
    ax.set_title("(a) Real IBL 3-Seed PCA Sweep")
    ax.grid(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=6.6, frameon=True, framealpha=0.92, ncol=1)

    # Panel (b): Complete 3 -> 270 ep Learning Curve (HDB10)
    ax = axes[1]
    eps = [3, 10, 30, 90, 270]
    vic_m = [lc["vicreg_lv_3seed"][str(e)]["hdb_p10_mean"] for e in eps]
    vic_s = [lc["vicreg_lv_3seed"][str(e)]["hdb_p10_std"] for e in eps]
    sig_v = [lc["sigreg_lv_proj64"][str(e)]["hdb_p10"] for e in eps]
    sg_v  = [lc["specgate_rel_r2_proj512"][str(e)]["hdb_p10"] for e in eps]
    sg_all = [lc["specgate_rel_r2_proj512"][str(e)]["hdb_all"] for e in eps]
    sv8_v = [lc["specvar_mu08_proj512"][str(e)]["hdb_p10"] for e in eps]

    ax.fill_between(eps, np.array(vic_m) - np.array(vic_s), np.array(vic_m) + np.array(vic_s),
                    color=COL["vicreg"], alpha=0.18)
    ax.plot(eps, vic_m, "-s", color=COL["vicreg"], lw=1.9, ms=5.3, label=r"VICReg-LV ($d_z{=}512$, 3-seed)")
    ax.plot(eps, sig_v, "-D", color=COL["sigreg"], lw=1.9, ms=5.0, label=r"SIGReg-LV ($d_z{=}64$)")
    ax.plot(eps, sg_v,  "-o", color=COL["specgate"], lw=2.1, ms=5.8, label=r"SpecGate-LV ($d_z{=}512$, HDB$_{10}$)")
    ax.plot(eps, sg_all, ":o", color=COL["specgate"], lw=1.4, ms=4.5, alpha=0.75, label=r"SpecGate-LV ($d_z{=}512$, HDB$_{\mathrm{all}}$)")
    ax.plot(eps, sv8_v, "--^", color=COL["specvar"], lw=1.6, ms=5.2, label=r"SpecVar-LV ($\mu{=}0.8, d_z{=}512$)")

    ax.set_xscale("log")
    ax.set_xticks(eps)
    ax.set_xticklabels([str(e) for e in eps])
    ax.set_xlabel("Training budget (epochs, independent cosine)")
    ax.set_ylabel("Sim $K{=}91$ recovered units")
    ax.set_ylim(5, 74)
    ax.axvline(30, color="#666666", ls=":", lw=0.9, alpha=0.7)
    ax.text(28.0, 68.5, "Standard\n30 ep", fontsize=6.8, color="#555555", ha="right", va="top")
    ax.set_title("(b) Complete 3–270 ep Learning Curve")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.92)

    # Panel (c): Mechanistic b(z) vs epochs + proj_dim=64/128 control at 90 ep
    ax = axes[2]
    eps4 = [10, 30, 90, 270]
    ax.plot(eps4, [lc["vicreg_lv_3seed"][str(e)]["b_z"] for e in eps4], "-s", color=COL["vicreg"], lw=1.8, ms=5, label=r"VICReg ($d_z{=}512$)")
    ax.plot(eps4, [lc["sigreg_lv_proj64"][str(e)]["b_z"] for e in eps4], "-D", color=COL["sigreg"], lw=1.8, ms=5, label=r"SIGReg ($d_z{=}64$)")
    ax.plot(eps4, [lc["specgate_rel_r2_proj512"][str(e)]["b_z"] for e in eps4], "-o", color=COL["specgate"], lw=2.0, ms=5.5, label=r"SpecGate ($d_z{=}512$)")
    ax.plot(eps4, [lc["specvar_mu08_proj512"][str(e)]["b_z"] for e in eps4], "--^", color=COL["specvar"], lw=1.7, ms=5, label=r"SpecVar ($d_z{=}512$)")

    # Plot proj_dim=64 and 128 controls at ep=90
    b64 = p64["geom_z"]["between_share_std"]
    b128 = p128["geom_z"]["between_share_std"]
    ax.scatter([90], [b64], s=85, marker="*", color=COL["specgate"], edgecolors="black", lw=0.6, zorder=6,
               label=r"SpecGate $d_z{=}64$ (90 ep)")
    ax.scatter([90], [b128], s=55, marker="P", color=COL["specgate"], edgecolors="black", lw=0.6, zorder=6,
               label=r"SpecGate $d_z{=}128$ (90 ep)")
    ax.annotate(f"$d_z{{=}}64$: $b(z){{=}}{b64:.3f}$\n($C_{{\\mathrm{{all}}}}{{=}}6.59$)", xy=(90, b64), xytext=(15, 0.945),
                fontsize=6.9, fontweight="bold", color=COL["specgate"],
                arrowprops=dict(arrowstyle="->", color=COL["specgate"], lw=0.9))
    ax.annotate("Same-spike\nnuisance creep", xy=(270, 0.375), xytext=(178, 0.42),
                fontsize=6.6, color="#333333", ha="center",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=0.85))

    ax.set_xscale("log")
    ax.set_xticks(eps4)
    ax.set_xticklabels([str(e) for e in eps4])
    ax.set_xlabel("Training budget (epochs)")
    ax.set_ylabel(r"Projector between-unit share $b(z)$")
    ax.set_ylim(0.30, 1.03)
    ax.set_title("(c) Weak-View Nuisance Leakage Diagnosis")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=6.0, frameon=True, framealpha=0.92)

    save_fig(fig, "fig_ibl_and_lc")


# =============================================================================
# FIGURE 3: Official galilai-group/lejepa CIFAR-10 200-Epoch Learning Curve
# =============================================================================
def make_fig_lejepa():
    base = ROOT / "results/lejepa_official"
    methods = [
        ("specgate", "SpecGate (Rel-R², ours)", COL["specgate"], "-"),
        ("specvar",  "SpecVar (μ=1.0, ours)",   COL["specvar"],  "-."),
        ("sigreg",   "SIGReg (official)",       COL["sigreg"],   "--"),
        ("vicreg",   "VICReg",                  COL["vicreg"],   ":"),
    ]
    hists = {m: json.loads((base / f"cifar10_r18_p128_{m}_s0/history.json").read_text()) for m, _, _, _ in methods}
    curves = {m: json.loads((base / f"cifar10_r18_p128_{m}_s0/eval_curve.json").read_text())["curve"] for m, _, _, _ in methods}

    fig, axes = plt.subplots(1, 3, figsize=(11.3, 3.15), gridspec_kw={"width_ratios": [1.22, 1.0, 1.08]})
    fig.subplots_adjust(wspace=0.30)

    # Panel (a): Full epoch-by-epoch online linear probe (1..200)
    ax = axes[0]
    for m, label, c, ls in methods:
        xs = [r["epoch"] for r in hists[m]]
        ys = [100.0 * r["online_acc"] for r in hists[m]]
        lw = 2.1 if m == "specgate" else 1.65
        ax.plot(xs, ys, ls=ls, color=c, lw=lw, label=label, zorder=4 if m == "specgate" else 3)

    # Highlight ~2x speedup arrow between SpecGate ep=30 (80.1%) and SIGReg ep=60 (80.3%)
    ax.annotate("", xy=(30, 80.1), xytext=(60, 80.1),
                arrowprops=dict(arrowstyle="<->", color="#111111", lw=1.2))
    ax.annotate("~2× faster\nvs. SIGReg", xy=(45, 79.8), xytext=(78, 72.0),
                ha="center", fontsize=7.1, fontweight="bold", color="#111111",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9))
    ax.set_xlim(1, 204)
    ax.set_ylim(50, 89.5)
    ax.set_xlabel("Epoch (CIFAR-10 ResNet-18, $2048{\\to}128$, $V{=}4$)")
    ax.set_ylabel("Online linear probe accuracy (%)")
    ax.set_title("(a) Online Probe Learning Curve (1–200 ep)")
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.0)

    # Panel (b): 20-NN accuracy across checkpoints (10, 30, 60, 100, 200)
    ax = axes[1]
    ck_eps = [10, 30, 60, 100, 200]
    markers = {"specgate": "o", "specvar": "^", "sigreg": "D", "vicreg": "s"}
    for m, label, c, ls in methods:
        ys = [100.0 * curves[m][str(e)]["h"]["knn20"] for e in ck_eps]
        lw = 2.1 if m == "specgate" else 1.6
        ax.plot(ck_eps, ys, ls=ls, marker=markers[m], color=c, lw=lw, ms=5.2, label=label)
    ax.set_xticks(ck_eps)
    ax.set_xlabel("Evaluation epoch")
    ax.set_ylabel("20-NN accuracy on $h$ (%)")
    ax.set_ylim(60, 88)
    ax.annotate("+8.1% at ep 10", xy=(10, 70.92), xytext=(32, 65.0),
                fontsize=7.1, fontweight="bold", color=COL["specgate"],
                arrowprops=dict(arrowstyle="->", color=COL["specgate"], lw=0.9))
    ax.set_title("(b) 20-NN Trajectory (10–200 ep)")
    ax.grid(True)

    # Panel (c): Epoch 200 grouped bar chart across 4 metrics
    ax = axes[2]
    metrics = [
        ("Online\nProbe", lambda r: 100.0 * r["online_acc"]),
        ("20-NN\n($h$)",   lambda r: 100.0 * r["h"]["knn20"]),
        ("K-means\n(PCA-10)", lambda r: 100.0 * r["h"]["km10_acc"]),
        ("K-means\n(All-512)", lambda r: 100.0 * r["h"]["km_all_acc"]),
    ]
    x = np.arange(len(metrics))
    w = 0.19
    order = [
        ("sigreg",   "SIGReg",   COL["sigreg"]),
        ("vicreg",   "VICReg",   COL["vicreg"]),
        ("specvar",  "SpecVar",  COL["specvar"]),
        ("specgate", "SpecGate", COL["specgate"]),
    ]
    for idx, (m, short_lbl, c) in enumerate(order):
        vals = [fn(curves[m]["200"]) for _, fn in metrics]
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, color=c, alpha=0.92,
                      edgecolor="black" if m == "specgate" else "none", linewidth=0.7, label=short_lbl)
        if m == "specgate":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=COL["specgate"])
    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _ in metrics], fontsize=7.6)
    ax.set_ylabel("Accuracy at epoch 200 (%)")
    ax.set_ylim(45, 102)
    ax.set_title("(c) 200-Epoch Ceiling (All 4 Metrics)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.6, ncol=2)

    save_fig(fig, "fig_lejepa_cifar10")


# =============================================================================
# FIGURE 4: Official rominay/LeHami Actuated Pendulum (Clean & Noisy-TV)
# =============================================================================
def make_fig_lehami():
    base = ROOT / "results/lehami_official"
    ks = [1, 10, 20, 40, 60]

    def load_ev(name):
        return json.loads((base / name / "eval_results.json").read_text())["eval_last"]

    ev = {
        "clean_ham_sg":  load_ev("clean_ham_specgate_s0"),
        "clean_ham_sr":  load_ev("clean_ham_sigreg_s0"),
        "clean_mlp_sr":  load_ev("clean_mlp_sigreg_s0"),
        "clean_mlp_sg":  load_ev("clean_mlp_specgate_s0"),
        "tv_ham_sg":     load_ev("noisytv_ham_specgate_s0"),
        "tv_ham_sr":     load_ev("noisytv_ham_sigreg_s0"),
        "tv_mlp_sg":     load_ev("noisytv_mlp_specgate_s0"),
        "tv_mlp_sr":     load_ev("noisytv_mlp_sigreg_s0"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.15))
    fig.subplots_adjust(wspace=0.28)

    styles = [
        ("ham_sg", "Ham (a0q) + SpecGate (ours)", COL["specgate"], "-",  "o", 2.2),
        ("ham_sr", "Ham (a0q) + SIGReg (official)", COL["sigreg"],  "--", "D", 1.8),
        ("mlp_sg", "FreeMLP (m1q) + SpecGate",     COL["specvar"],  "-.", "^", 1.8),
        ("mlp_sr", "FreeMLP (m1q) + SIGReg",       COL["vicreg"],   ":",  "s", 1.8),
    ]

    # Panel (a): Clean Actuated Pendulum — Open-Loop State R^2
    ax = axes[0]
    for suf, label, c, ls, mk, lw in styles:
        ys = [ev[f"clean_{suf}"]["horizons"][str(k)]["r2_mlp"] for k in ks]
        ax.plot(ks, ys, ls=ls, marker=mk, color=c, lw=lw, ms=5.4, label=label)
    ax.axhline(0.0, color="#666666", ls=":", lw=0.9)
    ax.set_xticks(ks)
    ax.set_xlabel("Open-loop rollout horizon $k$ (frames)")
    ax.set_ylabel(r"State probe $R^2$ ($\sin\theta, \cos\theta, \omega$)")
    ax.set_ylim(-2.5, 1.12)
    ax.annotate("Still positive (+0.034)\nat $k{=}40$!", xy=(40, 0.034), xytext=(28, 0.56),
                fontsize=6.9, fontweight="bold", color=COL["specgate"],
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color=COL["specgate"], lw=0.9))
    ax.set_title("(a) Clean LeHami: Rollout State $R^2$")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=6.5, frameon=True, framealpha=0.92)

    # Panel (b): Clean Actuated Pendulum — Angle MAE (rad) + spread@60
    ax = axes[1]
    short_names = {
        "ham_sg": "Ham + SpecGate",
        "ham_sr": "Ham + SIGReg",
        "mlp_sg": "MLP + SpecGate",
        "mlp_sr": "MLP + SIGReg",
    }
    for suf, label, c, ls, mk, lw in styles:
        ys = [ev[f"clean_{suf}"]["horizons"][str(k)]["ang_mae_rad"] for k in ks]
        spr = ev[f"clean_{suf}"]["horizons"]["60"]["spread_ratio"]
        ax.plot(ks, ys, ls=ls, marker=mk, color=c, lw=lw, ms=5.4, label=f"{short_names[suf]} (spr={spr:.2f})")
    ax.set_xticks(ks)
    ax.set_xlabel("Open-loop rollout horizon $k$ (frames)")
    ax.set_ylabel("Angle MAE (rad, lower is better)")
    ax.set_ylim(0.0, 1.32)
    ax.annotate("−20% error vs. a0q\n(spread@60 = 0.98)", xy=(60, 0.929), xytext=(4, 1.07),
                fontsize=6.9, fontweight="bold", color=COL["specgate"],
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9),
                arrowprops=dict(arrowstyle="->", color=COL["specgate"], lw=0.9))
    ax.set_title("(b) Clean LeHami: Angle Error & Volume")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=6.3, frameon=True, framealpha=0.94)

    # Panel (c): Noisy-TV Actuated Pendulum — Open-Loop State R^2
    ax = axes[2]
    for suf, label, c, ls, mk, lw in styles:
        ys = [ev[f"tv_{suf}"]["horizons"][str(k)]["r2_mlp"] for k in ks]
        ax.plot(ks, ys, ls=ls, marker=mk, color=c, lw=lw, ms=5.4, label=label)
    ax.axhline(0.0, color="#666666", ls=":", lw=0.9)
    ax.set_xticks(ks)
    ax.set_xlabel("Open-loop rollout horizon $k$ (frames)")
    ax.set_ylabel(r"State probe $R^2$ (Noisy-TV $\rho_{\mathrm{noise}}{\equiv}0$)")
    ax.set_ylim(-1.42, 1.15)
    ax.annotate("MLP+SpecGate\n#1 at $k{=}10$ (+0.881)", xy=(10, 0.881), xytext=(22, 0.82),
                fontsize=6.8, fontweight="bold", color=COL["specvar"],
                arrowprops=dict(arrowstyle="->", color=COL["specvar"], lw=0.9))
    ax.annotate("Ham+SpecGate\n#1 at $k{=}40, 60$", xy=(40, -0.079), xytext=(31, 0.30),
                fontsize=6.8, fontweight="bold", color=COL["specgate"],
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color=COL["specgate"], lw=0.9))
    ax.text(30.5, -1.32, "VICReg & SpecVar(0.5) collapse to static $(L,m)$ (GT $R^2{\\approx}0.06$).",
            ha="center", fontsize=6.2, style="italic", color="#555555",
            bbox=dict(boxstyle="round,pad=0.20", fc="#f8f9fa", ec="#dddddd"))
    ax.set_title("(c) Noisy-TV LeHami: Rollout State $R^2$")
    ax.grid(True)

    save_fig(fig, "fig_lehami_rollout")


def main():
    set_style()
    make_fig_phase_transition()
    make_fig_ibl_and_lc()
    make_fig_lejepa()
    make_fig_lehami()


if __name__ == "__main__":
    main()
