import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, MUTED, GRID = "#222222", "#666666", "#E3E3E3"
C = {"specgate": "#0B5ED7", "specvar": "#0F8B6D", "vicreg": "#D95F02", "sigreg": "#6F42C1", "base": "#9AA3AE"}
def setup():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 6.5,
        "axes.linewidth": 0.5, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans",
        "axes.titlesize": 6.5, "axes.titlepad": 2})
def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
