"""
Plot Fig_S1C — PU-mined reliable negatives form a clean, confident negative
pole in the deployment model's score space.

Reads the source data prepared under data_for_figure/:
    Fig_S1C_PU_negative_separation_data.tsv      (long: one row per sample)
    Fig_S1C_PU_negative_separation_summary.tsv   (per-group quantiles)
    Fig_S1C_PU_negative_separation_stats.tsv      (separation AUROC / gaps)

Writes the figure (PNG + PDF) into this test/ directory. Does not touch any
other part of the repo.

Usage:
    python test/plot_pu_negative_separation.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data_for_figure")
OUT_DIR = os.path.dirname(__file__)

ORDER = ["reliable_negative", "unlabeled", "positive"]
COLORS = {"reliable_negative": "#2C7FB8", "unlabeled": "#BDBDBD", "positive": "#D7301F"}
LABELS = {
    "reliable_negative": "PU-mined\nreliable negatives",
    "unlabeled":         "Unlabeled\ncandidates",
    "positive":          "Curated\npositives",
}


def main():
    long = pd.read_csv(os.path.join(DATA, "Fig_S1C_PU_negative_separation_data.tsv"), sep="\t")
    summ = pd.read_csv(os.path.join(DATA, "Fig_S1C_PU_negative_separation_summary.tsv"), sep="\t")
    stats = pd.read_csv(os.path.join(DATA, "Fig_S1C_PU_negative_separation_stats.tsv"), sep="\t")

    n_by_group = long["group"].value_counts().to_dict()
    auroc_pos_rn = float(
        stats.loc[stats["comparison"] == "positive_vs_reliable_negative", "auroc"].iloc[0])
    frac_below = float(
        stats.loc[stats["comparison"] == "frac_RN_below_min_positive", "auroc"].iloc[0])

    def lab(g):
        return f"{LABELS[g]}\n(n={n_by_group[g]:,})"

    plt.rcParams.update({"font.size": 10, "axes.linewidth": 0.8,
                         "xtick.direction": "out", "ytick.direction": "out"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))

    # ---- Panel A: violin of the deployment-model score by group ----
    data = [long.loc[long.group == g, "ppi_raw_logit"].values for g in ORDER]
    parts = ax1.violinplot(data, positions=range(len(ORDER)),
                           showmedians=True, showextrema=True, widths=0.85)
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor(COLORS[ORDER[i]])
        body.set_alpha(0.78)
        body.set_edgecolor("black")
        body.set_linewidth(0.8)
    for key in ("cmedians", "cmaxes", "cmins", "cbars"):
        if key in parts:
            parts[key].set_color("black")
            parts[key].set_linewidth(1.0)
    ax1.set_xticks(range(len(ORDER)))
    ax1.set_xticklabels([lab(g) for g in ORDER], fontsize=8.5)
    ax1.set_ylabel("Deployment-model score  (ppi_raw_logit)")
    ax1.axhline(0, ls="--", lw=0.8, color="0.5", zorder=0)
    ax1.set_title("A   PU-mined negatives form a clean low-score pole",
                  fontsize=10.5, loc="left", fontweight="bold")
    ax1.spines[["top", "right"]].set_visible(False)

    # ---- Panel B: KDE overlay of the three groups ----
    lo, hi = long["ppi_raw_logit"].min(), long["ppi_raw_logit"].max()
    xs = np.linspace(lo, hi, 500)
    for g in ORDER:
        v = long.loc[long.group == g, "ppi_raw_logit"].values
        dens = gaussian_kde(v)(xs)
        ax2.fill_between(xs, dens, alpha=0.45, color=COLORS[g],
                         label=LABELS[g].replace("\n", " ") + f"  (n={n_by_group[g]:,})")
        ax2.plot(xs, dens, color=COLORS[g], lw=1.4)
    ax2.set_xlabel("Deployment-model score  (ppi_raw_logit)")
    ax2.set_ylabel("Density")
    ax2.legend(fontsize=7.5, loc="upper center", frameon=False)
    ax2.set_title(f"B   Near-perfect separation "
                  f"(positives vs RN AUROC = {auroc_pos_rn:.3f})",
                  fontsize=10.5, loc="left", fontweight="bold")
    ax2.spines[["top", "right"]].set_visible(False)

    fig.text(0.5, -0.02,
             f"{frac_below:.1%} of PU-mined reliable negatives score below the "
             f"lowest curated positive — a confident, well-separated negative anchor.",
             ha="center", fontsize=8.5, style="italic")

    fig.tight_layout()
    png = os.path.join(OUT_DIR, "Fig_S1C_PU_negative_separation.png")
    pdf = os.path.join(OUT_DIR, "Fig_S1C_PU_negative_separation.pdf")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print("Saved:")
    print(" ", png)
    print(" ", pdf)


if __name__ == "__main__":
    main()
