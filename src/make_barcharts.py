"""Generate publication-quality bar charts from the project's metrics JSONs.

Outputs PNGs under ``results_figures/`` for inclusion in the standalone
writeup:

  bar_compressors_pooled.png  --- per-compressor pooled accuracy (best k)
                                  with Clopper-Pearson 95% CI
  bar_compressors_per_k.png   --- per-(compressor, k) accuracy with CIs
  bar_baseline_ladder.png     --- B1 / B2 / B3 best accuracy (no CIs ---
                                  single seed)
  bar_normality.png           --- per-compressor idempotence /
                                  monotonicity / asymmetry / NCD>1
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT     = Path(__file__).parent.parent
OUT_DIR  = ROOT / "results_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COMPRESSORS    = ["gzip", "bz2", "lzma", "zstd"]
COMP_COLORS    = {"gzip": "#7E8B8E", "bz2": "#5F8AB6",
                  "lzma": "#5F9C6A", "zstd": "#C25450"}
KS             = [1, 3, 5, 10]


# ---------- 1. pooled accuracy per compressor (best k), with 95% CI -----------


def load_cv(comp: str) -> dict:
    path = (ROOT / "results_cv" / "cv_metrics.json") if comp == "bz2" \
        else (ROOT / f"results_cv_{comp}" / "cv_metrics.json")
    return json.load(open(path))


def fig_pooled_best_k():
    """One bar per compressor; height = best-k pooled accuracy; error bar = CI."""
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    xs, heights, errs_low, errs_hi, best_ks = [], [], [], [], []
    for comp in COMPRESSORS:
        cv = load_cv(comp)["seed_sweep"]
        best_k = max(cv, key=lambda k: cv[k]["pooled_acc"])
        s      = cv[best_k]
        xs.append(comp)
        heights.append(s["pooled_acc"] * 100)
        errs_low.append((s["pooled_acc"] - s["ci95"][0]) * 100)
        errs_hi.append((s["ci95"][1] - s["pooled_acc"]) * 100)
        best_ks.append(int(best_k))
    x_pos = np.arange(len(xs))
    colors = [COMP_COLORS[c] for c in xs]
    ax.bar(x_pos, heights, yerr=[errs_low, errs_hi],
           color=colors, edgecolor="black", linewidth=0.6,
           capsize=4, error_kw={"linewidth": 1.0})
    # Put value labels INSIDE the bars (just under the top edge) to avoid
    # collision with the title or the error-bar caps.
    for i, (h, k) in enumerate(zip(heights, best_ks)):
        ax.text(i, h - 1.4, f"{h:.2f}%\n($k={k}$)",
                ha="center", va="top", fontsize=9, color="white",
                fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(xs)
    ax.set_ylabel("Pooled accuracy (%)")
    ax.set_ylim(90, 101.5)
    ax.set_title("Best-$k$ pooled accuracy by compressor "
                 "(30 seeds, $n_{\\mathrm{test}}=30$ each)", pad=10)
    ax.axhline(50, ls="--", color="grey", lw=0.6, alpha=0.5,
               label="chance (50%)")
    ax.legend(loc="lower right", fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "bar_compressors_pooled.png", dpi=170)
    plt.close(fig)


# ---------- 2. per-(compressor, k) grouped bars with CIs ---------------------


def fig_per_k():
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    n_groups = len(KS)
    n_bars   = len(COMPRESSORS)
    width    = 0.80 / n_bars
    base_x   = np.arange(n_groups)
    for i, comp in enumerate(COMPRESSORS):
        cv = load_cv(comp)["seed_sweep"]
        heights, lo, hi = [], [], []
        for k in KS:
            s = cv[str(k)]
            heights.append(s["pooled_acc"] * 100)
            lo.append((s["pooled_acc"] - s["ci95"][0]) * 100)
            hi.append((s["ci95"][1] - s["pooled_acc"]) * 100)
        offset = (i - (n_bars - 1) / 2) * width
        ax.bar(base_x + offset, heights, width=width,
               yerr=[lo, hi], capsize=3,
               color=COMP_COLORS[comp], edgecolor="black", linewidth=0.4,
               label=comp, error_kw={"linewidth": 0.8})
    ax.set_xticks(base_x)
    ax.set_xticklabels([f"$k={k}$" for k in KS])
    ax.set_ylabel("Pooled accuracy (%)")
    ax.set_ylim(90, 100.5)
    ax.set_title("Pooled accuracy by compressor $\\times$ $k$  "
                 "(error bars: Clopper--Pearson 95% CI)")
    ax.axhline(50, ls="--", color="grey", lw=0.6, alpha=0.5)
    ax.legend(title="compressor", loc="lower right",
              fontsize=8, ncol=4, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "bar_compressors_per_k.png", dpi=170)
    plt.close(fig)


# ---------- 3. baseline ladder ---------------------------------------------


def fig_baseline_ladder():
    bl = json.load(open(ROOT / "results_baseline_fair" / "metrics.json"))
    # For each tier, take best k-NN accuracy across k.
    tiers = [("B1: ratios (3-D)", bl["B1_ratios_3d"]),
             ("B2: raw concat (90-D)", bl["B2_raw_90d"]),
             ("B3: NCD (90-D)", bl["B3_NCD_90d"])]
    heights, best_ks = [], []
    for _, rows in tiers:
        # Each row {name, accuracy}; pick max accuracy.
        best = max(rows, key=lambda r: r["accuracy"])
        heights.append(best["accuracy"] * 100)
        k = best["name"].split("=")[-1].rstrip(")")
        best_ks.append(k)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    colors = ["#A6A6A6", "#7CA8C7", "#C25450"]
    x = np.arange(len(tiers))
    ax.bar(x, heights, color=colors, edgecolor="black", linewidth=0.6)
    for i, (h, k) in enumerate(zip(heights, best_ks)):
        ax.text(i, h + 0.7, f"{h:.1f}%  ($k={k}$)",
                ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([t[0] for t in tiers])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Best $k$-NN accuracy (%)")
    ax.set_title("Three-tier baseline: dimensionality vs. NCD normalisation\n"
                 "(seed 42, single split)")
    # Annotate the deltas.
    delta_B1B2 = heights[1] - heights[0]
    delta_B2B3 = heights[2] - heights[1]
    ax.annotate("", xy=(1, heights[0] - 5), xytext=(0, heights[0] - 5),
                arrowprops=dict(arrowstyle="->", color="black", lw=0.6))
    ax.text(0.5, heights[0] - 9, f"+{delta_B1B2:.1f} pp\n(dimensionality)",
            ha="center", fontsize=8, color="black")
    ax.annotate("", xy=(2, heights[1] - 5), xytext=(1, heights[1] - 5),
                arrowprops=dict(arrowstyle="->", color="black", lw=0.6))
    ax.text(1.5, heights[1] - 9, f"+{delta_B2B3:.1f} pp\n(NCD)",
            ha="center", fontsize=8, color="black")
    ax.axhline(50, ls="--", color="grey", lw=0.6, alpha=0.5,
               label="chance (50%)")
    ax.legend(loc="upper left", fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "bar_baseline_ladder.png", dpi=170)
    plt.close(fig)


# ---------- 4. normality diagnostics 4-axis -------------------------------


def fig_normality():
    """Four sub-panels: idempotence, monotonicity, asymmetry, NCD>1."""
    data = {}
    for comp in COMPRESSORS:
        rep = json.load(open(ROOT / f"results_normality_{comp}" / "report.json"))
        data[comp] = rep

    fig, axes = plt.subplots(1, 4, figsize=(13, 4))
    panels = [
        ("idempotence (% excess)",
         lambda r: r["idempotence"]["mean"] * 100),
        ("monotonicity violations (%)",
         lambda r: r["monotonicity"]["fraction_violations"] * 100),
        ("asymmetry mean (%)",
         lambda r: r["asymmetry"]["mean"] * 100),
        ("fraction of pairs with NCD $> 1$ (%)",
         lambda r: r["ncd_range"]["fraction_gt_1.0"] * 100),
    ]
    for ax, (title, fn) in zip(axes, panels):
        heights = [fn(data[c]) for c in COMPRESSORS]
        colors  = [COMP_COLORS[c] for c in COMPRESSORS]
        x = np.arange(len(COMPRESSORS))
        ax.bar(x, heights, color=colors, edgecolor="black", linewidth=0.6)
        for i, h in enumerate(heights):
            ax.text(i, h + max(heights) * 0.015,
                    f"{h:.2f}" if h < 10 else f"{h:.1f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(COMPRESSORS)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max(heights) * 1.18 if max(heights) > 0 else 1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.suptitle("Empirical deviations from the four CV2005 normal-compressor"
                 " axioms,  per compressor", y=1.02, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "bar_normality.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ---------- 5. multi-class regime -----------------------------------------


def fig_multiclass():
    # Numbers from the existing tab:real-full and the 8-class metrics.
    rows = [
        ("all conditions, 8-class",     0.125, 0.95),
        ("all conditions, binary",      0.50,  1.00),
        ("40 MHz only, 4-class",        0.25,  0.467),
        ("80 MHz only, 4-class",        0.25,  0.433),
        ("40 MHz binary",               0.50,  0.667),
        ("80 MHz binary",               0.50,  1.00),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    x = np.arange(len(rows))
    chances  = [r[1] * 100 for r in rows]
    bests    = [r[2] * 100 for r in rows]
    width = 0.36
    ax.bar(x - width/2, chances, width=width, color="lightgrey",
           edgecolor="black", linewidth=0.6, label="chance")
    ax.bar(x + width/2, bests,    width=width, color="#C25450",
           edgecolor="black", linewidth=0.6, label="NCD (bz2), best $k$")
    for i, (c, b) in enumerate(zip(chances, bests)):
        ax.text(i + width/2, b + 1.5, f"{b:.1f}%", ha="center",
                va="bottom", fontsize=8)
        ax.text(i - width/2, c + 1.5, f"{c:.1f}%", ha="center",
                va="bottom", fontsize=8, color="dimgrey")
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows], rotation=18, ha="right", fontsize=8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs. chance across regimes")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "bar_multiclass.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_pooled_best_k()
    fig_per_k()
    fig_baseline_ladder()
    fig_normality()
    fig_multiclass()
    print(f"Figures in {OUT_DIR.resolve()}")
