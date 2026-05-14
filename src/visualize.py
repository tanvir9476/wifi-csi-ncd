"""Plotting routines that produce the three "money figures" of the paper.

1. Compression-ratio histograms per activity class    -> hist_<compressor>.png
2. Scatter of (gzip ratio, lzma ratio) colored by class -> scatter.png
3. Confusion matrix for the best classifier             -> confusion.png

All figures are written to results/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np


COMPRESSORS = ("gzip", "lzma", "zstd")


def _activity_palette(classes: Sequence[str]) -> dict[str, str]:
    cmap = plt.get_cmap("tab10")
    return {c: cmap(i % 10) for i, c in enumerate(sorted(set(classes)))}


def plot_histograms(features: np.ndarray,
                    labels: Sequence[str],
                    out_dir: Path) -> None:
    """One histogram per compressor; activities overlaid."""
    out_dir.mkdir(parents=True, exist_ok=True)
    palette = _activity_palette(labels)
    classes = sorted(set(labels))
    labels = np.array(labels)

    for j, comp in enumerate(COMPRESSORS):
        fig, ax = plt.subplots(figsize=(7, 4))
        for c in classes:
            mask = labels == c
            ax.hist(features[mask, j], bins=30, alpha=0.5,
                    color=palette[c], label=c, density=True)
        ax.set_xlabel(f"{comp} compression ratio  (= |comp(x)| / |x|)")
        ax.set_ylabel("density")
        ax.set_title(f"K^t upper bound via {comp}: per-activity distribution")
        ax.legend(loc="best", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / f"hist_{comp}.png", dpi=150)
        plt.close(fig)


def plot_scatter(features: np.ndarray,
                 labels: Sequence[str],
                 out_dir: Path,
                 axes: tuple[str, str] = ("gzip", "lzma")) -> None:
    """Scatter of two compressors' ratios, colored by activity."""
    out_dir.mkdir(parents=True, exist_ok=True)
    palette = _activity_palette(labels)
    labels_arr = np.array(labels)
    idx = {c: i for i, c in enumerate(COMPRESSORS)}
    i, j = idx[axes[0]], idx[axes[1]]

    fig, ax = plt.subplots(figsize=(6, 6))
    for c in sorted(set(labels)):
        mask = labels_arr == c
        ax.scatter(features[mask, i], features[mask, j],
                   s=18, alpha=0.7, color=palette[c], label=c,
                   edgecolors="none")
    ax.set_xlabel(f"{axes[0]} ratio")
    ax.set_ylabel(f"{axes[1]} ratio")
    ax.set_title(f"K^t feature space: {axes[0]} vs {axes[1]}")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / f"scatter_{axes[0]}_vs_{axes[1]}.png", dpi=150)
    plt.close(fig)


def plot_ncd_heatmap(ncd_matrix: np.ndarray,
                     labels: Sequence[str],
                     out_dir: Path,
                     filename: str = "ncd_heatmap.png") -> None:
    """Heatmap of the full NCD matrix, with samples sorted by class.

    Same-class blocks should be visibly cooler (lower NCD) than
    off-diagonal blocks, evidencing that NCD is class-discriminative.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_arr = np.array(labels)
    order = np.argsort(labels_arr, kind="stable")
    M = ncd_matrix[np.ix_(order, order)]
    sorted_labels = labels_arr[order]
    # Compute class-boundary indices for tick lines.
    boundaries = [0]
    for i in range(1, len(sorted_labels)):
        if sorted_labels[i] != sorted_labels[i - 1]:
            boundaries.append(i)
    boundaries.append(len(sorted_labels))
    class_names = []
    centers = []
    for s, e in zip(boundaries[:-1], boundaries[1:]):
        class_names.append(sorted_labels[s])
        centers.append((s + e) / 2)

    fig, ax = plt.subplots(figsize=(7, 6))
    # Robust color scaling: clip extreme tails.
    vmin = float(np.percentile(M[M > 0], 2)) if (M > 0).any() else 0.0
    vmax = float(np.percentile(M, 98))
    im = ax.imshow(M, cmap="viridis", vmin=vmin, vmax=vmax,
                   interpolation="nearest")
    for b in boundaries[1:-1]:
        ax.axhline(b - 0.5, color="white", lw=0.7, alpha=0.6)
        ax.axvline(b - 0.5, color="white", lw=0.7, alpha=0.6)
    ax.set_xticks(centers)
    ax.set_yticks(centers)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_title("Normalized Compression Distance (sorted by class)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="NCD")
    fig.tight_layout()
    fig.savefig(out_dir / filename, dpi=150)
    plt.close(fig)


def plot_confusion(confusion: np.ndarray,
                   classes: Sequence[str],
                   out_dir: Path,
                   title: str = "Confusion matrix") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Row-normalize for readability.
    cm = confusion.astype(float)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm = np.divide(cm, row_sums, where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)

    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "black",
                    fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion.png", dpi=150)
    plt.close(fig)
