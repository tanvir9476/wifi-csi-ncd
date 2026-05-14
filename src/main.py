"""NCD-based activity recognition pipeline.

Steps:
  1. Load real CSI samples + labels.
  2. Compute the full pairwise NCD matrix under a chosen compressor.
  3. Stratified train/test split; slice NCD matrix into train and
     test-vs-train sub-matrices.
  4. Run k-NN with precomputed NCD distances.
  5. Visualize: full NCD heatmap, confusion matrix.
  6. Save metrics.

Usage:
    python3 src/main.py --dataset mdelafie --data_dir data/data/mdelafie_80 \\
            --T 1000 --binary --seed 42 --out_dir results_ncd_80_binary
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Allow running as a script from the project root.
sys.path.insert(0, str(Path(__file__).parent))

import classify
import load_data
import ncd
import visualize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("mdelafie",),
                        default="mdelafie",
                        help="Real-CSI dataset to load.")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to the dataset directory.")
    parser.add_argument("--T", type=int, default=1000,
                        help="Time steps per sample (truncated/padded).")
    parser.add_argument("--binary", action="store_true",
                        help="mdelafie: collapse labels to motion vs static.")
    parser.add_argument("--compressor",
                        choices=tuple(ncd.COMPRESSORS.keys()),
                        default="bz2",
                        help="Compressor used inside NCD. "
                             "bz2 is the canonical choice (Cilibrasi-Vitanyi).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Load real CSI ------------------------------------------------
    print(f"[1/5] Loading dataset: {args.dataset} ...")
    samples, labels = load_data.load_mdelafie(
        args.data_dir, T=args.T, binary=args.binary)
    print(f"      {len(samples)} samples, "
          f"{len(set(labels))} classes: {sorted(set(labels))}")

    # ---- 2. Compute full NCD matrix --------------------------------------
    print(f"[2/5] Computing NCD matrix with compressor: {args.compressor} ...")
    M = ncd.ncd_full_matrix(samples, compressor=args.compressor)
    print(f"      matrix shape: {M.shape}, mean NCD: {M[M > 0].mean():.4f}, "
          f"median: {np.median(M[M > 0]):.4f}")
    np.save(out_dir / "ncd_matrix.npy", M)
    with open(out_dir / "ncd_labels.json", "w") as f:
        json.dump(list(labels), f)

    # ---- 3. Stratified train/test split -----------------------------------
    print("[3/5] Train/test split + NCD k-NN classification ...")
    train_idx, test_idx = classify.split_indices(
        labels, test_size=0.25, seed=args.seed)
    y_train = np.array(labels)[train_idx]
    y_test = np.array(labels)[test_idx]
    # Pull the (n_test, n_train) sub-matrix.
    D_test_train = M[np.ix_(test_idx, train_idx)]
    print(f"      train: {len(train_idx)}, test: {len(test_idx)}, "
          f"distance shape: {D_test_train.shape}")

    results = classify.evaluate_knn_ncd(D_test_train, y_train, y_test)
    print()
    print(classify.summary_table(results))
    print()

    # ---- 4. Visualize -----------------------------------------------------
    print("[4/5] Generating figures ...")
    visualize.plot_ncd_heatmap(M, labels, out_dir)
    best = max(results, key=lambda r: r.accuracy)
    visualize.plot_confusion(best.confusion, best.classes, out_dir,
                             title=f"Confusion: {best.name}")

    # ---- 5. Save metrics --------------------------------------------------
    print("[5/5] Saving metrics ...")
    metrics = {
        "dataset": args.dataset,
        "binary": args.binary,
        "compressor": args.compressor,
        "n_samples": len(samples),
        "classes": sorted(set(labels)),
        "ncd_matrix_stats": {
            "mean":   float(M[M > 0].mean()),
            "median": float(np.median(M[M > 0])),
            "min":    float(M[M > 0].min()),
            "max":    float(M.max()),
        },
        "models": [
            {"name": r.name,
             "accuracy": float(r.accuracy),
             "confusion": r.confusion.tolist(),
             "classes": r.classes,
             "precision": (r.precision.tolist()
                           if r.precision is not None else None),
             "recall":    (r.recall.tolist()
                           if r.recall    is not None else None),
             "f1":        (r.f1.tolist()
                           if r.f1        is not None else None),
             "support":   (r.support.tolist()
                           if r.support   is not None else None)}
            for r in results
        ],
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nDone. Outputs in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
