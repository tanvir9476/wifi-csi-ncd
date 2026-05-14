"""Run the *baseline* raw-compression-ratio classifier on the same data.

This is the pre-NCD approach: each sample is reduced to a 3-D feature
vector of (gzip, lzma, zstd) compression ratios, then classified by
k-NN in Euclidean feature space. We keep it as a sanity-check baseline
for the writeup's "NCD vs raw ratios" comparison.

Usage:
    python3 src/baseline_ratio.py --data_dir data/data/mdelafie_80 \\
                                   --T 1000 --binary --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import classify
import compress
import load_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--T", type=int, default=1000)
    parser.add_argument("--binary", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", default="results_baseline_ratio")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)

    samples, labels = load_data.load_mdelafie(
        args.data_dir, T=args.T, binary=args.binary)
    print(f"{len(samples)} samples, classes: {sorted(set(labels))}")

    features = np.stack([compress.compression_features(x)
                         for x in tqdm(samples, ncols=80)])

    X_train, X_test, y_train, y_test = classify.split(
        features, labels, test_size=0.25, seed=args.seed)
    knn = classify.evaluate_knn(X_train, y_train, X_test, y_test)
    tree = classify.evaluate_tree(X_train, y_train, X_test, y_test)
    results = knn + [tree]

    print()
    print(classify.summary_table(results))

    metrics = {
        "models": [
            {"name": r.name,
             "accuracy": float(r.accuracy),
             "confusion": r.confusion.tolist(),
             "classes": r.classes}
            for r in results
        ],
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
