"""Three-tier baseline ladder for the project's headline comparison.

The original ``baseline_ratio.py`` compares a 3-D feature (gzip/lzma/zstd
ratios) to NCD's effectively-90-D pairwise distance. That confounds two
things at once: feature *dimensionality* and feature *normalization*. To
isolate the contribution of the NCD normalization, we provide three
baselines, all using k-NN:

  B1. ``ratios_3d``: per-sample (gzip, lzma, zstd) compression ratios as
      a 3-D feature vector. (The original baseline.)

  B2. ``raw_concat_90d``: per-test-sample, a 90-D vector of *raw* (not
      NCD-normalised) concatenation lengths
            v_i = C(test, train_i),
      i.e. exactly the un-normalised numerator of NCD. Same
      dimensionality as NCD (90), missing only the normalisation.

  B3. ``ncd_90d``: the headline method. NCD distance vector.

Comparing B2 and B3 cleanly answers ``did the CV2005 normalisation buy
us anything beyond raw concatenation length?'' --- which is the
question the writeup wanted to answer but couldn't, before this fix.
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
import ncd


def raw_concat_distance(test_samples, train_samples,
                        compressor: str = "bz2",
                        quantization: str = "per_sample") -> np.ndarray:
    """(n_test, n_train) matrix of raw concatenation lengths.

    M[i, j] = C(test[i] ++ train[j]). No normalisation. Used as a feature
    matrix for k-NN; the classifier sees a 90-D vector per test sample.
    """
    comp_len = ncd.COMPRESSORS[compressor]
    train_bytes, _ = ncd._materialise_bytes(train_samples, quantization, None)
    test_bytes, _ = ncd._materialise_bytes(test_samples, quantization, None)
    nt, nr = len(test_bytes), len(train_bytes)
    M = np.zeros((nt, nr), dtype=np.float32)
    pairs = [(i, j) for i in range(nt) for j in range(nr)]
    for i, j in tqdm(pairs, desc=f"raw-concat ({compressor})", ncols=80):
        M[i, j] = comp_len(test_bytes[i] + train_bytes[j])
    return M


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--T", type=int, default=1000)
    parser.add_argument("--binary", action="store_true")
    parser.add_argument("--compressor", default="bz2",
                        choices=tuple(ncd.COMPRESSORS.keys()))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", default="results_baseline_fair")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data ...")
    samples, labels = load_data.load_mdelafie(
        args.data_dir, T=args.T, binary=args.binary)
    labels_arr = np.array(labels)
    print(f"  {len(samples)} samples, classes: {sorted(set(labels))}")

    # Common train/test split for fair comparison across all three tiers.
    train_idx, test_idx = classify.split_indices(labels, test_size=0.25,
                                                 seed=args.seed)
    y_train, y_test = labels_arr[train_idx], labels_arr[test_idx]
    train_samples = [samples[i] for i in train_idx]
    test_samples  = [samples[i] for i in test_idx]

    print()
    print("=" * 60)
    print("B1 -- ratios_3d (per-sample 3-D compression ratios)")
    print("=" * 60)
    feat_3d = np.stack([compress.compression_features(x)
                        for x in tqdm(samples, ncols=80)])
    X_tr, X_te = feat_3d[train_idx], feat_3d[test_idx]
    r1 = classify.evaluate_knn(X_tr, y_train, X_te, y_test)

    print()
    print("=" * 60)
    print(f"B2 -- raw_concat_90d (un-normalised concat lengths, {args.compressor})")
    print("=" * 60)
    raw = raw_concat_distance(test_samples, train_samples,
                              compressor=args.compressor)
    # Use the (n_test, n_train) raw lengths as a 90-D feature vector and
    # run a standard (Euclidean) k-NN.
    r2 = classify.evaluate_knn(
        # train ``features'' are zero rows (we use precomputed test features only)
        # so we compute a train-vs-train raw matrix too:
        raw_concat_distance(train_samples, train_samples,
                            compressor=args.compressor),
        y_train, raw, y_test)

    print()
    print("=" * 60)
    print(f"B3 -- NCD_90d (CV2005 NCD distance, {args.compressor})")
    print("=" * 60)
    # full matrix gets us train-train and test-train sub-matrices.
    M_all = ncd.ncd_full_matrix(samples, compressor=args.compressor,
                                include_diagonal=True)
    D_test_train = M_all[np.ix_(test_idx, train_idx)]
    r3 = classify.evaluate_knn_ncd(D_test_train, y_train, y_test)

    print()
    print("=" * 60)
    print("Summary")
    print("=" * 60)
    for name, results in [("B1 ratios_3d", r1),
                          ("B2 raw_concat_90d", r2),
                          ("B3 NCD_90d", r3)]:
        best = max(results, key=lambda r: r.accuracy)
        print(f"  {name:<25s} best: {best.name:<25s} acc {best.accuracy*100:.2f}%")

    metrics = {
        "B1_ratios_3d":  [{"name": r.name, "accuracy": float(r.accuracy)} for r in r1],
        "B2_raw_90d":    [{"name": r.name, "accuracy": float(r.accuracy)} for r in r2],
        "B3_NCD_90d":    [{"name": r.name, "accuracy": float(r.accuracy)} for r in r3],
        "compressor":    args.compressor,
        "seed":          args.seed,
        "n_train":       len(train_idx),
        "n_test":        len(test_idx),
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics in {out_dir.resolve()}")


if __name__ == "__main__":
    main()
