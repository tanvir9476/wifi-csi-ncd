"""Cross-validation harness for the headline NCD experiment.

Two evaluations:
  - **k-fold CV**: stratified 5-fold over the loaded dataset; each fold
    uses the slice of the (precomputed) full NCD matrix corresponding to
    its train/test indices.
  - **Seed sweep**: repeated random stratified 75/25 splits across
    multiple seeds; report mean accuracy and Clopper-Pearson 95% CI.

Both report per-k accuracy across all reps; the headline becomes
``mean acc (95% CI)'' rather than a single point estimate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).parent))
import classify
import load_data
import ncd


def clopper_pearson_ci(successes: int, n: int, alpha: float = 0.05
                       ) -> tuple[float, float]:
    """Two-sided Clopper-Pearson 1 - alpha CI for a binomial proportion.

    Standard exact CI. When successes = n the upper bound is 1; when
    successes = 0 the lower bound is 0. We use it because the
    asymptotic-normal approximation degenerates near these boundaries.
    """
    if successes == 0:
        lower = 0.0
    else:
        lower = beta.ppf(alpha / 2, successes, n - successes + 1)
    if successes == n:
        upper = 1.0
    else:
        upper = beta.ppf(1 - alpha / 2, successes + 1, n - successes)
    return float(lower), float(upper)


def kfold_eval(M: np.ndarray, labels, n_splits: int = 5,
               ks=(1, 3, 5, 10), seed: int = 0):
    """Stratified k-fold CV using the precomputed full NCD matrix.

    Returns a dict mapping k -> list of fold accuracies (one per fold).
    """
    labels_arr = np.array(labels)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_results = {k: [] for k in ks}
    for train_idx, test_idx in skf.split(np.zeros(len(labels)), labels_arr):
        D_test_train = M[np.ix_(test_idx, train_idx)]
        y_tr, y_te = labels_arr[train_idx], labels_arr[test_idx]
        results = classify.evaluate_knn_ncd(D_test_train, y_tr, y_te, ks=ks)
        for r in results:
            k = int(r.name.split("=")[1].rstrip(")"))
            fold_results[k].append(float(r.accuracy))
    return fold_results


def seed_sweep_eval(M: np.ndarray, labels, n_seeds: int = 30,
                    test_size: float = 0.25, ks=(1, 3, 5, 10)):
    """Repeated random stratified split.

    Returns a dict mapping k -> list of accuracies (one per seed) plus
    aggregate over total trials (for Clopper-Pearson on the pooled
    binomial: total correct / total test count).
    """
    labels_arr = np.array(labels)
    per_k_acc = {k: [] for k in ks}
    per_k_pool = {k: {"correct": 0, "total": 0} for k in ks}
    for s in range(n_seeds):
        idx = np.arange(len(labels))
        tr_idx, te_idx = train_test_split(
            idx, test_size=test_size, random_state=s, stratify=labels_arr)
        D = M[np.ix_(te_idx, tr_idx)]
        y_tr, y_te = labels_arr[tr_idx], labels_arr[te_idx]
        results = classify.evaluate_knn_ncd(D, y_tr, y_te, ks=ks)
        for r in results:
            k = int(r.name.split("=")[1].rstrip(")"))
            acc = float(r.accuracy)
            per_k_acc[k].append(acc)
            per_k_pool[k]["correct"] += int(round(acc * len(y_te)))
            per_k_pool[k]["total"]   += len(y_te)
    out = {}
    for k in ks:
        accs = np.array(per_k_acc[k])
        lo, hi = clopper_pearson_ci(per_k_pool[k]["correct"],
                                    per_k_pool[k]["total"])
        out[k] = {
            "per_seed_acc": accs.tolist(),
            "mean":         float(accs.mean()),
            "std":          float(accs.std()),
            "pooled_correct": per_k_pool[k]["correct"],
            "pooled_total":   per_k_pool[k]["total"],
            "pooled_acc":     per_k_pool[k]["correct"] /
                              per_k_pool[k]["total"],
            "ci95":         [lo, hi],
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--binary", action="store_true")
    p.add_argument("--compressor", default="bz2",
                   choices=tuple(ncd.COMPRESSORS.keys()))
    p.add_argument("--ncd_matrix", default=None,
                   help="Optional path to a precomputed NCD matrix .npy file. "
                        "If provided, we skip recomputation.")
    p.add_argument("--out_dir", default="results_cv")
    p.add_argument("--n_seeds", type=int, default=30)
    p.add_argument("--n_folds", type=int, default=5)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data ...")
    samples, labels = load_data.load_mdelafie(
        args.data_dir, T=args.T, binary=args.binary)
    print(f"  {len(samples)} samples")

    if args.ncd_matrix and Path(args.ncd_matrix).exists():
        print(f"Loading NCD matrix from {args.ncd_matrix}")
        M = np.load(args.ncd_matrix)
    else:
        print(f"Computing NCD matrix ({args.compressor}) ...")
        M = ncd.ncd_full_matrix(samples, compressor=args.compressor,
                                include_diagonal=True)
        np.save(out_dir / f"ncd_matrix_{args.compressor}.npy", M)

    print(f"\n=== {args.n_folds}-fold stratified CV ===")
    fold_results = kfold_eval(M, labels, n_splits=args.n_folds)
    for k, accs in fold_results.items():
        print(f"  k={k:<3d}  per-fold acc: {[f'{a*100:.1f}%' for a in accs]}  "
              f"mean = {np.mean(accs)*100:.2f}%")

    print(f"\n=== {args.n_seeds}-seed repeated random split (75/25) ===")
    seed_results = seed_sweep_eval(M, labels, n_seeds=args.n_seeds)
    for k, s in seed_results.items():
        print(f"  k={k:<3d}  pooled acc = {s['pooled_acc']*100:.2f}%  "
              f"(95% CI [{s['ci95'][0]*100:.2f}%, {s['ci95'][1]*100:.2f}%], "
              f"n={s['pooled_total']})")

    with open(out_dir / "cv_metrics.json", "w") as f:
        json.dump({
            "compressor": args.compressor,
            "n_samples": len(samples),
            "kfold": {str(k): v for k, v in fold_results.items()},
            "seed_sweep": {str(k): v for k, v in seed_results.items()},
        }, f, indent=2)
    print(f"\nMetrics saved to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
