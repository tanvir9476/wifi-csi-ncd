"""Classifiers operating on K^t-derived features.

Two modes are supported:
  - **NCD mode** (primary): k-NN on a precomputed Normalized Compression
    Distance matrix. This is the principled approach: NCD approximates the
    Normalized Information Distance (Cilibrasi-Vitanyi 2005), which is a
    universal cognitive similarity metric grounded in K^t-complexity.
  - **Feature-vector mode** (auxiliary baseline): k-NN / decision tree on
    raw compression ratios. Kept for comparison; weaker theoretical
    grounding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_fscore_support,
)


@dataclass
class ClassificationResult:
    name: str
    accuracy: float
    confusion: np.ndarray
    classes: list[str]
    predictions: np.ndarray
    # Per-class precision/recall/F1, aligned with `classes`.
    precision: np.ndarray | None = None
    recall:    np.ndarray | None = None
    f1:        np.ndarray | None = None
    support:   np.ndarray | None = None


def _attach_per_class(r: ClassificationResult, y_true) -> ClassificationResult:
    p, rc, f, sup = precision_recall_fscore_support(
        y_true, r.predictions, labels=r.classes, zero_division=0)
    r.precision, r.recall, r.f1, r.support = p, rc, f, sup
    return r


def split(features: np.ndarray,
          labels: Sequence[str],
          test_size: float = 0.25,
          seed: int = 0) -> tuple[np.ndarray, np.ndarray,
                                  np.ndarray, np.ndarray]:
    """Stratified train/test split (works on either feature arrays or
    indices)."""
    return train_test_split(features, np.array(labels),
                            test_size=test_size,
                            random_state=seed,
                            stratify=labels)


def split_indices(labels: Sequence[str],
                  test_size: float = 0.25,
                  seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Stratified train/test split returning indices only.

    Used for the NCD pipeline, where we want to slice a precomputed
    distance matrix rather than the samples themselves.
    """
    idx = np.arange(len(labels))
    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, random_state=seed, stratify=labels)
    return train_idx, test_idx


# --- NCD-based k-NN ----------------------------------------------------------


def evaluate_knn_ncd(distances_test_train: np.ndarray,
                     y_train: np.ndarray,
                     y_test: np.ndarray,
                     ks: Sequence[int] = (1, 3, 5, 10)
                     ) -> list[ClassificationResult]:
    """k-NN on a precomputed (n_test, n_train) NCD distance matrix."""
    classes = sorted(set(y_train))
    results = []
    for k in ks:
        clf = KNeighborsClassifier(n_neighbors=k, metric="precomputed",
                                   algorithm="brute")
        # sklearn expects square matrices for train; for the predict-side
        # we pass the (n_test, n_train) cross matrix directly.
        # We fit with a dummy zero-matrix of correct shape.
        clf.fit(np.zeros((len(y_train), len(y_train))), y_train)
        preds = clf.predict(distances_test_train)
        acc = accuracy_score(y_test, preds)
        cm = confusion_matrix(y_test, preds, labels=classes)
        r = ClassificationResult(
            name=f"NCD k-NN (k={k})",
            accuracy=acc,
            confusion=cm,
            classes=classes,
            predictions=preds,
        )
        results.append(_attach_per_class(r, y_test))
    return results


# --- Feature-vector baselines (k-NN, decision tree) --------------------------
# Kept as ancillary comparison; not the headline method anymore.


def _numpy_knn_predict(X_train: np.ndarray, y_train: np.ndarray,
                       X_test:  np.ndarray, k: int) -> np.ndarray:
    """Pure-numpy Euclidean k-NN, no sklearn distance kernel.

    Needed because on some macOS / OpenBLAS combinations sklearn's
    ArgKmin32 ColumnByColumn distance kernel calls threadpoolctl,
    which raises ``AttributeError: 'NoneType' object has no attribute
    'split'`` during library inspection. Pure numpy avoids the issue.
    """
    # (n_test, n_train) squared-Euclidean distances.
    diff = X_test[:, None, :] - X_train[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", diff, diff)
    nn_idx = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
    preds = np.empty(len(X_test), dtype=y_train.dtype)
    for i in range(len(X_test)):
        labels_i = y_train[nn_idx[i]]
        uniq, counts = np.unique(labels_i, return_counts=True)
        preds[i] = uniq[np.argmax(counts)]
    return preds


def evaluate_knn(X_train: np.ndarray, y_train: np.ndarray,
                 X_test:  np.ndarray, y_test:  np.ndarray,
                 ks: Sequence[int] = (1, 3, 5, 10)
                 ) -> list[ClassificationResult]:
    classes = sorted(set(y_train))
    results = []
    for k in ks:
        preds = _numpy_knn_predict(X_train, y_train, X_test, k=k)
        acc = accuracy_score(y_test, preds)
        cm = confusion_matrix(y_test, preds, labels=classes)
        r = ClassificationResult(
            name=f"ratio k-NN (k={k})",
            accuracy=acc,
            confusion=cm,
            classes=classes,
            predictions=preds,
        )
        results.append(_attach_per_class(r, y_test))
    return results


def evaluate_tree(X_train: np.ndarray, y_train: np.ndarray,
                  X_test:  np.ndarray, y_test:  np.ndarray,
                  max_depth: int = 5) -> ClassificationResult:
    classes = sorted(set(y_train))
    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=0)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds, labels=classes)
    r = ClassificationResult(
        name=f"ratio DecisionTree (depth<={max_depth})",
        accuracy=acc,
        confusion=cm,
        classes=classes,
        predictions=preds,
    )
    return _attach_per_class(r, y_test)


def summary_table(results: Sequence[ClassificationResult]) -> str:
    lines = [f"{'Model':<32s}  {'Accuracy':>8s}",
             "-" * 44]
    for r in results:
        lines.append(f"{r.name:<32s}  {r.accuracy * 100:>7.2f}%")
    return "\n".join(lines)
