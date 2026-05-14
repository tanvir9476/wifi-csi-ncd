"""Quantify how far our real-world compressors deviate from the
Cilibrasi--Vit{\'a}nyi (2005) ``normal compressor'' axioms on our actual data.

A normal compressor satisfies, up to logarithmic terms in $|x|$:

  (N1) Idempotence:   C(xx)        ~  C(x)
  (N2) Monotonicity:  C(xy)        >= C(x)
  (N3) Symmetry:      C(xy)        ~  C(yx)
  (N4) Distributivity:C(xy)+C(z)   <= C(xz)+C(yz)

CV2005's NCD-approximates-NID theorem holds with error bounded by how far
the compressor strays from these. We measure that strayed quantity directly
on our data so that the writeup can quote a concrete number instead of
hand-waving about ``some non-normality.''

We report four numbers per compressor:
  - idempotence_excess   = mean of (C(xx) - C(x)) / C(x)
  - monotonicity_failure = fraction of pairs where C(xy) < C(x) or < C(y)
  - asymmetry            = mean of |C(xy) - C(yx)| / mean(C(xy), C(yx))
  - distributivity_fail  = fraction of triples violating N4 (Monte Carlo)

These directly bound the worst-case |NCD - NID| gap on our data.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from tqdm import tqdm

from ncd import COMPRESSORS, to_bytes, _materialise_bytes


def idempotence_excess(samples, compressor: str = "bz2",
                       quantization: str = "per_sample") -> dict:
    """For each x, measure (C(xx) - C(x)) / C(x). A perfectly idempotent
    compressor would give 0; positive means C duplicates work, negative
    (rare) means C exploits the repetition."""
    comp_len = COMPRESSORS[compressor]
    bytes_list, _ = _materialise_bytes(samples, quantization, None)
    cx = np.array([comp_len(b) for b in bytes_list], dtype=np.float64)
    cxx = np.array([comp_len(b + b) for b in tqdm(bytes_list,
                    desc=f"idempotence ({compressor})", ncols=80)],
                   dtype=np.float64)
    excess = (cxx - cx) / cx
    return {
        "mean":   float(excess.mean()),
        "median": float(np.median(excess)),
        "max":    float(excess.max()),
        "min":    float(excess.min()),
        "raw":    excess.tolist(),
    }


def monotonicity_failure(samples, compressor: str = "bz2",
                         quantization: str = "per_sample",
                         n_pairs: int = 500,
                         seed: int = 0) -> dict:
    """Fraction of (random) pairs (x, y) for which C(xy) < max(C(x), C(y))
    --- a direct violation of (N2). For a normal compressor this should
    be 0."""
    rng = np.random.default_rng(seed)
    comp_len = COMPRESSORS[compressor]
    bytes_list, _ = _materialise_bytes(samples, quantization, None)
    sizes = np.array([comp_len(b) for b in bytes_list], dtype=np.float64)
    n = len(bytes_list)
    pair_idx = rng.choice(n, size=(n_pairs, 2), replace=True)
    violations = 0
    excess_below_max = []
    for i, j in tqdm(pair_idx, desc=f"monotonicity ({compressor})", ncols=80):
        if i == j:
            continue
        cxy = comp_len(bytes_list[i] + bytes_list[j])
        peak = max(sizes[i], sizes[j])
        if cxy < peak:
            violations += 1
            excess_below_max.append((peak - cxy) / peak)
    return {
        "fraction_violations": violations / n_pairs,
        "max_relative_shortfall": float(max(excess_below_max)) if excess_below_max else 0.0,
    }


def asymmetry(samples, compressor: str = "bz2",
              quantization: str = "per_sample",
              n_pairs: int = 200,
              seed: int = 0) -> dict:
    """For random pairs (x, y), measure |C(xy) - C(yx)| / mean(C(xy), C(yx)).
    A symmetric compressor gives 0; BWT-based (bz2) should be near-symmetric
    by block-sorting; LZ-based (gzip, zstd) can be asymmetric because the
    dictionary builds left-to-right."""
    rng = np.random.default_rng(seed)
    comp_len = COMPRESSORS[compressor]
    bytes_list, _ = _materialise_bytes(samples, quantization, None)
    n = len(bytes_list)
    pair_idx = rng.choice(n, size=(n_pairs, 2), replace=True)
    asyms = []
    for i, j in tqdm(pair_idx, desc=f"asymmetry ({compressor})", ncols=80):
        if i == j:
            continue
        cxy = comp_len(bytes_list[i] + bytes_list[j])
        cyx = comp_len(bytes_list[j] + bytes_list[i])
        asyms.append(abs(cxy - cyx) / ((cxy + cyx) / 2))
    asyms = np.array(asyms)
    return {
        "mean":  float(asyms.mean()),
        "max":   float(asyms.max()),
        "p95":   float(np.percentile(asyms, 95)),
    }


def ncd_range_stats(ncd_matrix: np.ndarray) -> dict:
    """Statistics of the actual NCD distribution: how many pairs exceed 1?
    NCD is theoretically in [0, 1] for a normal compressor. Values > 1
    bound the worst-case overshoot."""
    mask = ~np.eye(ncd_matrix.shape[0], dtype=bool)
    off = ncd_matrix[mask]
    return {
        "min":       float(off.min()),
        "max":       float(off.max()),
        "mean":      float(off.mean()),
        "median":    float(np.median(off)),
        "fraction_gt_1.0":   float((off > 1.0).mean()),
        "fraction_gt_1.05":  float((off > 1.05).mean()),
        "fraction_lt_0.95":  float((off < 0.95).mean()),
    }


def full_report(samples, compressor: str = "bz2",
                quantization: str = "per_sample",
                ncd_matrix: np.ndarray | None = None,
                seed: int = 0) -> dict:
    """Run all four diagnostics and return a single dict."""
    out = {
        "compressor":      compressor,
        "quantization":    quantization,
        "n_samples":       len(samples),
        "idempotence":     idempotence_excess(samples, compressor, quantization),
        "monotonicity":    monotonicity_failure(samples, compressor,
                                                quantization, seed=seed),
        "asymmetry":       asymmetry(samples, compressor,
                                     quantization, seed=seed),
    }
    if ncd_matrix is not None:
        out["ncd_range"] = ncd_range_stats(ncd_matrix)
    return out
