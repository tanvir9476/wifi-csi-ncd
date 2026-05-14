"""Normalized Compression Distance (NCD).

NCD is a computable proxy for the Normalized Information Distance (NID) of
Bennett, Gacs, Li, Vitanyi, and Zurek (1998), formally introduced by
Cilibrasi and Vitanyi (2005). It is defined for a compressor C as:

    NCD_C(x, y) = (C(xy) - min(C(x), C(y))) / max(C(x), C(y))

where xy is the byte-level concatenation of x and y, and C(z) is the byte
length of the compressed representation of z.

Properties (Cilibrasi-Vitanyi, IEEE IT 2005):
  - Non-negativity: NCD_C(x, y) >= 0.
  - Identity: NCD_C(x, x) ~= 0 (up to small compressor noise).
  - Symmetry: NCD_C(x, y) ~= NCD_C(y, x).
  - Quasi-triangle inequality (with compressor-specific error term).
  - For an "ideal" compressor C^* (i.e. one that approximates K^t),
    NCD_C* approximates the Normalized Information Distance NID, which
    is a universal cognitive similarity metric.

We use NCD as a distance for k-nearest-neighbour classification with
precomputed distances. This replaces the earlier ad-hoc "raw compression
ratios as features" approach with a metric that is mathematically derived
from K^t-complexity.
"""

from __future__ import annotations

import gzip
import lzma
import bz2
from typing import Callable, Sequence

import numpy as np
import zstandard as zstd
from tqdm import tqdm

# Reusable zstd instance.
_ZSTD = zstd.ZstdCompressor(level=22)


# --- Byte-encoding (must match compress.py) ------------------------------------


def to_bytes(x: np.ndarray,
             quantization: str = "per_sample",
             global_lo: float | None = None,
             global_hi: float | None = None) -> bytes:
    """Quantize a float32 sample to int8 and serialize to bytes.

    Two quantization modes:
      - 'per_sample': rescale each sample's min/max to [-127, 127] independently.
        Makes NCD invariant to per-capture amplitude drift (e.g. receiver-gain
        differences). Appropriate when temporal *pattern* is the discriminative
        signal and absolute amplitude is uninformative.
      - 'global': rescale using a corpus-wide (lo, hi). Preserves cross-sample
        amplitude comparability; recommended when absolute amplitude itself
        carries class information.

    The course-theoretic argument that compression length upper-bounds K^t
    holds for either; the *meaning* of NCD depends on which mode is used.
    """
    arr = np.asarray(x, dtype=np.float32)
    if quantization == "global":
        assert global_lo is not None and global_hi is not None, \
            "global quantization requires global_lo/global_hi"
        lo, hi = global_lo, global_hi
    elif quantization == "per_sample":
        lo, hi = float(arr.min()), float(arr.max())
    else:
        raise ValueError(f"unknown quantization: {quantization!r}")
    if hi - lo < 1e-9:
        q = np.zeros_like(arr, dtype=np.int8)
    else:
        norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        q = np.round(norm * 254 - 127).astype(np.int8)
    return np.ascontiguousarray(q).tobytes()


def corpus_global_range(samples) -> tuple[float, float]:
    """Compute corpus-wide min/max for use with quantization='global'."""
    lo = min(float(np.min(s)) for s in samples)
    hi = max(float(np.max(s)) for s in samples)
    return lo, hi


# --- Compressor families ------------------------------------------------------


def _gzip_len(b: bytes) -> int:
    return len(gzip.compress(b, compresslevel=9))


def _lzma_len(b: bytes) -> int:
    return len(lzma.compress(b, preset=9 | lzma.PRESET_EXTREME))


def _zstd_len(b: bytes) -> int:
    return len(_ZSTD.compress(b))


def _bz2_len(b: bytes) -> int:
    return len(bz2.compress(b, compresslevel=9))


COMPRESSORS: dict[str, Callable[[bytes], int]] = {
    "gzip": _gzip_len,
    "lzma": _lzma_len,
    "zstd": _zstd_len,
    "bz2":  _bz2_len,   # Burrows-Wheeler --- the canonical NCD compressor
                        # (CompLearn, Cilibrasi-Vitanyi 2005).
}


# --- Core NCD computation -----------------------------------------------------


def ncd(xb: bytes, yb: bytes, comp_len: Callable[[bytes], int]) -> float:
    """Compute NCD_C(x, y) given raw byte representations and a compressor
    function `comp_len(bytes) -> int` returning compressed-length in bytes.
    """
    cx = comp_len(xb)
    cy = comp_len(yb)
    cxy = comp_len(xb + yb)
    return (cxy - min(cx, cy)) / max(cx, cy)


def _materialise_bytes(samples, quantization, global_range):
    if quantization == "global":
        if global_range is None:
            global_range = corpus_global_range(samples)
        lo, hi = global_range
        return [to_bytes(s, "global", lo, hi) for s in samples], (lo, hi)
    return [to_bytes(s, "per_sample") for s in samples], None


def ncd_full_matrix(samples: Sequence[np.ndarray],
                    compressor: str = "bz2",
                    quantization: str = "per_sample",
                    global_range: tuple[float, float] | None = None,
                    include_diagonal: bool = True,
                    progress: bool = True) -> np.ndarray:
    """Compute the full NCD matrix between every pair of samples.

    Returns an (N, N) matrix M where M[i, j] = NCD(samples[i], samples[j]).

    Parameters
    ----------
    quantization : 'per_sample' or 'global' (see ``to_bytes``).
    include_diagonal : if True, compute NCD(x_i, x_i) honestly (a small
        positive value reflecting compressor non-idempotence). If False,
        the diagonal stays at 0 (the historical default; gives the
        misleading impression that the compressor is exactly idempotent).
    """
    comp_len = COMPRESSORS[compressor]
    N = len(samples)
    bytes_list, _ = _materialise_bytes(samples, quantization, global_range)
    sizes = np.array([comp_len(b) for b in bytes_list], dtype=np.float64)

    M = np.zeros((N, N), dtype=np.float32)
    pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    iterator = tqdm(pairs, desc=f"NCD pairs ({compressor})", ncols=80) \
        if progress else pairs
    for i, j in iterator:
        cxy = comp_len(bytes_list[i] + bytes_list[j])
        d = (cxy - min(sizes[i], sizes[j])) / max(sizes[i], sizes[j])
        M[i, j] = d
        M[j, i] = d

    if include_diagonal:
        # Honest self-distance: NCD(x, x) = (C(xx) - C(x)) / C(x).
        # For a perfectly idempotent compressor this would be 0; for real
        # compressors it is a small positive number that quantifies the
        # idempotence-violation magnitude.
        diag_iter = tqdm(range(N), desc=f"NCD diag ({compressor})", ncols=80) \
            if progress else range(N)
        for i in diag_iter:
            cxx = comp_len(bytes_list[i] + bytes_list[i])
            M[i, i] = (cxx - sizes[i]) / sizes[i]
    return M


def ncd_cross_matrix(train_samples: Sequence[np.ndarray],
                     test_samples: Sequence[np.ndarray],
                     compressor: str = "bz2",
                     quantization: str = "per_sample",
                     global_range: tuple[float, float] | None = None,
                     progress: bool = True) -> np.ndarray:
    """Compute NCD between every test sample and every training sample.

    Returns an (n_test, n_train) matrix M where M[i, j] = NCD(test[i], train[j]).
    """
    comp_len = COMPRESSORS[compressor]
    train_bytes, _ = _materialise_bytes(train_samples, quantization, global_range)
    test_bytes, _ = _materialise_bytes(test_samples, quantization, global_range)
    train_sizes = np.array([comp_len(b) for b in train_bytes],
                           dtype=np.float64)
    test_sizes = np.array([comp_len(b) for b in test_bytes],
                          dtype=np.float64)

    nt, nr = len(test_bytes), len(train_bytes)
    M = np.zeros((nt, nr), dtype=np.float32)
    pairs = [(i, j) for i in range(nt) for j in range(nr)]
    iterator = tqdm(pairs, desc=f"NCD cross ({compressor})", ncols=80) \
        if progress else pairs
    for i, j in iterator:
        cxy = comp_len(test_bytes[i] + train_bytes[j])
        d = (cxy - min(test_sizes[i], train_sizes[j])) \
            / max(test_sizes[i], train_sizes[j])
        M[i, j] = d
    return M
