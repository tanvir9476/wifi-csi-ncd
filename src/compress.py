"""Compute compression ratios — our K^t upper-bound feature.

For a sample x (a numpy array of any shape/dtype), we serialize to bytes and
compress under three standard compressors:
  - gzip   (DEFLATE; fast, weakest)
  - lzma   (LZMA2; slow, strongest)
  - zstd   (Zstandard; balanced)

The compression ratio r(x) = |compressed(x)| / |x_bytes| is an upper bound on
K^t(x) / (8 * |x_bytes|) for the t corresponding to the compressor's runtime.
By Theorem 1 (universality), the three ratios should be linearly related up
to a constant; we use all three as features and let the classifier exploit
any residual independent information.
"""

from __future__ import annotations

import gzip
import lzma
from typing import Iterable

import numpy as np
import zstandard as zstd

# Reusable zstd compressor (level 22 = max).
_ZSTD = zstd.ZstdCompressor(level=22)


def to_bytes(x: np.ndarray) -> bytes:
    """Serialize a sample to raw bytes for compression.

    We quantize to int8 (256 levels per channel) before serialization. This
    is faithful to real CSI which is typically quantized to ~8 bits per
    antenna, and it lets the compressor exploit temporal structure that
    would be hidden in the near-random low-order bits of float32 IEEE
    representation. The per-sample dynamic range is normalized so each
    sample uses the full int8 range.
    """
    arr = np.asarray(x, dtype=np.float32)
    # Per-sample affine rescale to [-127, 127], then cast to int8.
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-9:
        q = np.zeros_like(arr, dtype=np.int8)
    else:
        norm = (arr - lo) / (hi - lo)               # in [0, 1]
        q = np.round(norm * 254 - 127).astype(np.int8)
    return np.ascontiguousarray(q).tobytes()


def gzip_ratio(x: np.ndarray) -> float:
    raw = to_bytes(x)
    return len(gzip.compress(raw, compresslevel=9)) / len(raw)


def lzma_ratio(x: np.ndarray) -> float:
    raw = to_bytes(x)
    return len(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)) / len(raw)


def zstd_ratio(x: np.ndarray) -> float:
    raw = to_bytes(x)
    return len(_ZSTD.compress(raw)) / len(raw)


def compression_features(x: np.ndarray) -> np.ndarray:
    """Return a length-3 feature vector [gzip, lzma, zstd] for one sample."""
    return np.array([gzip_ratio(x), lzma_ratio(x), zstd_ratio(x)],
                    dtype=np.float32)


def batch_compression_features(samples: Iterable[np.ndarray]) -> np.ndarray:
    """Map a list/iterable of samples to a (N, 3) feature matrix."""
    return np.stack([compression_features(x) for x in samples])
