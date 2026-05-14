"""Dataset loaders.

Currently supported:
  - 'mdelafie' : real CSI from HuggingFace dataset
                 ``mdelafie/wifi-csi-sensing``.

UT-HAR (``uthar``) was the original target but its distribution link
(Google Drive, ~4 GB) was permission-restricted at submission time,
so we settled on the mdelafie HF dataset (publicly accessible without
authentication).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


UTHAR_ACTIVITIES = {
    "lie", "fall", "walk", "run", "sit", "stand", "pick",
}


def _label_from_path(path: Path) -> str | None:
    """Infer an activity label from a filename or directory name."""
    s = str(path).lower()
    for key in UTHAR_ACTIVITIES:
        if key in s:
            return key
    return None


def _load_csv_sample(path: Path) -> np.ndarray | None:
    """Load a single CSV file as a (T, 90) numpy array. Return None if shape
    is wrong (so we can skip metadata files etc.)."""
    try:
        df = pd.read_csv(path, header=None, low_memory=False)
    except Exception:
        return None
    arr = df.to_numpy(dtype=np.float32, copy=False)
    # If a label column is present (89 features + 1 label), drop it.
    if arr.shape[1] == 91:
        arr = arr[:, :-1]
    if arr.shape[1] != 90:
        return None
    return arr


def load_uthar(data_dir: str) -> tuple[list[np.ndarray], list[str]]:
    """Walk ``data_dir``, load every CSV, classify by filename. Kept here
    for completeness; not used by the headline experiment.
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"UT-HAR data directory not found: {data_dir}")
    samples, labels = [], []
    csv_files = sorted(root.rglob("*.csv"))
    if not csv_files:
        raise RuntimeError(f"No CSV files found under {data_dir}")
    for path in csv_files:
        label = _label_from_path(path)
        if label is None:
            continue
        arr = _load_csv_sample(path)
        if arr is None or arr.shape[0] < 50:
            continue
        samples.append(arr)
        labels.append(label)
    if not samples:
        raise RuntimeError(
            "UT-HAR loader found CSVs but could not parse any as (T, 90). "
            "Check the dataset structure and adapt `_load_csv_sample()`.")
    return samples, labels


def load_mdelafie(data_dir: str,
                  T: int = 1000,
                  binary: bool = False) -> tuple[list[np.ndarray], list[str]]:
    """Loader for the ``mdelafie/wifi-csi-sensing`` HuggingFace dataset.

    Each CSV is a (5000+1, C) table: 1 header row + 5000 timesteps of CSI
    magnitude across C OFDM subcarriers (C in {64, 128, 256} for
    {20, 40, 80} MHz channels). We subsample to the first ``T``
    timesteps and use the parent folder name as the activity label.

    Parameters
    ----------
    data_dir : path containing the class subfolders.
    T        : timesteps to keep per sample (truncate or zero-pad).
    binary   : if True, collapse labels to ``static`` vs ``motion``.
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"mdelafie data directory not found: {data_dir}")
    samples, labels = [], []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        label = class_dir.name
        if binary:
            label = "motion" if "motion" in label else "static"
        for csv_path in sorted(class_dir.glob("*.csv")):
            try:
                df = pd.read_csv(csv_path, header=0, dtype=np.float32)
            except Exception:
                continue
            arr = df.to_numpy(dtype=np.float32, copy=False)
            if arr.shape[1] not in (64, 128, 256):
                # 20/40/80 MHz channel widths correspond to 64/128/256
                # subcarriers; anything else is malformed.
                continue
            if arr.shape[0] >= T:
                arr = arr[:T]
            else:
                pad = np.zeros((T - arr.shape[0], arr.shape[1]),
                               dtype=np.float32)
                arr = np.concatenate([arr, pad], axis=0)
            samples.append(arr)
            labels.append(label)
    if not samples:
        raise RuntimeError(
            f"mdelafie loader found no parseable CSVs under {data_dir}.")
    return samples, labels


def load(dataset: str, **kwargs) -> tuple[list[np.ndarray], list[str]]:
    """Top-level dispatch."""
    if dataset == "uthar":
        return load_uthar(kwargs["data_dir"])
    if dataset == "mdelafie":
        return load_mdelafie(
            kwargs["data_dir"],
            T=kwargs.get("T", 1000),
            binary=kwargs.get("binary", False))
    raise ValueError(f"Unknown dataset: {dataset!r}")
