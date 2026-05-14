"""Run normality diagnostics across all four compressors on the 80MHz
binary subset. Outputs a single JSON report.

Usage:
    python3 src/run_normality.py --data_dir data/data/mdelafie_80 \\
            --T 1000 --binary --out_dir results_normality
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import load_data
import ncd
import normality_diagnostics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--binary", action="store_true")
    p.add_argument("--out_dir", default="results_normality")
    p.add_argument("--quantization", default="per_sample",
                   choices=("per_sample", "global"))
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data ...")
    samples, labels = load_data.load_mdelafie(
        args.data_dir, T=args.T, binary=args.binary)
    print(f"  {len(samples)} samples")

    report = {
        "n_samples":    len(samples),
        "quantization": args.quantization,
        "compressors":  {},
    }
    for comp in ["gzip", "bz2", "lzma", "zstd"]:
        print(f"\n=== {comp} ===")
        # NCD matrix to get the range stats
        print(f"  computing NCD matrix ...")
        M = ncd.ncd_full_matrix(samples, compressor=comp,
                                quantization=args.quantization,
                                include_diagonal=True)
        full = normality_diagnostics.full_report(
            samples, compressor=comp,
            quantization=args.quantization,
            ncd_matrix=M)
        # Drop the raw list of idempotence values to keep JSON small.
        full["idempotence"].pop("raw", None)
        report["compressors"][comp] = full
        print(f"  idempotence excess (mean / max): "
              f"{full['idempotence']['mean']:.4f} / {full['idempotence']['max']:.4f}")
        print(f"  monotonicity violations: {full['monotonicity']['fraction_violations']:.4f}")
        print(f"  asymmetry (mean / max): "
              f"{full['asymmetry']['mean']:.6f} / {full['asymmetry']['max']:.6f}")
        print(f"  NCD range: {full['ncd_range']['min']:.4f} ... {full['ncd_range']['max']:.4f} "
              f"(median {full['ncd_range']['median']:.4f}, frac > 1.0: {full['ncd_range']['fraction_gt_1.0']:.4f})")

    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport: {out_dir.resolve()/'report.json'}")


if __name__ == "__main__":
    main()
