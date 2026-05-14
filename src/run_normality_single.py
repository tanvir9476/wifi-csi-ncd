"""Single-compressor normality runner. Same output schema as run_normality.py,
but lets us parallelize / fallback if one compressor is slow.

Usage:
    python3 src/run_normality_single.py --data_dir data/data/mdelafie_80 \\
            --T 1000 --binary --compressor gzip --out_dir results_normality_gzip
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import load_data, ncd, normality_diagnostics

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--binary", action="store_true")
    p.add_argument("--compressor", required=True,
                   choices=tuple(ncd.COMPRESSORS.keys()))
    p.add_argument("--quantization", default="per_sample",
                   choices=("per_sample", "global"))
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples, _ = load_data.load_mdelafie(args.data_dir, T=args.T, binary=args.binary)
    print(f"[{args.compressor}] computing NCD matrix on {len(samples)} samples ...")
    M = ncd.ncd_full_matrix(samples, compressor=args.compressor,
                            quantization=args.quantization,
                            include_diagonal=True)
    full = normality_diagnostics.full_report(
        samples, compressor=args.compressor,
        quantization=args.quantization, ncd_matrix=M)
    full["idempotence"].pop("raw", None)
    with open(out_dir / "report.json", "w") as f:
        json.dump(full, f, indent=2)
    print(f"[{args.compressor}] report saved to {out_dir/'report.json'}")

if __name__ == "__main__":
    main()
