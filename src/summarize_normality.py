"""Summarise normality diagnostics across all four compressors into a
single table (and merge into a results_normality/report.json for the
writeup to point at).
"""
from __future__ import annotations
import json
from pathlib import Path

COMPRESSORS = ["gzip", "bz2", "lzma", "zstd"]

def main():
    root = Path(__file__).parent.parent
    out_dir = root / "results_normality"
    out_dir.mkdir(parents=True, exist_ok=True)

    merged = {"n_samples": None, "quantization": None, "compressors": {}}
    rows = []
    print(f"{'comp':<6s} {'idempot.':>10s} {'monot.':>10s} {'asym.':>10s} "
          f"{'NCD>1':>8s} {'NCD min':>8s} {'NCD max':>8s}")
    print("-" * 70)
    for comp in COMPRESSORS:
        rep_path = root / f"results_normality_{comp}" / "report.json"
        if not rep_path.exists():
            print(f"{comp:<6s}  -- not finished --")
            continue
        rep = json.load(open(rep_path))
        merged["compressors"][comp] = rep
        merged["n_samples"] = rep["n_samples"]
        merged["quantization"] = rep["quantization"]

        id_m = rep["idempotence"]["mean"]
        mono = rep["monotonicity"]["fraction_violations"]
        asym = rep["asymmetry"]["mean"]
        ncd_o = rep["ncd_range"]["fraction_gt_1.0"]
        ncd_mn = rep["ncd_range"]["min"]
        ncd_mx = rep["ncd_range"]["max"]
        print(f"{comp:<6s} {id_m*100:>9.2f}% {mono*100:>9.2f}% {asym*100:>9.4f}% "
              f"{ncd_o*100:>7.1f}% {ncd_mn:>8.4f} {ncd_mx:>8.4f}")
        rows.append((comp, id_m, mono, asym, ncd_o, ncd_mn, ncd_mx))

    with open(out_dir / "report.json", "w") as f:
        json.dump(merged, f, indent=2)
    print(f"\nMerged report: {out_dir/'report.json'}")
    return rows

if __name__ == "__main__":
    main()
