# CS 6816 Project — WiFi-CSI Activity Recognition via Normalized Compression Distance

**Thesis:** Normalized Compression Distance (NCD; Cilibrasi–Vitanyi 2005), a computable proxy for the Kolmogorov-complexity-derived Information Distance, classifies motion vs static in WiFi CSI captures with pooled accuracy 99.56% (95% CI [98.87%, 99.88%], 30 seeds × $n_{\text{test}}{=}30$) using only $k$-NN and no learned features. Compressor-normality deviations from the CV2005 axioms are reported directly; the contribution of the NCD normalisation (vs raw concatenation lengths at the same dimensionality) is isolated via a three-tier baseline ladder.

**Course connection.** Treats compression as a $K^t$-witness procedure and NCD as a computable approximation to the Normalized Information Distance. Universality of $K$ (Theorem 1) is verified empirically by running the same pipeline with four compressor families.

## Quickstart

```bash
cd hw2/project
pip install -r requirements.txt
# Reproduce headline (NCD with bz2, 80 MHz channel, motion vs static)
python3 src/main.py --dataset mdelafie \
        --data_dir data/data/mdelafie_80 \
        --T 1000 --binary --compressor bz2 --seed 42 \
        --out_dir results_ncd_80_binary
```

## Folder layout

```
project/
├── README.md
├── requirements.txt
├── src/
│   ├── ncd.py                      <- NCD computation (4 compressor backends, per-sample / global quantisation)
│   ├── normality_diagnostics.py    <- idempotence / monotonicity / asymmetry / NCD-overshoot tests
│   ├── classify.py                 <- pure-numpy k-NN + precomputed-matrix k-NN + per-class metrics
│   ├── compress.py                 <- raw compression-ratio features (baseline tier B1)
│   ├── baseline_ratio.py           <- runs B1 (the original baseline)
│   ├── baseline_fair.py            <- runs the three-tier ladder B1 / B2 / B3
│   ├── cv_harness.py               <- stratified 5-fold + 30-seed sweep with Clopper-Pearson CIs
│   ├── run_normality.py            <- runs all four normality diagnostics across all four compressors
│   ├── visualize.py                <- NCD heatmap + confusion matrix
│   ├── load_data.py                <- mdelafie + UT-HAR loaders
│   └── main.py                     <- NCD pipeline driver (single-seed headline numbers)
├── data/data/mdelafie/             <- 240 CSI captures, 8 conditions
├── data/data/mdelafie_{40,80}/     <- per-channel subsets (symlinks)
├── results_ncd_80_binary/          <- headline: 80MHz binary, bz2
├── results_ncd_80_binary_{gzip,lzma,zstd}/  <- cross-compressor agreement check
├── results_ncd_8class/             <- 8-class regime
├── results_cv/                     <- 5-fold + 30-seed CI numbers
├── results_normality/              <- per-compressor normality diagnostics
├── results_baseline_fair/          <- three-tier ladder (B1 / B2 / B3)
└── writeup/
    ├── main.tex
    └── main.pdf
```

## Data acquisition

CSI captures pulled from HuggingFace dataset
[`mdelafie/wifi-csi-sensing`](https://huggingface.co/datasets/mdelafie/wifi-csi-sensing). Download command (one-shot):

```bash
python3 -c "
from huggingface_hub import hf_hub_download, HfApi
api = HfApi()
files = api.list_repo_files('mdelafie/wifi-csi-sensing', repo_type='dataset')
classes = ['40_10ft_static','40_5ft_static','80_10ft_static','80_5ft_static',
           '40_10ft_motion','40_5ft_motion','80_10ft_motion','80_5ft_motion']
for c in classes:
    for f in sorted([x for x in files if x.startswith(c+'/')])[:30]:
        hf_hub_download('mdelafie/wifi-csi-sensing', filename=f,
                        repo_type='dataset', local_dir='data/mdelafie')
"
# Then make per-channel symlink subsets:
mkdir -p data/data/mdelafie_40 data/data/mdelafie_80
for d in data/data/mdelafie/40_*; do ln -sf "../../../$d" "data/data/mdelafie_40/$(basename $d)"; done
for d in data/data/mdelafie/80_*; do ln -sf "../../../$d" "data/data/mdelafie_80/$(basename $d)"; done
```

## Theory hook (used in the writeup)

- **$K^t$**: time-bounded Kolmogorov complexity. Length of the shortest program that runs in time $\le t$ and outputs $x$. (Course definition, kcomplexity-notes-part1 §2.)
- **Compression-length upper bound**: $K^t(x) \le |D_C| + |C(x)| + O(\log t)$ for any compressor $C$ with poly-time decoder $D_C$.
- **Information distance** (Bennett et al. 1998): $E(x,y) = \max\{K(x|y), K(y|x)\}$; the canonical $K$-derived similarity metric.
- **Normalized Information Distance**: $\text{NID}(x,y) = E(x,y) / \max\{K(x), K(y)\}$; universal cognitive similarity minorizing every computable similarity metric.
- **Normalized Compression Distance**: $\text{NCD}_C(x,y) = (C(xy) - \min(C(x), C(y))) / \max(C(x), C(y))$; computable approximation of NID.
- **Universality of $K$** (Theorem 1, course notes): different "reasonable" compressors give NID estimates that differ by $O(1)$. Empirically verified by re-running with gzip / lzma / zstd / bz2.
