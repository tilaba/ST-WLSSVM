# ST-WLSSVM: Spatio-Temporal Huber-Weighted Nyström LSSVM for sEMG Joint-Angle Decoding

Lightweight, artifact-robust continuous joint-angle regression from surface electromyography (sEMG) combining:

1. **Causal Multi-Lag Spatio-Temporal Embedding** — captures electromechanical delay (EMD) without future lookahead.
2. **Low-Rank Nyström Subspace Projection** — reduces training from $O(M^3)$ to $O(ML^2)$ and online inference from $O(M)$ to $O(L)$.
3. **Huber-IRLS Artifact Suppression** — down-weights transient dry-electrode motion artifacts via MAD-scaled Huber M-estimation.

## Repository Contents

- `benchmark_st_wlssvm.py`: Complete implementation of ST-WLSSVM and four baselines (Ridge, RBF-Net, dense LSSVM, ST-LSSVM) plus the 12-subject evaluation pipeline.
- `results/st_wlssvm_results.json`: Reproducible benchmark summary metrics and representative test-set tracking trace.
- `requirements.txt`: Minimal Python dependencies (`numpy`, `pycairo`).

## Dataset

Evaluated on the public 12-subject **EMG-Robot-Dataset** (`https://github.com/ndahn/EMG-Robot-Dataset`):

```bash
git clone https://github.com/ndahn/EMG-Robot-Dataset.git emg_robot_dataset
```

## Quick Start

```bash
pip install -r requirements.txt
python3 benchmark_st_wlssvm.py
```

## Benchmark Summary ($n = 12$, Causal 70/30 Split)

| Method | RMSE (°) | MAE (°) | Pearson CC | Train (ms) | Infer. (ms / 1k) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Ridge | 21.45 ± 3.02 | 17.96 ± 2.69 | 0.371 ± 0.113 | **23.0** | 26.35 |
| RBF-Net | **21.20 ± 3.22** | 17.63 ± 2.87 | 0.408 ± 0.105 | 159.8 | 57.05 |
| LSSVM | 22.75 ± 3.21 | 18.42 ± 2.94 | 0.353 ± 0.093 | 553.6 | 136.65 |
| ST-LSSVM | 22.28 ± 3.15 | 17.96 ± 2.58 | 0.399 ± 0.102 | 558.5 | 127.54 |
| **ST-WLSSVM (Ours)** | 21.40 ± 3.01 | **17.55 ± 2.56** | **0.425 ± 0.093** | 432.8 | **25.69** |
