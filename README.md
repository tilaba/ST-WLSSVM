# ST-WLSSVM: Spatio-Temporal Huber-Weighted Nyström LSSVM for sEMG Joint-Angle Decoding

Lightweight, artifact-robust continuous joint-angle regression from surface electromyography (sEMG) combining:

1. **Causal Multi-Lag Spatio-Temporal Embedding** — captures electromechanical delay (EMD) without future lookahead.
2. **Low-Rank Nyström Subspace Projection** — reduces training from $O(M^3)$ to $O(ML^2)$, online single-sample inference from $O(M)$ to $O(L)$, and model memory by $7.0\times$.
3. **Huber-IRLS Artifact Suppression** — down-weights transient dry-electrode motion artifacts via MAD-scaled Huber M-estimation.

## Repository Contents

- `benchmark_st_wlssvm.py`: Implementation of ST-WLSSVM and baselines evaluated on the 12-subject **EMG-Robot-Dataset** (`https://github.com/ndahn/EMG-Robot-Dataset`).
- `benchmark_robustness.py`: Fair causal EMA smoothing ($\alpha_f = 0.25$) and training-target outlier spike robustness ($\rho \in \{0\%, 5\%, 10\%, 15\%\}$) across all 8 models with exact paired Wilcoxon tests.
- `results/st_wlssvm_results.json` & `results/module1_semg_robustness.json`: Reproducible 8-model benchmark, ablation, and outlier-robustness summaries.
- `requirements.txt`: Minimal Python dependencies (`numpy`, `pycairo`).

## Quick Start

```bash
git clone https://github.com/ndahn/EMG-Robot-Dataset.git emg_robot_dataset
pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 benchmark_st_wlssvm.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 benchmark_robustness.py
```

## Benchmark & Ablation Summary ($n = 12$, Causal 70/30 Split, Single-Thread $B=1$)

| Method | RMSE (°) | MAE (°) | Pearson CC | Train (ms) | $B=1$ (µs) | Mem (KB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ridge | 21.45 ± 3.02 | 17.96 ± 2.69 | 0.371 ± 0.113 | **0.2** | **2.0** | **0.2** |
| RBF-Net | **21.20 ± 3.22** | 17.63 ± 2.87 | 0.408 ± 0.105 | 4.2 | 18.2 | 26.3 |
| ST-MLP (32u) | 22.37 ± 2.28 | 18.02 ± 2.07 | 0.409 ± 0.083 | 111.0 | 5.6 | 20.5 |
| LSSVM (dense) | 22.75 ± 3.21 | 18.42 ± 2.94 | 0.353 ± 0.093 | 65.9 | 40.4 | 183.3 |
| ST-LSSVM | 22.28 ± 3.15 | 17.96 ± 2.58 | 0.399 ± 0.102 | 66.9 | 77.2 | 706.9 |
| ST-Nyström (ablation) | 21.43 ± 2.96 | 17.64 ± 2.49 | 0.417 ± 0.098 | 7.1 | 23.3 | 101.3 |
| ST-HLSSVM (ablation) | 21.72 ± 2.82 | 17.60 ± 2.35 | 0.422 ± 0.092 | 170.1 | 76.2 | 706.9 |
| **ST-WLSSVM (Ours)** | 21.40 ± 3.01 | **17.55 ± 2.56** | **0.425 ± 0.093** | 14.3 | 22.9 | 101.3 |
