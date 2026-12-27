#!/usr/bin/env python3
"""Module 1: Fair Causal Smoothing & Dry-Electrode Spike-Artifact Robustness
on EMG-Robot-Dataset (n=12 subjects) across all 8 models.

Evaluates:
  (A) Clean test set with identical causal EMA low-pass filter (alpha_f=0.25)
      applied fairly to all 8 models (zero future leakage).
  (B) Training-set dry-electrode contact-spike / motion-artifact injection
      at contamination rates rho in {0%, 5%, 10%, 15%}, evaluated on the
      clean chronological test split (both raw and causally smoothed),
      highlighting Huber-IRLS outlier robustness vs. uniform-L2 baselines.

Saves JSON to wrist_exoskeleton_ieee/scripts/module1_semg_robustness.json.
"""

import csv
import glob
import json
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "emg_robot_dataset", "recordings")
if not os.path.isdir(DATASET_DIR):
    DATASET_DIR = os.path.join(os.path.dirname(BASE_DIR), "emg_robot_dataset", "recordings")
OUT_JSON = os.path.join(BASE_DIR, "results", "module1_semg_robustness.json")


def load_recording(csv_path, max_rows=90000):
    emg_list, acc_list, gyro_list, dt_list = [], [], [], []
    with open(csv_path, "r", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for idx, row in enumerate(reader):
            if idx >= max_rows:
                break
            if len(row) < 12:
                continue
            try:
                vals = [float(x) for x in row[:12]]
            except ValueError:
                continue
            emg_list.append(vals[0:5])
            acc_list.append(vals[5:8])
            gyro_list.append(vals[8:11])
            dt_list.append(min(max(vals[11], 1e-4), 0.05))
    return (
        np.asarray(emg_list, dtype=np.float64),
        np.asarray(acc_list, dtype=np.float64),
        np.asarray(gyro_list, dtype=np.float64),
        np.asarray(dt_list, dtype=np.float64),
    )


def compute_pitch_deg(acc, gyro, dt, alpha=0.98):
    ax, ay, az = acc[:, 0], acc[:, 1], acc[:, 2]
    acc_pitch = np.degrees(np.arctan2(-ax, np.sqrt(ay ** 2 + az ** 2) + 1e-8))
    n = len(acc_pitch)
    pitch = np.empty(n, dtype=np.float64)
    pitch[0] = acc_pitch[0]
    gy = gyro[:, 1]
    for i in range(1, n):
        pitch[i] = alpha * (pitch[i - 1] + gy[i] * dt[i]) + (1.0 - alpha) * acc_pitch[i]
    return pitch


def extract_window_features(emg, target_deg, win=100, step=40):
    n = len(emg)
    feats, ys = [], []
    for s in range(0, n - win, step):
        seg = emg[s:s + win]
        seg_c = seg - seg.mean(axis=0, keepdims=True)
        rms = np.sqrt(np.mean(seg_c ** 2, axis=0))
        mav = np.mean(np.abs(seg_c), axis=0)
        wl = np.mean(np.abs(np.diff(seg_c, axis=0)), axis=0)
        lrms = np.log1p(rms)
        feats.append(np.concatenate([rms, mav, wl, lrms]))
        ys.append(target_deg[s + win - 1])
    return np.asarray(feats, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def make_lagged(X, y, lags=(0, 1, 2, 3)):
    m = max(lags)
    blocks = [X[m - l:len(X) - l] for l in lags]
    return np.hstack(blocks), y[m:]


def causal_ema(y, alpha=0.25):
    out = np.empty_like(y, dtype=np.float64)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = alpha * y[i] + (1.0 - alpha) * out[i - 1]
    return out


def rbf_kernel(A, B, gamma):
    a2 = np.sum(A ** 2, axis=1, keepdims=True)
    b2 = np.sum(B ** 2, axis=1, keepdims=True).T
    d2 = np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)
    return np.exp(-gamma * d2)


def metrics(y_true, y_pred):
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    if np.std(y_true) < 1e-9 or np.std(y_pred) < 1e-9:
        cc = 0.0
    else:
        cc = float(np.corrcoef(y_true, y_pred)[0, 1])
    return rmse, mae, cc


def exact_wilcoxon_p(a, b):
    """Exact two-sided paired Wilcoxon signed-rank p-value (n<=16)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    nz = diff[np.abs(diff) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    order = np.argsort(np.abs(nz))
    ranks = np.arange(1, n + 1, dtype=np.float64)
    signed_ranks = np.empty(n)
    signed_ranks[order] = ranks * np.sign(nz[order])
    w_pos = np.sum(signed_ranks[signed_ranks > 0])
    w_neg = -np.sum(signed_ranks[signed_ranks < 0])
    t_obs = min(w_pos, w_neg)
    # Enumerate all 2^n sign flips
    cnt = 0
    total = 1 << n
    for mask in range(total):
        s = 0.0
        for j in range(n):
            if (mask >> j) & 1:
                s += ranks[j]
        if min(s, n * (n + 1) / 2.0 - s) <= t_obs + 1e-12:
            cnt += 1
    return float(cnt / total)


# ---------------- Models ----------------

def run_ridge(Xtr, ytr, Xte, lam=10.0):
    Xa = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    reg = lam * np.eye(Xa.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ ytr)
    return np.hstack([Xte, np.ones((len(Xte), 1))]) @ w


def run_rbf_net(Xtr, ytr, Xte, n_centers=160, gamma=0.05, lam=0.5, seed=42):
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(Xtr), size=min(n_centers, len(Xtr)), replace=False)
    C = Xtr[idx]
    Phi = rbf_kernel(Xtr, C, gamma)
    Phi_a = np.hstack([Phi, np.ones((len(Phi), 1))])
    reg = lam * np.eye(Phi_a.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(Phi_a.T @ Phi_a + reg, Phi_a.T @ ytr)
    Phi_te = rbf_kernel(Xte, C, gamma)
    return np.hstack([Phi_te, np.ones((len(Phi_te), 1))]) @ w


def run_st_mlp(Xtr, ytr, Xte, hidden=32, lr=0.01, epochs=120, wd=1e-2, seed=42):
    rng = np.random.RandomState(seed)
    n, d = Xtr.shape
    W1 = rng.randn(d, hidden) * np.sqrt(2.0 / d)
    b1 = np.zeros(hidden)
    W2 = rng.randn(hidden, 1) * np.sqrt(2.0 / hidden)
    b2 = np.zeros(1)
    y_mu, y_sd = ytr.mean(), ytr.std() + 1e-8
    yn = ((ytr - y_mu) / y_sd)[:, None]
    # Adam optimizer
    params = [W1, b1, W2, b2]
    m_v = [np.zeros_like(p) for p in params]
    v_v = [np.zeros_like(p) for p in params]
    b1a, b2a, eps = 0.9, 0.999, 1e-8
    for ep in range(1, epochs + 1):
        h_pre = Xtr @ W1 + b1
        h = np.maximum(h_pre, 0.0)
        out = h @ W2 + b2
        diff = (out - yn) / n
        gW2 = h.T @ diff + wd * W2
        gb2 = diff.sum(axis=0)
        dh = (diff @ W2.T) * (h_pre > 0)
        gW1 = Xtr.T @ dh + wd * W1
        gb1 = dh.sum(axis=0)
        grads = [gW1, gb1, gW2, gb2]
        for i, (p, g) in enumerate(zip(params, grads)):
            m_v[i] = b1a * m_v[i] + (1.0 - b1a) * g
            v_v[i] = b2a * v_v[i] + (1.0 - b2a) * (g * g)
            m_hat = m_v[i] / (1.0 - b1a ** ep)
            v_hat = v_v[i] / (1.0 - b2a ** ep)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)
    h_te = np.maximum(Xte @ W1 + b1, 0.0)
    return (h_te @ W2 + b2).ravel() * y_sd + y_mu


def run_lssvm(Xtr, ytr, Xte, gamma=0.05, C_pen=15.0):
    n = len(Xtr)
    K = rbf_kernel(Xtr, Xtr, gamma)
    A = np.empty((n + 1, n + 1), dtype=np.float64)
    A[0, 0] = 0.0
    A[0, 1:] = 1.0
    A[1:, 0] = 1.0
    A[1:, 1:] = K + (1.0 / C_pen) * np.eye(n)
    rhs = np.empty(n + 1, dtype=np.float64)
    rhs[0] = 0.0
    rhs[1:] = ytr
    sol = np.linalg.solve(A, rhs)
    b, alpha = sol[0], sol[1:]
    return rbf_kernel(Xte, Xtr, gamma) @ alpha + b


def run_st_hlssvm(Xtr, ytr, Xte, gamma=0.015, C_pen=20.0, huber_k=1.345, n_irls=3):
    n = len(Xtr)
    K = rbf_kernel(Xtr, Xtr, gamma)
    w_s = np.ones(n, dtype=np.float64)
    b, alpha = 0.0, np.zeros(n)
    for _ in range(n_irls):
        A = np.empty((n + 1, n + 1), dtype=np.float64)
        A[0, 0] = 0.0
        A[0, 1:] = 1.0
        A[1:, 0] = 1.0
        A[1:, 1:] = K + np.diag(1.0 / (C_pen * np.maximum(w_s, 1e-4)))
        rhs = np.empty(n + 1, dtype=np.float64)
        rhs[0] = 0.0
        rhs[1:] = ytr
        sol = np.linalg.solve(A, rhs)
        b, alpha = sol[0], sol[1:]
        resid = ytr - (K @ alpha + b)
        mad = np.median(np.abs(resid - np.median(resid))) + 1e-6
        thr = huber_k * 1.4826 * mad
        abs_r = np.abs(resid)
        w_s = np.where(abs_r <= thr, 1.0, thr / (abs_r + 1e-8))
    return rbf_kernel(Xte, Xtr, gamma) @ alpha + b


def run_st_nystrom(Xtr, ytr, Xte, n_landmarks=160, gamma=0.015, C_pen=30.0,
                   huber_k=1.345, n_irls=1, seed=42):
    rng = np.random.RandomState(seed)
    n = len(Xtr)
    L = min(n_landmarks, n)
    idx = np.clip(np.linspace(0, n - 1, L, dtype=int) + rng.randint(-1, 2, size=L), 0, n - 1)
    Z = Xtr[idx]
    K_zz = rbf_kernel(Z, Z, gamma) + 1e-6 * np.eye(L)
    K_nz = rbf_kernel(Xtr, Z, gamma)
    Xa = np.hstack([K_nz, np.ones((n, 1))])
    reg = np.zeros((L + 1, L + 1), dtype=np.float64)
    reg[:L, :L] = (1.0 / C_pen) * K_zz
    w_s = np.ones(n, dtype=np.float64)
    beta = None
    for it in range(n_irls):
        Xw = Xa * w_s[:, None]
        beta = np.linalg.solve(Xw.T @ Xa + reg, Xw.T @ ytr)
        if it < n_irls - 1:
            resid = ytr - Xa @ beta
            mad = np.median(np.abs(resid - np.median(resid))) + 1e-6
            thr = huber_k * 1.4826 * mad
            abs_r = np.abs(resid)
            w_s = np.where(abs_r <= thr, 1.0, thr / (abs_r + 1e-8))
    K_tz = rbf_kernel(Xte, Z, gamma)
    return K_tz @ beta[:L] + beta[L]


def inject_training_artifacts(ytr, rho, seed):
    """Inject realistic impulsive dry-electrode contact-loss / IMU glitch spikes
    into fraction rho of training samples (amplitude +/- 5*std_y, zero-mean symmetric).
    Clean test set is NEVER touched.
    """
    if rho <= 0.0:
        return ytr.copy()
    rng = np.random.RandomState(seed)
    y_cor = ytr.copy()
    n = len(y_cor)
    k = int(round(rho * n))
    idx = rng.choice(n, size=k, replace=False)
    sd = np.std(ytr) + 1e-6
    signs = rng.choice([-1.0, 1.0], size=k)
    mags = rng.uniform(4.0, 7.0, size=k) * sd
    y_cor[idx] += signs * mags
    return y_cor


def main():
    files = sorted(glob.glob(os.path.join(DATASET_DIR, "*.csv")))
    print(f"Loaded {len(files)} subject files.")

    # Pre-extract all 12 subjects once
    subjects = []
    for fpath in files:
        emg, acc, gyro, dt = load_recording(fpath, max_rows=90000)
        pitch = compute_pitch_deg(acc, gyro, dt, alpha=0.98)
        X_raw, y_raw = extract_window_features(emg, pitch, win=100, step=40)
        if len(X_raw) < 1000:
            continue
        if len(X_raw) > 1600:
            step_s = len(X_raw) // 1600
            X_raw = X_raw[::step_s][:1600]
            y_raw = y_raw[::step_s][:1600]
        X_lag, y_lag = make_lagged(X_raw, y_raw, lags=(0, 1, 2, 3))
        offset = len(X_raw) - len(X_lag)
        X_cur = X_raw[offset:]
        y_cur = y_lag
        n_tr = int(len(X_cur) * 0.70)
        mu_c, sd_c = X_cur[:n_tr].mean(0), X_cur[:n_tr].std(0) + 1e-8
        mu_l, sd_l = X_lag[:n_tr].mean(0), X_lag[:n_tr].std(0) + 1e-8
        subjects.append({
            "name": os.path.basename(fpath),
            "Xc_tr": (X_cur[:n_tr] - mu_c) / sd_c,
            "Xc_te": (X_cur[n_tr:] - mu_c) / sd_c,
            "Xl_tr": (X_lag[:n_tr] - mu_l) / sd_l,
            "Xl_te": (X_lag[n_tr:] - mu_l) / sd_l,
            "ytr": y_cur[:n_tr],
            "yte": y_cur[n_tr:],
        })

    models = ["Ridge", "RBF-Net", "ST-MLP", "LSSVM", "ST-LSSVM", "ST-Nyström", "ST-HLSSVM", "ST-WLSSVM"]
    rhos = [0.0, 0.05, 0.10, 0.15]
    alpha_ema = 0.25

    results = {"alpha_ema": alpha_ema, "n_subjects": len(subjects), "by_rho": {}}

    for rho in rhos:
        key = f"{int(rho * 100)}%"
        raw_res = {m: {"rmse": [], "mae": [], "cc": []} for m in models}
        sm_res = {m: {"rmse": [], "mae": [], "cc": []} for m in models}

        for si, sub in enumerate(subjects):
            ytr_use = inject_training_artifacts(sub["ytr"], rho, seed=1000 + si * 17 + int(rho * 100))
            yte = sub["yte"]
            preds = {
                "Ridge": run_ridge(sub["Xc_tr"], ytr_use, sub["Xc_te"], lam=10.0),
                "RBF-Net": run_rbf_net(sub["Xc_tr"], ytr_use, sub["Xc_te"], n_centers=160, gamma=0.05, lam=0.5),
                "ST-MLP": run_st_mlp(sub["Xl_tr"], ytr_use, sub["Xl_te"], hidden=32, lr=0.01, epochs=120, wd=1e-2),
                "LSSVM": run_lssvm(sub["Xc_tr"], ytr_use, sub["Xc_te"], gamma=0.05, C_pen=15.0),
                "ST-LSSVM": run_lssvm(sub["Xl_tr"], ytr_use, sub["Xl_te"], gamma=0.015, C_pen=20.0),
                "ST-Nyström": run_st_nystrom(sub["Xl_tr"], ytr_use, sub["Xl_te"], n_landmarks=160, gamma=0.015, C_pen=30.0, n_irls=1),
                "ST-HLSSVM": run_st_hlssvm(sub["Xl_tr"], ytr_use, sub["Xl_te"], gamma=0.015, C_pen=20.0, huber_k=1.345, n_irls=3),
                "ST-WLSSVM": run_st_nystrom(sub["Xl_tr"], ytr_use, sub["Xl_te"], n_landmarks=160, gamma=0.015, C_pen=30.0, huber_k=1.345, n_irls=3),
            }
            for m in models:
                r, ma, c = metrics(yte, preds[m])
                raw_res[m]["rmse"].append(r); raw_res[m]["mae"].append(ma); raw_res[m]["cc"].append(c)
                p_sm = causal_ema(preds[m], alpha=alpha_ema)
                rs, mas, cs = metrics(yte, p_sm)
                sm_res[m]["rmse"].append(rs); sm_res[m]["mae"].append(mas); sm_res[m]["cc"].append(cs)

        # Summarize + exact Wilcoxon vs ST-WLSSVM
        entry = {"raw": {}, "smoothed": {}, "wilcoxon_raw_vs_stwlssvm": {}, "wilcoxon_sm_vs_stwlssvm": {}}
        print(f"\n================ Contamination rho = {key} ================")
        for m in models:
            for tag, d in [("raw", raw_res[m]), ("smoothed", sm_res[m])]:
                entry[tag][m] = {
                    "rmse_mean": float(np.mean(d["rmse"])), "rmse_std": float(np.std(d["rmse"])),
                    "mae_mean": float(np.mean(d["mae"])), "mae_std": float(np.std(d["mae"])),
                    "cc_mean": float(np.mean(d["cc"])), "cc_std": float(np.std(d["cc"])),
                }
            if m != "ST-WLSSVM":
                entry["wilcoxon_raw_vs_stwlssvm"][m] = {
                    "p_rmse": exact_wilcoxon_p(raw_res["ST-WLSSVM"]["rmse"], raw_res[m]["rmse"]),
                    "p_mae": exact_wilcoxon_p(raw_res["ST-WLSSVM"]["mae"], raw_res[m]["mae"]),
                    "p_cc": exact_wilcoxon_p(raw_res["ST-WLSSVM"]["cc"], raw_res[m]["cc"]),
                    "wins_mae": int(np.sum(np.array(raw_res["ST-WLSSVM"]["mae"]) < np.array(raw_res[m]["mae"]))),
                    "wins_cc": int(np.sum(np.array(raw_res["ST-WLSSVM"]["cc"]) > np.array(raw_res[m]["cc"]))),
                }
                entry["wilcoxon_sm_vs_stwlssvm"][m] = {
                    "p_rmse": exact_wilcoxon_p(sm_res["ST-WLSSVM"]["rmse"], sm_res[m]["rmse"]),
                    "p_mae": exact_wilcoxon_p(sm_res["ST-WLSSVM"]["mae"], sm_res[m]["mae"]),
                    "p_cc": exact_wilcoxon_p(sm_res["ST-WLSSVM"]["cc"], sm_res[m]["cc"]),
                }
            r0 = entry["raw"][m]
            r1 = entry["smoothed"][m]
            print(f"  {m:11s} | RAW: RMSE={r0['rmse_mean']:5.2f}±{r0['rmse_std']:4.2f} MAE={r0['mae_mean']:5.2f} CC={r0['cc_mean']:.3f}"
                  f" | EMA: RMSE={r1['rmse_mean']:5.2f}±{r1['rmse_std']:4.2f} MAE={r1['mae_mean']:5.2f} CC={r1['cc_mean']:.3f}")

        if rho > 0:
            for base in ["RBF-Net", "ST-MLP", "ST-LSSVM", "ST-Nyström"]:
                w = entry["wilcoxon_raw_vs_stwlssvm"][base]
                print(f"    Wilcoxon (RAW, ST-WLSSVM vs {base:10s}): MAE wins={w['wins_mae']}/12 (p={w['p_mae']:.4f}), CC wins={w['wins_cc']}/12 (p={w['p_cc']:.4f})")

        results["by_rho"][key] = entry

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Module 1 results to {OUT_JSON}")


if __name__ == "__main__":
    main()
