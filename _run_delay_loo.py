# -*- coding: utf-8 -*-
"""Run the answer's transport-delay estimator on the user's 10 reconstructed files,
produce 10 leave-one-heat-out tau(q) curves, and fit each to a + b/q."""
import csv, os, math
import numpy as np
from sklearn.isotonic import IsotonicRegression

DT = 0.5
GAS_DIR = "重构结果"
SPEC_DIR = "光谱_重构结果"

# heat_id -> attachment (same mapping as the answer repo)
MAPPING = {
    "6B03205": 1, "6B03206": 2, "6B03270": 3, "6B03271": 4, "6C02057": 5,
    "6C02058": 6, "6C02059": 7, "6C02060": 8, "6C02107": 9, "6C02108": 10,
}
GAS_FILES = {
    1: "重构结果/附件1.炉号-6B03205_重构.csv",
    2: "重构结果/Attachment 2. Heat No. 6B03206_重构.csv",
    3: "重构结果/Attachment 3. Heat No. 6B03270_重构.csv",
    4: "重构结果/Attachment 4. Heat No. 6B03271_重构.csv",
    5: "重构结果/Attachment 5. Heat No. 6C02057_重构.csv",
    6: "重构结果/Attachment 6. Heat No. 6C02058_重构.csv",
    7: "重构结果/Attachment 7. Heat No. 6C02059_重构.csv",
    8: "重构结果/Attachment 8. Heat No. 6C02060_重构.csv",
    9: "重构结果/Attachment 9. Heat No. 6C02107_重构.csv",
    10: "重构结果/Attachment 10. Heat No. 6C02108_重构.csv",
}
SPEC_FILES = {
    1: "光谱_重构结果/6B03205_重构.csv",
    2: "光谱_重构结果/6B03206_重构.csv",
    3: "光谱_重构结果/6B03270_重构.csv",
    4: "光谱_重构结果/6B03271_重构.csv",
    5: "光谱_重构结果/6C02057_重构.csv",
    6: "光谱_重构结果/6C02058_重构.csv",
    7: "光谱_重构结果/6C02059_重构.csv",
    8: "光谱_重构结果/6C02060_重构.csv",
    9: "光谱_重构结果/6C02107_重构.csv",
    10: "光谱_重构结果/6C02108_重构.csv",
}

def load_spectral(path):
    with open(path, encoding="utf-8-sig") as f:
        r = csv.reader(f)
        header = next(r)
        wl = np.array([float(x) for x in header[1:]], dtype=np.float64)
        rows = []
        for row in r:
            rows.append([float(x) for x in row])
    M = np.array(rows, dtype=np.float64)
    time = M[:, 0]
    spectra = M[:, 1:]
    return time, wl, spectra

def load_gas(path):
    """Load gas csv (0.1 s) and downsample to 0.5 s to align with spectra."""
    with open(path, encoding="utf-8-sig") as f:
        r = csv.reader(f)
        header = next(r)
        # 时间s,累计耗氧量,氧枪流量,CO2流量,CO流量,CO2总排放量,CO总排放量
        t, cumO, q, co2, co = [], [], [], [], []
        for row in r:
            t.append(float(row[0])); cumO.append(float(row[1])); q.append(float(row[2]))
            co2.append(float(row[3])); co.append(float(row[4]))
    t = np.array(t); q = np.array(q); co2 = np.array(co2); co = np.array(co)
    # take every 5th sample (0.1 s -> 0.5 s)
    idx = np.arange(0, len(t), 5)
    return t[idx], q[idx], co2[idx], co[idx]

def spectral_driver(spectra, wl):
    edges = [(450.0, 560.0), (560.0, 650.0), (650.0, 760.0), (760.0, 850.0)]
    parts = []
    for a, b in edges:
        m = (wl >= a) & (wl < b)
        parts.append(np.log(np.maximum(np.mean(spectra[:, m], axis=1), 1.0)))
    return np.mean(np.column_stack(parts), axis=1)

def moving_mean(x, seconds):
    k = max(1, int(round(seconds / DT)))
    return np.convolve(x, np.ones(k) / k, mode="same")

def detrended(z):
    t = np.arange(len(z), dtype=float)
    A = np.column_stack([np.ones(len(z)), t])
    return z - A @ np.linalg.lstsq(A, z, rcond=None)[0]

def lag_corr(xw, yw, lag_samples, overlap):
    xx = detrended(xw[:overlap])
    yy = detrended(yw[lag_samples:lag_samples + overlap])
    sx, sy = np.std(xx), np.std(yy)
    if sx <= 1e-12 or sy <= 1e-12:
        return np.nan
    return float(np.mean((xx - np.mean(xx)) * (yy - np.mean(yy))) / (sx * sy))

# config identical to PRIMARY_DELAY_CONFIG in the answer
WINDOW_S, HORIZON_S, STRIDE_S = 150.0, 80.0, 30.0
PRESMOOTH_S, MIN_SCORE, MIN_CONTRAST = 3.0, 0.25, 0.10
QUERY_FLOWS = np.array([3.0, 4.0, 5.0, 6.0, 8.0, 10.0])

# load all heats
heats = {}
for a in range(1, 11):
    t, wl, spectra = load_spectral(SPEC_FILES[a])
    tg, q, co2, co = load_gas(GAS_FILES[a])
    n = min(len(spectra), len(q))
    heats[a] = dict(time=t[:n], wl=wl, spectra=spectra[:n], q=q[:n], co2=co2[:n], co=co[:n])
    print(f"A{a}: spectral n={len(t)}, gas downsample n={len(q)}, aligned n={n}")

# window lag evidence (identical to window_delay_rows)
W = int(round(WINDOW_S / DT)); H = int(round(HORIZON_S / DT)); overlap = W - H
stride = int(round(STRIDE_S / DT))
all_rows = []
for a in range(1, 11):
    h = heats[a]
    x0 = spectral_driver(h["spectra"], h["wl"])
    q, co2, co = h["q"], h["co2"], h["co"]
    x = moving_mean(x0, PRESMOOTH_S)
    y1 = moving_mean(co2, PRESMOOTH_S)
    y2 = moving_mean(co, PRESMOOTH_S)
    n_time = len(x)
    for start in range(0, n_time - W + 1, stride):
        r1 = np.array([lag_corr(x[start:start+W], y1[start:start+W], L, overlap) for L in range(H+1)])
        r2 = np.array([lag_corr(x[start:start+W], y2[start:start+W], L, overlap) for L in range(H+1)])
        score = (r1 + r2) / 2.0
        ip = int(np.nanargmax(score))
        contrast = float(score[ip] - np.nanmedian(score))
        boundary = bool(ip <= 2 or ip >= H - 2)
        valid = bool(
            (not boundary)
            and score[ip] >= MIN_SCORE
            and contrast >= MIN_CONTRAST
            and (r1[ip] > 0 or r2[ip] > 0)
            and np.nanstd(co2[start:start+W]) > 0.05
            and np.nanstd(co[start:start+W]) > 0.05
        )
        all_rows.append(dict(
            attachment=a,
            q_mean=float(np.mean(q[start:start+W])),
            lag_s=float(ip * DT),
            composite=float(score[ip]),
            valid=valid,
        ))
print(f"total windows: {len(all_rows)}")
print(f"valid windows per heat:")
for a in range(1, 11):
    rr = [r for r in all_rows if r["attachment"] == a]
    v = [r for r in rr if r["valid"]]
    print(f"  A{a}: {len(v)}/{len(rr)}")

def fit_isotonic(rows):
    good = [r for r in rows if r["valid"]]
    if len(good) < 5:
        med = float(np.median([r["lag_s"] for r in good])) if good else 40.0
        return None, med
    qs = np.array([r["q_mean"] for r in good])
    lags = np.array([r["lag_s"] for r in good])
    if qs.max() - qs.min() < 0.2:
        return None, float(np.median(lags))
    w = np.maximum(np.array([r["composite"] for r in good]), 0.05)
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
    iso.fit(qs, lags, sample_weight=w)
    return iso, float(np.median(lags))

def fit_abq(tau_vals, qs=QUERY_FLOWS):
    x = 1.0 / qs
    y = np.asarray(tau_vals, dtype=float)
    A = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return beta[0], beta[1]

results = []
for heldout in range(1, 11):
    train = [r for r in all_rows if r["attachment"] != heldout]
    iso, fallback = fit_isotonic(train)
    n_good = sum(1 for r in train if r["valid"])
    if iso is None:
        tau_vals = np.full(len(QUERY_FLOWS), fallback)
    else:
        tau_vals = iso.predict(QUERY_FLOWS)
    a, b = fit_abq(tau_vals)
    results.append(dict(heldout=heldout, n_good=n_good, fallback=fallback,
                        tau_at_flows=np.round(tau_vals, 2), a=a, b=b))

print()
print(f"{'heldout':>8} {'n_good':>7} {'a':>10} {'b':>10}   tau@3,4,5,6,8,10")
for r in results:
    t = " ".join(f"{v:.1f}" for v in r["tau_at_flows"])
    print(f"A{r['heldout']:>7} {r['n_good']:>7} {r['a']:>10.3f} {r['b']:>10.3f}   {t}")

print()
print("=== 10 groups of (a, b) for tau(q)=a+b/q ===")
for r in results:
    print(f"A{r['heldout']}: a={r['a']:.4f}, b={r['b']:.4f}")
