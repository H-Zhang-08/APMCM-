import os
import re
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def locate(rel):
    d = HERE
    for _ in range(6):
        p = os.path.join(d, rel)
        if os.path.exists(p):
            return p
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    raise FileNotFoundError(rel)


SPEC_DIR = locate(os.path.join("光谱_重构结果_csv带表头", "输出_光谱_重构结果"))
GAS_DIR = locate(os.path.join("重构结果new", "重构结果"))
OUT = HERE
PREFIX = "6C"
TAG = "6C"
A_COMP = 15
NPT = 25
SEED = 20261129

TAU = {
    "6C02057": (1.5722, 176.1483),
    "6C02058": (10.7446, 147.8581),
    "6C02059": (15.4410, 99.7395),
    "6C02060": (8.7813, 152.9987),
    "6C02107": (2.8926, 197.7312),
    "6C02108": (16.3169, 129.7559),
}


def write(path, header, rows):
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(r) + "\n")
    print("  saved %-36s %5d rows x %3d cols" % (os.path.basename(path), len(rows), len(header)))


def pls1(Xm, yv, A):
    W = np.zeros((Xm.shape[1], A))
    P = np.zeros((Xm.shape[1], A))
    qv = np.zeros(A)
    Xr = Xm.copy()
    yr = yv.copy()
    for a in range(A):
        w = Xr.T @ yr
        w /= np.linalg.norm(w)
        t = Xr @ w
        tt = t @ t
        p = Xr.T @ t / tt
        qv[a] = yr @ t / tt
        Xr -= np.outer(t, p)
        yr -= qv[a] * t
        W[:, a] = w
        P[:, a] = p
    return W @ np.linalg.inv(P.T @ W) @ qv


gas = {}
for fp in os.listdir(GAS_DIR):
    if fp.endswith("_重构.csv"):
        gas[re.search(r"6[BC]\d{5}", fp).group(0)] = pd.read_csv(
            os.path.join(GAS_DIR, fp), encoding="utf-8-sig")

spec, wl = {}, None
for fp in sorted(os.listdir(SPEC_DIR)):
    if not fp.endswith("_重构.csv"):
        continue
    heat = fp.replace("_重构.csv", "")
    if not heat.startswith(PREFIX):
        continue
    df = pd.read_csv(os.path.join(SPEC_DIR, fp), encoding="utf-8-sig")
    if wl is None:
        wl = np.array([float(c) for c in df.columns[1:]])
    spec[heat] = (df.iloc[:, 0].to_numpy(float), df.iloc[:, 1:].to_numpy(float))
    del df


def align(heat, a0, b0):
    ts, X = spec[heat]
    d = gas[heat]
    tf = d["时间s"].to_numpy(float)
    q = d["氧枪流量"].to_numpy(float)
    tau_s = np.interp(ts, tf, a0 + b0 / np.maximum(q, 1e-6))
    tgt = ts + tau_s
    idx = np.where(tgt <= tf[-1])[0]
    return ts[idx], tau_s[idx], X[idx], np.interp(tgt[idx], tf, d["CO流量"].to_numpy(float))


rng = np.random.default_rng(SEED)
summ, chk = [], []
for test_heat in sorted(spec):
    a0, b0 = TAU[test_heat]
    train = [h for h in sorted(spec) if h != test_heat]
    Xt = np.concatenate([align(h, a0, b0)[2] for h in train])
    yt = np.concatenate([align(h, a0, b0)[3] for h in train])
    mu = Xt.mean(axis=0)
    ym = yt.mean()
    beta = pls1(Xt - mu, yt - ym, A_COMP)

    ts1, tau1, X1, y1 = align(test_heat, a0, b0)
    pred = (X1 - mu) @ beta + ym
    r2 = 1 - ((y1 - pred) ** 2).sum() / ((y1 - y1.mean()) ** 2).sum()
    corr = np.corrcoef(y1, pred)[0, 1]
    summ.append([test_heat, "%.4f" % a0, "%.4f" % b0, "%.4f" % r2, "%.4f" % corr,
                 "%.4f" % np.abs(y1 - pred).mean()])
    pick = np.sort(rng.choice(len(y1), NPT, replace=False))
    for p in pick:
        chk.append([test_heat, "%.1f" % ts1[p], "%.1f" % tau1[p], "%.4f" % y1[p],
                    "%.4f" % pred[p], "%.4f" % (pred[p] - y1[p])])
    write(os.path.join(OUT, "beta_CO_%s_loho_%s.csv" % (TAG, test_heat)), ["wavelength_nm", "beta"],
          [["%.3f" % wl[j], "%.10f" % beta[j]] for j in range(len(wl))])

write(os.path.join(OUT, "loho_%s_CO_summary.csv" % TAG),
      ["test_heat", "tau_a", "tau_b", "r2", "corr", "mae"], summ)
write(os.path.join(OUT, "loho_%s_CO_check.csv" % TAG),
      ["test_heat", "time_s", "tau_s", "CO2_actual", "CO2_pred", "diff"], chk)
print("%s LOHO with per-fold tau: mean R2=%.4f  mean corr=%.4f  mean MAE=%.4f"
      % (TAG, np.mean([float(r[3]) for r in summ]), np.mean([float(r[4]) for r in summ]),
         np.mean([float(r[5]) for r in summ])))
