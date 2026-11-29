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
PREFIX = "6B"
TAG = "6B"
A = 15
N, SEED = 100, 20261129
TAU_A, TAU_B = 12.8, 111.3


def write(path, header, rows):
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(r) + "\n")
    print("  saved %-32s %5d rows x %3d cols" % (os.path.basename(path), len(rows), len(header)))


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

recs, wl = [], None
for fp in sorted(os.listdir(SPEC_DIR)):
    if not fp.endswith("_重构.csv"):
        continue
    heat = fp.replace("_重构.csv", "")
    if not heat.startswith(PREFIX):
        continue
    df = pd.read_csv(os.path.join(SPEC_DIR, fp), encoding="utf-8-sig")
    if wl is None:
        wl = np.array([float(c) for c in df.columns[1:]])
    ts = df.iloc[:, 0].to_numpy(float)
    X = df.iloc[:, 1:].to_numpy(float)
    d = gas[heat]
    tf = d["时间s"].to_numpy(float)
    q = d["氧枪流量"].to_numpy(float)
    tau_s = np.interp(ts, tf, TAU_A + TAU_B / np.maximum(q, 1e-6))
    tgt = ts + tau_s
    idx = np.where(tgt <= tf[-1])[0]
    recs.append((heat, ts[idx], tau_s[idx], X[idx],
                 np.interp(tgt[idx], tf, d["CO2流量"].to_numpy(float))))
    del df, X

Xall = np.concatenate([r[3] for r in recs])
y = np.concatenate([r[4] for r in recs])
heats = np.concatenate([[r[0]] * len(r[1]) for r in recs])
tsa = np.concatenate([r[1] for r in recs])
taus = np.concatenate([r[2] for r in recs])
n_heat = len(recs)

mu = Xall.mean(axis=0)
ym = y.mean()
beta = pls1(Xall - mu, y - ym, A)
pred = (Xall - mu) @ beta + ym

write(os.path.join(OUT, "beta_CO2_%s_pls.csv" % TAG), ["wavelength_nm", "beta"],
      [["%.3f" % wl[j], "%.10f" % beta[j]] for j in range(len(wl))])

rng = np.random.default_rng(SEED)
pick = np.sort(rng.choice(len(y), N, replace=False))
write(os.path.join(OUT, "check_CO2_%s_pls.csv" % TAG),
      ["n", "heat", "time_s", "tau_s", "CO2_actual", "CO2_pred", "diff"],
      [["%d" % (k + 1), str(heats[pick[k]]), "%.1f" % tsa[pick[k]], "%.1f" % taus[pick[k]],
        "%.4f" % y[pick[k]], "%.4f" % pred[pick[k]], "%.4f" % (pred[pick[k]] - y[pick[k]])]
       for k in range(N)])

rows = []
for h in [r[0] for r in recs]:
    m = heats == h
    rows.append([h, str(int(m.sum())),
                 "%.4f" % (1 - ((y[m] - pred[m]) ** 2).sum() / ((y[m] - y[m].mean()) ** 2).sum()),
                 "%.4f" % np.abs(y[m] - pred[m]).mean()])
write(os.path.join(OUT, "per_heat_%s_pls.csv" % TAG), ["heat", "n", "r2", "mae"], rows)

print("%s: heats=%d  n=%d  A=%d  R2=%.4f  MAE=%.4f  mu_beta=%.4f  intercept_plain=%.4f"
      % (TAG, n_heat, len(y), A, 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
         np.abs(y - pred).mean(), mu @ beta, ym - mu @ beta))
