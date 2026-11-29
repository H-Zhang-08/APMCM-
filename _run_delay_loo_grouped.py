# -*- coding: utf-8 -*-
"""Within-group leave-one-heat-out: B组(A1-A4) 3+1, C组(A5-A10) 5+1."""
import csv
import numpy as np
from sklearn.isotonic import IsotonicRegression

DT = 0.5
SPEC = {1:"光谱_重构结果/6B03205_重构.csv",2:"光谱_重构结果/6B03206_重构.csv",
        3:"光谱_重构结果/6B03270_重构.csv",4:"光谱_重构结果/6B03271_重构.csv",
        5:"光谱_重构结果/6C02057_重构.csv",6:"光谱_重构结果/6C02058_重构.csv",
        7:"光谱_重构结果/6C02059_重构.csv",8:"光谱_重构结果/6C02060_重构.csv",
        9:"光谱_重构结果/6C02107_重构.csv",10:"光谱_重构结果/6C02108_重构.csv"}
GAS = {1:"重构结果/附件1.炉号-6B03205_重构.csv",2:"重构结果/Attachment 2. Heat No. 6B03206_重构.csv",
       3:"重构结果/Attachment 3. Heat No. 6B03270_重构.csv",4:"重构结果/Attachment 4. Heat No. 6B03271_重构.csv",
       5:"重构结果/Attachment 5. Heat No. 6C02057_重构.csv",6:"重构结果/Attachment 6. Heat No. 6C02058_重构.csv",
       7:"重构结果/Attachment 7. Heat No. 6C02059_重构.csv",8:"重构结果/Attachment 8. Heat No. 6C02060_重构.csv",
       9:"重构结果/Attachment 9. Heat No. 6C02107_重构.csv",10:"重构结果/Attachment 10. Heat No. 6C02108_重构.csv"}
HEATID = {1:"6B03205",2:"6B03206",3:"6B03270",4:"6B03271",5:"6C02057",
          6:"6C02058",7:"6C02059",8:"6C02060",9:"6C02107",10:"6C02108"}
GROUP_B = [1,2,3,4]
GROUP_C = [5,6,7,8,9,10]

def load_spec(p):
    with open(p, encoding="utf-8-sig") as f:
        r = csv.reader(f); h = next(r)
        wl = np.array([float(x) for x in h[1:]])
        rows = [[float(x) for x in row] for row in r]
    M = np.array(rows)
    return wl, M[:, 1:]

def load_gas(p):
    with open(p, encoding="utf-8-sig") as f:
        r = csv.reader(f); next(r)
        q, c2, co = [], [], []
        for row in r:
            q.append(float(row[2])); c2.append(float(row[3])); co.append(float(row[4]))
    q = np.array(q); c2 = np.array(c2); co = np.array(co)
    idx = np.arange(0, len(q), 5)
    return q[idx], c2[idx], co[idx]

def sd(S, wl):
    edges = [(450.0,560.0),(560.0,650.0),(650.0,760.0),(760.0,850.0)]
    parts = []
    for a,b in edges:
        m = (wl>=a)&(wl<b)
        parts.append(np.log(np.maximum(np.mean(S[:,m],axis=1),1.0)))
    return np.mean(np.column_stack(parts), axis=1)

def mm(x,s):
    k = max(1, int(round(s/DT))); return np.convolve(x, np.ones(k)/k, mode="same")

def det(z):
    t = np.arange(len(z), dtype=float); A = np.column_stack([np.ones(len(z)), t])
    return z - A @ np.linalg.lstsq(A, z, rcond=None)[0]

def lc(xw,yw,L,ov):
    xx = det(xw[:ov]); yy = det(yw[L:L+ov])
    sx, sy = np.std(xx), np.std(yy)
    if sx<=1e-12 or sy<=1e-12: return np.nan
    return float(np.mean((xx-np.mean(xx))*(yy-np.mean(yy)))/(sx*sy))

W = int(round(150/DT)); H = int(round(80/DT)); ov = W-H; stride = int(round(30/DT))
rows = []
for a in range(1,11):
    wl, S = load_spec(SPEC[a]); q, c2, co = load_gas(GAS[a])
    n = min(len(S), len(q))
    x = mm(sd(S[:n], wl), 3.0); y1 = mm(c2[:n], 3.0); y2 = mm(co[:n], 3.0)
    for st in range(0, n-W+1, stride):
        r1 = np.array([lc(x[st:st+W], y1[st:st+W], L, ov) for L in range(H+1)])
        r2 = np.array([lc(x[st:st+W], y2[st:st+W], L, ov) for L in range(H+1)])
        sc = (r1+r2)/2; ip = int(np.nanargmax(sc)); contrast = float(sc[ip]-np.nanmedian(sc))
        bd = ip<=2 or ip>=H-2
        valid = (not bd) and sc[ip]>=0.25 and contrast>=0.10 and (r1[ip]>0 or r2[ip]>0) \
                and np.nanstd(c2[st:st+W])>0.05 and np.nanstd(co[st:st+W])>0.05
        rows.append(dict(attachment=a, q_mean=float(np.mean(q[st:st+W])),
                         lag_s=float(ip*DT), composite=float(sc[ip]), valid=valid))

print("valid windows per heat:")
for a in range(1,11):
    rr=[r for r in rows if r['attachment']==a]
    print(f"  A{a}: {sum(r['valid'] for r in rr)}/{len(rr)}")

def fit_iso(train):
    good=[r for r in train if r['valid']]
    if len(good)<5:
        med = float(np.median([r['lag_s'] for r in good])) if good else 40.0
        return None, med
    qs=np.array([r['q_mean'] for r in good]); lags=np.array([r['lag_s'] for r in good])
    if qs.max()-qs.min()<0.2:
        return None, float(np.median(lags))
    wgt=np.maximum(np.array([r['composite'] for r in good]),0.05)
    iso=IsotonicRegression(increasing=False, out_of_bounds='clip')
    iso.fit(qs,lags,sample_weight=wgt)
    return iso, float(np.median(lags))

QF = np.array([3.,4.,5.,6.,8.,10.])
def fit_abq(tv):
    x=1.0/QF; A=np.column_stack([np.ones(len(x)),x])
    beta=np.linalg.lstsq(A,np.asarray(tv,float),rcond=None)[0]
    return beta[0], beta[1]

results=[]
for grp, tag in ((GROUP_B,'B'),(GROUP_C,'C')):
    for heldout in grp:
        train=[r for r in rows if r['attachment'] in grp and r['attachment']!=heldout]
        iso, fb = fit_iso(train)
        n_good=sum(1 for r in train if r['valid'])
        tv = np.full(len(QF), fb) if iso is None else iso.predict(QF)
        a,b = fit_abq(tv)
        results.append(dict(grp=tag, heldout=heldout, n_good=n_good,
                            tau=np.round(tv,2), a=a, b=b))

print()
print(f"{'组':>2} {'被扣炉':>6} {'n_good':>7} {'a':>10} {'b':>10}   tau@3,4,5,6,8,10")
for r in results:
    t=" ".join(f"{v:.1f}" for v in r['tau'])
    print(f"{r['grp']:>2} A{r['heldout']:>5} {r['n_good']:>7} {r['a']:>10.4f} {r['b']:>10.4f}   {t}")

print()
print("=== 10 groups of (a,b), tau(q)=a+b/q ===")
for r in results:
    print(f"{r['grp']}组 被扣炉A{r['heldout']}({HEATID[r['heldout']]}): a={r['a']:.4f}, b={r['b']:.4f}")
