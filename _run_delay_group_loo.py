# -*- coding: utf-8 -*-
"""Grouped leave-one-out transport-delay fit: B group (1-4, 3+1), C group (5-10, 5+1).
Each fold: fit isotonic tau(q) on training heats in the same group, then fit a+b/q
to tau(q) at query flows, and report R^2 of that a+b/q fit."""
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
HEAT_ID = {1:"6B03205",2:"6B03206",3:"6B03270",4:"6B03271",5:"6C02057",
           6:"6C02058",7:"6C02059",8:"6C02060",9:"6C02107",10:"6C02108"}

def load_spec(p):
    with open(p, encoding="utf-8-sig") as f:
        r = csv.reader(f); h = next(r)
        wl = np.array([float(x) for x in h[1:]])
        rows = [[float(x) for x in row] for row in r]
    M = np.array(rows); return M[:,0], wl, M[:,1:]

def load_gas(p):
    with open(p, encoding="utf-8-sig") as f:
        r = csv.reader(f); next(r)
        q=[]; c2=[]; co=[]
        for row in r:
            q.append(float(row[2])); c2.append(float(row[3])); co.append(float(row[4]))
    q=np.array(q); c2=np.array(c2); co=np.array(co)
    idx = np.arange(0, len(q), 5)
    return q[idx], c2[idx], co[idx]

def spectral_driver(S, wl):
    edges=[(450,560),(560,650),(650,760),(760,850)]; parts=[]
    for a,b in edges:
        m=(wl>=a)&(wl<b); parts.append(np.log(np.maximum(np.mean(S[:,m],axis=1),1.0)))
    return np.mean(np.column_stack(parts),axis=1)

def moving_mean(x,s):
    k=max(1,int(round(s/DT))); return np.convolve(x,np.ones(k)/k,mode="same")

def detrended(z):
    t=np.arange(len(z),dtype=float); A=np.column_stack([np.ones(len(z)),t])
    return z-A@np.linalg.lstsq(A,z,rcond=None)[0]

def lag_corr(xw,yw,L,ov):
    xx=detrended(xw[:ov]); yy=detrended(yw[L:L+ov]); sx,sy=np.std(xx),np.std(yy)
    if sx<=1e-12 or sy<=1e-12: return np.nan
    return float(np.mean((xx-np.mean(xx))*(yy-np.mean(yy)))/(sx*sy))

W=int(round(150/DT)); H=int(round(80/DT)); ov=W-H; stride=int(round(30/DT))
QUERY=np.array([3.,4.,5.,6.,8.,10.])

# window evidence
rows=[]
for a in range(1,11):
    t,wl,S=load_spec(SPEC[a]); q,c2,co=load_gas(GAS[a]); n=min(len(S),len(q))
    x=moving_mean(spectral_driver(S[:n],wl),3.0); y1=moving_mean(c2[:n],3.0); y2=moving_mean(co[:n],3.0)
    for st in range(0,n-W+1,stride):
        r1=np.array([lag_corr(x[st:st+W],y1[st:st+W],L,ov) for L in range(H+1)])
        r2=np.array([lag_corr(x[st:st+W],y2[st:st+W],L,ov) for L in range(H+1)])
        sc=(r1+r2)/2; ip=int(np.nanargmax(sc)); contrast=float(sc[ip]-np.nanmedian(sc)); bd=ip<=2 or ip>=H-2
        valid=(not bd) and sc[ip]>=0.25 and contrast>=0.10 and (r1[ip]>0 or r2[ip]>0) and np.nanstd(c2[st:st+W])>0.05 and np.nanstd(co[st:st+W])>0.05
        rows.append(dict(att=a,q=float(np.mean(q[st:st+W])),lag=float(ip*DT),score=float(sc[ip]),valid=valid))

def fit_iso(sub):
    g=[r for r in sub if r["valid"]]
    if len(g)<5:
        med=float(np.median([r["lag"] for r in g])) if g else 40.0
        return None, med, len(g)
    qs=np.array([r["q"] for r in g]); lags=np.array([r["lag"] for r in g])
    if qs.max()-qs.min()<0.2:
        return None, float(np.median(lags)), len(g)
    wgt=np.maximum(np.array([r["score"] for r in g]),0.05)
    iso=IsotonicRegression(increasing=False,out_of_bounds="clip"); iso.fit(qs,lags,sample_weight=wgt)
    return iso, None, len(g)

def fit_abq_r2(tau_vals):
    qs=QUERY; x=1.0/qs; y=np.asarray(tau_vals,dtype=float)
    A=np.column_stack([np.ones(len(x)),x]); beta,*_=np.linalg.lstsq(A,y,rcond=None)
    yhat=A@beta
    ss_res=float(np.sum((y-yhat)**2)); ss_tot=float(np.sum((y-np.mean(y))**2))
    r2 = 1.0-ss_res/ss_tot if ss_tot>1e-12 else np.nan
    return beta[0], beta[1], r2, yhat

groups = {"B": ([1,2,3,4], "3+1"), "C": ([5,6,7,8,9,10], "5+1")}
out=[]
for gname,(members,label) in groups.items():
    for held in members:
        train=[r for r in rows if r["att"] in members and r["att"]!=held]
        iso, fallback, ngood = fit_iso(train)
        if iso is None:
            tv=np.full(len(QUERY), fallback)
        else:
            tv=iso.predict(QUERY)
        a,b,r2,yhat = fit_abq_r2(tv)
        out.append(dict(group=gname, scheme=label, heldout=held, heat=HEAT_ID[held],
                        n_good=ngood, a=a, b=b, r2=r2, tau=np.round(tv,2)))

print(f"{'组':>2} {'方案':>4} {'被扣炉':>5} {'炉号':>8} {'n_good':>6} {'a':>10} {'b':>10} {'R^2':>8}   tau@3,4,5,6,8,10")
for r in out:
    t=" ".join(f"{v:.1f}" for v in r["tau"])
    print(f"{r['group']:>2} {r['scheme']:>4} A{r['heldout']:>4} {r['heat']:>8} {r['n_good']:>6} "
          f"{r['a']:>10.4f} {r['b']:>10.4f} {r['r2']:>8.4f}   {t}")

print()
print("=== 10 组 (a, b) + R^2 ===")
for r in out:
    print(f"{r['group']}组 A{r['heldout']}({r['heat']}): a={r['a']:.4f}, b={r['b']:.4f}, R^2={r['r2']:.4f}")
