# -*- coding: utf-8 -*-
"""Refit tau(q)=a+b/q for B-group folds A1,A3,A4 with constraint a>=5."""
import csv
import numpy as np
from sklearn.isotonic import IsotonicRegression

DT=0.5
SPEC={1:"光谱_重构结果/6B03205_重构.csv",2:"光谱_重构结果/6B03206_重构.csv",3:"光谱_重构结果/6B03270_重构.csv",4:"光谱_重构结果/6B03271_重构.csv"}
GAS={1:"重构结果/附件1.炉号-6B03205_重构.csv",2:"重构结果/Attachment 2. Heat No. 6B03206_重构.csv",3:"重构结果/Attachment 3. Heat No. 6B03270_重构.csv",4:"重构结果/Attachment 4. Heat No. 6B03271_重构.csv"}
HEAT={1:"6B03205",2:"6B03206",3:"6B03270",4:"6B03271"}

def ls(p):
    with open(p,encoding='utf-8-sig') as f:
        r=csv.reader(f); h=next(r); wl=np.array([float(x) for x in h[1:]])
        rows=[[float(x) for x in row] for row in r]
    M=np.array(rows); return M[:,0],wl,M[:,1:]
def lg(p):
    with open(p,encoding='utf-8-sig') as f:
        r=csv.reader(f); next(r); q=[];c=[];o=[]
        for row in r: q.append(float(row[2])); c.append(float(row[3])); o.append(float(row[4]))
    q=np.array(q);c=np.array(c);o=np.array(o); idx=np.arange(0,len(q),5); return q[idx],c[idx],o[idx]
def sd(S,wl):
    e=[(450,560),(560,650),(650,760),(760,850)]; ps=[]
    for a,b in e:
        m=(wl>=a)&(wl<b); ps.append(np.log(np.maximum(np.mean(S[:,m],axis=1),1.0)))
    return np.mean(np.column_stack(ps),axis=1)
def mm(x,s):
    k=max(1,int(round(s/DT))); return np.convolve(x,np.ones(k)/k,mode='same')
def det(z):
    t=np.arange(len(z)); A=np.column_stack([np.ones(len(z)),t]); return z-A@np.linalg.lstsq(A,z,rcond=None)[0]
def lc(xw,yw,L,ov):
    xx=det(xw[:ov]); yy=det(yw[L:L+ov]); sx,sy=np.std(xx),np.std(yy)
    if sx<=1e-12 or sy<=1e-12: return np.nan
    return float(np.mean((xx-np.mean(xx))*(yy-np.mean(yy)))/(sx*sy))
W=int(round(150/DT));H=int(round(80/DT));ov=W-H;st=int(round(30/DT));QF=np.array([3.,4.,5.,6.,8.,10.])
rows=[]
for a in range(1,5):
    t,wl,S=ls(SPEC[a]); q,c,o=lg(GAS[a]); n=min(len(S),len(q))
    x=mm(sd(S[:n],wl),3.0); y1=mm(c[:n],3.0); y2=mm(o[:n],3.0)
    for s0 in range(0,n-W+1,st):
        r1=np.array([lc(x[s0:s0+W],y1[s0:s0+W],L,ov) for L in range(H+1)])
        r2=np.array([lc(x[s0:s0+W],y2[s0:s0+W],L,ov) for L in range(H+1)])
        sc=(r1+r2)/2; ip=int(np.nanargmax(sc)); ct=float(sc[ip]-np.nanmedian(sc)); bd=ip<=2 or ip>=H-2
        v=(not bd) and sc[ip]>=0.25 and ct>=0.10 and (r1[ip]>0 or r2[ip]>0) and np.nanstd(c[s0:s0+W])>0.05 and np.nanstd(o[s0:s0+W])>0.05
        rows.append(dict(a=a,q=float(np.mean(q[s0:s0+W])),lag=float(ip*DT),sc=float(sc[ip]),v=v))

def fit_abq_constrained(y, amin=5.0):
    x=1.0/QF
    # unconstrained
    A=np.column_stack([np.ones(len(x)),x]); beta=np.linalg.lstsq(A,y,rcond=None)[0]
    a_u,b_u=beta[0],beta[1]
    if a_u >= amin:
        a,b = a_u,b_u
    else:
        a = amin
        # fixed a, least squares for b
        b = float(np.sum(x*(y-a))/np.sum(x*x))
    yh=a+b*x
    ssr=float(np.sum((y-yh)**2)); sst=float(np.sum((y-np.mean(y))**2))
    r2=1-ssr/sst if sst>1e-12 else np.nan
    return a,b,r2,a_u,b_u

B=[1,2,3,4]
print('full-precision tau(q) and refit (constraint a>=5) for A1,A3,A4:')
for h in B:
    tr=[r for r in rows if r['a'] in B and r['a']!=h and r['v']]
    qs=np.array([r['q'] for r in tr]); lags=np.array([r['lag'] for r in tr]); wgt=np.maximum(np.array([r['sc'] for r in tr]),0.05)
    iso=IsotonicRegression(increasing=False,out_of_bounds='clip'); iso.fit(qs,lags,sample_weight=wgt)
    y=iso.predict(QF)
    if h in (1,3,4):
        a,b,r2,a_u,b_u = fit_abq_constrained(y,5.0)
        print(f'A{h}({HEAT[h]}): tau@QF={np.round(y,3)}')
        print(f'   unconstrained a={a_u:.4f} b={b_u:.4f}')
        print(f'   constrained(a>=5) a={a:.4f} b={b:.4f}  R2={r2:.4f}')
