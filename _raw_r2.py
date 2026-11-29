# -*- coding: utf-8 -*-
import csv, numpy as np
from sklearn.isotonic import IsotonicRegression
DT=0.5
SPEC={1:"光谱_重构结果/6B03205_重构.csv",2:"光谱_重构结果/6B03206_重构.csv",3:"光谱_重构结果/6B03270_重构.csv",4:"光谱_重构结果/6B03271_重构.csv",5:"光谱_重构结果/6C02057_重构.csv",6:"光谱_重构结果/6C02058_重构.csv",7:"光谱_重构结果/6C02059_重构.csv",8:"光谱_重构结果/6C02060_重构.csv",9:"光谱_重构结果/6C02107_重构.csv",10:"光谱_重构结果/6C02108_重构.csv"}
GAS={1:"重构结果/附件1.炉号-6B03205_重构.csv",2:"重构结果/Attachment 2. Heat No. 6B03206_重构.csv",3:"重构结果/Attachment 3. Heat No. 6B03270_重构.csv",4:"重构结果/Attachment 4. Heat No. 6B03271_重构.csv",5:"重构结果/Attachment 5. Heat No. 6C02057_重构.csv",6:"重构结果/Attachment 6. Heat No. 6C02058_重构.csv",7:"重构结果/Attachment 7. Heat No. 6C02059_重构.csv",8:"重构结果/Attachment 8. Heat No. 6C02060_重构.csv",9:"重构结果/Attachment 9. Heat No. 6C02107_重构.csv",10:"重构结果/Attachment 10. Heat No. 6C02108_重构.csv"}
HEAT={1:"6B03205",2:"6B03206",3:"6B03270",4:"6B03271",5:"6C02057",6:"6C02058",7:"6C02059",8:"6C02060",9:"6C02107",10:"6C02108"}
def ls(p):
    with open(p,encoding='utf-8-sig') as f:
        r=csv.reader(f); h=next(r); wl=np.array([float(x) for x in h[1:]]); rows=[[float(x) for x in row] for row in r]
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
for a in range(1,11):
    t,wl,S=ls(SPEC[a]); q,c,o=lg(GAS[a]); n=min(len(S),len(q))
    x=mm(sd(S[:n],wl),3.0); y1=mm(c[:n],3.0); y2=mm(o[:n],3.0)
    for s0 in range(0,n-W+1,st):
        r1=np.array([lc(x[s0:s0+W],y1[s0:s0+W],L,ov) for L in range(H+1)])
        r2=np.array([lc(x[s0:s0+W],y2[s0:s0+W],L,ov) for L in range(H+1)])
        sc=(r1+r2)/2; ip=int(np.nanargmax(sc)); ct=float(sc[ip]-np.nanmedian(sc)); bd=ip<=2 or ip>=H-2
        v=(not bd) and sc[ip]>=0.25 and ct>=0.10 and (r1[ip]>0 or r2[ip]>0) and np.nanstd(c[s0:s0+W])>0.05 and np.nanstd(o[s0:s0+W])>0.05
        rows.append(dict(a=a,q=float(np.mean(q[s0:s0+W])),lag=float(ip*DT),sc=float(sc[ip]),v=v))
def r2_raw(a,b,sub):
    qs=np.array([r['q'] for r in sub]); y=np.array([r['lag'] for r in sub]); yh=a+b/qs
    ssr=float(np.sum((y-yh)**2)); sst=float(np.sum((y-y.mean())**2)); return 1-ssr/sst if sst>1e-12 else np.nan
groups={'B':([1,2,3,4]),'C':([5,6,7,8,9,10])}
print('raw-window R^2 of a+b/q (evaluated on valid training windows):')
for gn,mb in groups.items():
    for h in mb:
        tr=[r for r in rows if r['a'] in mb and r['a']!=h and r['v']]
        qs=np.array([r['q'] for r in tr]); lags=np.array([r['lag'] for r in tr]); wgt=np.maximum(np.array([r['sc'] for r in tr]),0.05)
        iso=IsotonicRegression(increasing=False,out_of_bounds='clip'); iso.fit(qs,lags,sample_weight=wgt)
        tv=iso.predict(QF); x=1/QF; A=np.column_stack([np.ones(6),x]); beta=np.linalg.lstsq(A,tv,rcond=None)[0]
        rr=r2_raw(beta[0],beta[1],tr)
        print(f'{gn} A{h}({HEAT[h]}): n={len(tr)}, raw_window_R2={rr:.4f}')
