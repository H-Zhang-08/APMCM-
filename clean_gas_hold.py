# -*- coding: utf-8 -*-
"""hold数据专用两轮Hampel: 只标'单点打破hold'的异常, 再用3邻点拟合替换"""
import sys, glob, os, json
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei"]
plt.rcParams["axes.unicode_minus"]=False

D=r"C:\Users\omelette\Desktop\buildingkk\清洗结果"
OUT=r"C:\Users\omelette\Desktop\buildingkk\清洗结果_hold"
os.makedirs(OUT,exist_ok=True)
cols={"累积耗氧量":1,"CO2":4,"CO":7}
EPS=1e-6      # 打破hold的浮点容差
NEIGH=3; DEG=1

def detect_hold_outlier(x, eps=EPS):
    """Hampel式孤立性检测: 左右邻点相等且中心偏离>=res"""
    n=len(x); f=np.zeros(n,bool)
    for i in range(1,n-1):
        if x[i-1]==x[i+1] and abs(x[i]-x[i-1])>eps:
            f[i]=True
    return f

def replace_outliers(x,f,K=NEIGH,deg=DEG):
    ci=np.where(~f)[0]; out=x.copy()
    for i in np.where(f)[0]:
        idxs=np.sort(ci[np.argsort(np.abs(ci-i))[:K]])
        if idxs.size>=2:
            p=np.polyfit(idxs.astype(float),x[idxs],deg); out[i]=np.polyval(p,i)
        elif idxs.size==1: out[i]=x[idxs[0]]
    return out

files=sorted(glob.glob(os.path.join(D,"*_气体.csv")))
summary={}
allx={}
print(f"{'炉次':<26}{'累积耗氧量':>10}{'CO2':>8}{'CO':>8}")
tot=[0,0,0]
for f in files:
    d=np.genfromtxt(f,delimiter=",",skip_header=1,encoding="utf-8-sig")
    heat=os.path.basename(f).replace("_气体.csv","")
    summary[heat]={}; allx[heat]={}
    cnts=[]
    for k,(nm,c) in enumerate(cols.items()):
        x=d[:,c]; fl=detect_hold_outlier(x); cl=replace_outliers(x,fl)
        summary[heat][nm]=dict(n=int(fl.sum()), idx=[int(i) for i in np.where(fl)[0]])
        allx[heat][nm]=(x,cl,fl)
        cnts.append(int(fl.sum())); tot[k]+=cnts[-1]
    print(f"{heat:<26}{cnts[0]:>10}{cnts[1]:>8}{cnts[2]:>8}")

print("-"*46)
print(f"{'合计':<26}{tot[0]:>10}{tot[1]:>8}{tot[2]:>8}")

# 保存清洗后CSV + 汇总
for f in files:
    d=np.genfromtxt(f,delimiter=",",skip_header=1,encoding="utf-8-sig")
    heat=os.path.basename(f).replace("_气体.csv","")
    t=d[:,0]
    with open(os.path.join(OUT,f"{heat}_气体.csv"),"w",encoding="utf-8-sig") as fh:
        fh.write("时间s")
        for nm in cols: fh.write(f",{nm}_原始,{nm}_清洗,{nm}_异常")
        fh.write("\n")
        for i in range(len(t)):
            row=[f"{t[i]:.1f}"]
            for nm,c in cols.items():
                x,cl,fl=allx[heat][nm]
                row += [f"{x[i]:.4f}",f"{cl[i]:.4f}",f"{int(fl[i])}"]
            fh.write(",".join(row)+"\n")
json.dump(summary,open(r"C:\Users\omelette\Desktop\buildingkk\气体清洗_hold汇总.json","w",encoding="utf-8"),ensure_ascii=False,indent=2)

# 图: 只画有异常的炉次, 放大异常点附近
fig_heats=[h for h,s in summary.items() if sum(v['n'] for v in s.values())>0]
print("\n有异常的炉次:",fig_heats)
if fig_heats:
    fig,axes=plt.subplots(len(fig_heats),3,figsize=(15,3*len(fig_heats)))
    if len(fig_heats)==1: axes=axes[None,:]
    for r,h in enumerate(fig_heats):
        for c,nm in enumerate(cols):
            x,cl,fl=allx[h][nm]; idx=np.where(fl)[0]
            ax=axes[r,c]
            ax.plot(np.arange(len(x))*0.5,x,lw=0.6,color="#1f77b4",label="原始")
            if len(idx):
                ax.scatter(idx*0.5,x[idx],c="red",s=40,zorder=5,label=f"异常{len(idx)}")
                # 放大异常点
                for ii in idx:
                    lo=max(0,ii-4); hi=min(len(x),ii+5)
                    ax.plot(np.arange(lo,hi)*0.5,cl[lo:hi],lw=1.2,color="#d62728",alpha=0.8)
            if c==0: ax.set_ylabel(h,fontsize=9)
            if r==0: ax.set_title(nm,fontsize=10)
            ax.grid(alpha=0.3); ax.legend(fontsize=7)
    plt.suptitle("hold数据 Hampel(孤立性约束) 检出的异常点 —— 红点",fontsize=12)
    plt.tight_layout(rect=[0,0,1,0.96])
    plt.savefig(r"C:\Users\omelette\Desktop\buildingkk\气体Hampel_hold异常.png",dpi=110)
    print("已保存图")
print("已保存:",OUT)
