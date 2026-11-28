# -*- coding: utf-8 -*-
"""10个炉次气体数据(累积耗氧量/CO2/CO)批量两轮Hampel清洗"""
import sys, os, glob, json
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
from pyxlsb import open_workbook

BASE = r"C:\Users\omelette\Desktop\buildingkk"
DATA = os.path.join(BASE, "Data", "Data")
OUT  = os.path.join(BASE, "清洗结果")
os.makedirs(OUT, exist_ok=True)

# ===== 可调参数(与附件1一致) =====
K=10; NSIG=3; FLOOR_FRAC=0.02; NEIGHBORS=3; FIT_DEG=1
GAS_COLS = {2048:"累积耗氧量", 2049:"CO2", 2050:"CO"}

def window_slice(n,i,K):
    lo,hi=i-(K-1-K//2), i+K//2
    lo,hi=max(0,lo),min(n-1,hi)
    if hi-lo+1<K:
        lo = max(0, hi-K+1) if lo==0 else lo
        hi = min(n-1, lo+K-1) if hi-lo+1<K else hi
    # 上面逻辑可能有坑, 用标准写法:
    lo,hi=i-(K-1-K//2), i+K//2
    lo,hi=max(0,lo),min(n-1,hi)
    if hi-lo+1<K:
        if lo==0: hi=min(n-1,K-1)
        else: lo=max(0,n-K)
    return lo,hi

def hampel_detect(x,K,nsig,floor_frac):
    n=len(x); gm=float(np.median(np.abs(x-np.median(x)))); floor=floor_frac*gm
    flags=np.zeros(n,bool); meds=np.zeros(n); mads=np.zeros(n)
    for i in range(n):
        lo,hi=window_slice(n,i,K); w=x[lo:hi+1]
        m=float(np.median(w)); mad=float(np.median(np.abs(w-m)))
        meds[i]=m; mads[i]=mad
        flags[i]=abs(x[i]-m)>nsig*1.4826*max(mad,floor)
    return flags,meds,mads,gm

def replace_outliers(x,flags,K_neigh=NEIGHBORS,deg=FIT_DEG):
    ci=np.where(~flags)[0]; out=x.copy()
    for i in np.where(flags)[0]:
        if ci.size==0: continue
        idxs=np.sort(ci[np.argsort(np.abs(ci-i))[:K_neigh]])
        if idxs.size>=2:
            p=np.polyfit(idxs.astype(float),x[idxs],deg); out[i]=np.polyval(p,i)
        elif idxs.size==1: out[i]=x[idxs[0]]
    return out

files=sorted(glob.glob(os.path.join(DATA,"*.xlsb")))
print(f"共 {len(files)} 个炉次文件\n")
summary={}
all_raw={}   # name -> dict(col->array) 供绘图

for fi,f in enumerate(files):
    base=os.path.basename(f)
    heat=os.path.splitext(base)[0]
    with open_workbook(f) as wb:
        ws=wb.get_sheet(list(wb.sheets)[0]); rows=list(ws.rows())
    t=np.arange(len(rows)-1)*0.5
    gas={nm: np.array([r[c].v for r in rows[1:]],float) for c,nm in GAS_COLS.items()}
    all_raw[heat]=gas
    summary[heat]={}
    line=[]
    for nm,x in gas.items():
        flags,meds,mads,gm=hampel_detect(x,K,NSIG,FLOOR_FRAC)
        clean=replace_outliers(x,flags)
        idx=np.where(flags)[0]
        summary[heat][nm]=dict(n=int(flags.sum()), idx=[int(i) for i in idx])
        line.append(f"{nm}:{flags.sum()}")
        # 存单炉CSV
        with open(os.path.join(OUT,f"{heat}_气体.csv"),"w",encoding="utf-8-sig") as fh:
            fh.write("时间s,原始,清洗,异常\n")
            for i in range(len(t)):
                fh.write(f"{t[i]:.1f},{x[i]:.4f},{clean[i]:.4f},{int(flags[i])}\n")
    print(f"[{heat}] " + "  ".join(line), flush=True)

# ===== 汇总表 =====
print("\n===== 汇总: 各炉各列异常点数量 =====")
print(f"{'炉次':<28}{'累积耗氧量':>10}{'CO2':>8}{'CO':>8}")
tot=np.zeros(3,int)
for heat,s in summary.items():
    print(f"{heat:<28}{s['累积耗氧量']['n']:>10}{s['CO2']['n']:>8}{s['CO']['n']:>8}")
    tot+= [s['累积耗氧量']['n'], s['CO2']['n'], s['CO']['n']]
print(f"{'合计':<28}{tot[0]:>10}{tot[1]:>8}{tot[2]:>8}")

with open(os.path.join(BASE,"气体清洗汇总.json"),"w",encoding="utf-8") as f:
    json.dump(summary,f,ensure_ascii=False,indent=2)

# ===== 大图: 3行(气体) x 10列(炉次) =====
fig,axes=plt.subplots(3,len(files),figsize=(3.2*len(files),9),sharey='row')
heat_names=list(summary.keys())
for r,nm in enumerate(["累积耗氧量","CO2","CO"]):
    for c,h in enumerate(heat_names):
        ax=axes[r,c]
        x=all_raw[h][nm]; idx=summary[h][nm]['idx']
        ax.plot(np.arange(len(x))*0.5,x,lw=0.4,color="#1f77b4")
        if idx:
            ax.scatter(np.array(idx)*0.5, x[np.array(idx)], c="red", s=8, zorder=5)
        if c==0: ax.set_ylabel(nm,fontsize=9)
        if r==0: ax.set_title(h.replace("Attachment ","").replace(". Heat No.",""),fontsize=8)
        if r==2: ax.set_xlabel("时间/s",fontsize=7)
        ax.tick_params(labelsize=6); ax.grid(alpha=0.2)
plt.suptitle("10炉气体 Hampel 两轮清洗 —— 红点=第一轮标出的异常 (窗口10, 3×MAD, 下限2%全局MAD)",fontsize=11)
plt.tight_layout(rect=[0,0,1,0.96])
out_png=os.path.join(BASE,"全部10炉_气体Hampel清洗.png")
plt.savefig(out_png,dpi=110)
print("已保存图:",out_png)
print("已保存单炉CSV到:",OUT)
