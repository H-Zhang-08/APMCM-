# -*- coding: utf-8 -*-
"""全10炉: 修复CSV + 全局尖峰猎取(3点二阶差) + 无下限Hampel对比"""
import sys, os, glob, json
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from pyxlsb import open_workbook

BASE=r"C:\Users\omelette\Desktop\buildingkk"; DATA=os.path.join(BASE,"Data","Data")
OUT=os.path.join(BASE,"清洗结果"); os.makedirs(OUT,exist_ok=True)
GAS={2048:"累积耗氧量",2049:"CO2",2050:"CO"}
files=sorted(glob.glob(os.path.join(DATA,"*.xlsb")))

def window_slice(n,i,K):
    lo,hi=i-(K-1-K//2), i+K//2; lo,hi=max(0,lo),min(n-1,hi)
    if hi-lo+1<K:
        if lo==0: hi=min(n-1,K-1)
        else: lo=max(0,n-K)
    return lo,hi
def hampel_detect(x,K,nsig,floor):
    n=len(x); flags=np.zeros(n,bool)
    for i in range(n):
        lo,hi=window_slice(n,i,K); w=x[lo:hi+1]
        m=float(np.median(w)); mad=float(np.median(np.abs(w-m)))
        flags[i]=abs(x[i]-m)>nsig*1.4826*max(mad,floor)
    return flags

cand=[]   # (spikiness, heat, col, idx, val)
row_summary=[]
for f in files:
    heat=os.path.splitext(os.path.basename(f))[0]
    with open_workbook(f) as wb:
        ws=wb.get_sheet(list(wb.sheets)[0]); rows=list(ws.rows())
    t=np.arange(len(rows)-1)*0.5
    gas={nm:np.array([r[c].v for r in rows[1:]],float) for c,nm in GAS.items()}
    # 修复: 合并CSV
    with open(os.path.join(OUT,f"{heat}_气体.csv"),"w",encoding="utf-8-sig") as fh:
        fh.write("时间s,"+",".join(f"{nm}_原始,{nm}_清洗,{nm}_异常" for nm in GAS.values())+"\n")
    flags_all={}
    for nm,x in gas.items():
        gm=float(np.median(np.abs(x-np.median(x))))
        f1=hampel_detect(x,10,3,0.02*gm)      # 下限2%
        f0=hampel_detect(x,10,3,1e-9)         # 无下限(近似)
        flags_all[nm]=f1
        # 3点二阶差
        n=len(x); sp=np.zeros(n)
        for i in range(1,n-1): sp[i]=abs(x[i]-(x[i-1]+x[i+1])/2.0)
        for i in range(1,n-1):
            if sp[i]>0: cand.append((float(sp[i]),heat,nm,i,float(x[i])))
    # 写合并CSV
    for i in range(len(t)):
        parts=[f"{t[i]:.1f}"]
        for nm,x in gas.items():
            f1=flags_all[nm]; cl=x.copy()
            for j in np.where(f1)[0]:
                ci=np.where(~f1)[0]; idxs=np.sort(ci[np.argsort(np.abs(ci-j))[:3]])
                if idxs.size>=2:
                    p=np.polyfit(idxs.astype(float),x[idxs],1); cl[j]=np.polyval(p,j)
            parts += [f"{x[i]:.4f}",f"{cl[i]:.4f}",f"{int(f1[i])}"]
        with open(os.path.join(OUT,f"{heat}_气体.csv"),"a",encoding="utf-8-sig") as fh:
            fh.write(",".join(parts)+"\n")

cand.sort(key=lambda z:-z[0])
print("===== 全10炉 最尖的30个点(3点二阶差降序) =====")
print(f"{'尖度':>7} {'炉次':<26} {'列':<8} {'idx':>5} {'值':>8}  邻域(±2)")
for sp,heat,nm,i,v in cand[:30]:
    # 需要邻域, 重新读太慢, 这里只打印元信息
    print(f"{sp:7.3f} {heat:<26} {nm:<8} {i:>5} {v:>8.3f}")

with open(os.path.join(BASE,"全局尖峰候选.json"),"w",encoding="utf-8") as fh:
    json.dump([{"spikiness":s,"heat":h,"col":c,"idx":i,"value":v} for s,h,c,i,v in cand],fh,ensure_ascii=False,indent=1)
print("\n共收集候选点(尖度>0):",len(cand))
print("尖度>1.0 的点数:",sum(1 for s,_,_,_,_ in cand if s>1.0))
print("尖度>0.5 的点数:",sum(1 for s,_,_,_,_ in cand if s>0.5))
print("尖度>0.3 的点数:",sum(1 for s,_,_,_,_ in cand if s>0.3))
