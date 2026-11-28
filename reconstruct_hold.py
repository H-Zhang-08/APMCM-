# -*- coding: utf-8 -*-
"""hold结构感知连续化重构 v2: 氧枪流量改用 分段平均+滑动中位数+SG 平滑"""
import sys, glob, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import medfilt, savgol_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei"]
plt.rcParams["axes.unicode_minus"]=False

BASE=r"C:\Users\omelette\Desktop\buildingkk"
D=os.path.join(BASE,"清洗结果_hold")
OUT=os.path.join(BASE,"重构结果")
FIG=os.path.join(OUT,"图")
os.makedirs(FIG,exist_ok=True)
DT=0.1
MED_WIN=15     # 滑动中位数窗口(0.5s网格, 15点=7.5s)
SG_WIN=31      # Savitzky-Golay窗口(15.5s)
SG_POLY=3      # SG多项式阶数

def runlen(x):
    n=len(x); s=[];e=[];v=[];i=0
    while i<n:
        j=i
        while j+1<n and x[j+1]==x[j]: j+=1
        s.append(i);e.append(j);v.append(x[i]);i=j+1
    return np.array(s,float),np.array(e,float),np.array(v,float)

def pchip_series(x,t_fine):
    s,e,L=runlen(x); tau=0.5*(s+e)/2
    f=PchipInterpolator(tau,L,extrapolate=False)
    y=np.empty_like(t_fine); lo,hi=tau[0],tau[-1]
    m=(t_fine>=lo)&(t_fine<=hi); y[m]=f(t_fine[m])
    y[t_fine<lo]=L[0]; y[t_fine>hi]=L[-1]
    return y

def flow_smooth(O,t_orig,t_fine):
    """氧枪流量: 分段平均 -> 0.5s网格 -> 滑动中位数 -> SG -> 0.1s细网格"""
    s,e,L=runlen(O); tau=0.5*(s+e)/2
    dO=np.diff(L); dtau=np.diff(tau); Q=dO/dtau          # 分段平均流量
    tQ=0.5*(tau[:-1]+tau[1:])
    # 1) 重采样到0.5s均匀网格
    fq=PchipInterpolator(tQ,Q,extrapolate=False)
    t_half=np.arange(0,t_orig[-1]+0.25,0.5)
    qh=np.empty_like(t_half); lo,hi=tQ[0],tQ[-1]
    m=(t_half>=lo)&(t_half<=hi); qh[m]=fq(t_half[m])
    qh[t_half<lo]=Q[0]; qh[t_half>hi]=Q[-1]
    # 2) 滑动中位数(去量化尖峰) -> SG(平滑)
    q_med=medfilt(qh,MED_WIN)
    q_sg=savgol_filter(q_med,SG_WIN,SG_POLY)
    q_sg=np.maximum(q_sg,0.0)                             # 物理: 流量非负
    # 3) 回插到细网格
    f2=PchipInterpolator(t_half,q_sg,extrapolate=False)
    Qout=np.empty_like(t_fine); lo2,hi2=t_half[0],t_half[-1]
    m2=(t_fine>=lo2)&(t_fine<=hi2); Qout[m2]=f2(t_fine[m2])
    Qout[t_fine<lo2]=q_sg[0]; Qout[t_fine>hi2]=q_sg[-1]
    return Qout, tQ, Q, t_half, q_sg

files=sorted(glob.glob(os.path.join(D,"*_气体.csv")))
print(f"共 {len(files)} 个炉次\n")
for f in files:
    d=np.genfromtxt(f,delimiter=",",skip_header=1,encoding="utf-8-sig")
    heat=os.path.basename(f).replace("_气体.csv","")
    t_orig=d[:,0]
    O=d[:,2]; CO2=d[:,5]; CO=d[:,8]
    T=t_orig[-1]; t_fine=np.arange(0,T+DT/2,DT)

    O_cont=pchip_series(O,t_fine)
    Qsmooth,tQ,Qraw,t_half,q_sg=flow_smooth(O,t_orig,t_fine)
    CO2_cont=pchip_series(CO2,t_fine)
    CO_cont=pchip_series(CO,t_fine)
    E_CO2=np.concatenate([[0],np.cumsum((CO2_cont[:-1]+CO2_cont[1:])/2*np.diff(t_fine))])
    E_CO =np.concatenate([[0],np.cumsum((CO_cont[:-1]+CO_cont[1:])/2*np.diff(t_fine))])

    out=np.column_stack([t_fine,O_cont,Qsmooth,CO2_cont,CO_cont,E_CO2,E_CO])
    hdr="时间s,累计耗氧量,氧枪流量,CO2流量,CO流量,CO2总排放量,CO总排放量"
    with open(os.path.join(OUT,f"{heat}_重构.csv"),"w",encoding="utf-8-sig") as _fh:
        np.savetxt(_fh,out,delimiter=",",header=hdr,comments="",fmt="%.6f")

    # 图
    fig,axes=plt.subplots(2,3,figsize=(15,7.5))
    ax=axes[0,1]
    ax.plot(tQ,Qraw,'.',ms=3,color="gray",alpha=0.6,label="分段原始流量")
    ax.plot(t_fine,Qsmooth,lw=1.3,color="#d62728",label="平滑后氧枪流量")
    ax.set_title("氧枪流量 Q(t)=dO/dt (平滑)"); ax.set_ylabel("m³/s"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    panels=[(axes[0,0],"累计耗氧量 O(t)","m³",O,O_cont),
            (axes[0,2],"CO2 浓度(流量)","m³/s",CO2,CO2_cont),
            (axes[1,0],"CO 浓度(流量)","m³/s",CO,CO_cont),
            (axes[1,1],"CO2 总排放量","m³",None,E_CO2),
            (axes[1,2],"CO 总排放量","m³",None,E_CO)]
    for ax,title,unit,raw,cont in panels:
        if raw is not None: ax.plot(t_orig,raw,".",ms=2,color="gray",alpha=0.5,label="原始(清洗后)")
        ax.plot(t_fine,cont,lw=1.2,color="#d62728",label="连续重构")
        ax.set_title(title); ax.set_ylabel(unit); ax.grid(alpha=0.3); ax.legend(fontsize=7,loc="best")
    for ax in axes.ravel(): ax.set_xlabel("时间/s")
    fig.suptitle(f"{heat} —— hold结构感知连续化重构(氧枪流量已平滑)",fontsize=12)
    fig.tight_layout(rect=[0,0,1,0.96])
    fig.savefig(os.path.join(FIG,f"{heat}.png"),dpi=110); plt.close(fig)
    print(f"[{heat}] Q平滑: min={Qsmooth.min():.2f} max={Qsmooth.max():.2f} mean={Qsmooth.mean():.2f} m³/s",flush=True)

print("\n完成, 输出:",OUT)
