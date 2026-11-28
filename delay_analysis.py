import sys, glob, os, warnings, json
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
import numpy as np
from scipy.signal import savgol_filter

base = r"C:\Users\omelette\Desktop\buildingkk\清洗结果"
fs = sorted(glob.glob(os.path.join(base, "*.csv")))
def load(f):
    d = np.genfromtxt(f, delimiter=",", skip_header=1, encoding="utf-8-sig")
    return d[:,0], d[:,2], d[:,5], d[:,8]

def ccf_lag(x,y,maxlag,dt=0.5):
    x=x-x.mean(); y=y-y.mean()
    sx=np.sqrt((x*x).sum()); sy=np.sqrt((y*y).sum())
    if sx<1e-9 or sy<1e-9: return 0.0,0.0
    x/=sx; y/=sy
    best=(0,-1)
    for k in range(-maxlag,maxlag+1):
        if k>=0: c=(x[:len(x)-k]*y[k:]).sum() if k>0 else (x*y).sum()
        else: kk=-k; c=(x[kk:]*y[:len(y)-kk]).sum()
        if c>best[1]: best=(k,c)
    return best[0]*dt, best[1]

rows=[]; heat_delay=[]
for f in fs:
    t,O,CO2,CO = load(f)
    Os=savgol_filter(O,9,3); Q=savgol_filter(np.gradient(Os,0.5),9,3)
    CO2s=savgol_filter(CO2,9,3)
    x=Q-np.polyval(np.polyfit(t,Q,1),t); y=CO2s-np.polyval(np.polyfit(t,CO2s,1),t)
    tau_h,cc_h=ccf_lag(x,y,60)
    heat_delay.append({"heat":os.path.basename(f).split("_")[0], "delay_s":tau_h, "corr":cc_h, "Q_mean":Q.mean()})
    L=240; step=40
    for i in range(0,len(t)-L,step):
        q=Q[i:i+L]; r=CO2s[i:i+L]; tl=np.arange(L)*0.5
        xw=q-np.polyval(np.polyfit(tl,q,1),tl); yw=r-np.polyval(np.polyfit(tl,r,1),tl)
        tau,cc=ccf_lag(xw,yw,60)
        rows.append((q.mean(),tau,cc))
rows=np.array(rows)
sel=rows[rows[:,2]>0.2]

# 分箱(4箱)中位数
qbins=np.quantile(sel[:,0],[0,0.25,0.5,0.75,1.0])
bin_pts=[]
for j in range(4):
    m=(sel[:,0]>=qbins[j])&(sel[:,0]<=qbins[j+1]) if j==3 else (sel[:,0]>=qbins[j])&(sel[:,0]<qbins[j+1])
    sub=sel[m]
    if len(sub):
        bin_pts.append((sub[:,0].mean(), np.median(sub[:,2]), len(sub)))
bin_pts=np.array(bin_pts)
print("=== 滑窗 CCF (Q vs CO2), corr>0.2: %d 点 ===" % len(sel))
print("分箱中位数 (Q中心 | τ中位 | 点数):")
for q,tau,n in bin_pts:
    print("  Q=%.2f  τ=%.1fs  n=%d" % (q,tau,n))

# 用分箱中位数拟合 τ = a + b/Q 和 τ = a + bQ
q=bin_pts[:,0]; tau=bin_pts[:,1]; w=bin_pts[:,2]
A=np.vstack([1/q, np.ones_like(q)]).T
b,a=np.linalg.lstsq(A, tau, rcond=None)[0]
pred=a+b/q; r2=1-((tau-pred)**2).sum()/((tau-tau.mean())**2).sum()
print("\n[分箱中位数] 反比例拟合  τ = %.2f + %.2f/Q   R²=%.2f" % (a,b,r2))
A2=np.vstack([q, np.ones_like(q)]).T
b2,a2=np.linalg.lstsq(A2, tau, rcond=None)[0]
pred2=a2+b2*q; r22=1-((tau-pred2)**2).sum()/((tau-tau.mean())**2).sum()
print("[分箱中位数] 线性拟合    τ = %.2f + %.2f*Q   R²=%.2f" % (a2,b2,r22))

print("\n=== 整炉 CCF 时延 (Q vs CO2) ===")
for h in heat_delay:
    print("  %-10s  τ=%.1fs  corr=%.3f  Q_mean=%.2f" % (h["heat"], h["delay_s"], h["corr"], h["Q_mean"]))

# 出图
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei"]; plt.rcParams["axes.unicode_minus"]=False
fig,ax=plt.subplots(figsize=(9,6))
ax.scatter(sel[:,0], sel[:,1], s=8, alpha=0.4, label="滑窗CCF点(corr>0.2)")
ax.scatter(bin_pts[:,0], bin_pts[:,1], s=60, c="r", marker="D", label="分箱中位数")
qq=np.linspace(q.min(), q.max(), 50)
ax.plot(qq, a+b/qq, "r--", lw=2, label="拟合 τ=%.2f+%.2f/Q"%(a,b))
ax.set_xlabel("氧枪流量 Q (m³/s)"); ax.set_ylabel("烟气时延 τ (s)")
ax.set_title("烟气时延随氧枪流量的变化 (10炉汇总)")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
png=r"C:\Users\omelette\Desktop\buildingkk\时延-流量关系.png"
plt.savefig(png, dpi=110)
print("\n已保存图:", png)

report={"function_inverse":f"tau = {a:.2f} + {b:.2f}/Q",
        "function_linear":f"tau = {a2:.2f} + {b2:.2f}*Q",
        "R2_inverse":r2, "R2_linear":r22,
        "bins":[[float(x[0]),float(x[1]),int(x[2])] for x in bin_pts],
        "heat_delay":heat_delay}
json.dump(report, open(r"C:\Users\omelette\Desktop\buildingkk\时延分析报告.json","w",encoding="utf-8"), ensure_ascii=False, indent=2)
print("已保存报告: 时延分析报告.json")
