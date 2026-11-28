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
dt=0.5
def roll_mean(x,w): return np.convolve(x, np.ones(w)/w, mode="same")
def ccf_peak(a,b,maxlag_s):
    a=(a-a.mean())/(a.std()+1e-12); b=(b-b.mean())/(b.std()+1e-12)
    corr=np.correlate(a,b,mode="full"); lags=np.arange(-(len(b)-1),len(a))
    maxk=int(maxlag_s/dt); m=(lags>=0)&(lags<=maxk)
    return lags[m][np.argmax(corr[m])]*dt, corr[m].max()

W=480; L=360; STEP=180
wrows=[]
for f in fs:
    t,O,CO2,CO=load(f)
    Os=savgol_filter(O,21,3); Q=np.gradient(Os,dt)
    qd=Q-roll_mean(Q,W); cd=CO2-roll_mean(CO2,W)
    for i in range(0,len(t)-L,STEP):
        tau,_=ccf_peak(qd[i:i+L], cd[i:i+L], 120)
        wrows.append((np.median(Q[i:i+L]), tau))
w=np.array(wrows)
qs=w[:,0]; terc=np.quantile(qs,[1/3,2/3])
g=[w[qs<=terc[0]], w[(qs>terc[0])&(qs<=terc[1])], w[qs>terc[1]]]
gmed=[(float(np.median(x[:,0])), float(np.median(x[:,1])), int(len(x))) for x in g]
print("低/中/高流量组 (流量中位 | 时延中位 | 窗数):")
for nm,x in zip(["低","中","高"], gmed):
    print("  %s: Q=%.2f  τ=%.1fs  n=%d" % (nm, x[0], x[1], x[2]))

# 拟合 τ=τr+K/Q (最小二乘, 3点)
Qq=np.array([x[0] for x in gmed]); Tq=np.array([x[1] for x in gmed])
A=np.vstack([1/Qq, np.ones_like(Qq)]).T
K,tr=np.linalg.lstsq(A,Tq,rcond=None)[0]
pred=tr+K/Qq; r2=1-((Tq-pred)**2).sum()/((Tq-Tq.mean())**2).sum()
print("\n最小二乘拟合 τ=%.1f + %.1f/Q  (3组中位, R²=%.3f)" % (tr,K,r2))
print("注: τr为负是因高流量组时延骤降比1/Q更陡(数据半定量)")

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei"]; plt.rcParams["axes.unicode_minus"]=False
fig,ax=plt.subplots(figsize=(9,6))
ax.scatter(w[:,0],w[:,1],s=8,alpha=0.35,c="b",label="滑窗时延点")
ax.scatter(Qq,Tq,s=90,c="r",marker="D",zorder=5,label="低/中/高组中位")
qq=np.linspace(qs.min(),qs.max(),100)
ax.plot(qq, tr+K/qq, "r--", lw=2, label="τ=%.0f+%.0f/Q"%(tr,K))
for i,(q,tau) in enumerate(zip(Qq,Tq)):
    ax.annotate("%.0fs"%tau,(q,tau),textcoords="offset points",xytext=(10,5),fontsize=10)
ax.set_xlabel("氧枪流量 Q (m³/s)"); ax.set_ylabel("烟气时延 τ (s)")
ax.set_title("去趋势互相关时延 vs 氧枪流量")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
png=r"C:\Users\omelette\Desktop\buildingkk\时延-流量关系.png"
plt.savefig(png,dpi=110)
json.dump({"method":"滚动均值去趋势(480样本)+FFT互相关+180s窗90s步+按流量中位三分组",
           "groups":[{"level":n,"Q":x[0],"tau":x[1],"n":x[2]} for n,x in zip(["low","mid","high"],gmed)],
           "fit":{"tau_r":float(tr),"K":float(K),"R2_group":float(r2),"form":"tau=tau_r+K/Q"}},
          open(r"C:\Users\omelette\Desktop\buildingkk\时延函数.json","w",encoding="utf-8"), ensure_ascii=False, indent=2)
print("已保存: 时延-流量关系.png, 时延函数.json")
