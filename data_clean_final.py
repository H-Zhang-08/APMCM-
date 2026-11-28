import sys, warnings
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
import numpy as np
from scipy.signal import medfilt
from pyxlsb import open_workbook

SRC = r"C:\Users\omelette\Desktop\buildingkk\附件1.炉号-6B03205.xlsb"
with open_workbook(SRC) as wb:
    with wb.get_sheet("6B03205") as sheet:
        rows = list(sheet.rows())
spec = np.array([[c.v for c in r[1:2048]] for r in rows[1:]], dtype=np.float64)
T, W = spec.shape

# 波长向 Hampel
KW = 15
sig_w = 1.4826*np.median(np.abs(np.diff(spec, axis=1)), axis=1)
med_w = medfilt(spec, kernel_size=(1,KW))
mad_w = medfilt(np.abs(spec-med_w), kernel_size=(1,KW))*1.4826
mad_w = np.maximum(mad_w, 0.5*sig_w[:,None])
z_w = np.abs(spec-med_w)/mad_w
cand = z_w >= 10

# 孤立单通道: 左右相邻通道(λ±1)都不是候选
isol = np.ones_like(cand, dtype=bool)
isol[:, 1:] &= ~cand[:, :-1]      # 左边不是候选
isol[:, :-1] &= ~cand[:, 1:]      # 右边不是候选
bad = cand & isol

# 修复
cleaned = spec.copy()
cleaned[bad] = med_w[bad]

# 统计
nrun = []
for t in range(T):
    b = cand[t].astype(int)
    d = np.diff(np.concatenate(([0],b,[0])))
    st=np.where(d==1)[0]; en=np.where(d==-1)[0]
    nrun.extend((en-st).tolist())
nrun=np.array(nrun)
print(f"候选(z_w>=10): {cand.sum()}  其中连续段(>=2通道,真实窄带/谱线): {cand.sum()-bad.sum()}")
print(f"最终坏点(孤立单通道): {bad.sum()} ({bad.mean()*100:.4f}%)")
print(f"候选的波长向连续段长: 单通道={ (nrun==1).sum() } 段, 2通道以上={ (nrun>1).sum() } 段")

# 喷发行保护验证
sig_t = 1.4826*np.median(np.abs(np.diff(spec, axis=0)), axis=0)
med_t = medfilt(spec, kernel_size=(15,1)); mad_t = medfilt(np.abs(spec-med_t), kernel_size=(15,1))*1.4826
mad_t = np.maximum(mad_t, 0.5*sig_t[None,:])
flag_t = np.abs(spec-med_t) > 3*mad_t
c_t = flag_t.sum(axis=1)
flare = c_t > 200
print(f"时间向喷发行: {flare.sum()} 个, 其内最终坏点: {bad[flare].sum()} 个(应很少)")

np.save(r"C:\Users\omelette\Desktop\buildingkk\附件1_光谱_cleaned.npy", cleaned)
print("已保存: 附件1_光谱_cleaned.npy")

# 演示图
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei"]; plt.rcParams["axes.unicode_minus"]=False
fig, ax = plt.subplots(2,2, figsize=(12.5,7))
# 找两个孤立坏点示例
ot, ow = np.where(bad)
ex = [(ot[0],ow[0])]
# 再找一个与喷发无关、时间居中的
sel = np.argwhere(bad & (np.arange(T)[:,None]>100) & (np.arange(T)[:,None]<1300))
if len(sel)>1: ex.append((int(sel[1,0]),int(sel[1,1])))
for k,(t,w) in enumerate(ex[:2]):
    x=np.arange(w-3,w+4)
    ax[0,k].plot(x, spec[t,w-3:w+4], "o-", label="原始")
    y=cleaned[t,w-3:w+4]; y[3]=med_w[t,w]
    ax[0,k].plot(x, y, "s-", label="清洗后")
    ax[0,k].axvline(w, color="r", ls="--", lw=0.8)
    ax[0,k].set_title(f"孤立尖峰 @t={t}, λ={340.535+w*0.377:.1f}nm"); ax[0,k].legend()
# 保留的真实窄带(以676-682为例)前后对比
ax[1,0].plot(np.arange(670,690), spec[1036,670:690], "o-", label="原始")
ax[1,0].plot(np.arange(670,690), cleaned[1036,670:690], "s-", label="清洗后")
ax[1,0].set_title("真实窄发射线(676~682)被保留"); ax[1,0].legend()
# 坏点散点
bt,bw = np.where(bad)
ax[1,1].scatter(bw, bt, s=0.6, c="r")
ax[1,1].set_title(f"最终坏点分布 (共{bad.sum()})")
ax[1,1].set_xlabel("波长序号"); ax[1,1].set_ylabel("时间序号")
plt.tight_layout()
png = r"C:\Users\omelette\Desktop\buildingkk\Hampel清洗演示.png"
plt.savefig(png, dpi=110)
print("已保存演示图:", png)
