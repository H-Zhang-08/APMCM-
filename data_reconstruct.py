import sys, warnings
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
import numpy as np
from scipy.signal import medfilt, savgol_filter
from pyxlsb import open_workbook

SRC = r"C:\Users\omelette\Desktop\buildingkk\附件1.炉号-6B03205.xlsb"
with open_workbook(SRC) as wb:
    with wb.get_sheet("6B03205") as sheet:
        rows = list(sheet.rows())
raw = np.array([[c.v for c in r[1:2048]] for r in rows[1:]], dtype=np.float64)
T, W = raw.shape

# 1. 清洗 (R1-R4, T_z=10)
sig_w = 1.4826*np.median(np.abs(np.diff(raw, axis=1)), axis=1)
med_w = medfilt(raw, kernel_size=(1,15)); mad_w = medfilt(np.abs(raw-med_w), kernel_size=(1,15))*1.4826
mad_w = np.maximum(mad_w, 0.5*sig_w[:,None]); z_w = np.abs(raw-med_w)/mad_w
cand = z_w>=10
isol = np.ones_like(cand, dtype=bool); isol[:,1:] &= ~cand[:,:-1]; isol[:,:-1] &= ~cand[:,1:]
bad = cand & isol
cleaned = raw.copy(); cleaned[bad] = med_w[bad]

# 2. 连续化重构: 仅波长向 S-G(7,3) —— 光谱在波长向连续
recon = savgol_filter(cleaned, window_length=7, polyorder=3, axis=1)

def nw(X): return np.median(1.4826*np.median(np.abs(np.diff(X, axis=1)), axis=1))
print("波长向噪声σ: 原始 %.0f -> 清洗 %.0f -> 重构 %.0f" % (nw(raw), nw(cleaned), nw(recon)))
print("喷发保留: ", " ".join(f"t={t}:{np.median(recon[t])/np.median(cleaned[t])*100:.0f}%" for t in [542,952,781,732,1076]))
print("谱线676-682对比保留: %.0f%%" % (100*(recon[1036,676]-recon[1036,675])/(cleaned[1036,676]-cleaned[1036,675])))

np.save(r"C:\Users\omelette\Desktop\buildingkk\附件1_光谱_重构.npy", recon)
print("已保存: 附件1_光谱_重构.npy")

# 3. 三维连续光谱图
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei"]; plt.rcParams["axes.unicode_minus"]=False
st, sw = 8, 16
ts = np.arange(0, T, st); ws = np.arange(0, W, sw)
tgrid, wgrid = np.meshgrid(ts*0.5, ws, indexing="ij")
lamgrid = 340.535 + wgrid*0.377
Z = recon[::st, ::sw]
fig = plt.figure(figsize=(13,8))
ax = fig.add_subplot(111, projection="3d")
surf = ax.plot_surface(tgrid, lamgrid, Z, cmap="inferno", linewidth=0, antialiased=True)
ax.set_xlabel("时间 (s)"); ax.set_ylabel("波长 (nm)"); ax.set_zlabel("光强 (W/cm²)")
ax.set_title("附件1 (炉号6B03205) 连续三维光谱图")
fig.colorbar(surf, ax=ax, shrink=0.55, pad=0.1, label="光强 (W/cm²)")
ax.view_init(elev=28, azim=-62)
plt.tight_layout()
png = r"C:\Users\omelette\Desktop\buildingkk\附件1_三维光谱图.png"
plt.savefig(png, dpi=110)
print("已保存3D图:", png)
