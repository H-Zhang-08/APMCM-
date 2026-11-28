import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from scipy.signal import medfilt
from pyxlsb import open_workbook

# ============ 1. 读取附件1光谱数据 ============
path = r"C:\Users\omelette\Desktop\buildingkk\附件1.炉号-6B03205.xlsb"
with open_workbook(path) as wb:
    with wb.get_sheet("6B03205") as sheet:
        rows = list(sheet.rows())
header = [c.v for c in rows[0]]
spec = np.array([[c.v for c in r[1:2048]] for r in rows[1:]], dtype=np.float64)
T, W = spec.shape
print(f"原始光谱: {T} 时间点 x {W} 波长")

# ============ 2. 噪声尺度估计(鲁棒) ============
sig_t = 1.4826 * np.median(np.abs(np.diff(spec, axis=0)), axis=0)  # 每波长,沿时间
sig_w = 1.4826 * np.median(np.abs(np.diff(spec, axis=1)), axis=1)  # 每时刻,沿波长

# ============ 3. 二维 Hampel 滤波 ============
KT, KW, N = 15, 15, 3   # 时间窗、波长窗、阈值乘数(3倍sigma)

med_t = medfilt(spec, kernel_size=(KT, 1))
mad_t = medfilt(np.abs(spec - med_t), kernel_size=(KT, 1)) * 1.4826
mad_t = np.maximum(mad_t, 0.5 * sig_t[None, :])          # 防 MAD=0
flag_t = np.abs(spec - med_t) > N * mad_t

med_w = medfilt(spec, kernel_size=(1, KW))
mad_w = medfilt(np.abs(spec - med_w), kernel_size=(1, KW)) * 1.4826
mad_w = np.maximum(mad_w, 0.5 * sig_w[:, None])          # 防 MAD=0
flag_w = np.abs(spec - med_w) > N * mad_w

# 孤立尖峰 = 时间方向异常 且 波长方向异常(两维都异常才判为坏点,保留真实喷发)
outlier = flag_t & flag_w
print(f"时间向异常点: {flag_t.sum()} ({flag_t.mean()*100:.2f}%)")
print(f"波长向异常点: {flag_w.sum()} ({flag_w.mean()*100:.2f}%)")
print(f"二维交集(判为坏点): {outlier.sum()} ({outlier.mean()*100:.4f}%)")

# ============ 4. 用时间向局部中位数替换坏点 ============
cleaned = spec.copy()
cleaned[outlier] = med_t[outlier]

# ============ 5. 验证:真实喷发行(952)是否被保留 ============
print(f"喷发行 952: 时间向标记 {flag_t[952].sum()} 个, 最终被判坏点 {(outlier[952]).sum()} 个(应接近0)")

# ============ 6. 保存清洗后数据 ============
out_npy = r"C:\Users\omelette\Desktop\buildingkk\附件1_光谱_cleaned.npy"
np.save(out_npy, cleaned)
print("已保存:", out_npy)

# ============ 7. 演示图 ============
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 2, figsize=(12, 6.5))

# (a) 一个真实孤立尖峰(坏点)清洗前后
t_sp, w_sp = 1455, 1194
ax[0,0].plot(spec[t_sp-3:t_sp+4, w_sp], "o-", label="raw")
ax[0,0].plot(range(3, 7), cleaned[t_sp-3:t_sp+4, w_sp], "s-", label="cleaned")
ax[0,0].axvline(3, color="r", ls="--", lw=0.8)
ax[0,0].set_title(f"孤立尖峰 @t={t_sp}, w={w_sp}")
ax[0,0].legend()

# (b) 真实喷发行整体对比
ax[0,1].plot(spec[952], lw=0.5, label="raw t=952")
ax[0,1].plot(cleaned[952], lw=0.8, alpha=0.8, label="cleaned t=952")
ax[0,1].set_title("真实喷发行 952 被保留")
ax[0,1].legend()

# (c) 坏点空间分布(散点)
ot, ow = np.where(outlier)
ax[1,0].scatter(ow, ot, s=0.5, c="r")
ax[1,0].set_title(f"判为坏点的位置 (共{outlier.sum()})")
ax[1,0].set_xlabel("wavelength idx"); ax[1,0].set_ylabel("time idx")

# (d) 某高变化波长清洗前后整段
j = int(np.argmax(np.var(spec, axis=0)))
ax[1,1].plot(spec[:, j], lw=0.5, label="raw")
ax[1,1].plot(cleaned[:, j], lw=0.8, label="cleaned")
ax[1,1].set_title(f"波长 {340.535+j*0.377:.1f} nm 全段")
ax[1,1].legend()
plt.tight_layout()
out_png = r"C:\Users\omelette\.codex\visualizations\2026\11\27\01a21b0e-8630-7980-9927-e6429e8e2a7a\hampel_demo.png"
plt.savefig(out_png, dpi=110)
print("已保存演示图:", out_png)
