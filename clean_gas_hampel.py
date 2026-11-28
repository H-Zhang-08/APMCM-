# -*- coding: utf-8 -*-
"""
转炉炼钢气体数据清洗 —— 两轮 Hampel 滤波
适用列: 累积耗氧量(O2相关) / CO2浓度 / CO浓度
第一轮: Hampel 识别异常点(标红)
第二轮: 用异常点最近的干净邻点做多项式拟合, 替换异常值
"""
import sys, os, json
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
from pyxlsb import open_workbook

BASE = r"C:\Users\omelette\Desktop\buildingkk"
SRC  = os.path.join(BASE, "附件1.炉号-6B03205.xlsb")

# ================= 可调参数 =================
K          = 10      # 1) 窗口大小(点数, 10点=5秒, 左4+中心+右5)
NSIG       = 3       # 2) 阈值乘数(即"3倍MAD")
FLOOR_FRAC = 0.02    # 3) 噪声下限比例: MAD下限 = 2% x 该序列全局MAD(防平稳段MAD≈0误报)
NEIGHBORS  = 3       # 4) 替换时取最近的干净邻点数
FIT_DEG    = 1       # 5) 替换拟合阶数(1=线性最小二乘, 2=二次)
# 固定常数: 1.4826 (MAD -> 高斯标准差换算系数)
# ===========================================

COLUMNS = {2048: "累积耗氧量", 2049: "CO2", 2050: "CO"}

def window_slice(n, i, K):
    """返回包含点 i 的 K 点窗口闭区间 [lo, hi] (中心偏左4/右5, 边界向另一侧补足)."""
    lo, hi = i - (K - 1 - K // 2), i + K // 2
    lo, hi = max(0, lo), min(n - 1, hi)
    if hi - lo + 1 < K:
        if lo == 0:
            hi = min(n - 1, lo + K - 1)
        else:
            lo = max(0, hi - K + 1)
    return lo, hi

def hampel_detect(x, K, nsig, floor_frac):
    """第一轮: Hampel 异常识别, 返回 (flags, 中位数序列, MAD序列, 全局MAD)."""
    n = len(x)
    global_mad = float(np.median(np.abs(x - np.median(x))))
    floor = floor_frac * global_mad
    flags = np.zeros(n, bool); meds = np.zeros(n); mads = np.zeros(n)
    for i in range(n):
        lo, hi = window_slice(n, i, K)
        w = x[lo:hi + 1]
        m = float(np.median(w))
        mad = float(np.median(np.abs(w - m)))
        meds[i], mads[i] = m, mad
        mad_eff = max(mad, floor)                       # 噪声下限, 防 MAD≈0
        flags[i] = abs(x[i] - m) > nsig * 1.4826 * mad_eff
    return flags, meds, mads, global_mad

def replace_outliers(x, flags, K_neigh=NEIGHBORS, deg=FIT_DEG):
    """第二轮: 用最近 K_neigh 个干净点做 deg 阶最小二乘拟合, 替换异常点."""
    clean_idx = np.where(~flags)[0]
    out = x.copy()
    for i in np.where(flags)[0]:
        if clean_idx.size == 0:
            continue
        idxs = np.sort(clean_idx[np.argsort(np.abs(clean_idx - i))[:K_neigh]])
        if idxs.size >= 2:
            p = np.polyfit(idxs.astype(float), x[idxs], deg)
            out[i] = np.polyval(p, i)
        elif idxs.size == 1:
            out[i] = x[idxs[0]]
    return out

# ================= 读取 =================
with open_workbook(SRC) as wb:
    with wb.get_sheet("6B03205") as sheet:
        rows = list(sheet.rows())
t = np.arange(len(rows) - 1) * 0.5
series = {name: np.array([r[c].v for r in rows[1:]], dtype=float) for c, name in COLUMNS.items()}

# ================= 两轮清洗 =================
report = {}
for name, x in series.items():
    flags, meds, mads, gm = hampel_detect(x, K, NSIG, FLOOR_FRAC)
    clean = replace_outliers(x, flags)
    idx = np.where(flags)[0]
    report[name] = dict(global_mad=round(gm, 4), n_outlier=int(flags.sum()),
                        idx=[int(i) for i in idx],
                        raw=[round(float(x[i]), 4) for i in idx],
                        clean=[round(float(clean[i]), 4) for i in idx])
    print(f"[{name}] 全局MAD={gm:.4f}  噪声下限={FLOOR_FRAC*gm:.4f}  "
          f"第一轮标红={flags.sum()}个, 第二轮替换={flags.sum()}个")
    for i in idx:
        print(f"    t={i*0.5:.1f}s idx={i}: {x[i]:.4f} -> {clean[i]:.4f}")

# ================= 绘图 =================
fig, axes = plt.subplots(3, 2, figsize=(14, 10))
for row, (name, x) in enumerate(series.items()):
    flags = np.isin(np.arange(len(x)), report[name]["idx"])
    clean = replace_outliers(x, flags)
    ax = axes[row, 0]
    ax.plot(t, x, lw=0.7, color="#1f77b4", label="原始")
    if flags.any():
        ax.scatter(t[flags], x[flags], c="red", s=30, zorder=5, label=f"异常({flags.sum()})")
    ax.set_title(f"{name} —— 第一轮：异常值标红")
    ax.set_ylabel(f"{name} (m³/s)"); ax.grid(alpha=0.3)
    ax.legend(loc="best")
    ax = axes[row, 1]
    ax.plot(t, x, lw=0.5, color="gray", alpha=0.7, label="原始")
    ax.plot(t, clean, lw=0.9, color="#d62728", label="清洗后")
    ax.set_title(f"{name} —— 第二轮：相邻{NEIGHBORS}点拟合替换")
    ax.set_ylabel(f"{name} (m³/s)"); ax.grid(alpha=0.3)
    ax.legend(loc="best")
axes[-1, 0].set_xlabel("时间 / s"); axes[-1, 1].set_xlabel("时间 / s")
plt.suptitle("气体数据 Hampel 两轮清洗（窗口=10，阈值=3×1.4826×MAD，噪声下限=2%×全局MAD）", fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.97])
out_png = os.path.join(BASE, "气体_Hampel清洗.png")
plt.savefig(out_png, dpi=120)
print("已保存图:", out_png)

# ================= 保存 CSV + JSON =================
out_csv = os.path.join(BASE, "附件1_气体_cleaned.csv")
names = list(series.keys())
with open(out_csv, "w", encoding="utf-8-sig") as f:
    f.write("时间s")
    for nm in names:
        f.write(f",{nm}_原始,{nm}_清洗,{nm}_异常")
    f.write("\n")
    for i in range(len(t)):
        f.write(f"{t[i]:.1f}")
        for nm in names:
            x = series[nm]; cl = replace_outliers(x, np.isin(np.arange(len(x)), report[nm]["idx"]))
            f.write(f",{x[i]:.4f},{cl[i]:.4f},{int(np.isin(i, report[nm]['idx']))}")
        f.write("\n")
print("已保存清洗数据:", out_csv)
out_json = os.path.join(BASE, "气体_Hampel报告.json")
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("已保存报告:", out_json)
