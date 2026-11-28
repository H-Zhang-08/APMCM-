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

# ---------------- 参数 ----------------
K          = 10      # Hampel 窗口(点)
NSIG       = 3       # 阈值乘数: 3 x 1.4826 x MAD
FLOOR_FRAC = 0.02    # 噪声下限 = 2% x 全局MAD, 防止平稳段 MAD≈0 误报量化噪声
FIT_DEG    = 1       # 替换用相邻干净点拟合的阶数(1=线性, 2=二次)
NEIGHBORS  = 3       # 替换时取最近的干净邻点数

# ---------------- 读取 CO2 / CO 列 ----------------
with open_workbook(SRC) as wb:
    with wb.get_sheet("6B03205") as sheet:
        rows = list(sheet.rows())
co2_raw = np.array([r[2049].v for r in rows[1:]], dtype=float)
co_raw  = np.array([r[2050].v for r in rows[1:]], dtype=float)
t = np.arange(len(co2_raw)) * 0.5   # 秒

def window_slice(n, i, K):
    """返回包含点 i 的 K 点窗口的 [lo, hi] 闭区间, 中心偏左4/右5."""
    r_left  = K - 1 - K // 2   # 4
    r_right = K // 2           # 5
    lo, hi = i - r_left, i + r_right
    lo, hi = max(0, lo), min(n - 1, hi)
    if hi - lo + 1 < K:        # 边界截断则向另一侧补足
        if lo == 0:
            hi = min(n - 1, lo + K - 1)
        else:
            lo = max(0, hi - K + 1)
    return lo, hi

def hampel_detect(x, K, nsig, floor_frac):
    n = len(x)
    global_mad = float(np.median(np.abs(x - np.median(x))))
    floor = floor_frac * global_mad
    flags = np.zeros(n, bool)
    meds = np.zeros(n); mads = np.zeros(n)
    for i in range(n):
        lo, hi = window_slice(n, i, K)
        w = x[lo:hi + 1]
        m = float(np.median(w))
        mad = float(np.median(np.abs(w - m)))
        meds[i], mads[i] = m, mad
        mad_eff = max(mad, floor)
        flags[i] = abs(x[i] - m) > nsig * 1.4826 * mad_eff
    return flags, meds, mads, global_mad

def replace_outliers(x, flags, K_neigh=NEIGHBORS, deg=FIT_DEG):
    clean_idx = np.where(~flags)[0]
    out = x.copy()
    for i in np.where(flags)[0]:
        if clean_idx.size == 0:
            continue
        order = np.argsort(np.abs(clean_idx - i))[:K_neigh]
        idxs = np.sort(clean_idx[order])
        if idxs.size >= 2:
            p = np.polyfit(idxs.astype(float), x[idxs], deg)
            out[i] = np.polyval(p, i)
        elif idxs.size == 1:
            out[i] = x[idxs[0]]
    return out

# ---------------- 第一轮: 标异常 ; 第二轮: 拟合替换 ----------------
report = {}
for name, x in [("CO2", co2_raw), ("CO", co_raw)]:
    flags, meds, mads, gm = hampel_detect(x, K, NSIG, FLOOR_FRAC)
    clean = replace_outliers(x, flags)
    idx = np.where(flags)[0]
    report[name] = {
        "global_mad": round(gm, 4),
        "n_outlier": int(flags.sum()),
        "frac": round(flags.mean() * 100, 4),
        "idx": [int(i) for i in idx],
        "raw": [round(float(x[i]), 4) for i in idx],
        "clean": [round(float(clean[i]), 4) for i in idx],
    }
    print(f"[{name}] 全局MAD={gm:.4f}  噪声下限={FLOOR_FRAC*gm:.4f}")
    print(f"[{name}] 第一轮标红异常点: {flags.sum()} 个 ({flags.mean()*100:.4f}%)")
    for i in idx:
        print(f"        t={i*0.5:.1f}s idx={i}: raw={x[i]:.4f} -> clean={clean[i]:.4f}")

# ---------------- 绘图: 第一轮标红 + 第二轮清洗后 ----------------
fig, axes = plt.subplots(2, 2, figsize=(14, 7))
for row, (name, x) in enumerate([("CO2", co2_raw), ("CO", co_raw)]):
    flags = np.array(report[name]["idx"]).astype(int)
    clean = replace_outliers(x, (lambda f: np.isin(np.arange(len(x)), f))(flags))
    # 左: 标红
    ax = axes[row, 0]
    ax.plot(t, x, lw=0.7, color="#1f77b4", label="原始")
    if flags.size:
        ax.scatter(t[flags], x[flags], c="red", s=28, zorder=5, label=f"异常({flags.size})")
    ax.set_title(f"{name} —— 第一轮: 异常值标红")
    ax.set_xlabel("时间 / s"); ax.set_ylabel(f"{name} 浓度 (m³/s)")
    ax.legend(loc="best"); ax.grid(alpha=0.3)
    # 右: 清洗后对比
    ax = axes[row, 1]
    ax.plot(t, x, lw=0.5, color="gray", alpha=0.7, label="原始")
    ax.plot(t, clean, lw=0.9, color="#d62728", label="清洗后")
    ax.set_title(f"{name} —— 第二轮: 相邻3点拟合替换")
    ax.set_xlabel("时间 / s"); ax.set_ylabel(f"{name} 浓度 (m³/s)")
    ax.legend(loc="best"); ax.grid(alpha=0.3)
plt.suptitle("CO₂ / CO Hampel 两轮清洗 (窗口=10, 阈值=3×1.4826×MAD, 噪声下限=2%×全局MAD)",
             fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.97])

out_png = os.path.join(BASE, "CO_CO2_Hampel清洗.png")
plt.savefig(out_png, dpi=120)
print("已保存图:", out_png)

# ---------------- 保存清洗后数据与报告 ----------------
co2_clean = replace_outliers(co2_raw, np.isin(np.arange(len(co2_raw)), report["CO2"]["idx"]))
co_clean  = replace_outliers(co_raw,  np.isin(np.arange(len(co_raw)),  report["CO"]["idx"]))
out_csv = os.path.join(BASE, "附件1_CO_CO2_cleaned.csv")
with open(out_csv, "w", encoding="utf-8-sig") as f:
    f.write("时间s,CO2_原始,CO2_清洗,CO2_异常,CO_原始,CO_清洗,CO_异常\n")
    for i in range(len(t)):
        f.write(f"{t[i]:.1f},{co2_raw[i]:.4f},{co2_clean[i]:.4f},{int(np.isin(i, report['CO2']['idx']))},"
                f"{co_raw[i]:.4f},{co_clean[i]:.4f},{int(np.isin(i, report['CO']['idx']))}\n")
print("已保存清洗数据:", out_csv)

out_json = os.path.join(BASE, "CO_CO2_Hampel报告.json")
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("已保存报告:", out_json)
