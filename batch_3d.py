import os, sys, glob, warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei"]; plt.rcParams["axes.unicode_minus"]=False

SRC = r"C:\Users\omelette\Desktop\buildingkk\光谱_重构结果"
OUT = r"C:\Users\omelette\Desktop\buildingkk\三维光谱图"
os.makedirs(OUT, exist_ok=True)

files = sorted(glob.glob(os.path.join(SRC, "*_重构.npy")))
print("共", len(files), "个炉次")

for f in files:
    heat = os.path.basename(f).replace("_重构.npy","")
    X = np.load(f)
    T, W = X.shape
    st = max(1, T//200)          # 时间降采样
    sw = 16                       # 波长降采样
    ts = np.arange(0, T, st)
    ws = np.arange(0, W, sw)
    tgrid, wgrid = np.meshgrid(ts*0.5, ws, indexing="ij")
    lam = 340.535 + wgrid*0.377
    Z = X[::st, ::sw]

    fig = plt.figure(figsize=(13,8))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(tgrid, lam, Z, cmap="inferno", linewidth=0, antialiased=True)
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("波长 (nm)"); ax.set_zlabel("光强 (W/cm²)")
    ax.set_title(f"炉号 {heat} 连续三维光谱图")
    fig.colorbar(surf, ax=ax, shrink=0.55, pad=0.1, label="光强 (W/cm²)")
    ax.view_init(elev=28, azim=-62)
    plt.tight_layout()
    out_png = os.path.join(OUT, f"{heat}_三维光谱图.png")
    plt.savefig(out_png, dpi=100)
    plt.close(fig)
    print(f"[OK] {heat}  T={T}  ->  {os.path.basename(out_png)}", flush=True)

print("\n完成。输出文件夹:", OUT)
