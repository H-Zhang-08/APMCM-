import os, sys, json, glob, csv, warnings
warnings.filterwarnings("ignore")
import numpy as np

BASE = r"C:\Users\omelette\Desktop\buildingkk"
SPEC_DIR = os.path.join(BASE, "光谱_重构结果")
GAS_DIR  = os.path.join(BASE, "清洗结果")
OUT_DIR  = os.path.join(BASE, "ML数据")
os.makedirs(OUT_DIR, exist_ok=True)

# 炉号 -> (光谱npy, 气体csv)
heat_map = {}
for sp in glob.glob(os.path.join(SPEC_DIR, "*_重构.npy")):
    heat = os.path.basename(sp).replace("_重构.npy","")
    heat_map[heat] = {"spec": sp}

gas_files = glob.glob(os.path.join(GAS_DIR, "*_气体.csv"))
for g in gas_files:
    for heat in heat_map:
        if heat in os.path.basename(g):
            heat_map[heat]["gas"] = g

missing = [h for h,m in heat_map.items() if "gas" not in m]
print("炉次总数:", len(heat_map), " 缺气体文件的:", missing)

WAVELENGTH = 340.535 + np.arange(2047)*0.377
np.save(os.path.join(OUT_DIR, "wavelength.npy"), WAVELENGTH)

manifest = []
for heat in sorted(heat_map):
    spec = np.load(heat_map[heat]["spec"])                     # (T, 2047)
    # 读气体CSV(utf-8-sig去BOM)
    with open(heat_map[heat]["gas"], encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    header = rows[0]
    data = np.array(rows[1:], dtype=float)
    time = data[:,0]
    col = {h:i for i,h in enumerate(header)}
    cum_o2 = data[:, col["累积耗氧量_清洗"]]
    co2    = data[:, col["CO2_清洗"]]
    co     = data[:, col["CO_清洗"]]
    T = spec.shape[0]
    assert T == len(time) == len(co2) == len(co), f"{heat} 行数不匹配: spec={T} gas={len(time)}"

    np.savez(os.path.join(OUT_DIR, f"{heat}.npz"),
             spectrum=spec, co2=co2, co=co, cum_o2=cum_o2, time=time)
    manifest.append({"heat": heat, "T": T,
                     "co2_range": [float(np.min(co2)), float(np.max(co2))],
                     "co_range": [float(np.min(co)), float(np.max(co))],
                     "cum_o2_max": float(np.max(cum_o2))})
    print(f"[OK] {heat}: T={T}, CO2范围[{np.min(co2):.2f},{np.max(co2):.2f}], CO范围[{np.min(co):.2f},{np.max(co):.2f}]", flush=True)

json.dump({"wavelength_nm": [340.535, 1027.963], "n_wavelengths": 2047,
           "time_step_s": 0.5, "spectrum_source": "光谱_重构结果(S-G 7,3)",
           "gas_source": "清洗结果/..._气体.csv(清洗后)", "alignment": "尚未对齐(τ=0占位)",
           "heats": manifest},
          open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n完成。输出目录:", OUT_DIR)
print("文件:", sorted(os.listdir(OUT_DIR)))
