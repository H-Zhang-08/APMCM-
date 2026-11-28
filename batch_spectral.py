import os, sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.signal import medfilt, savgol_filter
from pyxlsb import open_workbook

DATA = r"C:\Users\omelette\Desktop\buildingkk\Data\Data"
OUT_CLEAN = r"C:\Users\omelette\Desktop\buildingkk\光谱_清洗结果"
OUT_RECON = r"C:\Users\omelette\Desktop\buildingkk\光谱_重构结果"
os.makedirs(OUT_CLEAN, exist_ok=True)
os.makedirs(OUT_RECON, exist_ok=True)

files = sorted([f for f in os.listdir(DATA) if f.lower().endswith(".xlsb")])
report = []

for fname in files:
    path = os.path.join(DATA, fname)
    try:
        with open_workbook(path) as wb:
            sheet_name = wb.sheets[0]
            with wb.get_sheet(sheet_name) as sheet:
                rows = list(sheet.rows())
        spec = np.array([[c.v for c in r[1:2048]] for r in rows[1:]], dtype=np.float64)
        T, W = spec.shape

        # 清洗 R1-R4 (波长向 Hampel, 窗口15, z>=10, 孤立单通道)
        sig_w = 1.4826*np.median(np.abs(np.diff(spec, axis=1)), axis=1)
        med_w = medfilt(spec, kernel_size=(1,15))
        mad_w = medfilt(np.abs(spec-med_w), kernel_size=(1,15))*1.4826
        mad_w = np.maximum(mad_w, 0.5*sig_w[:,None])
        z_w = np.abs(spec-med_w)/mad_w
        cand = z_w >= 10
        isol = np.ones_like(cand, dtype=bool)
        isol[:,1:] &= ~cand[:,:-1]
        isol[:,:-1] &= ~cand[:,1:]
        bad = cand & isol
        cleaned = spec.copy(); cleaned[bad] = med_w[bad]

        # 重构 S-G(7,3) 波长向
        recon = savgol_filter(cleaned, 7, 3, axis=1)

        np.save(os.path.join(OUT_CLEAN, f"{sheet_name}_cleaned.npy"), cleaned)
        np.save(os.path.join(OUT_RECON, f"{sheet_name}_重构.npy"), recon)

        n_raw = float(np.median(1.4826*np.median(np.abs(np.diff(spec,axis=1)),axis=1)))
        n_rec = float(np.median(1.4826*np.median(np.abs(np.diff(recon,axis=1)),axis=1)))
        report.append({"attachment": fname, "heat": sheet_name, "rows": T,
                       "bad_points": int(bad.sum()), "bad_frac": float(bad.mean()),
                       "noise_raw": n_raw, "noise_recon": n_rec})
        print(f"[OK] {fname}  T={T}  bad={bad.sum()}  噪声σ {n_raw:.0f}->{n_rec:.0f}", flush=True)
    except Exception as e:
        report.append({"attachment": fname, "error": str(e)})
        print(f"[ERR] {fname}: {e}", flush=True)

report_path = r"C:\Users\omelette\Desktop\buildingkk\光谱清洗重构报告.json"
with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("\n完成。报告已保存:", report_path)
print("清洗文件夹:", OUT_CLEAN)
print("重构文件夹:", OUT_RECON)
