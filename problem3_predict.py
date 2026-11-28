import sys, glob, os, warnings, json, re
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
import numpy as np
from scipy.signal import savgol_filter

base = r"C:\Users\omelette\Desktop\buildingkk"
spec_dir = os.path.join(base, "光谱_重构结果")
gas_dir = os.path.join(base, "清洗结果")
spec_files = {os.path.basename(f).replace("_重构.npy",""): f for f in glob.glob(os.path.join(spec_dir,"*_重构.npy"))}
gas_files = {}
for f in glob.glob(os.path.join(gas_dir,"*.csv")):
    m = re.search(r"6[BC]\d{5}", os.path.basename(f))
    if m: gas_files[m.group(0)] = f

heats = sorted(spec_files.keys())
missing=[h for h in heats if h not in gas_files]
print("炉数:", len(heats), " 缺gas:", missing)

def load_gas(f):
    d = np.genfromtxt(f, delimiter=",", skip_header=1, encoding="utf-8-sig")
    return d[:,0], d[:,2], d[:,5], d[:,8]

Xs, yCO2, yCO = [], [], []
for h in heats:
    spec = np.load(spec_files[h])
    t, O, CO2, CO = load_gas(gas_files[h])
    T = min(spec.shape[0], len(O))
    spec=spec[:T]; O=O[:T]; CO2=CO2[:T]; CO=CO[:T]
    V = np.log1p(O)
    bands = np.array_split(spec, 64, axis=1)
    B = np.column_stack([np.log1p(b.mean(axis=1)) for b in bands])
    X = np.column_stack([V, B])
    Xs.append(X); yCO2.append(np.log1p(CO2)); yCO.append(np.log1p(CO))
print("样本总数:", sum(len(x) for x in Xs))

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def loho_ridge(Xs, ys, alpha):
    preds=[]; truths=[]
    for i in range(len(Xs)):
        tr=[j for j in range(len(Xs)) if j!=i]
        Xtr=np.vstack([Xs[j] for j in tr]); ytr=np.concatenate([ys[j] for j in tr])
        Xte=Xs[i]; yte=ys[i]
        sc=StandardScaler().fit(Xtr); Xtr=sc.transform(Xtr); Xte=sc.transform(Xte)
        m=Ridge(alpha=alpha).fit(Xtr,ytr)
        preds.append(m.predict(Xte)); truths.append(yte)
    p=np.concatenate(preds); y=np.concatenate(truths)
    return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()

r2_co = loho_ridge(Xs, yCO, 1.0)
r2_co2_lin = loho_ridge(Xs, yCO2, 1.0)
print("[CO ] 线性岭 α=1  log域 R²=%.4f" % r2_co)
print("[CO2] 线性岭 α=1  log域 R²=%.4f" % r2_co2_lin)

from sklearn.kernel_approximation import RBFSampler
def loho_rff(Xs, ys, alpha, n_comp=2000):
    preds=[]; truths=[]
    rng=np.random.default_rng(0)
    for i in range(len(Xs)):
        tr=[j for j in range(len(Xs)) if j!=i]
        Xtr=np.vstack([Xs[j] for j in tr]); ytr=np.concatenate([ys[j] for j in tr])
        Xte=Xs[i]; yte=ys[i]
        sc=StandardScaler().fit(Xtr); Xtr=sc.transform(Xtr); Xte=sc.transform(Xte)
        n=min(2000,len(Xtr)); idx=rng.choice(len(Xtr),n,replace=False); sub=Xtr[idx]
        d=np.linalg.norm(sub[:,None,:]-sub[None,:,:],axis=2); med=np.median(d[d>0]); gamma=1.0/(med*med)
        rff=RBFSampler(gamma=gamma,n_components=n_comp,random_state=0)
        m=Ridge(alpha=alpha).fit(rff.fit_transform(Xtr),ytr)
        preds.append(m.predict(rff.transform(Xte))); truths.append(yte)
    p=np.concatenate(preds); y=np.concatenate(truths)
    return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()

r2_co2_rff = loho_rff(Xs, yCO2, 0.5)
print("[CO2] RBF核岭 λ=0.5 (RFF2000) log域 R²=%.4f" % r2_co2_rff)

json.dump({"CO_linear_R2":float(r2_co),"CO2_linear_R2":float(r2_co2_lin),"CO2_kernel_R2":float(r2_co2_rff),
           "n_samples":sum(len(x) for x in Xs)}, open(os.path.join(base,"问题三_预测结果.json"),"w",encoding="utf-8"), ensure_ascii=False, indent=2)
print("已保存: 问题三_预测结果.json")
