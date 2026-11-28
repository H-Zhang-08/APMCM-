import sys, glob, os, warnings, json, re
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.kernel_approximation import RBFSampler

base = r"C:\Users\omelette\Desktop\buildingkk"
spec_dir=os.path.join(base,"光谱_重构结果"); gas_dir=os.path.join(base,"清洗结果")
spec_files={os.path.basename(f).replace("_重构.npy",""):f for f in glob.glob(os.path.join(spec_dir,"*_重构.npy"))}
gas_files={}
for f in glob.glob(os.path.join(gas_dir,"*.csv")):
    m=re.search(r"6[BC]\d{5}", os.path.basename(f))
    if m: gas_files[m.group(0)]=f
heats=sorted(spec_files.keys())
def load_gas(f):
    d=np.genfromtxt(f,delimiter=",",skip_header=1,encoding="utf-8-sig"); return d[:,0],d[:,2],d[:,5],d[:,8]

F_oxy=[]; F_spec=[]; F_full=[]; yCO=[]; yCO2=[]; yCO_orig=[]; yCO2_orig=[]
for h in heats:
    spec=np.load(spec_files[h]); t,O,CO2,CO=load_gas(gas_files[h]); T=min(spec.shape[0],len(O))
    spec=spec[:T]; O=O[:T]; CO2=CO2[:T]; CO=CO[:T]
    V=np.log1p(O).reshape(-1,1)
    B=np.column_stack([np.log1p(b.mean(axis=1)) for b in np.array_split(spec,64,axis=1)])
    F_oxy.append(V); F_spec.append(B); F_full.append(np.column_stack([V,B]))
    yCO.append(np.log1p(CO)); yCO2.append(np.log1p(CO2)); yCO_orig.append(CO); yCO2_orig.append(CO2)

class Wrap:
    def __init__(self, f, m): self.f=f; self.m=m
    def predict(self, X): return self.m.predict(self.f.transform(X))

def loho(Xs, ys, ys_orig, factory):
    preds=[]; truths=[]; op_=[]; ot_=[]; folds=[]
    for i in range(len(Xs)):
        tr=[j for j in range(len(Xs)) if j!=i]
        Xtr=np.vstack([Xs[j] for j in tr]); ytr=np.concatenate([ys[j] for j in tr])
        Xte=Xs[i]; yte=ys[i]
        sc=StandardScaler().fit(Xtr); Xtr=sc.transform(Xtr); Xte=sc.transform(Xte)
        m=factory(Xtr,ytr); p=m.predict(Xte)
        preds.append(p); truths.append(yte); op_.append(np.expm1(p)); ot_.append(ys_orig[i])
        folds.append(1-((yte-p)**2).sum()/((yte-yte.mean())**2).sum())
    p=np.concatenate(preds); y=np.concatenate(truths); op=np.concatenate(op_); ot=np.concatenate(ot_)
    return 1-((y-p)**2).sum()/((y-y.mean())**2).sum(), np.mean(folds), np.abs(op-ot).mean(), folds

def ridge(alpha): return lambda X,y: Ridge(alpha=alpha).fit(X,y)
def gbdt(): return lambda X,y: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, min_samples_leaf=20, random_state=0).fit(X,y)
def kernel(alpha,n_comp=2000):
    def f(X,y):
        rng=np.random.default_rng(0); n=min(2000,len(X)); idx=rng.choice(len(X),n,replace=False); sub=X[idx]
        d=np.linalg.norm(sub[:,None,:]-sub[None,:,:],axis=2); med=np.median(d[d>0]); gamma=1/(med*med)
        rff=RBFSampler(gamma=gamma,n_components=n_comp,random_state=0)
        return Wrap(rff, Ridge(alpha=alpha).fit(rff.fit_transform(X),y))
    return f

rows=[]
def run(tag,Xs,ys,ys_orig,factory):
    po,fm,mae,folds=loho(Xs,ys,ys_orig,factory); rows.append((tag,po,fm,mae))
    print("  %-26s pooled=%.4f  炉均=%.4f  MAE=%.3f" % (tag,po,fm,mae))

print("===== CO  =====")
run("线性岭 供氧+光谱", F_full,yCO,yCO_orig,ridge(1.0))
run("线性岭 仅供氧",   F_oxy,yCO,yCO_orig,ridge(1.0))
run("线性岭 仅光谱",   F_spec,yCO,yCO_orig,ridge(1.0))
run("提升树 供氧+光谱", F_full,yCO,yCO_orig,gbdt())
print("===== CO2 =====")
run("线性岭 供氧+光谱", F_full,yCO2,yCO2_orig,ridge(1.0))
run("线性岭 仅供氧",   F_oxy,yCO2,yCO2_orig,ridge(1.0))
run("线性岭 仅光谱",   F_spec,yCO2,yCO2_orig,ridge(1.0))
run("核岭 供氧+光谱",   F_full,yCO2,yCO2_orig,kernel(0.5))
run("提升树 供氧+光谱", F_full,yCO2,yCO2_orig,gbdt())

json.dump([{"tag":r[0],"pooled_R2":r[1],"fold_mean_R2":r[2],"MAE":r[3]} for r in rows],
          open(os.path.join(base,"问题三_对比实验.json"),"w",encoding="utf-8"), ensure_ascii=False, indent=2)
print("已保存: 问题三_对比实验.json")
