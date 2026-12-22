"""H1 на расширенной серии: G, D, S для семи моделей, бутстрэп по объектам."""
import argparse, ctypes, subprocess, tempfile
from pathlib import Path
import numpy as np, pandas as pd
from run_extended import load, MODELS, TREATMENTS

C = r"""
#include <stdint.h>
// взвешенная AP: ord - индексы объектов по убыванию оценки, last - конец группы равных оценок
double wap(const int32_t*o,const uint8_t*last,const uint8_t*y,const int32_t*w,long n){
 double P=0,tp=0,fp=0,prev=0,a=0; for(long i=0;i<n;i++) if(y[o[i]])P+=w[o[i]];
 if(P==0) return 0;
 for(long i=0;i<n;i++){int32_t j=o[i]; if(y[j])tp+=w[j]; else fp+=w[j]; if(last[i]&&tp>prev){a+=(tp-prev)/P*tp/(tp+fp);prev=tp;}}
 return a;}
"""
def lib():
    d = Path(tempfile.mkdtemp()); (d / "w.c").write_text(C); subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(d / "w.so"), str(d / "w.c")], check=True)
    L = ctypes.CDLL(str(d / "w.so")); L.wap.restype = ctypes.c_double
    L.wap.argtypes = [np.ctypeslib.ndpointer(np.int32), np.ctypeslib.ndpointer(np.uint8), np.ctypeslib.ndpointer(np.uint8), np.ctypeslib.ndpointer(np.int32), ctypes.c_long]; return L

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", type=Path, default=Path("results/raw")); ap.add_argument("--data-dir", type=Path, default=Path("data")); ap.add_argument("--out", type=Path, default=Path("results")); ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args(); L = lib(); A = {}
    for ds in ("AI4I", "Scania"):
        _, y, _ = load(ds, a.data_dir); yy = y.astype(np.uint8); n = len(y); rng = np.random.default_rng(20261217); pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        W = np.zeros((a.B + 1, n), np.int32); W[0] = 1
        for b in range(1, a.B + 1):
            for ix in (pos, neg): W[b, ix] = np.bincount(rng.integers(0, len(ix), len(ix)), minlength=len(ix))
        reps = sorted({int(f.stem.split("_r")[1][:2]) for f in a.raw.glob(f"{ds}_r*_*.npz")}); R = np.zeros((a.B + 1, len(MODELS), len(TREATMENTS)))
        for mi, m in enumerate(MODELS):
            for r in reps:
                z = np.load(a.raw / f"{ds}_r{r:02d}_{m}.npz"); T = z["test"]; F = z["fold"]
                for k in range(5):
                    te = np.where(F == k)[0]
                    for ti in range(len(TREATMENTS)):
                        s = T[ti, te]; q = np.argsort(-s, kind="stable"); o = te[q].astype(np.int32); ss = s[q]; last = np.r_[ss[1:] != ss[:-1], True].astype(np.uint8)
                        for b in range(a.B + 1): R[b, mi, ti] += L.wap(o, last, yy, W[b], len(o))
            print(ds, m, flush=True)
        A[ds] = R / (5 * len(reps))
    G = {d: (v - v[:, :, :1]) / (1 - v[:, :, :1]) for d, v in A.items()}
    sc = {"G": G, "ΔAP": {d: v - v[:, :, :1] for d, v in A.items()}, "ΔAP/AP0": {d: v / v[:, :, :1] - 1 for d, v in A.items()}}
    rows, con = [], []
    for s, v in sc.items():
        D = np.abs(v["AI4I"] - v["Scania"]); S = D.mean(1); ti = {t: i for i, t in enumerate(TREATMENTS)}
        for mi, m in enumerate(MODELS):
            for t in TREATMENTS[1:]: rows.append(dict(scale=s, model=m, treatment=t, AI4I=v["AI4I"][0, mi, ti[t]], Scania=v["Scania"][0, mi, ti[t]], D=D[0, mi, ti[t]]))
        for t in TREATMENTS[1:]: con.append(dict(scale=s, kind="S", treatment=t, value=S[0, ti[t]], lo=np.percentile(S[1:, ti[t]], 2.5), hi=np.percentile(S[1:, ti[t]], 97.5)))
        for t in ("ros", "smote"):
            d = S[:, ti["weighting"]] - S[:, ti[t]]; con.append(dict(scale=s, kind="S(W)-S", treatment=t, value=d[0], lo=np.percentile(d[1:], 2.5), hi=np.percentile(d[1:], 97.5)))
        for nm, ms in (("ансамбли", ["rf", "xgb", "lgbm", "cat"]), ("LR, RF, XGBoost (состав первого этапа)", ["logreg", "rf", "xgb"]), ("без дерева", [m for m in MODELS if m != "dt"]), ("без MLP", [m for m in MODELS if m != "mlp"]), ("без дерева и MLP", ["logreg", "rf", "xgb", "lgbm", "cat"])):
            Sg = D[:, [MODELS.index(m) for m in ms]].mean(1)
            for t in TREATMENTS[1:]: con.append(dict(scale=s, kind=f"S: {nm}", treatment=t, value=Sg[0, ti[t]], lo=np.percentile(Sg[1:, ti[t]], 2.5), hi=np.percentile(Sg[1:, ti[t]], 97.5)))
            for t in ("ros", "smote"):
                d = Sg[:, ti["weighting"]] - Sg[:, ti[t]]; con.append(dict(scale=s, kind=f"S(W)-S: {nm}", treatment=t, value=d[0], lo=np.percentile(d[1:], 2.5), hi=np.percentile(d[1:], 97.5)))
    pd.DataFrame(rows).to_csv(a.out / "H1_effects.csv", index=False); C_ = pd.DataFrame(con); C_.to_csv(a.out / "H1_stability.csv", index=False); print(C_.round(3).to_string())
if __name__ == "__main__": main()
