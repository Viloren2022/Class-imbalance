"""Расширенная серия НИР 3: обучение и сохранение вероятностей (валидация и тест)."""
import argparse, time, warnings, os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTE, SMOTENC
from imblearn.under_sampling import RandomUnderSampler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
MODELS = ["logreg", "dt", "rf", "xgb", "lgbm", "cat", "mlp"]
TREATMENTS = ["baseline", "weighting", "ros", "rus", "smote"]
NUM = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]

def load_cmapss(d):
    P = []
    for k in range(1, 5):
        x = np.loadtxt(d / "cmapss" / f"train_FD00{k}.txt"); x[:, 0] += 1000 * k; P.append(x)
    a = np.vstack(P); u, t, Z = a[:, 0], a[:, 1], a[:, 2:26]
    df = pd.DataFrame(Z); roll = df.groupby(u).rolling(10, min_periods=1).mean().to_numpy()
    rul = pd.Series(t).groupby(u).transform("max").to_numpy() - t
    keep = t % 5 == 0
    return np.c_[t, Z, roll][keep].astype(np.float32), (rul[keep] <= 10).astype(int), [], u[keep].astype(int)

def load_azure(d):
    d = d / "azure"; r = lambda f: pd.read_csv(next(p for p in (d / f"PdM_{f}.csv", d / f"PdM_{f}.csv.gz") if p.exists()), parse_dates=["datetime"])
    tel = r("telemetry").sort_values(["machineID", "datetime"]); err, mt, fl = r("errors"), r("maint"), r("failures"); mc = pd.read_csv(d / "PdM_machines.csv")
    S = ["volt", "rotate", "pressure", "vibration"]; g = tel.groupby("machineID")[S]
    X = pd.concat([g.rolling(24).mean().add_suffix("_m24"), g.rolling(24).std().add_suffix("_s24"), g.rolling(3).mean().add_suffix("_m3")], axis=1).to_numpy()
    k = (tel.datetime.dt.hour == 6).to_numpy() & ~np.isnan(X).any(1) & (tel.datetime <= tel.datetime.max() - pd.Timedelta("24h")).to_numpy()
    base = tel.loc[k, ["machineID", "datetime"]].reset_index(drop=True); X = X[k]
    H = lambda s: (s - pd.Timestamp("2000-01-01")).dt.total_seconds().to_numpy() / 3600
    bt, bm = H(base.datetime), base.machineID.to_numpy(); E = np.zeros((len(base), 5)); C = np.zeros((len(base), 4)); y = np.zeros(len(base), int)
    for m in np.unique(bm):
        i = bm == m; t = bt[i]
        for j in range(5):
            e = np.sort(H(err[(err.machineID == m) & (err.errorID == f"error{j+1}")].datetime)); E[i, j] = np.searchsorted(e, t, "right") - np.searchsorted(e, t - 24, "right")
        for j in range(4):
            c = np.sort(H(mt[(mt.machineID == m) & (mt.comp == f"comp{j+1}")].datetime)); p = np.searchsorted(c, t, "right") - 1
            C[i, j] = np.where(p >= 0, (t - c[np.maximum(p, 0)]) / 24, np.nan)
        f = np.sort(H(fl[fl.machineID == m].datetime)); y[i] = np.searchsorted(f, t + 24, "right") > np.searchsorted(f, t, "right")
    mc = mc.set_index("machineID").loc[bm]; mod = mc.model.map({f"model{j+1}": j for j in range(4)}).to_numpy()
    return np.c_[mod, mc.age.to_numpy(), X, E, C].astype(np.float32), y, [0], bm

def make_folds(X, y, groups, seed):
    if groups is None: return [te for _, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)]
    u = np.random.default_rng(seed).permutation(np.unique(groups)); return [np.where(np.isin(groups, u[k::5]))[0] for k in range(5)]

def load_groups(name, d):
    if name == "CMAPSS": return load_cmapss(d)
    if name == "Azure": return load_azure(d)
    return (*load(name, d), None)

def load(name, d):
    if name == "AI4I":
        df = pd.read_csv(d / "ai4i2020.csv")
        X = np.c_[df["Type"].map({"L": 0, "M": 1, "H": 2}), df[NUM]].astype(np.float32)
        return X, df["Machine failure"].to_numpy(int), [0]
    parts = []
    for f in ("aps_failure_training_set.csv", "aps_failure_test_set.csv"):
        with open(d / f, encoding="utf-8", errors="replace") as h:
            skip = next(i for i, s in enumerate(h) if s.lower().startswith("class,"))
        parts.append(pd.read_csv(d / f, skiprows=skip, na_values="na", low_memory=False))
    df = pd.concat(parts, ignore_index=True)
    return df.drop(columns="class").to_numpy(np.float32), (df["class"] == "pos").to_numpy(int), []

def model(name, weighted, seed, jobs):
    cw = "balanced" if weighted else None
    if name == "logreg": return LogisticRegression(C=1.0, max_iter=500, class_weight=cw)
    if name == "dt": return DecisionTreeClassifier(min_samples_leaf=20, class_weight=cw, random_state=seed)
    if name == "rf": return RandomForestClassifier(100, max_samples=0.5, class_weight=cw, random_state=seed, n_jobs=jobs)
    if name == "xgb": return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.9, colsample_bytree=0.5, tree_method="hist", random_state=seed, n_jobs=jobs)
    if name == "lgbm": return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.9, subsample_freq=1, colsample_bytree=0.5, random_state=seed, n_jobs=jobs, verbose=-1)
    if name == "cat": return CatBoostClassifier(iterations=300, learning_rate=0.1, depth=6, random_seed=seed, thread_count=jobs, verbose=0, allow_writing_files=False)
    return MLPClassifier((64, 32), batch_size=128, max_iter=30, alpha=1e-3, random_state=seed)

N_CAT = 3
def one_hot(Z, cat):
    if not cat: return Z
    return np.hstack([(Z[:, [0]] == k).astype(np.float32) for k in range(N_CAT)] + [Z[:, 1:]])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True); ap.add_argument("--repeats", type=int, nargs="+", required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("data")); ap.add_argument("--out-dir", type=Path, default=Path("results/raw"))
    ap.add_argument("--jobs", type=int, default=1); ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--null", action="store_true", help="нулевой опыт: пять моделей без коррекции с разными seed")
    a = ap.parse_args(); a.out_dir.mkdir(parents=True, exist_ok=True)
    global N_CAT
    X, y, cat, groups = load_groups(a.dataset, a.data_dir); n = len(y); N_CAT = int(X[:, 0].max()) + 1 if cat else 0
    modes = TREATMENTS if not a.null else [f"seed{j}" for j in range(5)]
    print(a.dataset, "n =", n, "отказов:", y.sum(), "признаков:", X.shape[1], "групп:", "-" if groups is None else len(np.unique(groups)), flush=True)
    for r in a.repeats:
        seed = 1000 + r
        folds = make_folds(X, y, groups, seed)
        fold_id = np.empty(n, np.int8)
        for k, ix in enumerate(folds): fold_id[ix] = k
        for m in a.models:
            f = a.out_dir / f"{a.dataset}_r{r:02d}_{m}.npz"
            if f.exists(): continue
            P = {}; T = np.zeros((len(modes), 5))
            test = np.zeros((len(modes), n), np.float32); val = np.zeros_like(test)
            for k in range(5):
                te, va = folds[k], folds[(k + 1) % 5]
                tr = np.concatenate([folds[(k + j) % 5] for j in (2, 3, 4)])
                num = slice(1, None) if cat else slice(None)
                imp = SimpleImputer(strategy="median").fit(X[tr][:, num]); sc = StandardScaler().fit(imp.transform(X[tr][:, num]))
                def prep(ix):
                    Z = X[ix].copy(); Z[:, num] = sc.transform(imp.transform(Z[:, num])); return Z
                A, V, E = prep(tr), one_hot(prep(va), cat), one_hot(prep(te), cat); ya = y[tr]
                for i, t in enumerate(modes):
                    t0 = time.perf_counter(); Z, yz = A, ya
                    if t == "ros": Z, yz = RandomOverSampler(random_state=seed).fit_resample(A, ya)
                    if t == "rus": Z, yz = RandomUnderSampler(random_state=seed).fit_resample(A, ya)
                    if t == "smote":
                        s = SMOTENC(cat, random_state=seed) if cat else SMOTE(random_state=seed)
                        Z, yz = s.fit_resample(A, ya)
                    Z = one_hot(np.asarray(Z, np.float32), cat); w = t == "weighting"; est = model(m, w, seed + (10_000 * i if a.null else 0), a.jobs)
                    sw = None
                    if w and m in ("xgb", "lgbm", "cat", "mlp"):
                        c = np.bincount(yz); sw = (len(yz) / (2 * c))[yz]
                    est.fit(Z, yz, **({"sample_weight": sw} if sw is not None else {}))
                    T[i, k] = time.perf_counter() - t0
                    val[i, va] = est.predict_proba(V)[:, 1]; test[i, te] = est.predict_proba(E)[:, 1]
            np.savez_compressed(f, test=test, val=val, fold=fold_id, fit_time=T)
            print(a.dataset, r, m, "fit s:", T.mean(1).round(1), flush=True)

if __name__ == "__main__": main()
