"""Сводка версии 3: уровень по нулевому опыту, стоимость с интервалами, риск."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from analyze import best_threshold, cost
from confirm import files, gboot, summ, ENS
from run_extended import load_groups, MODELS
GRID = [.05, .10, .20, .30, .40, .50]; OLD, NEW = ["AI4I", "Scania"], ["CMAPSS", "Azure"]
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", type=Path, default=Path("results")); ap.add_argument("--data-dir", type=Path, default=Path("data")); a = ap.parse_args()
    raw = pd.concat([pd.read_csv(a.res / f"v3_raw_{d}.csv") for d in OLD + NEW]); nul = pd.concat([pd.read_csv(a.res / f"v3_null_{d}.csv") for d in OLD + NEW]); N = {(d, al): (nul[nul.dataset == d][f"choice_{al}"] > 0).mean() for d in OLD + NEW for al in GRID}
    level = max(al for al in GRID if all(N[d, al] <= .05 for d in OLD)); print("уровень:", level); L = {}; sp = pd.read_csv(a.res / "procedure_splits.csv").set_index(["dataset", "model", "repeat", "fold"])
    from run_extended import TREATMENTS
    for ds in OLD + NEW:
        _, y, _, g = load_groups(ds, a.data_dir); F = files(a.res / "raw", ds); ix = raw[raw.dataset == ds].set_index(["model", "repeat", "fold"]); V = {}
        for r, fm in F.items():
            for m in MODELS:
                z = np.load(fm[m])
                for k in range(5):
                    va, te = np.where(z["fold"] == (k + 1) % 5)[0], np.where(z["fold"] == k)[0]; c = [cost(z["test"][i, te], y[te], best_threshold(z["val"][i, va], y[va], 10, 500), 10, 500) for i in range(5)]
                    for al in GRID: V.setdefault((m, al), np.zeros(len(y)))[te] += c[int(ix.loc[(m, r, k), f"choice_{al}"])] / len(F)
                    V.setdefault((m, 0), np.zeros(len(y)))[te] += c[0] / len(F); V.setdefault((m, "naive"), np.zeros(len(y)))[te] += c[TREATMENTS.index(sp.loc[(ds, m, r, k), "choice_naive"])] / len(F)
        K = list(V); A = np.stack([V[q] for q in K]); S = gboot(A, y, g, 5000, np.random.default_rng(999)); p = A.sum(1)
        for m in MODELS:
            for al in GRID + ["naive"]: i, j = K.index((m, al)), K.index((m, 0)); L[ds, m, al] = (np.log(p[i] / p[j]), np.log(S[:, i] / S[:, j]))
    Q = []
    for part, dss in (("прежние", OLD), ("новые", NEW), *((d, [d]) for d in OLD + NEW)):
        for gn, ms in (("все", MODELS), ("ансамбли", ENS), ("LR, DT, MLP", ["logreg", "dt", "mlp"])):
            for al in GRID:
                for vs in ("baseline", "naive"):
                    e = [(L[d, m, al][0] - (L[d, m, "naive"][0] if vs == "naive" else 0), L[d, m, al][1] - (L[d, m, "naive"][1] if vs == "naive" else 0)) for d in dss for m in ms]
                    x = raw[raw.dataset.isin(dss) & raw.model.isin(ms)]; av = lambda f: np.mean([f(x[x.dataset == d]) for d in dss])
                    Q.append(summ(np.exp(np.mean([q[0] for q in e])) - 1, np.exp(np.mean([q[1] for q in e], 0)) - 1, part=part, group=gn, alpha=al, versus=vs, selected=al == level, null=np.mean([N[d, al] for d in dss]), chosen=av(lambda q: (q[f"choice_{al}"] > 0).mean()), worse10=av(lambda q: (q[f"cost_{al}"] / q.cost_0 > 1.1).mean())))
    q = pd.DataFrame(Q); q.to_csv(a.res / "v3_summary.csv", index=False); print(q[q.selected].round(3).to_string())
if __name__ == "__main__": main()
