"""Разведочная диагностика (после проверки H2): вклад ошибки выбора порога."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from analyze import best_threshold, cost
from confirm import files, ENS
from run_extended import load_groups, TREATMENTS
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", type=Path, default=Path("results")); ap.add_argument("--data-dir", type=Path, default=Path("data")); a = ap.parse_args(); Q = []
    for ds in ("AI4I", "Scania", "CMAPSS", "Azure"):
        _, y, _, _ = load_groups(ds, a.data_dir); F = files(a.res / "raw", ds)
        for m in ENS:
            T = np.zeros((2, 5)); E = 0
            for r, fm in F.items():
                z = np.load(fm[m])
                for k in range(5):
                    va, te = z["fold"] == (k + 1) % 5, z["fold"] == k
                    for i in range(5):
                        t = best_threshold(z["val"][i, va], y[va], 10, 500); o = best_threshold(z["test"][i, te], y[te], 10, 500)
                        T[0, i] += cost(z["test"][i, te], y[te], t, 10, 500).sum(); T[1, i] += cost(z["test"][i, te], y[te], o, 10, 500).sum()
            T /= len(F)
            for i, t in enumerate(TREATMENTS): Q.append(dict(dataset=ds, model=m, treatment=t, cost=T[0, i], cost_best_threshold=T[1, i]))
    d = pd.DataFrame(Q); b = d[d.treatment == "baseline"].set_index(["dataset", "model"]); d = d.join(b[["cost", "cost_best_threshold"]].add_prefix("base_"), on=["dataset", "model"])
    d["R"] = d.base_cost / d.cost - 1; d["R_best"] = d.base_cost_best_threshold / d.cost_best_threshold - 1; d.to_csv(a.res / "threshold_diagnostic.csv", index=False)
    g = d[d.treatment != "baseline"].groupby(["dataset", "treatment"]); print(pd.DataFrame(dict(R=np.exp(g.apply(lambda x: np.log1p(x.R).mean())) - 1, R_best=np.exp(g.apply(lambda x: np.log1p(x.R_best).mean())) - 1)).round(3)); x = d.copy(); x["regret"] = x.cost / x.cost_best_threshold - 1; print(x.pivot_table(index="dataset", columns="treatment", values="regret").round(2)); print(x[x.treatment == "baseline"][["dataset", "model", "cost", "cost_best_threshold"]].round(0))
if __name__ == "__main__": main()
