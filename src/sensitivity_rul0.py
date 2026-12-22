"""C-MAPSS: оценки R для ансамблей без строк, снятых в последнем цикле двигателя (остаточный ресурс 0)."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from analyze import best_threshold, cost
from confirm import files, ENS
from run_extended import load_groups, TREATMENTS
ap = argparse.ArgumentParser(); ap.add_argument("--res", type=Path, default=Path("results")); ap.add_argument("--data-dir", type=Path, default=Path("data")); a = ap.parse_args()
_, y, _, g = load_groups("CMAPSS", a.data_dir); u, t = np.vstack([np.loadtxt(a.data_dir / "cmapss" / f"train_FD00{k}.txt", usecols=(0, 1)) + [1000 * k, 0] for k in range(1, 5)]).T
rul = (pd.Series(t).groupby(u).transform("max") - t).to_numpy()[t % 5 == 0]; Q = []
for nm, ok in (("все строки", rul >= 0), ("без последнего цикла", rul > 0)):
    C = {}
    for r, fm in files(a.res / "raw", "CMAPSS").items():
        for m in ENS:
            z = np.load(fm[m])
            for k in range(5):
                va, te = (z["fold"] == (k + 1) % 5) & ok, (z["fold"] == k) & ok
                for i, tr in enumerate(TREATMENTS): C[m, tr] = C.get((m, tr), 0) + cost(z["test"][i, te], y[te], best_threshold(z["val"][i, va], y[va], 10, 500), 10, 500).sum()
    for tr in TREATMENTS[1:]: Q.append(dict(variant=nm, n=int(ok.sum()), positive=int(y[ok].sum()), treatment=tr, R=np.exp(np.mean([np.log(C[m, "baseline"] / C[m, tr]) for m in ENS])) - 1))
q = pd.DataFrame(Q); q.to_csv(a.res / "sensitivity_rul0.csv", index=False); print(q.round(5).to_string())
