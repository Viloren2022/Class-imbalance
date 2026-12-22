"""Сравнение версии 3 с простыми правилами: постоянный метод, минимум на валидации, минимум с запасом.
Выполнено после анализа всех наборов (17.12.2026), имеет пояснительный статус.
Запас калибруется так же, как уровень версии 3: не более 5% ложных решений на AI4I и Scania."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from analyze import best_threshold, cost
from confirm import files, gboot, summ, ENS
from run_extended import load_groups, MODELS, TREATMENTS
OLD, NEW = ["AI4I", "Scania"], ["CMAPSS", "Azure"]; MARG = [.05, .10, .15, .20, .25, .30, .35, .40]; LEVEL = "choice_0.2"

def pick(v, d):
    """номер режима с минимальной стоимостью на валидации, если выигрыш больше доли d"""
    j = int(np.argmin(v)); return j if v[0] - v[j] > d * v[0] else 0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", type=Path, default=Path("results")); ap.add_argument("--data-dir", type=Path, default=Path("data")); ap.add_argument("--B", type=int, default=5000); a = ap.parse_args()
    L, Q, NU = {}, [], []; RU = ["версия 3", "минимум"] + [f"запас {d:.2f}" for d in MARG] + [f"всегда {t}" for t in TREATMENTS[1:]]
    for ds in OLD + NEW:
        _, y, _, g = load_groups(ds, a.data_dir)
        for mode, ms in (("null", ENS), ("raw", MODELS)):
            ix = pd.read_csv(a.res / f"v3_{mode}_{ds}.csv", keep_default_na=False).set_index(["model", "repeat", "fold"]); F = files(a.res / mode, ds, ms); V = {}
            for r, fm in F.items():
                for m in ms:
                    z = np.load(fm[m])
                    for k in range(5):
                        va, te = np.where(z["fold"] == (k + 1) % 5)[0], np.where(z["fold"] == k)[0]; th = [best_threshold(z["val"][i, va], y[va], 10, 500) for i in range(5)]
                        v = np.array([cost(z["val"][i, va], y[va], th[i], 10, 500).sum() for i in range(5)]); ch = {"версия 3": int(ix.loc[(m, r, k), LEVEL]), "минимум": int(np.argmin(v)), **{f"запас {d:.2f}": pick(v, d) for d in MARG}}
                        if mode == "null": NU.append(dict(dataset=ds, **{n: int(j > 0) for n, j in ch.items()})); continue
                        ch.update({f"всегда {t}": i for i, t in enumerate(TREATMENTS) if i}); c = [cost(z["test"][i, te], y[te], th[i], 10, 500) for i in range(5)]; V.setdefault((m, "0"), np.zeros(len(y)))[te] += c[0] / len(F)
                        for n, j in ch.items(): V.setdefault((m, n), np.zeros(len(y)))[te] += c[j] / len(F); Q.append(dict(dataset=ds, model=m, rule=n, chosen=j > 0, worse10=c[j].sum() > 1.1 * c[0].sum()))
            if mode == "raw":
                K = list(V); A = np.stack([V[q] for q in K]); S = gboot(A, y, g, a.B, np.random.default_rng(999)); p = A.sum(1)
                for m in MODELS:
                    j = K.index((m, "0"))
                    for n in RU: i = K.index((m, n)); L[ds, m, n] = (np.log(p[i] / p[j]), np.log(S[:, i] / S[:, j]))
        print(ds, flush=True)
    Q, NU = pd.DataFrame(Q), pd.DataFrame(NU); nu = NU.groupby("dataset").mean(); nu.to_csv(a.res / "rule_null.csv"); sel = min(d for d in MARG if all(nu.loc[d_, f"запас {d:.2f}"] <= .05 + 1e-12 for d_ in OLD)); print("запас по нулевому опыту:", sel); R = []
    for part, dss in (("прежние", OLD), ("новые", NEW), *((d, [d]) for d in OLD + NEW)):
        for gn, ms in (("все", MODELS), ("ансамбли", ENS), ("LR, DT, MLP", ["logreg", "dt", "mlp"])):
            q = Q[Q.dataset.isin(dss) & Q.model.isin(ms)]
            for n in RU:
                w = q[q.rule == n]; av = lambda s: float(s.groupby(w.dataset).mean().mean())
                for vs in ("без коррекции", "версия 3"):
                    e = [(L[d, m, n][0] - (L[d, m, vs][0] if vs == "версия 3" else 0), L[d, m, n][1] - (L[d, m, vs][1] if vs == "версия 3" else 0)) for d in dss for m in ms]
                    R.append(summ(np.exp(np.mean([x[0] for x in e])) - 1, np.exp(np.mean([x[1] for x in e], 0)) - 1, part=part, group=gn, rule=n, versus=vs, calibrated=n == f"запас {sel:.2f}", chosen=av(w.chosen), worse10=av(w.worse10), worse10_of_chosen=float(w.worse10[w.chosen].mean()) if w.chosen.any() else 0., null=float(nu.loc[dss, n].mean()) if n in nu else np.nan))
    R = pd.DataFrame(R); R.to_csv(a.res / "rule_compare.csv", index=False); print(R[(R.group == "все") & R.part.isin(["прежние", "новые"])].drop(columns=["lo_one", "up_one", "group"]).round(3).to_string()); print(nu.round(3).to_string())
if __name__ == "__main__": main()
