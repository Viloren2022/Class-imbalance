"""Подтверждающая серия: H2 на новых наборах, процедуры выбора на всех наборах, нулевой опыт."""
import argparse, json, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score
from analyze import best_threshold, cost, boot_sums
from procedure import choose
from run_extended import load_groups, MODELS, TREATMENTS

ENS = ["rf", "xgb", "lgbm", "cat"]; COR = ["weighting", "ros", "smote", "rus"]; FN = 500.0; RAT = [5, 10, 20, 50, 100]
NEW, OLD = ["CMAPSS", "Azure"], ["AI4I", "Scania"]

def gboot(V, y, g, B, rng):
    if g is None: return boot_sums(V.astype(np.float32), y, B, rng)
    _, gi = np.unique(g, return_inverse=True); k = gi.max() + 1; Z = np.stack([np.bincount(gi, v, k) for v in V]); return rng.multinomial(k, np.full(k, 1 / k), B).astype(float) @ Z.T

def summ(x, b, **kw): return dict(**kw, R=x, lo95=np.percentile(b, 2.5), hi95=np.percentile(b, 97.5), lo_one=np.percentile(b, 5), up_one=np.percentile(b, 95))

def files(d, ds, models=MODELS):
    F = {}
    for f in sorted(Path(d).glob(f"{ds}_r*_*.npz")):
        m = re.match(rf"{ds}_r(\d+)_(\w+)$", f.stem); F.setdefault(int(m[1]), {})[m[2]] = f
    return {r: v for r, v in F.items() if set(models) <= set(v)}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", type=Path, default=Path("results")); ap.add_argument("--data-dir", type=Path, default=Path("data")); ap.add_argument("--B", type=int, default=5000); ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(); out = a.out or a.res; out.mkdir(exist_ok=True, parents=True); M, SEL, NUL, SEED = [], [], [], []; OBJ, POL, META = {}, {}, {}
    for ds in OLD + NEW:
        _, y, _, g = load_groups(ds, a.data_dir); META[ds] = (y, g); F = files(a.res / "raw", ds); nr = len(F); print(ds, "повторов", nr, flush=True); acc, pol = {}, {}
        for r, fm in F.items():
            for m in MODELS:
                z = np.load(fm[m])
                for k in range(5):
                    va, te = np.where(z["fold"] == (k + 1) % 5)[0], np.where(z["fold"] == k)[0]; rng = np.random.default_rng(99 + 1000 * r + 10 * k + MODELS.index(m))
                    ch, th = choose(z["val"][:, va], y[va], None if g is None else g[va], rng); tc = [cost(z["test"][i, te], y[te], th[i], 10, FN) for i in range(5)]
                    for n, j in {**ch, "baseline": 0}.items(): pol.setdefault((m, n), np.zeros(len(y)))[te] += tc[j] / nr
                    SEL.append(dict(dataset=ds, model=m, repeat=r, fold=k, **{f"choice_{n}": TREATMENTS[j] for n, j in ch.items()}, **{f"cost_{n}": tc[j].sum() for n, j in ch.items()}, cost_baseline=tc[0].sum()))
                    if ds in NEW:
                        for i, t in enumerate(TREATMENTS):
                            pt, pv = z["test"][i, te], z["val"][i, va]; c5 = cost(pt, y[te], .5, 10, FN); acc.setdefault((m, t, "05", 50), np.zeros(len(y)))[te] += c5 / nr
                            for q in RAT: acc.setdefault((m, t, "opt", q), np.zeros(len(y)))[te] += cost(pt, y[te], th[i] if q == 50 else best_threshold(pv, y[va], FN / q, FN), FN / q, FN) / nr
                            M.append(dict(dataset=ds, repeat=r, fold=k, model=m, treatment=t, AP=average_precision_score(y[te], pt), cost_05=c5.sum(), cost_opt=tc[i].sum(), fp_opt=(tc[i] == 10).sum(), fn_opt=(tc[i] == FN).sum(), fit_s=z["fit_time"][i, k]))
        OBJ[ds], POL[ds] = acc, pol
        for r, fm in files(a.res / "null", ds, ENS).items():
            for m in ENS:
                z = np.load(fm[m]); tot = np.zeros(5)
                for k in range(5):
                    va, te = np.where(z["fold"] == (k + 1) % 5)[0], np.where(z["fold"] == k)[0]; rng = np.random.default_rng(5 + 1000 * r + 10 * k + MODELS.index(m))
                    ch, th = choose(z["val"][:, va], y[va], None if g is None else g[va], rng); NUL.append(dict(dataset=ds, model=m, repeat=r, fold=k, **{n: int(j > 0) for n, j in ch.items()}))
                    tot += [cost(z["test"][i, te], y[te], th[i], 10, FN).sum() for i in range(5)]
                for i in range(1, 5): SEED.append(dict(dataset=ds, model=m, repeat=r, R=tot[0] / tot[i] - 1))
    M, SEL, NUL, SEED = map(pd.DataFrame, (M, SEL, NUL, SEED)); M.to_csv(out / "new_split_metrics.csv", index=False); SEL.to_csv(out / "procedure_splits.csv", index=False); NUL.to_csv(out / "null_choices.csv", index=False); SEED.to_csv(out / "null_seed_cost.csv", index=False)
    per = M.groupby(["dataset", "model", "treatment", "repeat"])[["cost_05", "cost_opt", "fp_opt", "fn_opt"]].sum().groupby(level=[0, 1, 2]).mean()
    M.groupby(["dataset", "model", "treatment"]).agg(AP_mean=("AP", "mean"), AP_sd=("AP", "std"), AP_min=("AP", "min"), AP_max=("AP", "max"), fit_s=("fit_s", "mean")).join(per).reset_index().to_csv(out / "new_summary.csv", index=False)
    Q = []
    for (ds, m), d in M.groupby(["dataset", "model"]):
        p = d.pivot_table(index=["repeat", "fold"], columns="treatment", values="AP")
        for t in COR: x = (p[t] - p.baseline).to_numpy(); J = len(x); se = np.sqrt((1 / J + 1 / 3) * x.var(ddof=1)); h = stats.t.ppf(.975, J - 1) * se; Q.append(dict(dataset=ds, model=m, treatment=t, dAP=x.mean(), lo=x.mean() - h, hi=x.mean() + h, p=2 * stats.t.sf(abs(x.mean() / se), J - 1)))
    Q = pd.DataFrame(Q); o = Q.p.sort_values().index; n = len(Q); Q.loc[o, "p_holm"] = np.minimum(1, np.maximum.accumulate(Q.p[o].to_numpy() * (n - np.arange(n)))); Q.to_csv(out / "new_delta_AP.csv", index=False)
    R, P, TH = [], [], []
    for q in RAT:
        L = {}
        for ds in NEW:
            y, g = META[ds]; ks = [(m, t, "opt", q) for m in MODELS for t in TREATMENTS] + ([(m, t, "05", 50) for m in MODELS for t in TREATMENTS] if q == 50 else []); V = np.stack([OBJ[ds][k] for k in ks]); S = gboot(V, y, g, a.B, np.random.default_rng(20261217 + q)); pt = V.sum(1)
            for m in MODELS:
                b = ks.index((m, "baseline", "opt", q))
                for t in COR: i = ks.index((m, t, "opt", q)); L[ds, m, t] = (np.log(pt[b] / pt[i]), np.log(S[:, b] / S[:, i])); R.append(summ(pt[b] / pt[i] - 1, S[:, b] / S[:, i] - 1, ratio=q, dataset=ds, model=m, treatment=t))
                if q == 50: j = ks.index((m, "baseline", "05", 50)); TH.append(summ(1 - pt[b] / pt[j], 1 - S[:, b] / S[:, j], dataset=ds, model=m))
        for t in COR:
            for nm, dss in (("новые наборы", NEW), ("CMAPSS", ["CMAPSS"]), ("Azure", ["Azure"])):
                for gn, ms in (("ансамбли", ENS), ("LR, DT, MLP", ["logreg", "dt", "mlp"]), ("бустинг", ENS[1:])):
                    e = [L[d, m, t] for d in dss for m in ms]; P.append(summ(np.exp(np.mean([x[0] for x in e])) - 1, np.exp(np.mean([x[1] for x in e], 0)) - 1, ratio=q, scope=nm, group=gn, treatment=t))
    pd.DataFrame(R).to_csv(out / "new_relative_excess.csv", index=False); P = pd.DataFrame(P); P.to_csv(out / "new_pooled_excess.csv", index=False); pd.DataFrame(TH).to_csv(out / "new_threshold_effect.csv", index=False)
    LP, CM = {}, []
    for ds in OLD + NEW:
        y, g = META[ds]; ks = [(m, n) for m in MODELS for n in ("baseline", "naive", "v1", "v2")]; V = np.stack([POL[ds][k] for k in ks]); S = gboot(V, y, g, a.B, np.random.default_rng(999)); pt = V.sum(1)
        for m in MODELS:
            for n in ("naive", "v1", "v2"): i, j = ks.index((m, n)), ks.index((m, "baseline")); LP[ds, m, n] = (np.log(pt[i] / pt[j]), np.log(S[:, i] / S[:, j]))
    for nm, dss in (("прежние", OLD), ("новые", NEW), *((d, [d]) for d in OLD + NEW)):
        for gn, ms in (("все", MODELS), ("ансамбли", ENS), ("LR, DT, MLP", ["logreg", "dt", "mlp"])):
            for n, vs in (("naive", None), ("v1", None), ("v2", None), ("v2", "naive")):
                e = [(LP[d, m, n][0] - (LP[d, m, vs][0] if vs else 0), LP[d, m, n][1] - (LP[d, m, vs][1] if vs else 0)) for d in dss for m in ms]; CM.append(summ(np.exp(np.mean([x[0] for x in e])) - 1, np.exp(np.mean([x[1] for x in e], 0)) - 1, scope=nm, group=gn, rule=n, versus=vs or "baseline"))
    pd.DataFrame(CM).to_csv(out / "procedure_cost.csv", index=False)
    RK = []
    for nm, dss in (("прежние", OLD), ("новые", NEW), *((d, [d]) for d in OLD + NEW)):
        for gn, ms in (("все", MODELS), ("ансамбли", ENS), ("LR, DT, MLP", ["logreg", "dt", "mlp"])):
            s = SEL[SEL.dataset.isin(dss) & SEL.model.isin(ms)]; w = 1 / s.groupby("dataset").model.transform("size")
            for n in ("naive", "v1", "v2"):
                x = s[f"cost_{n}"] / s.cost_baseline - 1; c = s[f"choice_{n}"] != "baseline"; av = lambda v: float((v * w).sum() / w.sum())
                RK.append(dict(scope=nm, group=gn, rule=n, chosen=av(c), harmful_of_chosen=av(c & (x > 0)) / max(av(c), 1e-9), worse10=av(x > .10), worse5=av(x > .05), n=len(s)))
    pd.DataFrame(RK).to_csv(out / "procedure_risk.csv", index=False)
    H = P[(P.ratio == 50) & (P.scope == "новые наборы") & (P.group == "ансамбли")]; print(H.round(3).to_string()); m3 = H[H.treatment != "rus"]; dec = {f"{int(d*100)}%": bool((m3.up_one < d).all()) for d in (.05, .1, .15)}; json.dump(dec, open(out / "H2_confirm_decision.json", "w"), ensure_ascii=False); print("H2 на новых наборах:", dec)
if __name__ == "__main__": main()
