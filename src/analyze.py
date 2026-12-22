"""Анализ расширенной серии: порог, стоимость, бутстрэп, процедура решения."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score
from run_extended import load, MODELS, TREATMENTS

ENS = ["rf", "xgb", "lgbm", "cat"]; COR = ["weighting", "ros", "smote", "rus"]; FN = 500.0

def best_threshold(p, y, cfp, cfn):
    """Порог, минимизирующий cfp*FP + cfn*FN; решение p >= порог."""
    o = np.argsort(-p, kind="stable"); ps, ys = p[o], y[o]
    c = np.r_[cfn * y.sum(), cfp * np.cumsum(1 - ys) + cfn * (y.sum() - np.cumsum(ys))].astype(float)
    ok = np.r_[True, ps[:-1] != ps[1:], True]; c[~ok] = np.inf
    i = int(np.argmin(c))
    if i == 0: return np.inf
    return (ps[i - 1] + ps[i]) / 2 if i < len(ps) else -np.inf

def cost(p, y, t, cfp, cfn):
    d = p >= t
    return (cfp * (d & (y == 0)) + cfn * (~d & (y == 1))).astype(np.float32)

def boot_idx(y, B, rng):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return pos, neg, rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos)), B).astype(np.float32)

def boot_sums(V, y, B, rng):
    """V: (k, n) средняя стоимость объекта; возврат (B, k) стратифицированных бутстрэп-сумм."""
    out = np.zeros((B, V.shape[0]))
    for c in (0, 1):
        Z = V[:, y == c]; n = Z.shape[1]; nz = np.where((Z != 0).any(0))[0]; Z = Z[:, nz]
        # объекты с нулевой стоимостью во всех режимах объединены в одну категорию
        pr = np.r_[np.full(len(nz), 1 / n), max(0, 1 - len(nz) / n)]
        for s in range(0, B, 250):
            W = rng.multinomial(n, pr, min(250, B - s))[:, :-1].astype(np.float32)
            out[s:s + len(W)] += W @ Z.T
    return out

def rel_saving(base, other):
    """Относительное снижение стоимости в бутстрэп-выборках. При нулевой стоимости базовой модели
    выигрыша быть не может: 0, если метод тоже безошибочен, и -inf (как -1e9), если он ошибается."""
    b = np.broadcast_to(base, other.shape); safe = np.where(b > 0, b, 1.0)
    return np.where(b > 0, 1 - other / safe, np.where(other > 0, -1e9, 0.0))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", type=Path, default=Path("results/raw"))
    ap.add_argument("--data-dir", type=Path, default=Path("data")); ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--B", type=int, default=5000); a = ap.parse_args()
    M, OBJ, Y, AP, POL, PO = [], {}, {}, [], [], {}; ratios = [5, 10, 20, 50, 100]
    for ds in ("AI4I", "Scania"):
        _, y, _ = load(ds, a.data_dir); Y[ds] = y
        reps = sorted({int(f.stem.split("_r")[1][:2]) for f in a.raw.glob(f"{ds}_r*_*.npz")})
        reps = [r for r in reps if all((a.raw / f"{ds}_r{r:02d}_{m}.npz").exists() for m in MODELS)]
        print(ds, "повторов:", len(reps)); acc = {}
        for r in reps:
            for m in MODELS:
                z = np.load(a.raw / f"{ds}_r{r:02d}_{m}.npz"); fold = z["fold"]
                for k in range(5):
                    te, va = np.where(fold == k)[0], np.where(fold == (k + 1) % 5)[0]; vc, tc, ob = {}, {}, {}
                    for i, t in enumerate(TREATMENTS):
                        pv, pt = z["val"][i, va], z["test"][i, te]
                        row = dict(dataset=ds, repeat=r, fold=k, model=m, treatment=t, AP=average_precision_score(y[te], pt), fit_s=z["fit_time"][i, k])
                        c = cost(pt, y[te], 0.5, 10, FN); row["cost_05"] = c.sum(); row["fp_05"] = (c == 10).sum(); row["fn_05"] = (c == FN).sum()
                        acc.setdefault((m, t, "05", 50), np.zeros(len(y), np.float64))[te] += c
                        for q in ratios:
                            th = best_threshold(pv, y[va], FN / q, FN); c = cost(pt, y[te], th, FN / q, FN)
                            acc.setdefault((m, t, "opt", q), np.zeros(len(y), np.float64))[te] += c
                            if q == 50:
                                row.update(thr=th, cost_opt=c.sum(), fp_opt=(c == 10).sum(), fn_opt=(c == FN).sum()); tc[t] = c.sum(); ob[t] = c
                                vc[t] = cost(pv, y[va], th, 10, FN)
                        M.append(row)
                    # процедура решения: только валидационная часть
                    rng = np.random.default_rng(10_000 + 100 * r + 10 * k + MODELS.index(m))
                    V = np.vstack([vc[t] for t in TREATMENTS]); S = boot_sums(V, y[va], 1000, rng)
                    lo = {t: np.percentile(rel_saving(S[:, 0], S[:, TREATMENTS.index(t)]), 5) for t in COR}
                    b = max(lo, key=lo.get); rule = b if lo[b] > 0 else "baseline"
                    naive = min(TREATMENTS, key=lambda t: vc[t].sum())
                    for nm, ch in (("rule", rule), ("naive", naive), ("baseline", "baseline")):
                        PO.setdefault((ds, m, nm), np.zeros(len(y)))[te] += ob[ch] / len(reps)
                    POL.append(dict(dataset=ds, repeat=r, fold=k, model=m, rule_choice=rule, naive_choice=naive, **{f"always_{t}": tc[t] for t in TREATMENTS}, rule=tc[rule], naive=tc[naive], oracle=min(tc.values())))
        OBJ[ds] = {k: v / len(reps) for k, v in acc.items()}
    M = pd.DataFrame(M); M.to_csv(a.out / "split_metrics.csv", index=False); POL = pd.DataFrame(POL); POL.to_csv(a.out / "policy_splits.csv", index=False)
    g = M.groupby(["dataset", "model", "treatment"])
    per = M.groupby(["dataset", "model", "treatment", "repeat"])[["cost_05", "cost_opt", "fp_05", "fn_05", "fp_opt", "fn_opt"]].sum()
    s = g.agg(AP_mean=("AP", "mean"), AP_sd=("AP", "std"), AP_min=("AP", "min"), AP_max=("AP", "max"), fit_s=("fit_s", "mean")).join(per.groupby(level=[0, 1, 2]).mean()).join(per.cost_opt.groupby(level=[0, 1, 2]).std().rename("cost_opt_sd_repeat"))
    s.reset_index().to_csv(a.out / "summary.csv", index=False)
    # парные разности AP с поправкой Нэдо – Бенжио (n_test/n_train = 1/3)
    for (ds, m), d in M.groupby(["dataset", "model"]):
        p = d.pivot_table(index=["repeat", "fold"], columns="treatment", values="AP")
        for t in COR:
            x = (p[t] - p["baseline"]).to_numpy(); J = len(x); se = np.sqrt((1 / J + 1 / 3) * x.var(ddof=1)); h = stats.t.ppf(.975, J - 1) * se
            AP.append(dict(dataset=ds, model=m, treatment=t, dAP=x.mean(), lo=x.mean() - h, hi=x.mean() + h, p=2 * stats.t.sf(abs(x.mean() / se), J - 1), share_neg=(x < 0).mean(), J=J))
    AP = pd.DataFrame(AP); o = AP.p.sort_values().index; n = len(AP); AP.loc[o, "p_holm"] = np.minimum(1, np.maximum.accumulate(AP.p[o].to_numpy() * (n - np.arange(n)))); AP.to_csv(a.out / "delta_AP.csv", index=False)
    # бутстрэп стоимости
    R, P, TH = [], [], []
    def summ(x, b, **kw): return dict(**kw, R=x, lo95=np.percentile(b, 2.5), hi95=np.percentile(b, 97.5), lo_one=np.percentile(b, 5), up_one=np.percentile(b, 95))
    for q in ratios:
        L = {}
        for ds in OBJ:
            keys = [(m, t) for m in MODELS for t in TREATMENTS]; V = np.vstack([OBJ[ds][(m, t, "opt", q)] for m, t in keys]).astype(np.float32)
            if q == 50: V = np.vstack([V] + [OBJ[ds][(m, t, "05", 50)].astype(np.float32) for m, t in keys])
            S = boot_sums(V, Y[ds], a.B, np.random.default_rng(20261216 + q)); pt = V.astype(np.float64).sum(1)
            for m in MODELS:
                ib = keys.index((m, "baseline"))
                for t in COR:
                    i = keys.index((m, t)); L[ds, m, t] = (np.log(pt[ib] / pt[i]), np.log(S[:, ib] / S[:, i]))
                    R.append(summ(pt[ib] / pt[i] - 1, S[:, ib] / S[:, i] - 1, ratio=q, dataset=ds, model=m, treatment=t, cost_base=pt[ib], cost_corr=pt[i]))
                if q == 50:
                    k = len(keys)
                    TH.append(summ(1 - pt[ib] / pt[k + ib], 1 - S[:, ib] / S[:, k + ib], dataset=ds, model=m, kind="порог: снижение стоимости без коррекции", treatment="baseline"))
                    for t in COR:
                        i = keys.index((m, t)); TH.append(summ(1 - pt[k + i] / pt[k + ib], 1 - S[:, k + i] / S[:, k + ib], dataset=ds, model=m, kind="коррекция при пороге 0,5", treatment=t))
        for t in COR:
            for nm, dss in (("AI4I + Scania", ["AI4I", "Scania"]), ("AI4I", ["AI4I"]), ("Scania", ["Scania"])):
                for gn, ms in (("ансамбли", ENS), ("LR, DT, MLP", ["logreg", "dt", "mlp"])):
                    e = [L[d, m, t] for d in dss for m in ms]
                    P.append(summ(np.exp(np.mean([x[0] for x in e])) - 1, np.exp(np.mean([x[1] for x in e], axis=0)) - 1, ratio=q, scope=nm, group=gn, treatment=t))
    pd.DataFrame(R).to_csv(a.out / "relative_excess.csv", index=False); P = pd.DataFrame(P); P.to_csv(a.out / "pooled_excess.csv", index=False); pd.DataFrame(TH).to_csv(a.out / "threshold_effect.csv", index=False)
    pol = [c for c in POL if c.startswith("always_")] + ["naive", "rule", "oracle"]
    rp = POL.groupby(["dataset", "model", "repeat"])[pol].sum().groupby(level=[0, 1]).mean(); rp.reset_index().to_csv(a.out / "policy_summary.csv", index=False)
    # сравнение процедуры с простыми стратегиями: тот же бутстрэп по объектам
    CMP, LP = [], {}
    for ds in OBJ:
        ks = [(m, n) for m in MODELS for n in ("rule", "naive", "baseline")]; V = np.vstack([PO[(ds, *k)] for k in ks]).astype(np.float32)
        S = boot_sums(V, Y[ds], a.B, np.random.default_rng(777)); pt = V.astype(float).sum(1)
        for m in MODELS:
            for n in ("naive", "baseline"): i, j = ks.index((m, "rule")), ks.index((m, n)); LP[ds, m, n] = (np.log(pt[i] / pt[j]), np.log(S[:, i] / S[:, j]))
    for gn, ms in (("ансамбли", ENS), ("LR, DT, MLP", ["logreg", "dt", "mlp"]), ("бустинг", ["xgb", "lgbm", "cat"]), ("все", MODELS)):
        for n in ("naive", "baseline"):
            for dn, dss in (("AI4I + Scania", list(OBJ)), ("AI4I", ["AI4I"]), ("Scania", ["Scania"])):
                e = [LP[d, m, n] for d in dss for m in ms]; CMP.append(summ(np.exp(np.mean([x[0] for x in e])) - 1, np.exp(np.mean([x[1] for x in e], axis=0)) - 1, group=gn, versus=n, scope=dn))
    pd.DataFrame(CMP).to_csv(a.out / "policy_compare.csv", index=False)
    H = P[(P.ratio == 50) & (P.scope == "AI4I + Scania") & (P.group == "ансамбли")]; print(H.round(3).to_string())
    main3 = H[H.treatment != "rus"]
    dec = {f"{int(d * 100)}%": bool((main3.up_one < d).all()) for d in (.05, .10, .15)}
    json.dump(dec, open(a.out / "H2_decision.json", "w"), ensure_ascii=False, indent=1); print("H2 по границам:", dec)

if __name__ == "__main__": main()
