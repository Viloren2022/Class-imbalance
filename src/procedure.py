"""Процедуры выбора режима обучения: версии 1 и 2, минимум на валидации."""
import numpy as np
from analyze import best_threshold, cost, rel_saving
from run_extended import TREATMENTS
FN = 500.0

def boot(V, g, B, rng, y):
    """V: (k, n) стоимости объектов. g: None - бутстрэп по классам, иначе по группам."""
    if g is not None:
        u, gi = np.unique(g, return_inverse=True); Z = np.stack([np.bincount(gi, v, len(u)) for v in V]); return rng.multinomial(len(u), np.full(len(u), 1 / len(u)), B).astype(float) @ Z.T
    S = np.zeros((B, len(V)))
    for c in (0, 1):
        Z = V[:, y == c]; n = Z.shape[1]; nz = (Z != 0).any(0); Z = Z[:, nz]; m = nz.sum()
        if m: S += rng.multinomial(n, np.r_[np.full(m, 1 / n), max(0, 1 - m / n)], B)[:, :-1].astype(np.float32) @ Z.T
    return S

def choose(P, y, g, rng, B=1000, alpha=0.05):
    """P: (режимы, n) оценки на валидации, первый режим - без коррекции.
    Возвращает номер режима для трех правил и пороги."""
    k = len(P); th = [best_threshold(p, y, 10, FN) for p in P]; V = np.stack([cost(p, y, t, 10, FN) for p, t in zip(P, th)]).astype(float)
    naive = int(V.sum(1).argmin())
    def rule(V, q):
        S = boot(V, g, B, rng, y); lo = np.percentile(rel_saving(S[:, :1], S[:, 1:]), 100 * q, axis=0); j = int(lo.argmax()); return j + 1 if lo[j] > 0 else 0
    v1 = rule(V, alpha)
    # версия 2: порог каждой части валидации подбирается по остальным четырем, уровень делится на число методов
    if g is None:
        f = np.empty(len(y), int)
        for c in (0, 1): i = np.where(y == c)[0]; f[rng.permutation(i)] = np.arange(len(i)) % 5
    else: u = rng.permutation(np.unique(g)); f = np.searchsorted(np.sort(u), g); f = np.argsort(np.argsort(u))[f] % 5
    X = np.zeros_like(V)
    for i, p in enumerate(P):
        for h in range(5): a = f != h; X[i, ~a] = cost(p[~a], y[~a], best_threshold(p[a], y[a], 10, FN), 10, FN)
    v2 = rule(X, alpha / (k - 1)); cv = int(X.sum(1).argmin())
    return dict(naive=naive, v1=v1, v2=v2, cv=cv), th
