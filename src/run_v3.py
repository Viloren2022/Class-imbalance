"""Версия 3 процедуры на реальных режимах и в нулевом опыте: сетка уровней, выбор и стоимость на тесте."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from analyze import best_threshold, cost, rel_saving
from confirm import files, ENS
from procedure3 import lower_bounds, weights, _L
from run_extended import load_groups, MODELS
GRID = [.05, .10, .20, .30, .40, .50]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset"); ap.add_argument("--mode", choices=["raw", "null"]); ap.add_argument("--res", type=Path, default=Path("results")); ap.add_argument("--data-dir", type=Path, default=Path("data")); a = ap.parse_args()
    _, y, _, g = load_groups(a.dataset, a.data_dir); ms = ENS if a.mode == "null" else MODELS; Q = []
    for r, fm in files(a.res / a.mode, a.dataset, ms).items():
        for m in ms:
            z = np.load(fm[m])
            for k in range(5):
                va, te = z["fold"] == (k + 1) % 5, z["fold"] == k; rng = np.random.default_rng(31 + 1000 * r + 10 * k + MODELS.index(m)); P = np.ascontiguousarray(z["val"][:, va]); yv = y[va]; gv = None if g is None else g[va]
                n = P.shape[1]; O = np.stack([np.argsort(-p, kind="stable") for p in P]).astype(np.int32); L = np.stack([np.r_[p[o][1:] != p[o][:-1], True] for p, o in zip(P, O)]).astype(np.uint8); out = np.zeros((1000, 5))
                _L.run(O, L, yv.astype(np.uint8), weights(yv, gv, 1000, rng), weights(yv, gv, 1000, rng), n, 1000, 5, 10., 500., out); D = rel_saving(out[:, :1], out[:, 1:])
                c = [cost(z["test"][i, te], y[te], best_threshold(P[i], yv, 10, 500), 10, 500).sum() for i in range(5)]; row = dict(dataset=a.dataset, mode=a.mode, model=m, repeat=r, fold=k, cost_0=c[0])
                for al in GRID: lo = np.percentile(D, 100 * al / 4, axis=0); j = int(lo.argmax()); j = j + 1 if lo[j] > 0 else 0; row[f"choice_{al}"] = j; row[f"cost_{al}"] = c[j]
                Q.append(row)
    pd.DataFrame(Q).to_csv(a.res / f"v3_{a.mode}_{a.dataset}.csv", index=False); print(a.dataset, a.mode, len(Q), flush=True)
if __name__ == "__main__": main()
