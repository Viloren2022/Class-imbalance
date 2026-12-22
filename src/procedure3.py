"""Версия 3: порог подбирается заново в каждой бутстрэп-выборке, стоимость считается на второй, независимой."""
import ctypes, subprocess, tempfile
from pathlib import Path
import numpy as np
from analyze import rel_saving
C = r"""
#include <stdint.h>
// o - индексы по убыванию оценки, last - конец группы равных оценок, w - веса выборки для порога, v - для стоимости
static double one(const int32_t*o,const uint8_t*last,const uint8_t*y,const int32_t*w,const int32_t*v,long n,double cfp,double cfn){
 double P=0,Q=0; for(long j=0;j<n;j++) if(y[j]){P+=w[j];Q+=v[j];}
 double c=cfn*P,best=c,e=cfn*Q,be=e;
 for(long i=0;i<n;i++){int32_t j=o[i]; if(y[j]){c-=cfn*w[j];e-=cfn*v[j];} else {c+=cfp*w[j];e+=cfp*v[j];} if(last[i]&&c<best){best=c;be=e;}}
 return be;}
void run(const int32_t*o,const uint8_t*last,const uint8_t*y,const int32_t*W,const int32_t*V,long n,long B,long K,double cfp,double cfn,double*out){
 for(long b=0;b<B;b++) for(long k=0;k<K;k++) out[b*K+k]=one(o+k*n,last+k*n,y,W+b*n,V+b*n,n,cfp,cfn);}
"""
_d = Path(tempfile.mkdtemp()); (_d / "p.c").write_text(C); subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(_d / "p.so"), str(_d / "p.c")], check=True)
_L = ctypes.CDLL(str(_d / "p.so")); _a = lambda t: np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS")
_L.run.argtypes = [_a(np.int32), _a(np.uint8), _a(np.uint8), _a(np.int32), _a(np.int32), ctypes.c_long, ctypes.c_long, ctypes.c_long, ctypes.c_double, ctypes.c_double, _a(np.float64)]; _L.run.restype = None

def weights(y, g, B, rng):
    W = np.zeros((B, len(y)), np.int32)
    if g is None:
        for c in (0, 1): i = np.where(y == c)[0]; W[:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), B)
    else: u, gi = np.unique(g, return_inverse=True); W[:] = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), B)[:, gi]
    return W

def lower_bounds(P, y, g, rng, B=1000, alpha=0.05):
    n = P.shape[1]; O = np.stack([np.argsort(-p, kind="stable") for p in P]).astype(np.int32); L = np.stack([np.r_[p[o][1:] != p[o][:-1], True] for p, o in zip(P, O)]).astype(np.uint8)
    out = np.zeros((B, len(P))); _L.run(O, L, y.astype(np.uint8), weights(y, g, B, rng), weights(y, g, B, rng), n, B, len(P), 10., 500., out)
    return np.percentile(rel_saving(out[:, :1], out[:, 1:]), 100 * alpha / (len(P) - 1), axis=0)

def choose3(P, y, g, rng, B=1000, alpha=0.05):
    lo = lower_bounds(np.ascontiguousarray(P), y, g, rng, B, alpha); j = int(lo.argmax()); return j + 1 if lo[j] > 0 else 0
