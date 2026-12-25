"""Trap case for the adaptive threshold: two clusters of posteriors (low-trust equilibrium)."""
import sys, pathlib, json
here = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(here))
import numpy as np
from dynamics import *
from posterior import power
rng = np.random.default_rng(21); r, _ = power(1.0); g = g_of(power(1.0))
def clusters(centres, weights, spread=0.05, n=4000):
    etas, ws = [], []
    for c, wgt in zip(centres, weights):
        zz = np.log(c / (1 - c)) + spread * rng.standard_normal(n)
        etas.append(1 / (1 + np.exp(-zz))); ws.append(np.full(n, wgt / n))
    return Dist(np.concatenate(etas), np.concatenate(ws))
dist = clusters([0.33, 0.98], [0.6, 0.4])
pi = float(np.sum(dist.eta * dist.w)); tG, JG = static_opt(dist, r)
lm = sorted({(round(t, 3), round(j, 4)) for t, j in local_maxima(dist, r)}, key=lambda x: -x[1])
runs = []
for P0 in (0.3, 0.5, 0.62, 0.7, 0.9):
    for rep in range(3):
        ts, P = simulate(dist, g, P0, 0.002, 100000, rng)
        tc, Pc = simulate(dist, g, P0, 0.002, 100000, rng, commit_t=tG)
        tf = float(np.mean(ts[-20000:])); q = dist.PQT(tf)
        runs.append(dict(P0=P0, rep=rep, adaptive_final_t=round(tf, 3), adaptive_J=round(float(q[2] * q[0]), 4),
                         adaptive_final_trust=round(float(P), 3), committed_final_trust=round(float(Pc), 3)))
mm = {P0: float(mean_map(dist, g, P0, 0.05, 2000)[-1]) for P0 in (0.3, 0.5, 0.62, 0.7, 0.9)}
out = dict(pi=pi, global_t=tG, J_global=JG, J_pass_all=pi * pi, local_maxima=lm[:4], mean_map_final_trust=mm, runs=runs)
json.dump(out, open(here / "results" / "dynamics_trap.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))
for x in runs: print(x)
