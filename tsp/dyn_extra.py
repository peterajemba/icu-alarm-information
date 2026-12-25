import sys, pathlib, json
here = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(here))
import numpy as np
from dynamics import *
from posterior import power, logistic
rng = np.random.default_rng(5); r, _ = power(1.0); g = g_of(power(1.0)); res = {}
# D diagnostics at block level
exec(open(here / "check_dynamics.py").read().split("# D. PhysioNet")[1].split("\n", 1)[1].split("tD, JD")[0])
lv = np.unique(eta)[::-1]
Jb = [distD.PQT(t)[2] * distD.PQT(t)[0] for t in lv]
loc = [i for i in range(len(lv)) if (i == 0 or Jb[i] > Jb[i-1]) and (i == len(lv)-1 or Jb[i] >= Jb[i+1])]
res["D_blocks"] = dict(levels=[round(float(x), 3) for x in lv], J=[round(float(x), 4) for x in Jb],
                       local_max_levels=[round(float(lv[i]), 3) for i in loc])
# B trap: two clusters with a gap
def clusters(centres, weights, spread=0.08, n=4000):
    etas, ws = [], []
    for c, wgt in zip(centres, weights):
        zz = np.log(c / (1 - c)) + spread * rng.standard_normal(n)
        etas.append(1 / (1 + np.exp(-zz))); ws.append(np.full(n, wgt / n))
    return Dist(np.concatenate(etas), np.concatenate(ws))
distB = clusters([0.30, 0.95], [0.6, 0.4])
lm = [x for x in local_maxima(distB, r)]
tB, JB = static_opt(distB, r)
B = []
for P0 in (0.1, 0.4, 0.55, 0.65, 0.9):
    ts, P = simulate(distB, g, P0, 0.01, 60000, rng)
    tc, Pc = simulate(distB, g, P0, 0.01, 60000, rng, commit_t=tB)
    tf = float(np.mean(ts[-12000:])); Pq = distB.PQT(tf)
    B.append(dict(P0=P0, adaptive_final_t=tf, adaptive_final_trust=float(P), adaptive_J=float(Pq[2] * Pq[0]), committed_final_trust=float(Pc)))
# group local maxima by value
lmv = sorted({round(j, 4) for _, j in lm}, reverse=True)
res["B_trap"] = dict(pi=float(np.sum(distB.eta * distB.w)), global_t=tB, J_global=JB, distinct_local_max_J=lmv[:5], runs=B)
# C oscillation: search logistic parameters with slope m < -1
distC = binormal(0.314, 2.5); found = []
for a_ in (10, 15, 20, 30):
    for b_ in (0.3, 0.4, 0.5, 0.6):
        rl = logistic(a_, b_); gl = g_of(rl)
        Ps = np.linspace(0.32, 0.999, 3000); F = np.array([distC.PQT(gl(p))[0] - p for p in Ps])
        idx = np.where(np.diff(np.sign(F)) != 0)[0]
        if len(idx) != 1: continue
        Ps_ = float(Ps[idx[0]]); h = 2e-3
        m = (distC.PQT(gl(Ps_ + h))[0] - distC.PQT(gl(Ps_ - h))[0]) / (2 * h)
        found.append(dict(a=a_, b=b_, P_star=Ps_, m=float(m), a_crit=float(2 / (1 - m))))
res["C_search"] = found
best = min(found, key=lambda d: d["a_crit"])
rl = logistic(best["a"], best["b"]); gl = g_of(rl)
for step in (0.2, 0.5, 0.8, 1.0):
    tr = mean_map(distC, gl, 0.6, step, 600)[-60:]
    ts, P = simulate(distC, gl, 0.6, step, 40000, rng)
    trust_path = []
    res[f"C_logistic_a{best['a']}_b{best['b']}_step{step}"] = dict(mean_map_swing=float(tr.max() - tr.min()),
        mean_map_tail=[round(float(x), 3) for x in tr[-6:]], stoch_threshold_sd_last=float(np.std(ts[-10000:])))
json.dump(res, open(here / "results" / "dynamics_extra.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "D_blocks"}, indent=1)); print(res["D_blocks"]["local_max_levels"]); print(list(zip(res["D_blocks"]["levels"], res["D_blocks"]["J"])))
