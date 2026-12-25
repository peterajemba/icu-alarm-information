import sys, pathlib, json
here = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(here))
import numpy as np
from dynamics import *
rng = np.random.default_rng(11); out = {}

# A. unimodal case: adaptive rule reaches the optimum from any starting trust
dist = binormal(0.314, 2.5); r, eps = power(1.0); g = g_of(power(1.0))
tstar, Jstar = static_opt(dist, r)
A = []
for P0 in (0.05, 0.5, 0.99):
    for a in (0.02, "harmonic"):
        for cens in (None, r):
            ts, P = simulate(dist, g, P0, a, 60000, rng, censor_r=cens)
            A.append(dict(P0=P0, step=str(a), censored=cens is not None, final_t=float(np.mean(ts[-12000:])), t_star=tstar))
out["A_unimodal_binormal"] = dict(t_star=tstar, local_maxima=len(local_maxima(dist, r)), runs=A)

# B. trap: posterior mass in three clusters gives J two local maxima
def clusters(centres, weights, spread=0.15, n=3000):
    etas, ws = [], []
    for c, wgt in zip(centres, weights):
        z = np.log(c / (1 - c)) + spread * rng.standard_normal(n)
        etas.append(1 / (1 + np.exp(-z))); ws.append(np.full(n, wgt / n))
    return Dist(np.concatenate(etas), np.concatenate(ws))
distB = clusters([0.12, 0.45, 0.93], [0.70, 0.18, 0.12])
lm = local_maxima(distB, r); tB, JB = static_opt(distB, r)
B = []
for P0 in (0.1, 0.3, 0.6, 0.9):
    ts, P = simulate(distB, g, P0, 0.01, 60000, rng)
    tc, Pc = simulate(distB, g, P0, 0.01, 60000, rng, commit_t=tB)
    B.append(dict(P0=P0, adaptive_final_t=float(np.mean(ts[-12000:])), adaptive_final_trust=float(P),
                  committed_t=tB, committed_final_trust=float(Pc)))
Jat = lambda t: distB.PQT(t)[2] * r(distB.PQT(t)[0])
out["B_trap"] = dict(local_maxima=[dict(t=a_, J=b_) for a_, b_ in lm if b_ > 0.5 * JB], global_t=tB, runs=B,
                     J_low=float(Jat(min(x['adaptive_final_t'] for x in B))), J_global=JB,
                     pi=float(np.sum(distB.eta * distB.w)))

# C. oscillation: saturating logistic response makes g decrease
rl = logistic(8, 0.5); gl = g_of(rl); distC = binormal(0.314, 2.5)
Ps = np.linspace(0.3, 0.999, 2000); F = np.array([distC.PQT(gl(p))[0] - p for p in Ps])
roots = Ps[np.where(np.diff(np.sign(F)) != 0)[0]]
Pstar = float(roots[0]); h = 1e-3
m = (distC.PQT(gl(Pstar + h))[0] - distC.PQT(gl(Pstar - h))[0]) / (2 * h)  # d P(g(P)) / dP at the fixed point
a_crit = 2 / (1 - m) if m < 1 else None
C = dict(fixed_point_trust=Pstar, slope_m=float(m), a_crit=a_crit, g_at=[dict(P=p, t=float(gl(p))) for p in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)])
for a in (0.3, 0.8, 1.0):
    tr = mean_map(distC, gl, 0.6, a, 400)
    tail = tr[-50:]; C[f"mean_map_a={a}"] = dict(min=float(tail.min()), max=float(tail.max()), swing=float(tail.max() - tail.min()))
out["C_oscillation_logistic"] = C
# power-law control: no oscillation even at a = 1
trp = mean_map(dist, g, 0.6, 1.0, 400)[-50:]
out["C_control_power_a=1"] = dict(swing=float(trp.max() - trp.min()))

# D. PhysioNet: pooled out-of-fold calibrated posteriors of the 750 records
import csv
from sklearn.model_selection import StratifiedKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import HistGradientBoostingClassifier
z = np.load(here.parent / "results" / "physionet2015_features.npz", allow_pickle=True)
X, names = z["X"], [str(n) for n in z["names"]]
lab = {row[0]: int(row[2]) for row in csv.reader(open(here.parent / "results" / "physionet2015_ALARMS.csv")) if len(row) == 3}
y = np.array([lab[n] for n in names]); sc = np.zeros(len(y))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
    m_ = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
    sc[te] = m_.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
eta = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(sc, y).predict(sc)
distD = Dist(eta, np.ones(len(eta)))
tD, JD = static_opt(distD, r); Dr = []
for P0 in (0.1, 0.5, 0.95):
    ts, P = simulate(distD, g, P0, 0.01, 60000, rng)
    Dr.append(dict(P0=P0, final_t=float(np.median(ts[-12000:])), final_trust=float(P)))
out["D_physionet"] = dict(t_star_block=tD, P_at_t_star=float(distD.PQT(tD)[0]), local_maxima=len(local_maxima(distD, r)), runs=Dr,
                          note="final_t is a step value of the calibrated posterior; adaptive t = P_hat/2 lands just above it")
json.dump(out, open(here / "results" / "dynamics_checks.json", "w"), indent=1)
print(json.dumps(out, indent=1))
