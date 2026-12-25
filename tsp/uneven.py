"""Uneven trust updates (theory draft, Section VI.B).
Trust rises by a_plus*(1-P_hat) after a true alarm and falls by a_minus*P_hat after a
false one, kappa = a_minus/a_plus. Mean rest point: odds(P_hat) = odds(P)/kappa, i.e.
    b(P) = P / (P + kappa (1 - P)).
Listener answers with r(P_hat) = P_hat (probability matching on its own trust).
Objective J = T * b(P). Best threshold (Theorem 2 with r o b): t = kappa P / (P + kappa (2 - P)).
Naive adaptive rule t = P_hat/2 (takes trust at face value) rests at t = b(P(t))/2.
Corrected rule: invert b, P_corr = kappa P_hat / (1 + (kappa - 1) P_hat), then t = t_opt(P_corr).
"""
import sys, pathlib, json, csv
here = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(here))
import numpy as np
from dynamics import Dist, binormal

b = lambda P, k: P / (P + k * (1 - P))
binv = lambda Ph, k: k * Ph / (1 + (k - 1) * Ph)
t_opt = lambda P, k: k * P / (P + k * (2 - P))

def J(dist, t, k):
    P, Q, T = dist.PQT(t); return T * b(P, k)

def scan(dist, k):
    ts = np.unique(dist.eta)[::-1]
    vals = np.array([J(dist, t, k) for t in ts]); i = int(np.argmax(vals)); return ts, vals, float(ts[i]), float(vals[i])

def rest_points(dist, k, rule):
    """Rest thresholds of an adaptive rule t = rule(P_hat) with P_hat at b(P(t)): solve t = rule(b(P(t)))."""
    ts = np.linspace(0.005, 0.995, 4000)
    G = np.array([rule(b(dist.PQT(t)[0], k)) - t for t in ts])
    idx = np.where((G[:-1] > 0) & (G[1:] <= 0))[0]   # stable crossings (+ to -)
    return [float(ts[i]) for i in idx]

def simulate(dist, k, rule, n, rng, a_plus=0.004, P0=0.5):
    P = P0; ts = np.empty(n); eta = dist.sample(rng, n); y = rng.random(n) < eta
    for i in range(n):
        t = rule(P); ts[i] = t
        if eta[i] >= t:
            P += a_plus * (1 - P) if y[i] else -k * a_plus * P
    return ts, P

def physionet_dist():
    from sklearn.model_selection import StratifiedKFold
    from sklearn.isotonic import IsotonicRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    z = np.load(here.parent / "results" / "physionet2015_features.npz", allow_pickle=True)
    X, names = z["X"], [str(n) for n in z["names"]]
    lab = {r[0]: int(r[2]) for r in csv.reader(open(here.parent / "results" / "physionet2015_ALARMS.csv")) if len(r) == 3}
    y = np.array([lab[n] for n in names]); sc = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
        sc[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    eta = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(sc, y).predict(sc)
    return Dist(eta, np.ones(len(eta)))

if __name__ == "__main__":
    rng = np.random.default_rng(3); out = {}
    for name, dist in [("binormal pi=0.314 d=2.5", binormal(0.314, 2.5)), ("PhysioNet calibrated", physionet_dist())]:
        rows = []
        for k in (1, 1.5, 2, 3, 5):
            ts, vals, tbest, Jbest = scan(dist, k)
            naive = rest_points(dist, k, lambda Ph: Ph / 2)
            corr = rest_points(dist, k, lambda Ph: t_opt(binv(Ph, k), k))
            unb = rest_points(dist, 1.0, lambda Ph: Ph / 2)  # what a symmetric-trust design would aim for
            tn = naive[0] if naive else None
            Jn = J(dist, tn, k) if tn is not None else None
            Ju = J(dist, unb[0], k) if unb else None
            Pb = dist.PQT(tbest)[0]
            # stochastic check
            s_naive, Pn = simulate(dist, k, lambda Ph: Ph / 2, 80000, rng)
            s_corr, Pc = simulate(dist, k, lambda Ph: t_opt(binv(Ph, k), k), 80000, rng)
            rows.append(dict(kappa=k, best_t=round(tbest, 3), best_J=round(Jbest, 4), PPV_at_best=round(Pb, 3),
                             formula_t_at_best_PPV=round(t_opt(Pb, k), 3), trust_at_best=round(b(Pb, k), 3),
                             naive_rest_t=None if tn is None else round(tn, 3), naive_J=None if Jn is None else round(Jn, 4),
                             symmetric_design_t=round(unb[0], 3) if unb else None, symmetric_design_J=None if Ju is None else round(Ju, 4),
                             corrected_rest_t=[round(x, 3) for x in corr],
                             sim_naive_t=round(float(np.median(s_naive[-16000:])), 3), sim_naive_trust=round(float(Pn), 3),
                             sim_corrected_t=round(float(np.median(s_corr[-16000:])), 3), sim_corrected_trust=round(float(Pc), 3),
                             loss_naive_pct=None if Jn is None else round(100 * (1 - Jn / Jbest), 1),
                             loss_symmetric_pct=None if Ju is None else round(100 * (1 - Ju / Jbest), 1)))
        out[name] = rows
    json.dump(out, open(here / "results" / "uneven_trust.json", "w"), indent=1)
    for k_, v in out.items():
        print(k_)
        for r in v: print(r)
