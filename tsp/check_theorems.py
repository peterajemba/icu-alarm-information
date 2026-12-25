"""Numerical checks for the theory draft.
1. Theorem 1: among ALL rules (here: every subset of types x thresholds on a
   discrete mixture), the best rule for score, info (T >= pi Q side) and
   resp is a single posterior threshold. Checked by comparing the best
   single-threshold value with the best per-type-threshold value found by
   coordinate search on random multi-type mixtures.
2. Theorem 2: at the optimum the posterior at the threshold matches the closed
   forms, for power, logistic and saturating response curves.
3. Implied elasticity of the information optimum on binormal mixtures.
"""
import sys, pathlib, json, itertools
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from scipy.stats import norm
from posterior import *

rng = np.random.default_rng(7)
out = {}

def binormal_posterior(pi, d, n=200000):
    """Posterior values for a binormal score at prior pi, as a weighted sample on a fine grid."""
    x = np.linspace(-8, 8 + d, n)
    f1, f0 = norm.pdf(x, d, 1), norm.pdf(x, 0, 1)
    w = pi * f1 + (1 - pi) * f0; w = w / w.sum()
    eta = pi * f1 / (pi * f1 + (1 - pi) * f0)
    return eta, w

# ---- 2. threshold levels
rows = []
curves = {"power g=0.5": power(0.5), "power g=1": power(1.0), "power g=2": power(2.0),
          "logistic a=8 b=0.5": logistic(8, 0.5), "saturating c=0.3": saturating(0.3)}
worst = {}
for pi in (0.1, 0.314, 0.5):
    for d in (1.5, 2.5, 3.5):
        eta, w = binormal_posterior(pi, d)
        e, T, Q = curve(eta, w)
        s, f = T / pi, (Q - T) / (1 - pi)
        ok = (Q > 1e-4) & (Q < 1 - 1e-4)
        # score
        S = score(T, Q, pi); i = np.argmax(np.where(ok, S, -np.inf))
        worst["score"] = max(worst.get("score", 0), abs(e[i] - 1 / (2 + 4 * S[i])))
        # info
        I = info(T, Q, pi); i = np.argmax(np.where(ok, I, -np.inf))
        tI = (L(f[i]) - L(Q[i])) / (L(f[i]) - L(s[i]))
        worst["info"] = max(worst.get("info", 0), abs(e[i] - tI))
        P = T[i] / Q[i]
        rows.append(dict(pi=pi, d=d, t_info=float(e[i]), ppv=float(P), implied_eps=float(e[i] / (P - e[i]))))
        # response curves
        for name, (r, eps) in curves.items():
            J = resp(T, Q, r); i = np.argmax(np.where(ok, J, -np.inf))
            P = T[i] / Q[i]; tJ = eps(P) * P / (1 + eps(P))
            worst["resp " + name] = max(worst.get("resp " + name, 0), abs(e[i] - tJ))
out["theorem2_max_abs_error_in_posterior_threshold"] = worst
out["implied_eps_info"] = rows

# ---- 1. single posterior threshold vs per-type thresholds, multi-type mixtures
def per_type_best(types, obj, grid=60, sweeps=4):
    """Coordinate search over per-type posterior thresholds."""
    K = len(types)
    cand = [np.quantile(np.r_[0, t[0], 1], np.linspace(0, 1, grid)) for t in types]
    th = [np.median(c) for c in cand]
    def val(th):
        T = sum((t[0] * t[1] * (t[0] >= x)).sum() for t, x in zip(types, th))
        Q = sum((t[1] * (t[0] >= x)).sum() for t, x in zip(types, th))
        return obj(T, Q)
    best = val(th)
    for _ in range(sweeps):
        for k in range(K):
            for c in cand[k]:
                tt = list(th); tt[k] = c; v = val(tt)
                if v > best + 1e-12: best, th = v, tt
    return best

gaps = {"score": [], "info": [], "resp g=1": [], "resp logistic": []}
for trial in range(40):
    K = 3; types = []
    wk = rng.dirichlet(np.ones(K))
    for k in range(K):
        pik = rng.uniform(0.05, 0.95); dk = rng.uniform(0.5, 3.0); n = 400
        y = rng.random(n) < pik; x = rng.normal(dk * y, 1)
        eta = pik * norm.pdf(x, dk) / (pik * norm.pdf(x, dk) + (1 - pik) * norm.pdf(x, 0))
        types.append((eta, np.full(n, wk[k] / n)))
    eta_all = np.concatenate([t[0] for t in types]); w_all = np.concatenate([t[1] for t in types])
    pi = float((eta_all * w_all).sum())
    e, T, Q = curve(eta_all, w_all)
    objs = {"score": lambda T, Q: score(T, Q, pi),
            "info": lambda T, Q: info(T, Q, pi) if T >= pi * Q else -1.0,
            "resp g=1": lambda T, Q: T * (T / Q if Q > 0 else 0),
            "resp logistic": lambda T, Q: T * logistic(8, 0.5)[0](T / Q if Q > 0 else 0)}
    for name, obj in objs.items():
        single = max(obj(a, b) for a, b in zip(T, Q))
        multi = per_type_best(types, obj)
        gaps[name].append(multi - single)
out["theorem1_per_type_minus_single_threshold"] = {k: dict(max=float(np.max(v)), mean=float(np.mean(v))) for k, v in gaps.items()}
json.dump(out, open(pathlib.Path(__file__).resolve().parent / "results" / "theorem_checks.json", "w"), indent=1)
print(json.dumps(out["theorem2_max_abs_error_in_posterior_threshold"], indent=1))
print(json.dumps(out["theorem1_per_type_minus_single_threshold"], indent=1))
for r in out["implied_eps_info"]: print({k: round(v, 3) for k, v in r.items()})

# ---- 4. Lemma 2 condition: t/P nonincreasing in Q on binormal mixtures
lem = []
for pi in (0.05, 0.1, 0.314, 0.5, 0.8):
    for d in (0.5, 1, 2, 3, 4):
        eta, w = binormal_posterior(pi, d, n=100000)
        e, T, Q = curve(eta, w); P = T / Q; m = Q > 1e-6
        lem.append(bool(np.all(np.diff((e / P)[m]) <= 1e-9)))
out["lemma2_t_over_P_nonincreasing_binormal"] = dict(cases=len(lem), all_hold=all(lem))
json.dump(out, open(pathlib.Path(__file__).resolve().parent / "results" / "theorem_checks.json", "w"), indent=1)
print("Lemma 2 condition:", out["lemma2_t_over_P_nonincreasing_binormal"])
