"""Counterexample search for the level order (Section IX): two levels with weights c_a < c_b, power response
r(p) = p^gamma, cost kappa. Exact search over all band rules in both orders on n posterior atoms."""
import sys, pathlib, json
here = pathlib.Path(__file__).resolve().parent
import numpy as np

def best_two(eta, w, c, g, kappa):
    cT = np.r_[0, np.cumsum(w * eta)]; cQ = np.r_[0, np.cumsum(w)]; n = len(eta)
    I, J = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij"); ok = I <= J
    def V(T, Q):
        with np.errstate(all="ignore"):
            return np.where(Q > 0, T * np.power(np.where(Q > 0, T / np.where(Q > 0, Q, 1), 0), g), 0.0)
    T1, Q1 = cT[I], cQ[I]; T2, Q2 = cT[J] - cT[I], cQ[J] - cQ[I]
    res = {}
    for name, (top, bot) in {"heavy_top": (c[1], c[0]), "light_top": (c[0], c[1])}.items():
        val = np.where(ok, top * V(T1, Q1) + bot * V(T2, Q2) - kappa * cQ[J], -np.inf)
        a = np.unravel_index(np.argmax(val), val.shape); res[name] = (float(val[a]), int(a[0]), int(a[1]))
    return res

rng = np.random.default_rng(31); worst = None; n_cases = 0; viol = []
for trial in range(6000):
    n = int(rng.integers(4, 40))
    kind = trial % 4
    if kind == 0: eta = rng.uniform(0, 1, n)
    elif kind == 1: eta = rng.beta(rng.uniform(.1, 5), rng.uniform(.1, 5), n)
    elif kind == 2: eta = np.r_[rng.uniform(0.9, 1, max(1, n // 6)), rng.uniform(0, 0.3, n)]   # few great, many poor
    else: eta = np.r_[rng.uniform(0.97, 1, 1), rng.uniform(0.0, 0.6, n)]
    eta = np.sort(eta)[::-1]; w = rng.dirichlet(np.ones(len(eta)) * rng.uniform(0.1, 3))
    g = float(rng.choice([0.2, 0.5, 1, 2, 4, 8, 16])); ca = float(rng.uniform(0.01, 0.99)); kappa = float(rng.choice([0, 0, 0.01, 0.05, 0.2]))
    r = best_two(eta, w, (ca, 1.0), g, kappa); n_cases += 1
    gap = r["light_top"][0] - r["heavy_top"][0]
    if worst is None or gap > worst["gap"]:
        worst = dict(gap=gap, gamma=g, c_light=ca, kappa=kappa, n=len(eta), heavy=r["heavy_top"], light=r["light_top"],
                     eta=eta.tolist(), w=w.tolist())
    if gap > 1e-12: viol.append(dict(gap=gap, gamma=g, c_light=ca, kappa=kappa))
out = dict(cases=n_cases, violations=len(viol), worst=worst, examples=viol[:10])
json.dump(out, open(here / "results" / "order_search.json", "w"), indent=1)
print("cases", n_cases, "violations", len(viol), "worst gap", worst["gap"], {k: worst[k] for k in ("gamma", "c_light", "kappa", "n", "heavy", "light")})
