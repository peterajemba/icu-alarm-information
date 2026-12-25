"""Proposition 6 check: at the optimum the heavier level always takes the band with the larger V = T r(P);
and the three-atom counterexample to 'heaviest level takes the top band'."""
import sys, pathlib, json
here = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(here))
import numpy as np
exec(open(here / "order_search.py").read().split("rng = np.random")[0])
rng = np.random.default_rng(5); bad = 0; viol = 0; total = 0
for trial in range(20000):
    n = int(rng.integers(4, 30)); kind = trial % 4
    if kind == 0: eta = rng.uniform(0, 1, n)
    elif kind == 1: eta = rng.beta(rng.uniform(.1, 5), rng.uniform(.1, 5), n)
    elif kind == 2: eta = np.r_[rng.uniform(0.9, 1, max(1, n // 6)), rng.uniform(0, 0.3, n)]
    else: eta = np.r_[rng.uniform(0.97, 1, 1), rng.uniform(0.0, 0.6, n)]
    eta = np.sort(eta)[::-1]; w = rng.dirichlet(np.ones(len(eta)) * rng.uniform(0.1, 3))
    g = float(rng.choice([0.5, 1, 2, 4])); ca = float(rng.uniform(0.01, 0.99))
    r = best_two(eta, w, (ca, 1.0), g, 0.0)
    best = max(r.values(), key=lambda x: x[0]); name = max(r, key=lambda k: r[k][0])
    cT = np.r_[0, np.cumsum(w * eta)]; cQ = np.r_[0, np.cumsum(w)]; _, i, j = best
    def V(a, b):
        Q = cQ[b] - cQ[a]; T = cT[b] - cT[a]; return T * (T / Q) ** g if Q > 0 else 0.0
    Vtop, Vbot = V(0, i), V(i, j); heavy_V = Vtop if name == "heavy_top" else Vbot; light_V = Vbot if name == "heavy_top" else Vtop
    total += 1; viol += name == "light_top"; bad += heavy_V < light_V - 1e-12
# three-atom example: probability matching, weights 0.9 and 1
eta = np.array([1.0, 0.5, 0.0]); w = np.array([0.05, 0.5, 0.45])
ex = best_two(eta, w, (0.9, 1.0), 1.0, 0.0)
out = dict(cases=total, light_top_optimal=int(viol), heavy_on_smaller_value_band=int(bad),
           example=dict(eta=eta.tolist(), w=w.tolist(), c=(0.9, 1.0), heavy_top=ex["heavy_top"], light_top=ex["light_top"]))
json.dump(out, open(here / "results" / "order_check.json", "w"), indent=1); print(out)
