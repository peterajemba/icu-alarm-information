"""Where the level order fails: counts by exponent, weight ratio and posterior shape; continuous binormal check."""
import sys, pathlib, json
here = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(here))
import numpy as np
from scipy.stats import norm
exec(open(here / "order_search.py").read().split("rng = np.random")[0])
rng = np.random.default_rng(5); rows = []
for trial in range(30000):
    n = int(rng.integers(4, 30)); kind = trial % 4
    if kind == 0: eta = rng.uniform(0, 1, n)
    elif kind == 1: eta = rng.beta(rng.uniform(.1, 5), rng.uniform(.1, 5), n)
    elif kind == 2: eta = np.r_[rng.uniform(0.9, 1, max(1, n // 6)), rng.uniform(0, 0.3, n)]
    else: eta = np.r_[rng.uniform(0.97, 1, 1), rng.uniform(0.0, 0.6, n)]
    eta = np.sort(eta)[::-1]; w = rng.dirichlet(np.ones(len(eta)) * rng.uniform(0.1, 3))
    g = float(rng.choice([0.25, 0.5, 0.75, 1, 1.5, 2, 4, 8])); ca = float(rng.uniform(0.01, 0.99)); kappa = float(rng.choice([0, 0.01, 0.05]))
    r = best_two(eta, w, (ca, 1.0), g, kappa)
    rows.append((g, ca, kappa, kind, r["light_top"][0] - r["heavy_top"][0], r["heavy_top"][0]))
A = np.array(rows)
out = {"by_gamma": {}, "by_c_light": {}, "by_kind": {}}
for g in np.unique(A[:, 0]):
    m = A[:, 0] == g; out["by_gamma"][str(g)] = dict(cases=int(m.sum()), violations=int((A[m, 4] > 1e-12).sum()),
        max_rel_gain=float(np.max(np.where(A[m, 5] > 0, A[m, 4] / A[m, 5], 0))))
for lo, hi in [(0, .25), (.25, .5), (.5, .75), (.75, 1)]:
    m = (A[:, 1] >= lo) & (A[:, 1] < hi); out["by_c_light"][f"{lo}-{hi}"] = dict(cases=int(m.sum()), violations=int((A[m, 4] > 1e-12).sum()))
for k in range(4):
    m = A[:, 3] == k; out["by_kind"][str(k)] = dict(cases=int(m.sum()), violations=int((A[m, 4] > 1e-12).sum()))
# continuous binormal, fine grid, gamma in a range, c_light in a range
def binormal_bins(pi, d, nb):
    b = np.log(pi / (1 - pi)); u = np.linspace(-14, 14, 200001); e = 1 / (1 + np.exp(-u))
    dens = pi * norm.pdf(u, b + d * d / 2, d) + (1 - pi) * norm.pdf(u, b - d * d / 2, d); dens /= dens.sum()
    o = np.argsort(-e); e, dens = e[o], dens[o]; cm = np.cumsum(dens); idx = np.minimum((cm * nb).astype(int), nb - 1)
    W = np.bincount(idx, dens, nb); ET = np.bincount(idx, dens * e, nb); k = W > 0; return ET[k] / W[k], W[k]
bn = []
for pi in (0.05, 0.1, 0.314, 0.5, 0.8):
    for d in (0.5, 1, 2, 3, 4):
        eta, w = binormal_bins(pi, d, 500)
        for g in (0.5, 1, 2, 4, 8):
            for ca in (0.1, 0.5, 0.9):
                r = best_two(eta, w, (ca, 1.0), g, 0.0); bn.append((pi, d, g, ca, r["light_top"][0] - r["heavy_top"][0], r["heavy_top"][0]))
B = np.array(bn)
out["binormal"] = dict(cases=len(B), violations=int((B[:, 4] > 1e-12).sum()),
                       by_gamma={str(g): int(((B[:, 2] == g) & (B[:, 4] > 1e-12)).sum()) for g in (0.5, 1, 2, 4, 8)},
                       worst=[float(x) for x in B[np.argmax(B[:, 4])]])
json.dump(out, open(here / "results" / "order_search2.json", "w"), indent=1); print(json.dumps(out, indent=1))
