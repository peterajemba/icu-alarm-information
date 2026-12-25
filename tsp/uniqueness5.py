"""Size of the second peaks: unequal-variance binormal (true alarms more spread) and information on random mixtures."""
import sys, pathlib, json
here = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(here))
import numpy as np
from scipy.stats import norm
from posterior import info
def locmax(v, x):
    d = np.diff(v); tol = 1e-12 * np.abs(v).max(); s = np.where(np.abs(d) > tol, np.sign(d), 0)
    idx = [i for i in range(1, len(v) - 1) if s[i - 1] > 0 and s[i] < 0]
    if s[0] < 0: idx = [0] + idx
    if s[-1] > 0: idx = idx + [len(v) - 1]
    return [(float(x[i]), float(v[i])) for i in idx]
out = {"unequal_variance": [], "information": []}
for pi, d, s1, g in [(0.314, 1, 2.0, 1), (0.314, 2, 2.0, 0.5), (0.5, 3, 2.0, 0.25)]:
    x = np.linspace(-14, 14, 400001); f1, f0 = norm.pdf(x, d, s1), norm.pdf(x, 0, 1)
    w = pi * f1 + (1 - pi) * f0; eta = pi * f1 / w; w = w / w.sum(); o = np.argsort(eta); eta, w = eta[o], w[o]
    k = w > 1e-15; eta, w = eta[k], w[k]; Q = np.cumsum(w[::-1])[::-1]; T = np.cumsum((w * eta)[::-1])[::-1]
    rho = eta / (T / Q); J = T * (T / Q) ** g; pk = locmax(J, eta)
    out["unequal_variance"].append(dict(pi=pi, d=d, s1=s1, gamma=g, rho_largest_drop=float(np.max(np.maximum.accumulate(rho) - rho)),
        peaks_threshold_J=pk, second_over_best=(sorted([v for _, v in pk])[-2] / max(v for _, v in pk)) if len(pk) > 1 else None))
rng = np.random.default_rng(11)
for _ in range(400):
    kk = int(rng.integers(1, 4)); mus, sds, ws = rng.uniform(-4, 4, kk), rng.uniform(0.2, 1.5, kk), rng.dirichlet(np.ones(kk))
    u = np.linspace(-14, 14, 40001); e = 1 / (1 + np.exp(-u))
    w = sum(wk * norm.pdf(u, m, s) for m, s, wk in zip(mus, sds, ws)); w = w / w.sum(); k = w > 1e-14; e, w = e[k], w[k]
    Q = np.cumsum(w[::-1])[::-1]; T = np.cumsum((w * e)[::-1])[::-1]; pi = T[0]; I = info(T, Q, pi)
    pk = locmax(I, e)
    if len(pk) > 1:
        vals = sorted(v for _, v in pk)
        out["information"].append(dict(mus=[float(a) for a in mus], sds=[float(a) for a in sds], ws=[float(a) for a in ws],
            peaks=pk, second_over_best=vals[-2] / vals[-1], rho_nd=bool(np.all(np.diff(e / (T / Q)) >= -1e-9))))
json.dump(out, open(here / "results" / "uniqueness5.json", "w"), indent=1)
for r in out["unequal_variance"]: print(r)
for r in out["information"]: print({k: r[k] for k in ("peaks", "second_over_best", "rho_nd", "ws")})
