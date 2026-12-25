"""Uniqueness, fourth pass: (a) converse: when rho dips, gamma = c/(1-c) with c inside the dip gives two peaks;
(b) the Challenge score is single-peaked on every mixture; (c) dense binormal grid; (d) PhysioNet folds."""
import sys, pathlib, json
here = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(here))
import numpy as np
from scipy.stats import norm
from posterior import score

def law(mus, sds, ws, n=40001):
    u = np.linspace(-14, 14, n); e = 1 / (1 + np.exp(-u))
    w = sum(wk * norm.pdf(u, m, s) for m, s, wk in zip(mus, sds, ws)); w = w / w.sum(); k = w > 1e-14
    e, w = e[k], w[k]; Q = np.cumsum(w[::-1])[::-1]; T = np.cumsum((w * e)[::-1])[::-1]
    return e, T, Q
def npk(v):
    d = np.diff(v); tol = 1e-10 * np.abs(v).max(); s = np.sign(np.where(np.abs(d) > tol, d, 0)); s = s[s != 0]
    return int(np.sum((s[:-1] > 0) & (s[1:] < 0)) + (len(s) > 0 and s[-1] > 0) + (len(s) > 0 and s[0] < 0))

rng = np.random.default_rng(11); conv = []; score_multi = 0; n = 0
for _ in range(400):
    k = int(rng.integers(1, 4)); mus, sds, ws = rng.uniform(-4, 4, k), rng.uniform(0.2, 1.5, k), rng.dirichlet(np.ones(k))
    e, T, Q = law(mus, sds, ws); pi = T[0]; n += 1
    score_multi += int(npk(score(T, Q, pi)) > 1)
    rho = e / (T / Q); runmax = np.maximum.accumulate(rho); dip = runmax - rho; i = int(np.argmax(dip))
    if dip[i] > 1e-3:
        c = 0.5 * (runmax[i] + rho[i]); g = c / (1 - c)
        conv.append(dict(dip=float(dip[i]), c=float(c), gamma=float(g), J_peaks=npk(T * (T / Q) ** g)))
res = dict(score_multi_peak=score_multi, cases=n,
           converse=dict(dips_over_1e3=len(conv), two_or_more_peaks=sum(r["J_peaks"] >= 2 for r in conv), examples=conv[:5]))
dense = []
for pi in np.linspace(0.02, 0.95, 20):
    for d in np.linspace(0.25, 5, 20):
        b = np.log(pi / (1 - pi)); e, T, Q = law([b + d * d / 2, b - d * d / 2], [d, d], [pi, 1 - pi], n=60001)
        rho = e / (T / Q); dense.append(float(np.min(np.diff(rho))))
res["binormal_dense"] = dict(cases=len(dense), rho_nd=int(sum(x >= -1e-9 for x in dense)), worst_step=float(min(dense)))
# unequal-variance binormal: positive scores spread s1, negatives 1 (posterior not monotone in x; use eta ordering)
uv = []
for pi in (0.1, 0.314, 0.5):
    for d in (1, 2, 3):
        for s1 in (0.5, 2.0):
            x = np.linspace(-12, 12, 200001); f1, f0 = norm.pdf(x, d, s1), norm.pdf(x, 0, 1)
            w = pi * f1 + (1 - pi) * f0; eta = pi * f1 / w; w = w / w.sum(); o = np.argsort(eta); eta, w = eta[o], w[o]
            k = w > 1e-14; eta, w = eta[k], w[k]; Q = np.cumsum(w[::-1])[::-1]; T = np.cumsum((w * eta)[::-1])[::-1]
            rho = eta / (T / Q); uv.append(dict(pi=pi, d=d, s1=s1, rho_nd=bool(np.all(np.diff(rho) >= -1e-9)),
                                                J_peaks=[npk(T * (T / Q) ** g) for g in (0.25, 0.5, 1, 2, 4)]))
res["unequal_variance"] = uv
print(json.dumps({k: v for k, v in res.items() if k != "unequal_variance"}, indent=1))
print("unequal variance rho_nd:", sum(r["rho_nd"] for r in uv), "/", len(uv), [ (r["pi"], r["d"], r["s1"], r["J_peaks"]) for r in uv if not r["rho_nd"]])
json.dump(res, open(here / "results" / "uniqueness4.json", "w"), indent=1)
