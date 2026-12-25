"""Uniqueness, third pass.
(a) Exact checks on the log-odds U = logit(eta): log-concave density, increasing hazard (IFR),
    and IFR of Z = ln(eta), whose hazard is h_U(u) (1 + e^u).
(b) Information objective: single peak on random mixtures?
(c) PhysioNet folds: rho at the distinct posterior levels and peaks of J for a grid of gamma."""
import sys, pathlib, json
here = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(here))
import numpy as np
from scipy.stats import norm
from posterior import info

def mix_stats(mus, sds, ws, lo=-12, hi=12, n=200001):
    u = np.linspace(lo, hi, n)
    g = sum(w * norm.pdf(u, m, s) for m, s, w in zip(mus, sds, ws))
    S = sum(w * norm.sf(u, m, s) for m, s, w in zip(mus, sds, ws))
    lg = np.log(g); keep = (S > 1e-10) & (S < 1 - 1e-10)
    d2 = np.diff(lg[keep], 2) / (u[1] - u[0]) ** 2
    hU = g / S; hZ = hU * (1 + np.exp(u))
    return dict(U_logconcave=bool(np.all(d2 <= 1e-8)), U_IFR=bool(np.all(np.diff(hU[keep]) >= -1e-12 * hU[keep].max())),
                lnEta_IFR=bool(np.all(np.diff(hZ[keep]) >= -1e-12 * hZ[keep].max())))

def rho_and_peaks(mus, sds, ws, gammas=(0.25, 0.5, 1, 2, 4), n=200001):
    u = np.linspace(-14, 14, n); e = 1 / (1 + np.exp(-u))
    w = sum(wk * norm.pdf(u, m, s) for m, s, wk in zip(mus, sds, ws)); w = w / w.sum()
    keep = w > 1e-14; e, w = e[keep], w[keep]
    # pass eta >= t; t increasing along the array
    Q = np.cumsum(w[::-1])[::-1]; T = np.cumsum((w * e)[::-1])[::-1]; m = T / Q; rho = e / m
    def npk(v):
        d = np.diff(v); tol = 1e-10 * np.abs(v).max(); s = np.sign(np.where(np.abs(d) > tol, d, 0)); s = s[s != 0]
        return int(np.sum((s[:-1] > 0) & (s[1:] < 0)) + (len(s) > 0 and s[-1] > 0) + (len(s) > 0 and s[0] < 0))
    pi = float(T[0]); I = info(T, Q, pi)
    return dict(rho_nd=bool(np.all(np.diff(rho) >= -1e-9)), J_peaks=[npk(T * m ** g) for g in gammas], info_peaks=npk(I))

out = {"binormal": [], "random": None, "exception_case": None, "physionet": None}
for pi in (0.05, 0.1, 0.314, 0.5, 0.8):
    for d in (0.5, 1, 2, 3, 4):
        b = np.log(pi / (1 - pi)); mus, sds, ws = [b + d * d / 2, b - d * d / 2], [d, d], [pi, 1 - pi]
        r = mix_stats(mus, sds, ws); r.update(rho_and_peaks(mus, sds, ws)); r.update(pi=pi, d=d); out["binormal"].append(r)
# the one sizeable exception from uniqueness2 (loose IFR tolerance): mixture at logits 2.29 and -3.91
mus, sds, ws = [2.29, -3.91], [0.41, 0.38], [0.03, 0.97]
r = mix_stats(mus, sds, ws); r.update(rho_and_peaks(mus, sds, ws)); out["exception_case"] = r
rng = np.random.default_rng(11); rows = []
for _ in range(400):
    k = int(rng.integers(1, 4)); mus, sds, ws = rng.uniform(-4, 4, k), rng.uniform(0.2, 1.5, k), rng.dirichlet(np.ones(k))
    r = mix_stats(mus, sds, ws, n=40001); r.update(rho_and_peaks(mus, sds, ws, n=40001)); rows.append(r)
out["random"] = dict(cases=len(rows),
    lnEtaIFR_and_not_rho_nd=sum(r["lnEta_IFR"] and not r["rho_nd"] for r in rows),
    U_IFR_and_not_lnEtaIFR=sum(r["U_IFR"] and not r["lnEta_IFR"] for r in rows),
    rho_nd=sum(r["rho_nd"] for r in rows), rho_nd_and_some_J_multi=sum(r["rho_nd"] and max(r["J_peaks"]) > 1 for r in rows),
    not_rho_nd_and_some_J_multi=sum((not r["rho_nd"]) and max(r["J_peaks"]) > 1 for r in rows),
    not_rho_nd=sum(not r["rho_nd"] for r in rows),
    info_multi=sum(r["info_peaks"] > 1 for r in rows), info_multi_given_rho_nd=sum(r["info_peaks"] > 1 and r["rho_nd"] for r in rows))
json.dump(out, open(here / "results" / "uniqueness3.json", "w"), indent=1)
bn = out["binormal"]
for key in ("U_logconcave", "U_IFR", "lnEta_IFR", "rho_nd"):
    print("binormal", key, sum(r[key] for r in bn), "/ 25")
print("binormal J single peak all gammas:", sum(max(r["J_peaks"]) == 1 for r in bn), " info single:", sum(r["info_peaks"] == 1 for r in bn))
print("U not log-concave at (pi,d):", [(r["pi"], r["d"]) for r in bn if not r["U_logconcave"]])
print("exception case:", out["exception_case"])
print("random:", out["random"])
