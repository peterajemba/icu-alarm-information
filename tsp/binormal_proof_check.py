"""Numerical check of Proposition 4 (equal-variance binormal: the cut ratio rho rises for every prior and separation).
With z the standardised false-alarm score, lam the normal hazard phi/Phibar, k = pi/(1-pi), the proof reduces
d ln rho/du >= 0 to
   (lam(z) - lam(z-d)) (1 + k phi(z-d)/phi(z)) <= d (1 + k Phibar(z-d)/Phibar(z)),
which holds for all k > 0 iff (A) lam(z) - lam(z-d) <= d and (B) (lam(z)-lam(z-d)) lam(z-d)/lam(z) <= d.
Both follow from 0 < lam' < 1 (Sampford 1953). Checked here on a wide grid in log space for stability."""
import sys, pathlib, json
here = pathlib.Path(__file__).resolve().parent
import numpy as np
from scipy.stats import norm
from scipy.special import log_ndtr

def lam(x):  # normal hazard, stable: exp(logpdf - logsf)
    return np.exp(norm.logpdf(x) - log_ndtr(-x))

out = {}
x = np.linspace(-40, 40, 800001); l = lam(x); dl = np.gradient(l, x)
out["sampford_min_slope"] = float(dl.min()); out["sampford_max_slope"] = float(dl.max())
worstA = worstB = -np.inf; worst_full = -np.inf
for d in np.r_[np.linspace(0.01, 1, 50), np.linspace(1, 12, 111)]:
    z = np.linspace(-30, 30 + d, 60001)
    D = lam(z) - lam(z - d)
    worstA = max(worstA, float(np.max(D / d)))
    worstB = max(worstB, float(np.max(D * lam(z - d) / lam(z) / d)))
    for k in (1e-4, 0.01, 0.1, 0.458, 1, 4, 19, 1e3, 1e5):
        # log-space ratios
        r_phi = np.exp(norm.logpdf(z - d) - norm.logpdf(z))
        r_sf = np.exp(log_ndtr(-(z - d)) - log_ndtr(-z))
        lhs = D * (1 + k * r_phi); rhs = d * (1 + k * r_sf)
        ok = np.isfinite(lhs) & np.isfinite(rhs)
        worst_full = max(worst_full, float(np.max(lhs[ok] / rhs[ok])))
out.update(worst_A_ratio=worstA, worst_B_ratio=worstB, worst_full_ratio=worst_full)
# direct check of rho on posteriors for extreme priors and separations
direct = []
for pi in (1e-3, 0.01, 0.5, 0.99):
    for d in (0.05, 0.5, 3, 8):
        b = np.log(pi / (1 - pi)); u = np.linspace(b - d * d / 2 - 12 * d, b + d * d / 2 + 12 * d, 400001)
        mu0, mu1 = b - d * d / 2, b + d * d / 2
        lS1 = log_ndtr(-(u - mu1) / d); lS0 = log_ndtr(-(u - mu0) / d)
        # rho = (1 + 1/R)/(1 + e^-u), R = pi S1 / ((1-pi) S0)
        lR = np.log(pi / (1 - pi)) + lS1 - lS0
        lrho = np.logaddexp(0, -lR) - np.logaddexp(0, -u)
        direct.append(dict(pi=pi, d=d, min_step=float(np.min(np.diff(lrho)))))
out["direct_log_rho_min_step"] = min(r["min_step"] for r in direct); out["direct"] = direct
json.dump(out, open(here / "results" / "binormal_proof_check.json", "w"), indent=1)
print({k: v for k, v in out.items() if k != "direct"})
