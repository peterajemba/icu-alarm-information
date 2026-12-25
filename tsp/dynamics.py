"""Trust that updates over time (theory draft, Section VI).

Listener trust P_hat is a running estimate of the PPV of passed alarms:
    P_hat <- P_hat + a * (Y - P_hat)   after each passed alarm whose outcome Y is seen.
Adaptive suppressor (plug-in form of Theorem 2): threshold t = g(P_hat),
    g(p) = eps(p) p / (1 + eps(p)).
Mean dynamics: dP/dtau = P(g(P_hat)) - P_hat, where P(t) = PPV of alarms with eta >= t.
"""
import sys, pathlib, json
here = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(here))
import numpy as np
from scipy.stats import norm
from posterior import power, logistic, saturating

class Dist:
    """Posterior distribution as weighted atoms (eta_i, w_i)."""
    def __init__(self, eta, w):
        o = np.argsort(-np.asarray(eta)); self.eta = np.asarray(eta, float)[o]; self.w = np.asarray(w, float)[o] / np.sum(w)
        self.cT = np.cumsum(self.eta * self.w); self.cQ = np.cumsum(self.w)
    def PQT(self, t):
        k = np.searchsorted(-self.eta, -t, side="right")  # number of atoms with eta >= t
        if k == 0: return 1.0, 0.0, 0.0
        return self.cT[k - 1] / self.cQ[k - 1], self.cQ[k - 1], self.cT[k - 1]
    def sample(self, rng, n):
        return rng.choice(self.eta, size=n, p=self.w)

def binormal(pi, d, n=20000):
    x = np.linspace(-6, 6 + d, n); f1, f0 = norm.pdf(x, d, 1), norm.pdf(x, 0, 1)
    w = pi * f1 + (1 - pi) * f0
    return Dist(pi * f1 / (pi * f1 + (1 - pi) * f0), w)

def g_of(r_eps):
    r, eps = r_eps
    return lambda p: eps(p) * p / (1 + eps(p))

def J_curve(dist, r):
    ts = dist.eta; out = []
    for t in ts:
        P, Q, T = dist.PQT(t); out.append(T * r(P))
    return ts, np.array(out)

def static_opt(dist, r):
    ts, J = J_curve(dist, r); i = int(np.argmax(J)); return float(ts[i]), float(J[i])

def local_maxima(dist, r):
    ts, J = J_curve(dist, r)
    return [(float(ts[i]), float(J[i])) for i in range(len(J)) if (i == 0 or J[i] > J[i - 1]) and (i == len(J) - 1 or J[i] >= J[i + 1])]

def simulate(dist, g, P0, a, n, rng, censor_r=None, commit_t=None):
    """Stochastic run. a = constant step, or 'harmonic' for 1/k steps. Returns thresholds per raised alarm."""
    P = P0; k = 0; ts = np.empty(n); etas = dist.sample(rng, n); ys = rng.random(n) < etas
    for i in range(n):
        t = commit_t if commit_t is not None else g(P); ts[i] = t
        if etas[i] >= t:
            if censor_r is not None and rng.random() > censor_r(P):
                continue  # outcome unseen: listener did not respond
            k += 1; step = 1.0 / (k + 1) if a == "harmonic" else a
            P += step * (ys[i] - P)
    return ts, P

def mean_map(dist, g, P0, a, n):
    P = P0; traj = []
    for _ in range(n):
        traj.append(P); P = P + a * (dist.PQT(g(P))[0] - P)
    return np.array(traj)
