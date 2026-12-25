"""Alarm channel model.

An alarm raised by a bedside monitor is true (X=1) with prior probability pi.
A suppression stage passes it (A=1) or suppresses it (A=0).
  s = P(A=1 | X=1)  true-alarm pass rate (TPR in the 2015 Challenge)
  f = P(A=1 | X=0)  false-alarm pass rate (1 - TNR)
A clinician responds to a passed alarm with probability r(p), where p is the
positive predictive value of passed alarms. r(p) = p**gamma; gamma = 1 is
probability matching (Bliss, Gilson and Deaton, Ergonomics 1995), gamma = 0
is a clinician who answers every alarm.

All logs are base 2 unless stated.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _xlog2(x):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    m = x > 0
    out[m] = x[m] * np.log2(x[m])
    return out


def h2(x):
    """Binary entropy in bits."""
    x = np.asarray(x, dtype=float)
    return -_xlog2(x) - _xlog2(1.0 - x)


def pass_rate(pi, s, f):
    """q = P(A=1)."""
    return pi * s + (1.0 - pi) * f


def ppv(pi, s, f):
    q = pass_rate(pi, s, f)
    return np.where(q > 0, pi * s / np.where(q > 0, q, 1.0), np.nan)


def npv(pi, s, f):
    q0 = 1.0 - pass_rate(pi, s, f)
    return np.where(q0 > 0, (1 - pi) * (1 - f) / np.where(q0 > 0, q0, 1.0), np.nan)


def bits_per_passed_alarm(pi, s, f):
    """Pointwise information a passed alarm gives about a true event: log2(PPV/pi)."""
    return np.log2(ppv(pi, s, f) / pi)


def mutual_information(pi, s, f):
    """I(X;A) in bits per raised alarm."""
    return h2(pass_rate(pi, s, f)) - pi * h2(s) - (1.0 - pi) * h2(f)


def challenge_score(pi, s, f):
    """2015 Challenge score (TP+TN)/(TP+TN+FP+5FN), as a fraction, per unit of alarms."""
    tp, fn = pi * s, pi * (1 - s)
    fp, tn = (1 - pi) * f, (1 - pi) * (1 - f)
    return (tp + tn) / (tp + tn + fp + 5 * fn)


def response_prob(p, gamma=1.0):
    return np.power(p, gamma)


def effective_sensitivity(pi, s, f, gamma=1.0):
    """J = s * r(PPV): share of true events that both pass and get a response."""
    return s * response_prob(ppv(pi, s, f), gamma)


def wasted_responses(pi, s, f, gamma=1.0):
    """Responses to false alarms per raised alarm: (1-pi) f r(PPV)."""
    return (1 - pi) * f * response_prob(ppv(pi, s, f), gamma)


# ---------------------------------------------------------------------------
# Optimality conditions on a smooth concave ROC s(f), written as the slope
# s'(f) the ROC must have at the optimum, and as the equivalent Bayes cost
# ratio c_FN/c_FP (Bayes optimum has slope (1-pi) c_FP / (pi c_FN)).
# ---------------------------------------------------------------------------

def slope_bayes(pi, cost_ratio):
    """cost_ratio = c_FN / c_FP."""
    return (1 - pi) / (pi * cost_ratio)


def slope_challenge(pi, s, f):
    """Stationary point of the Challenge score: s' = (1-pi) V / (pi (V + 4U))."""
    U = pi * s + (1 - pi) * (1 - f)
    V = 1 + 4 * pi * (1 - s)
    return (1 - pi) * V / (pi * (V + 4 * U))


def implied_cost_ratio_challenge(pi, s, f):
    """At the score optimum, c_FN/c_FP = 1 + 4 * Score."""
    return 1 + 4 * challenge_score(pi, s, f)


def slope_effective(pi, s, f, gamma=1.0):
    """Stationary point of J = s PPV^gamma: s' = gamma (1-pi) s / (pi s + (1+gamma)(1-pi) f)."""
    return gamma * (1 - pi) * s / (pi * s + (1 + gamma) * (1 - pi) * f)


def implied_cost_ratio_effective(p, gamma=1.0):
    """At the J optimum, c_FN/c_FP = (1 + gamma (1-p)) / (gamma p); (2-p)/p when gamma=1."""
    return (1 + gamma * (1 - p)) / (gamma * p)


def _L(x):
    return np.log((1 - x) / x)


def slope_mi(pi, s, f):
    """Stationary point of I(X;A): s' = (1-pi)(L(f)-L(q)) / (pi (L(q)-L(s))), L(x)=ln((1-x)/x)."""
    q = pass_rate(pi, s, f)
    return (1 - pi) * (_L(f) - _L(q)) / (pi * (_L(q) - _L(s)))


def implied_cost_ratio_mi(pi, s, f):
    q = pass_rate(pi, s, f)
    return (_L(q) - _L(s)) / (_L(f) - _L(q))


# ---------------------------------------------------------------------------
# Binormal ROC, for analytic illustration: s(f) = Phi(d + Phi^-1(f)).
# ---------------------------------------------------------------------------

def binormal_s(f, d):
    return norm.cdf(d + norm.ppf(f))


def binormal_slope(f, d):
    z = norm.ppf(f)
    return norm.pdf(d + z) / norm.pdf(z)


def argmax_on_roc(objective, f_grid, s_grid):
    vals = objective(f_grid, s_grid)
    vals = np.where(np.isfinite(vals), vals, -np.inf)
    i = int(np.argmax(vals))
    return i, vals[i]


def binormal_optima(pi, d, gamma=1.0, n=200001):
    """Operating points (f, s) that maximize each criterion on a binormal ROC."""
    f = np.linspace(1e-6, 1 - 1e-6, n)
    s = binormal_s(f, d)
    out = {}
    crit = {
        "challenge_score": lambda f, s: challenge_score(pi, s, f),
        "mutual_information": lambda f, s: mutual_information(pi, s, f),
        "effective_sensitivity": lambda f, s: effective_sensitivity(pi, s, f, gamma),
    }
    for name, obj in crit.items():
        i, v = argmax_on_roc(obj, f, s)
        out[name] = dict(f=f[i], s=s[i], value=v, ppv=float(ppv(pi, s[i], f[i])),
                         bits_per_alarm=float(bits_per_passed_alarm(pi, s[i], f[i])),
                         mi=float(mutual_information(pi, s[i], f[i])),
                         score=float(challenge_score(pi, s[i], f[i])),
                         J=float(effective_sensitivity(pi, s[i], f[i], gamma)))
    return out


def suppression_helps_at(pi, s, f, slope, gamma=1.0):
    """True where passing fewer false alarms (moving down the ROC) raises J."""
    return slope < slope_effective(pi, s, f, gamma)
