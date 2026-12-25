"""Theory paper (IEEE TSP track): alarm suppression as a decision rule on the
posterior eta(x) = P(true | x). Quantities per raised alarm:
  T = E[eta * delta]  (true alarms passed),  Q = E[delta]  (alarms passed),
  P = T/Q (PPV),  pi = E[eta].
Objectives as functions of (T, Q):
  score  S = (1 - pi - Q + 2T) / (1 + 4 pi - 4T)
  info   I = h(Q) - pi h(T/pi) - (1-pi) h((Q-T)/(1-pi))
  resp   J = T * r(T/Q)
Threshold levels (Theorem 2 in the draft), all as posterior thresholds t:
  score: t = 1 / (2 + 4 S)
  resp : t = eps P / (1 + eps),   eps = P r'(P) / r(P)
  info : t = (L(f) - L(q)) / (L(f) - L(s)),  L(x) = ln((1-x)/x)
"""
import numpy as np

def h(x):
    x = np.clip(x, 1e-300, 1 - 1e-16)
    return -(x * np.log2(x) + (1 - x) * np.log2(1 - x))

def L(x):
    return np.log((1 - x) / x)

def curve(eta, w=None):
    """Pass-the-top rule: sort alarms by posterior, return arrays t (threshold),
    T, Q for passing all alarms with posterior >= t (weights w sum to 1)."""
    eta = np.asarray(eta, float); w = np.full(len(eta), 1 / len(eta)) if w is None else np.asarray(w, float)
    o = np.argsort(-eta); e, ww = eta[o], w[o]
    T = np.cumsum(e * ww); Q = np.cumsum(ww)
    return e, T, Q

def score(T, Q, pi):
    return (1 - pi - Q + 2 * T) / (1 + 4 * pi - 4 * T)

def info(T, Q, pi):
    s = np.clip(T / pi, 0, 1); f = np.clip((Q - T) / (1 - pi), 0, 1)
    return h(Q) - pi * h(s) - (1 - pi) * h(f)

def resp(T, Q, r):
    return T * r(np.where(Q > 0, T / np.maximum(Q, 1e-300), 0))

# response curves r(p) and their elasticities eps(p) = p r'(p)/r(p)
def power(g):
    return (lambda p: np.power(p, g)), (lambda p: g + 0 * p)

def logistic(a, b):
    r = lambda p: 1 / (1 + np.exp(-a * (p - b)))
    return r, (lambda p: a * p * (1 - r(p)))

def saturating(c):  # r = p/(p+c) (Michaelis-Menten-like trust)
    return (lambda p: p / (p + c)), (lambda p: c / (p + c))
