"""Numerical checks of the closed-form conditions in alarm_info.theory.
Run: python3 -I tests/test_theory.py  (from the line12 folder, with PYTHONPATH=.)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from alarm_info import theory as T

rng = np.random.default_rng(0)
worst = {}
for _ in range(300):
    pi = rng.uniform(0.05, 0.8)
    d = rng.uniform(0.5, 3.5)
    gamma = rng.choice([0.5, 1.0, 2.0])
    opt = T.binormal_optima(pi, d, gamma)
    for name, o in opt.items():
        f, s = o["f"], o["s"]
        if not (1e-3 < f < 1 - 1e-3):
            continue  # boundary optimum: stationary condition need not hold
        roc = T.binormal_slope(f, d)
        cond = {"challenge_score": T.slope_challenge(pi, s, f),
                "mutual_information": T.slope_mi(pi, s, f),
                "effective_sensitivity": T.slope_effective(pi, s, f, gamma)}[name]
        err = abs(np.log(roc / cond))
        worst[name] = max(worst.get(name, 0.0), err)
for k, v in worst.items():
    print(f"{k:24s} worst |log(ROC slope / condition)| = {v:.2e}")
    assert v < 1e-2, k

# implied cost ratio identities
for _ in range(200):
    pi, s, f = rng.uniform(0.05, 0.9), rng.uniform(0.3, 1), rng.uniform(0.01, 0.6)
    a = T.slope_bayes(pi, T.implied_cost_ratio_challenge(pi, s, f)); b = T.slope_challenge(pi, s, f)
    assert np.isclose(a, b), (a, b)
    p = T.ppv(pi, s, f)
    for g in (0.5, 1.0, 2.0):
        a = T.slope_bayes(pi, T.implied_cost_ratio_effective(p, g)); b = T.slope_effective(pi, s, f, g)
        assert np.isclose(a, b), (a, b)
    a = T.slope_bayes(pi, T.implied_cost_ratio_mi(pi, s, f)); b = T.slope_mi(pi, s, f)
    assert np.isclose(a, b)
# J <= min(s, PPV) for gamma = 1
pi, s, f = rng.uniform(0.05, 0.9, 1000), rng.uniform(0, 1, 1000), rng.uniform(0.001, 1, 1000)
J = T.effective_sensitivity(pi, s, f); assert np.all(J <= np.minimum(s, T.ppv(pi, s, f)) + 1e-12)
print("all checks passed")
