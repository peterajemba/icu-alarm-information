"""Graded alarms (theory draft, Section on priority levels).
Model: levels l = 1..K, listener answers level l with probability c_l * r(P_l), r(p) = p^gamma, per-level trust
(P_l = predictive value of level l), cost kappa per passed alarm. J = sum_l c_l T_l r(P_l) - kappa Q.
Checks:
 (1) structure: exhaustive search over all 3^n assignments of n atoms to {suppress, H, L} never beats the best rule
     that gives each level an interval of the posterior (Theorem 8);
 (2) order: which level takes the top interval;
 (3) boundary formulas at the continuous optimum;
 (4) value of extra levels under probability matching with equal weights (Lloyd-Max link).
"""
import sys, pathlib, json, itertools
here = pathlib.Path(__file__).resolve().parent
import numpy as np
from scipy.stats import norm

def V(T, Q, g):
    return np.where(Q > 0, T * np.power(np.where(Q > 0, T / np.where(Q > 0, Q, 1), 0), g), 0.0)

def interval_best(eta, w, c, g, kappa):
    """Best rule with levels on posterior intervals, any order of levels. eta sorted descending."""
    n = len(eta); cT = np.r_[0, np.cumsum(w * eta)]; cQ = np.r_[0, np.cumsum(w)]
    best = (-np.inf, None)
    K = len(c)
    for order in itertools.permutations(range(K)):
        for cuts in itertools.combinations_with_replacement(range(n + 1), K):
            b = (0,) + cuts; val = -kappa * cQ[cuts[-1]]
            for pos, lev in enumerate(order):
                T = cT[b[pos + 1]] - cT[b[pos]]; Q = cQ[b[pos + 1]] - cQ[b[pos]]
                if Q > 0: val += c[lev] * T * (T / Q) ** g
            if val > best[0] + 1e-15: best = (val, (order, cuts))
    return best

def exhaustive_best(eta, w, c, g, kappa):
    n = len(eta); K = len(c)
    A = np.array(list(itertools.product(range(K + 1), repeat=n)), dtype=np.int8)  # 0 = suppress
    val = -kappa * ((A > 0) * w).sum(1)
    for lev in range(K):
        m = (A == lev + 1); T = m @ (w * eta); Q = m @ w
        val = val + c[lev] * V(T, Q, g)
    i = int(np.argmax(val)); return float(val[i]), A[i]

rng = np.random.default_rng(8)
struct = []
for trial in range(24):
    n = 11
    eta = np.sort(rng.beta(rng.uniform(0.3, 3), rng.uniform(0.3, 3), n))[::-1]; w = rng.dirichlet(np.ones(n))
    g = [0.5, 1.0, 2.0][trial % 3]; c = [(1.0, 1.0), (1.0, 0.5), (1.0, 0.2)][(trial // 3) % 3]; kappa = [0.0, 0.05][trial % 2]
    ex, A = exhaustive_best(eta, w, c, g, kappa); ib, (order, cuts) = interval_best(eta, w, c, g, kappa)
    struct.append(dict(gamma=g, c=c, kappa=kappa, exhaustive=ex, interval=ib, gap=ex - ib, top_level=int(order[0]),
                       assignment=A.tolist()))
res = {"structure": dict(cases=len(struct), max_gap=max(s["gap"] for s in struct),
                         top_level_is_highest_weight=sum(s["top_level"] == 0 for s in struct if s["c"][1] < 1),
                         unequal_weight_cases=sum(1 for s in struct if s["c"][1] < 1), cases_detail=struct)}

def binormal_bins(pi, d, nb):
    b = np.log(pi / (1 - pi)); u = np.linspace(-14, 14, 400001); e = 1 / (1 + np.exp(-u))
    dens = pi * norm.pdf(u, b + d * d / 2, d) + (1 - pi) * norm.pdf(u, b - d * d / 2, d); dens /= dens.sum()
    o = np.argsort(-e); e, dens = e[o], dens[o]; cm = np.cumsum(dens)
    idx = np.minimum((cm * nb).astype(int), nb - 1)
    W = np.bincount(idx, dens, nb); ET = np.bincount(idx, dens * e, nb)
    k = W > 0; return ET[k] / W[k], W[k]

def best2(eta, w, c, g, kappa):
    """K = 2, both orders, vectorised. Returns value, order, cuts i<=j (top block [0,i), second [i,j))."""
    cT = np.r_[0, np.cumsum(w * eta)]; cQ = np.r_[0, np.cumsum(w)]; n = len(eta)
    I, J = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij"); ok = I <= J
    T1, Q1 = cT[I], cQ[I]; T2, Q2 = cT[J] - cT[I], cQ[J] - cQ[I]
    out = []
    for order in ((0, 1), (1, 0)):
        val = c[order[0]] * V(T1, Q1, g) + c[order[1]] * V(T2, Q2, g) - kappa * cQ[J]
        val = np.where(ok, val, -np.inf); a = np.unravel_index(np.argmax(val), val.shape)
        out.append((float(val[a]), order, (int(a[0]), int(a[1]))))
    return max(out, key=lambda x: x[0]), out

def best1(eta, w, c0, g, kappa):
    cT = np.r_[0, np.cumsum(w * eta)]; cQ = np.r_[0, np.cumsum(w)]
    val = c0 * V(cT, cQ, g) - kappa * cQ; i = int(np.argmax(val)); return float(val[i]), i

def best3_equal(eta, w, kappa):
    """K = 3 equal weights, probability matching, by dynamic programming over cut points."""
    cT = np.r_[0, np.cumsum(w * eta)]; cQ = np.r_[0, np.cumsum(w)]; n = len(eta)
    def blk(i, j):
        Q = cQ[j] - cQ[i]; T = cT[j] - cT[i]; return np.where(Q > 0, T * T / np.where(Q > 0, Q, 1), 0)
    I = np.arange(n + 1)
    # f1[j] = best one block [0,j)
    f1 = blk(0, I)
    f2 = np.array([np.max(f1[:j + 1] + blk(I[:j + 1], j)) for j in range(n + 1)])
    f3 = np.array([np.max(f2[:j + 1] + blk(I[:j + 1], j)) for j in range(n + 1)]) - kappa * cQ
    return float(np.max(f3))

bound, order_rows, value_rows = [], [], []
for pi in (0.1, 0.314, 0.5):
    for d in (1.5, 2.5, 3.5):
        eta, w = binormal_bins(pi, d, 1200)
        for c, kappa in [((1.0, 1.0), 0.0), ((1.0, 1.0), 0.05), ((1.0, 0.5), 0.0), ((1.0, 0.5), 0.05)]:
            (val, order, (i, j)), both = best2(eta, w, c, 1.0, kappa)
            cT = np.r_[0, np.cumsum(w * eta)]; cQ = np.r_[0, np.cumsum(w)]
            P1 = (cT[i]) / cQ[i]; P2 = (cT[j] - cT[i]) / (cQ[j] - cQ[i])
            ca, cb = c[order[0]], c[order[1]]
            t_mid = 0.5 * (eta[i - 1] + eta[i]); t_bot = 0.5 * (eta[j - 1] + eta[min(j, len(eta) - 1)])
            pred_mid = (ca * P1 ** 2 - cb * P2 ** 2) / (2 * (ca * P1 - cb * P2)); pred_bot = (cb * P2 ** 2 + kappa) / (2 * cb * P2)
            bound.append(dict(pi=pi, d=d, c=c, kappa=kappa, top_level=int(order[0]), t_mid=t_mid, pred_mid=pred_mid,
                              t_bot=t_bot, pred_bot=pred_bot, err_mid=abs(t_mid - pred_mid), err_bot=abs(t_bot - pred_bot),
                              gap_step=float(np.max(np.abs(np.diff(eta[max(i - 2, 0):j + 2]))))))
            if c[1] < 1: order_rows.append(dict(pi=pi, d=d, kappa=kappa, weight_order=both[0][0], reverse=both[1][0]))
            if c[1] == 1:
                J1, _ = best1(eta, w, 1.0, 1.0, kappa); J2 = val
                eta3, w3 = binormal_bins(pi, d, 300); J3 = best3_equal(eta3, w3, kappa)
                Jinf = float(np.sum(w * np.maximum(eta ** 2 - kappa, 0)))
                value_rows.append(dict(pi=pi, d=d, kappa=kappa, J1=J1, J2=J2, J3=J3, Jinf=Jinf,
                                       share2=(J2 - J1) / (Jinf - J1), share3=(J3 - J1) / (Jinf - J1)))
res["boundaries"] = dict(max_err_mid=max(b["err_mid"] for b in bound), max_err_bot=max(b["err_bot"] for b in bound),
                         rows=bound)
res["order"] = dict(cases=len(order_rows), weight_order_best=sum(r["weight_order"] >= r["reverse"] - 1e-12 for r in order_rows), rows=order_rows)
res["value_of_levels"] = value_rows
json.dump(res, open(here / "results" / "graded.json", "w"), indent=1)
print("structure: cases", res["structure"]["cases"], "max gap exhaustive - interval", res["structure"]["max_gap"],
      "| top = highest weight in", res["structure"]["top_level_is_highest_weight"], "of", res["structure"]["unequal_weight_cases"])
print("boundaries: max err mid", res["boundaries"]["max_err_mid"], "bottom", res["boundaries"]["max_err_bot"],
      "| typical grid step", np.median([b["gap_step"] for b in bound]))
print("order: weight order best in", res["order"]["weight_order_best"], "of", res["order"]["cases"])
for r in value_rows: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
