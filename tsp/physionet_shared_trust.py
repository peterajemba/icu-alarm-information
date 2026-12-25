"""Shared versus per-type trust on the 2015 Challenge training records.

Uses the cached feature table (../results/physionet2015_features.npz) and labels
(../results/physionet2015_ALARMS.csv). Nested 5-fold CV, repeated over seeds:
in each outer fold, inner out-of-fold scores on the training part are
calibrated to posteriors (isotonic regression), thresholds are chosen on them,
and applied to the held-out fold.

Rules compared (probability matching, eps = 1):
  R1 shared   : one posterior threshold maximizing J_shared = T * (T/Q)
  R2 per-type : one posterior threshold per alarm type maximizing T_k * (T_k/Q_k)
  R3 score    : one posterior threshold maximizing the Challenge score
Evaluated on held-out folds by J_shared, J_pertype = sum_k T_k * p_k, score, f.
"""
import sys, pathlib, json, csv
here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here)); sys.path.insert(0, str(here.parent))
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from posterior import score

z = np.load(here.parent / "results" / "physionet2015_features.npz", allow_pickle=True)
X, names = z["X"], [str(n) for n in z["names"]]
lab = {}
for row in csv.reader(open(here.parent / "results" / "physionet2015_ALARMS.csv")):
    if len(row) == 3: lab[row[0]] = (row[1], int(row[2]))
types = np.array([lab[n][0] for n in names]); y = np.array([lab[n][1] for n in names])
TYPES = sorted(set(types)); strata = np.array([f"{t}_{l}" for t, l in zip(types, y)])

def model():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)

def oof(Xa, ya, seed, folds=5):
    out = np.zeros(len(ya))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(Xa, ya):
        out[te] = model().fit(Xa[tr], ya[tr]).predict_proba(Xa[te])[:, 1]
    return out

def TQ(y, pass_):
    n = len(y); return (y * pass_).sum() / n, pass_.sum() / n

def best_threshold(eta, y, obj):
    """Threshold on eta maximizing obj(T, Q) over all cut points, using labels y."""
    cands = np.r_[np.unique(eta), np.inf]
    vals = []
    for c in cands:
        T, Q = TQ(y, eta >= c); vals.append(obj(T, Q) if Q > 0 else -np.inf)
    return cands[int(np.argmax(vals))]

J_sh = lambda T, Q: T * T / Q if Q > 0 else 0.0

def evaluate(y, types, pass_):
    T, Q = TQ(y, pass_); pi = y.mean()
    jp = 0.0
    for k in TYPES:
        m = types == k; n = len(y)
        Tk, Qk = (y[m] * pass_[m]).sum() / n, pass_[m].sum() / n
        jp += Tk * (Tk / Qk) if Qk > 0 else 0.0
    f = (pass_ & (y == 0)).sum() / max((y == 0).sum(), 1); s = (pass_ & (y == 1)).sum() / max(y.sum(), 1)
    return dict(J_shared=J_sh(T, Q), J_pertype=jp, score=float(score(T, Q, pi)), s=s, f=f, ppv=T / Q if Q else 0)

results = {r: [] for r in ("R1 shared", "R2 per-type", "R3 score")}
thr_log, mono = [], []
for seed in range(5):
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strata)):
        inner = oof(X[tr], y[tr], seed * 100 + k)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(inner, y[tr])
        eta_in = iso.predict(inner)
        eta_te = iso.predict(model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1])
        pi_tr = y[tr].mean()
        t1 = best_threshold(eta_in, y[tr], J_sh)
        t3 = best_threshold(eta_in, y[tr], lambda T, Q: score(T, Q, pi_tr))
        tk = {}
        for typ in TYPES:
            m = types[tr] == typ
            tk[typ] = best_threshold(eta_in[m], y[tr][m], J_sh)
        P1 = TQ(y[tr], eta_in >= t1); S3 = score(*TQ(y[tr], eta_in >= t3), pi_tr)
        thr_log.append(dict(seed=seed, fold=k, t_shared=float(t1), ppv_shared=float(P1[0] / P1[1]),
                            t_score=float(t3), score_inner=float(S3), **{f"t_{a}": float(b) for a, b in tk.items()}))
        results["R1 shared"].append(evaluate(y[te], types[te], eta_te >= t1))
        results["R3 score"].append(evaluate(y[te], types[te], eta_te >= t3))
        results["R2 per-type"].append(evaluate(y[te], types[te], np.array([e >= tk[t] for e, t in zip(eta_te, types[te])])))
        # monotonicity of t/P along the inner curve (Lemma 1 condition)
        o = np.argsort(-eta_in); e = eta_in[o]; Pc = np.cumsum(e) / np.arange(1, len(e) + 1)
        ratio = e / Pc; mono.append(float(np.mean(np.diff(ratio) <= 1e-12)))
summary = {r: {m: float(np.mean([v[m] for v in vals])) for m in vals[0]} for r, vals in results.items()}
# paired fold-level differences
def paired(a, b, m):
    d = np.array([x[m] - y_[m] for x, y_ in zip(results[a], results[b])])
    return dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), share_positive=float((d > 0).mean()), n_folds=len(d))
summary["paired"] = {
    "J_shared: R1 - R3": paired("R1 shared", "R3 score", "J_shared"),
    "J_shared: R1 - R2": paired("R1 shared", "R2 per-type", "J_shared"),
    "J_pertype: R2 - R1": paired("R2 per-type", "R1 shared", "J_pertype"),
    "f: R3 - R1": paired("R3 score", "R1 shared", "f")}
tl = {k: float(np.mean([t[k] for t in thr_log])) for k in thr_log[0] if k not in ("seed", "fold")}
summary["mean_thresholds_inner"] = tl
summary["fixed_point_check"] = dict(t_shared=tl["t_shared"], half_ppv=tl["ppv_shared"] / 2,
                                     t_score=tl["t_score"], one_over_2_plus_4S=1 / (2 + 4 * tl["score_inner"]))
summary["share_of_steps_where_t_over_P_nonincreasing"] = dict(mean=float(np.mean(mono)), min=float(np.min(mono)))
json.dump(summary, open(here / "results" / "physionet_shared_trust.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
