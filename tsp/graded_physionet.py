"""Graded alarms on the 2015 Challenge training records: K = 1, 2, 3 levels under per-level trust and probability
matching, chosen on inner isotonic posteriors and applied to the held-out fold (same nested CV as
physionet_shared_trust.py). Weights c = equal, or (1, 0.5, 0.25) by level. True events that get a response per 100
raised alarms: 100 * sum_l c_l T_l^2 / Q_l."""
import sys, pathlib, json, itertools
here = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(here))
import numpy as np
exec(open(here / "physionet_shared_trust.py").read().split("results = {r:")[0])

def value(y, levels, c):
    n = len(y); v = 0.0
    for l in range(len(c)):
        m = levels == l + 1; q = m.sum()
        if q: v += c[l] * (y[m].sum() / n) ** 2 / (q / n)
    return v

def assign(eta, cuts, order):
    """cuts descending thresholds t_1 >= t_2 >= ...; band k (eta in [t_k, t_{k-1})) goes to level order[k]."""
    lev = np.zeros(len(eta), int); upper = np.inf
    for k, t in enumerate(cuts):
        m = (eta >= t) & (eta < upper); lev[m] = order[k] + 1; upper = t
    return lev

def best_rule(eta, y, c):
    K = len(c); cand = np.r_[np.unique(eta), np.inf][::-1]
    best = (-np.inf, None)
    for order in itertools.permutations(range(K)):
        for cuts in itertools.combinations(cand, K):
            v = value(y, assign(eta, cuts, order), c)
            if v > best[0] + 1e-15: best = (v, (cuts, order))
    return best[1]

configs = {"K1": (1.0,), "K2 equal": (1.0, 1.0), "K3 equal": (1.0, 1.0, 1.0), "K2 weighted": (1.0, 0.5), "K3 weighted": (1.0, 0.5, 0.25)}
rec = {k: [] for k in configs}; low_share = []; top_ok = []
for seed in range(5):
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strata)):
        inner = oof(X[tr], y[tr], seed * 100 + k)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(inner, y[tr])
        eta_in = iso.predict(inner); eta_te = iso.predict(model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1])
        for name, c in configs.items():
            cuts, order = best_rule(eta_in, y[tr], c)
            lev = assign(eta_te, cuts, order)
            rec[name].append(dict(J=100 * value(y[te], lev, c), passed=float((lev > 0).mean()),
                                  per_level=[float((lev == l + 1).mean()) for l in range(len(c))],
                                  ppv=[float(y[te][lev == l + 1].mean()) if (lev == l + 1).any() else None for l in range(len(c))],
                                  cuts=[float(x) for x in cuts], order=list(order)))
            if "weighted" in name: top_ok.append(order[0] == 0)
summ = {}
for name, rows in rec.items():
    summ[name] = dict(J=float(np.mean([r["J"] for r in rows])), passed=float(np.mean([r["passed"] for r in rows])),
                      per_level=[float(np.mean([r["per_level"][l] for r in rows])) for l in range(len(configs[name]))],
                      ppv=[float(np.nanmean([r["ppv"][l] if r["ppv"][l] is not None else np.nan for r in rows])) for l in range(len(configs[name]))])
def paired(a, b):
    d = np.array([x["J"] - z["J"] for x, z in zip(rec[a], rec[b])])
    return dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), share_positive=float((d > 0).mean()))
summ["paired"] = {"K2 equal - K1": paired("K2 equal", "K1"), "K3 equal - K2 equal": paired("K3 equal", "K2 equal")}
summ["weighted_top_is_highest_weight"] = f"{sum(top_ok)} of {len(top_ok)}"
json.dump(dict(summary=summ, folds=rec), open(here / "results" / "graded_physionet.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
