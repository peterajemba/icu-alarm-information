"""Graded alarms on the Challenge records with an attention cost kappa per passed alarm (objective
sum_l T_l^2/Q_l - kappa*Q, equal weights, probability matching, per-level trust), and at a fixed alarm budget:
total passed share capped at the one-level optimum's share on the inner data. Same nested CV."""
import sys, pathlib, json, itertools
here = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(here))
import numpy as np
exec(open(here / "graded_physionet.py").read().split("configs = {")[0])

def best_rule_cost(eta, y, K, kappa, cap=None):
    cand = np.r_[np.unique(eta), np.inf][::-1]; best = (-np.inf, None); c = (1.0,) * K
    for cuts in itertools.combinations(cand, K):
        lev = assign(eta, cuts, tuple(range(K))); q = (lev > 0).mean()
        if cap is not None and q > cap + 1e-12: continue
        v = value(y, lev, c) - kappa * q
        if v > best[0] + 1e-15: best = (v, cuts)
    return best[1]

kappas = (0.0, 0.05, 0.1, 0.2); rec = {}
for seed in range(5):
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strata)):
        inner = oof(X[tr], y[tr], seed * 100 + k)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(inner, y[tr])
        eta_in = iso.predict(inner); eta_te = iso.predict(model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1])
        for kap in kappas:
            for K in (1, 2, 3):
                cuts = best_rule_cost(eta_in, y[tr], K, kap); lev = assign(eta_te, cuts, tuple(range(K))); q = (lev > 0).mean()
                gross = value(y[te], lev, (1.0,) * K)
                rec.setdefault(f"kappa {kap} K{K}", []).append(dict(answered=100 * gross, net=100 * (gross - kap * q), passed=float(q)))
        cuts1 = best_rule_cost(eta_in, y[tr], 1, 0.0); cap = float((eta_in >= cuts1[0]).mean())
        for K in (1, 2, 3):
            cuts = best_rule_cost(eta_in, y[tr], K, 0.0, cap=cap); lev = assign(eta_te, cuts, tuple(range(K)))
            rec.setdefault(f"budget K{K}", []).append(dict(answered=100 * value(y[te], lev, (1.0,) * K), net=100 * value(y[te], lev, (1.0,) * K),
                                                         passed=float((lev > 0).mean())))
summ = {n: {m: float(np.mean([r[m] for r in rows])) for m in ("answered", "net", "passed")} for n, rows in rec.items()}
def paired(a, b, m="net"):
    d = np.array([x[m] - z[m] for x, z in zip(rec[a], rec[b])]); return dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), share_positive=float((d > 0).mean()))
pairs = {}
for kap in kappas:
    pairs[f"kappa {kap}: K2-K1"] = paired(f"kappa {kap} K2", f"kappa {kap} K1")
    pairs[f"kappa {kap}: K3-K2"] = paired(f"kappa {kap} K3", f"kappa {kap} K2")
pairs["budget: K2-K1"] = paired("budget K2", "budget K1"); pairs["budget: K3-K2"] = paired("budget K3", "budget K2")
json.dump(dict(summary=summ, paired=pairs, folds=rec), open(here / "results" / "graded_physionet_cost.json", "w"), indent=1)
for n, v in summ.items(): print(n, {m: round(x, 3) for m, x in v.items()})
for n, v in pairs.items(): print(n, {m: round(x, 3) for m, x in v.items()})
