"""Priority levels on the Challenge records under other response curves. Per-level trust, equal weights:
objective sum_l T_l r(P_l) - kappa*Q, with r(p) = p^gamma (gamma 0.5, 1, 2) or the saturating r(p) = p/(p + 0.25).
Rules chosen on inner isotonic posteriors, applied to held-out folds (same nested CV, 25 folds).
Also a fixed budget: total passed share capped at the one-level optimum's share on the inner data."""
import sys, pathlib, json, itertools, time
here = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(here))
import numpy as np
exec(open(here / "graded_physionet.py").read().split("configs = {")[0])

CURVES = {"power 0.5": lambda p: p ** 0.5, "power 1": lambda p: p, "power 2": lambda p: p ** 2, "saturating 0.25": lambda p: p / (p + 0.25)}

def value_r(y, levels, K, r):
    n = len(y); v = 0.0
    for l in range(K):
        m = levels == l + 1; q = m.sum()
        if q: v += (y[m].sum() / n) * r(y[m].mean())
    return v

def best_rule(eta, y, K, r, kappa, cap=None):
    cand = np.r_[np.unique(eta), np.inf][::-1]; best = (-np.inf, None)
    for cuts in itertools.combinations(cand, K):
        lev = assign(eta, cuts, tuple(range(K))); q = (lev > 0).mean()
        if cap is not None and q > cap + 1e-12: continue
        v = value_r(y, lev, K, r) - kappa * q
        if v > best[0] + 1e-15: best = (v, cuts)
    return best[1]

kappas = (0.0, 0.1); rec = {}; t0 = time.time()
for seed in range(5):
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strata)):
        inner = oof(X[tr], y[tr], seed * 100 + k)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(inner, y[tr])
        eta_in = iso.predict(inner); eta_te = iso.predict(model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1])
        for cn, r in CURVES.items():
            for kap in kappas:
                for K in (1, 2, 3):
                    cuts = best_rule(eta_in, y[tr], K, r, kap); lev = assign(eta_te, cuts, tuple(range(K))); q = (lev > 0).mean()
                    g = value_r(y[te], lev, K, r)
                    rec.setdefault(f"{cn} | kappa {kap} | K{K}", []).append(dict(net=100 * (g - kap * q), passed=float(q)))
            cuts1 = best_rule(eta_in, y[tr], 1, r, 0.0); cap = float((eta_in >= cuts1[0]).mean())
            for K in (1, 2, 3):
                cuts = best_rule(eta_in, y[tr], K, r, 0.0, cap=cap); lev = assign(eta_te, cuts, tuple(range(K)))
                rec.setdefault(f"{cn} | budget | K{K}", []).append(dict(net=100 * value_r(y[te], lev, K, r), passed=float((lev > 0).mean())))
    print("seed", seed, "done", round(time.time() - t0), "s", flush=True)
summ = {n: {m: float(np.mean([x[m] for x in rows])) for m in ("net", "passed")} for n, rows in rec.items()}
pairs = {}
for cn in CURVES:
    for s in [f"kappa {k}" for k in kappas] + ["budget"]:
        a, b, c = (rec[f"{cn} | {s} | K{K}"] for K in (1, 2, 3))
        d21 = np.array([x["net"] - z["net"] for x, z in zip(b, a)]); d32 = np.array([x["net"] - z["net"] for x, z in zip(c, b)])
        pairs[f"{cn} | {s}"] = dict(K2_minus_K1=float(d21.mean()), K2_ahead=float((d21 > 0).mean()), K2_q1=float(np.percentile(d21, 25)), K2_q3=float(np.percentile(d21, 75)),
                                    K3_minus_K2=float(d32.mean()), K3_ahead_of_K2=float((d32 > 0).mean()))
json.dump(dict(summary=summ, paired=pairs, folds=rec), open(here / "results" / "graded_physionet_curves.json", "w"), indent=1)
for n, v in pairs.items():
    k1 = summ[n + " | K1"]; k2 = summ[n + " | K2"]; k3 = summ[n + " | K3"]
    print(f"{n:32s} K1 {k1['net']:.1f} ({100*k1['passed']:.0f}%)  K2 {k2['net']:.1f} ({100*k2['passed']:.0f}%)  K3 {k3['net']:.1f} ({100*k3['passed']:.0f}%)  K2-K1 {v['K2_minus_K1']:.2f} ahead {100*v['K2_ahead']:.0f}%  K3-K2 {v['K3_minus_K2']:.2f}")
