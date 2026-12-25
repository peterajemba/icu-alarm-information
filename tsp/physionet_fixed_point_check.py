"""Discrete check of Theorem 2 on isotonic-calibrated posteriors.
Isotonic posteriors are block means of the labels, so expected and observed T agree on
the inner data. With block-valued posteriors the theorem says the optimal cut falls at
the block boundary that brackets the predicted level: the lowest passed block is at or
above it and the next block down is below it. Also counts local maxima of J along the
pass rate (unimodality)."""
import sys, pathlib, json
here = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(here))
import numpy as np
exec(open(here / "physionet_shared_trust.py").read().split("results = {r:")[0])
rec = []
for seed in range(5):
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strata)):
        inner = oof(X[tr], y[tr], seed * 100 + k)
        eta = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(inner, y[tr]).predict(inner)
        yy = y[tr]; pi = yy.mean(); levels = np.unique(eta)[::-1]
        Ts, Qs = [], []
        for c in levels:
            T, Q = TQ(yy, eta >= c); Ts.append(T); Qs.append(Q)
        Ts, Qs = np.array(Ts), np.array(Qs)
        out = {}
        for name, obj, level in [("resp", lambda T, Q: T * T / Q, lambda T, Q: (T / Q) / 2),
                                 ("score", lambda T, Q: score(T, Q, pi), lambda T, Q: 1 / (2 + 4 * score(T, Q, pi)))]:
            v = np.array([obj(a, b) for a, b in zip(Ts, Qs)]); i = int(np.argmax(v))
            pred = level(Ts[i], Qs[i]); lower = levels[i + 1] if i + 1 < len(levels) else 0.0
            nloc = int(sum(1 for j in range(len(v)) if (j == 0 or v[j] > v[j - 1]) and (j == len(v) - 1 or v[j] >= v[j + 1])))
            out[name] = dict(bracket=bool(lower <= pred + 1e-9 and levels[i] >= pred - 1e-9), chosen=float(levels[i]),
                             next_lower=float(lower), predicted=float(pred), n_blocks=len(levels), local_maxima=nloc)
        rec.append(out)
summ = {n: dict(share_bracketed=float(np.mean([r[n]["bracket"] for r in rec])),
                share_unimodal=float(np.mean([r[n]["local_maxima"] == 1 for r in rec])),
                mean_blocks=float(np.mean([r[n]["n_blocks"] for r in rec])),
                mean_gap_chosen_minus_predicted=float(np.mean([r[n]["chosen"] - r[n]["predicted"] for r in rec])),
                mean_gap_predicted_minus_next_lower=float(np.mean([r[n]["predicted"] - r[n]["next_lower"] for r in rec])))
        for n in ("resp", "score")}
json.dump(dict(summary=summ, folds=rec), open(here / "results" / "physionet_fixed_point_check.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
