"""rho = t / E[eta | eta >= t] at the distinct isotonic posterior levels of each PhysioNet fold, and peaks of
J = T P^gamma along those levels for a grid of gamma."""
import sys, pathlib, json
here = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(here))
import numpy as np
exec(open(here / "physionet_shared_trust.py").read().split("results = {r:")[0])
gammas = (0.25, 0.5, 1, 2, 4); rec = []
for seed in range(5):
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strata)):
        inner = oof(X[tr], y[tr], seed * 100 + k)
        eta = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(inner, y[tr]).predict(inner)
        lv = np.unique(eta); lv = lv[lv > 0]                          # increasing t
        T = np.array([eta[eta >= c].sum() for c in lv]) / len(eta); Q = np.array([(eta >= c).mean() for c in lv])
        rho = lv / (T / Q); d = np.diff(rho)
        J = [T * (T / Q) ** g for g in gammas]
        pk = [int(sum(1 for i in range(len(v)) if (i == 0 or v[i] > v[i-1]) and (i == len(v)-1 or v[i] >= v[i+1]))) for v in J]
        rec.append(dict(levels=len(lv), rho_nd=bool(np.all(d >= -1e-12)), worst_drop=float(min(0, d.min())), J_peaks=pk))
s = dict(folds=len(rec), rho_nd=sum(r["rho_nd"] for r in rec), all_single_peak=sum(max(r["J_peaks"]) == 1 for r in rec),
         worst_drop=min(r["worst_drop"] for r in rec), mean_levels=float(np.mean([r["levels"] for r in rec])))
json.dump(dict(summary=s, folds=rec), open(here / "results" / "uniqueness_physionet.json", "w"), indent=1); print(s)

# size of the second peak in folds with two (re-fit only those folds)
extra = []; idx = 0
for seed in range(5):
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strata)):
        r = rec[idx]; idx += 1
        if max(r["J_peaks"]) == 1: continue
        inner = oof(X[tr], y[tr], seed * 100 + k)
        eta = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(inner, y[tr]).predict(inner)
        lv = np.unique(eta); lv = lv[lv > 0]
        T = np.array([eta[eta >= c].sum() for c in lv]) / len(eta); Q = np.array([(eta >= c).mean() for c in lv])
        for g, p in zip(gammas, r["J_peaks"]):
            if p < 2: continue
            v = T * (T / Q) ** g
            loc = [i for i in range(len(v)) if (i == 0 or v[i] > v[i-1]) and (i == len(v)-1 or v[i] >= v[i+1])]
            vals = sorted((v[i] for i in loc), reverse=True)
            extra.append(dict(fold=idx - 1, gamma=g, best=float(vals[0]), second=float(vals[1]), second_over_best=float(vals[1] / vals[0]),
                              pass_rates=[float(Q[i]) for i in loc]))
print(extra); s["second_peaks"] = extra
json.dump(dict(summary=s, folds=rec), open(here / "results" / "uniqueness_physionet.json", "w"), indent=1)
