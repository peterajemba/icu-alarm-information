"""Paired comparison of the three thresholds on the 2015 Challenge training set,
repeated over several cross-validation seeds.

Usage: python3 -I analysis_paired.py --data <training folder> [--seeds 5]
Writes results/physionet2015_paired.csv, results/physionet2015_paired_summary.json,
results/physionet2015_features.npz (feature table, cached).
"""
import argparse, json, pathlib, sys
here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import numpy as np
import warnings; warnings.filterwarnings("ignore", category=DeprecationWarning)
import run_physionet2015 as R
from alarm_info import theory as T
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--seeds", type=int, default=5)
a = ap.parse_args(); data = pathlib.Path(a.data); out = here / "results"
cache = out / "physionet2015_features.npz"
items = R.read_labels(data)
if cache.exists():
    z = np.load(cache, allow_pickle=True); X, keys = z["X"], list(z["keys"])
else:
    X, keys = R.build_table(data, items); np.savez(cache, X=X, keys=np.array(keys), names=np.array([i[0] for i in items]))
y = np.array([l for _, _, l in items]); types = np.array([t for _, t, _ in items])
strata = np.array([f"{t}_{l}" for t, l in zip(types, y)])
pi = y.mean()

def metrics(yy, d):
    m = R.summarize(yy, d); return m

rows, diffs = [], {"J: effective-sensitivity minus score threshold": [], "I: information minus score threshold": [],
                   "f: score minus effective-sensitivity threshold": [], "J: information minus score threshold": []}
aucs = []
rng = np.random.default_rng(12345)
for seed in range(a.seeds):
    dec, sc = R.nested(X, y, strata, folds=5, seed=seed)
    aucs.append(roc_auc_score(y, sc))
    for c, d in dec.items():
        r = metrics(y, d); r.update(criterion=c, seed=seed); rows.append(r)
    # paired bootstrap over records, same resample for all criteria
    B = 2000; idx = rng.integers(0, len(y), (B, len(y)))
    for b in range(B):
        i = idx[b]; yy = y[i]
        ms = {c: metrics(yy, dec[c][i]) for c in dec}
        diffs["J: effective-sensitivity minus score threshold"].append(ms["effective_sensitivity"]["J"] - ms["challenge_score"]["J"])
        diffs["I: information minus score threshold"].append(ms["mutual_information"]["mi"] - ms["challenge_score"]["mi"])
        diffs["f: score minus effective-sensitivity threshold"].append(ms["challenge_score"]["f"] - ms["effective_sensitivity"]["f"])
        diffs["J: information minus score threshold"].append(ms["mutual_information"]["J"] - ms["challenge_score"]["J"])
    print(f"seed {seed} done", file=sys.stderr)
import csv
with open(out / "physionet2015_paired.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summ = dict(n=int(len(y)), n_true=int(y.sum()), pi=float(pi), seeds=a.seeds,
            auc_mean=float(np.mean(aucs)), auc_min=float(np.min(aucs)), auc_max=float(np.max(aucs)),
            monitor_alone=dict(J=float(pi), ppv=float(pi), mi=0.0, bits=0.0, score=float(T.challenge_score(pi, 1.0, 1.0))),
            by_criterion={}, paired_differences={})
for c in R.CRITERIA:
    rr = [r for r in rows if r["criterion"] == c]
    summ["by_criterion"][c] = {k: float(np.mean([r[k] for r in rr])) for k in ("s", "f", "ppv", "score", "bits_per_passed_alarm", "mi", "J")}
for k, v in diffs.items():
    v = np.array(v); summ["paired_differences"][k] = dict(mean=float(v.mean()), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)),
                                                           share_above_zero=float((v > 0).mean()))
json.dump(summ, open(out / "physionet2015_paired_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
