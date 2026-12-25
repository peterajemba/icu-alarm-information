"""Run the alarm-information analysis on the 2015 Challenge training set.

Usage:
  python3 -I run_physionet2015.py --data /path/to/challenge-2015/1.0.0/training [--quick]

Data (open access, ODC Attribution License v1.0, no sign-up), from
https://physionet.org/content/challenge-2015/1.0.0/  e.g.
  wget -r -N -c -np https://physionet.org/files/challenge-2015/1.0.0/
Cite Clifford et al., CinC 2015, pp. 273-276, and the PhysioNet citation the page gives.

What it does
 1. Reads each record's alarm type and label (header comments, or an ALARMS file).
 2. Extracts features from the 16 s before the alarm (no post-alarm data).
 3. Nested cross-validation: in each outer fold, a gradient-boosted classifier is
    trained, thresholds for each criterion (Challenge score, mutual information,
    effective sensitivity under probability matching) are chosen on inner
    out-of-fold scores of the training part only, then applied to the held-out fold.
 4. Reports, per criterion, pooled and per alarm type: s, f, PPV, score, bits per
    passed alarm, I(X;A), J = s*PPV; bootstrap 95% intervals over records.
"""
from __future__ import annotations

import argparse, csv, json, pathlib, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np

from alarm_info import theory as T
from alarm_info.features import ALARM_TYPES, record_features

CRITERIA = {
    "challenge_score": lambda pi, s, f: T.challenge_score(pi, s, f),
    "mutual_information": lambda pi, s, f: T.mutual_information(pi, s, f),
    "effective_sensitivity": lambda pi, s, f: T.effective_sensitivity(pi, s, f, 1.0),
}


def read_labels(data: pathlib.Path):
    import wfdb
    names = [l.strip() for l in (data / "RECORDS").read_text().split()] if (data / "RECORDS").exists() \
        else sorted(p.stem for p in data.glob("*.hea"))
    alarms = {}
    if (data / "ALARMS").exists():
        for line in (data / "ALARMS").read_text().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and parts[2] in ("0", "1"):
                alarms[parts[0]] = (parts[1], int(parts[2]))
    out = []
    for n in names:
        if n in alarms:
            typ, lab = alarms[n]
        else:
            hdr = wfdb.rdheader(str(data / n))
            text = " ".join(hdr.comments or [])
            typ = next((t for t in ALARM_TYPES if t.lower() in text.lower()), None)
            m = re.search(r"(true|false)\s+alarm", text, re.I)
            if typ is None or m is None:
                print(f"skip {n}: label not found in header comments", file=sys.stderr); continue
            lab = int(m.group(1).lower() == "true")
        out.append((n, typ, lab))
    return out


def build_table(data, items):
    import wfdb
    X, keys = [], None
    for i, (n, typ, lab) in enumerate(items):
        rec = wfdb.rdrecord(str(data / n), sampto=int(300 * 250))
        feats = record_features(rec.p_signal, rec.sig_name, fs=int(rec.fs))
        for t in ALARM_TYPES:
            feats[f"type_{t}"] = float(typ == t)
        if keys is None:
            keys = sorted(feats)
        X.append([feats[k] for k in keys])
        if (i + 1) % 50 == 0:
            print(f"features {i + 1}/{len(items)}", file=sys.stderr)
    return np.asarray(X, float), keys


def roc_points(y, score):
    """All thresholds: pass if score >= t. Returns arrays t, s, f."""
    t = np.r_[np.inf, np.unique(score)[::-1]]
    P, N = max(y.sum(), 1), max((1 - y).sum(), 1)
    s = np.array([(score[y == 1] >= ti).sum() / P for ti in t])
    f = np.array([(score[y == 0] >= ti).sum() / N for ti in t])
    return t, s, f


def pick_threshold(y, score, crit, pi):
    t, s, f = roc_points(y, score)
    v = np.nan_to_num(CRITERIA[crit](pi, s, f), nan=-np.inf)
    return t[int(np.argmax(v))]


def model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          l2_regularization=1.0, random_state=0)


def oof_scores(X, y, folds, seed):
    from sklearn.model_selection import StratifiedKFold
    out = np.zeros(len(y))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        out[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out


def nested(X, y, strata, folds=5, seed=0):
    from sklearn.model_selection import StratifiedKFold
    decisions = {c: np.zeros(len(y), int) for c in CRITERIA}
    test_score = np.zeros(len(y))
    for k, (tr, te) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, strata)):
        inner = oof_scores(X[tr], y[tr], folds, seed + 100 + k)
        pi_tr = y[tr].mean()
        m = model().fit(X[tr], y[tr]); sc = m.predict_proba(X[te])[:, 1]; test_score[te] = sc
        for c in CRITERIA:
            decisions[c][te] = (sc >= pick_threshold(y[tr], inner, c, pi_tr)).astype(int)
    return decisions, test_score


def summarize(y, a):
    pi = y.mean(); s = a[y == 1].mean() if y.any() else np.nan; f = a[y == 0].mean() if (1 - y).any() else np.nan
    return dict(n=len(y), pi=pi, s=s, f=f, ppv=float(T.ppv(pi, s, f)), score=float(T.challenge_score(pi, s, f)),
                bits_per_passed_alarm=float(T.bits_per_passed_alarm(pi, s, f)),
                mi=float(T.mutual_information(pi, s, f)), J=float(T.effective_sensitivity(pi, s, f)))


def bootstrap(y, a, B=2000, seed=0):
    rng = np.random.default_rng(seed); vals = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y)); vals.append(summarize(y[i], a[i]))
    keys = ["s", "f", "ppv", "score", "bits_per_passed_alarm", "mi", "J"]
    return {k: (float(np.nanpercentile([v[k] for v in vals], 2.5)), float(np.nanpercentile([v[k] for v in vals], 97.5))) for k in keys}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parent / "results"))
    a = ap.parse_args(); data = pathlib.Path(a.data); out = pathlib.Path(a.out); out.mkdir(exist_ok=True)
    items = read_labels(data)
    if a.quick:
        items = items[:60]
    X, keys = build_table(data, items)
    y = np.array([lab for _, _, lab in items]); types = np.array([t for _, t, _ in items])
    strata = np.array([f"{t}_{l}" for t, l in zip(types, y)])
    _, cnt = np.unique(strata, return_counts=True)
    if cnt.min() < 5:
        strata = y
    decisions, score = nested(X, y, strata, folds=3 if a.quick else 5)
    rows = []
    for c, d in decisions.items():
        for grp in ["all"] + ALARM_TYPES:
            m = np.ones(len(y), bool) if grp == "all" else types == grp
            if m.sum() == 0: continue
            r = dict(criterion=c, alarm_type=grp, **summarize(y[m], d[m]))
            if grp == "all":
                for k, (lo, hi) in bootstrap(y, d, B=200 if a.quick else 2000).items():
                    r[f"{k}_lo"], r[f"{k}_hi"] = lo, hi
            rows.append(r)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("criterion", "alarm_type"), k))
    with open(out / "physionet2015_nested_cv.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)
    t, s, f = roc_points(y, score)
    np.savetxt(out / "physionet2015_roc.csv", np.c_[s, f], delimiter=",", header="s,f", comments="")
    json.dump(dict(n=len(y), n_true=int(y.sum()), features=keys, quick=a.quick), open(out / "physionet2015_meta.json", "w"), indent=1)
    for r in rows:
        if r["alarm_type"] == "all": print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
