"""Alarm information experiment: PhysioNet/CinC Challenge 2015 training set.

One self-contained script. It downloads the open training data (about 323 MB,
Open Data Commons Attribution License v1.0, no sign-up) from
https://physionet.org/content/challenge-2015/1.0.0/ , extracts features from the
16 s before each alarm, runs nested cross-validation, and writes a results
folder plus alarm_results.zip holding the same files.

Setup (Python 3.9 or newer):
    python3 -m pip install numpy scipy scikit-learn wfdb
Run, from the folder holding this file:
    python3 run_alarm_experiment.py
Already have the data?  python3 run_alarm_experiment.py --data path/to/training
Quick check on 60 records first:  python3 run_alarm_experiment.py --quick

Data citation: Clifford et al., "The PhysioNet/Computing in Cardiology
Challenge 2015: reducing false arrhythmia alarms in the ICU", CinC 2015,
pp. 273-276; and PhysioNet's standard citation.
"""
import argparse, csv, json, pathlib, re, shutil, sys, urllib.request, zipfile
import numpy as np
import warnings; warnings.filterwarnings("ignore", category=DeprecationWarning)

BASE = "https://physionet.org/files/challenge-2015/1.0.0"
UA = {"User-Agent": "run_alarm_experiment/1.1 (python urllib)"}


def fetch(url, dest: pathlib.Path, tries=4):
    """Download url to dest, retrying on server errors (such as 502) with waits."""
    import time, urllib.error
    tmp = dest.with_name(dest.name + ".part")
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
                shutil.copyfileobj(r, fh, 1 << 20)
            tmp.replace(dest)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            err = e
        except Exception as e:  # network hiccup
            err = e
        wait = 10 * (k + 1)
        print(f"  {url} failed ({err}); retrying in {wait} s ...")
        time.sleep(wait)
    print(f"  giving up on {url}: {err}")
    return False


def download_records(workdir: pathlib.Path, base: str) -> pathlib.Path:
    """Fallback: fetch the training records one file at a time."""
    tdir = workdir / "records"; tdir.mkdir(parents=True, exist_ok=True)
    rec = tdir / "RECORDS"
    if not rec.exists() and not fetch(f"{base}/training/RECORDS", rec):
        sys.exit("Could not download the record list from PhysioNet. Please try again later.")
    fetch(f"{base}/training/ALARMS", tdir / "ALARMS")
    names = rec.read_text().split()
    missing = 0
    for i, n in enumerate(names):
        hea = tdir / f"{n}.hea"
        if not hea.exists() and not fetch(f"{base}/training/{n}.hea", hea):
            missing += 1; continue
        files = set()
        for line in hea.read_text().splitlines()[1:]:
            if line and not line.startswith("#"):
                files.add(line.split()[0])
        for fn in files:
            if not (tdir / fn).exists() and not fetch(f"{base}/training/{fn}", tdir / fn):
                missing += 1
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(names)} records downloaded")
    if missing:
        sys.exit(f"{missing} files could not be downloaded. Run the script again; it keeps what it already has.")
    return tdir


def download(workdir: pathlib.Path, base: str = BASE) -> pathlib.Path:
    workdir.mkdir(parents=True, exist_ok=True)
    if (workdir / "records" / "RECORDS").exists():
        print("Resuming record-by-record download ...")
        return download_records(workdir, base)
    zpath = workdir / "training.zip"
    if not zpath.exists():
        print("Downloading", f"{base}/training.zip", "(about 323 MB) ...")
        if not fetch(f"{base}/training.zip", zpath):
            print("The single zip download failed, so fetching the records one by one instead ...")
            return download_records(workdir, base)
    ex = workdir / "extracted"
    if not ex.exists():
        print("Extracting ...")
        try:
            with zipfile.ZipFile(zpath) as z:
                z.extractall(ex)
        except zipfile.BadZipFile:
            zpath.unlink()
            print("The zip was damaged, so fetching the records one by one instead ...")
            return download_records(workdir, base)
    heads = {}
    for h in ex.rglob("*.hea"):
        heads[h.parent] = heads.get(h.parent, 0) + 1
    if not heads:
        sys.exit("No .hea record files found after extracting " + str(zpath))
    data = max(heads, key=heads.get)
    print(f"Using {heads[data]} records in {data}")
    return data


# ---- theory ----

from scipy.stats import norm


def _xlog2(x):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    m = x > 0
    out[m] = x[m] * np.log2(x[m])
    return out


def h2(x):
    """Binary entropy in bits."""
    x = np.asarray(x, dtype=float)
    return -_xlog2(x) - _xlog2(1.0 - x)


def pass_rate(pi, s, f):
    """q = P(A=1)."""
    return pi * s + (1.0 - pi) * f


def ppv(pi, s, f):
    q = pass_rate(pi, s, f)
    return np.where(q > 0, pi * s / np.where(q > 0, q, 1.0), np.nan)


def npv(pi, s, f):
    q0 = 1.0 - pass_rate(pi, s, f)
    return np.where(q0 > 0, (1 - pi) * (1 - f) / np.where(q0 > 0, q0, 1.0), np.nan)


def bits_per_passed_alarm(pi, s, f):
    """Pointwise information a passed alarm gives about a true event: log2(PPV/pi)."""
    return np.log2(ppv(pi, s, f) / pi)


def mutual_information(pi, s, f):
    """I(X;A) in bits per raised alarm."""
    return h2(pass_rate(pi, s, f)) - pi * h2(s) - (1.0 - pi) * h2(f)


def challenge_score(pi, s, f):
    """2015 Challenge score (TP+TN)/(TP+TN+FP+5FN), as a fraction, per unit of alarms."""
    tp, fn = pi * s, pi * (1 - s)
    fp, tn = (1 - pi) * f, (1 - pi) * (1 - f)
    return (tp + tn) / (tp + tn + fp + 5 * fn)


def response_prob(p, gamma=1.0):
    return np.power(p, gamma)


def effective_sensitivity(pi, s, f, gamma=1.0):
    """J = s * r(PPV): share of true events that both pass and get a response."""
    return s * response_prob(ppv(pi, s, f), gamma)


def wasted_responses(pi, s, f, gamma=1.0):
    """Responses to false alarms per raised alarm: (1-pi) f r(PPV)."""
    return (1 - pi) * f * response_prob(ppv(pi, s, f), gamma)


# ---------------------------------------------------------------------------
# Optimality conditions on a smooth concave ROC s(f), written as the slope
# s'(f) the ROC must have at the optimum, and as the equivalent Bayes cost
# ratio c_FN/c_FP (Bayes optimum has slope (1-pi) c_FP / (pi c_FN)).
# ---------------------------------------------------------------------------

def slope_bayes(pi, cost_ratio):
    """cost_ratio = c_FN / c_FP."""
    return (1 - pi) / (pi * cost_ratio)


def slope_challenge(pi, s, f):
    """Stationary point of the Challenge score: s' = (1-pi) V / (pi (V + 4U))."""
    U = pi * s + (1 - pi) * (1 - f)
    V = 1 + 4 * pi * (1 - s)
    return (1 - pi) * V / (pi * (V + 4 * U))


def implied_cost_ratio_challenge(pi, s, f):
    """At the score optimum, c_FN/c_FP = 1 + 4 * Score."""
    return 1 + 4 * challenge_score(pi, s, f)


def slope_effective(pi, s, f, gamma=1.0):
    """Stationary point of J = s PPV^gamma: s' = gamma (1-pi) s / (pi s + (1+gamma)(1-pi) f)."""
    return gamma * (1 - pi) * s / (pi * s + (1 + gamma) * (1 - pi) * f)


def implied_cost_ratio_effective(p, gamma=1.0):
    """At the J optimum, c_FN/c_FP = (1 + gamma (1-p)) / (gamma p); (2-p)/p when gamma=1."""
    return (1 + gamma * (1 - p)) / (gamma * p)


def _L(x):
    return np.log((1 - x) / x)


def slope_mi(pi, s, f):
    """Stationary point of I(X;A): s' = (1-pi)(L(f)-L(q)) / (pi (L(q)-L(s))), L(x)=ln((1-x)/x)."""
    q = pass_rate(pi, s, f)
    return (1 - pi) * (_L(f) - _L(q)) / (pi * (_L(q) - _L(s)))


def implied_cost_ratio_mi(pi, s, f):
    q = pass_rate(pi, s, f)
    return (_L(q) - _L(s)) / (_L(f) - _L(q))


# ---------------------------------------------------------------------------
# Binormal ROC, for analytic illustration: s(f) = Phi(d + Phi^-1(f)).
# ---------------------------------------------------------------------------

def binormal_s(f, d):
    return norm.cdf(d + norm.ppf(f))


def binormal_slope(f, d):
    z = norm.ppf(f)
    return norm.pdf(d + z) / norm.pdf(z)


def argmax_on_roc(objective, f_grid, s_grid):
    vals = objective(f_grid, s_grid)
    vals = np.where(np.isfinite(vals), vals, -np.inf)
    i = int(np.argmax(vals))
    return i, vals[i]


def binormal_optima(pi, d, gamma=1.0, n=200001):
    """Operating points (f, s) that maximize each criterion on a binormal ROC."""
    f = np.linspace(1e-6, 1 - 1e-6, n)
    s = binormal_s(f, d)
    out = {}
    crit = {
        "challenge_score": lambda f, s: challenge_score(pi, s, f),
        "mutual_information": lambda f, s: mutual_information(pi, s, f),
        "effective_sensitivity": lambda f, s: effective_sensitivity(pi, s, f, gamma),
    }
    for name, obj in crit.items():
        i, v = argmax_on_roc(obj, f, s)
        out[name] = dict(f=f[i], s=s[i], value=v, ppv=float(ppv(pi, s[i], f[i])),
                         bits_per_alarm=float(bits_per_passed_alarm(pi, s[i], f[i])),
                         mi=float(mutual_information(pi, s[i], f[i])),
                         score=float(challenge_score(pi, s[i], f[i])),
                         J=float(effective_sensitivity(pi, s[i], f[i], gamma)))
    return out


def suppression_helps_at(pi, s, f, slope, gamma=1.0):
    """True where passing fewer false alarms (moving down the ROC) raises J."""
    return slope < slope_effective(pi, s, f, gamma)

# ---- features ----

from scipy import signal as sps
from scipy.stats import kurtosis

FS_DEFAULT = 250
ALARM_TYPES = ["Asystole", "Bradycardia", "Tachycardia", "Ventricular_Tachycardia", "Ventricular_Flutter_Fib"]


def _bandpass(x, fs, lo, hi, order=3):
    b, a = sps.butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return sps.filtfilt(b, a, x)


def _clean(x):
    x = np.asarray(x, dtype=float)
    bad = ~np.isfinite(x)
    if bad.all():
        return np.zeros_like(x), 1.0
    if bad.any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x, float(bad.mean())


def beats_ecg(x, fs):
    """QRS locations (samples). Uses wfdb's XQRS detector."""
    from wfdb import processing
    try:
        return np.asarray(processing.xqrs_detect(sig=x, fs=fs, verbose=False), dtype=int)
    except Exception:
        return np.array([], dtype=int)


def beats_pulse(x, fs):
    """Pulse peaks on a band-passed PPG or ABP waveform."""
    y = _bandpass(x, fs, 0.5, 8.0)
    prom = 0.3 * np.std(y) if np.std(y) > 0 else 1.0
    pk, _ = sps.find_peaks(y, distance=int(0.3 * fs), prominence=prom)
    return pk


def rhythm_features(beats, n, fs):
    dur = n / fs
    if len(beats) < 2:
        return dict(n_beats=len(beats), hr_med=0.0, hr_min=0.0, hr_max4=0.0, max_gap=dur, rr_cv=0.0)
    rr = np.diff(beats) / fs
    edges = np.r_[beats[0] / fs, rr, (n - beats[-1]) / fs]
    hr4 = 60.0 / np.convolve(rr, np.ones(4) / 4, mode="valid") if len(rr) >= 4 else 60.0 / rr
    return dict(n_beats=len(beats), hr_med=60.0 / np.median(rr), hr_min=60.0 / rr.max(),
                hr_max4=float(np.max(hr4)), max_gap=float(edges.max()), rr_cv=float(np.std(rr) / np.mean(rr)))


def quality_features(x, fs):
    flat = np.mean(np.abs(np.diff(x)) < 1e-6 * (np.ptp(x) + 1e-12))
    f, pxx = sps.welch(x, fs=fs, nperseg=min(len(x), 4 * fs))
    tot = pxx[(f >= 1) & (f <= 40)].sum() + 1e-12
    return dict(flat=float(flat), kurt=float(kurtosis(x)),
                vf_band=float(pxx[(f >= 2) & (f <= 10)].sum() / tot),
                hf_band=float(pxx[(f >= 20) & (f <= 40)].sum() / tot))


def record_features(sig, names, fs=FS_DEFAULT, alarm_s=300.0, window_s=16.0):
    """sig: samples x channels array; names: channel names from the header."""
    a1 = int(round(alarm_s * fs)); a0 = max(0, a1 - int(round(window_s * fs)))
    feats, gaps, hrs = {}, [], []
    kinds = {"ecg": 0, "pulse": 0}
    for j, name in enumerate(names):
        up = name.upper()
        kind = "pulse" if ("PLETH" in up or "ABP" in up or "PPG" in up) else "ecg"
        if kind == "ecg" and kinds["ecg"] >= 2:
            continue
        if kind == "pulse" and kinds["pulse"] >= 1:
            continue
        x, nanfrac = _clean(sig[a0:a1, j])
        tag = f"{kind}{kinds[kind]}"; kinds[kind] += 1
        b = beats_ecg(x, fs) if kind == "ecg" else beats_pulse(x, fs)
        r = rhythm_features(b, len(x), fs); q = quality_features(x, fs)
        for k, v in {**r, **q, "nan": nanfrac}.items():
            feats[f"{tag}_{k}"] = v
        gaps.append(r["max_gap"]); hrs.append(r["hr_med"])
    for tag, cnt in (("ecg0", 1), ("ecg1", 1), ("pulse0", 1)):
        if not any(k.startswith(tag + "_") for k in feats):
            for k in ("n_beats", "hr_med", "hr_min", "hr_max4", "max_gap", "rr_cv", "flat", "kurt", "vf_band", "hf_band"):
                feats[f"{tag}_{k}"] = np.nan
            feats[f"{tag}_nan"] = 1.0
    feats["min_gap_all"] = float(np.min(gaps)) if gaps else np.nan
    feats["hr_spread"] = float(np.ptp(hrs)) if len(hrs) > 1 else 0.0
    return feats

# ---- experiment ----
CRITERIA = {
    "challenge_score": lambda pi, s, f: challenge_score(pi, s, f),
    "mutual_information": lambda pi, s, f: mutual_information(pi, s, f),
    "effective_sensitivity": lambda pi, s, f: effective_sensitivity(pi, s, f, 1.0),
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
    return dict(n=len(y), pi=pi, s=s, f=f, ppv=float(ppv(pi, s, f)), score=float(challenge_score(pi, s, f)),
                bits_per_passed_alarm=float(bits_per_passed_alarm(pi, s, f)),
                mi=float(mutual_information(pi, s, f)), J=float(effective_sensitivity(pi, s, f)))


def bootstrap(y, a, B=2000, seed=0):
    rng = np.random.default_rng(seed); vals = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y)); vals.append(summarize(y[i], a[i]))
    keys = ["s", "f", "ppv", "score", "bits_per_passed_alarm", "mi", "J"]
    return {k: (float(np.nanpercentile([v[k] for v in vals], 2.5)), float(np.nanpercentile([v[k] for v in vals], 97.5))) for k in keys}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=None, help="folder of training records; omit to download"); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="alarm_results"); ap.add_argument("--workdir", default="physionet2015_data"); ap.add_argument("--base-url", default=BASE, help=argparse.SUPPRESS)
    a = ap.parse_args(); data = pathlib.Path(a.data) if a.data else download(pathlib.Path(a.workdir), a.base_url); out = pathlib.Path(a.out); out.mkdir(exist_ok=True)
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
    zp = shutil.make_archive(str(out), "zip", root_dir=str(out))
    print("\nDone. Please send this file back:", zp)


if __name__ == "__main__":
    main()
