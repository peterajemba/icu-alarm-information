"""Features for one 2015 Challenge record, from the window that ends at the
alarm (300 s). Real-time mode never reads past 300 s.

Record layout assumed from the dataset page (not yet checked against the files,
since physionet.org was not reachable from the session that wrote this):
WFDB records at 250 Hz, two ECG leads plus PLETH and/or ABP, alarm at 300 s.
"""
from __future__ import annotations

import numpy as np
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
