"""Figures for the TSP version (Figs. 1-4). Static images: light surface, palette slots 1-3, labels in text ink."""
import sys, pathlib, json
here = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(here))
import numpy as np
from scipy.stats import norm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from posterior import score, info

BLUE, ORANGE, AQUA, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#bdbdbd", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.6, "savefig.dpi": 300})
out = here / "figures"; facts = {}

def sorted_law(eta, w):
    o = np.argsort(-eta); eta, w = eta[o], w[o] / w.sum()
    k = w > 1e-14; eta, w = eta[k], w[k]
    return eta, np.cumsum(w * eta), np.cumsum(w)          # eta descending, T and Q when passing eta >= eta_i

def binormal(pi, d, s1=1.0, n=200001):
    x = np.linspace(-12, 12 + d, n); f1, f0 = norm.pdf(x, d, s1), norm.pdf(x, 0, 1)
    w = pi * f1 + (1 - pi) * f0; return pi * f1 / w, w

def grid(ax):
    ax.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True)

# ---------- Fig. 1: three objectives against the threshold, each as a share of its maximum
pi, d = 0.314, 2.5
e, T, Q = sorted_law(*binormal(pi, d)); P = T / Q
objs = {"Response (probability matching)": (T * P, BLUE), "Challenge score": (score(T, Q, pi), ORANGE),
        "Mutual information": (np.where(T >= pi * Q, info(T, Q, pi), np.nan), AQUA)}
fig, ax = plt.subplots(figsize=(3.5, 2.5)); grid(ax)
f1 = {}
for name, (v, col) in objs.items():
    i = int(np.nanargmax(v)); f1[name] = dict(threshold=float(e[i]), P=float(P[i]))
    ax.plot(e, v / v[i], color=col); ax.plot([e[i]], [1.0], "o", ms=5, color=col, mec="white", mew=1.2)
Pj = f1["Response (probability matching)"]["P"]; Sj = float(score(T, Q, pi)[np.argmax(score(T, Q, pi))])
f1["closed_form_tJ"] = Pj / 2; f1["closed_form_tS"] = 1 / (2 + 4 * Sj)
for name, (v, col) in objs.items(): ax.plot([], [], "o-", color=col, ms=4, label=name)
ax.legend(frameon=False, fontsize=7, loc="lower center", handlelength=1.6)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.08); ax.set_xlabel("Posterior threshold t"); ax.set_ylabel("Value as a share of its maximum")
fig.tight_layout(); [fig.savefig(out / f"fig1_objectives.{x}") for x in ("png", "pdf")]; plt.close(fig); facts["fig1"] = f1

# ---------- Fig. 2: cut ratio rho(t) for equal and unequal spreads, and J with two peaks
cases = {"Equal spreads (d\u2032 = 2.5)": binormal(0.314, 2.5), "True alarms twice as spread (d\u2032 = 1)": binormal(0.314, 1.0, s1=2.0)}
fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.5)); grid(a); grid(b); f2 = {}
for (name, law), col in zip(cases.items(), (BLUE, ORANGE)):
    e2, T2, Q2 = sorted_law(*law); rho = e2 / (T2 / Q2)
    a.plot(e2, rho, color=col); f2[name] = dict(max_drop=float(np.max(np.maximum.accumulate(rho[::-1]) - rho[::-1])))
    if col == ORANGE:
        J = T2 * (T2 / Q2); b.plot(e2, J * 100, color=ORANGE)
        hi_ = (e2 >= 0.23) & (e2 < 0.6); loc = [len(e2) - 1, int(np.flatnonzero(hi_)[np.argmax(J[hi_])])]
        between = (e2 > e2[-1]) & (e2 < e2[loc[1]]); f2["dip_between"] = float(J[between].min() * 100); f2["lowest_posterior"] = float(e2[-1])
        b.plot([0, e2[-1]], [J[-1] * 100] * 2, color=ORANGE, linestyle=(0, (3, 2)))
        for i in loc: b.plot([e2[i]], [J[i] * 100], "o", ms=5, color=ORANGE, mec="white", mew=1.2)
        f2["peaks"] = [dict(t=float(e2[i]), J=float(J[i] * 100)) for i in loc]
a.axhline(0.5, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)))
a.text(0.99, 0.52, "\u03b5/(1+\u03b5) = 1/2", ha="right", va="bottom", color=INK2, fontsize=7)
a.text(0.50, 0.33, "Equal spreads (d\u2032 = 2.5)", color=INK, fontsize=7)
a.text(0.03, 0.70, "True-alarm scores twice as spread\n(d\u2032 = 1), starts at the lowest\nposterior 0.162", color=INK, fontsize=7)
a.set_xlim(0, 1); a.set_ylim(0, 1.02); a.set_xlabel("Posterior threshold t"); a.set_ylabel("Cut ratio \u03c1(t) = t/P(t)")
a.set_title("(a) Cut ratio", loc="left", fontsize=8, color=INK)
b.set_xlim(0, 0.6); b.set_ylim(9.0, 10.8); b.set_xlabel("Posterior threshold t"); b.set_ylabel("Answered true events per 100 alarms")
b.set_title("(b) Probability matching, wider true spread", loc="left", fontsize=8, color=INK)
pk0, pk1 = f2["peaks"]
b.text(0.08, pk0["J"] + 0.05, "Pass every alarm\n(any t \u2264 0.162)", ha="center", va="bottom", fontsize=7, color=INK)
b.annotate(f"t = {pk1['t']:.2f}", (pk1["t"], pk1["J"]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7, color=INK)
fig.tight_layout(); [fig.savefig(out / f"fig2_cut_ratio.{x}") for x in ("png", "pdf")]; plt.close(fig); facts["fig2"] = f2

# ---------- Fig. 3: posterior bands for one, two and three levels (equal weights, probability matching, kappa 0)
def bins(pi, d, nb=600):
    b0 = np.log(pi / (1 - pi)); u = np.linspace(-14, 14, 400001); ee = 1 / (1 + np.exp(-u))
    dens = pi * norm.pdf(u, b0 + d * d / 2, d) + (1 - pi) * norm.pdf(u, b0 - d * d / 2, d); dens /= dens.sum()
    o = np.argsort(-ee); ee, dens = ee[o], dens[o]; cm = np.cumsum(dens); idx = np.minimum((cm * nb).astype(int), nb - 1)
    W = np.bincount(idx, dens, nb); ET = np.bincount(idx, dens * ee, nb); k = W > 0
    return ET[k] / W[k], W[k], ee, dens
eta, w, ee, dens = bins(0.314, 2.5)
cT = np.r_[0, np.cumsum(w * eta)]; cQ = np.r_[0, np.cumsum(w)]; n = len(eta)
def blk(i, j):
    q = cQ[j] - cQ[i]; t = cT[j] - cT[i]; return np.where(q > 0, t * t / np.where(q > 0, q, 1), 0.0)
def best_cuts(K):
    I = np.arange(n + 1); f = blk(0, I); arg = [np.zeros(n + 1, int)]
    for _ in range(K - 1):
        g = np.empty(n + 1); a_ = np.empty(n + 1, int)
        for j in range(n + 1):
            v = f[:j + 1] + blk(I[:j + 1], j); a_[j] = int(np.argmax(v)); g[j] = v[a_[j]]
        f = g; arg.append(a_)
    j = int(np.argmax(f)); cuts = [j]
    for a_ in arg[:0:-1]: j = int(a_[j]); cuts.append(j)
    cuts = sorted(cuts); return cuts, float(np.max(f))
f3 = {}
fig, (top, bot) = plt.subplots(2, 1, figsize=(3.5, 3.0), gridspec_kw=dict(height_ratios=[1.3, 1]), sharex=True)
h, edges = np.histogram(ee, bins=100, range=(0, 1), weights=dens); top.fill_between(edges[:-1], h / h.max(), step="post", color=GRAY, linewidth=0)
top.set_yticks([]); top.spines["left"].set_visible(False); top.set_ylabel("Share of alarms", fontsize=7)
cols = (BLUE, ORANGE, AQUA)
for row, K in enumerate((1, 2, 3)):
    cuts, val = best_cuts(K); bounds = [0] + cuts
    lev = []
    for k in range(K):
        i, j = bounds[k], bounds[k + 1]; hi = 1.0 if i == 0 else 0.5 * (eta[i - 1] + eta[i]); lo = 0.5 * (eta[j - 1] + eta[min(j, n - 1)])
        Pk = (cT[j] - cT[i]) / (cQ[j] - cQ[i]); lev.append(dict(low=float(lo), high=float(hi), P=float(Pk), share=float(cQ[j] - cQ[i])))
        y = 2 - row; bot.barh(y, hi - lo, left=lo, height=0.62, color=cols[k], edgecolor="white", linewidth=1.5)
    lowest = lev[-1]["low"]; bot.barh(2 - row, lowest, left=0, height=0.62, color=GRID, edgecolor="white", linewidth=1.5)
    f3[f"K{K}"] = dict(levels=lev, J_per_100=100 * val)
    bot.text(-0.02, 2 - row, f"{K} level{'s' if K > 1 else ''}", ha="right", va="center", fontsize=7, color=INK)
    for L in lev[:-1]: bot.text(L["low"], 2 - row + 0.42, f"{L['low']:.2f}", ha="center", va="bottom", fontsize=6, color=INK2)
    bot.text(lowest, 2 - row + 0.42, f"{lowest:.2f}", ha="center", va="bottom", fontsize=6, color=INK2)
bot.text(0.01, -0.75, "Grey: suppressed. Numbers: band boundaries.", fontsize=6.5, color=INK2)
bot.set_yticks([]); bot.spines["left"].set_visible(False); bot.set_xlim(0, 1); bot.set_ylim(-1.0, 2.7); bot.set_xlabel("Posterior \u03b7")
fig.tight_layout(); [fig.savefig(out / f"fig3_bands.{x}") for x in ("png", "pdf")]; plt.close(fig); facts["fig3"] = f3

# ---------- Fig. 4: gain of two and three levels over one on PhysioNet, against attention cost
g = json.load(open(here / "results" / "graded_physionet_cost.json"))["folds"]
settings = [("\u03ba = 0", "kappa 0.0"), ("0.05", "kappa 0.05"), ("0.1", "kappa 0.1"), ("0.2", "kappa 0.2"), ("Same share\npassed", "budget")]
fig, ax = plt.subplots(figsize=(3.5, 2.5)); grid(ax); f4 = {}
for s_i, (lab, key) in enumerate(settings):
    one = np.array([r["net"] for r in g[f"{key} K1"]])
    for K, col, off in ((2, BLUE, -0.12), (3, ORANGE, 0.12)):
        gain = np.array([r["net"] for r in g[f"{key} K{K}"]]) - one
        q1, q3 = np.percentile(gain, [25, 75]); m = gain.mean()
        ax.plot([s_i + off] * 2, [q1, q3], color=col, linewidth=1.6, solid_capstyle="round")
        ax.plot([s_i + off], [m], "o", ms=5, color=col, mec="white", mew=1.2)
        f4[f"{key} K{K}"] = dict(mean=float(m), q1=float(q1), q3=float(q3))
ax.axhline(0, color=INK2, linewidth=0.8)
ax.set_xticks(range(len(settings))); ax.set_xticklabels([s[0] for s in settings], fontsize=7)
ax.axvline(3.5, color=GRID, linewidth=1.0); ax.set_xlabel("Attention cost \u03ba per passed alarm"); ax.set_ylabel("Gain over one level, per 100 alarms")
ax.plot([], [], "o-", color=BLUE, label="Two levels"); ax.plot([], [], "o-", color=ORANGE, label="Three levels")
ax.legend(frameon=False, fontsize=7, loc="upper right")
fig.tight_layout(); [fig.savefig(out / f"fig4_levels_cost.{x}") for x in ("png", "pdf")]; plt.close(fig); facts["fig4"] = f4
json.dump(facts, open(out / "figure_facts.json", "w"), indent=1); print(json.dumps(facts, indent=1))
