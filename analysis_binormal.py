"""Where the three criteria put the operating point on a binormal ROC.
Output: results/binormal_optima.csv and results/binormal_optima.png."""
import csv, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from alarm_info import theory as T

here = pathlib.Path(__file__).resolve().parent
rows = []
pis = [0.1, 0.2, 157 / 500, 0.5]
ds = np.round(np.arange(0.5, 4.01, 0.25), 2)
for pi in pis:
    for d in ds:
        opt = T.binormal_optima(pi, d, gamma=1.0, n=40001)
        for crit, o in opt.items():
            rows.append(dict(pi=round(pi, 3), d=d, criterion=crit, f=round(o["f"], 4), s=round(o["s"], 4),
                             ppv=round(o["ppv"], 4), score=round(o["score"], 4), mi=round(o["mi"], 4),
                             J=round(o["J"], 4)))
with open(here / "results" / "binormal_optima.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
pi = 157 / 500
for crit, c in [("challenge_score", "C0"), ("mutual_information", "C1"), ("effective_sensitivity", "C2")]:
    sub = [r for r in rows if abs(r["pi"] - round(pi, 3)) < 1e-9 and r["criterion"] == crit]
    dd = [r["d"] for r in sub]
    ax[0].plot(dd, [r["s"] for r in sub], c, label=crit.replace("_", " "))
    ax[0].plot(dd, [r["f"] for r in sub], c + "--")
    ax[1].plot(dd, [r["ppv"] for r in sub], c)
    ax[2].plot(dd, [r["J"] for r in sub], c)
ax[2].axhline(pi, color="gray", lw=0.8, ls=":")
ax[0].set_title("pass rates at optimum (solid s, dashed f)"); ax[1].set_title("PPV at optimum")
ax[2].set_title("effective sensitivity s*PPV (dotted: no suppression)")
for a in ax: a.set_xlabel("binormal separation d'")
ax[0].legend(fontsize=8); fig.suptitle("prior pi = 157/500 (2015 Challenge test set)")
fig.tight_layout(); fig.savefig(here / "results" / "binormal_optima.png", dpi=130)
for r in rows:
    if abs(r["pi"] - round(pi, 3)) < 1e-9 and r["d"] in (1.0, 2.0, 3.0):
        print(r)
