"""Apply the alarm channel measures to the operating points the top 2015
Challenge entries published for the hidden test set.

Source: Clifford et al., "False alarm reduction in critical care", Physiol Meas
37(8) E5-E23, 2016, Table 1 (test set: 157 true, 343 false alarms) and Table 3
(TPR/TNR per entry, rounded to whole percent in that table, so derived values
carry rounding error of about +/-0.5 points in s and f).
Output: results/published_points.csv and a printed table.
"""
import csv, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from alarm_info import theory as T

PI = 157 / 500  # true alarms in hidden test set, Table 1
ENTRIES = {  # name: (realtime TPR, TNR), (retrospective TPR, TNR), Table 3
    "Plesinger et al.": ((0.93, 0.87), (0.95, 0.88)),
    "Krasteva et al.": ((0.92, 0.87), (0.93, 0.88)),
    "Kalidas and Tamil": ((0.94, 0.82), (0.94, 0.86)),
    "Fallet et al.": ((0.95, 0.76), (0.99, 0.80)),
    "Hoog Antink et al.": ((0.95, 0.78), (0.93, 0.76)),
    "Eerikäinen et al.": ((0.93, 0.80), (0.95, 0.83)),
}
rows = []
def add(name, event, s, tnr):
    f = 1 - tnr
    p = float(T.ppv(PI, s, f))
    rows.append(dict(entry=name, event=event, TPR=s, TNR=tnr,
        score=round(100 * float(T.challenge_score(PI, s, f)), 2),
        PPV=round(p, 3),
        bits_per_passed_alarm=round(float(T.bits_per_passed_alarm(PI, s, f)), 3),
        MI_bits_per_alarm=round(float(T.mutual_information(PI, s, f)), 3),
        J_prob_matching=round(float(T.effective_sensitivity(PI, s, f, 1.0)), 3),
        wasted_per_100_alarms=round(100 * float(T.wasted_responses(PI, s, f, 1.0)), 1),
        cost_ratio_where_J_is_flat=round(float(T.implied_cost_ratio_effective(p, 1.0)), 2)))
# monitor alone: every alarm passed
add("No suppression (monitor alone)", "both", 1.0, 0.0)
for name, (rt, retro) in ENTRIES.items():
    add(name, "real-time", *rt)
    add(name, "retrospective", *retro)
out = pathlib.Path(__file__).resolve().parent / "results" / "published_points.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
print("upper bound on bits per passed alarm, log2(1/pi) =", round(np.log2(1 / PI), 3))
print("prior entropy H(pi) =", round(float(T.h2(PI)), 3))
