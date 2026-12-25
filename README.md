# What an ICU alarm tells: code for three papers

Code and results behind three manuscripts on ICU arrhythmia false-alarm suppression:

1. **TBME paper:** "How much does an ICU alarm tell? An information-theoretic account of false-alarm suppression" (IEEE Transactions on Biomedical Engineering).
2. **TSP paper:** "Posterior thresholds and priority levels for alarms whose listener tracks reliability" (IEEE Transactions on Signal Processing).
3. **Letter:** "Adaptive alarm suppression for a listener whose trust learns" (IEEE Control Systems Letters).

All data used are public: the training set of the 2015 PhysioNet/Computing in Cardiology Challenge. No other data are used.

## Setup

Python 3.9 or newer.

```
python3 -m pip install -r requirements.txt
```

The checks below were rerun from this folder on Dec 25, 2026 with Python 3.13, numpy 2.5, scipy 1.18, scikit-learn 1.10, matplotlib 3.11 and wfdb 6.3, and reproduced the stored results exactly.

## Quick check (no download)

```
python3 tests/test_theory.py
cd tsp && python3 check_theorems.py && python3 make_figures.py
```

`results/physionet2015_features.npz` (the feature table) and `results/physionet2015_ALARMS.csv` (the alarm labels) are included, so every PhysioNet result except feature extraction can be rerun without downloading the records.

## Full run from the raw records

```
python3 run_alarm_experiment.py            # downloads training.zip (about 323 MB) and runs everything for paper 1
python3 run_alarm_experiment.py --quick    # first 60 records only
```

Or, with the data already downloaded:

```
wget -r -N -c -np https://physionet.org/files/challenge-2015/1.0.0/
python3 run_physionet2015.py --data physionet.org/files/challenge-2015/1.0.0/training
python3 analysis_paired.py   --data physionet.org/files/challenge-2015/1.0.0/training
```

`analysis_paired.py` reads the cached feature table when it is present; the `--data` folder then needs only its `RECORDS` and `ALARMS` files.

## What each file reproduces

Paper 1 (TBME), top folder:

| File | Reproduces | Output |
| --- | --- | --- |
| `alarm_info/theory.py` | Channel model, Challenge score, mutual information, effective sensitivity, optimum conditions and implied cost ratios | library |
| `tests/test_theory.py` | Checks each optimum condition against a numerical optimum on random binormal ROC curves | console |
| `analysis_binormal.py` | Binormal operating points of each criterion | `results/binormal_optima.csv`, `.png` |
| `analysis_published_points.py` | Measures applied to the top Challenge entries' published operating points | `results/published_points.csv` |
| `alarm_info/features.py`, `run_physionet2015.py` | Nested cross-validated experiment on the 750 training records | `results/physionet2015_run1/` |
| `analysis_paired.py` | Paired bootstrap comparison of the three thresholds over five cross-validation seeds | `results/physionet2015_paired*.csv`, `.json` |
| `run_alarm_experiment.py` | The same pipeline in one file, with the download | `alarm_results/` and `alarm_results.zip` |

Paper 2 (TSP), folder `tsp/`:

| File | Reproduces | Output |
| --- | --- | --- |
| `posterior.py` | Objectives as functions of the posterior; response curves | library |
| `check_theorems.py` | Threshold and level results on binormal mixtures | `results/theorem_checks.json` |
| `uniqueness3.py`, `uniqueness4.py`, `uniqueness5.py`, `uniqueness_physionet.py` | Uniqueness condition, its converse and the size of second peaks | `results/uniqueness*.json` |
| `binormal_proof_check.py` | Inequalities used in the binormal (bell-shaped) case | `results/binormal_proof_check.json` |
| `graded.py` | Priority levels as posterior bands; exhaustive search against band rules | `results/graded.json` |
| `order_search.py`, `order_search2.py`, `order_check.py` | Order of priority levels and its counterexamples | `results/order_*.json` |
| `physionet_shared_trust.py`, `physionet_fixed_point_check.py` | Shared, per-type and score thresholds on the Challenge records | `results/physionet_*.json` |
| `graded_physionet.py`, `graded_physionet_cost.py`, `graded_physionet_curves.py` | One, two and three levels on the Challenge records; attention cost; other response curves | `results/graded_physionet*.json` |
| `make_figures.py` | Figs. 1 to 4 | `figures/`, `figures/figure_facts.json` |

Paper 3 (letter), folder `tsp/`:

| File | Reproduces | Output |
| --- | --- | --- |
| `dynamics.py` | Trust as a running average; adaptive threshold; mean dynamics | library |
| `check_dynamics.py`, `dyn_extra.py` | Convergence without cycling, and the two-step cycle beyond the stated step size | `results/dynamics_checks.json`, `dynamics_extra.json` |
| `dyn_trap.py` | Trap at the lower of two peaks, and the committed threshold that removes it | `results/dynamics_trap.json` |
| `uneven.py` | Uneven trust updating: rest point, best threshold, naive and corrected adaptive rules | `results/uneven_trust.json` |

Run each script in `tsp/` from inside that folder. The scripts in `tsp/` that use the Challenge records read `../results/physionet2015_features.npz` and `../results/physionet2015_ALARMS.csv`.

## Data and licences

The code is under the MIT licence (see `LICENSE`).

The data are the 2015 PhysioNet/Computing in Cardiology Challenge training set, version 1.0.0, open access under the Open Data Commons Attribution License v1.0 (https://physionet.org/content/challenge-2015/1.0.0/). The included feature table and label file are derived from it. If you use them, cite:

- G. D. Clifford et al., "The PhysioNet/Computing in Cardiology Challenge 2015: reducing false arrhythmia alarms in the ICU," Computing in Cardiology, pp. 273-276, 2015.
- T. Pollard et al., "PhysioNet as a global platform for biomedical research," Nature Health, vol. 1, no. 8, pp. 792-795, 2026, doi:10.1038/s44360-026-00096-z (PhysioNet's standard citation, as the dataset page gives it).

## Citing this code

Please cite the paper whose result you use (citations to be added when the papers are accepted).
