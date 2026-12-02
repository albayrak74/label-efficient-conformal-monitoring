# Label-efficient monitoring of conformal prediction intervals

Code and per-batch results for the manuscript

> Albayrak M. Label-efficient monitoring of conformal prediction intervals for machine learning regression under distribution shift.

The repository holds the scripts that run the experiments, the raw per-batch result files (43 designs, 13 620 evaluations) and the summary tables.

**Note.** `results/tables/all_batches_v5.csv` is stored compressed (`all_batches_v5.csv.gz`); run `gunzip results/tables/all_batches_v5.csv.gz` before `protocols.py`.

## Contents

```
code/run_monitor.py : runs one design and writes results/raw/<design>.csv
    python run_monitor.py ctr <OpenML task id>   (the 35 task ids are in tids.txt)
    python run_monitor.py bike | pm25 | metro | seoul | cal | kings | beijing_ms | appliances
  For every seed it fits the boosted and neural models, builds the six conformal procedures at the 0.90 and 0.95 targets and, for every batch,
  records the observed coverage, the four label-free forecasts, the disagreement ratio, the audits (20 and 50 labels, 300 draws),
  label-free recalibration and audit-based recalibration. beijing_ms (OpenML 42933) holds out six monitoring sites; appliances uses the
  UCI Appliances Energy Prediction file energydata_complete.csv (data set 374), which must be placed in ../../data/.
results/raw/        : one CSV per design (43 files, 13 620 rows in total).
code/new_analyses.py: adds the two new designs to the batch table, computes the level of the exact audit under sampling without replacement
  and simulates the sequential betting audit (budgets 20, 50, 100; 300 draws per batch); writes results/tables/all_batches_v5.csv.
code/protocols.py   : label-budget protocols (Section 3.4 and 4.6, Table 10, Fig. 7) and the audit level for every audit size up to 400.
code/final_tables.py: summary tables (results/tables/T2-T8) and statistics; code/stats_ci.py: bootstrap intervals, Holm-corrected tests and
  audit-size power (T9); code/make_tables.py: tables of the paper; code/figures.py: Figs. 1-6 and 8 (python figures.py en).
Reproducing the tables and figures from the raw files (tested in a clean copy of this folder; run from code/):
  1. python build_batches.py            -> results/tables/batches_rebuilt.csv (identical to all_batches_v5.csv up to row order)
  2. copy results/tables/batches_rebuilt.csv to code/v4_all.csv
  3. python final_tables.py; python stats_ci.py; python make_tables.py; python figures.py en   -> code/paper/tab, code/paper/fig_en
  4. python protocols.py                -> results/tables/T11_*.csv, T12_protocol_robustness.csv (targets, pooled streams, online variant) and code/paper/fig_en/Fig7_protocols.png (uses all_batches_v5.csv,
     which also holds the simulated sequential audits s20-s100 written by new_analyses.py)
results/tables/ holds the summary tables; the per-batch table with flags (all_batches.csv) is written by final_tables.py to code/paper/tab/.
Column names: true = observed coverage; f_dr, f_cell, f_dis, f_2d = density-ratio, difficulty, disagreement and joint forecasts; disr = disagreement ratio;
a20, a50 = share of exact-audit draws that rejected; s20, s50 = share of sequential-audit draws that rejected, u20, u50 = mean labels it used;
rc_* / rc2_* = label-free recalibration with difficulty / joint cells; ar20_*, ar50_* = audit-based recalibration.
In the result files, type = controlled denotes all benchmark batches (exchangeable, feature tail and high noise); the paper calls this set the benchmark.
Run with OMP_NUM_THREADS=1 when several designs are run in parallel. Data are downloaded from OpenML at run time (except the appliances file).
Requirements: Python 3.13, scikit-learn 1.9, PyTorch 2.15, openml, pandas, scipy, matplotlib
```

## Contact

Mehmet Albayrak, Isparta University of Applied Sciences, Türkiye (mehmetalbayrak@isparta.edu.tr)
