# Monitoring conformal regression intervals with a label budget

Code and per-batch results for a study of label-budgeted monitoring of conformal regression intervals under distribution shift (manuscript under review; the reference will be added on publication).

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
  It is kept as a record of how that table was built: it reads intermediate files of the original run (tables/, results_new/) that are not
  part of this repository, so it is not needed for, and not run in, the steps below; its output is provided.
code/protocols.py   : label-budget protocols (Section 3.4 and 4.6, Table 7, Fig. 7) and the audit level for every audit size up to 400.
code/final_tables.py: summary tables (results/tables/T2-T8) and statistics; code/stats_ci.py: bootstrap intervals, Holm-corrected tests and
  audit-size power (T9); code/make_tables.py: tables of the paper; code/figures.py: Figs. 1-6 and 9 (python figures.py en; the decision flow, Fig. 9 of the paper, is written as Fig7.png).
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

## Comparison with alternative monitors (Section 4.7, Table 9 and Table S4 of Online Resource 1, Fig. 8)

```
code/compare.py       : re-runs every design for the three procedures on gradient boosting with the same splits, seeds and models
                        (the random generator is advanced exactly as in run_monitor.py) and keeps point-level information for
                        - a learned error estimator (classifier of the miss indicator trained on the calibration sample),
                        - a prediction-powered audit (m uniform labels + predicted misses on the whole batch, one-sided z-test),
                        - an importance-sampled betting audit (defensive proposal, Horvitz-Thompson increments, Ville threshold 20).
    python compare.py ctr <OpenML task id> | bike | pm25 | metro | seoul | cal | kings | beijing_ms | appliances
                        -> results/compare/<design>.csv (43 files, 6810 rows). Takes about 20 minutes on two CPU cores.
code/compare_tables.py: A: planned exact audit (80% power at a five-point loss: 270 labels at 0.90, 169 at 0.95) and the labels an
                           exact audit of every batch needs to match the reallocating protocol -> results/tables/T13*.csv/.json
                        B: reproducibility check against results/raw (coverage, joint forecast and disagreement ratio agree to 3e-13),
                           forecast comparison (T14) and audit comparison (T15) -> results/tables/T14_*, T15_*, compare_batches.csv
                        C: earlier comparison of all ways of spending labels on the same batches -> results/tables/T16_all_protocols_hgb.csv
    python compare_tables.py A; python compare_tables.py B; python compare_tables.py C
code/fig9_compare.py  : Fig. 8 of the paper -> code/paper/fig_en/Fig9_compare.png
```
The ARFF file of OpenML data set 46297 (Seoul bike sharing) is no longer served by OpenML (HTTP 404); compare.py reads the identical
parquet copy https://data.openml.org/datasets/0004/46297/dataset_46297.pq placed in ../../data/seoul_46297.pq.

## Further comparisons: calibrated estimator, PPI++, hybrid protocol, disjoint streams (Sections 3.4, 3.6, 4.6, 4.7; Tables 7-9, Table S4, Fig. 8)

```
code/compare2.py       : re-runs the designs for the three procedures on gradient boosting (same splits and seeds as compare.py) and adds
                         - the learned error estimator with cross-fitted isotonic calibration (CalibratedClassifierCV, cv = 5),
                         - power-tuned prediction-powered audits (PPI++) with the calibrated and the cell-based predictors of misses,
                         - the importance-sampled betting audit with the cell-based proposal and bet cap 0.9/alpha (m = 20 and 50),
                         - for the 19 CTR23 tasks with a test part of at least 1000 points, disjoint streams of ten batches with
                           1 or 2 feature-tail batches or 1, 3 or 5 high-noise batches in ten (two streams per setting and seed).
    python compare2.py ctr <OpenML task id> | bike | pm25 | metro | seoul | cal | kings | beijing_ms | appliances
                         -> results/compare2/<design>.csv and results/compare2/streams_ctr_<id>.csv
code/hybrid.py         : hybrid protocol (every quiet batch audited with 5, 10 or 15 labels, rest reallocated) -> results/tables/T17_hybrid.csv
code/compare2_tables.py: T17b (hybrid, HGB and all procedures), T18 (calibrated estimator, Table S4), T19 (all ways of spending labels,
                         Table 9), T20 (disjoint streams, Table 8), T21 (cluster bootstrap over tasks/data sets), T22 (false alarms on
                         batches whose coverage reached the target), T23 (failing batches per loss band), T24 (batches with N >= 200)
    python hybrid.py; python compare2_tables.py; python fig9_compare.py
```
## Third round: test martingales, prediction-powered audits inside the protocol, Proposition 2 (Sections 3.4, 3.8, 4.6, 4.7; Table 9)

```
code/compare3.py       : re-runs the designs for the three procedures on gradient boosting (same splits, seeds and models) and records
                         - an unweighted conformal test martingale on the audit labels (m = 20, 50; mixture of power calibrators, alarm at 20),
                         - a weighted conformal test martingale in the manner of WATCH (likelihood ratio batch/calibration from a domain
                           classifier on the unlabelled inputs, one weight function per batch),
                         - the power-tuned prediction-powered audit with cell-based predictions and the simulated exact audit for
                           5 to 400 labels (used inside the hybrid protocol).
    python compare3.py ctr <OpenML task id> | bike | pm25 | metro | seoul | cal | kings | beijing_ms | appliances
                         -> results/compare3/<design>.csv (43 files, 6810 rows; about 35 minutes on two CPU cores)
code/compare3_tables.py: T26 (test martingales against the exact audit), T27 (prediction-powered audits inside the hybrid protocol)
code/prop2.py          : Proposition 2: break-even sensitivity of the warning and plug-in prediction of the gain of the hybrid protocol
                         against the observed gain -> results/tables/T25_prop2.csv
    gunzip -k results/tables/compare_batches.csv.gz; python compare3_tables.py; python prop2.py
```

## Fourth round: out-of-sample check of Proposition 2 (Section 4.6)

```
code/prop2_holdout.py  : estimates s, the mean labels of a flagged failing batch and the power curve on one half of the batches
                         (split by seed, 0/2/4 against 1/3, or by alternate data sets) and compares the predicted gain of the
                         hybrid protocol with the gain observed on the other half, in both directions -> results/tables/T28_prop2_holdout.csv
    gunzip -k results/tables/all_batches_v5.csv.gz; python prop2_holdout.py
```
Exact package versions are listed in requirements.txt.

## Tables of the paper and the files that hold them

```
Table 4  (coverage and failing batches, 0.90)        results/tables/T2_coverage_90.csv   (0.95: T2_coverage_95.csv)
Table 5  (forecast error, 0.90)                      results/tables/T3_mae_90.csv        (0.95: T3_mae_95.csv)
Table 6  (ranking and flagging, 0.90)                results/tables/T4_detection_90.csv  (0.95: T4_detection_95.csv)
Table 7  (label-budget protocols incl. hybrid)       results/tables/T11_protocols_equal_budget.csv, T17_hybrid.csv
Table 8  (disjoint ten-batch streams)                results/tables/T20_disjoint_streams.csv
Table 9  (ways of spending labels, same batches)     results/tables/T19_audits_round2.csv, T26_test_martingales.csv, T27_ppi_in_protocol.csv
Table S1 (threshold sensitivity, audit size)         results/tables/T8_sensitivity.csv, T9_audit_size.csv
Table S2 (real data sets)                            results/tables/T5_realsets_90.csv   (0.95: T5_realsets_95.csv)
Table S3 (repair of flagged batches)                 results/tables/T6_repair_90.csv     (0.95: T6_repair_95.csv)
Table S4 (calibrated learned error estimator)        results/tables/T18_forecast_calibrated.csv
Proposition 2 (in-sample and out-of-sample checks)   results/tables/T25_prop2.csv, T28_prop2_holdout.csv
```
Tables 1-3 and 10 of the paper are descriptive and are not computed. Tables S1-S4 are given in Online Resource 1 of the paper.

## Licence

MIT (see LICENSE).

## Contact

Mehmet Albayrak, Isparta University of Applied Sciences, Türkiye (mehmetalbayrak@isparta.edu.tr)
