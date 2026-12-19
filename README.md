# Path-Weighted Delay Score (PWDS)

Source code for **Activity-Level Delay Evaluation of Resource-Constrained Project Schedules: A Comparative Assessment of Path-Based Weighting**.

This package evaluates resource-feasible RCPSP schedules against the precedence-only CPM earliest-start reference. It contains the complete scheduling and numerical analysis workflow for 1,440 PSPLIB instances (J30, J60, J90), 39 priority-rule configurations and two schedule generation schemes (112,320 schedule evaluations).

## Files

| File | Purpose |
| --- | --- |
| `run_analysis.py` | One entry point for the complete experiment or a single-instance example. |
| `scheduling.py` | PSPLIB parsing, CPM, all 39 priority configurations, SSGS, PSGS, independent feasibility checks and benchmark comparisons. |
| `displacement.py` | Exact path factor, activity weights, PWDS and comparators, propagated/local decomposition, relative scores, concentration and project descriptors. Start with `evaluate_example()` for the main equations. |
| `analysis.py` | Within-instance ranks, comparable-makespan schedule pairs, examples, grouped Ridge and histogram gradient boosting, bootstrap, sign-flip and Holm-adjusted comparisons. |
| `reporting.py` | Exports Tables 1–7, electronic supplementary Tables S1–S3 and numerical Figures 2–4. |
| `data/` | Fixed reference makespans, published aggregate benchmark totals, input checksums; place the three PSPLIB archives here. |
| `expected_results/` | Saved numerical summaries and publication tables for comparison. These are not substituted for the computed results. |
| `tests/` | Small-network and J3038_9 numerical regression checks. |

## Installation and inputs

Use Python 3.13.5 with the package versions in `requirements.txt` (the environment used for the package verification). From the extracted repository folder:

```bash
python -m pip install -r requirements.txt
```

The study uses the PSPLIB single-mode benchmark sets (Kolisch and Sprecher, 1997, https://www.om-db.wi.tum.de/psplib/data.php). Place the exact study input archives in `data/`:

```
data/j30_sm_dataset.zip
data/j60_sm_dataset.zip
data/j90_sm_dataset.zip
```

The companion benchmark archive, if provided, contains these three files in the correct folder. Extract it into this repository folder. Otherwise, obtain the corresponding benchmark files from PSPLIB and use the study's input snapshot. The archive and reference CSV SHA-256 checksums in `data/input_checksums.json` identify the exact inputs; repackaging an archive changes its checksum even if its instance contents are unchanged. The reference snapshot distinguishes proven optima from best-known upper bounds (1,237 and 203 instances, respectively). Published comparison totals for LFT, LST and MTS are included in `data/published_makespans.csv` (Luo et al., 2026, Tables 13, 15 and 17).

## Quick example

```bash
python run_analysis.py --example
```

The default example evaluates J3038_9 using RSM-A and SSGS. It prints the makespan, CPM duration, all ten weighted scores and components, and activity-level contributions as JSON. Expected values: makespan 63, PWDS 4.7711977256, propagated PWDS 3.5639846470, local PWDS 1.2072130786. To evaluate another rule or an individual `.sm` file:

```bash
python run_analysis.py --example --rule LPF --scheme SSGS
python run_analysis.py --example path/to/instance.sm --rule LFT --scheme PSGS
```

The core weight and displacement equations are shown with manuscript equation references in `evaluate_example()` in `displacement.py`. All nine main weighting specifications and the dummy-inclusive sensitivity are implemented. Contribution shares are stored as fractions; relative WDS is stored as a percentage. Shares for a zero total score are undefined (JSON null or CSV missing values).

## Complete experiment

```bash
python run_analysis.py
```

All computations run automatically in dependency order. By default, generated results are written to `results/` and the grouped regression uses four workers. For example, `python run_analysis.py --jobs 2 --output results_new` uses two workers and a different output folder. Use a new folder for a complete run. Do not disable Python assertions. The program retains intermediate numeric results so the experiment can be inspected without repeating schedule generation or model fitting. Allow sufficient disk space for activity records, schedule archives and regression predictions.

If a task needs to be repeated, use its descriptive name after the preceding outputs are available:

```bash
python run_analysis.py --step scheduling
python run_analysis.py --step displacement
python run_analysis.py --step ranking
python run_analysis.py --step regression
python run_analysis.py --step reporting
```

Each task uses outputs from its prerequisites. Regression checkpoints are tied to the input dataset checksum. For a different dataset or code changes, use a new output folder to avoid mixing results. The full experiment is designed for the exact fixed 1,440-instance study, not an arbitrary subset; the example command is the appropriate entry point for a single instance.

### Outputs

- `results/schedules/` and `results/schedules.zip`: schedule metrics, activity-level timing, CPM data and priority-rule definitions. The root results folder also contains verification results, unique-schedule counts, benchmark comparisons and verified ARD.
- `results/path_weights/`, `results/weights/`, `results/displacement/`: path-factor evidence, raw and normalized weights, weighted-delay scores, decomposition, concentration and the merged statistical dataset.
- `results/ranking/`: within-instance ranking and pair analyses, mean rank data for Figure 2, bootstrap results and worked-example profiles.
- `results/regression/`: five-fold held-out predictions, performance, paired comparisons, interactions, reduced-configuration and distinct-schedule sensitivity.
- `results/publication/`: Tables 1–7 (CSV), supplementary Tables S1–S3 (CSV panels), table notes and numerical Figures 2–4 (PDF, PNG, TIFF). Figure 1 is a conceptual workflow prepared separately. The Figure 2 script provides a reproducible Python plot; the manuscript may use an OriginPro rendering of the same mean-rank data. Figure 5 is not part of the manuscript output.

## Scientific settings

- RAN priority seed: 42; ties resolved by activity ID.
- Path adjustment: exact counts of distinct real predecessor segments, with independent enumeration; dummy-inclusive sensitivity retained separately.
- Ranking and pair analyses: average ranks on scores rounded to 10 decimals; score differentiation and tied-minimum tolerance 1e-10; activity-level weight comparison uses 12-decimal rounding. Near-equal makespans use positive relative difference of at most 1%, with a 2% sensitivity.
- Regression: fixed five project-grouped folds stratified by benchmark set, seed 20261214; Ridge alpha 1, Cholesky solver; histogram gradient boosting, 60 iterations, learning rate 0.1, 15 leaves, minimum 30 samples per leaf, L2 regularization 1, no early stopping. Training-fold preprocessing only. Bootstrap: 2,000 project-cluster replicates; paired sign-flip: 10,000 replications with Holm adjustment.
- Regression is retrospective association, not prospective schedule prediction. No external engineering outcome validation is claimed.

## Verification

```bash
python tests/test_pwds.py
```

The tests use a small directed acyclic network and J3038_9. `TEST_REPORT.txt` documents the additional checks performed for this package. The complete end-to-end experiment has not been rerun in this packaging environment. Runtime depends on the machine and software; timing columns are not expected to match exactly.


