# pasc-mechsig

Analysis code for the article

> **Incremental value of mechanism-informed electronic health record features for predicting
> diagnosed post-acute sequelae of COVID-19.** Ebner et al. Manuscript; the full citation is added on
> publication.

and for the Master's thesis it grew out of, *Predicting Post-Acute Sequelae of COVID-19 from
Electronic Health Records: The Added Value of Mechanism-Based Feature Sets* (Hasso Plattner
Institute, University of Potsdam, 2026).

The study asks how much mechanism-informed prediction of post-acute sequelae of COVID-19 (PASC)
is possible from routine electronic health records. It turns three proposed mechanisms (viral
persistence or reactivation, immune dysregulation, endothelial dysfunction; Greenhalgh et al.)
into features of the OMOP Common Data Model and tests whether they improve the prediction of a
later recorded PASC diagnosis over a strong clinical comparator: a reproduction of the Antony et
al. (2023) model, extended with routine clinical data. Every comparison uses the same 100
outcome-stratified 80:20 train-test splits, in six observation windows ending by day 90 after the
index date, with a random forest and with LightGBM.

The code ran against AIR·MS, the OMOP CDM v5.3 implementation of the Mount Sinai Health System.
**This repository contains no data.** The analysis used protected health information under an
IRB-approved protocol inside the MSHS enclave, and nothing patient-level or data-derived is
released. What is here is enough for someone with that access, or with another OMOP CDM site,
to repeat the analysis. See [Data access](#data-access).

## Models compared

**Primary analysis: the strictly nested comparison.** The article's models and their names in the code:

| Article | Code | Columns | Feature selection |
|---|---|---|---|
| Reproduced baseline | configuration `baseline_antony` | the Antony et al. feature families A–E | Boruta on that set |
| Extended baseline | configuration `baseline_ext`; arm A of the nested analysis | the columns Boruta kept from the clinical candidates alone | Boruta on `baseline_ext` |
| Mechanism model | arm B of the nested analysis, for `mechsig_all` (combined feature set), `mechsig_viral`, `mechsig_immuno` or `mechsig_endo` | every column of the extended baseline, plus the accepted mechanism columns | a second Boruta run on the extended baseline's columns and the mechanism candidates; it decides on the mechanism columns only |

```
mechanism contribution (primary) = mechanism model − extended baseline = B − A
```

It is computed per split and metric, and the article reports the median of these paired differences
over the 100 splits. `scripts/run_nested.py` fits the arms and `scripts/nested_tables.py` writes the
tables. See [below](#primary-comparison-strictly-nested-incremental-analysis).

**Secondary analysis: joint selection and the matched clinical model** (Supplementary Table S14).
Boruta runs once on the clinical and mechanism candidates together. The resulting mechanism model is
compared with two clinical models:

| Model | Code | Columns |
|---|---|---|
| Mechanism model, joint selection | configuration `mechsig_*` of the main run; arm `full` of the fixed-selection comparison | the clinical and mechanism columns Boruta kept |
| Matched clinical model | arm `base` of the fixed-selection comparison | only the clinical columns of that same selection |
| Reselected clinical model | configuration `baseline_ext` | the extended baseline above |

```
mechanism − matched    = contribution with the selection held fixed   (ablation_lift)
matched − reselected   = changed selection                            (reselection)
mechanism − reselected = net effect, the sum of the two               (original_lift)
```

The names in brackets are those used in the code and its output files.

In both analyses each model gets its own median imputation and hyperparameter search on the balanced
training rows.

The clinical candidates (`baseline_ext`) are the Antony et al. families plus the routine extension
and one healthcare-engagement control, the number of visits in the year before the index date. It is
forced past the prevalence filter and Boruta into every model whose configuration contains it, which is
every model except the reproduced baseline and the `_no_eng` refits.
`mechsig_viral`, `mechsig_immuno` and `mechsig_endo` add one mechanism feature set each to
`baseline_ext`. `mechsig_all` adds all three, plus the mast-cell indicators and the multisystem
count. Three sensitivity configurations change one thing each: `_no_td` drops the temporal composites,
`_no_eng` drops the engagement control, and `mechsig_all_sym` adds the symptom proxies to `mechsig_all`.
The symptom proxies are features of respiratory and gastrointestinal symptoms and their work-up. They are
no evidence of a mechanism, so they belong to no mechanism set.

The models do not use an indicator for an index date outside the five variant waves, because it mostly
encoded follow-up time and the adoption of PASC coding, nor a post-acute encounter count, because it leaked
the outcome.

## System requirements

* **Operating system.** Linux. The analysis ran on Rocky Linux 9 (x86_64), and the GitHub Actions
  workflow runs the unit tests on Ubuntu. macOS and Windows have not been tested.
* **Python 3.12** (3.12.0 for the published run). `pyproject.toml` and `requirements.txt` pin every
  direct dependency to the version used: numpy 1.26.4, pandas 2.3.3, pyarrow 22.0.0, scipy 1.13.1,
  scikit-learn 1.8.0, Boruta 0.4.3, shap 0.49.1, LightGBM 4.6.0, statsmodels 0.14.6. Given the same
  code, data and seeds a run reproduces exactly. A different scikit-learn release can fit different
  forests, and a different scipy release can change the p-values.
* **Hardware.** No GPU or other non-standard hardware. The unit tests run on a standard desktop.
  The full analysis ran as LSF batch jobs with 16 cores each, and peak memory per job was about
  10 GB at most.
* **Database**, only for the steps marked (db): OMOP CDM v5.3 on SAP HANA through `hdbcli`.

Run time of one batch job on those nodes, from the job logs:

| Step | One job | Jobs |
|---|---|---|
| Every configuration with its own selection, 100 splits (`make model`) | 1 to 1.5 h | one per window and configuration |
| Fixed-selection comparison, random forest (`make ablation`) | about 35 min | one per window |
| Fixed-selection comparison, LightGBM (`make ablation-lgbm`) | about 7 min | one per window |
| Individual mechanism sets, LightGBM | about 15 min | one per window |
| Index-period analysis, random forest (`make period-split`) | about 35–40 min | one per window and period |
| Index-period analysis, LightGBM (`make period-split-lgbm`) | about 5 min | one per window and period |

## Installation

```bash
git clone <repository URL> pasc-mechsig && cd pasc-mechsig
conda create -n pasc python=3.12 && conda activate pasc      # or any Python 3.12 environment
pip install -e ".[hana,figures,dev]"                            # package + HANA driver + notebook + tests
cp .env.example .env                                            # only for the (db) steps: host, port, user, schema
```

A clean install of the pinned packages (`pip install -e ".[dev]"`) took about 30 seconds on the
machine used for the analysis. Allow a few minutes on a slower connection. `environment.yml`
builds the same environment with conda.

The `scripts/` also run from a plain clone without `pip install` (they add `src/` to the path
themselves), but installing is what the notebook and the tests expect.

**OMOP2OBO.** The acute-symptom family maps diagnosis codes to HPO terms through OMOP2OBO
v2.0.0 (Callahan et al., Zenodo [10.5281/zenodo.7255922](https://doi.org/10.5281/zenodo.7255922)).
Download `OMOP2OBO_v2.0.0_N3C_Enclave_CSV_concept_set_expression_items.csv` from that record
into `data/omop2obo/`.

**Database.** `pasc.db.connect()` opens an `hdbcli` connection to SAP HANA, optionally through an
SSH tunnel from a compute node, with every host, port, credential and schema read from `.env`
(`.env.example` lists the variables). The SQL names the CDM schema literally as `CDMPHI`, the
AIR·MS convention, and setting `OMOP_CDM_SCHEMA` substitutes another name into every statement at
execution time. The SQL is HANA-flavoured (`#temp` tables, `ADD_DAYS`, `TOP n`). Another engine
needs the templates in `pasc/features/signals.py`, `pasc/cohort/antony.py`,
`pasc/features/antony.py` and `pasc/features/extended.py` adapted.

## Demo

The patient data cannot be shared, so the demo is the unit-test suite. It runs on synthetic data
and needs no database:

```bash
python -m pytest                  # 103 tests, about 4 minutes with four cores
python -m pytest -m "not slow"    # 97 tests, about a minute: skips the six complete Boruta + SHAP repeats
```

Expected output is `103 passed` (plus library warnings). The times are from the machine used for the
analysis. The tests run

* one complete modelling repeat: stratified split, 1:1 undersampling, prevalence filter, Boruta,
  median imputation, grid-searched random forest and SHAP,
* the fixed-selection comparison with the random forest and with LightGBM, including the per-pair
  checks that both arms used the same patients and the same clinical columns,
* the index-period split and its paired statistics,
* the nested analysis: arm A refitted from scratch equals the main pipeline's fit, arm B keeps every
  column of arm A and adds only mechanism columns, and its tables, including the symptom-group
  withholding list read from `run_symptom_groups.py`,
* the paired Wilcoxon tests with Benjamini–Hochberg correction and the calibration measures,
* the complete feature extraction on a small synthetic OMOP database (`tests/fake_omop.py`), with one test
  per rule: units, troponin ratios, "new" diagnoses, no record after day 90, whole-word matching,
* the configuration builder, the indicator counts, and the published feature tables against the code.

## Reproducing the analyses

Run the steps in this order, because later steps read the outputs of earlier ones. `(db)` marks
the steps that query the database. Everything else runs from the cached feature matrices in
`cohort_parquets/`.

| | Analysis | Command | Output | In the article |
|---|---|---|---|---|
| 1 | (db) cohort table | `make cohort` | `cohort_parquets/combined_strict_all_patients.parquet` | |
| 2 | (db) concept check, then the feature matrices for the six windows | `make check-concepts`, then `make extract` | `cohort_parquets/enhanced_<window>_strict_*` | |
| 3 | every configuration with its own Boruta selection, 100 splits: reproduced baseline, extended baseline, mechanism models, SHAP values | `make model` | `results/main/perc97/` | Supplementary Table S9 and Fig. S1 (random forest) |
| 4 | paired differences between the configurations of step 3 | `make tests-paired` | `results/main/perc97/paired_wilcoxon_bh.csv` | Supplementary Table S9, paired differences |
| 5 | secondary comparison, mechanism against matched clinical model, random forest: the combined and the three named feature sets, and the sensitivity refits | `make ablation` | `results/ablation/perc97/` | Supplementary Table S14, through step 7 |
| 6 | the same with LightGBM for the combined feature set and its sensitivity refits, with the LightGBM reselected clinical model | `make ablation-lgbm` | `results/ablation_lgbm/perc97/` | Supplementary Table S14, through step 7 |
| 7 | mechanism, matched and reselected clinical model for both estimators, decomposed (fits nothing) | `make decomposition` | `results/ablation/perc97/decomposition/` | Supplementary Table S14 |
| 8 | secondary comparison for the three named feature sets with LightGBM | see [below](#individual-mechanism-sets-with-lightgbm) | `results/lgbm_robustness_sets/` | not in the article |
| 9 | secondary comparison inside each index period, random forest, then LightGBM; cohort and first PASC codes per period | `make period-split`, then `make period-split-lgbm` | `results/ablation/perc97/period_split/` | only the cohort and coding counts per period in the text; they need no model (`make period-split-tables`) |
| 10 | (db once) matrix, labels and joint-selection models of the exploratory subtype analysis at days 0–90 | `make symptom-groups` | `results/symptom_groups/` | input of step 13 |
| 11 | (db once) cohort characteristics and flow diagram | `make descriptives` | `results/descriptives/`, `results/paper/table_s1_cohort.csv` | Table 1, Fig. 1a, Supplementary Table S1 |
| 12 | **primary comparison**, strictly nested: mechanism model against extended baseline, both estimators, all feature sets, sensitivity refits, index periods and SHAP (needs steps 3 and 6) | `hpc/submit_nested.sh all`, then `make nested-tables`; see [below](#primary-comparison-strictly-nested-incremental-analysis) | `results/nested/perc97/`, `results/nested_lgbm/perc97/` | Fig. 2, Supplementary Fig. S2, Supplementary Tables S9 (LightGBM), S10–S13, S15 and S16; sensitivity analysis with the symptom proxies |
| 13 | nested design on the symptom groups at days 0–90 (needs step 10) | `hpc/submit_nested.sh subtypes`, then `make nested-subtypes-tables`; see [below](#nested-design-on-the-symptom-groups) | `results/nested_subtypes/` | Supplementary Table S17 |
| 14 | figures and tables of the article from the files above (fits nothing) | `make paper` | `results/paper/` | see below |

The feature definitions are in `src/pasc/features/` and are written out in
`docs/FEATURE_CODINGS_REFERENCE.md`.

Step 8 and the models of step 9 are not needed for the article. `PASC_COHORT_DIR` and `PASC_RESULTS_DIR` set
other folders for the matrices and the results; the layout below them stays the same.

The article's nested results come from these files, all written by `scripts/nested_tables.py`
(steps 12 and 13):

| In the article | File |
|---|---|
| Fig. 2, Supplementary Fig. S2, Supplementary Tables S10–S13: B − A per feature set, window, metric and estimator | `results/nested/perc97/nested_vs_baseline_rf_lgbm.csv`; medians of each arm in `nested_absolute_medians.csv` |
| Supplementary Table S9, extended baseline with LightGBM | `results/nested/perc97/nested_absolute_medians.csv` |
| Sensitivity analysis with the symptom proxies: configuration `mechsig_all_sym` | `results/nested/perc97/nested_vs_baseline_rf_lgbm.csv` |
| Captions of Supplementary Tables S11, S14 and S15: splits without a mechanism feature, clinical features Boruta would have rejected | `results/nested/perc97/nested_mech_counts_per_split.csv` |
| Supplementary Table S15: B − A per index period | `results/nested/perc97/nested_period_rf_lgbm.csv` |
| Supplementary Table S16 and the mechanism shares in the Results | `results/nested/perc97/nested_shap_top10.csv` and `nested_shap_mechanism_share.csv` |
| Supplementary Table S17 | `results/nested_subtypes/nested_subtypes_summary.csv` |

`make paper` runs these scripts:

| Script | Reads | In the article |
|---|---|---|
| `scripts/make_fig2.py` | the tables of `scripts/nested_tables.py` (step 12) | Fig. 2, Supplementary Fig. S2, Supplementary Table S11 |
| `scripts/make_fig_s1.py` | `results/main/perc97/all_iterations.csv` (step 3) | Supplementary Fig. S1 |
| `scripts/make_table_s2.py` | the feature matrices in `cohort_parquets/` (step 2). **Needs the patient-level data.** | Supplementary Table S2 |
| `scripts/make_feature_catalog.py` | the feature code only | Supplementary Tables S4–S8, Supplementary Data 1–3 |
| `scripts/make_table_s16.py` | the SHAP output of the nested run (step 12) | Supplementary Table S16 |

`make descriptives` runs `scripts/make_table_s1.py` (Supplementary Table S1 and, as a selection of its rows,
Table 1) and `scripts/make_consort.py` (Fig. 1a). The figures are LaTeX files (pgfplots).

The article reports medians, interquartile ranges and the share of positive splits, without
hypothesis tests, because the test sets of the 100 splits overlap. The Wilcoxon and
Benjamini–Hochberg columns that the scripts also write were used in the thesis.

Three targets serve the thesis only: `make lgbm` (LightGBM on the main configurations),
`make calibration` (calibration and decision curves, which the article does not report) and
`make figures` (the thesis figures, from result files only).

`make help` lists the targets, and each one is a single `python scripts/<name>.py` call that can
be run directly. On an LSF cluster, step 3 runs as one job per window with `hpc/submit_window.sh`,
steps 5 and 6 with `hpc/submit_ablation.sh`, step 8 with `hpc/submit_lgbm_sets.sh` and step 9 with
`hpc/submit_period_split.sh`. Copy `hpc/env.sh` to `hpc/env.local.sh` first and fill in the
allocation, queue and conda environment there. `hpc/env.local.sh` is git-ignored.

## How the models are fitted

### One repeat

For every window (w0-21, w0-30, w0-60, w0-90, w30-60, w60-90, in days after the COVID-19 index
date) `run_main_analysis.py` extracts every feature inside that window: the Antony et al. families A–E,
the six blocks of extended covariates, the engagement control, the 66 binary indicators of the
three mechanism feature sets, the four mast-cell indicators, the symptom proxies, the six-column laboratory summaries, the CBC-derived indices, the composites, and
the temporal-divergence composites from sub-windows that lie inside the window. The matrix is cached as
`cohort_parquets/enhanced_<window>_strict_all_patients.parquet` with a `families.json` beside it.

Each configuration is then fitted 100 times with `pasc.modeling.pipeline.run_full_pipeline`.
Repeat *i* uses seed 42 + 1000·*i* for everything random in it: the stratified 80:20 split, 1:1
undersampling of the training part, the < 1 % prevalence filter, Boruta (50 rounds, 500 trees,
depth ≤ 7, 97th shadow percentile), median imputation, and the five-fold grid search over
100/300/500 trees, depth 5/10/20/unlimited and minimum leaf 1/5/10, scored on accuracy. The
engagement control is forced past the prevalence filter and Boruta. Laboratory values, blood counts and
other numeric features without a result stay missing in the matrix, so the imputation sees the training
sample only. A column without any observed value in the training sample is dropped for that repeat. The index-date calendar
feature `f_ext_index_year_month` is withheld from modelling. Each repeat records AUROC and AUPRC on
the untouched, imbalanced test part, the features Boruta kept, the chosen settings, and exact tree
SHAP values on up to 2,000 test patients.

### Secondary comparison: the selection held fixed

This comparison is reported in Supplementary Table S14 only. The primary comparison is the
[strictly nested analysis](#primary-comparison-strictly-nested-incremental-analysis).

When Boruta runs separately for `mechsig_all` and `baseline_ext`, the difference between the two
models mixes the mechanism columns with Boruta picking *different clinical columns* when mechanism
columns are on offer. `scripts/run_mechanism_ablation.py` separates the two without touching
`results/main/`. For every window and repeat it reuses the repeat's split and balanced training
sample, takes the Boruta selection the main run saved for the mechanism configuration and fits two
models with the identical protocol (`pasc.modeling.pipeline.fit_and_evaluate`): `full`, every
selected column (the mechanism model), and `base`, the selected columns that belong to the clinical
configuration (the matched clinical model). Neither the prevalence filter nor Boruta is re-run.
The forced engagement control is in the selection and in the clinical configuration, so both arms
have it.

The `full` arm repeats the original mechanism fit column for column, so its AUROC and AUPRC must
equal the saved values. The script checks this for every repeat and aborts otherwise. Each row
carries SHA-256 hashes of the train, balanced-train and test patient IDs and the clinical-column
count, and `scripts/ablation_tests.py` re-checks from the saved tables that both arms of every pair
used identical patients and identical clinical columns. It reports, per repeat and metric, the
mechanism contribution, the changed selection and the net effect, with median, IQR, share of positive
repeats, Wilcoxon signed-rank test and Benjamini–Hochberg correction (one group of six windows per
mechanism configuration, AUROC and AUPRC separately). With the random forest,
`run_mechanism_ablation.py` also runs the comparison for the three named feature sets and the
`_no_td` and `_no_eng` refits. Their matched clinical configurations are `baseline_ext`,
`baseline_ext_no_td` and `baseline_ext_no_eng`.

### LightGBM

`make ablation-lgbm` (`run_mechanism_ablation.py --estimator lgbm`, then `ablation_tests.py
--estimator lgbm`) repeats the fixed-selection comparison for `mechsig_all`, `_no_td` and `_no_eng`
in all six windows with LightGBM 4.6.0 in place of the forest, and fits the reselected clinical
models `baseline_ext`, `_no_td` and `_no_eng` with LightGBM on their own random-forest selections.
Everything else is the random forest's: the same split seeds, the same balanced training sample,
median imputation fitted on it, and the pinned Boruta selection. Each arm is tuned independently
with 5-fold stratified CV on the balanced training rows over `learning_rate {0.02, 0.05, 0.1}` ×
`num_leaves {15, 31, 63}` × `min_child_samples {10, 20, 50}`, scored on accuracy like the forest,
with mean CV AUROC and AUPRC logged alongside. Each inner fit grows up to 2000 trees and stops
after 50 rounds without log-loss gain on its validation fold. The final model is refitted with the
rounded mean of the winning cell's best iterations (`best_iteration`). Fixed settings: `subsample`
0.8, `subsample_freq` 1, `colsample_bytree` 0.8, `deterministic=True`, `random_state` = split seed.
Every pair is checked against the random-forest pair (same test and balanced-training patients,
same clinical columns), and the run aborts on a mismatch, so the random-forest comparison must
exist first. Package versions and settings are written to `manifests/manifest_<windows>_<configs>.json`,
one per run.

### Three-arm decomposition

`make decomposition` (`scripts/decomposition_tables.py`, fits nothing) puts the three models side by
side for every split and both estimators, splits the net effect into mechanism contribution and
changed selection, and checks the identity to 1e-12 and that all three models share one test set. The main run
stores no patient IDs, so the random-forest test sets of the reselected models are recomputed from
labels and seed and compared with the hashes of the fixed-selection comparison
(`baseline_patient_check.csv`). Outputs go to `results/ablation/perc97/decomposition/`.

### Individual mechanism sets with LightGBM

The three named feature sets (`mechsig_viral`, `mechsig_immuno`, `mechsig_endo`) are
refitted with LightGBM through the same code path, grid, seeds and per-pair checks as
`mechsig_all`. They run only when named with `--configs`, so the default LightGBM run stays as
published.

```bash
hpc/submit_lgbm_sets.sh all            # LSF: regression check, then one job per window
python scripts/lgbm_sets_tables.py     # once every window has finished

# without LSF
python scripts/run_mechanism_ablation.py --estimator lgbm --configs mechsig_all --windows w0_90 \
    --out-dir results/lgbm_robustness_sets/_regression
python scripts/lgbm_sets_tables.py --regression-check
python scripts/run_mechanism_ablation.py --estimator lgbm \
    --configs mechsig_viral,mechsig_immuno,mechsig_endo --out-dir results/lgbm_robustness_sets
python scripts/lgbm_sets_tables.py
```

The regression check refits `mechsig_all` at w0-90 into `_regression/` and fails unless every AUROC
and AUPRC equals the original LightGBM run to 1e-12. With `all`, the per-window jobs start only
after it has passed. `lgbm_sets_tables.py` writes, under `results/lgbm_robustness_sets/`, the
mechanism contribution per set, window and metric with Wilcoxon and Benjamini–Hochberg, the three-arm
decomposition against the reselected clinical model, and the random-forest values next to both.

### Index-period sensitivity analysis

Supplementary Table S15 of the article is the nested analysis inside each index period
(`run_nested.py --stratum early|late`, step 12). This section describes the secondary comparison on the
same two periods.

`scripts/run_period_split.py` asks whether the mechanism contribution holds before and after U09.9 was introduced.
Patients are split by COVID-19 index date into *early* (before 1 October 2021) and *late* (on or
after it). Inside each period the secondary comparison (`mechsig_all`, mechanism against matched
clinical model) is rerun from scratch for all six windows and 100 splits. Repeat *i* uses seed
42 + 1000·*i* on the period's rows for the stratified 80:20 split and the 1:1 undersampling. The
< 1 % prevalence filter and Boruta (97th percentile, 50 rounds, 500 trees, engagement control
forced) are re-run on that balanced training sample, so the selection is *not* pinned to the main
run. On that selection the `full` arm (checked to be the fit `run_single_iteration` would make) and
the `base` arm are each fitted with their own median imputation and grid search and scored on the
period's test part. With `--estimator lgbm` the same splits and balanced samples are refitted with
LightGBM on the period's random-forest selection, and every pair is checked against the
random-forest pair. Before fitting, the script counts the cases in every training part and warns
when a period has fewer than 300.

`scripts/period_split_tables.py` (fits nothing) writes to `results/ablation/perc97/period_split/`:
`paired_wilcoxon_bh.csv` (one row per estimator × period × window: median AUROC and AUPRC of both
models, median paired difference with IQR, % of splits > 0, Wilcoxon and Benjamini–Hochberg within
estimator × period × metric over the windows), `cohort_by_stratum.csv` (patients, cases,
prevalence, days from index date to first PASC code among cases, control follow-up),
`pasc_codes_before_cutoff.csv` and `pasc_codes_by_quarter.csv` (first PASC codes before the cutoff
and per calendar quarter, whole cohort), `training_cases_per_split.csv`, and
`period_split_summary.csv`, which puts all of these except the quarterly counts in one table.

```bash
for W in w0_21 w0_30 w0_60 w0_90 w30_60 w60_90; do for S in early late; do
  hpc/submit_period_split.sh $W $S                                                     # random forest
  PASC_PERIOD_ESTIMATOR=lgbm PASC_PERIOD_WAIT_RF=1 hpc/submit_period_split.sh $W $S    # LightGBM, after it
done; done
python scripts/period_split_tables.py
```

### Primary comparison: strictly nested incremental analysis

The fixed-selection comparison holds the mechanism model's selection fixed, so its clinical model is
the clinical part of a selection made with the mechanism candidates on offer. The nested analysis
asks how much the mechanism features add to the extended clinical baseline as it stands.
`scripts/run_nested.py` fits three arms per split, on the split and balanced training sample of the
main run:

| Arm | Columns | Selection |
|---|---|---|
| A, baseline | the extended clinical baseline (`baseline_ext`, `_no_td` or `_no_eng`) | Boruta on the clinical candidates alone. Full cohort: the main run's selection, refitted and checked against the saved AUROC and AUPRC. Index periods: refitted inside the period. |
| B, nested | every column of arm A plus the accepted mechanism columns | prevalence filter and Boruta, with the same settings, seed and the forced engagement control, on arm A's columns plus the configuration's mechanism candidates. Arm A's columns stay in whatever Boruta decides. |
| C, all candidates (optional) | every column of arm A plus every mechanism candidate | none |

Each arm gets its own median imputation and grid search on the balanced training rows, and all three
are scored on the same test part. Arm B contains arm A in every split, so B − A is the incremental
value of the mechanism columns. LightGBM is fitted on the random forest's selections, as in the
LightGBM comparison. The runs cover `mechsig_all`, the three named sets, `mechsig_all_no_td`,
`mechsig_all_no_eng` and `mechsig_all_sym` in all six windows with both estimators, `mechsig_all` in the early and late
index periods, SHAP for the nested random forest of `mechsig_all`, and arm C for `mechsig_all`.
Every split is checked: selection and tuning saw only the balanced training rows and no test patient,
arm B starts with every column of arm A, and the LightGBM rows use the random forest's patients and
columns. Every window is checked to end by day 90.

```bash
hpc/submit_nested.sh smoke        # three splits of every job type at w0-90, into _smoke/
hpc/submit_nested.sh all          # LSF: every job, in priority order
python scripts/nested_tables.py   # once every job has finished
```

`scripts/nested_tables.py` fits nothing. It writes to `results/nested/perc97/` the paired B − A per
split (median, IQR, share of positive splits, Wilcoxon signed-rank, Benjamini–Hochberg over the six
windows per estimator, configuration and metric) in the columns of `mech_vs_matched_rf_lgbm.csv`
(`nested_vs_baseline_rf_lgbm.csv`, and `nested_period_rf_lgbm.csv` for the index periods), the
absolute medians of every arm, arm A's reproduction of the saved baseline, the mechanism columns
accepted per split and in at least half of the splits, and the SHAP mechanism share and top ten
features of the nested random forest.

### Nested design on the symptom groups

The exploratory subtype analysis (Supplementary Table S17) uses the same nested design in place of
joint selection: `run_nested.py --cohort subtypes --group <group>` runs arms A and B on the matrix of
`run_symptom_groups.py` (168,344 patients, every case first coded after day 90), with the group's
label, days 0–90, the random forest, Boruta at perc 97 and the 100 seeded splits of the subtype run.
The columns that restate a group's label definition are withheld from every arm; the list is read
from `run_symptom_groups.py` itself. The subtype run saved no selections, so arm A is refitted and
must reproduce that run's extended-baseline AUROC and AUPRC in every split; the jobs abort otherwise.
Arm B adds, for `mechsig_viral`, `mechsig_immuno`, `mechsig_endo` and `mechsig_all`, the mechanism
columns a second Boruta pass accepts. A split in which none is accepted has B = A.

```bash
hpc/submit_nested.sh subtypes                    # LSF: arm A per group, then arm B per group and set
python scripts/nested_tables.py --subtypes       # once every job has finished
```

The tables go to `results/nested_subtypes/`: B − A per split (`nested_subtypes_per_split.csv`), per
group and set the medians of arm A, B − A with its quartiles, the share of splits with B > A and the
splits without an accepted mechanism column (`nested_subtypes_summary.csv`, no p-values), arm A's
reproduction (`armA_subtype_reproduction.csv`) and the checks (`nested_subtypes_checks.csv`).

The mechanism candidates here differ from the main analysis in one respect. `make symptom-groups`
extracts days 0–90 only, and the temporal-divergence composites and the multisystem count need a
window that starts on or after day 30. They are therefore zero for every patient in this matrix and
cannot be selected.

### Known issues

* **One step uses the whole cohort before the split**, without the outcome: a drug ingredient becomes a
  column only if at least 1 % of the whole cohort received it in the window (`extract_acute_drugs`).
* **Clinical features of inpatients run to discharge.** `compute_acute_window` in
  `pasc/cohort/antony.py` extends the window of the clinical features (symptoms, drugs, treatment,
  severity, serology) to the discharge date when that is later than the end of the observation window, but
  never beyond day 90 after the index date. The mechanism features always end with the window.
* **SARS-CoV-2 IgG is not specific to the spike protein.** The records do not name the target of most
  tests, so `SARS_COV2_IGG_MEASURED` means any SARS-CoV-2 IgG test.

### Switches

All are environment variables, and the defaults are the published settings.

| Variable | Default | Effect |
|---|---|---|
| `PASC_REEXTRACT` | `1` | `0` skips the database and models from the cached matrices |
| `PASC_EXTRACT_ONLY` | `0` | `1` writes the matrices and stops before modelling |
| `PASC_FEATURE_WINDOWS` | all six | e.g. `0_90` or `0_21,60_90` |
| `PASC_ACTIVE_CONFIGS` | published set | comma-separated subset of the configuration names |
| `PASC_MIN_FOLLOWUP_DAYS` | `365` | follow-up a control needs to count as a confirmed negative |
| `PASC_DROP_INDEX_CALENDAR` | `1` | `0` lets the model see the index-date feature |
| `PASC_SKIP_EXISTING` | `0` | `1` resumes: configurations with an `iterations_*.csv` are skipped |
| `PASC_FAST_MODE` | `0` | `1` = 5 repeats, small Boruta, for a smoke test only |
| `ANTONY_N_JOBS` | `4` | cores for the forests |
| `PASC_COHORT_DIR`, `PASC_RESULTS_DIR` | in repo | move the cache and the outputs elsewhere |
| `OMOP_CDM_SCHEMA` | `CDMPHI` | schema substituted into the SQL at execution time |

`run_lgbm_check.py`, `run_mechanism_ablation.py`, `run_period_split.py`, `run_calibration.py` and
`run_symptom_groups.py` document their own switches in their headers. `PASC_LGBM_EXPECT`,
`PASC_ABLATION_EXPECT` and `PASC_TABLE1_EXPECT` (`"168345,2102"`) refuse to run on a cache whose
size differs from the published cohort.

### Results layout

```
results/
  main/perc97/<window>/strict/iterations_<config>.csv     one row per repeat: AUROC, AUPRC, n features, settings
  main/perc97/<window>/strict/features_<config>_RF.json   features Boruta kept, per repeat
  main/perc97/<window>/strict/shap_<config>_RF.csv        mean |SHAP| per feature, per repeat
  main/perc97/all_iterations.csv                          all of the above concatenated
  main/perc97/paired_wilcoxon_bh.csv                      paired tests (scripts/paired_tests.py)
  ablation/perc97/<window>/strict/ablation_<config>.csv   fixed-selection comparison, one row per repeat and arm
  ablation/perc97/<window>/strict/ablation_columns_<config>.json   clinical and mechanism columns per repeat
  ablation/perc97/{paired_ablation_wilcoxon_bh,ablation_decomposition,ablation_vs_original}.csv
                                                          scripts/ablation_tests.py
  ablation/perc97/decomposition/                          three-arm tables, both estimators
  ablation/perc97/period_split/                           index-period analysis: summary tables (both
                                                          estimators), <stratum>/<window>/strict/ rows
  ablation_lgbm/perc97/                                   LightGBM comparison (same layout, plus rf_crosscheck.csv
                                                          and the period_split/ rows)
  lgbm_robustness_sets/                                   individual mechanism sets with LightGBM
  lgbm_robustness/                                        run_lgbm_check.py (thesis)
  calibration/<config>/                                   predictions (patient-level), metrics, summary
  symptom_groups/                                         run_symptom_groups.py
  descriptives/                                           cohort characteristics
  extraction_checks/                                      scripts/check_concepts.py: official name and status of every concept; diagnoses the features may miss
  figures/                                                make_thesis_figures.ipynb
  paper/                                                  make paper: figures, tables and Supplementary Data of the article
  nested/perc97/<window>/strict/{armA,nested,allcand}_<config>.csv   nested analysis, one row per split and arm
  nested/perc97/period_split/<stratum>/<window>/strict/   the same inside each index period
  nested/perc97/nested_*.csv                              scripts/nested_tables.py, both estimators
  nested_lgbm/perc97/                                     LightGBM rows of the nested analysis (same layout)
  nested_subtypes/perc97/<group>/w0_90/strict/            nested design on the symptom groups, per split and arm
  nested_subtypes/nested_subtypes_*.csv                   scripts/nested_tables.py --subtypes
```

`results/` and `cohort_parquets/` must stay out of version control. The prediction files and the
cohort tables are patient-level, and even the aggregate tables are derived from protected data and
fall under the data-use agreement of the site that produced them.

## Data access

The patient-level data cannot be shared. Access requires an appointment at the Icahn School of
Medicine at Mount Sinai and inclusion on the governing IRB protocol. The article's Data
availability statement gives the details. The cohort and outcome labels were built with a data
cutoff of 28 May 2026 (`pasc.cohort.combined.DATA_CUTOFF`). Features for these patients were
extracted from AIR·MS on 24 December 2026, against OMOP CDM v5.3 with vocabulary release v5.0
(27 February 2026).

Two site-specific definitions matter before porting:

* **Outcome label.** AIR·MS has no standard mapping for ICD-10 U09.9. The label uses two
  MSHS-local non-standard concepts, `condition_concept_id` 600588 and 600589, as a U09.9 proxy
  (`pasc/cohort/antony.py`). Another site will use its own U09.9 concept.
* **Cohort entry.** A U07.1 diagnosis (concept 37311061) or a positive SARS-CoV-2 nucleic-acid
  (PCR) result. The five test concepts contain no antigen test. The positive and negative `value_as_concept_id` sets were audited against the MSHS
  extract (`pasc/features/signals.py`).

## Porting to another OMOP CDM site

1. Point `.env` at your database and set `OMOP_CDM_SCHEMA`. Replace the `hdbcli` connection in
   `pasc/db.py` if the CDM is not on HANA, and adapt the HANA SQL idioms.
2. Replace the two MSHS-local label concepts (600588, 600589) in `pasc/cohort/antony.py` with
   your site's U09.9 concept.
3. Run `make check-concepts`. It compares every concept of the feature code with your vocabulary
   release and lists recorded diagnoses that the features may miss. Source-value `LIKE` patterns (smoking, alcohol, ICU care-site names, some assays)
   are Epic/MSHS conventions and will need local equivalents.
4. Run the concept-availability audit that `run_main_analysis.py` prints in step 4 before
   modelling. It lists which analytes and indicators exist in your extract at all.
5. Leave `PASC_LGBM_EXPECT`, `PASC_ABLATION_EXPECT` and `PASC_TABLE1_EXPECT` unset and set
   `CHECK_THESIS_VALUES = False` in the figure notebook. Those checks pin the MSHS numbers.

## Repository layout

Section (§), table and figure numbers in this tree, in `make help` and in code comments refer to
the thesis.

```
pasc-mechsig/
├── src/pasc/                     the package
│   ├── config/
│   │   ├── paths.py              repository-relative directories (PASC_COHORT_DIR, PASC_RESULTS_DIR)
│   │   ├── omop.py               CDM schema name (OMOP_CDM_SCHEMA)
│   │   ├── window.py             last day any feature may use (day 90)
│   │   ├── expected_concepts.csv official name of every concept in the feature code
│   │   └── retired_conditions.csv diagnoses that are no longer standard, with the concept they stand for
│   ├── db.py                     connect(): database connection from .env, SSH tunnel, schema rewrite
│   ├── cohort/
│   │   ├── antony.py             COVID-positive base cohort, PASC label, acute window (§3.2, §3.3)
│   │   └── combined.py           follow-up, death handling, fixed data cutoff (§3.2, Table 3.1)
│   ├── features/
│   │   ├── antony.py             families A–E of the Antony et al. replication (§3.4.1)
│   │   ├── extended.py           extended covariates, engagement control, feature-matrix orchestrator (§3.4.1)
│   │   ├── indicators.py         the binary mechanism indicators of the three clusters (Tables A.1–A.3)
│   │   ├── signals.py            concept resolution and the SQL that extracts an indicator
│   │   ├── retired.py            diagnosis hierarchy that includes concepts the vocabulary has retired
│   │   ├── enhanced.py           laboratory summaries, CBC indices, composites, leakage gate,
│   │   │                         configuration builder (§3.4.2, §3.5, Table 3.2)
│   │   └── omop2obo.py           OMOP2OBO mapping of acute symptoms to HPO terms
│   ├── modeling/
│   │   ├── pipeline.py           one repeat: split, balance, prevalence filter, Boruta, imputation,
│   │   │                         grid-searched random forest, SHAP (Table 3.5)
│   │   └── calibration.py        calibration measures, recalibration, decision curves (Appendix A.3)
│   └── analysis/
│       ├── paired.py             paired Wilcoxon + Benjamini–Hochberg for every comparison (§3.8)
│       ├── ablation.py           fixed-selection comparison, LightGBM protocol, decomposition
│       ├── period.py             index-period sensitivity analysis
│       └── nested.py             strictly nested incremental analysis
├── scripts/                      entry points, in the order they are run
│   ├── build_cohort.py           (db)  cohort table
│   ├── check_concepts.py         (db)  every concept of the feature code against the vocabulary
│   ├── check_diagnosis_names.py  (db)  search by name for diagnoses the features miss (called by check_concepts.py)
│   ├── run_main_analysis.py      (db)  every configuration × 6 windows × 100 repeats
│   ├── paired_tests.py                 own-selection paired tests (thesis)
│   ├── run_lgbm_check.py               LightGBM on the main configurations (thesis)
│   ├── make_lgbm_table.py              its table (thesis Table B.5)
│   ├── run_mechanism_ablation.py       fixed-selection comparison, random forest or LightGBM
│   ├── ablation_tests.py               its paired statistics and decomposition
│   ├── decomposition_tables.py         three-arm tables for both estimators
│   ├── lgbm_sets_tables.py             individual mechanism sets with LightGBM: regression check, tables
│   ├── run_period_split.py             fixed-selection comparison refitted inside each index period
│   ├── period_split_tables.py          its paired statistics, cohort per period, first PASC codes per quarter
│   ├── run_nested.py                   strictly nested incremental analysis, random forest or LightGBM;
│   │                                   --cohort subtypes: the symptom groups
│   ├── nested_tables.py                its paired statistics, selections and SHAP
│   ├── run_calibration.py              calibration and predictions at w0-90
│   ├── run_symptom_groups.py     (db)  symptom-group models
│   ├── make_table1.py            (db)  cohort characteristics
│   ├── make_consort.py                 flow diagram
│   ├── make_table_s1.py          (data) article Supplementary Table S1 and Table 1
│   ├── make_fig2.py                    article Fig. 2, Supplementary Fig. S2 and Table S11
│   ├── make_fig_s1.py                  article Supplementary Fig. S1
│   ├── make_table_s2.py          (data) article Supplementary Table S2, from the patient-level matrices
│   ├── make_feature_catalog.py         article Supplementary Tables S4–S8 and Supplementary Data 1–3, from the code
│   └── make_table_s16.py               article Supplementary Table S16
├── notebooks/make_thesis_figures.ipynb   thesis figures and appendix tables, from result files only
├── hpc/                          LSF submit scripts for the per-window jobs
├── tests/                        unit tests on synthetic data, no database
├── docs/FEATURE_CODINGS_REFERENCE.md     every concept ID, LOINC code, RxNorm ingredient, SNOMED ancestor
│                                         and source-value pattern the pipeline uses
├── data/omop2obo/                place the OMOP2OBO mapping file here (see Installation)
├── cohort_parquets/              created at run time: cohort table and cached feature matrices (git-ignored)
└── results/                      created at run time: every output (git-ignored)
```

## Tests and continuous integration

`make test` runs the unit tests (see [Demo](#demo)), `make lint` runs ruff, and the GitHub Actions
workflow does both on every push. None of the tests touch a database.

## Provenance and scope

This is a cleaned release of the thesis repository. Exploratory tracks that neither the thesis nor
the article reports (a confounder-pruning and leave-one-family-out analysis,
treatment-guideline-concordance features, a survival model, temporal cross-validation, an
inpatient-only sensitivity run) and the notebooks in which the feature definitions were first
developed were removed. The feature definitions themselves live in `pasc/features/`. Optional
feature families that are empty in the published configuration (`lab_trajectories`,
`temporal_trends`, `cross_window_summaries`) and the `relaxed` cohort mode remain in
`pasc/features/enhanced.py` and `pasc/cohort/combined.py` but are not used by any entry point.

Reporting of the article follows TRIPOD+AI and RECORD. The completed checklists of the thesis are
its Appendix A.6.

## Citation

If you use this code, please cite the article (title above). The full citation and DOI are added on
publication. The article names the commit that produced its results; the tag `paper1-nested-v1` marks an
earlier state of the code. The DOI of an archived release is added here once there is one. Until the article
is published, `CITATION.cff` gives the citation of the thesis.

## License

MIT, see [LICENSE](LICENSE). The licence covers the code in this repository. It contains no
data, and the OMOP2OBO mapping file is downloaded separately under its own terms.
