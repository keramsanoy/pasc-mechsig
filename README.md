# pasc-mechsig

Analysis code for the Master's thesis **Predicting Post-Acute Sequelae of COVID-19 from
Electronic Health Records: The Added Value of Mechanism-Based Feature Sets** (Hasso Plattner
Institute, University of Potsdam, 2026).

The study asks whether the three-cluster mechanism framework of Greenhalgh et al. (viral
persistence, immunoinflammatory dysregulation, endothelial dysfunction) improves the prediction
of a post-acute COVID-19 diagnosis when the mechanisms are operationalised as features of the
OMOP Common Data Model. The reference is an independent re-implementation of the Antony et al.
(2023) acute-phase model and its extension with routinely collected covariates; a second
question is whether any gain depends on the feature-extraction window.

The code ran against AIR·MS, the OMOP CDM v5.3 implementation of the Mount Sinai Health System.
**This repository contains no data.** The analysis used protected health information under an
IRB-approved protocol inside the MSHS enclave, and nothing patient-level or data-derived is
released. What is here is enough for someone with that access, or with another OMOP CDM site,
to repeat the analysis. See [Data access](#data-access).

## Repository layout

```
pasc-mechsig/
├── src/pasc/                     the package
│   ├── config/
│   │   ├── paths.py              repository-relative directories (PASC_COHORT_DIR, PASC_RESULTS_DIR)
│   │   └── omop.py               CDM schema name (OMOP_CDM_SCHEMA)
│   ├── db.py                     connect(): database connection from .env, SSH tunnel, schema rewrite
│   ├── cohort/
│   │   ├── antony.py             COVID-positive base cohort, PASC label, acute window (§3.2, §3.3)
│   │   └── combined.py           follow-up, death handling, fixed data cutoff (§3.2, Table 3.1)
│   ├── features/
│   │   ├── antony.py             families A–E of the Antony et al. replication (§3.4.1)
│   │   ├── extended.py           extended covariates, engagement controls, feature-matrix orchestrator (§3.4.1)
│   │   ├── indicators.py         the binary mechanism indicators of the three clusters (Tables A.1–A.3)
│   │   ├── signals.py            concept resolution and the SQL that extracts an indicator
│   │   ├── enhanced.py           laboratory summaries, CBC indices, composites, leakage gate,
│   │   │                         configuration builder (§3.4.2, §3.5, Table 3.2)
│   │   └── omop2obo.py           OMOP2OBO mapping of acute symptoms to HPO terms
│   ├── modeling/
│   │   ├── pipeline.py           one repeat: split, balance, prevalence filter, Boruta, imputation,
│   │   │                         grid-searched Random Forest, SHAP (Table 3.5)
│   │   └── calibration.py        calibration measures, recalibration, decision curves (Appendix A.3)
│   └── analysis/
│       ├── paired.py             paired Wilcoxon + Benjamini–Hochberg for every comparison (§3.8)
│       ├── ablation.py           paired ablation with the Boruta selection held fixed (see below)
│       └── period.py             index-period sensitivity analysis (see below)
├── scripts/                      entry points, in the order they are run
│   ├── build_cohort.py           (db)  cohort table
│   ├── run_main_analysis.py      (db)  7 configurations × 6 windows × 100 repeats  ← Appendix A.5
│   ├── paired_tests.py                 Tables 4.3, B.2–B.4
│   ├── run_lgbm_check.py               LightGBM robustness check, Table B.5
│   ├── make_lgbm_table.py              Table B.5 from the repeats
│   ├── run_mechanism_ablation.py       paired ablation: baseline-selected columns ± mechanism columns
│   ├── ablation_tests.py               paired statistics and decomposition for the ablation
│   ├── run_period_split.py             paired ablation refitted inside each index period (< / ≥ 2021-10-01)
│   ├── period_split_tables.py          its paired statistics, cohort per period, first PASC codes per quarter
│   ├── run_calibration.py              Table B.11, predictions for Figure B.1
│   ├── run_symptom_groups.py     (db)  secondary analysis S1, Table B.12
│   ├── make_table1.py            (db)  Table 4.1, Table B.1
│   └── make_consort.py                 Figure 4.1
├── notebooks/make_thesis_figures.ipynb   Figures 4.2–4.7, B.1 and the appendix tables, from result files only
├── hpc/                          LSF submit scripts used for the per-window runs
├── tests/                        unit tests that need no database
├── docs/FEATURE_CODINGS_REFERENCE.md     every concept ID, LOINC code, RxNorm ingredient, SNOMED ancestor
│                                         and source-value pattern the pipeline uses
├── data/omop2obo/                place the OMOP2OBO mapping file here (see below)
├── cohort_parquets/              created at run time: cohort table and cached feature matrices (git-ignored)
└── results/                      created at run time: every output (git-ignored)
```

`(db)` marks the steps that query the database; everything else runs from the cached feature
matrices in `cohort_parquets/`.

## Installation

```bash
git clone <this repository> pasc-mechsig && cd pasc-mechsig
conda create -n pasc python=3.12 && conda activate pasc      # or any Python ≥ 3.11 environment
pip install -e ".[hana,figures,dev]"                            # package + HANA driver + notebook + tests
cp .env.example .env                                            # database host, port, user, schema
python -m pytest                                                # unit tests, no database needed
```

The `scripts/` also run from a plain clone without `pip install` (they add `src/` to the path
themselves), but installing is what the notebook and the tests expect.

Library versions matter here more than usual. The forest, imputer, splitting and grid search
come from scikit-learn 1.8.0, feature selection from Boruta 0.4.3, attributions from shap 0.49.1
and the robustness check from LightGBM 4.6.0 (Python 3.12). `pyproject.toml` pins them. Given
the same code, data and seeds a run reproduces exactly; a different scikit-learn release can fit
different forests.

**OMOP2OBO.** The acute-symptom family maps diagnosis codes to HPO terms through OMOP2OBO
v2.0.0 (Callahan et al., Zenodo [10.5281/zenodo.7255922](https://doi.org/10.5281/zenodo.7255922)).
Download `OMOP2OBO_v2.0.0_N3C_Enclave_CSV_concept_set_expression_items.csv` from that record
into `data/omop2obo/`.

**Database.** `pasc.db.connect()` opens an `hdbcli` connection to SAP HANA, optionally through an
SSH tunnel from a compute node, with every host, port, credential and schema read from `.env`
(`.env.example` lists the variables). The SQL names the CDM schema literally as `CDMPHI`, the
AIR·MS convention; setting `OMOP_CDM_SCHEMA` substitutes another name into every statement at
execution time. The SQL is HANA-flavoured (`#temp` tables, `ADD_DAYS`, `TOP n`); another engine
needs the templates in `pasc/features/signals.py`, `pasc/cohort/antony.py`,
`pasc/features/antony.py` and `pasc/features/extended.py` adapted.

## Reproducing the analysis

```bash
make cohort            # 1. (db) cohort table -> cohort_parquets/combined_strict_all_patients.parquet
make extract           # 2. (db) six per-window feature matrices -> cohort_parquets/enhanced_<window>_strict_*
make model             # 3. every configuration, 100 repeats each -> results/main/perc97/
make tests-paired      # 4. paired Wilcoxon + BH -> results/main/perc97/paired_wilcoxon_bh.csv
make lgbm              # 5. LightGBM check on the same divisions -> results/lgbm_robustness/
make ablation          # 6. paired ablation with Boruta held fixed, same divisions -> results/ablation/
make period-split      #    (sensitivity) the same comparison refitted per index period -> results/ablation/perc97/period_split/
make calibration       # 7. calibration of baseline_ext and mechsig_all at w0-90 -> results/calibration/
make symptom-groups    # 8. (db once) symptom-group models at w0-90 -> results/symptom_groups/
make descriptives      # 9. (db once) Table 4.1, Table B.1, Figure 4.1 -> results/descriptives/
make figures           # 10. Figures 4.2–4.7, B.1 -> results/figures/
```

`make help` lists the targets; each one is a single `python scripts/<name>.py` call that can
be run directly. On an LSF cluster, step 3 is launched as one job per window with
`hpc/submit_window.sh` (step 6 with `hpc/submit_ablation.sh`, the period split with
`hpc/submit_period_split.sh`) after copying `hpc/env.sh` to
`hpc/env.local.sh` and filling in the allocation, queue and conda environment.

### Paired ablation: mechanism columns with the Boruta selection held fixed

The main comparison `mechsig_<x> − baseline_<ref>` runs Boruta separately in both configurations,
so the lift mixes the mechanism columns with Boruta picking *different baseline columns* when the
mechanism columns are present. `scripts/run_mechanism_ablation.py` separates the two without
touching `results/main/`. For every window, mechanism configuration and repeat it reuses the
repeat's split and balanced training sample (seed 42 + 1000·i), takes the Boruta selection the
main run saved for the mechanism configuration and fits two forests with the identical protocol
(`pasc.modeling.pipeline.fit_and_evaluate`: median imputation, accuracy-tuned grid search, AUROC
and AUPRC on the imbalanced test part; every learned step fitted on training rows only):

| arm | columns | Boruta |
|---|---|---|
| `base` | the selected columns that belong to the matched baseline configuration | not re-run |
| `full` | the same baseline columns + the selected mechanism columns (= the original mechanism model) | not re-run |

The `full` arm repeats the original mechanism fit column for column, so its AUROC/AUPRC must equal
the saved values; the script verifies this per repeat and aborts otherwise. Each row carries
SHA-256 hashes of the train, balanced-train and test patient IDs and the baseline-column count, and
`scripts/ablation_tests.py` re-checks from the saved tables that both arms of every pair used
identical patients and identical baseline columns. It then reports, per repeat and metric,

```
original lift = mechsig − baseline       (both with their own Boruta; the main comparison)
ablation lift = full − base              (mechanism columns, selection fixed)
reselection   = base − baseline          (baseline columns re-picked under the mechanism configuration)
original lift = ablation lift + reselection
```

with median, IQR, share of positive repeats, Wilcoxon signed-rank and BH correction (one group of
six windows per mechanism configuration, AUROC and AUPRC separately, as in `paired_tests.py`).
Matched baselines: `baseline_ext` for `mechsig_{viral,immuno,endo,all}`, `baseline_ext_no_td` for
`mechsig_all_no_td`, `baseline_ext_no_eng` for the `_no_eng` variants. Forced engagement controls
are in the saved selection and in the baseline configuration, so they appear in both arms.

**LightGBM robustness check** (`make ablation-lgbm`, i.e. `run_mechanism_ablation.py --estimator lgbm`
then `ablation_tests.py --estimator lgbm`). It repeats the fixed-selection comparison for
`mechsig_all`, `_no_td` and `_no_eng` in all six windows with LightGBM 4.6.0 in place of the forest.
Everything else is the RF's: the same split seeds, the same balanced training sample, median
imputation fitted on it, and the RF's pinned Boruta selection. The augmented arm (`full`) gets every
selected column; the comparator (`base`) gets the clinical columns of that same selection. Neither
the filter nor Boruta is re-run. Each arm is re-tuned independently, as in the RF ablation. Tuning
uses 5-fold stratified CV on the balanced training rows only, over
`learning_rate {0.02, 0.05, 0.1}` × `num_leaves {15, 31, 63}` × `min_child_samples {10, 20, 50}`,
scored on accuracy like the RF, with mean CV AUROC and AUPRC logged alongside. Each inner fit grows
up to 2000 trees and stops early after 50 rounds without log-loss gain on its validation fold. The
final model is refit with the rounded mean of the winning cell's fold best iterations (written as
`best_iteration`). Fixed settings: `subsample` 0.8, `subsample_freq` 1, `colsample_bytree` 0.8,
`deterministic=True`, `random_state` = split seed. Every pair is checked against the RF ablation pair
(same test and balanced-training patients, comparator columns equal to the RF comparator's), and the
run aborts on a mismatch. The RF ablation must therefore exist first. Outputs go to
`results/ablation_lgbm/perc97/`: per-split `ablation_<config>.csv`, `rf_crosscheck.csv`, and
`paired_ablation_wilcoxon_bh.csv` with per-arm medians, the median paired difference with its IQR,
share positive, Wilcoxon and BH (within variant × metric, over windows). Package versions and
settings are in `manifests/manifest_<windows>_<configs>.json`, one per run.

**Three-arm decomposition for both estimators** (`make decomposition`, fits nothing). Per split it
puts side by side the clinical model on its own Boruta selection (RF: the main `baseline_ext*` run;
LightGBM: the same configurations fitted with `--estimator lgbm`), the matched comparator and the
augmented model, and splits total = augmented − own into mechanism (augmented − comparator) and
feature choice (comparator − own), checking the identity to 1e-12 and that all arms share one test
set. The main run stores no patient IDs, so the RF own-selection test sets are recomputed from labels
and seed and compared with the ablation's hashes (`baseline_patient_check.csv`). Outputs go to
`results/ablation/perc97/decomposition/`. Nothing in `results/main/` or `results/ablation/` is touched.

### Sensitivity analysis: index period before and after 1 October 2021

`scripts/run_period_split.py` asks whether the mechanism-feature gain of the primary comparison holds in
both halves of the pandemic. Patients are split by COVID-19 index date into *early* (before
2021-10-01) and *late* (on or after it), and inside each stratum the comparison of
`results/ablation/perc97` (`mechsig_all`: augmented model against its matched clinical model) is rerun
from scratch for all six windows and 100 splits. Repeat *i* uses seed 42 + 1000·*i* on the stratum's
rows for the stratified 80/20 split and the 1:1 undersampling; the < 1 % prevalence filter and Boruta
(perc 97, 50 rounds, 500 trees, engagement controls forced) are re-run on that balanced training
sample, i.e. the selection is *not* pinned to the main run. On that selection the `full` arm (every
selected column; checked to be the fit `run_single_iteration` would make) and the `base` arm (its
`baseline_ext` columns) are each fitted with their own median imputation and grid search and scored on
the stratum's test part. With `--estimator lgbm` the same splits and balanced samples are refitted with
LightGBM on the stratum's RF selection, exactly as the full-cohort LightGBM check uses the main RF
selection, and every pair is checked against the stratum's RF pair. Before fitting, the script counts
the cases in every training part (`training_cases.csv`) and warns when a stratum has fewer than 300.

`scripts/period_split_tables.py` (fits nothing) writes to `results/ablation/perc97/period_split/`:
`paired_wilcoxon_bh.csv` (one row per estimator × stratum × window: median AUROC/AUPRC of both models,
median paired difference with IQR, % of splits > 0, Wilcoxon and BH within estimator × stratum × metric
over the windows, as in `paired_ablation_wilcoxon_bh.csv`), `cohort_by_stratum.csv` (patients, cases,
prevalence, days from index to first PASC code among cases, control follow-up median/IQR/10th
percentile), `pasc_codes_before_cutoff.csv` and `pasc_codes_by_quarter.csv` (first PASC codes before the
cutoff and per calendar quarter, whole cohort), `training_cases_per_split.csv`, and
`period_split_summary.csv`, which puts all of these except the quarterly counts in one table. The per-split rows
live in `period_split/<stratum>/<window>/strict/` under `results/ablation/perc97/` (RF) and
`results/ablation_lgbm/perc97/` (LightGBM); nothing outside `period_split/` is written.

```bash
for W in w0_21 w0_30 w0_60 w0_90 w30_60 w60_90; do for S in early late; do
  hpc/submit_period_split.sh $W $S                                          # RF
  PASC_PERIOD_ESTIMATOR=lgbm PASC_PERIOD_WAIT_RF=1 hpc/submit_period_split.sh $W $S   # LightGBM, after the RF job
done; done
python scripts/period_split_tables.py
```

### What one run of `run_main_analysis.py` does

For every window in `FEATURE_WINDOWS` (w0-21, w0-30, w0-60, w0-90, w30-60, w60-90) the script
re-extracts every feature inside that window: the Antony et al. families A–E, the six blocks of
extended covariates, the six engagement controls, the 70 binary indicators of the three
clusters, the six-column laboratory summaries, the CBC-derived indices, the composites, and the
temporal-divergence composites gated by `max_window_end_day`. The matrix is cached as
`cohort_parquets/enhanced_<window>_strict_all_patients.parquet` with a `families.json` beside it.

Each configuration in `ACTIVE_CONFIGS` (the seven primary ones of Table 3.2 and the `_no_td` /
`_no_eng` refits of §3.9) is then fitted 100 times with `pasc.modeling.pipeline.run_full_pipeline`.
Repeat *i* uses seed 42 + 1000·*i* for everything random in it: the stratified 80/20 split, 1:1
undersampling of the training part, the < 1 % prevalence filter, Boruta (50 rounds, 500 trees,
depth ≤ 7, 97th shadow percentile), median imputation, and the five-fold grid search over 100/300/500
trees, depth 5/10/20/unlimited and minimum leaf 1/5/10 scored on accuracy. The engagement
controls are forced past the prevalence filter and Boruta. The index-date calendar feature
`f_ext_index_year_month` is withheld from modelling (§3.6). Each repeat records AUROC and AUPRC
on the untouched test part, the features Boruta kept, the chosen settings, and exact tree SHAP
values on up to 2,000 test patients.

### Switches

All are environment variables; the defaults are the thesis settings.

| Variable | Default | Effect |
|---|---|---|
| `PASC_REEXTRACT` | `1` | `0` skips the database and models from the cached matrices |
| `PASC_EXTRACT_ONLY` | `0` | `1` writes the matrices and stops before modelling |
| `PASC_FEATURE_WINDOWS` | all six | e.g. `0_90` or `0_21,60_90` |
| `PASC_ACTIVE_CONFIGS` | thesis set | comma-separated subset of the configuration names |
| `PASC_MIN_FOLLOWUP_DAYS` | `365` | follow-up a control needs to count as a confirmed negative |
| `PASC_DROP_INDEX_CALENDAR` | `1` | `0` lets the model see the index-date feature |
| `PASC_SKIP_EXISTING` | `0` | `1` resumes: configurations with an `iterations_*.csv` are skipped |
| `PASC_FAST_MODE` | `0` | `1` = 5 repeats, small Boruta, for a smoke test only |
| `ANTONY_N_JOBS` | `4` | cores for the forests |
| `PASC_COHORT_DIR`, `PASC_RESULTS_DIR` | in repo | move the cache and the outputs elsewhere |
| `OMOP_CDM_SCHEMA` | `CDMPHI` | schema substituted into the SQL at execution time |

`run_lgbm_check.py`, `run_mechanism_ablation.py`, `run_calibration.py` and `run_symptom_groups.py`
document their own switches in their headers. `PASC_LGBM_EXPECT`, `PASC_ABLATION_EXPECT` and
`PASC_TABLE1_EXPECT` (`"168345,2102"`) refuse to run on a cache whose size differs from the thesis
population.

### Results layout

```
results/
  main/perc97/<window>/strict/iterations_<config>.csv     one row per repeat: AUROC, AUPRC, n features, settings
  main/perc97/<window>/strict/features_<config>_RF.json   features Boruta kept, per repeat
  main/perc97/<window>/strict/shap_<config>_RF.csv        mean |SHAP| per feature, per repeat
  main/perc97/all_iterations.csv                          all of the above concatenated
  main/perc97/paired_wilcoxon_bh.csv                      paired tests (scripts/paired_tests.py)
  lgbm_robustness/                                        run_lgbm_check.py, Table B.5
  ablation/perc97/<window>/strict/ablation_<config>.csv   paired ablation, one row per repeat and arm
  ablation/perc97/<window>/strict/ablation_columns_<config>.json   baseline / mechanism columns per repeat
  ablation/perc97/{paired_ablation_wilcoxon_bh,ablation_decomposition,ablation_vs_original}.csv
                                                          scripts/ablation_tests.py
  ablation_lgbm/perc97/                                   LightGBM check of the ablation (same layout,
                                                          plus rf_crosscheck.csv)
  ablation/perc97/period_split/                           index-period sensitivity: summary tables (both
                                                          estimators), <stratum>/<window>/strict/ rows (RF);
                                                          LightGBM rows under ablation_lgbm/perc97/period_split/
  calibration/<config>/                                   predictions (patient-level), metrics, summary
  symptom_groups/                                         run_symptom_groups.py
  descriptives/                                           Table 4.1, Table B.1
  figures/                                                make_thesis_figures.ipynb
```

`results/` and `cohort_parquets/` must stay out of version control: the prediction files and the
cohort tables are patient-level, and even the aggregate tables are derived from protected data
and fall under the data-use agreement of the site that produced them.

## Data access

The patient-level data cannot be shared. Access requires an appointment at the Icahn School of
Medicine at Mount Sinai and inclusion on the governing IRB protocol. The extract
analysed in the thesis was pulled from AIR·MS on 28 May 2026 (`pasc.cohort.combined.DATA_CUTOFF`),
against OMOP CDM v5.3 with vocabulary release v5.0 (27 February 2026).

Two site-specific definitions matter before porting:

* **Outcome label.** AIR·MS has no standard mapping for ICD-10 U09.9. The label uses two
  MSHS-local non-standard concepts, `condition_concept_id` 600588 and 600589, as a U09.9 proxy
  (`pasc/cohort/antony.py`, §3.3). Another site will use its own U09.9 concept.
* **Cohort entry.** A U07.1 diagnosis (concept 37311061) or a positive SARS-CoV-2 PCR / antigen
  result; the positive / negative `value_as_concept_id` sets were audited against the MSHS
  extract (`pasc/features/signals.py`).

## Porting to another OMOP CDM site

1. Point `.env` at your database and set `OMOP_CDM_SCHEMA`; replace the `hdbcli` connection in
   `pasc/db.py` if the CDM is not on HANA, and adapt the HANA SQL idioms.
2. Replace the two MSHS-local label concepts (600588, 600589) in `pasc/cohort/antony.py` with
   your site's U09.9 concept.
3. Check the concept catalogue in `docs/FEATURE_CODINGS_REFERENCE.md` against your vocabulary
   release; source-value `LIKE` patterns (smoking, alcohol, ICU care-site names, some assays)
   are Epic/MSHS conventions and will need local equivalents.
4. Run the concept-availability audit that `run_main_analysis.py` prints in step 4 before
   modelling: it lists which analytes and indicators exist in your extract at all.
5. Leave `PASC_LGBM_EXPECT` and `PASC_TABLE1_EXPECT` unset and set `CHECK_THESIS_VALUES = False`
   in the figure notebook; those checks pin the MSHS numbers.

## Development

`make test` runs the unit tests (configuration builder against Table 3.2, indicator catalogue
against Table 3.3, one seeded pipeline repeat on synthetic data, calibration measures, paired
tests), `make lint` runs ruff, and the GitHub Actions workflow does both on every push. None of
the tests touch a database.

## Provenance and scope

This is a cleaned release of the thesis repository. Exploratory tracks that the thesis does not
report (a confounder-pruning and leave-one-family-out analysis, treatment-guideline-concordance
features, a survival model, temporal cross-validation, an inpatient-only sensitivity run) and the
notebooks in which the feature definitions were first developed were removed; the feature
definitions themselves live in `pasc/features/`. Optional feature families that are empty in
the thesis configuration (`lab_trajectories`, `temporal_trends`, `cross_window_summaries`) and
the `relaxed` cohort mode remain in `pasc/features/enhanced.py` and `pasc/cohort/combined.py`
but are not used by any entry point.

Reporting follows TRIPOD+AI and STROBE/RECORD; the completed checklists are Appendix A.6 of the
thesis.

## Citation

See `CITATION.cff`.
