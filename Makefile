# Convenience targets. Every step can also be run as `python scripts/<name>.py`.
# Steps marked (db) need the OMOP database (.env); the others run from the cache.
PY ?= python

.PHONY: help install test lint check-concepts cohort extract model tests-paired lgbm ablation ablation-lgbm decomposition period-split period-split-lgbm period-split-tables nested nested-tables nested-subtypes nested-subtypes-tables calibration symptom-groups descriptives paper figures all clean

help:
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

install:          ## editable install with the HANA driver, notebook and dev extras
	pip install -e ".[hana,figures,dev]"

test:             ## unit tests (no database needed)
	$(PY) -m pytest

lint:             ## ruff
	ruff check src scripts tests

cohort:           ## (db) cohort table -> cohort_parquets/combined_strict_all_patients.parquet
	$(PY) scripts/build_cohort.py

check-concepts:   ## (db) every concept of the feature code against the CDM vocabulary; run it before an extraction
	$(PY) scripts/check_concepts.py

extract:          ## (db) per-window feature matrices, no modelling
	PASC_REEXTRACT=1 PASC_EXTRACT_ONLY=1 $(PY) scripts/run_main_analysis.py

model:            ## 7 configurations x 6 windows x 100 repeats from the cache -> results/main/
	PASC_REEXTRACT=0 $(PY) scripts/run_main_analysis.py

tests-paired:     ## paired Wilcoxon + BH for every comparison -> results/main/perc97/paired_wilcoxon_bh.csv
	$(PY) scripts/paired_tests.py

lgbm:             ## LightGBM robustness check (Table B.5)
	$(PY) scripts/run_lgbm_check.py

ablation:         ## paired ablation with Boruta held fixed, then its paired statistics -> results/ablation/
	$(PY) scripts/run_mechanism_ablation.py
	$(PY) scripts/ablation_tests.py

ablation-lgbm:    ## LightGBM robustness check of the ablation (same pinned selection) -> results/ablation_lgbm/
	$(PY) scripts/run_mechanism_ablation.py --estimator lgbm
	$(PY) scripts/ablation_tests.py --estimator lgbm

decomposition:    ## RF + LightGBM three-arm decomposition tables (fits nothing) -> results/ablation/perc97/decomposition/
	$(PY) scripts/decomposition_tables.py

period-split:     ## index-period sensitivity (< / >= 2021-10-01): RF ablation refitted per stratum, then the tables
	$(PY) scripts/run_period_split.py
	$(PY) scripts/period_split_tables.py

period-split-lgbm: ## LightGBM on the period strata (needs period-split), then the tables of both estimators
	$(PY) scripts/run_period_split.py --estimator lgbm
	$(PY) scripts/period_split_tables.py

period-split-tables: ## period tables only: paired statistics, cohort per stratum, first PASC codes per quarter
	$(PY) scripts/period_split_tables.py

nested:           ## strictly nested incremental analysis, every run on one machine (LSF: hpc/submit_nested.sh all)
	$(PY) scripts/run_nested.py --configs mechsig_all,mechsig_all_no_td,mechsig_all_no_eng --arms A
	$(PY) scripts/run_nested.py --configs mechsig_all,mechsig_viral,mechsig_immuno,mechsig_endo,mechsig_all_no_td,mechsig_all_no_eng,mechsig_all_sym --arms B
	$(PY) scripts/run_nested.py --stratum early --arms A,B
	$(PY) scripts/run_nested.py --stratum late --arms A,B
	$(PY) scripts/run_nested.py --arms C
	$(PY) scripts/run_nested.py --estimator lgbm --configs mechsig_all,mechsig_all_no_td,mechsig_all_no_eng --arms A
	$(PY) scripts/run_nested.py --estimator lgbm --configs mechsig_all,mechsig_viral,mechsig_immuno,mechsig_endo,mechsig_all_no_td,mechsig_all_no_eng,mechsig_all_sym --arms B
	$(PY) scripts/run_nested.py --estimator lgbm --stratum early --arms A,B
	$(PY) scripts/run_nested.py --estimator lgbm --stratum late --arms A,B
	$(PY) scripts/run_nested.py --estimator lgbm --arms C
	$(PY) scripts/nested_tables.py

nested-tables:    ## tables of the nested analysis (fits nothing) -> results/nested/perc97/
	$(PY) scripts/nested_tables.py

nested-subtypes:  ## nested design on the symptom groups, one machine (LSF: hpc/submit_nested.sh subtypes)
	for G in anxiety_depression cardiorespiratory cognitive fatigue gastrointestinal; do \
	    PASC_NESTED_STRICT=1 $(PY) scripts/run_nested.py --cohort subtypes --group $$G --windows w0_90 --arms A && \
	    PASC_NESTED_STRICT=1 $(PY) scripts/run_nested.py --cohort subtypes --group $$G --windows w0_90 \
	        --configs mechsig_viral,mechsig_immuno,mechsig_endo,mechsig_all --arms B || exit 1; \
	done
	$(PY) scripts/nested_tables.py --subtypes

nested-subtypes-tables:  ## tables of the symptom-group nested runs -> results/nested_subtypes/
	$(PY) scripts/nested_tables.py --subtypes

calibration:      ## calibration of both primary configurations at w0-90
	PASC_CALIB_CONFIG=baseline_ext $(PY) scripts/run_calibration.py
	PASC_CALIB_CONFIG=mechsig_all  $(PY) scripts/run_calibration.py

symptom-groups:   ## (db for the first pass) secondary analysis S1
	PASC_REEXTRACT=1 PASC_EXTRACT_ONLY=1 PASC_FEATURE_WINDOWS=0_90 $(PY) scripts/run_symptom_groups.py
	PASC_REEXTRACT=0 PASC_FEATURE_WINDOWS=0_90 $(PY) scripts/run_symptom_groups.py

descriptives:     ## cohort characteristics (db once, for race/ethnicity), Table S1 and the flow diagram
	$(PY) scripts/make_table1.py
	$(PY) scripts/make_table_s1.py
	$(PY) scripts/make_consort.py

paper:            ## article Figs. 2, S1 and S2, Tables S2 (needs cohort_parquets/), S4-S8, S11, S16, Data 1-3 -> results/paper/
	$(PY) scripts/make_fig2.py
	$(PY) scripts/make_fig_s1.py
	$(PY) scripts/make_table_s2.py
	$(PY) scripts/make_feature_catalog.py
	$(PY) scripts/make_table_s16.py

figures:          ## Figures 4.2-4.7, B.1 and appendix tables from the result files
	jupyter nbconvert --execute --to notebook --inplace notebooks/make_thesis_figures.ipynb

all: cohort extract model tests-paired lgbm ablation calibration symptom-groups descriptives figures  ## everything, in order

clean:            ## remove caches (never touches cohort_parquets/ or results/)
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache src/*.egg-info
