"""Repository-relative paths shared by every entry point and script.

All locations can be moved off the repository tree with two environment
variables, which is what you want on an HPC system where the cohort cache
and the results are large:

    PASC_COHORT_DIR   directory for the cohort table and the cached per-window
                      feature matrices (default: <repo>/cohort_parquets)
    PASC_RESULTS_DIR  directory for every output (default: <repo>/results)

Both directories hold patient-level data or data-derived outputs. They are
git-ignored and must never be committed.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]  # src/pasc/config/paths.py -> repository root

COHORT_DIR = Path(os.environ.get("PASC_COHORT_DIR", REPO_ROOT / "cohort_parquets"))
RESULTS_DIR = Path(os.environ.get("PASC_RESULTS_DIR", REPO_ROOT / "results"))

# Output of scripts/run_main_analysis.py: perc<PERC>/<window>/strict/{iterations,features,shap}_*
MAIN_RESULTS_DIR = RESULTS_DIR / "main"
# Output of scripts/run_lgbm_check.py and scripts/make_lgbm_table.py (thesis Table B.5)
LGBM_RESULTS_DIR = RESULTS_DIR / "lgbm_robustness"
# Output of scripts/run_mechanism_ablation.py and scripts/ablation_tests.py (paired ablation,
# Boruta selection pinned to the main run)
ABLATION_RESULTS_DIR = RESULTS_DIR / "ablation"
# Output of scripts/run_mechanism_ablation.py --estimator lgbm (LightGBM robustness check of the
# paired ablation: same pinned selection, splits and balanced samples as the RF ablation)
ABLATION_LGBM_RESULTS_DIR = RESULTS_DIR / "ablation_lgbm"
# The same LightGBM paired ablation for the individual mechanism sets (viral, immuno, endo), and its
# summary tables (hpc/submit_lgbm_sets.sh, scripts/lgbm_sets_tables.py)
LGBM_SETS_RESULTS_DIR = RESULTS_DIR / "lgbm_robustness_sets"
# Output of scripts/run_period_split.py and scripts/period_split_tables.py (index-period sensitivity
# analysis: the paired ablation refitted from the prevalence filter on, inside each period stratum).
# The summary tables of both estimators go to the RF directory.
PERIOD_SPLIT_RESULTS_DIR = ABLATION_RESULTS_DIR / "perc97" / "period_split"
PERIOD_SPLIT_LGBM_RESULTS_DIR = ABLATION_LGBM_RESULTS_DIR / "perc97" / "period_split"
# Output of scripts/run_nested.py and scripts/nested_tables.py (strictly nested incremental analysis:
# the clinical model's own selection kept whole, mechanism columns added by a second Boruta pass).
# The summary tables of both estimators go to the RF directory.
NESTED_RESULTS_DIR = RESULTS_DIR / "nested"
NESTED_LGBM_RESULTS_DIR = RESULTS_DIR / "nested_lgbm"
# The same design on the symptom-group models of scripts/run_symptom_groups.py (Supplementary Table S17):
# per-group runs under perc97/<group>/, summary tables at the top level.
NESTED_SUBTYPE_RESULTS_DIR = RESULTS_DIR / "nested_subtypes"
# Output of scripts/run_calibration.py (thesis 4.6, Table B.11, Figure B.1)
CALIBRATION_RESULTS_DIR = RESULTS_DIR / "calibration"
# Output of scripts/run_symptom_groups.py (thesis 4.7, Table B.12)
SYMPTOM_GROUP_RESULTS_DIR = RESULTS_DIR / "symptom_groups"
# Output of scripts/make_table1.py (thesis Table 4.1, Table B.1)
DESCRIPTIVES_DIR = RESULTS_DIR / "descriptives"
# Output of notebooks/make_thesis_figures.ipynb
FIGURES_DIR = RESULTS_DIR / "figures"
# Output of the article's figure and supplementary-table scripts (scripts/make_fig2.py,
# scripts/make_fig_s1.py, scripts/make_table_s2.py, scripts/make_table_s16.py)
PAPER_RESULTS_DIR = RESULTS_DIR / "paper"

DATA_DIR = REPO_ROOT / "data"
OMOP2OBO_DIR = DATA_DIR / "omop2obo"


def ensure_dirs(*dirs):
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
