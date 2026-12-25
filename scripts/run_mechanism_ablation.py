#!/usr/bin/env python
"""
scripts/run_mechanism_ablation.py -- paired ablation: mechanism-feature value with Boruta held fixed.

Standalone. Imports the pipeline primitives from pasc.modeling.pipeline and the ablation logic
from pasc.analysis.ablation; never redefines them. Reads the Random Forest outputs of
scripts/run_main_analysis.py (results/main/perc97/) and writes ONLY under results/ablation/.
Nothing in results/main/ is touched.

WHAT IT ANSWERS
---------------
The main comparison mechsig_<x> - baseline_<ref> lets Boruta pick different *baseline* columns in
the two configurations, so the lift mixes (a) the mechanism columns and (b) that reselection.
For every (window, mechanism configuration, repeat) this script takes the Boruta selection the
main run saved for the mechanism configuration, splits it into baseline columns and mechanism
columns, and on the SAME split and the SAME balanced training sample fits two forests:

  base   the selected baseline columns alone                  (no Boruta rerun)
  full   the same baseline columns + the selected mechanism columns

full uses exactly the columns, order, seed and grid of the original mechanism model, so it must
reproduce the original repeat's AUROC/AUPRC; this is checked per repeat (abort on mismatch unless
PASC_ABLATION_STRICT=0). base - baseline_<ref> (original) is then the reselection effect and
full - base the mechanism effect net of reselection:

  original lift = ablation lift + reselection          (per repeat, per metric)

PARITY WITH THE MAIN RUN
------------------------
  data        cohort_parquets/enhanced_<window>_strict_all_patients.parquet (+ _families.json),
              loaded as scripts/run_main_analysis.py does with PASC_REEXTRACT=0
  calendar    the PASC_DROP_INDEX_CALENDAR=1 drop list is removed from frame / families / configs
  configs     pasc.features.enhanced.build_enhanced_model_configs(), builder order
  split       train_test_split(test_size=0.2, random_state=42+i*1000, stratify=y)
  balance     pasc.modeling.pipeline.balance_training_set(..., random_state=seed)
  selection   PINNED to features_<config>_RF.json of the main run (never re-run)
  fitting     pasc.modeling.pipeline.fit_and_evaluate: median imputation fitted on the balanced
              training rows, GridSearchCV(RF_PARAM_GRID, scoring="accuracy",
              cv=StratifiedKFold(5, shuffle, seed), refit=True), AUROC/AUPRC on the untouched test part
  controls    the forced engagement controls are in the saved selection and in the baseline
              configuration, so they are present in BOTH arms (checked)

VERIFICATION WRITTEN WITH EVERY ROW
-----------------------------------
  SHA-256 of the train / balanced-train / test patient ids of the arm as fitted (identical across
  the two arms), the number of baseline and mechanism columns, the invariant checks, and for the
  full arm the original AUROC/AUPRC and whether they were reproduced.

OUTPUT  results/ablation/perc97/<window>/strict/
  ablation_<config>.csv            one row per (repeat, arm)
  ablation_columns_<config>.json   baseline / mechanism columns per repeat
  ../../manifests/manifest_<windows>_<configs>.json   inputs, versions, checks, repeats fitted;
                                   one file per run (older runs wrote a single manifest.json)

Then run scripts/ablation_tests.py for the paired statistics (Wilcoxon + BH) and the decomposition.

LIGHTGBM ROBUSTNESS CHECK  (--estimator lgbm, or PASC_ABLATION_ESTIMATOR=lgbm)
-------------------------
The same paired design with LightGBM (LGBMClassifier, lightgbm 4.6.0) in place of the forest:
same split seeds, same balanced training sample, same median imputation, the SAME pinned RF
Boruta selection of mechsig_all / _no_td / _no_eng. Arms: full = augmented (all selected
columns), base = comparator (the clinical columns of that same selection; no reselection).
Neither the prevalence filter nor Boruta is re-run; re-applying the filter to the pinned columns
on the balanced sample is checked to drop nothing.

  tuning      5-fold StratifiedKFold(shuffle, seed) on the balanced training rows only,
              grid learning_rate {0.02,0.05,0.1} x num_leaves {15,31,63} x min_child_samples
              {10,20,50}; up to 2000 trees with early stopping (50 rounds, binary log-loss) on
              the inner validation fold; the cell with the best mean inner-fold ACCURACY wins
              (as the RF's GridSearchCV); mean inner-fold AUROC/AUPRC are recorded
  refit       all balanced training rows, n_estimators = rounded mean of the winning cell's
              five inner-fold best iterations (written as best_iteration)
  fixed       subsample 0.8, subsample_freq 1, colsample_bytree 0.8, deterministic=True,
              random_state=seed, n_jobs as the RF (ANTONY_N_JOBS, 1 inside workers)
  policy      hyperparameters RE-TUNED in each arm, as the RF ablation's base arm is
  checks      per repeat, abort on failure: both arms share the test and balanced-training
              patients; those equal the RF ablation's; the comparator columns are the clinical
              prefix-subset of the augmented columns and equal the RF comparator's columns
              (results/ablation/.../ablation_columns_<config>.json, which must exist)
  baselines   baseline_ext / _no_td / _no_eng fitted on their OWN pinned RF selection
              (features_<baseline>_RF.json), same splits, samples and tuning; one row per repeat
              (arm "full", arm_role clinical_own_selection). With them ablation_tests.py splits the
              LightGBM original lift (mechsig - baseline, own selections) into ablation lift +
              reselection, as for the RF
  output      results/ablation_lgbm/perc97/<window>/strict/ablation_<config>.csv (+ columns json),
              manifests/manifest_<windows>_<configs>.json (one per run);
              then: python scripts/ablation_tests.py --estimator lgbm

ENVIRONMENT
-----------
  PASC_ABLATION_ESTIMATOR rf (default) or lgbm; the --estimator flag overrides it
  PASC_ABLATION_WINDOWS   default all six: "w0_21,w0_30,w0_60,w0_90,w30_60,w60_90"
  PASC_ABLATION_CONFIGS   default every entry of pasc.analysis.ablation.JOINT_SELECTION_CONFIGS
                          (lgbm: mechsig_all, mechsig_all_no_td, mechsig_all_no_eng and the own-selection
                          baselines baseline_ext, baseline_ext_no_td, baseline_ext_no_eng)
  PASC_ABLATION_WORKERS   default min(15, LSB_DJOB_NUMPROC-1)
  PASC_ABLATION_MAX_ITERS=n   first n repeats only (timing probe; writes to _smoke/)
  PASC_ABLATION_STRICT    default 1: abort when the full arm does not reproduce the original repeat
  PASC_ABLATION_REPRO_TOL default 1e-6
  PASC_SKIP_EXISTING      default 1: resume, skipping repeats already on disk
  PASC_ABLATION_EXPECT="rows,positives"  refuse a cache with a different cohort size

  --configs / --windows override PASC_ABLATION_CONFIGS / PASC_ABLATION_WINDOWS; --out-dir replaces the
  output root. With --estimator lgbm, --configs also accepts mechsig_viral, mechsig_immuno and mechsig_endo
  (never part of the default list), e.g. the individual-set check of hpc/submit_lgbm_sets.sh:
    python scripts/run_mechanism_ablation.py --estimator lgbm \\
        --configs mechsig_viral,mechsig_immuno,mechsig_endo --windows w0_90 --out-dir results/lgbm_robustness_sets
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
# pasc.modeling.pipeline reads this at import time (GridSearchCV n_jobs). Parallelism is across
# repeats, so every worker must stay single-threaded.
os.environ.setdefault("ANTONY_N_JOBS", "1")

import argparse
import csv
import hashlib
import importlib.metadata
import json
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow.parquet as pyarrow_pq
from joblib import Parallel, delayed

import _bootstrap  # noqa: E402,F401  (makes `pasc` importable from a plain clone)
from pasc.config.paths import (  # noqa: E402
    REPO_ROOT, COHORT_DIR as _COHORT_DIR, MAIN_RESULTS_DIR, ABLATION_RESULTS_DIR, ABLATION_LGBM_RESULTS_DIR,
)
from pasc.features.enhanced import build_enhanced_model_configs  # noqa: E402
from pasc.modeling import pipeline as _pipeline  # noqa: E402
from pasc.modeling.pipeline import RF_PARAM_GRID  # noqa: E402
from pasc.analysis.ablation import (  # noqa: E402
    ABLATION_REFERENCE, ABLATION_ROW_COLUMNS, ARM_ROLE, BASELINE_ARM_ROLE, HYPERPARAM_POLICY, LGBM_BASELINES,
    LGBM_MECH_OF_BASELINE, LGBM_ROW_COLUMNS, LGBM_SET_VARIANTS, LGBM_VARIANTS, check_against_rf,
    check_patients_against, check_reference_nesting, default_ablation_configs, pair_to_rows,
    run_paired_ablation_iteration,
)

BASE = str(REPO_ROOT)

# ----------------------------------------------------------------------------- configuration
_ap = argparse.ArgumentParser(description="Paired ablation with the Boruta selection pinned to the main run")
_ap.add_argument("--estimator", choices=("rf", "lgbm"),
                 default=os.environ.get("PASC_ABLATION_ESTIMATOR", "rf").strip().lower())
_ap.add_argument("--configs", default=None,
                 help="comma-separated configurations (default: PASC_ABLATION_CONFIGS, else the estimator's "
                      "default list; LightGBM also accepts mechsig_viral, mechsig_immuno, mechsig_endo)")
_ap.add_argument("--windows", default=None,
                 help="comma-separated windows (default: PASC_ABLATION_WINDOWS, else all six)")
_ap.add_argument("--out-dir", default=None,
                 help="write here instead of results/ablation[_lgbm]/perc97 (the RF references are still read "
                      "from their usual places)")
_ARGS = _ap.parse_args()
ESTIMATOR = _ARGS.estimator

COHORT_MODE = "strict"
SELECTION_MODEL = "RF"                                 # the pinned selection is always the RF's
MODEL_TYPE = "LGBM" if ESTIMATOR == "lgbm" else "RF"   # the estimator fitted in both arms
N_ITERATIONS = 100
RANDOM_STATE_BASE = 42
BORUTA_PERC = 97
CALENDAR_DROP_COLS = ["f_ext_index_year_month"]   # scripts/run_main_analysis.py, PASC_DROP_INDEX_CALENDAR=1
ALL_WINDOWS = ["w0_21", "w0_30", "w0_60", "w0_90", "w30_60", "w60_90"]

COHORT_DIR = str(_COHORT_DIR)
RF_RESULTS_DIR = os.path.join(str(MAIN_RESULTS_DIR), f"perc{BORUTA_PERC}")
RF_ABLATION_DIR = os.path.join(str(ABLATION_RESULTS_DIR), f"perc{BORUTA_PERC}")   # RF pairs (lgbm cross-check)
OUT_DIR = _ARGS.out_dir or os.path.join(
    str(ABLATION_LGBM_RESULTS_DIR if MODEL_TYPE == "LGBM" else ABLATION_RESULTS_DIR), f"perc{BORUTA_PERC}")
ROW_COLUMNS = LGBM_ROW_COLUMNS if MODEL_TYPE == "LGBM" else ABLATION_ROW_COLUMNS
_LGBM_VARIANT = {**LGBM_VARIANTS, **LGBM_SET_VARIANTS}   # config -> variant label written with each row
_known = {**_LGBM_VARIANT, **LGBM_BASELINES} if MODEL_TYPE == "LGBM" else ABLATION_REFERENCE

WINDOWS = [w.strip() for w in (_ARGS.windows or os.environ.get("PASC_ABLATION_WINDOWS", ",".join(ALL_WINDOWS)))
           .split(",") if w.strip()]
CONFIGS = [c.strip() for c in
           (_ARGS.configs or os.environ.get("PASC_ABLATION_CONFIGS", ",".join(default_ablation_configs(ESTIMATOR))))
           .split(",") if c.strip()]
_unknown = [c for c in CONFIGS if c not in _known]
if _unknown:
    raise SystemExit(f"PASC_ABLATION_CONFIGS not available for estimator {ESTIMATOR}: {_unknown}. "
                     f"Known: {sorted(_known)}")

STRICT = os.environ.get("PASC_ABLATION_STRICT", "1") == "1"
REPRO_TOL = float(os.environ.get("PASC_ABLATION_REPRO_TOL", "1e-6"))
SKIP_EXISTING = os.environ.get("PASC_SKIP_EXISTING", "1") == "1"
MAX_ITERS = int(os.environ.get("PASC_ABLATION_MAX_ITERS", "0") or 0)
N_ITER_RUN = MAX_ITERS if MAX_ITERS else N_ITERATIONS
if MAX_ITERS:
    OUT_DIR = os.path.join(OUT_DIR, "_smoke")   # partial probes never land in the real tree

_expect = os.environ.get("PASC_ABLATION_EXPECT", "").strip()
EXPECTED_N_ROWS, EXPECTED_N_POS = (tuple(int(x) for x in _expect.split(",")) if _expect else (None, None))


def _default_workers():
    n = os.environ.get("LSB_DJOB_NUMPROC", "")
    n = int(n) if n.isdigit() else (os.cpu_count() or 2)
    return max(1, min(15, n - 1))


WORKERS = int(os.environ.get("PASC_ABLATION_WORKERS", str(_default_workers())))


def die(msg):
    print(f"\nABORT: {msg}\n", flush=True)
    raise SystemExit(1)


# ----------------------------------------------------------------------------- data loading
def load_window(window):
    """Load the cached cohort as scripts/run_main_analysis.py does with PASC_REEXTRACT=0."""
    pq_path = os.path.join(COHORT_DIR, f"enhanced_{window}_{COHORT_MODE}_all_patients.parquet")
    fam_path = os.path.join(COHORT_DIR, f"enhanced_{window}_{COHORT_MODE}_families.json")
    for p in (pq_path, fam_path):
        if not os.path.exists(p):
            die(f"missing cohort cache: {p}")

    schema_names = list(pyarrow_pq.ParquetFile(pq_path).schema_arrow.names)
    with open(fam_path) as fh:
        families = json.load(fh)
    configs = build_enhanced_model_configs(families)

    dropped = []
    for col in CALENDAR_DROP_COLS:
        if col in schema_names:
            schema_names.remove(col)
            dropped.append(col)
        for fam, cols in families.items():
            if col in cols:
                families[fam] = [c for c in cols if c != col]
        for cfg, cols in configs.items():
            if col in cols:
                configs[cfg] = [c for c in cols if c != col]

    available = set(schema_names)
    id_col = "person_id" if "person_id" in available else None
    needed, seen = ["label"], {"label"}
    if id_col:
        needed.append(id_col)
        seen.add(id_col)
    for cfg in CONFIGS:
        for c in configs[cfg]:
            if c in available and c not in seen:
                seen.add(c)
                needed.append(c)
    df = pd.read_parquet(pq_path, columns=needed)

    n, n_pos = len(df), int(df["label"].sum())
    if EXPECTED_N_ROWS is not None and (n != EXPECTED_N_ROWS or n_pos != EXPECTED_N_POS):
        die(f"{pq_path} has {n} rows / {n_pos} positives, expected {EXPECTED_N_ROWS} / {EXPECTED_N_POS}")
    if id_col and df[id_col].duplicated().any():
        die(f"{pq_path}: person_id is not unique; the patient hashes would be ambiguous")

    return dict(window=window, df=df, families=families, configs=configs, parquet=pq_path,
                families_path=fam_path, dropped=dropped, id_col=id_col, n_rows=n, n_pos=n_pos)


def rf_dir(window):
    return os.path.join(RF_RESULTS_DIR, window, COHORT_MODE)


def load_rf_iterations(window, config):
    path = os.path.join(rf_dir(window), f"iterations_{config}.csv")
    if not os.path.exists(path):
        die(f"missing RF reference: {path}")
    d = pd.read_csv(path)
    if "model" in d.columns:
        d = d[d["model"] == SELECTION_MODEL]
    return {int(r.iteration): r for r in d.itertuples()}


def load_rf_selections(window, config):
    path = os.path.join(rf_dir(window), f"features_{config}_{SELECTION_MODEL}.json")
    if not os.path.exists(path):
        die(f"missing RF selections: {path}")
    with open(path) as fh:
        records = json.load(fh)
    return {int(r["iteration"]): list(r["selected_features"]) for r in records}


def load_rf_ablation(window, config):
    """RF ablation pairs and column records of one (window, config), for the LightGBM cross-check."""
    d = os.path.join(RF_ABLATION_DIR, window, COHORT_MODE)
    rows_path = os.path.join(d, f"ablation_{config}.csv")
    cols_path = os.path.join(d, f"ablation_columns_{config}.json")
    for p in (rows_path, cols_path):
        if not os.path.exists(p):
            die(f"missing RF ablation output {p}: run the RF ablation first "
                f"(the LightGBM check compares every pair with it)")
    rows = {}
    for r in pd.read_csv(rows_path).to_dict("records"):
        rows.setdefault(int(r["iteration"]), {})[r["arm"]] = r
    with open(cols_path) as fh:
        cols = {int(r["iteration"]): r for r in json.load(fh)}
    return rows, cols


# ----------------------------------------------------------------------------- driver helpers
def _make_parallel(n_jobs):
    for mode in ("generator_unordered", "generator"):
        try:
            return Parallel(n_jobs=n_jobs, backend="loky", return_as=mode)
        except (TypeError, ValueError):
            continue
    return Parallel(n_jobs=n_jobs, backend="loky")


def _done_iterations(path):
    if not (SKIP_EXISTING and os.path.exists(path) and os.path.getsize(path) > 0):
        return set()
    try:
        d = pd.read_csv(path)
    except Exception:
        return set()
    if "iteration" not in d.columns or "arm" not in d.columns:
        return set()
    # a repeat counts as done only when its "full" arm is on disk (the "base" arm may be absent
    # legitimately when no baseline column was selected)
    return set(d.loc[d.arm == "full", "iteration"].astype(int))


def _fmt_eta(seconds):
    seconds = int(max(0, seconds))
    return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


def _worker(X, y, ids, feature_names, selected, baseline_cols, iteration, forced):
    pair = run_paired_ablation_iteration(
        X, y, feature_names, selected, baseline_cols, iteration,
        person_ids=ids, model_type=MODEL_TYPE, random_state_base=RANDOM_STATE_BASE,
        forced_features=forced, compute_shap=False,
    )
    return pair


# ----------------------------------------------------------------------------- one (window, config)
def run_config(wd, config):
    window, df, configs = wd["window"], wd["df"], wd["configs"]
    # LightGBM own-selection baselines: the whole config counts as "baseline", so the pinned selection
    # has no mechanism part and the two arms coincide (one fit, written once as arm "full").
    is_own_baseline = MODEL_TYPE == "LGBM" and config in LGBM_BASELINES
    reference = config if is_own_baseline else ABLATION_REFERENCE[config]

    base_cols_all = check_reference_nesting(configs, config, reference)
    cfg_cols = [c for c in configs[config] if c in df.columns]
    base_cols_all = [c for c in base_cols_all if c in df.columns]

    rf_rows = load_rf_iterations(window, config)
    rf_sel = load_rf_selections(window, config)
    if 1 not in rf_rows:
        die(f"{window}/{config}: no RF iterations found")
    rf_initial = int(rf_rows[1].n_features_initial)
    if len(cfg_cols) != rf_initial:
        die(f"{window}/{config}: config has {len(cfg_cols)} available columns but the RF row records "
            f"n_features_initial={rf_initial}. The parquet or the config builder has drifted.")

    out_dir = os.path.join(OUT_DIR, window, COHORT_MODE)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"ablation_{config}.csv")
    cols_path = os.path.join(out_dir, f"ablation_columns_{config}.json")

    iterations = list(range(1, N_ITER_RUN + 1))
    done = _done_iterations(out_path)
    todo = [i for i in iterations if i not in done]
    RUN_COUNTS[out_path] = dict(fitted_this_run=len(todo), on_disk_before=len(done))
    print(f"\n[{window}/{config} vs {reference}] {len(cfg_cols)} config columns, "
          f"{len(base_cols_all)} baseline columns | {len(todo)} of {len(iterations)} repeats to run "
          f"({len(done)} on disk) | {WORKERS} workers", flush=True)
    if not todo:
        return out_path

    # The _no_eng configurations have no engagement controls, so nothing is forced there.
    forced = (None if config.endswith("_no_eng")
              else (wd["families"].get("engagement_controls", []) or None))

    needed, order = set(), []
    for i in todo:
        if i not in rf_rows or i not in rf_sel:
            die(f"{window}/{config}: repeat {i} missing from the RF reference files")
        rf_seed = int(rf_rows[i].seed)
        if rf_seed != RANDOM_STATE_BASE + i * 1000:
            die(f"{window}/{config} repeat {i}: RF seed {rf_seed} != {RANDOM_STATE_BASE + i * 1000}")
        missing = [n for n in rf_sel[i] if n not in df.columns]
        if missing:
            die(f"{window}/{config} repeat {i}: pinned features absent from the frame: {missing[:5]}")
        if int(rf_rows[i].n_features_boruta) != len(rf_sel[i]):
            die(f"{window}/{config} repeat {i}: features json has {len(rf_sel[i])} columns but "
                f"iterations csv records n_features_boruta={rf_rows[i].n_features_boruta}")
        for n in rf_sel[i]:
            if n not in needed:
                needed.add(n)
                order.append(n)
    # one shared matrix in builder order; each repeat indexes its own columns
    feature_names = [c for c in cfg_cols if c in needed]
    X = np.ascontiguousarray(df[feature_names].to_numpy(dtype=np.float32))
    y = df["label"].to_numpy(dtype=int)
    ids = df[wd["id_col"]].to_numpy() if wd["id_col"] else np.arange(len(y))

    # keep the saved order as a sanity check: selections are stored in builder order
    for i in todo:
        pos = [feature_names.index(c) for c in rf_sel[i]]
        if pos != sorted(pos):
            die(f"{window}/{config} repeat {i}: saved selection is not in builder column order; "
                f"the full arm could not reproduce the original fit")

    # patients are checked against the RF ablation pair of the same split (for a baseline: of its
    # matched mechanism configuration)
    rf_abl_rows, rf_abl_cols = (load_rf_ablation(window, LGBM_MECH_OF_BASELINE.get(config, config))
                                if MODEL_TYPE == "LGBM" else ({}, {}))
    for i in todo if MODEL_TYPE == "LGBM" else ():
        if i not in rf_abl_rows or "full" not in rf_abl_rows[i] or i not in rf_abl_cols:
            die(f"{window}/{config} repeat {i}: missing from the RF ablation output")

    fh = open(out_path, "a" if SKIP_EXISTING else "w", newline="")
    writer = csv.DictWriter(fh, fieldnames=ROW_COLUMNS)
    if fh.tell() == 0:
        writer.writeheader()
        fh.flush()

    columns_record = {}
    if SKIP_EXISTING and os.path.exists(cols_path):
        with open(cols_path) as f:
            columns_record = {int(r["iteration"]): r for r in json.load(f)}

    mismatches = []
    t0, n_done = time.time(), 0
    try:
        tasks = (delayed(_worker)(X, y, ids, feature_names, rf_sel[i], base_cols_all, i, forced) for i in todo)
        for pair in _make_parallel(WORKERS)(tasks):
            i = pair.iteration
            is_rf = MODEL_TYPE == "RF"
            rows = pair_to_rows(pair, window=window, config=config, reference=reference, mode=COHORT_MODE,
                                boruta_perc=BORUTA_PERC, model_type=MODEL_TYPE,
                                orig_auroc=float(rf_rows[i].auroc) if is_rf else None,
                                orig_auprc=float(rf_rows[i].auprc) if is_rf else None,
                                repro_tol=REPRO_TOL)
            full_row = next(r for r in rows if r["arm"] == "full")
            if is_own_baseline:
                rows = [full_row]
                rf_checks = check_patients_against(pair, rf_abl_rows[i]["full"])
                if not all(rf_checks.values()) or pair.mech_cols:
                    die(f"{window}/{config} repeat {i}: own-selection baseline fails its checks: {rf_checks}, "
                        f"mechanism columns {pair.mech_cols}")
                full_row.update(rf_checks, variant=LGBM_BASELINES[config], arm_role=BASELINE_ARM_ROLE,
                                hyperparameter_policy=HYPERPARAM_POLICY)
            elif not is_rf:
                # The LightGBM full arm is not the original RF model, so there is nothing to reproduce;
                # instead every pair must match the RF ablation pair (patients and columns).
                rf_checks = check_against_rf(pair, rf_abl_rows[i], rf_abl_cols[i])
                if not all(rf_checks.values()):
                    die(f"{window}/{config} repeat {i}: LightGBM pair does not match the RF ablation pair: "
                        f"{[k for k, v in rf_checks.items() if not v]}")
                for r in rows:
                    r.update(rf_checks, variant=_LGBM_VARIANT[config], arm_role=ARM_ROLE[r["arm"]],
                             hyperparameter_policy=HYPERPARAM_POLICY)
            elif not full_row["reproduces_original"]:
                mismatches.append((i, full_row["abs_diff_orig_auroc"], full_row["abs_diff_orig_auprc"]))
                if STRICT:
                    die(f"{window}/{config} repeat {i}: full arm AUROC={pair.full.auroc:.6f} / "
                        f"AUPRC={pair.full.auprc:.6f} does not reproduce the original "
                        f"{rf_rows[i].auroc:.6f} / {rf_rows[i].auprc:.6f} (tol {REPRO_TOL}). "
                        f"Set PASC_ABLATION_STRICT=0 to record and continue.")
            for r in rows:
                writer.writerow(r)
            fh.flush()
            os.fsync(fh.fileno())
            columns_record[i] = dict(iteration=i, seed=pair.seed, baseline_cols=pair.baseline_cols,
                                     mech_cols=pair.mech_cols, forced_present=pair.forced_present,
                                     flags=pair.flags)

            n_done += 1
            elapsed = time.time() - t0
            eta = elapsed / n_done * (len(todo) - n_done)
            base_s = f"{pair.base.auroc:.4f}/{pair.base.auprc:.4f}" if pair.base is not None else "   --   "
            if is_rf:
                status = f"repro {'ok' if full_row['reproduces_original'] else 'MISMATCH'}"
            else:
                status = (f"rf-check ok | trees {pair.full.extra.get('best_iteration')}/"
                          f"{pair.base.extra.get('best_iteration') if pair.base is not None else '-'}")
            print(f"  [{window}/{config}] rep {i:>3} | base {base_s} | full {pair.full.auroc:.4f}/"
                  f"{pair.full.auprc:.4f} | dAUROC={pair.d_auroc:+.4f} dAUPRC={pair.d_auprc:+.4f} | "
                  f"cols {len(pair.baseline_cols)}+{len(pair.mech_cols)} | {status} | "
                  f"{n_done}/{len(todo)}, {_fmt_eta(elapsed)} elapsed, eta {_fmt_eta(eta)}", flush=True)
    except KeyboardInterrupt:
        print(f"\n  interrupted -- {n_done} repeats written to {os.path.relpath(out_path, BASE)}; rerun to resume",
              flush=True)
        raise
    finally:
        fh.close()
        with open(cols_path, "w") as f:
            json.dump([columns_record[k] for k in sorted(columns_record)], f, indent=2)

    if mismatches:
        print(f"  [{window}/{config}] WARNING: {len(mismatches)} repeats did not reproduce the original "
              f"mechanism fit (recorded in reproduces_original)", flush=True)
    return out_path


def package_versions():
    out = dict(python=sys.version.split()[0])
    for dist in ("lightgbm", "scikit-learn", "Boruta", "numpy", "pandas", "joblib"):
        try:
            out[dist.lower().replace("-", "_")] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            out[dist.lower().replace("-", "_")] = None
    return out


def estimator_detail():
    if MODEL_TYPE == "RF":
        return dict(
            param_grid=RF_PARAM_GRID,
            gridsearch=dict(scoring="accuracy", cv="StratifiedKFold(5, shuffle=True, random_state=seed)",
                            refit=True),
            estimator="RandomForestClassifier(random_state=seed, n_jobs=1) via "
                      "pasc.modeling.pipeline.fit_and_evaluate",
        )
    return dict(
        param_grid=_pipeline.LGBM_PARAM_GRID,
        fixed_params=_pipeline.LGBM_FIXED_PARAMS,
        tuning=dict(scoring=_pipeline.LGBM_TUNING_SCORING,
                    cv="StratifiedKFold(5, shuffle=True, random_state=seed) on the balanced training rows",
                    max_estimators=_pipeline.LGBM_MAX_ESTIMATORS,
                    early_stopping_rounds=_pipeline.LGBM_EARLY_STOPPING_ROUNDS,
                    early_stopping_metric=_pipeline.LGBM_EARLY_STOPPING_METRIC,
                    early_stopping_on="inner validation fold",
                    also_logged=["cv_auroc", "cv_auprc"],
                    refit_rule=_pipeline.LGBM_REFIT_RULE),
        estimator=f"LGBMClassifier(random_state=seed, n_jobs={_pipeline.N_JOBS}, **fixed_params) via "
                  "pasc.modeling.pipeline.fit_and_evaluate_lgbm",
        hyperparameter_policy=HYPERPARAM_POLICY,
        hyperparameter_policy_note="comparator (base) re-tuned independently, as the RF ablation's base arm",
        arms=dict(full="augmented: every column of the RF Boruta selection",
                  base="comparator: the clinical (matched-baseline) columns of that same selection"),
        rf_ablation_dir=os.path.relpath(RF_ABLATION_DIR, BASE),
    )


RUN_COUNTS = {}   # out_path -> repeats fitted by this run / already on disk


def manifest_path():
    """One manifest per (windows, configs) run, so parallel per-window jobs never overwrite each other."""
    cfg = "+".join(CONFIGS) if len(CONFIGS) <= 3 else (
        f"{len(CONFIGS)}configs_{hashlib.sha256(','.join(CONFIGS).encode()).hexdigest()[:8]}")
    return os.path.join(OUT_DIR, "manifests", f"manifest_{'+'.join(WINDOWS)}_{cfg}.json")


def _rows_on_disk(path):
    try:
        d = pd.read_csv(path, usecols=["arm"])
        return int((d.arm == "full").sum())
    except Exception:
        return None


def write_manifest(window_detail, paths):
    manifest = dict(
        timestamp=datetime.now().isoformat(timespec="seconds"),
        script=os.path.basename(__file__),
        purpose="Paired ablation: baseline-selected columns alone vs. plus selected mechanism columns, "
                "same split and balanced sample, Boruta selection pinned to the main run",
        windows=WINDOWS,
        configs={c: dict(reference=ABLATION_REFERENCE.get(c, f"{c} (own selection, LightGBM baseline)"))
                 for c in CONFIGS},
        cohort_mode=COHORT_MODE, model=MODEL_TYPE, estimator_flag=ESTIMATOR,
        n_iterations=N_ITER_RUN, random_state_base=RANDOM_STATE_BASE, seed_formula="42 + iteration * 1000",
        selection_source="pinned to features_<config>_RF.json of results/main (never re-run)",
        boruta_perc=BORUTA_PERC,
        **estimator_detail(),
        calendar_drop_cols=CALENDAR_DROP_COLS,
        strict_reproduction=STRICT, reproduction_tolerance=REPRO_TOL,
        workers=WORKERS,
        versions=package_versions(),
        rf_reference_dir=os.path.relpath(RF_RESULTS_DIR, BASE),
        windows_detail=window_detail,
        outputs=[os.path.relpath(p, BASE) for p in paths],
        repeats=({os.path.relpath(p, BASE): dict(**RUN_COUNTS.get(p, {}), on_disk_after=_rows_on_disk(p))
                  for p in paths}),
        notes=[
            "Neither arm reruns the prevalence filter or Boruta: the pinned selection passed both on "
            "this exact balanced training sample in the main run.",
            ("The full arm equals the original mechanism model (same columns, order, seed, grid); "
             "reproduces_original records whether its AUROC/AUPRC matched within tolerance."
             if MODEL_TYPE == "RF" else
             "LightGBM: every pair was checked against the RF ablation pair (test and balanced-training "
             "patients, comparator and mechanism columns); re-applying the prevalence filter to the "
             "pinned columns dropped nothing."),
            "Patient hashes are SHA-256 over the sorted person_ids of the rows each arm was fitted on.",
            "repeats: fitted_this_run = 0 with on_disk_after = 100 means the manifest was written by a "
            "resume pass that fitted nothing (the rows come from an earlier run with the same settings).",
        ],
    )
    path = manifest_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"\nManifest: {os.path.relpath(path, BASE)}", flush=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 78)
    print(f"PAIRED MECHANISM ABLATION (Boruta selection pinned to the main run) | estimator {MODEL_TYPE}")
    print("=" * 78)
    print(f"  versions  : {package_versions()}")
    if MODEL_TYPE == "LGBM":
        print(f"  tuning    : {_pipeline.LGBM_PARAM_GRID}, scoring {_pipeline.LGBM_TUNING_SCORING}, "
              f"<= {_pipeline.LGBM_MAX_ESTIMATORS} trees, early stop {_pipeline.LGBM_EARLY_STOPPING_ROUNDS} "
              f"({_pipeline.LGBM_EARLY_STOPPING_METRIC}); hyperparameter policy {HYPERPARAM_POLICY}")
    print(f"  windows   : {WINDOWS}\n  configs   : {CONFIGS}\n  repeats   : {N_ITER_RUN}\n"
          f"  workers   : {WORKERS}\n  strict    : {STRICT} (tol {REPRO_TOL})\n"
          f"  RF ref    : {os.path.relpath(RF_RESULTS_DIR, BASE)}\n  output    : {os.path.relpath(OUT_DIR, BASE)}",
          flush=True)

    window_detail, paths = {}, []
    for window in WINDOWS:
        wd = load_window(window)
        print(f"\n{'=' * 78}\nWINDOW {window}: {wd['n_rows']} rows, {wd['n_pos']} positives, "
              f"id column = {wd['id_col'] or 'row index'}, calendar dropped = {wd['dropped'] or 'none'}",
              flush=True)
        window_detail[window] = dict(parquet=os.path.relpath(wd["parquet"], BASE), n_rows=wd["n_rows"],
                                     n_pos=wd["n_pos"], id_col=wd["id_col"], calendar_dropped=wd["dropped"])
        for config in CONFIGS:
            paths.append(run_config(wd, config))
        del wd

    write_manifest(window_detail, paths)
    print(f"\nDone. Next: python scripts/ablation_tests.py{' --estimator lgbm' if MODEL_TYPE == 'LGBM' else ''}",
          flush=True)


if __name__ == "__main__":
    main()
