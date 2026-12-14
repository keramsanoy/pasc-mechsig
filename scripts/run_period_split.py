#!/usr/bin/env python
"""
scripts/run_period_split.py -- index-period sensitivity analysis of the paired ablation.

Standalone. Imports the pipeline primitives from pasc.modeling.pipeline, the paired design from
pasc.analysis.ablation and the period logic from pasc.analysis.period; never redefines them.
Reads the cached per-window matrices and the cohort table, and writes ONLY under
results/ablation/perc97/period_split/ (RF) or results/ablation_lgbm/perc97/period_split/ (LightGBM).
Nothing in results/main/, results/ablation/perc97/<window>/ or results/ablation_lgbm/ is touched.

WHAT IT ANSWERS
---------------
Does the mechanism-feature gain hold before and after 1 October 2021? Patients are split by COVID-19
index date into early (< 2021-10-01) and late (>= 2021-10-01), and inside each stratum the primary
comparison of results/ablation/perc97 is rerun from scratch: mechsig_all against its matched clinical
model (the baseline_ext columns of the same Boruta selection), six windows, 100 splits.

PER SPLIT (stratum s, window w, repeat i, seed 42 + 1000*i)
  split       train_test_split(test_size=0.2, random_state=seed, stratify=y) on the stratum's rows
  balance     pasc.modeling.pipeline.balance_training_set(..., random_state=seed)
  filter      prevalence_filter (< 1 %) on the balanced training rows, engagement controls forced
  selection   boruta_select(perc 97, 50 rounds, 500 trees, depth 7), engagement controls forced;
              RE-RUN inside the stratum (not pinned to the main run)
  arms        full = every selected column (the mechanism model as run_single_iteration fits it,
              checked); base = the selected baseline_ext columns (matched clinical model)
  fitting     pasc.modeling.pipeline.fit_and_evaluate per arm: median imputation and
              GridSearchCV(RF_PARAM_GRID, accuracy, StratifiedKFold(5, shuffle, seed)) on the
              balanced training rows; AUROC / AUPRC on the stratum's untouched test part
  calendar    f_ext_index_year_month withheld, as in the main run

LIGHTGBM  (--estimator lgbm, or PASC_PERIOD_ESTIMATOR=lgbm)
  The same strata, splits and balanced samples, with the stratum's RF Boruta selection pinned (as the
  full-cohort LightGBM check pins the main RF selection): augmented = every selected column,
  comparator = its clinical columns, each re-tuned with fit_and_evaluate_lgbm. Every pair is checked
  against the stratum's RF pair (patients and columns); the RF run of the same stratum and window must
  exist first.

TRAINING CASES
  Before fitting, the cases in the training part of every split are counted, printed and written to
  training_cases.csv; a warning is printed (and kept in the manifest) when a stratum has fewer than
  300 training cases in any split.

OUTPUT  <root>/<stratum>/<window>/strict/
  ablation_mechsig_all.csv            one row per (split, arm), with the stratum and selection counts
  ablation_columns_mechsig_all.json   selected baseline / mechanism columns per split
  training_cases.csv                  cases per training and test part, per split
  <root>/manifests/manifest_<estimator>_<strata>_<windows>.json
Then: python scripts/period_split_tables.py

ENVIRONMENT
  PASC_PERIOD_ESTIMATOR   rf (default) or lgbm; the --estimator flag overrides it
  PASC_PERIOD_STRATA      default "early,late"
  PASC_PERIOD_WINDOWS     default all six: "w0_21,w0_30,w0_60,w0_90,w30_60,w60_90"
  PASC_PERIOD_WORKERS     default min(15, LSB_DJOB_NUMPROC-1)
  PASC_PERIOD_MAX_ITERS=n first n splits only (timing probe; writes to <root>/_smoke/)
  PASC_SKIP_EXISTING      default 1: resume, skipping splits already on disk
  PASC_PERIOD_EXPECT="rows,positives"  refuse a cache whose whole cohort differs
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
# pasc.modeling.pipeline reads this at import time. Parallelism is across splits, so every worker
# stays single-threaded (forest results do not depend on n_jobs).
os.environ.setdefault("ANTONY_N_JOBS", "1")

import argparse
import csv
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
    REPO_ROOT, COHORT_DIR as _COHORT_DIR, MAIN_RESULTS_DIR, PERIOD_SPLIT_RESULTS_DIR, PERIOD_SPLIT_LGBM_RESULTS_DIR,
)
from pasc.features.enhanced import build_enhanced_model_configs  # noqa: E402
from pasc.modeling import pipeline as _pipeline  # noqa: E402
from pasc.analysis.ablation import (  # noqa: E402
    ARM_ROLE, HYPERPARAM_POLICY, LGBM_VARIANTS, check_against_rf, check_reference_nesting,
    run_paired_ablation_iteration,
)
from pasc.analysis.period import (  # noqa: E402
    MECH_CONFIG, MIN_TRAIN_CASES, PERIOD_CUTOFF, REFERENCE_CONFIG, STRATA, assign_period, low_training_cases,
    period_row_columns, period_rows, run_stratum_iteration, training_case_counts,
)

BASE = str(REPO_ROOT)

# ----------------------------------------------------------------------------- configuration
_ap = argparse.ArgumentParser(description="Paired ablation refitted inside each index-period stratum")
_ap.add_argument("--estimator", choices=("rf", "lgbm"),
                 default=os.environ.get("PASC_PERIOD_ESTIMATOR", "rf").strip().lower())
ESTIMATOR = _ap.parse_args().estimator
MODEL_TYPE = "LGBM" if ESTIMATOR == "lgbm" else "RF"

# The main run's settings (scripts/run_main_analysis.py, thesis Table 3.5)
COHORT_MODE = "strict"
N_ITERATIONS = 100
RANDOM_STATE_BASE = 42
BORUTA_PERC = 97
BORUTA_MAX_ITER = 50
BORUTA_N_ESTIMATORS = 500
CALENDAR_DROP_COLS = ["f_ext_index_year_month"]
ALL_WINDOWS = ["w0_21", "w0_30", "w0_60", "w0_90", "w30_60", "w60_90"]

COHORT_DIR = str(_COHORT_DIR)
COHORT_TABLE = os.path.join(COHORT_DIR, f"combined_{COHORT_MODE}_all_patients.parquet")
RF_MAIN_DIR = os.path.join(str(MAIN_RESULTS_DIR), f"perc{BORUTA_PERC}")
RF_ROOT = str(PERIOD_SPLIT_RESULTS_DIR)
OUT_ROOT = str(PERIOD_SPLIT_LGBM_RESULTS_DIR if MODEL_TYPE == "LGBM" else PERIOD_SPLIT_RESULTS_DIR)
ROW_COLUMNS = period_row_columns(MODEL_TYPE)

STRATA_RUN = [s.strip() for s in os.environ.get("PASC_PERIOD_STRATA", ",".join(STRATA)).split(",") if s.strip()]
WINDOWS = [w.strip() for w in os.environ.get("PASC_PERIOD_WINDOWS", ",".join(ALL_WINDOWS)).split(",") if w.strip()]
for _bad, _known in ((set(STRATA_RUN) - set(STRATA), STRATA), (set(WINDOWS) - set(ALL_WINDOWS), ALL_WINDOWS)):
    if _bad:
        raise SystemExit(f"unknown stratum or window: {sorted(_bad)}; known: {list(_known)}")

SKIP_EXISTING = os.environ.get("PASC_SKIP_EXISTING", "1") == "1"
MAX_ITERS = int(os.environ.get("PASC_PERIOD_MAX_ITERS", "0") or 0)
N_ITER_RUN = MAX_ITERS if MAX_ITERS else N_ITERATIONS
if MAX_ITERS:   # partial probes never land in the real tree
    OUT_ROOT = os.path.join(OUT_ROOT, "_smoke")
    RF_ROOT = os.path.join(RF_ROOT, "_smoke")

_expect = os.environ.get("PASC_PERIOD_EXPECT", "").strip()
EXPECTED_N_ROWS, EXPECTED_N_POS = (tuple(int(x) for x in _expect.split(",")) if _expect else (None, None))


def _default_workers():
    n = os.environ.get("LSB_DJOB_NUMPROC", "")
    n = int(n) if n.isdigit() else (os.cpu_count() or 2)
    return max(1, min(15, n - 1))


WORKERS = int(os.environ.get("PASC_PERIOD_WORKERS", str(_default_workers())))

WARNINGS = []      # low training-case counts, kept in the manifest
RUN_COUNTS = {}    # out_path -> splits fitted by this run / on disk before
STRATUM_DETAIL = {}


def die(msg):
    print(f"\nABORT: {msg}\n", flush=True)
    raise SystemExit(1)


# ----------------------------------------------------------------------------- data loading
def load_index_dates():
    if not os.path.exists(COHORT_TABLE):
        die(f"missing cohort table: {COHORT_TABLE}")
    dates = pd.read_parquet(COHORT_TABLE, columns=["person_id", "covid_index_date"])
    if dates["person_id"].duplicated().any():
        die(f"{COHORT_TABLE}: person_id is not unique")
    return dates


def load_window(window, dates):
    """The cached matrix of one window as the main run loads it (PASC_REEXTRACT=0), plus each row's stratum."""
    pq_path = os.path.join(COHORT_DIR, f"enhanced_{window}_{COHORT_MODE}_all_patients.parquet")
    fam_path = os.path.join(COHORT_DIR, f"enhanced_{window}_{COHORT_MODE}_families.json")
    for p in (pq_path, fam_path):
        if not os.path.exists(p):
            die(f"missing cohort cache: {p}")

    available = set(pyarrow_pq.ParquetFile(pq_path).schema_arrow.names) - set(CALENDAR_DROP_COLS)
    with open(fam_path) as fh:
        families = json.load(fh)
    configs = build_enhanced_model_configs(families)
    for cfg in configs:
        configs[cfg] = [c for c in configs[cfg] if c not in CALENDAR_DROP_COLS]

    cfg_cols = [c for c in configs[MECH_CONFIG] if c in available]
    base_cols = [c for c in check_reference_nesting(configs, MECH_CONFIG, REFERENCE_CONFIG) if c in available]
    if cfg_cols[:len(base_cols)] != base_cols:
        die(f"{window}: the {REFERENCE_CONFIG} columns are not the leading columns of {MECH_CONFIG}; the full "
            f"arm would not be the main pipeline's fit")
    df = pd.read_parquet(pq_path, columns=["person_id", "label"] + cfg_cols)

    n, n_pos = len(df), int(df["label"].sum())
    if EXPECTED_N_ROWS is not None and (n != EXPECTED_N_ROWS or n_pos != EXPECTED_N_POS):
        die(f"{pq_path} has {n} rows / {n_pos} positives, expected {EXPECTED_N_ROWS} / {EXPECTED_N_POS}")
    if df["person_id"].duplicated().any():
        die(f"{pq_path}: person_id is not unique; the patient hashes would be ambiguous")

    # Drift check against the main run: the candidate pool must be the one it fitted.
    main_iter = os.path.join(RF_MAIN_DIR, window, COHORT_MODE, f"iterations_{MECH_CONFIG}.csv")
    if os.path.exists(main_iter):
        n_init = int(pd.read_csv(main_iter, usecols=["n_features_initial"])["n_features_initial"].iloc[0])
        if n_init != len(cfg_cols):
            die(f"{window}: {len(cfg_cols)} {MECH_CONFIG} columns but the main run recorded "
                f"n_features_initial={n_init}; the parquet or the config builder has drifted")

    m = df[["person_id"]].merge(dates, on="person_id", how="left", validate="one_to_one")
    if m["covid_index_date"].isna().any():
        die(f"{window}: {int(m['covid_index_date'].isna().sum())} patients have no index date in {COHORT_TABLE}")
    stratum = assign_period(m["covid_index_date"])

    forced = families.get("engagement_controls", []) or None
    return dict(window=window, df=df, stratum=stratum, cfg_cols=cfg_cols, base_cols=base_cols, forced=forced,
                parquet=pq_path, n_rows=n, n_pos=n_pos)


def load_rf_pairs(stratum, window):
    """The RF rows and column records of one stratum and window (for the LightGBM run)."""
    d = os.path.join(RF_ROOT, stratum, window, COHORT_MODE)
    rows_path = os.path.join(d, f"ablation_{MECH_CONFIG}.csv")
    cols_path = os.path.join(d, f"ablation_columns_{MECH_CONFIG}.json")
    for p in (rows_path, cols_path):
        if not os.path.exists(p):
            die(f"missing RF period output {p}: run the RF period split of this stratum and window first")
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
    return set(d.loc[d.arm == "full", "iteration"].astype(int))


def _fmt_eta(seconds):
    seconds = int(max(0, seconds))
    return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


def _rf_worker(X, y, ids, feature_names, base_cols, iteration, forced, settings):
    return run_stratum_iteration(X, y, feature_names, base_cols, iteration, person_ids=ids,
                                 forced_features=forced, **settings)


def _lgbm_worker(X, y, ids, feature_names, selected, base_cols, iteration, forced, random_state_base):
    pair = run_paired_ablation_iteration(X, y, feature_names, selected, base_cols, iteration, person_ids=ids,
                                         model_type="LGBM", random_state_base=random_state_base,
                                         forced_features=forced, compute_shap=False)
    return pair, None


# ----------------------------------------------------------------------------- one (stratum, window)
def run_stratum_window(wd, stratum):
    window = wd["window"]
    mask = wd["stratum"] == stratum
    df = wd["df"]
    X = np.ascontiguousarray(df.loc[mask, wd["cfg_cols"]].to_numpy(dtype=np.float32))
    y = df.loc[mask, "label"].to_numpy(dtype=int)
    ids = df.loc[mask, "person_id"].to_numpy()
    n, n_pos = len(y), int(y.sum())

    out_dir = os.path.join(OUT_ROOT, stratum, window, COHORT_MODE)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"ablation_{MECH_CONFIG}.csv")
    cols_path = os.path.join(out_dir, f"ablation_columns_{MECH_CONFIG}.json")

    iterations = list(range(1, N_ITER_RUN + 1))
    counts = training_case_counts(y, iterations, RANDOM_STATE_BASE)
    counts.insert(0, "feature_window", window)
    counts.insert(0, "stratum", stratum)
    counts.to_csv(os.path.join(out_dir, "training_cases.csv"), index=False)
    tp = counts["n_train_pos"]
    print(f"\n[{stratum}/{window}] {n} patients, {n_pos} cases ({n_pos / n:.4%}) | training cases per split: "
          f"min {tp.min()}, median {tp.median():.0f}, max {tp.max()} | {MODEL_TYPE}", flush=True)
    low = low_training_cases(counts)
    if len(low):
        msg = (f"{stratum}/{window}: {len(low)} of {len(counts)} splits have fewer than {MIN_TRAIN_CASES} "
               f"training cases (min {int(low.n_train_pos.min())})")
        WARNINGS.append(msg)
        print(f"  WARNING: {msg}", flush=True)
    STRATUM_DETAIL[f"{stratum}/{window}"] = dict(
        n_patients=n, n_cases=n_pos, train_cases_min=int(tp.min()), train_cases_median=float(tp.median()),
        train_cases_max=int(tp.max()), below_min_train_cases=bool(len(low)))
    n_train_pos = dict(zip(counts["iteration"], counts["n_train_pos"]))

    done = _done_iterations(out_path)
    todo = [i for i in iterations if i not in done]
    RUN_COUNTS[out_path] = dict(fitted_this_run=len(todo), on_disk_before=len(done))
    print(f"  {len(wd['cfg_cols'])} {MECH_CONFIG} columns, {len(wd['base_cols'])} {REFERENCE_CONFIG} columns | "
          f"{len(todo)} of {len(iterations)} splits to run ({len(done)} on disk) | {WORKERS} workers", flush=True)
    if not todo:
        return out_path

    rf_rows, rf_cols = load_rf_pairs(stratum, window) if MODEL_TYPE == "LGBM" else ({}, {})
    for i in todo if MODEL_TYPE == "LGBM" else ():
        if i not in rf_rows or "full" not in rf_rows[i] or i not in rf_cols:
            die(f"{stratum}/{window} split {i}: missing from the RF period output")

    fh = open(out_path, "a" if SKIP_EXISTING else "w", newline="")
    writer = csv.DictWriter(fh, fieldnames=ROW_COLUMNS)
    if fh.tell() == 0:
        writer.writeheader()
        fh.flush()
    columns_record = {}
    if SKIP_EXISTING and os.path.exists(cols_path):
        with open(cols_path) as f:
            columns_record = {int(r["iteration"]): r for r in json.load(f)}

    settings = dict(random_state_base=RANDOM_STATE_BASE, boruta_perc=BORUTA_PERC,
                    boruta_max_iter=BORUTA_MAX_ITER, boruta_n_estimators=BORUTA_N_ESTIMATORS)
    if MODEL_TYPE == "RF":
        tasks = (delayed(_rf_worker)(X, y, ids, wd["cfg_cols"], wd["base_cols"], i, wd["forced"], settings)
                 for i in todo)
    else:
        tasks = (delayed(_lgbm_worker)(X, y, ids, wd["cfg_cols"],
                                       list(rf_cols[i]["baseline_cols"]) + list(rf_cols[i]["mech_cols"]),
                                       wd["base_cols"], i, wd["forced"], RANDOM_STATE_BASE)
                 for i in todo)

    t0, n_done = time.time(), 0
    try:
        for pair, info in _make_parallel(WORKERS)(tasks):
            i = pair.iteration
            if MODEL_TYPE == "RF":
                counts_i = dict(n_features_initial=info["n_features_initial"],
                                n_features_filtered=info["n_features_filtered"],
                                n_features_boruta=info["n_features_boruta"])
                if info["n_train_pos"] != n_train_pos[i]:
                    die(f"{stratum}/{window} split {i}: {info['n_train_pos']} training cases in the fit, "
                        f"{n_train_pos[i]} in the pre-count")
            else:
                counts_i = {k: rf_cols[i][k] for k in ("n_features_initial", "n_features_filtered",
                                                       "n_features_boruta")}
            rows = period_rows(pair, stratum=stratum, window=window, model_type=MODEL_TYPE,
                               n_train_pos=n_train_pos[i], boruta_perc=BORUTA_PERC, **counts_i)
            status = "main-pipeline fit ok"
            if MODEL_TYPE == "LGBM":
                rf_checks = check_against_rf(pair, rf_rows[i], rf_cols[i])
                if not all(rf_checks.values()):
                    die(f"{stratum}/{window} split {i}: LightGBM pair does not match the RF pair: "
                        f"{[k for k, v in rf_checks.items() if not v]}")
                for r in rows:
                    r.update(rf_checks, variant=LGBM_VARIANTS[MECH_CONFIG], arm_role=ARM_ROLE[r["arm"]],
                             hyperparameter_policy=HYPERPARAM_POLICY)
                status = (f"rf-check ok | trees {pair.full.extra.get('best_iteration')}/"
                          f"{pair.base.extra.get('best_iteration') if pair.base is not None else '-'}")
            for r in rows:
                writer.writerow(r)
            fh.flush()
            os.fsync(fh.fileno())
            columns_record[i] = dict(iteration=i, seed=pair.seed, stratum=stratum, baseline_cols=pair.baseline_cols,
                                     mech_cols=pair.mech_cols, forced_present=pair.forced_present, flags=pair.flags,
                                     **counts_i)

            n_done += 1
            elapsed = time.time() - t0
            eta = elapsed / n_done * (len(todo) - n_done)
            base_s = f"{pair.base.auroc:.4f}/{pair.base.auprc:.4f}" if pair.base is not None else "   --   "
            print(f"  [{stratum}/{window}] split {i:>3} | train cases {n_train_pos[i]} | base {base_s} | "
                  f"full {pair.full.auroc:.4f}/{pair.full.auprc:.4f} | dAUROC={pair.d_auroc:+.4f} "
                  f"dAUPRC={pair.d_auprc:+.4f} | cols {len(pair.baseline_cols)}+{len(pair.mech_cols)} | {status} | "
                  f"{n_done}/{len(todo)}, {_fmt_eta(elapsed)} elapsed, eta {_fmt_eta(eta)}", flush=True)
    except KeyboardInterrupt:
        print(f"\n  interrupted -- {n_done} splits written to {os.path.relpath(out_path, BASE)}; rerun to resume",
              flush=True)
        raise
    finally:
        fh.close()
        with open(cols_path, "w") as f:
            json.dump([columns_record[k] for k in sorted(columns_record)], f, indent=2)
    return out_path


# ----------------------------------------------------------------------------- manifest
def package_versions():
    out = dict(python=sys.version.split()[0])
    for dist in ("lightgbm", "scikit-learn", "Boruta", "numpy", "pandas", "joblib"):
        try:
            out[dist.lower().replace("-", "_")] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            out[dist.lower().replace("-", "_")] = None
    return out


def _rows_on_disk(path):
    try:
        return int((pd.read_csv(path, usecols=["arm"]).arm == "full").sum())
    except Exception:
        return None


def write_manifest(window_detail, paths):
    if MODEL_TYPE == "RF":
        estimator = dict(param_grid=_pipeline.RF_PARAM_GRID,
                         selection=dict(source="re-run inside the stratum", prevalence_filter="< 1 % on the balanced "
                                        "training rows", boruta_perc=BORUTA_PERC, boruta_max_iter=BORUTA_MAX_ITER,
                                        boruta_n_estimators=BORUTA_N_ESTIMATORS, boruta_max_depth=7,
                                        forced="engagement controls"),
                         fitting="pasc.modeling.pipeline.fit_and_evaluate per arm")
    else:
        estimator = dict(param_grid=_pipeline.LGBM_PARAM_GRID, fixed_params=_pipeline.LGBM_FIXED_PARAMS,
                         max_estimators=_pipeline.LGBM_MAX_ESTIMATORS,
                         early_stopping_rounds=_pipeline.LGBM_EARLY_STOPPING_ROUNDS,
                         early_stopping_metric=_pipeline.LGBM_EARLY_STOPPING_METRIC,
                         tuning_scoring=_pipeline.LGBM_TUNING_SCORING, refit_rule=_pipeline.LGBM_REFIT_RULE,
                         selection=dict(source="pinned to the stratum's RF Boruta selection",
                                        rf_root=os.path.relpath(RF_ROOT, BASE)),
                         hyperparameter_policy=HYPERPARAM_POLICY,
                         fitting="pasc.modeling.pipeline.fit_and_evaluate_lgbm per arm")
    manifest = dict(
        timestamp=datetime.now().isoformat(timespec="seconds"), script=os.path.basename(__file__),
        purpose="Index-period sensitivity analysis: the paired ablation of mechsig_all against its matched "
                "clinical model, refitted from the prevalence filter on inside each index-date stratum",
        model=MODEL_TYPE, estimator_flag=ESTIMATOR, period_cutoff=str(PERIOD_CUTOFF.date()),
        strata={"early": f"covid_index_date < {PERIOD_CUTOFF.date()}",
                "late": f"covid_index_date >= {PERIOD_CUTOFF.date()}"},
        strata_run=STRATA_RUN, windows=WINDOWS, config=MECH_CONFIG, reference=REFERENCE_CONFIG,
        arms=dict(full="every column of the stratum's Boruta selection (mechanism model)",
                  base="the baseline_ext columns of that selection (matched clinical model)"),
        cohort_mode=COHORT_MODE, n_iterations=N_ITER_RUN, random_state_base=RANDOM_STATE_BASE,
        seed_formula="42 + iteration * 1000, split of the stratum's rows", **estimator,
        calendar_drop_cols=CALENDAR_DROP_COLS, min_train_cases_warning=MIN_TRAIN_CASES, warnings=WARNINGS,
        strata_detail=STRATUM_DETAIL, workers=WORKERS, versions=package_versions(),
        index_dates=os.path.relpath(COHORT_TABLE, BASE), windows_detail=window_detail,
        outputs=[os.path.relpath(p, BASE) for p in paths],
        repeats={os.path.relpath(p, BASE): dict(**RUN_COUNTS.get(p, {}), on_disk_after=_rows_on_disk(p))
                 for p in paths},
    )
    name = f"manifest_{ESTIMATOR}_{'+'.join(STRATA_RUN)}_{'+'.join(WINDOWS)}.json"
    path = os.path.join(OUT_ROOT, "manifests", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"\nManifest: {os.path.relpath(path, BASE)}", flush=True)


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    print("=" * 78)
    print(f"INDEX-PERIOD SPLIT ({PERIOD_CUTOFF.date()}) OF THE PAIRED ABLATION | estimator {MODEL_TYPE}")
    print("=" * 78)
    print(f"  versions : {package_versions()}\n  strata   : {STRATA_RUN}\n  windows  : {WINDOWS}\n"
          f"  splits   : {N_ITER_RUN}\n  workers  : {WORKERS}\n  output   : {os.path.relpath(OUT_ROOT, BASE)}",
          flush=True)

    dates = load_index_dates()
    window_detail, paths = {}, []
    for window in WINDOWS:
        wd = load_window(window, dates)
        sizes = {s: dict(n=int((wd["stratum"] == s).sum()),
                         cases=int(wd["df"]["label"].to_numpy()[wd["stratum"] == s].sum())) for s in STRATA}
        print(f"\n{'=' * 78}\nWINDOW {window}: {wd['n_rows']} rows, {wd['n_pos']} positives | "
              + " | ".join(f"{s}: {v['n']} rows, {v['cases']} cases" for s, v in sizes.items()), flush=True)
        window_detail[window] = dict(parquet=os.path.relpath(wd["parquet"], BASE), n_rows=wd["n_rows"],
                                     n_pos=wd["n_pos"], strata=sizes, n_config_cols=len(wd["cfg_cols"]),
                                     n_baseline_cols=len(wd["base_cols"]))
        for stratum in STRATA_RUN:
            paths.append(run_stratum_window(wd, stratum))
        del wd

    write_manifest(window_detail, paths)
    if WARNINGS:
        print("\nWARNINGS:\n  " + "\n  ".join(WARNINGS), flush=True)
    print("\nDone. Next: python scripts/period_split_tables.py", flush=True)


if __name__ == "__main__":
    main()
