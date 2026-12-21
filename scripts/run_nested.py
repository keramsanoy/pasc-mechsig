#!/usr/bin/env python
"""
scripts/run_nested.py -- strictly nested incremental analysis: mechanism columns on top of the clinical model.

Standalone. Imports the pipeline primitives from pasc.modeling.pipeline and the nested design from
pasc.analysis.nested; never redefines them. Reads the cached per-window matrices, the main run's random-forest
selections (results/main/perc97) and the LightGBM own-selection baselines (results/ablation_lgbm/perc97), and
writes ONLY under results/nested/perc97 (random forest) and results/nested_lgbm/perc97 (LightGBM). No existing
result is touched.

DESIGN (per window and split i, seed 42 + 1000*i, the main pipeline's split and balanced training sample)
  arm A  baseline   the extended clinical baseline (baseline_ext, or _no_td / _no_eng): Boruta on the clinical
                    candidates alone. Full cohort: the main run's selection features_<reference>_RF.json, refitted
                    and checked against the saved AUROC/AUPRC (random forest: iterations_<reference>.csv;
                    LightGBM: results/ablation_lgbm/perc97/<w>/strict/ablation_<reference>.csv). Inside an index
                    period: prevalence filter and Boruta refitted on the stratum's balanced training rows.
  arm B  nested     ALL of arm A's columns + the mechanism columns accepted by Boruta run on [arm A's columns +
                    the configuration's mechanism candidates]: same prevalence filter (< 1 %), Boruta (perc 97,
                    50 rounds, 500 trees, depth 7), seed and forced engagement controls, balanced training rows.
  arm C  all        ALL of arm A's columns + every mechanism candidate, no selection (optional sensitivity).
  fitting           every arm separately: median imputation, grid search and 5-fold CV on the balanced training
                    rows (random forest: fit_and_evaluate; LightGBM: fit_and_evaluate_lgbm on the random forest's
                    selections), AUROC/AUPRC on the untouched test part. SHAP (arm B, random forest, mechsig_all,
                    full cohort) as in the main run: positive class, up to 2,000 test patients.
  checks            per split, abort on failure: training and test rows disjoint; the selection rows are the
                    balanced training rows (= the tuning rows) and disjoint from the test rows; all arms share
                    patients; arm B starts with every arm A column and adds only mechanism candidates; arm A's
                    columns pass the prevalence filter again on the same rows; forced controls in every arm;
                    LightGBM rows use the random forest arm's patients and columns. Arm A's reproduction of the
                    saved fit is recorded per split (reproduces_saved) and printed; PASC_NESTED_STRICT=1 aborts.
  windows           the six windows end by day 90 (parsed from the label and checked); no column name refers to
                    another window; where no post-acute sub-window fits inside the window (end <= day 30) every
                    f_comp_td_* composite must be zero.

OUTPUT  <root>/<window>/strict/  (full cohort)   or   <root>/period_split/<stratum>/<window>/strict/
  armA_<reference>.csv     + armA_columns_<reference>.json      arm A rows / selections
  nested_<config>.csv      + nested_columns_<config>.json       arm B rows / nested selections
  allcand_<config>.csv     + allcand_columns_<config>.json      arm C rows
  shap_nested_<config>_RF.csv                                   arm B mean |SHAP| per split and column
  <root>/manifests/manifest_<estimator>_<stratum>_<windows>_<configs>_<arms>.json
Then: python scripts/nested_tables.py

USAGE
  python scripts/run_nested.py --windows w0_90 --configs mechsig_all --arms B          # random forest, arm B
  python scripts/run_nested.py --windows w0_90 --configs mechsig_all,mechsig_all_no_td,mechsig_all_no_eng --arms A,C
  python scripts/run_nested.py --windows w0_90 --stratum early --arms A,B              # index-period stratum
  python scripts/run_nested.py --estimator lgbm --windows w0_90 --configs mechsig_all --arms A,B,C
  hpc/submit_nested.sh all                                                            # every job on LSF

ENVIRONMENT
  PASC_NESTED_WORKERS     default min(15, LSB_DJOB_NUMPROC-1)
  PASC_NESTED_MAX_ITERS=n first n splits only (smoke test; writes to <root>/_smoke/)
  PASC_SKIP_EXISTING      default 1: resume, skipping splits already on disk
  PASC_NESTED_STRICT      default 0: 1 aborts when arm A does not reproduce the saved fit
  PASC_NESTED_REPRO_TOL   default 1e-6
  PASC_NESTED_EXPECT="rows,positives"  refuse a cache whose whole cohort differs (published: 168345,2102)
  --verify-selection      arm A on the full cohort: refit Boruta from scratch and record whether it equals the
                          saved selection (the code path the index-period strata use)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
# pasc.modeling.pipeline reads this at import time. Parallelism is across splits, so every worker stays
# single-threaded (forest results do not depend on n_jobs).
os.environ.setdefault("ANTONY_N_JOBS", "1")

import argparse
import csv
import importlib.metadata
import json
import re
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow.parquet as pyarrow_pq
from joblib import Parallel, delayed

import _bootstrap  # noqa: E402,F401  (makes `pasc` importable from a plain clone)
from pasc.config.paths import (  # noqa: E402
    REPO_ROOT, COHORT_DIR as _COHORT_DIR, MAIN_RESULTS_DIR, ABLATION_LGBM_RESULTS_DIR, NESTED_RESULTS_DIR,
    NESTED_LGBM_RESULTS_DIR,
)
from pasc.features.enhanced import build_enhanced_model_configs  # noqa: E402
from pasc.modeling import pipeline as _pipeline  # noqa: E402
from pasc.analysis.nested import (  # noqa: E402
    ARM_FILE, ARMS, NESTED_CONFIGS, NESTED_REFERENCE, SHAP_CONFIGS, check_against_rf_row, columns_record,
    mechanism_candidates, nested_row_columns, nested_rows, run_nested_split,
)
from pasc.analysis.period import PERIOD_CUTOFF, STRATA, assign_period  # noqa: E402

BASE = str(REPO_ROOT)

# ----------------------------------------------------------------------------- configuration
_ap = argparse.ArgumentParser(description="Strictly nested incremental analysis (arm A clinical, arm B nested)")
_ap.add_argument("--estimator", choices=("rf", "lgbm"), default="rf")
_ap.add_argument("--windows", default="w0_21,w0_30,w0_60,w0_90,w30_60,w60_90")
_ap.add_argument("--configs", default="mechsig_all", help=f"comma-separated, from {list(NESTED_CONFIGS)}")
_ap.add_argument("--arms", default="A,B", help="comma-separated from A (baseline), B (nested), C (all candidates)")
_ap.add_argument("--stratum", choices=("all",) + tuple(STRATA), default="all",
                 help="all = full cohort; early / late = index date before / on or after 2021-10-01")
_ap.add_argument("--verify-selection", action="store_true",
                 help="arm A, full cohort: refit Boruta from scratch and compare with the saved selection")
_ap.add_argument("--out-dir", default=None, help="root to write to instead of results/nested[_lgbm]/perc97")
_ARGS = _ap.parse_args()

ESTIMATOR = _ARGS.estimator
MODEL_TYPE = "LGBM" if ESTIMATOR == "lgbm" else "RF"
STRATUM = _ARGS.stratum
COHORT_MODE = "strict"
N_ITERATIONS = 100
RANDOM_STATE_BASE = 42
BORUTA_PERC = 97
BORUTA_MAX_ITER = 50          # scripts/run_main_analysis.py
BORUTA_N_ESTIMATORS = 500
MAX_WINDOW_END_DAY = 90
POST_ACUTE_START_DAY = 30     # build_temporal_divergence_composites(post_acute_days=30)
CALENDAR_DROP_COLS = ["f_ext_index_year_month"]
ALL_WINDOWS = ["w0_21", "w0_30", "w0_60", "w0_90", "w30_60", "w60_90"]

WINDOWS = [w.strip() for w in _ARGS.windows.split(",") if w.strip()]
CONFIGS = [c.strip() for c in _ARGS.configs.split(",") if c.strip()]
ARMS_RUN = [a for a in ARMS if a in {x.strip().upper() for x in _ARGS.arms.split(",")}]
for _bad, _known in ((set(WINDOWS) - set(ALL_WINDOWS), ALL_WINDOWS), (set(CONFIGS) - set(NESTED_CONFIGS), NESTED_CONFIGS)):
    if _bad:
        raise SystemExit(f"unknown window or configuration: {sorted(_bad)}; known: {list(_known)}")
if not ARMS_RUN:
    raise SystemExit(f"no arm to run in {_ARGS.arms!r}")
REFERENCES = list(dict.fromkeys(NESTED_REFERENCE[c] for c in CONFIGS))

COHORT_DIR = str(_COHORT_DIR)
COHORT_TABLE = os.path.join(COHORT_DIR, f"combined_{COHORT_MODE}_all_patients.parquet")
MAIN_DIR = os.path.join(str(MAIN_RESULTS_DIR), f"perc{BORUTA_PERC}")
LGBM_SAVED_DIR = os.path.join(str(ABLATION_LGBM_RESULTS_DIR), f"perc{BORUTA_PERC}")
RF_ROOT = os.path.join(str(NESTED_RESULTS_DIR), f"perc{BORUTA_PERC}")
OUT_ROOT = _ARGS.out_dir or (os.path.join(str(NESTED_LGBM_RESULTS_DIR), f"perc{BORUTA_PERC}")
                             if MODEL_TYPE == "LGBM" else RF_ROOT)
if _ARGS.out_dir and MODEL_TYPE == "RF":
    RF_ROOT = OUT_ROOT

SKIP_EXISTING = os.environ.get("PASC_SKIP_EXISTING", "1") == "1"
STRICT = os.environ.get("PASC_NESTED_STRICT", "0") == "1"
REPRO_TOL = float(os.environ.get("PASC_NESTED_REPRO_TOL", "1e-6"))
MAX_ITERS = int(os.environ.get("PASC_NESTED_MAX_ITERS", "0") or 0)
N_ITER_RUN = MAX_ITERS if MAX_ITERS else N_ITERATIONS
if MAX_ITERS:   # partial probes never land in the real tree
    OUT_ROOT = os.path.join(OUT_ROOT, "_smoke")
    RF_ROOT = os.path.join(RF_ROOT, "_smoke")
_expect = os.environ.get("PASC_NESTED_EXPECT", "").strip()
EXPECTED_N_ROWS, EXPECTED_N_POS = (tuple(int(x) for x in _expect.split(",")) if _expect else (None, None))


def _default_workers():
    n = os.environ.get("LSB_DJOB_NUMPROC", "")
    n = int(n) if n.isdigit() else (os.cpu_count() or 2)
    return max(1, min(15, n - 1))


WORKERS = int(os.environ.get("PASC_NESTED_WORKERS", str(_default_workers())))
RUN_COUNTS, WARNINGS, WINDOW_CHECKS, REPRO = {}, [], {}, {}


def die(msg):
    print(f"\nABORT: {msg}\n", flush=True)
    raise SystemExit(1)


# ----------------------------------------------------------------------------- data loading
def window_bounds(window):
    start, end = (int(x) for x in window[1:].split("_"))
    return start, end


def load_index_dates():
    if not os.path.exists(COHORT_TABLE):
        die(f"missing cohort table: {COHORT_TABLE}")
    dates = pd.read_parquet(COHORT_TABLE, columns=["person_id", "covid_index_date"])
    if dates["person_id"].duplicated().any():
        die(f"{COHORT_TABLE}: person_id is not unique")
    return dates


def load_window(window, dates=None):
    """The cached matrix of one window as the main run loads it (PASC_REEXTRACT=0), with the window checks."""
    start, end = window_bounds(window)
    if end > MAX_WINDOW_END_DAY or start >= end:
        die(f"{window}: window must end by day {MAX_WINDOW_END_DAY}")
    pq_path = os.path.join(COHORT_DIR, f"enhanced_{window}_{COHORT_MODE}_all_patients.parquet")
    fam_path = os.path.join(COHORT_DIR, f"enhanced_{window}_{COHORT_MODE}_families.json")
    for p in (pq_path, fam_path):
        if not os.path.exists(p):
            die(f"missing cohort cache: {p}")
    schema = list(pyarrow_pq.ParquetFile(pq_path).schema_arrow.names)
    available = set(schema) - set(CALENDAR_DROP_COLS)
    with open(fam_path) as fh:
        families = json.load(fh)
    configs = build_enhanced_model_configs(families)
    cols = {k: [c for c in configs[k] if c in available and c not in CALENDAR_DROP_COLS]
            for k in set(CONFIGS) | set(REFERENCES)}
    mech = {c: mechanism_candidates(cols[c], cols[NESTED_REFERENCE[c]]) for c in CONFIGS}

    # The candidate pools must be the ones the main run fitted (n_features_initial of every configuration).
    for k, v in cols.items():
        path = os.path.join(MAIN_DIR, window, COHORT_MODE, f"iterations_{k}.csv")
        if not os.path.exists(path):
            die(f"missing main-run reference {path}")
        n_init = int(pd.read_csv(path, usecols=["n_features_initial"])["n_features_initial"].iloc[0])
        if n_init != len(v):
            die(f"{window}/{k}: {len(v)} available columns but the main run recorded n_features_initial={n_init}; "
                f"the parquet or the config builder has drifted")

    # Window checks: label tokens in column names, temporal-divergence gate.
    tokens = sorted({f"w{a}_{b}" for c in schema for a, b in re.findall(r"w(\d+)_(\d+)", c)})
    if any(t != window for t in tokens):
        die(f"{window}: column names refer to other windows: {tokens}")
    td = [c for c in schema if c.startswith("f_comp_td_")]
    needed = list(dict.fromkeys(c for k in cols for c in cols[k]))
    df = pd.read_parquet(pq_path, columns=["person_id", "label"] + needed)
    td_nonzero = None
    if end <= POST_ACUTE_START_DAY and td:
        tdd = pd.read_parquet(pq_path, columns=td)
        td_nonzero = int((tdd.fillna(0) != 0).any(axis=0).sum())
        if td_nonzero:
            die(f"{window}: {td_nonzero} temporal-divergence composites are non-zero although no post-acute "
                f"sub-window ends by day {end}")
    WINDOW_CHECKS[window] = dict(start_day=start, end_day=end, ends_by_day_90=end <= MAX_WINDOW_END_DAY,
                                 window_tokens_in_column_names=tokens, n_td_composites=len(td),
                                 td_composites_nonzero=td_nonzero,
                                 td_gate_checked=end <= POST_ACUTE_START_DAY)

    n, n_pos = len(df), int(df["label"].sum())
    if EXPECTED_N_ROWS is not None and (n != EXPECTED_N_ROWS or n_pos != EXPECTED_N_POS):
        die(f"{pq_path} has {n} rows / {n_pos} positives, expected {EXPECTED_N_ROWS} / {EXPECTED_N_POS}")
    if df["person_id"].duplicated().any():
        die(f"{pq_path}: person_id is not unique; the patient hashes would be ambiguous")
    mask = np.ones(n, dtype=bool)
    if STRATUM != "all":
        m = df[["person_id"]].merge(dates, on="person_id", how="left", validate="one_to_one")
        if m["covid_index_date"].isna().any():
            die(f"{window}: {int(m['covid_index_date'].isna().sum())} patients have no index date")
        mask = assign_period(m["covid_index_date"]) == STRATUM
    X = np.ascontiguousarray(df.loc[mask, needed].to_numpy(dtype=np.float32))
    y = df.loc[mask, "label"].to_numpy(dtype=int)
    ids = df.loc[mask, "person_id"].to_numpy()
    return dict(window=window, X=X, y=y, ids=ids, feature_names=needed, cols=cols, mech=mech,
                forced=families.get("engagement_controls", []) or None, parquet=pq_path,
                n_rows=n, n_pos=n_pos, n_stratum=int(mask.sum()), n_stratum_pos=int(y.sum()))


def stratum_dir(root, window):
    if STRATUM == "all":
        return os.path.join(root, window, COHORT_MODE)
    return os.path.join(root, "period_split", STRATUM, window, COHORT_MODE)


# ----------------------------------------------------------------------------- saved references
def saved_rf_selection(window, reference):
    """The main run's arm A: {iteration: (selection, seed, auroc, auprc)}."""
    d = os.path.join(MAIN_DIR, window, COHORT_MODE)
    with open(os.path.join(d, f"features_{reference}_RF.json")) as fh:
        sel = {int(r["iteration"]): list(r["selected_features"]) for r in json.load(fh)}
    it = pd.read_csv(os.path.join(d, f"iterations_{reference}.csv"))
    it = it[it["model"] == "RF"] if "model" in it.columns else it
    out = {}
    for r in it.itertuples():
        i = int(r.iteration)
        if int(r.seed) != RANDOM_STATE_BASE + 1000 * i:
            die(f"{window}/{reference} repeat {i}: saved seed {r.seed}")
        if int(r.n_features_boruta) != len(sel[i]):
            die(f"{window}/{reference} repeat {i}: features json and iterations csv disagree")
        out[i] = (sel[i], (float(r.auroc), float(r.auprc)))
    return out


def saved_lgbm_baseline(window, reference):
    """The LightGBM own-selection baseline of the LightGBM ablation: {iteration: row}."""
    path = os.path.join(LGBM_SAVED_DIR, window, COHORT_MODE, f"ablation_{reference}.csv")
    if not os.path.exists(path):
        return {}
    d = pd.read_csv(path)
    return {int(r["iteration"]): r for r in d[d.arm == "full"].to_dict("records")}


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


def rf_rows(window, arm, name):
    """The random forest rows of one arm file of this stratum: {iteration: row} (empty when absent)."""
    path = os.path.join(stratum_dir(RF_ROOT, window), f"{ARM_FILE[arm]}_{name}.csv")
    if not os.path.exists(path):
        return {}
    return {int(r["iteration"]): r for r in pd.read_csv(path).to_dict("records")}


def clinical_selection(window, reference):
    """Arm A's selection per split: the main run's (full cohort) or the stratum's random-forest refit."""
    if STRATUM == "all":
        return {i: v[0] for i, v in saved_rf_selection(window, reference).items()}
    path = os.path.join(stratum_dir(RF_ROOT, window), f"{ARM_FILE['A']}_columns_{reference}.json")
    if not os.path.exists(path):
        return {}
    return {int(r["iteration"]): list(r["selected"]) for r in read_json(path)}


# ----------------------------------------------------------------------------- driver helpers
def _make_parallel(n_jobs):
    for mode in ("generator_unordered", "generator"):
        try:
            return Parallel(n_jobs=n_jobs, backend="loky", return_as=mode)
        except (TypeError, ValueError):
            continue
    return Parallel(n_jobs=n_jobs, backend="loky")


def _done(path):
    if not (SKIP_EXISTING and os.path.exists(path) and os.path.getsize(path) > 0):
        return set()
    try:
        return set(pd.read_csv(path, usecols=["iteration"])["iteration"].astype(int))
    except Exception:
        return set()


def _fmt(seconds):
    seconds = int(max(0, seconds))
    return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


def _worker(X, y, ids, feature_names, iteration, kwargs):
    return run_nested_split(X, y, feature_names, iteration, person_ids=ids, **kwargs)


# ----------------------------------------------------------------------------- one arm of one configuration
def run_arm(wd, arm, config, reference):
    window = wd["window"]
    name = reference if arm == "A" else config
    out_dir = stratum_dir(OUT_ROOT, window)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{ARM_FILE[arm]}_{name}.csv")
    cols_path = os.path.join(out_dir, f"{ARM_FILE[arm]}_columns_{name}.json")
    want_shap = MODEL_TYPE == "RF" and arm == "B" and config in SHAP_CONFIGS and STRATUM == "all"
    shap_path = os.path.join(out_dir, f"shap_nested_{config}_RF.csv") if want_shap else None

    iterations = list(range(1, N_ITER_RUN + 1))
    done = _done(out_path)
    todo = [i for i in iterations if i not in done]
    RUN_COUNTS[out_path] = dict(fitted_this_run=len(todo), on_disk_before=len(done))
    tag = f"{STRATUM}/{window}/{name} arm {arm} {MODEL_TYPE}"
    print(f"\n[{tag}] {len(todo)} of {len(iterations)} splits to run ({len(done)} on disk) | {WORKERS} workers",
          flush=True)
    if not todo:
        return out_path

    clin_cands = wd["cols"][reference]
    mech = wd["mech"][config] if arm != "A" else []
    forced = None if reference.endswith("_no_eng") else wd["forced"]

    # arm A's selection: given (main run / stratum refit) unless this is the random-forest arm A of a stratum,
    # or the full-cohort arm A with --verify-selection (refitted, then compared with the saved selection)
    refit_a = MODEL_TYPE == "RF" and arm == "A" and (STRATUM != "all" or _ARGS.verify_selection)
    clin_sel = clinical_selection(window, reference)
    saved_sel = clin_sel if (refit_a and STRATUM == "all") else {}
    if not refit_a:
        miss = [i for i in todo if i not in clin_sel]
        if miss:
            die(f"[{tag}] no arm A selection for splits {miss[:5]}: run arm A of the random forest first")

    # what arm A must reproduce (full cohort only)
    saved_fit = {}
    if arm == "A" and STRATUM == "all":
        if MODEL_TYPE == "RF":
            saved_fit = {i: v[1] for i, v in saved_rf_selection(window, reference).items()}
        else:
            lg = saved_lgbm_baseline(window, reference)
            saved_fit = {i: (r["auroc"], r["auprc"]) for i, r in lg.items()}
            if not lg:
                WARNINGS.append(f"{tag}: no saved LightGBM baseline to reproduce")

    # LightGBM: the random forest's nested selection and rows (patients and columns are cross-checked)
    nested_sel, rf_ref = {}, {}
    if MODEL_TYPE == "LGBM":
        rf_ref = rf_rows(window, arm, name)
        if arm == "B":
            path = os.path.join(stratum_dir(RF_ROOT, window), f"{ARM_FILE['B']}_columns_{config}.json")
            if not os.path.exists(path):
                die(f"[{tag}] missing {path}: run arm B of the random forest first")
            rec = {int(r["iteration"]): r for r in read_json(path)}
            for i in todo:
                if i not in rec or i not in rf_ref:
                    die(f"[{tag}] split {i} missing from the random forest's arm B output")
                if list(rec[i]["clinical_cols"]) != list(clin_sel[i]):
                    die(f"[{tag}] split {i}: the random forest's arm B was built on another arm A selection")
                nested_sel[i] = list(rec[i]["clinical_cols"]) + list(rec[i]["mech_selected"])
        elif arm == "A" and STRATUM != "all":
            miss = [i for i in todo if i not in rf_ref]
            if miss:
                die(f"[{tag}] splits {miss[:5]} missing from the random forest's arm A output")

    fieldnames = nested_row_columns(MODEL_TYPE)
    fh = open(out_path, "a" if SKIP_EXISTING else "w", newline="")
    writer = csv.DictWriter(fh, fieldnames=fieldnames, restval="")
    if fh.tell() == 0:
        writer.writeheader()
        fh.flush()
    records = {}
    if SKIP_EXISTING and os.path.exists(cols_path):
        records = {int(r["iteration"]): r for r in read_json(cols_path) if int(r["iteration"]) in done}
    shap_fh = None
    if shap_path:
        if SKIP_EXISTING and os.path.exists(shap_path):   # keep SHAP rows of finished splits only
            old = pd.read_csv(shap_path)
            old[old.iteration.isin(done)].to_csv(shap_path, index=False)
        shap_fh = open(shap_path, "a" if SKIP_EXISTING else "w", newline="")
        shap_writer = csv.DictWriter(shap_fh, fieldnames=["iteration", "feature", "mean_abs_shap", "is_mechanism"])
        if shap_fh.tell() == 0:
            shap_writer.writeheader()

    base_kwargs = dict(clinical_candidates=clin_cands, mech_candidates=mech, arms=(arm,), model_type=MODEL_TYPE,
                       random_state_base=RANDOM_STATE_BASE, forced_features=forced, boruta_perc=BORUTA_PERC,
                       boruta_max_iter=BORUTA_MAX_ITER, boruta_n_estimators=BORUTA_N_ESTIMATORS,
                       compute_shap=want_shap)

    def kwargs_for(i):
        return dict(base_kwargs, clinical_selected=None if refit_a else clin_sel[i],
                    nested_selected=nested_sel.get(i))

    tasks = (delayed(_worker)(wd["X"], wd["y"], wd["ids"], wd["feature_names"], i, kwargs_for(i)) for i in todo)
    t0, n_done, n_mismatch = time.time(), 0, 0
    try:
        for ns in _make_parallel(WORKERS)(tasks):
            i = ns.iteration
            rows = nested_rows(ns, window=window, stratum=STRATUM, config=config, reference=reference,
                               model_type=MODEL_TYPE, boruta_perc=BORUTA_PERC,
                               saved={"A": saved_fit.get(i)} if arm == "A" else None, repro_tol=REPRO_TOL)
            row = rows[0]
            status = []
            if saved_sel:
                row["refit_selection_matches_saved"] = list(ns.clinical) == list(saved_sel[i])
                status.append(f"refit selection {'= saved' if row['refit_selection_matches_saved'] else 'DIFFERS'}")
                if not row["refit_selection_matches_saved"]:
                    WARNINGS.append(f"{tag} split {i}: refitted arm A selection differs from the saved one")
            if arm == "A" and saved_fit.get(i) is not None:
                ok = bool(row["reproduces_saved"])
                status.append(f"repro {'ok' if ok else 'MISMATCH'}")
                if not ok:
                    n_mismatch += 1
                    msg = (f"{tag} split {i}: AUROC {row['auroc']:.6f} / AUPRC {row['auprc']:.6f} vs saved "
                           f"{row['saved_auroc']:.6f} / {row['saved_auprc']:.6f}")
                    WARNINGS.append(msg)
                    if STRICT:
                        die(msg)
            if MODEL_TYPE == "LGBM" and i in rf_ref:
                chk = check_against_rf_row(ns.arms[arm], rf_ref[i], nested_sel.get(i))
                if not all(chk.values()):
                    die(f"[{tag}] split {i}: LightGBM arm does not match the random forest arm: {chk}")
                row.update(chk)
                status.append("rf-check ok")
            writer.writerow(row)
            fh.flush()
            os.fsync(fh.fileno())
            records[i] = columns_record(ns, arm)
            if shap_fh and ns.shap:
                mset = set(ns.mech_candidates)
                for f, v in ns.shap.items():
                    shap_writer.writerow(dict(iteration=i, feature=f, mean_abs_shap=v, is_mechanism=f in mset))
                shap_fh.flush()

            n_done += 1
            el = time.time() - t0
            extra = (f" | cols {len(ns.clinical)}+{row['n_mech_cols']}" if arm != "A" else f" | cols {row['n_cols']}")
            if ns.flags:
                extra += f" | flags {';'.join(ns.flags)}"
            print(f"  [{tag}] split {i:>3} | AUROC {row['auroc']:.4f} AUPRC {row['auprc']:.4f}{extra}"
                  f"{' | ' + ', '.join(status) if status else ''} | {n_done}/{len(todo)}, {_fmt(el)} elapsed, "
                  f"eta {_fmt(el / n_done * (len(todo) - n_done))}", flush=True)
    except KeyboardInterrupt:
        print(f"\n  interrupted -- {n_done} splits written to {os.path.relpath(out_path, BASE)}; rerun to resume",
              flush=True)
        raise
    finally:
        fh.close()
        if shap_fh:
            shap_fh.close()
        with open(cols_path, "w") as f:
            json.dump([records[k] for k in sorted(records)], f, indent=2)
    if arm == "A" and saved_fit:
        REPRO[out_path] = dict(splits_checked=n_done, mismatches=n_mismatch)
        print(f"  [{tag}] arm A reproduces the saved fit in {n_done - n_mismatch}/{n_done} splits", flush=True)
    return out_path


# ----------------------------------------------------------------------------- manifest
def package_versions():
    out = dict(python=sys.version.split()[0])
    for dist in ("lightgbm", "scikit-learn", "Boruta", "shap", "numpy", "pandas", "scipy", "joblib"):
        try:
            out[dist.lower().replace("-", "_")] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            out[dist.lower().replace("-", "_")] = None
    return out


def _rows_on_disk(path):
    try:
        return int(pd.read_csv(path, usecols=["iteration"]).iteration.nunique())
    except Exception:
        return None


def write_manifest(window_detail, paths):
    est = (dict(param_grid=_pipeline.RF_PARAM_GRID, fitting="pasc.modeling.pipeline.fit_and_evaluate per arm")
           if MODEL_TYPE == "RF" else
           dict(param_grid=_pipeline.LGBM_PARAM_GRID, fixed_params=_pipeline.LGBM_FIXED_PARAMS,
                max_estimators=_pipeline.LGBM_MAX_ESTIMATORS, early_stopping_rounds=_pipeline.LGBM_EARLY_STOPPING_ROUNDS,
                early_stopping_metric=_pipeline.LGBM_EARLY_STOPPING_METRIC, tuning_scoring=_pipeline.LGBM_TUNING_SCORING,
                refit_rule=_pipeline.LGBM_REFIT_RULE, selections="the random forest's arm A and arm B selections",
                fitting="pasc.modeling.pipeline.fit_and_evaluate_lgbm per arm"))
    manifest = dict(
        timestamp=datetime.now().isoformat(timespec="seconds"), script=os.path.basename(__file__),
        purpose="Strictly nested incremental analysis: arm A = extended clinical baseline (own Boruta selection), "
                "arm B = all arm A columns + mechanism columns accepted by a second Boruta pass on [arm A columns + "
                "mechanism candidates], arm C = all arm A columns + every mechanism candidate",
        model=MODEL_TYPE, stratum=STRATUM,
        stratum_rule={"all": "all index dates", "early": f"covid_index_date < {PERIOD_CUTOFF.date()}",
                      "late": f"covid_index_date >= {PERIOD_CUTOFF.date()}"}[STRATUM],
        windows=WINDOWS, configs={c: NESTED_REFERENCE[c] for c in CONFIGS}, arms=ARMS_RUN,
        cohort_mode=COHORT_MODE, n_iterations=N_ITER_RUN, random_state_base=RANDOM_STATE_BASE,
        seed_formula="42 + iteration * 1000",
        selection=dict(prevalence_filter="< 1 % on the balanced training rows", boruta_perc=BORUTA_PERC,
                       boruta_max_iter=BORUTA_MAX_ITER, boruta_n_estimators=BORUTA_N_ESTIMATORS, boruta_max_depth=7,
                       forced="engagement controls (none for _no_eng)",
                       arm_a=("main run features_<reference>_RF.json" if STRATUM == "all"
                              else "refitted on the stratum's balanced training rows"),
                       arm_b="Boruta on [arm A columns + mechanism candidates]; every arm A column kept"),
        **est, calendar_drop_cols=CALENDAR_DROP_COLS, verify_selection=_ARGS.verify_selection,
        strict_reproduction=STRICT, reproduction_tolerance=REPRO_TOL, reproduction=REPRO, window_checks=WINDOW_CHECKS,
        warnings=WARNINGS, workers=WORKERS, versions=package_versions(), windows_detail=window_detail,
        outputs=[os.path.relpath(p, BASE) for p in paths],
        repeats={os.path.relpath(p, BASE): dict(**RUN_COUNTS.get(p, {}), on_disk_after=_rows_on_disk(p)) for p in paths},
    )
    cfg = "+".join(CONFIGS) if len(CONFIGS) <= 3 else f"{len(CONFIGS)}configs"
    name = f"manifest_{ESTIMATOR}_{STRATUM}_{'+'.join(WINDOWS)}_{cfg}_{''.join(ARMS_RUN)}.json"
    path = os.path.join(OUT_ROOT, "manifests", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"\nManifest: {os.path.relpath(path, BASE)}", flush=True)


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    print("=" * 78)
    print(f"NESTED INCREMENTAL ANALYSIS | estimator {MODEL_TYPE} | stratum {STRATUM}")
    print("=" * 78)
    print(f"  versions : {package_versions()}\n  windows  : {WINDOWS}\n  configs  : {CONFIGS}\n"
          f"  arms     : {ARMS_RUN}\n  splits   : {N_ITER_RUN}\n  workers  : {WORKERS}\n"
          f"  output   : {os.path.relpath(OUT_ROOT, BASE)}", flush=True)
    dates = load_index_dates() if STRATUM != "all" else None
    window_detail, paths = {}, []
    for window in WINDOWS:
        wd = load_window(window, dates)
        print(f"\n{'=' * 78}\nWINDOW {window}: {wd['n_rows']} rows, {wd['n_pos']} positives | stratum {STRATUM}: "
              f"{wd['n_stratum']} rows, {wd['n_stratum_pos']} positives | checks {WINDOW_CHECKS[window]}", flush=True)
        window_detail[window] = dict(parquet=os.path.relpath(wd["parquet"], BASE), n_rows=wd["n_rows"],
                                     n_pos=wd["n_pos"], n_stratum=wd["n_stratum"], n_stratum_pos=wd["n_stratum_pos"],
                                     n_clinical_candidates={r: len(wd["cols"][r]) for r in REFERENCES},
                                     n_mech_candidates={c: len(wd["mech"][c]) for c in CONFIGS})
        for arm in ARMS_RUN:
            if arm == "A":
                for ref in REFERENCES:
                    paths.append(run_arm(wd, "A", None, ref))
            else:
                for config in CONFIGS:
                    paths.append(run_arm(wd, arm, config, NESTED_REFERENCE[config]))
        del wd
    write_manifest(window_detail, paths)
    if WARNINGS:
        print(f"\nWARNINGS ({len(WARNINGS)}):\n  " + "\n  ".join(WARNINGS[:50]), flush=True)
    print("\nDone. Next: python scripts/nested_tables.py", flush=True)


if __name__ == "__main__":
    main()
