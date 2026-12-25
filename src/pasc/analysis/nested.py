"""Strictly nested incremental analysis: mechanism columns added on top of a fixed clinical model.

The fixed-selection comparison (pasc.analysis.ablation) holds the mechanism model's Boruta selection
fixed and drops its mechanism columns, so its clinical model is the clinical part of a selection made
*in the presence of* the mechanism candidates. Here the clinical model is the extended clinical baseline
as it stands, and the mechanism model strictly contains it:

  arm A  baseline        Boruta on the clinical candidates alone (the extended clinical baseline,
                         baseline_ext or its _no_td / _no_eng variant). On the full cohort the main run's
                         selection (features_<reference>_RF.json) is reused; inside an index-period stratum
                         it is refitted with steps 1-4 of pasc.modeling.pipeline.run_single_iteration.
  arm B  nested          every column of arm A, kept whatever Boruta decides, plus the mechanism columns
                         that a second Boruta pass accepts when it runs on [arm A's columns + the mechanism
                         candidates], with the same prevalence filter, Boruta settings, seed and forced
                         engagement controls, on the same balanced training rows.
  arm C  all_candidates  every column of arm A plus every mechanism candidate, no selection (sensitivity).

Every arm uses the split and balanced training sample of the main pipeline (seed 42 + 1000*i), gets its
own median imputation and hyperparameter search on the balanced training rows, and is scored on the same
untouched test part. B - A per split is the incremental value of the mechanism columns over the clinical
model. The LightGBM arms are fitted on the random forest's selections, as in the LightGBM ablation.

The module does no file I/O; scripts/run_nested.py and scripts/nested_tables.py drive it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pasc.analysis.ablation import ABLATION_REFERENCE, ArmResult, ids_hash
from pasc.analysis.paired import paired_tests
from pasc.analysis.period import window_sort_key
from pasc.modeling.pipeline import (
    balance_training_set, boruta_select, fit_and_evaluate, fit_and_evaluate_lgbm, prevalence_filter,
)

NESTED_CONFIGS = ("mechsig_all", "mechsig_viral", "mechsig_immuno", "mechsig_endo",
                  "mechsig_all_no_td", "mechsig_all_no_eng", "mechsig_all_sym")
NESTED_REFERENCE = {c: ABLATION_REFERENCE[c] for c in NESTED_CONFIGS}   # mechanism config -> clinical config
SET_LABEL = {"mechsig_all": "combined", "mechsig_viral": "viral", "mechsig_immuno": "immuno",
             "mechsig_endo": "endo", "mechsig_all_no_td": "combined_no_td", "mechsig_all_no_eng": "combined_no_eng",
             "mechsig_all_sym": "combined_sym"}
# fitted in the main run, so their saved files must exist; the other configurations need no main run
MAIN_RUN_CONFIGS = ("baseline_ext", "baseline_ext_no_td", "baseline_ext_no_eng",
                    "mechsig_all", "mechsig_all_no_td", "mechsig_all_no_eng")
ARMS = ("A", "B", "C")
ARM_NAME = {"A": "baseline", "B": "nested", "C": "all_candidates"}
ARM_FILE = {"A": "armA", "B": "nested", "C": "allcand"}   # <prefix>_<config>.csv, <prefix>_columns_<config>.json
SHAP_CONFIGS = ("mechsig_all",)                            # arm B random forest, full cohort
MIN_SELECTION_SHARE = 0.5                                  # "selected in >= 50 % of splits"
LONG_COLUMNS = ["set", "config", "window", "measure", "estimator", "n_pairs", "median", "q25", "q75",
                "pct_positive", "p_bh"]
ABSOLUTE_COLUMNS = ["estimator", "window", "model", "metric", "median", "q25", "q75", "n_splits", "source_file"]


# ---------------------------------------------------------------------------- building blocks

def check_candidate_pool(config: str, n_columns: int, saved_iterations) -> bool:
    """Compare the number of candidate columns with the one the main run recorded in ``saved_iterations``.

    Returns False if the main run did not fit ``config`` and does not have to; raises ValueError if the file of a
    configuration of ``MAIN_RUN_CONFIGS`` is missing or if the numbers differ.
    """
    if not Path(saved_iterations).exists():
        if config in MAIN_RUN_CONFIGS:
            raise ValueError(f"missing main-run reference {saved_iterations}")
        return False
    n_saved = int(pd.read_csv(saved_iterations, usecols=["n_features_initial"])["n_features_initial"].iloc[0])
    if n_saved != n_columns:
        raise ValueError(f"{config}: {n_columns} available columns but the main run recorded "
                         f"n_features_initial={n_saved}; the parquet or the config builder has drifted")
    return True


def split_rows(y, seed: int):
    """(train_idx, test_idx, bal_idx) of the main pipeline's split; bal_idx indexes into train_idx.

    train_test_split and balance_training_set depend only on the labels and the seed, so these are the
    rows run_single_iteration uses for every configuration of the same repeat.
    """
    y = np.asarray(y, dtype=int)
    train_idx, test_idx = train_test_split(np.arange(len(y)), test_size=0.2, random_state=seed, stratify=y)
    bal_idx, _ = balance_training_set(np.arange(len(train_idx)).reshape(-1, 1), y[train_idx], random_state=seed)
    return train_idx, test_idx, bal_idx.ravel()


def mechanism_candidates(config_cols: Sequence[str], clinical_cols: Sequence[str]) -> list:
    """Columns of the mechanism configuration that are not clinical candidates, in builder order."""
    config_cols, clinical_cols = list(config_cols), list(clinical_cols)
    missing = [c for c in clinical_cols if c not in set(config_cols)]
    if missing:
        raise ValueError(f"clinical columns absent from the mechanism configuration: {missing[:5]}")
    if config_cols[:len(clinical_cols)] != clinical_cols:
        raise ValueError("the clinical columns are not the leading columns of the mechanism configuration")
    clin = set(clinical_cols)
    return [c for c in config_cols if c not in clin]


def select_clinical(X_bal, y_bal, names, *, seed, forced_features=None, boruta_perc=97, boruta_max_iter=50,
                    boruta_n_estimators=500) -> dict:
    """Arm A from scratch: the prevalence filter and Boruta of run_single_iteration on the clinical candidates.

    ``X_bal`` holds the balanced training rows and the clinical candidate columns ``names`` (builder order).
    """
    names = list(names)
    kept_idx, kept_names, _ = prevalence_filter(X_bal, names, forced_features=forced_features)
    _, selected = boruta_select(X_bal[:, kept_idx], y_bal, kept_names, random_state=seed, max_iter=boruta_max_iter,
                                n_estimators=boruta_n_estimators, forced_features=forced_features,
                                boruta_perc=boruta_perc)
    return dict(selected=list(selected), n_features_initial=len(names), n_features_filtered=len(kept_names),
                n_features_boruta=len(selected))


def select_nested(X_bal, y_bal, clinical_selected, mech_candidates, *, seed, forced_features=None, boruta_perc=97,
                  boruta_max_iter=50, boruta_n_estimators=500) -> dict:
    """Arm B: the second Boruta pass on [arm A's columns + mechanism candidates].

    ``X_bal`` holds the balanced training rows and the columns ``clinical_selected + mech_candidates`` in that
    order. The prevalence filter and Boruta are those of the main pipeline (same settings, seed and forced
    controls). Arm A's columns passed the same filter on the same rows, so none may drop out here (checked).
    The final columns are all of arm A's plus the accepted mechanism columns; Boruta's verdict on the clinical
    columns is recorded (``clinical_rejected``) but not applied.
    """
    clinical_selected, mech_candidates = list(clinical_selected), list(mech_candidates)
    names = clinical_selected + mech_candidates
    if X_bal.shape[1] != len(names):
        raise ValueError(f"X_bal has {X_bal.shape[1]} columns, expected {len(names)}")
    if set(clinical_selected) & set(mech_candidates):
        raise ValueError("clinical and mechanism columns overlap")
    kept_idx, kept_names, _ = prevalence_filter(X_bal, names, forced_features=forced_features)
    kept = set(kept_names)
    lost = [c for c in clinical_selected if c not in kept]
    if lost:
        raise AssertionError(f"arm A columns fail the prevalence filter on this balanced sample: {lost[:5]}; "
                             f"the sample differs from the one arm A was selected on")
    _, selected = boruta_select(X_bal[:, kept_idx], y_bal, kept_names, random_state=seed, max_iter=boruta_max_iter,
                                n_estimators=boruta_n_estimators, forced_features=forced_features,
                                boruta_perc=boruta_perc)
    sel, mech_set, forced = set(selected), set(mech_candidates), set(forced_features or [])
    accepted = [c for c in mech_candidates if c in sel]
    flags = []
    if len(selected) == len(kept_names):
        # boruta_select keeps every candidate when Boruta confirms nothing; with ~35-215 mechanism
        # candidates a genuine "all confirmed" is implausible, so the split is flagged for inspection
        flags.append("boruta_kept_every_candidate")
    if not accepted:
        flags.append("no_mechanism_columns_selected")
    return dict(columns=clinical_selected + accepted, clinical=clinical_selected, mech_selected=accepted,
                n_mech_candidates=len(mech_candidates), n_mech_filtered=sum(c in mech_set for c in kept_names),
                clinical_rejected=[c for c in clinical_selected if c not in sel and c not in forced],
                n_features_filtered=len(kept_names), n_features_boruta=len(selected), flags=flags)


def fit_arm(arm, X, cols, col_pos, split, y, ids, *, model_type, seed, compute_shap=False, fit_kwargs=None):
    """Fit one arm on the shared split; returns (ArmResult, {column: mean |SHAP|} or None).

    Imputation, tuning and refit see the balanced training rows only (fit_and_evaluate /
    fit_and_evaluate_lgbm); the test rows are used once, for AUROC and AUPRC. SHAP (random forest only) is
    the main pipeline's: positive class, up to 2,000 test patients.
    """
    train_idx, test_idx, bal_idx = split
    Xa = np.ascontiguousarray(X[:, [col_pos[c] for c in cols]])
    X_train, X_test = Xa[train_idx], Xa[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    X_bal, y_bal = X_train[bal_idx], y_train[bal_idx]
    if model_type == "LGBM":
        fit = fit_and_evaluate_lgbm(X_bal, y_bal, X_test, y_test, seed=seed, **(fit_kwargs or {}))
    else:
        fit = fit_and_evaluate(X_bal, y_bal, X_test, y_test, model_type=model_type, seed=seed,
                               compute_shap=compute_shap)
    shap = None
    if compute_shap and fit.get("shap_values") is not None:
        sv = np.asarray(fit["shap_values"])
        if sv.ndim == 3:               # (patients, columns, classes): positive class
            sv = sv[..., 1]
        shap = {c: float(v) for c, v in zip(cols, np.abs(sv).mean(axis=0))}
    ids_train = ids[train_idx]
    res = ArmResult(
        arm=arm, columns=list(cols), n_train=int(len(train_idx)), n_train_bal=int(len(bal_idx)),
        n_test=int(len(test_idx)), n_test_pos=int(y_test.sum()), train_hash=ids_hash(ids_train),
        train_bal_hash=ids_hash(ids_train[bal_idx]), test_hash=ids_hash(ids[test_idx]),
        auroc=float(fit["auroc"]), auprc=float(fit["auprc"]), best_params=dict(fit["best_params"]),
        extra=dict(fit.get("extra") or {}),
    )
    return res, shap


# ---------------------------------------------------------------------------- one split

@dataclass
class NestedSplit:
    iteration: int
    seed: int
    clinical: list                                    # arm A's columns
    mech_candidates: list
    arms: dict = field(default_factory=dict)          # "A" / "B" / "C" -> ArmResult
    selection: dict = field(default_factory=dict)     # "A": refit record or source; "B": select_nested record
    shap: Optional[dict] = None                       # arm B mean |SHAP| per column
    checks: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)


def run_nested_split(
    X, y, feature_names, iteration, *, clinical_candidates, mech_candidates, arms=("A", "B"),
    clinical_selected=None, nested_selected=None, person_ids=None, model_type="RF", random_state_base=42,
    forced_features=None, boruta_perc=97, boruta_max_iter=50, boruta_n_estimators=500, compute_shap=False,
    fit_kwargs=None,
) -> NestedSplit:
    """One split: arm A's selection (given or refitted), arm B's nested selection, and the requested fits.

    Args:
        X, y, feature_names: the rows of the cohort (or stratum) and every column any arm may use.
        clinical_candidates: the clinical configuration's columns (builder order).
        mech_candidates: the mechanism configuration's other columns (builder order).
        arms: which arms to fit ("A", "B", "C").
        clinical_selected: arm A's selection for this split; None refits it (random forest only).
        nested_selected: arm B's columns for this split; None runs the nested Boruta pass (random forest only).
            LightGBM always gets both selections from the random forest run.
        forced_features: the engagement controls, forced past the prevalence filter and Boruta in both passes.
    """
    seed = random_state_base + 1000 * iteration
    feature_names, mech = list(feature_names), list(mech_candidates)
    y = np.asarray(y, dtype=int)
    ids = np.arange(len(y)) if person_ids is None else np.asarray(person_ids)
    if X.shape[0] != len(y) or len(ids) != len(y):
        raise ValueError("X, y and person_ids must have the same number of rows")
    if not set(arms) <= set(ARMS):
        raise ValueError(f"unknown arms {arms}")
    col_pos = {c: k for k, c in enumerate(feature_names)}
    missing = [c for c in list(clinical_candidates) + mech if c not in col_pos]
    if missing:
        raise KeyError(f"candidate columns absent from the feature matrix: {missing[:5]}")

    split = split_rows(y, seed)
    train_idx, test_idx, bal_idx = split
    sel_rows = train_idx[bal_idx]                     # the only rows selection ever sees
    y_bal = y[sel_rows]

    def x_bal(cols):
        return np.ascontiguousarray(X[np.ix_(sel_rows, [col_pos[c] for c in cols])])

    boruta = dict(boruta_perc=boruta_perc, boruta_max_iter=boruta_max_iter, boruta_n_estimators=boruta_n_estimators)
    selection, flags = {}, []
    if clinical_selected is None:
        if model_type != "RF":
            raise ValueError("LightGBM arms are fitted on the random forest's selections; pass clinical_selected")
        a = select_clinical(x_bal(clinical_candidates), y_bal, clinical_candidates, seed=seed,
                            forced_features=forced_features, **boruta)
        clinical_selected = a["selected"]
        selection["A"] = dict(a, source="refit")
    else:
        clinical_selected = list(clinical_selected)
        selection["A"] = dict(selected=clinical_selected, source="given")
    stray = [c for c in clinical_selected if c not in set(clinical_candidates)]
    if stray:
        raise ValueError(f"arm A selection contains non-clinical columns: {stray[:5]}")

    nested_cols = None
    if "B" in arms:
        if nested_selected is None:
            if model_type != "RF":
                raise ValueError("LightGBM arms are fitted on the random forest's selections; pass nested_selected")
            b = select_nested(x_bal(clinical_selected + mech), y_bal, clinical_selected, mech, seed=seed,
                              forced_features=forced_features, **boruta)
            nested_cols = b["columns"]
            selection["B"] = b
            flags += b["flags"]
        else:
            nested_cols = list(nested_selected)
            selection["B"] = dict(columns=nested_cols, mech_selected=nested_cols[len(clinical_selected):],
                                  source="given")

    common = dict(X=X, col_pos=col_pos, split=split, y=y, ids=ids, model_type=model_type, seed=seed,
                  fit_kwargs=fit_kwargs)
    fitted, shap = {}, None
    if "A" in arms:
        fitted["A"], _ = fit_arm("A", cols=clinical_selected, **common)
    if "B" in arms:
        fitted["B"], shap = fit_arm("B", cols=nested_cols, compute_shap=compute_shap and model_type == "RF",
                                    **common)
        if compute_shap and model_type == "RF" and shap is None:
            flags.append("shap_failed")
    if "C" in arms:
        fitted["C"], _ = fit_arm("C", cols=clinical_selected + mech, **common)

    test_ids = set(ids[test_idx].tolist())
    sel_hash = ids_hash(ids[sel_rows])
    checks = {
        "train_test_disjoint": set(ids[train_idx].tolist()).isdisjoint(test_ids),
        "selection_rows_disjoint_from_test": set(ids[sel_rows].tolist()).isdisjoint(test_ids),
        "selection_rows_are_tuning_rows": all(a.train_bal_hash == sel_hash for a in fitted.values()),
        "arms_share_patients": len({(a.train_hash, a.train_bal_hash, a.test_hash) for a in fitted.values()}) <= 1,
    }
    if "B" in fitted:
        bc = fitted["B"].columns
        checks["nested_keeps_all_clinical"] = (bc[:len(clinical_selected)] == clinical_selected
                                               and set(bc[len(clinical_selected):]) <= set(mech))
    if "C" in fitted:
        checks["all_candidates_columns"] = fitted["C"].columns == clinical_selected + mech
    forced_clin = [c for c in (forced_features or []) if c in set(clinical_candidates)]
    checks["forced_in_every_arm"] = all(c in a.columns for a in fitted.values() for c in forced_clin)
    if not all(checks.values()):
        raise AssertionError(f"iteration {iteration}: nested-design invariants violated: "
                             f"{[k for k, v in checks.items() if not v]}")
    return NestedSplit(iteration=iteration, seed=seed, clinical=clinical_selected, mech_candidates=mech,
                       arms=fitted, selection=selection, shap=shap, checks=checks, flags=flags)


# ---------------------------------------------------------------------------- per-split rows

CHECK_COLUMNS = ["train_test_disjoint", "selection_rows_disjoint_from_test", "selection_rows_are_tuning_rows",
                 "arms_share_patients", "nested_keeps_all_clinical", "all_candidates_columns", "forced_in_every_arm"]
NESTED_ROW_COLUMNS = [
    "feature_window", "stratum", "mode", "config", "reference_config", "set", "boruta_perc", "model", "iteration",
    "seed", "arm", "arm_name", "pair_id", "auroc", "auprc", "n_cols", "n_clinical_cols", "n_mech_cols",
    "n_mech_candidates", "n_mech_filtered", "n_clinical_rejected_by_nested_boruta", "selection_source",
    "n_train", "n_train_bal", "n_test", "n_test_pos", "train_hash", "train_bal_hash", "test_hash", "best_params",
    "flags", *CHECK_COLUMNS, "saved_auroc", "saved_auprc", "abs_diff_saved_auroc", "abs_diff_saved_auprc",
    "reproduces_saved", "refit_selection_matches_saved",
]
LGBM_EXTRA_COLUMNS = [
    "tuning_scoring", "early_stopping_metric", "learning_rate", "num_leaves", "min_child_samples", "best_iteration",
    "cv_accuracy", "cv_auroc", "cv_auprc", "cv_fold_best_iterations",
    "rf_test_hash_match", "rf_train_bal_hash_match", "rf_columns_match",
]


def nested_row_columns(model_type: str) -> list:
    return NESTED_ROW_COLUMNS + (LGBM_EXTRA_COLUMNS if model_type == "LGBM" else [])


def nested_rows(ns: NestedSplit, *, window, stratum, config, reference, model_type="RF", boruta_perc=97,
                mode="strict", saved=None, repro_tol=1e-6) -> list[dict]:
    """One row per fitted arm. Arm A rows belong to the clinical configuration (config = reference).

    ``saved`` maps an arm to (auroc, auprc) of the saved fit it must reproduce (arm A on the full cohort).
    """
    rows = []
    sel_b = ns.selection.get("B", {})
    for arm, res in ns.arms.items():
        n_clin = len(ns.clinical)
        row = dict(
            feature_window=window, stratum=stratum, mode=mode, config=reference if arm == "A" else config,
            reference_config=reference, set=SET_LABEL.get(config, "") if arm != "A" else "clinical",
            boruta_perc=boruta_perc, model=model_type, iteration=ns.iteration, seed=ns.seed, arm=arm,
            arm_name=ARM_NAME[arm], pair_id=f"{stratum}/{window}/{ns.iteration}", auroc=res.auroc, auprc=res.auprc,
            n_cols=len(res.columns), n_clinical_cols=n_clin, n_mech_cols=len(res.columns) - n_clin,
            n_mech_candidates=len(ns.mech_candidates) if arm != "A" else 0,
            n_mech_filtered=sel_b.get("n_mech_filtered", np.nan) if arm == "B" else np.nan,
            n_clinical_rejected_by_nested_boruta=(len(sel_b["clinical_rejected"])
                                                  if arm == "B" and "clinical_rejected" in sel_b else np.nan),
            selection_source=(ns.selection["A"]["source"] if arm in ("A", "C") else sel_b.get("source", "nested_boruta")),
            n_train=res.n_train, n_train_bal=res.n_train_bal, n_test=res.n_test, n_test_pos=res.n_test_pos,
            train_hash=res.train_hash, train_bal_hash=res.train_bal_hash, test_hash=res.test_hash,
            best_params=str(res.best_params), flags=";".join(ns.flags) if arm == "B" else "",
            saved_auroc=np.nan, saved_auprc=np.nan, abs_diff_saved_auroc=np.nan, abs_diff_saved_auprc=np.nan,
            reproduces_saved=np.nan, refit_selection_matches_saved=np.nan,
        )
        for c in CHECK_COLUMNS:
            row[c] = bool(ns.checks[c]) if c in ns.checks else np.nan
        if model_type == "LGBM":
            row.update({k: v for k, v in res.extra.items() if k in LGBM_EXTRA_COLUMNS})
        if saved and arm in saved and saved[arm] is not None:
            sa, sp = (float(v) for v in saved[arm])
            row.update(saved_auroc=sa, saved_auprc=sp, abs_diff_saved_auroc=abs(res.auroc - sa),
                       abs_diff_saved_auprc=abs(res.auprc - sp))
            row["reproduces_saved"] = bool(row["abs_diff_saved_auroc"] <= repro_tol
                                           and row["abs_diff_saved_auprc"] <= repro_tol)
        rows.append(row)
    return rows


def columns_record(ns: NestedSplit, arm: str) -> dict:
    """The selection record of one split for <prefix>_columns_<config>.json."""
    rec = dict(iteration=ns.iteration, seed=ns.seed)
    a = ns.selection["A"]
    if arm == "A":
        rec.update(selected=list(ns.clinical), source=a["source"],
                   **{k: a[k] for k in ("n_features_initial", "n_features_filtered", "n_features_boruta") if k in a})
    elif arm == "B":
        b = ns.selection["B"]
        rec.update(clinical_cols=list(ns.clinical), mech_selected=list(b["mech_selected"]),
                   n_mech_candidates=len(ns.mech_candidates), source=b.get("source", "nested_boruta"),
                   flags=list(ns.flags))
        for k in ("n_mech_filtered", "clinical_rejected", "n_features_filtered", "n_features_boruta"):
            if k in b:
                rec[k] = b[k]
    else:
        rec.update(clinical_cols=list(ns.clinical), mech_cols=list(ns.mech_candidates))
    return rec


def check_against_rf_row(res: ArmResult, rf_row, rf_columns: Optional[Sequence[str]] = None) -> dict:
    """A LightGBM arm uses the random-forest arm's patients and (when given) its columns."""
    return {
        "rf_test_hash_match": res.test_hash == rf_row["test_hash"],
        "rf_train_bal_hash_match": res.train_bal_hash == rf_row["train_bal_hash"],
        "rf_columns_match": (int(rf_row["n_cols"]) == len(res.columns)
                             and (rf_columns is None or list(rf_columns) == list(res.columns))),
    }


# ---------------------------------------------------------------------------- tables (from saved rows)

def verify_nested_pairs(rows: pd.DataFrame) -> pd.DataFrame:
    """Per (estimator, stratum, window, config, arm B/C, split): the arm A row of its reference exists and both
    use the same test and balanced-training patients, and the arm's clinical part has arm A's column count.
    Raises on any failure."""
    a = rows[rows.arm == "A"].set_index(["model", "stratum", "feature_window", "config", "iteration"])
    if not a.index.is_unique:
        raise AssertionError("duplicate arm A rows")
    out = []
    for r in rows[rows.arm != "A"].to_dict("records"):
        k = (r["model"], r["stratum"], r["feature_window"], r["reference_config"], int(r["iteration"]))
        reason = []
        if k not in a.index:
            reason.append("no arm A row")
        else:
            ra = a.loc[k]
            if ra["test_hash"] != r["test_hash"] or ra["train_bal_hash"] != r["train_bal_hash"]:
                reason.append("patients differ from arm A")
            if int(ra["n_cols"]) != int(r["n_clinical_cols"]):
                reason.append("clinical columns differ from arm A")
        out.append(dict(model=r["model"], stratum=r["stratum"], feature_window=r["feature_window"],
                        config=r["config"], arm=r["arm"], iteration=int(r["iteration"]), ok=not reason,
                        reason="; ".join(reason)))
    out = pd.DataFrame(out, columns=["model", "stratum", "feature_window", "config", "arm", "iteration", "ok",
                                     "reason"])
    if len(out) and not out.ok.all():
        raise AssertionError(f"{int((~out.ok).sum())} nested pairs fail: {out[~out.ok].head(5).to_dict('records')}")
    return out


def paired_vs_reference(rows: pd.DataFrame, *, arm="B", against="A", windows=None) -> pd.DataFrame:
    """Paired differences arm - against per split, Wilcoxon + Benjamini-Hochberg.

    BH as in the fixed-selection comparison: one group per (estimator, stratum, configuration), AUROC and
    AUPRC corrected separately over the windows. Arm A is the reference configuration's row. Returns the
    paired_tests() columns plus estimator, stratum, set, config, reference_config and the per-arm medians.
    """
    windows = windows or sorted(rows.feature_window.unique(), key=window_sort_key)
    out = []
    for (est, stratum), g in rows.groupby(["model", "stratum"], sort=False):
        parts, groups = [], {}
        for cfg in [c for c in NESTED_CONFIGS if c in set(g.loc[g.arm == arm, "config"])]:
            ref = NESTED_REFERENCE[cfg]
            sel = {arm: g[(g.arm == arm) & (g.config == cfg)],
                   against: (g[(g.arm == "A") & (g.config == ref)] if against == "A"
                             else g[(g.arm == against) & (g.config == cfg)])}
            for a_, d in sel.items():
                parts.append(d.assign(config=f"{cfg}::{a_}")[["config", "feature_window", "iteration", "auroc",
                                                                "auprc"]])
            groups[cfg] = [(f"{cfg}::{arm}", f"{cfg}::{against}")]
        if not groups:
            continue
        pt = paired_tests(pd.concat(parts, ignore_index=True), groups=groups, windows=windows)
        pt = pt.rename(columns={"group": "config"}).drop(columns=["config_a", "config_b"])
        med = pd.concat(parts).groupby(["config", "feature_window"])[["auroc", "auprc"]].median()
        for side, label in ((arm, "arm"), (against, "against")):
            pt[f"median_{label}"] = [med.loc[(f"{c}::{side}", w), m.lower()]
                                     for c, w, m in zip(pt.config, pt.window, pt.metric)]
        pt.insert(0, "stratum", stratum)
        pt.insert(0, "estimator", est)
        out.append(pt)
    if not out:
        return pd.DataFrame()
    out = pd.concat(out, ignore_index=True)
    out.insert(2, "set", out.config.map(SET_LABEL))
    out.insert(4, "reference_config", out.config.map(NESTED_REFERENCE))
    out["comparison"] = f"{arm}-{against}"
    out["pct_positive"] = 100.0 * out.share_positive
    return out.rename(columns={"metric": "measure", "q1": "q25", "q3": "q75"})


def long_table(paired: pd.DataFrame) -> pd.DataFrame:
    """The paired summary in the column layout of mech_vs_matched_rf_lgbm.csv."""
    order = {c: k for k, c in enumerate(NESTED_CONFIGS)}
    d = paired.assign(_c=paired.config.map(order), _w=paired.window.map(window_sort_key),
                      _m=paired.measure.map({"AUROC": 0, "AUPRC": 1}), _e=paired.estimator.map({"RF": 0, "LGBM": 1}))
    return d.sort_values(["_c", "_w", "_m", "_e"])[LONG_COLUMNS].reset_index(drop=True)


def absolute_medians(rows: pd.DataFrame, source: dict) -> pd.DataFrame:
    """Median and quartiles of AUROC / AUPRC per (estimator, stratum, window, model) in the layout of
    paper1_absolute_medians.csv (plus stratum). model = the clinical configuration for arm A,
    "nested_<config>" for arm B, "all_candidates_<config>" for arm C. ``source`` maps
    (model, stratum, window, config, arm) to the file the rows came from."""
    out = []
    for (est, stratum, win, cfg, arm), g in rows.groupby(["model", "stratum", "feature_window", "config", "arm"],
                                                         sort=False):
        label = cfg if arm == "A" else f"{ARM_NAME[arm]}_{cfg}"
        for m in ("auroc", "auprc"):
            out.append(dict(estimator=est, stratum=stratum, window=win, model=label, metric=m.upper(),
                            median=g[m].median(), q25=g[m].quantile(.25), q75=g[m].quantile(.75),
                            n_splits=int(g.iteration.nunique()),
                            source_file=source.get((est, stratum, win, cfg, arm), ""),
                            _e={"RF": 0, "LGBM": 1}.get(est, 2), _w=window_sort_key(win), _a=ARMS.index(arm),
                            _m=0 if m == "auroc" else 1))
    out = pd.DataFrame(out)
    if out.empty:
        return out
    return (out.sort_values(["stratum", "_e", "_w", "_a", "model", "_m"], kind="stable")
            .drop(columns=["_e", "_w", "_a", "_m"]).reset_index(drop=True))


def mechanism_counts_per_split(records: pd.DataFrame) -> pd.DataFrame:
    """One row per (stratum, config, window, split): arm A's column count and the nested pass's mechanism counts.
    ``records`` has one row per nested_columns record with stratum, config and feature_window added."""
    d = records.copy()
    d["n_clinical_cols"] = d.clinical_cols.map(len)
    d["n_mech_selected"] = d.mech_selected.map(len)
    d["n_clinical_rejected_by_nested_boruta"] = d.clinical_rejected.map(len)
    keep = ["stratum", "config", "feature_window", "iteration", "seed", "n_clinical_cols", "n_mech_candidates",
            "n_mech_filtered", "n_mech_selected", "n_clinical_rejected_by_nested_boruta", "flags"]
    d["flags"] = d["flags"].map(lambda f: ";".join(f) if isinstance(f, list) else "")
    return d[keep].sort_values(["stratum", "config", "feature_window", "iteration"],
                               key=lambda s: s.map(window_sort_key) if s.name == "feature_window" else s
                               ).reset_index(drop=True)


def selection_frequency(records: pd.DataFrame, min_share: float = MIN_SELECTION_SHARE) -> pd.DataFrame:
    """Mechanism columns accepted by the nested pass in >= ``min_share`` of the splits, per stratum, config and window."""
    out = []
    for (stratum, cfg, win), g in records.groupby(["stratum", "config", "feature_window"], sort=False):
        n = g.iteration.nunique()
        counts = pd.Series([c for cols in g.mech_selected for c in cols]).value_counts()
        for feat, k in counts.items():
            if k / n >= min_share:
                out.append(dict(stratum=stratum, config=cfg, set=SET_LABEL.get(cfg, ""), window=win, feature=feat,
                                n_splits_selected=int(k), n_splits=int(n), pct_splits=100.0 * k / n))
    out = pd.DataFrame(out, columns=["stratum", "config", "set", "window", "feature", "n_splits_selected", "n_splits",
                                     "pct_splits"])
    return out.sort_values(["stratum", "config", "window", "n_splits_selected", "feature"],
                           ascending=[True, True, True, False, True],
                           key=lambda s: s.map(window_sort_key) if s.name == "window" else s).reset_index(drop=True)


def shap_mechanism_share(shap: pd.DataFrame, mech_by_split: dict) -> dict:
    """Share of the total mean |SHAP| on mechanism columns: pooled over splits and per split.

    ``shap`` has iteration, feature, mean_abs_shap; ``mech_by_split`` maps iteration -> mechanism columns of
    that split's nested model."""
    pooled_m, pooled_t, per = 0.0, 0.0, []
    for it, g in shap.groupby("iteration"):
        mech = set(mech_by_split[int(it)])
        m = float(g.loc[g.feature.isin(mech), "mean_abs_shap"].sum())
        t = float(g.mean_abs_shap.sum())
        pooled_m, pooled_t = pooled_m + m, pooled_t + t
        per.append(m / t if t > 0 else np.nan)
    s = pd.Series(per)
    return dict(mechanism_share_pct=100 * pooled_m / pooled_t, per_split_median_pct=100 * s.median(),
                per_split_q25_pct=100 * s.quantile(.25), per_split_q75_pct=100 * s.quantile(.75), n_splits=len(s))


def shap_top_features(shap: pd.DataFrame, mech_columns: set, n_splits: int, top: int = 10) -> pd.DataFrame:
    """Top features by mean |SHAP| over all splits (a split that did not use the feature counts as 0)."""
    agg = (shap.groupby("feature").mean_abs_shap.agg(["sum", "size"])
           .rename(columns={"size": "n_splits_selected"}))
    agg["mean_abs_shap_over_splits"] = agg["sum"] / n_splits
    agg = agg.sort_values("mean_abs_shap_over_splits", ascending=False).head(top).reset_index()
    agg.insert(0, "rank", range(1, len(agg) + 1))
    agg["is_mechanism"] = agg.feature.isin(mech_columns)
    return agg[["rank", "feature", "is_mechanism", "mean_abs_shap_over_splits", "n_splits_selected"]]


def planned_runs():
    """(estimator, stratum, configuration, arm) of every run of ``hpc/submit_nested.sh all``, six windows each."""
    full = ([("all", ref, "A") for ref in dict.fromkeys(NESTED_REFERENCE.values())]
            + [("all", c, "B") for c in NESTED_CONFIGS] + [("all", "mechsig_all", "C")])
    periods = [(s, c, arm) for s in ("early", "late") for c, arm in (("baseline_ext", "A"), ("mechsig_all", "B"))]
    return [(est, *run) for est in ("RF", "LGBM") for run in full + periods]


# ---------------------------------------------------------------------------- symptom groups (Table S17)

SUBTYPE_GROUPS = ("anxiety_depression", "cardiorespiratory", "cognitive", "fatigue", "gastrointestinal")
SUBTYPE_CONFIGS = ("mechsig_viral", "mechsig_immuno", "mechsig_endo", "mechsig_all")
SUBTYPE_PER_SPLIT_COLUMNS = ["group", "config", "split", "auroc_A", "auroc_B", "auprc_A", "auprc_B", "d_auroc",
                             "d_auprc", "n_mech_selected", "n_clin_rejected_in_run2"]
SUBTYPE_SUMMARY_COLUMNS = [
    "group", "config", "n_splits", "median_auroc_A", "median_auprc_A", "median_auroc_B", "median_auprc_B",
    "median_d_auroc", "q25_d_auroc", "q75_d_auroc", "pct_splits_d_auroc>0",
    "median_d_auprc", "q25_d_auprc", "q75_d_auprc", "pct_splits_d_auprc>0", "n_splits_zero_mech",
]


def subtype_blocklist_from_source(source: str):
    """(SUBTYPE_FEATURE_BLOCKLIST, resolve_blocklist) as defined in scripts/run_symptom_groups.py.

    That script runs its whole analysis at import, so its two definitions are read from its source text: the
    dict literal by ``ast.literal_eval`` and the function by compiling its own ``def`` node. The nested subtype
    run therefore withholds exactly the columns the current subtype run withholds, from one definition.
    """
    import ast
    import re

    tree = ast.parse(source)
    blocklist, fn_node = None, None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "SUBTYPE_FEATURE_BLOCKLIST"
                                                for t in node.targets):
            blocklist = ast.literal_eval(node.value)
        elif isinstance(node, ast.FunctionDef) and node.name == "resolve_blocklist":
            fn_node = node
    if blocklist is None or fn_node is None:
        raise ValueError("SUBTYPE_FEATURE_BLOCKLIST or resolve_blocklist not found in the subtype script")
    namespace = {"_re": re, "SUBTYPE_FEATURE_BLOCKLIST": blocklist}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "<run_symptom_groups.resolve_blocklist>", "exec"),
         namespace)
    return blocklist, namespace["resolve_blocklist"]


def subtype_per_split(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per (group, configuration, split): arm A and arm B of the same split side by side.

    ``rows`` are run_nested.py rows of the symptom-group runs with a ``group`` column. Raises when an arm B row
    has no arm A row, or when a split without accepted mechanism columns has a non-zero difference (arm B is
    then arm A's columns on the same rows and seed, so the fits are identical).
    """
    a = rows[rows.arm == "A"].set_index(["group", "iteration"])
    if not a.index.is_unique:
        raise AssertionError("duplicate arm A rows")
    out = []
    for r in rows[rows.arm == "B"].to_dict("records"):
        k = (r["group"], int(r["iteration"]))
        if k not in a.index:
            raise AssertionError(f"{r['group']}/{r['config']} split {k[1]}: no arm A row")
        ra = a.loc[k]
        n_mech = int(r["n_mech_cols"])
        d_auroc, d_auprc = float(r["auroc"]) - float(ra["auroc"]), float(r["auprc"]) - float(ra["auprc"])
        if n_mech == 0 and (d_auroc != 0 or d_auprc != 0):
            raise AssertionError(f"{r['group']}/{r['config']} split {k[1]}: no mechanism column but B != A")
        out.append(dict(group=r["group"], config=r["config"], split=k[1], auroc_A=float(ra["auroc"]),
                        auroc_B=float(r["auroc"]), auprc_A=float(ra["auprc"]), auprc_B=float(r["auprc"]),
                        d_auroc=d_auroc, d_auprc=d_auprc, n_mech_selected=n_mech,
                        n_clin_rejected_in_run2=int(r["n_clinical_rejected_by_nested_boruta"])))
    out = pd.DataFrame(out, columns=SUBTYPE_PER_SPLIT_COLUMNS)
    order = {g: k for k, g in enumerate(SUBTYPE_GROUPS)}, {c: k for k, c in enumerate(SUBTYPE_CONFIGS)}
    return (out.assign(_g=out.group.map(order[0]), _c=out.config.map(order[1]))
            .sort_values(["_g", "_c", "split"]).drop(columns=["_g", "_c"]).reset_index(drop=True))


def subtype_summary(per_split: pd.DataFrame) -> pd.DataFrame:
    """Per (group, configuration): arm A and arm B medians, B - A median and quartiles, % of splits with B > A
    and the number of splits in which the second Boruta pass accepted no mechanism column. No p-values."""
    out = []
    for (g, c), d in per_split.groupby(["group", "config"], sort=False):
        row = dict(group=g, config=c, n_splits=len(d), median_auroc_A=d.auroc_A.median(),
                   median_auprc_A=d.auprc_A.median(), median_auroc_B=d.auroc_B.median(),
                   median_auprc_B=d.auprc_B.median(), n_splits_zero_mech=int((d.n_mech_selected == 0).sum()))
        for m in ("auroc", "auprc"):
            x = d[f"d_{m}"]
            row.update({f"median_d_{m}": x.median(), f"q25_d_{m}": x.quantile(.25), f"q75_d_{m}": x.quantile(.75),
                        f"pct_splits_d_{m}>0": 100 * float((x > 0).mean())})
        out.append(row)
    return pd.DataFrame(out, columns=SUBTYPE_SUMMARY_COLUMNS)
