"""Paired ablation: mechanism-feature value with the Boruta selection held fixed.

The main comparison (mechsig_<x> minus its baseline, both with their own Boruta
pass) confounds two things: the mechanism columns themselves and the fact that
Boruta, run on a larger candidate pool, may pick a *different* set of baseline
columns. This module isolates the first from the second.

For one (window, repeat) the main run saved the Boruta selection of a mechanism
configuration (features_<config>_RF.json). That selection is split into the
columns that belong to the matched baseline configuration and the columns that
do not (the mechanism columns). Two models are then fitted on the *same*
train/test split and the *same* balanced training sample as the original repeat
(seed 42 + 1000*i, see pasc.modeling.pipeline.run_single_iteration):

    arm "base"  the selected baseline columns alone
    arm "full"  the selected baseline columns plus the selected mechanism columns

Neither arm reruns the prevalence filter or Boruta: the saved selection already
passed both on this exact balanced training sample. Both arms are fitted with
pasc.modeling.pipeline.fit_and_evaluate, so imputation, tuning protocol and
metrics are those of the main pipeline and every learned step sees training rows
only. The "full" arm uses exactly the columns, order, seed and grid of the
original mechanism model, so it must reproduce the original repeat's AUROC/AUPRC;
the driver (scripts/run_mechanism_ablation.py) checks that.

Decomposition, per repeat and metric, given that full == original mechanism run:

    original lift   = mech_orig - base_orig
    ablation lift   = full      - base              (mechanism columns, selection fixed)
    reselection     = base      - base_orig         (baseline columns re-picked by Boruta
                                                     in the presence of mechanism columns)
    original lift   = ablation lift + reselection
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pasc.modeling.pipeline import (
    balance_training_set, fit_and_evaluate, fit_and_evaluate_lgbm, prevalence_filter,
)

ARMS = ("base", "full")

# Mechanism configuration -> the baseline configuration it extends
# (pasc.features.enhanced.build_enhanced_model_configs). The *_no_td and *_no_eng
# variants are compared against their own stripped baselines, never against
# baseline_ext.
ABLATION_REFERENCE = {
    "mechsig_viral": "baseline_ext",
    "mechsig_immuno": "baseline_ext",
    "mechsig_endo": "baseline_ext",
    "mechsig_all": "baseline_ext",
    "mechsig_all_sym": "baseline_ext",          # combined set plus the symptom proxies (sensitivity)
    "mechsig_all_no_td": "baseline_ext_no_td",
    "mechsig_viral_no_eng": "baseline_ext_no_eng",
    "mechsig_immuno_no_eng": "baseline_ext_no_eng",
    "mechsig_endo_no_eng": "baseline_ext_no_eng",
    "mechsig_all_no_eng": "baseline_ext_no_eng",
}
# the main run fits these; mechsig_all_sym exists in the nested analysis only
JOINT_SELECTION_CONFIGS = tuple(c for c in ABLATION_REFERENCE if c != "mechsig_all_sym")


def check_reference_nesting(configs: dict, mech_config: str, reference: Optional[str] = None) -> list:
    """Return the baseline columns of ``mech_config`` after checking they nest inside it."""
    reference = ABLATION_REFERENCE[mech_config] if reference is None else reference
    mech_cols, base_cols = list(configs[mech_config]), list(configs[reference])
    extra = sorted(set(base_cols) - set(mech_cols))
    if extra:
        raise ValueError(f"{reference} is not a subset of {mech_config}; "
                         f"columns only in the baseline: {extra[:5]}{' ...' if len(extra) > 5 else ''}")
    return base_cols


def split_selection(selected: Sequence[str], baseline_cols: Sequence[str]) -> tuple[list, list]:
    """Split one saved Boruta selection into (baseline part, mechanism part), order preserved.

    Raises if the selection has duplicates, so that the two parts are disjoint and
    together equal the selection.
    """
    selected = list(selected)
    if len(set(selected)) != len(selected):
        dup = sorted({c for c in selected if selected.count(c) > 1})
        raise ValueError(f"selection contains duplicate columns: {dup}")
    base_set = set(baseline_cols)
    base_part = [c for c in selected if c in base_set]
    mech_part = [c for c in selected if c not in base_set]
    assert set(base_part).isdisjoint(mech_part) and sorted(base_part + mech_part) == sorted(selected)
    return base_part, mech_part


def ids_hash(ids) -> str:
    """Order-independent SHA-256 of a set of patient identifiers."""
    arr = np.sort(np.asarray(ids).astype(str))
    return hashlib.sha256("\n".join(arr.tolist()).encode()).hexdigest()


@dataclass
class ArmResult:
    arm: str
    columns: list
    n_train: int
    n_train_bal: int
    n_test: int
    n_test_pos: int
    train_hash: str
    train_bal_hash: str
    test_hash: str
    auroc: float
    auprc: float
    best_params: dict
    y_pred_proba: Optional[np.ndarray] = None
    extra: dict = field(default_factory=dict)   # LightGBM tuning record; empty for the RF


@dataclass
class PairResult:
    iteration: int
    seed: int
    baseline_cols: list
    mech_cols: list
    forced_present: list
    base: Optional[ArmResult]
    full: Optional[ArmResult]
    checks: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)

    @property
    def d_auroc(self) -> float:
        if self.base is None or self.full is None:
            return float("nan")
        return self.full.auroc - self.base.auroc

    @property
    def d_auprc(self) -> float:
        if self.base is None or self.full is None:
            return float("nan")
        return self.full.auprc - self.base.auprc


def _fit_arm(arm, X, cols, col_pos, train_idx, test_idx, bal_idx, y, ids, model_type, seed,
             compute_shap, keep_proba, fit_kwargs=None):
    """Fit one arm on the shared split. Patient hashes are computed from the rows actually used."""
    pos = [col_pos[c] for c in cols]
    Xa = np.ascontiguousarray(X[:, pos])
    X_train, X_test = Xa[train_idx], Xa[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    X_train_bal, y_train_bal = X_train[bal_idx], y_train[bal_idx]
    if model_type == "LGBM":
        fit = fit_and_evaluate_lgbm(X_train_bal, y_train_bal, X_test, y_test, seed=seed,
                                    **(fit_kwargs or {}))
    else:
        fit = fit_and_evaluate(X_train_bal, y_train_bal, X_test, y_test,
                               model_type=model_type, seed=seed, compute_shap=compute_shap)
    ids_train = ids[train_idx]
    return ArmResult(
        arm=arm,
        columns=list(cols),
        n_train=int(len(train_idx)),
        n_train_bal=int(len(bal_idx)),
        n_test=int(len(test_idx)),
        n_test_pos=int(y_test.sum()),
        train_hash=ids_hash(ids_train),
        train_bal_hash=ids_hash(ids_train[bal_idx]),
        test_hash=ids_hash(ids[test_idx]),
        auroc=float(fit["auroc"]),
        auprc=float(fit["auprc"]),
        best_params=dict(fit["best_params"]),
        y_pred_proba=(fit["y_pred_proba"] if keep_proba else None),
        extra=dict(fit.get("extra") or {}),
    )


def run_paired_ablation_iteration(
    X, y, feature_names, selected, baseline_cols, iteration, *,
    person_ids=None, model_type="RF", random_state_base=42, forced_features=None,
    compute_shap=False, keep_proba=False, fit_kwargs=None,
) -> PairResult:
    """One repeat: split and balance once, fit the "base" and "full" arms on that sample.

    Args:
        X: float32 matrix with the columns ``feature_names`` (same rows as the main run).
        y: labels.
        feature_names: column names of ``X``; must contain every column in ``selected``.
        selected: the saved Boruta selection of the mechanism configuration for this repeat.
        baseline_cols: columns of the matched baseline configuration.
        iteration: repeat number i; the seed is ``random_state_base + 1000*i``.
        person_ids: patient identifiers aligned with the rows of ``X``; defaults to the row
            index (recorded in the hashes either way).
        forced_features: forced-in controls (engagement); checked to be present in both arms
            whenever they were part of the selection.
        model_type: "RF" (pasc.modeling.pipeline.fit_and_evaluate) or "LGBM"
            (fit_and_evaluate_lgbm, extra keyword arguments in ``fit_kwargs``). For "LGBM" the
            run also checks that re-applying the prevalence filter to the pinned columns on this
            balanced sample drops nothing.
    """
    seed = random_state_base + iteration * 1000
    feature_names = list(feature_names)
    y = np.asarray(y, dtype=int)
    ids = np.arange(len(y)) if person_ids is None else np.asarray(person_ids)
    if len(ids) != len(y) or X.shape[0] != len(y):
        raise ValueError("X, y and person_ids must have the same number of rows")
    col_pos = {c: k for k, c in enumerate(feature_names)}
    missing = [c for c in selected if c not in col_pos]
    if missing:
        raise KeyError(f"selected columns absent from the feature matrix: {missing[:5]}")

    base_part, mech_part = split_selection(selected, baseline_cols)
    forced_present = [c for c in (forced_features or []) if c in selected]

    # One split and one balanced sample per repeat; both arms index into them.
    # train_test_split depends only on y and the seed, so this is the split of the
    # original repeat regardless of how many columns the matrix has.
    row_idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(row_idx, test_size=0.2, random_state=seed, stratify=y)
    y_train = y[train_idx]
    bal_idx, _ = balance_training_set(np.arange(len(train_idx)).reshape(-1, 1), y_train, random_state=seed)
    bal_idx = bal_idx.ravel()

    flags = []
    if not mech_part:
        flags.append("no_mechanism_columns_selected")
    if not base_part:
        flags.append("no_baseline_columns_selected")

    common = dict(X=X, col_pos=col_pos, train_idx=train_idx, test_idx=test_idx, bal_idx=bal_idx,
                  y=y, ids=ids, model_type=model_type, seed=seed, compute_shap=compute_shap,
                  keep_proba=keep_proba, fit_kwargs=fit_kwargs)
    full = _fit_arm("full", cols=base_part + mech_part, **common)
    if base_part:
        base = _fit_arm("base", cols=base_part, **common) if mech_part else full
    else:
        base = None

    checks = {
        "patients_identical": (base is None) or (
            base.train_hash == full.train_hash
            and base.train_bal_hash == full.train_bal_hash
            and base.test_hash == full.test_hash),
        "baseline_cols_identical": (base is None) or (base.columns == full.columns[:len(base.columns)]),
        "full_matches_saved_selection": full.columns == base_part + mech_part
                                         and set(full.columns) == set(selected),
        "forced_in_both_arms": all(c in full.columns and (base is None or c in base.columns)
                                   for c in forced_present),
    }
    if model_type == "LGBM":
        # The pinned selection passed the <1% filter on this balanced sample in the main run;
        # re-applying it must drop nothing (same rows, same columns).
        pos = [col_pos[c] for c in full.columns]
        X_bal = X[train_idx][bal_idx][:, pos]          # float32, as in the main run
        _, _, n_dropped = prevalence_filter(X_bal, full.columns, forced_features=forced_features)
        checks["prevalence_filter_passes"] = n_dropped == 0
    if not all(checks.values()):
        failed = [k for k, v in checks.items() if not v]
        raise AssertionError(f"iteration {iteration}: paired-ablation invariants violated: {failed}")

    return PairResult(iteration=iteration, seed=seed, baseline_cols=base_part, mech_cols=mech_part,
                      forced_present=forced_present, base=base, full=full, checks=checks, flags=flags)


# ---------------------------------------------------------------------------- tabulation

def pair_to_rows(pair: PairResult, *, window, config, reference, mode="strict", boruta_perc=97,
                 model_type="RF", orig_auroc=None, orig_auprc=None, repro_tol=1e-6) -> list[dict]:
    """Two long-format rows (one per arm) for ablation_<config>.csv."""
    rows = []
    for arm_name in ARMS:
        arm = getattr(pair, arm_name)
        if arm is None:
            continue
        shared = arm is pair.full and arm_name == "base"  # no mechanism columns: arms coincide
        row = dict(
            feature_window=window, mode=mode, config=config, reference_config=reference,
            boruta_perc=boruta_perc, model=model_type, iteration=pair.iteration, seed=pair.seed,
            arm=arm_name, pair_id=f"{window}/{config}/{pair.iteration}",
            auroc=arm.auroc, auprc=arm.auprc,
            n_cols=len(arm.columns), n_baseline_cols=len(pair.baseline_cols),
            n_mech_cols=len(pair.mech_cols), n_forced_present=len(pair.forced_present),
            n_train=arm.n_train, n_train_bal=arm.n_train_bal, n_test=arm.n_test,
            n_test_pos=arm.n_test_pos,
            train_hash=arm.train_hash, train_bal_hash=arm.train_bal_hash, test_hash=arm.test_hash,
            best_params=str(arm.best_params),
            arms_coincide=shared,
            flags=";".join(pair.flags),
        )
        row.update(arm.extra)
        for k, v in pair.checks.items():
            row[k] = bool(v)
        if arm_name == "full" and orig_auroc is not None:
            row["orig_auroc"] = float(orig_auroc)
            row["orig_auprc"] = float(orig_auprc)
            row["abs_diff_orig_auroc"] = abs(arm.auroc - float(orig_auroc))
            row["abs_diff_orig_auprc"] = abs(arm.auprc - float(orig_auprc))
            row["reproduces_original"] = bool(row["abs_diff_orig_auroc"] <= repro_tol
                                              and row["abs_diff_orig_auprc"] <= repro_tol)
        else:
            row["orig_auroc"] = row["orig_auprc"] = np.nan
            row["abs_diff_orig_auroc"] = row["abs_diff_orig_auprc"] = np.nan
            row["reproduces_original"] = np.nan
        rows.append(row)
    return rows


ABLATION_ROW_COLUMNS = [
    "feature_window", "mode", "config", "reference_config", "boruta_perc", "model", "iteration", "seed",
    "arm", "pair_id", "auroc", "auprc", "n_cols", "n_baseline_cols", "n_mech_cols", "n_forced_present",
    "n_train", "n_train_bal", "n_test", "n_test_pos", "train_hash", "train_bal_hash", "test_hash",
    "best_params", "arms_coincide", "flags", "patients_identical", "baseline_cols_identical",
    "full_matches_saved_selection", "forced_in_both_arms", "orig_auroc", "orig_auprc",
    "abs_diff_orig_auroc", "abs_diff_orig_auprc", "reproduces_original",
]


def arm_label(config: str, arm: str) -> str:
    """Pseudo-config name used so pasc.analysis.paired.paired_tests can pair the two arms."""
    return f"{config}::{arm}"


def ablation_long_to_paired_input(ablation: pd.DataFrame) -> pd.DataFrame:
    """Rewrite the ablation table so each arm is a pseudo-configuration for paired_tests()."""
    out = ablation.copy()
    out["config"] = [arm_label(c, a) for c, a in zip(out["config"], out["arm"])]
    return out[["config", "feature_window", "iteration", "auroc", "auprc"]]


def ablation_groups(configs: Sequence[str] = JOINT_SELECTION_CONFIGS) -> dict:
    """BH groups mirroring pasc.analysis.paired.GROUPS: one group per mechanism configuration."""
    return {f"ablation_{c}": [(arm_label(c, "full"), arm_label(c, "base"))] for c in configs}


def verify_pairs(ablation: pd.DataFrame) -> pd.DataFrame:
    """Re-check, from the saved table, that both arms of every pair share patients and baseline columns.

    Returns one row per pair with the outcome; raises if any pair fails.
    """
    rows = []
    for pid, g in ablation.groupby("pair_id", sort=False):
        arms = g.set_index("arm")
        if "base" not in arms.index or "full" not in arms.index:
            rows.append(dict(pair_id=pid, ok=True, reason="single-arm pair (no baseline columns)"))
            continue
        b, f = arms.loc["base"], arms.loc["full"]
        same_patients = all(b[h] == f[h] for h in ("train_hash", "train_bal_hash", "test_hash"))
        same_n = all(int(b[k]) == int(f[k]) for k in ("n_train", "n_train_bal", "n_test", "n_test_pos"))
        same_base = int(b["n_baseline_cols"]) == int(f["n_baseline_cols"]) == int(b["n_cols"])
        checks_ok = bool(b["patients_identical"]) and bool(f["baseline_cols_identical"])
        ok = same_patients and same_n and same_base and checks_ok
        rows.append(dict(pair_id=pid, ok=ok, reason="" if ok else "hash/count mismatch between arms"))
    out = pd.DataFrame(rows)
    bad = out[~out.ok]
    if len(bad):
        raise AssertionError(f"{len(bad)} ablation pairs fail the patient/baseline-column check: "
                             f"{bad.pair_id.tolist()[:5]}")
    return out


def ablation_decomposition(all_iterations: pd.DataFrame, ablation: pd.DataFrame,
                           reference: dict | None = None,
                           metrics=("auroc", "auprc"), model="RF") -> pd.DataFrame:
    """Per (window, config, iteration): original lift, ablation lift and reselection effect.

    ``all_iterations`` is results/main/perc97/all_iterations.csv; ``ablation`` the concatenated
    ablation_<config>.csv tables. ``identity_residual`` = original - (ablation + reselection); it is
    zero whenever the "full" arm reproduces the original mechanism run.
    """
    reference = ABLATION_REFERENCE if reference is None else reference
    if "model" in all_iterations.columns:
        all_iterations = all_iterations[all_iterations["model"] == model]
    if "model" in ablation.columns:
        ablation = ablation[ablation["model"] == model]
    main = all_iterations.set_index(["config", "feature_window", "iteration"])
    if not main.index.is_unique:
        raise ValueError("all_iterations has duplicate (config, feature_window, iteration) rows")
    base_arm = ablation[ablation.arm == "base"].set_index(["config", "feature_window", "iteration"])
    full_arm = ablation[ablation.arm == "full"].set_index(["config", "feature_window", "iteration"])

    rows = []
    for (cfg, win, it), f in full_arm.iterrows():
        ref = reference.get(cfg)
        if ref is None or (cfg, win, it) not in base_arm.index:
            continue
        if (cfg, win, it) not in main.index or (ref, win, it) not in main.index:
            continue
        b, mo, bo = base_arm.loc[(cfg, win, it)], main.loc[(cfg, win, it)], main.loc[(ref, win, it)]
        row = dict(config=cfg, reference_config=ref, feature_window=win, iteration=int(it),
                   n_baseline_cols=int(f["n_baseline_cols"]), n_mech_cols=int(f["n_mech_cols"]))
        for m in metrics:
            orig = float(mo[m]) - float(bo[m])
            abl = float(f[m]) - float(b[m])
            resel = float(b[m]) - float(bo[m])
            row.update({
                f"{m}_base_orig": float(bo[m]), f"{m}_mech_orig": float(mo[m]),
                f"{m}_base_arm": float(b[m]), f"{m}_full_arm": float(f[m]),
                f"{m}_original_lift": orig, f"{m}_ablation_lift": abl,
                f"{m}_reselection": resel, f"{m}_identity_residual": orig - (abl + resel),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_decomposition(decomp: pd.DataFrame, metrics=("auroc", "auprc")) -> pd.DataFrame:
    """Median, IQR and share-positive of the three paired quantities per (window, config, metric)."""
    rows = []
    for (cfg, win), g in decomp.groupby(["config", "feature_window"], sort=False):
        for m in metrics:
            for q in ("original_lift", "ablation_lift", "reselection"):
                d = g[f"{m}_{q}"]
                rows.append(dict(config=cfg, reference_config=g["reference_config"].iloc[0],
                                 feature_window=win, metric=m.upper(), quantity=q, n_pairs=int(len(d)),
                                 median=float(d.median()), q1=float(d.quantile(.25)),
                                 q3=float(d.quantile(.75)), share_positive=float((d > 0).mean())))
            rows.append(dict(config=cfg, reference_config=g["reference_config"].iloc[0],
                             feature_window=win, metric=m.upper(), quantity="identity_residual_max_abs",
                             n_pairs=int(len(g)), median=float(g[f"{m}_identity_residual"].abs().max()),
                             q1=np.nan, q3=np.nan, share_positive=np.nan))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- LightGBM check
# The same paired design with LightGBM as the estimator: identical splits, balanced samples,
# imputation and pinned RF selection; only the learner and its tuning grid change.
#   full == "augmented"  : every column of the RF mechsig_* Boruta selection of that repeat
#   base == "comparator" : the clinical (matched-baseline) columns of that same selection
# Hyperparameters are re-tuned independently in each arm, as the RF ablation's base arm is
# (fit_and_evaluate runs its own grid search per arm).

LGBM_VARIANTS = {"mechsig_all": "plain", "mechsig_all_no_td": "no_td", "mechsig_all_no_eng": "no_eng"}
ARM_ROLE = {"full": "augmented", "base": "comparator"}
HYPERPARAM_POLICY = "retune_per_arm"

LGBM_ROW_COLUMNS = ABLATION_ROW_COLUMNS + [
    "variant", "arm_role", "hyperparameter_policy", "tuning_scoring", "early_stopping_metric",
    "learning_rate", "num_leaves", "min_child_samples", "best_iteration",
    "cv_accuracy", "cv_auroc", "cv_auprc", "cv_fold_best_iterations",
    "prevalence_filter_passes",
    "rf_test_hash_match", "rf_train_bal_hash_match", "rf_baseline_cols_match", "rf_mech_cols_match",
]


def check_against_rf(pair: PairResult, rf_arm_rows: dict, rf_columns: dict) -> dict:
    """Compare one LightGBM pair with the RF ablation pair of the same (window, config, repeat).

    ``rf_arm_rows`` maps arm -> row (dict-like) of the RF ablation_<config>.csv; ``rf_columns`` is
    that repeat's record of ablation_columns_<config>.json. The comparator columns must equal the
    RF comparator's columns, and every arm must use the RF's test and balanced-training patients.
    """
    rf_full = rf_arm_rows["full"]
    arms = [a for a in (pair.full, pair.base) if a is not None]
    return {
        "rf_test_hash_match": all(a.test_hash == rf_full["test_hash"] for a in arms)
                              and all(r["test_hash"] == rf_full["test_hash"] for r in rf_arm_rows.values()),
        "rf_train_bal_hash_match": all(a.train_bal_hash == rf_full["train_bal_hash"] for a in arms),
        "rf_baseline_cols_match": list(pair.baseline_cols) == list(rf_columns["baseline_cols"])
                                  and (pair.base is None or pair.base.columns == list(rf_columns["baseline_cols"])),
        "rf_mech_cols_match": list(pair.mech_cols) == list(rf_columns["mech_cols"]),
    }


def verify_against_rf(lgbm: pd.DataFrame, rf: pd.DataFrame, lgbm_columns: dict, rf_columns: dict) -> pd.DataFrame:
    """Re-check from the saved tables that every LightGBM pair matches its RF ablation pair.

    ``lgbm`` / ``rf`` are concatenated ablation_<config>.csv tables; ``*_columns`` map
    (feature_window, config, iteration) -> record of ablation_columns_<config>.json.
    Checks per pair: both LightGBM arms share the test patients, those equal the RF test patients,
    the comparator columns are a subset of the augmented columns and equal the RF comparator's.
    Returns one row per pair; raises if any pair fails or has no RF counterpart.
    """
    key = ["feature_window", "config", "iteration", "arm"]
    rf_idx = rf.set_index(key)
    rows = []
    for (win, cfg, it), g in lgbm.groupby(["feature_window", "config", "iteration"], sort=False):
        arms = g.set_index("arm")
        lc, rc = lgbm_columns.get((win, cfg, int(it))), rf_columns.get((win, cfg, int(it)))
        reason = []
        if lc is None or rc is None:
            reason.append("columns record missing")
        else:
            if list(lc["baseline_cols"]) != list(rc["baseline_cols"]):
                reason.append("comparator columns differ from the RF comparator")
            if list(lc["mech_cols"]) != list(rc["mech_cols"]):
                reason.append("mechanism columns differ from the RF")
            n_base, n_mech = len(lc["baseline_cols"]), len(lc["mech_cols"])
            n_cols = arms["n_cols"].astype(int)
            if not (int(n_cols.get("full", -1)) == n_base + n_mech
                    and ("base" not in n_cols or int(n_cols["base"]) == n_base)
                    and arms["baseline_cols_identical"].astype(bool).all()):
                reason.append("comparator not the clinical prefix-subset of the augmented columns")
        if arms["test_hash"].nunique() != 1:
            reason.append("arms use different test patients")
        for arm, r in arms.iterrows():
            if (win, cfg, it, arm) not in rf_idx.index:
                reason.append(f"no RF row for arm {arm}")
                continue
            rr = rf_idx.loc[(win, cfg, it, arm)]
            if r["test_hash"] != rr["test_hash"] or r["train_bal_hash"] != rr["train_bal_hash"]:
                reason.append(f"{arm}: patients differ from the RF")
            if int(r["n_cols"]) != int(rr["n_cols"]):
                reason.append(f"{arm}: column count differs from the RF")
        rows.append(dict(feature_window=win, config=cfg, iteration=int(it), ok=not reason,
                         reason="; ".join(reason)))
    out = pd.DataFrame(rows)
    bad = out[~out.ok]
    if len(bad):
        raise AssertionError(f"{len(bad)} LightGBM pairs fail the cross-check against the RF ablation: "
                             f"{bad.head(5).to_dict('records')}")
    return out


def lgbm_summary(ablation: pd.DataFrame, paired: pd.DataFrame) -> pd.DataFrame:
    """paired_tests() output plus per-arm medians and n_features, one row per (variant, window, metric)."""
    med = (ablation.groupby(["config", "feature_window", "arm"])
           .agg(auroc=("auroc", "median"), auprc=("auprc", "median"), n_cols=("n_cols", "median"))
           .reset_index())
    out = paired.copy()
    out["config"] = out["config_a"].str.split("::").str[0]
    out["variant"] = out["config"].map(LGBM_VARIANTS)
    out["reference_config"] = out["config"].map(ABLATION_REFERENCE)
    for arm, role in ARM_ROLE.items():
        m = med[med.arm == arm].rename(columns={"feature_window": "window", "auroc": f"{role}_median_AUROC",
                                                "auprc": f"{role}_median_AUPRC",
                                                "n_cols": f"{role}_median_n_features"})
        out = out.merge(m.drop(columns="arm"), on=["config", "window"], how="left")
    out["hyperparameter_policy"] = HYPERPARAM_POLICY
    lead = ["variant", "config", "reference_config", "window", "metric"]
    return out[lead + [c for c in out.columns if c not in lead and c not in ("config_a", "config_b")]]


# ---------------------------------------------------------------------------- LightGBM: own-selection baselines
# The other half of the RF design for LightGBM: the matched baseline fitted on ITS OWN pinned RF
# Boruta selection (features_baseline_ext*_RF.json), same splits, balanced samples and tuning.
# With it, per repeat and metric (all LightGBM):
#   original lift = mechsig full arm (= mechsig on its own selection) - baseline on its own selection
#   ablation lift = full - base                          (mechanism columns, selection fixed)
#   reselection   = base - baseline on its own selection (clinical columns lost to the mechanism pool)
#   original lift = ablation lift + reselection

LGBM_BASELINES = {"baseline_ext": "plain", "baseline_ext_no_td": "no_td", "baseline_ext_no_eng": "no_eng"}
LGBM_MECH_OF_BASELINE = {ABLATION_REFERENCE[m]: m for m in LGBM_VARIANTS}
BASELINE_ARM_ROLE = "clinical_own_selection"

# The individual mechanism sets with LightGBM: fitted only when named explicitly (--configs), through
# the same paired path as mechsig_all. Kept out of LGBM_VARIANTS so the default LightGBM run, the
# baseline -> mechanism mapping above and the tables built from them stay unchanged.
LGBM_SET_VARIANTS = {"mechsig_viral": "viral", "mechsig_immuno": "immuno", "mechsig_endo": "endo"}


def default_ablation_configs(estimator: str) -> list:
    """Configurations scripts/run_mechanism_ablation.py fits when none are named.

    RF: every mechanism configuration with a joint selection. LightGBM: the combined set's variants and their
    own-selection baselines.
    """
    if estimator == "lgbm":
        return list(LGBM_VARIANTS) + list(LGBM_BASELINES)
    return list(JOINT_SELECTION_CONFIGS)


def check_patients_against(pair: PairResult, ref_row) -> dict:
    """Both arms of ``pair`` use the test and balanced-training patients of ``ref_row`` (same split)."""
    arms = [a for a in (pair.full, pair.base) if a is not None]
    return {
        "rf_test_hash_match": all(a.test_hash == ref_row["test_hash"] for a in arms),
        "rf_train_bal_hash_match": all(a.train_bal_hash == ref_row["train_bal_hash"] for a in arms),
    }


def verify_baseline_patients(ablation: pd.DataFrame) -> pd.DataFrame:
    """Every own-selection baseline row uses the patients of its matched mechanism pair (saved tables)."""
    base = ablation[ablation.config.isin(LGBM_BASELINES)]
    mech = ablation[ablation.config.isin(LGBM_VARIANTS) & (ablation.arm == "full")]
    mech = mech.set_index(["config", "feature_window", "iteration"])
    rows = []
    for r in base.to_dict("records"):
        key = (LGBM_MECH_OF_BASELINE[r["config"]], r["feature_window"], int(r["iteration"]))
        if key not in mech.index:
            rows.append(dict(config=r["config"], feature_window=r["feature_window"], iteration=key[2],
                             ok=False, reason="no matched mechanism pair"))
            continue
        m = mech.loc[key]
        ok = r["test_hash"] == m["test_hash"] and r["train_bal_hash"] == m["train_bal_hash"]
        rows.append(dict(config=r["config"], feature_window=r["feature_window"], iteration=key[2], ok=ok,
                         reason="" if ok else "patients differ from the mechanism pair"))
    out = pd.DataFrame(rows)
    if len(out) and (~out.ok).any():
        raise AssertionError(f"{int((~out.ok).sum())} baseline rows fail the patient check: "
                             f"{out[~out.ok].head(5).to_dict('records')}")
    return out


def lgbm_original_table(ablation: pd.DataFrame) -> pd.DataFrame:
    """all_iterations-shaped LightGBM table: mechsig on its own selection (= full arm) and the baselines."""
    mech = ablation[ablation.config.isin(LGBM_VARIANTS) & (ablation.arm == "full")]
    base = ablation[ablation.config.isin(LGBM_BASELINES)]
    return pd.concat([mech, base])[["config", "feature_window", "iteration", "model", "auroc", "auprc"]]


def lgbm_original_groups(mech_configs) -> dict:
    """BH groups (one per variant and quantity, six windows each) for paired_tests on arm labels."""
    groups = {}
    for m in mech_configs:
        ref, v = ABLATION_REFERENCE[m], LGBM_VARIANTS[m]
        groups[f"original_{v}"] = [(arm_label(m, "full"), arm_label(ref, "full"))]
        groups[f"reselection_{v}"] = [(arm_label(m, "base"), arm_label(ref, "full"))]
    return groups


# ---------------------------------------------------------------------------- three-arm decomposition tables
# Paper tables for both estimators, built from the existing per-split decomposition files
# (ablation_decomposition.csv). Arms, all on the same patients per split:
#   own        clinical model on its own Boruta selection   (RF: main run; LGBM: own-selection baseline)
#   comparator clinical columns of the mechsig selection     (arm "base")
#   augmented  every column of the mechsig selection          (arm "full")
#   total = augmented - own,  mechanism = augmented - comparator,  feature_choice = comparator - own

THREE_ARM_QUANTITIES = ("total", "mechanism", "feature_choice")
_DECOMP_NAMES = {"total": "original_lift", "mechanism": "ablation_lift", "feature_choice": "reselection"}


def three_arm_table(decomp: pd.DataFrame, rows: pd.DataFrame, own: pd.DataFrame, estimator: str,
                    tol: float = 1e-12) -> pd.DataFrame:
    """Per split: three arms, feature counts and the three differences per metric.

    ``decomp`` is an existing ablation_decomposition.csv, ``rows`` the matching ablation rows (seeds,
    test hashes), ``own`` one row per (config, feature_window, iteration) of the own-selection clinical
    model with auroc, auprc, seed, n_clinical_own and test_hash. Asserts, per split, that the three
    arm values agree with ``decomp``, that total == mechanism + feature_choice (``tol``), that the
    seeds agree and that all three arms share one test hash.
    """
    decomp = decomp[decomp.config.isin(LGBM_VARIANTS)]
    full = rows[rows.arm == "full"].set_index(["config", "feature_window", "iteration"])
    base = rows[rows.arm == "base"].set_index(["config", "feature_window", "iteration"])
    own = own.set_index(["config", "feature_window", "iteration"])
    out, problems = [], []
    for d in decomp.to_dict("records"):
        k = (d["config"], d["feature_window"], int(d["iteration"]))
        ko = (d["reference_config"], d["feature_window"], int(d["iteration"]))
        f, b, o = full.loc[k], base.loc[k], own.loc[ko]
        r = dict(estimator=estimator, feature_window=d["feature_window"], variant=LGBM_VARIANTS[d["config"]],
                 config=d["config"], reference_config=d["reference_config"], split=k[2], seed=int(f["seed"]),
                 n_clinical_own=int(o["n_clinical_own"]), n_clinical_comparator=int(d["n_baseline_cols"]),
                 n_mechanism=int(d["n_mech_cols"]))
        for m in ("auroc", "auprc"):
            arms = dict(own=float(o[m]), comparator=float(b[m]), augmented=float(f[m]))
            for a, v in arms.items():
                r[f"{m}_{a}"] = v
            r[f"{m}_total"] = arms["augmented"] - arms["own"]
            r[f"{m}_mechanism"] = arms["augmented"] - arms["comparator"]
            r[f"{m}_feature_choice"] = arms["comparator"] - arms["own"]
            if abs(r[f"{m}_total"] - (r[f"{m}_mechanism"] + r[f"{m}_feature_choice"])) > tol:
                problems.append((k, f"{m}: total != mechanism + feature_choice"))
            for q, name in _DECOMP_NAMES.items():
                if abs(r[f"{m}_{q}"] - float(d[f"{m}_{name}"])) > tol:
                    problems.append((k, f"{m}_{q} differs from ablation_decomposition.csv"))
        if not (int(f["seed"]) == int(b["seed"]) == int(o["seed"])):
            problems.append((k, "seeds differ"))
        if not (f["test_hash"] == b["test_hash"] == o["test_hash"]):
            problems.append((k, "test patients differ between arms"))
        out.append(r)
    if problems:
        raise AssertionError(f"{len(problems)} three-arm checks failed: {problems[:5]}")
    return pd.DataFrame(out)


def summarize_three_arm(per_split: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Long summary: one row per (estimator, variant, window, metric, quantity).

    Median and IQR of the paired difference, share of splits > 0, Wilcoxon signed-rank p and
    Benjamini-Hochberg p within each estimator x variant x metric x quantity over the windows;
    plus the median of each arm for that metric and the median feature counts.
    """
    from scipy.stats import wilcoxon
    from pasc.analysis.paired import benjamini_hochberg

    rows = []
    for (est, var, cfg, win), g in per_split.groupby(["estimator", "variant", "config", "feature_window"],
                                                      sort=False):
        for m in ("auroc", "auprc"):
            for q in THREE_ARM_QUANTITIES:
                d = g[f"{m}_{q}"]
                rows.append(dict(
                    estimator=est, variant=var, config=cfg, reference_config=g.reference_config.iloc[0],
                    window=win, metric=m.upper(), quantity=q, n_splits=len(d),
                    median_own=g[f"{m}_own"].median(), median_comparator=g[f"{m}_comparator"].median(),
                    median_augmented=g[f"{m}_augmented"].median(),
                    median=d.median(), q1=d.quantile(.25), q3=d.quantile(.75),
                    share_positive=float((d > 0).mean()),
                    p_wilcoxon=float(wilcoxon(d).pvalue) if (d != 0).any() else 1.0,
                    median_n_clinical_own=g.n_clinical_own.median(),
                    median_n_clinical_comparator=g.n_clinical_comparator.median(),
                    median_n_mechanism=g.n_mechanism.median()))
    out = pd.DataFrame(rows)
    out["p_bh"] = np.nan
    for _, idx in out.groupby(["estimator", "variant", "metric", "quantity"]).groups.items():
        out.loc[idx, "p_bh"] = benjamini_hochberg(out.loc[idx, "p_wilcoxon"].to_numpy())
        out.loc[idx, "bh_group_size"] = len(idx)
    out[f"sig_bh_{alpha}"] = out.p_bh < alpha
    return out


def three_arm_wide(summary: pd.DataFrame) -> pd.DataFrame:
    """One row per (estimator, variant, window): arm medians and every quantity x metric side by side."""
    keys = ["estimator", "variant", "config", "reference_config", "window"]
    base = summary.drop_duplicates(keys)[keys + ["n_splits", "median_n_clinical_own",
                                                 "median_n_clinical_comparator", "median_n_mechanism"]]
    arms = (summary.drop_duplicates(keys + ["metric"])
            .pivot_table(index=keys, columns="metric",
                         values=["median_own", "median_comparator", "median_augmented"], sort=False))
    arms.columns = [f"{m}_{v}" for v, m in arms.columns]
    stats = summary.pivot_table(index=keys, columns=["metric", "quantity"],
                                values=["median", "q1", "q3", "share_positive", "p_wilcoxon", "p_bh"],
                                sort=False)
    stats.columns = [f"{m}_{q}_{v}" for v, m, q in stats.columns]
    out = base.merge(arms.reset_index(), on=keys).merge(stats.reset_index(), on=keys)
    lead = keys + ["n_splits"]
    ordered = lead + sorted(c for c in out.columns if c not in lead)
    return out[ordered]
