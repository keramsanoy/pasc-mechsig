"""Index-period sensitivity analysis: the paired ablation refitted inside each period stratum.

Patients are split by COVID-19 index date into "early" (before PERIOD_CUTOFF, 1 October 2021) and
"late" (on or after it). Inside one stratum the primary comparison of results/ablation/perc97
(mechsig_all against its matched clinical model) is repeated, but nothing is pinned to the main run.
For repeat i (seed 42 + 1000*i):

  1. stratified 80/20 split of the stratum's rows, 1:1 undersampling of the training part
  2. prevalence filter (< 1 %) and Boruta on the balanced training rows over the mechsig_all columns,
     engagement controls forced: steps 1-4 of pasc.modeling.pipeline.run_single_iteration
  3. pasc.analysis.ablation.run_paired_ablation_iteration with that selection
       full  every selected column            (the mechanism model, as the main pipeline fits it)
       base  the selected baseline_ext columns  (the matched clinical model)
     each arm with its own median imputation and grid search on the balanced training rows, scored
     on the stratum's untouched test part

The LightGBM check uses the same strata, splits and balanced samples and pins the stratum's RF
Boruta selection, as the full-cohort LightGBM check pins the main RF selection.

The module also builds the descriptive tables (cohort per stratum, first PASC codes per calendar
quarter) and the paired summary. It does no file I/O.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pasc.analysis.ablation import (
    ABLATION_REFERENCE, ABLATION_ROW_COLUMNS, LGBM_ROW_COLUMNS, PairResult, ablation_long_to_paired_input,
    arm_label, pair_to_rows, run_paired_ablation_iteration,
)
from pasc.analysis.paired import paired_tests
from pasc.modeling.pipeline import balance_training_set, boruta_select, prevalence_filter

PERIOD_CUTOFF = pd.Timestamp("2021-10-01")
STRATA = ("early", "late")
STRATUM_RULE = {"early": f"index date < {PERIOD_CUTOFF.date()}", "late": f"index date >= {PERIOD_CUTOFF.date()}",
                "all": "all index dates"}
MIN_TRAIN_CASES = 300              # warn when a stratum's training part has fewer cases
MECH_CONFIG = "mechsig_all"
REFERENCE_CONFIG = ABLATION_REFERENCE[MECH_CONFIG]   # baseline_ext

PERIOD_EXTRA_COLUMNS = [
    "stratum", "period_cutoff", "n_train_pos",
    "n_features_initial", "n_features_filtered", "n_features_boruta", "full_is_main_pipeline_fit",
]


def period_row_columns(model_type: str) -> list:
    """Column order of the per-split ablation_mechsig_all.csv of the period analysis."""
    return (LGBM_ROW_COLUMNS if model_type == "LGBM" else ABLATION_ROW_COLUMNS) + PERIOD_EXTRA_COLUMNS


def assign_period(index_dates, cutoff: pd.Timestamp = PERIOD_CUTOFF) -> np.ndarray:
    """"early" for an index date before ``cutoff``, "late" on or after it (the cutoff day is late)."""
    d = pd.to_datetime(pd.Series(index_dates)).reset_index(drop=True)
    if d.isna().any():
        raise ValueError(f"{int(d.isna().sum())} patients have no index date")
    return np.where(d < cutoff, "early", "late")


# ---------------------------------------------------------------------------- training cases

def training_case_counts(y, iterations: Sequence[int], random_state_base: int = 42) -> pd.DataFrame:
    """Cases and controls in the training and test part of every split (the split of the main pipeline)."""
    y = np.asarray(y, dtype=int)
    rows = []
    for i in iterations:
        seed = random_state_base + 1000 * i
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=seed, stratify=y)
        rows.append(dict(iteration=int(i), seed=seed, n_train=len(tr), n_train_pos=int(y[tr].sum()),
                         n_test=len(te), n_test_pos=int(y[te].sum())))
    return pd.DataFrame(rows)


def low_training_cases(counts: pd.DataFrame, min_cases: int = MIN_TRAIN_CASES) -> pd.DataFrame:
    """Splits whose training part has fewer than ``min_cases`` cases."""
    return counts[counts["n_train_pos"] < min_cases]


# ---------------------------------------------------------------------------- one split

def run_stratum_iteration(
    X, y, feature_names, baseline_cols, iteration, *, person_ids=None, random_state_base=42,
    forced_features=None, boruta_perc=97, boruta_max_iter=50, boruta_n_estimators=500,
) -> tuple[PairResult, dict]:
    """One split of one stratum: the main pipeline's filter and Boruta, then both arms on that selection.

    ``X`` holds the stratum's rows and the mechanism configuration's columns ``feature_names`` in
    builder order. Steps 1-4 are those of run_single_iteration (same seed, split, balanced sample,
    filter and Boruta call); the arms are fitted by run_paired_ablation_iteration, which recomputes
    the same split from ``y`` and the seed. The full arm must use the selection in its original order,
    so that it is the fit run_single_iteration would make; this holds when the baseline columns come
    first in builder order, and is checked (``full_is_main_pipeline_fit``).

    Returns the pair and a record of the selection (columns, feature counts, training cases).
    """
    seed = random_state_base + iteration * 1000
    feature_names = list(feature_names)
    y = np.asarray(y, dtype=int)

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    X_bal, y_bal = balance_training_set(X_train, y_train, random_state=seed)
    kept_idx, kept_names, _ = prevalence_filter(X_bal, feature_names, forced_features=forced_features)
    _, selected = boruta_select(
        X_bal[:, kept_idx], y_bal, kept_names, random_state=seed, max_iter=boruta_max_iter,
        n_estimators=boruta_n_estimators, forced_features=forced_features, boruta_perc=boruta_perc,
    )

    pair = run_paired_ablation_iteration(
        X, y, feature_names, selected, baseline_cols, iteration, person_ids=person_ids, model_type="RF",
        random_state_base=random_state_base, forced_features=forced_features,
    )
    pair.checks["full_is_main_pipeline_fit"] = pair.full.columns == list(selected)
    if not pair.checks["full_is_main_pipeline_fit"]:
        raise AssertionError(f"iteration {iteration}: the full arm's column order differs from the Boruta "
                             f"selection, so it is not the main pipeline's fit (baseline columns must come "
                             f"first in builder order)")
    info = dict(selected=list(selected), n_features_initial=len(feature_names),
                n_features_filtered=len(kept_names), n_features_boruta=len(selected),
                n_train_pos=int(y_train.sum()))
    return pair, info


def period_rows(pair: PairResult, *, stratum: str, window: str, model_type: str, n_train_pos: int,
                n_features_initial: int, n_features_filtered: int, n_features_boruta: int,
                boruta_perc: int = 97, cutoff: pd.Timestamp = PERIOD_CUTOFF) -> list[dict]:
    """The two arm rows of pair_to_rows, tagged with the stratum (pair_id is stratum/window/config/i)."""
    rows = pair_to_rows(pair, window=window, config=MECH_CONFIG, reference=REFERENCE_CONFIG, mode="strict",
                        boruta_perc=boruta_perc, model_type=model_type)
    for r in rows:
        r.update(stratum=stratum, period_cutoff=str(cutoff.date()), pair_id=f"{stratum}/{r['pair_id']}",
                 n_train_pos=int(n_train_pos), n_features_initial=int(n_features_initial),
                 n_features_filtered=int(n_features_filtered), n_features_boruta=int(n_features_boruta))
    return rows


# ---------------------------------------------------------------------------- paired summary

def summarize_period(rows: pd.DataFrame, estimator: str, windows: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired statistics of mechanism (full) minus matched clinical model (base) per stratum and window.

    Wilcoxon signed-rank and Benjamini-Hochberg as in paired_ablation_wilcoxon_bh.csv: one correction
    group per stratum (the mechanism configuration's group of the full-cohort file), AUROC and AUPRC
    corrected separately over the windows. Returns (wide, long): wide has one row per stratum x window
    with both metrics, long is the paired_tests() output.
    """
    d = rows.copy()
    d["config"] = d["config"] + "@" + d["stratum"]
    strata = [s for s in STRATA if s in set(d["stratum"])]
    groups = {s: [(arm_label(f"{MECH_CONFIG}@{s}", "full"), arm_label(f"{MECH_CONFIG}@{s}", "base"))]
              for s in strata}
    long = paired_tests(ablation_long_to_paired_input(d), groups=groups, windows=list(windows))
    long = long.rename(columns={"group": "stratum"})
    long.insert(0, "estimator", estimator)

    med = (rows.groupby(["stratum", "feature_window", "arm"])
           .agg(auroc=("auroc", "median"), auprc=("auprc", "median"), n_cols=("n_cols", "median"),
                n_train_pos=("n_train_pos", "median"))
           .sort_index())
    wide = []
    for (s, w), g in long.groupby(["stratum", "window"], sort=False):
        r = dict(estimator=estimator, stratum=s, index_date_rule=STRATUM_RULE[s], window=w, config=MECH_CONFIG,
                 reference_config=REFERENCE_CONFIG, n_splits=int(g["n_pairs"].iloc[0]),
                 median_train_cases=float(med.loc[(s, w, "full"), "n_train_pos"]),
                 matched_median_n_features=float(med.loc[(s, w, "base"), "n_cols"]),
                 mechanism_median_n_features=float(med.loc[(s, w, "full"), "n_cols"]))
        for t in g.to_dict("records"):
            m = t["metric"]
            r[f"{m}_median_matched"] = float(med.loc[(s, w, "base"), m.lower()])
            r[f"{m}_median_mechanism"] = float(med.loc[(s, w, "full"), m.lower()])
            r[f"{m}_diff_median"] = t["median"]
            r[f"{m}_diff_q1"] = t["q1"]
            r[f"{m}_diff_q3"] = t["q3"]
            r[f"{m}_pct_splits_positive"] = 100.0 * t["share_positive"]
            r[f"{m}_p_wilcoxon"] = t["p_wilcoxon"]
            r[f"{m}_p_bh"] = t["p_bh"]
            r[f"{m}_sig_bh_0.05"] = t["sig_bh_0.05"]
            r["bh_group_size"] = int(t["bh_group_size"])
        wide.append(r)
    return pd.DataFrame(wide), long


# ---------------------------------------------------------------------------- descriptives

def followup_days_at_cutoff(cohort: pd.DataFrame, data_cutoff: pd.Timestamp) -> pd.Series:
    """Follow-up in days, re-capped at the data cutoff as scripts/run_main_analysis.py does before its
    confirmed-negative gate: last observation = min(observation-period end, death, cutoff)."""
    idx = pd.to_datetime(cohort["covid_index_date"])
    if {"obs_end", "death_date"}.issubset(cohort.columns):
        last = pd.concat([pd.to_datetime(cohort["obs_end"], errors="coerce"),
                          pd.to_datetime(cohort["death_date"], errors="coerce"),
                          pd.Series(data_cutoff, index=cohort.index)], axis=1).min(axis=1)
        return (last - idx).dt.days
    return np.minimum(cohort["followup_days"], (data_cutoff - idx).dt.days)


def _q(s: pd.Series, q: float) -> float:
    s = s.dropna()
    return float(s.quantile(q)) if len(s) else np.nan


def cohort_by_stratum(df: pd.DataFrame) -> pd.DataFrame:
    """Size, cases, time to the first PASC code (cases) and follow-up (controls) per stratum and overall.

    ``df`` has one row per analysis patient with label, stratum, covid_index_date, first_pacs_date and
    followup_days.
    """
    rows = []
    for name in (*STRATA, "all"):
        g = df if name == "all" else df[df["stratum"] == name]
        cases, controls = g[g["label"] == 1], g[g["label"] == 0]
        dtp = (pd.to_datetime(cases["first_pacs_date"]) - pd.to_datetime(cases["covid_index_date"])).dt.days
        fu = controls["followup_days"]
        rows.append(dict(
            stratum=name, index_date_rule=STRATUM_RULE[name],
            n_patients=len(g), n_cases=len(cases), n_controls=len(controls),
            case_prevalence=len(cases) / len(g) if len(g) else np.nan,
            n_cases_with_pasc_date=int(dtp.notna().sum()),
            days_to_first_pasc_median=_q(dtp, .5), days_to_first_pasc_q1=_q(dtp, .25),
            days_to_first_pasc_q3=_q(dtp, .75),
            control_followup_days_median=_q(fu, .5), control_followup_days_q1=_q(fu, .25),
            control_followup_days_q3=_q(fu, .75), control_followup_days_p10=_q(fu, .10),
        ))
    return pd.DataFrame(rows)


def _cases_with_code(df: pd.DataFrame) -> pd.DataFrame:
    c = df[(df["label"] == 1)].copy()
    c["first_pacs_date"] = pd.to_datetime(c["first_pacs_date"])
    return c[c["first_pacs_date"].notna()]


def pasc_codes_by_quarter(df: pd.DataFrame, cutoff: pd.Timestamp = PERIOD_CUTOFF) -> pd.DataFrame:
    """First PASC codes of the cases per calendar quarter (every quarter in range, zeros kept),
    in total and by the patient's index stratum."""
    c = _cases_with_code(df)
    if c.empty:
        return pd.DataFrame(columns=["quarter", "quarter_start", "quarter_end", "before_cutoff",
                                     "n_first_pasc_codes", "n_index_early", "n_index_late"])
    q = c["first_pacs_date"].dt.to_period("Q")
    quarters = pd.period_range(q.min(), q.max(), freq="Q")
    by = pd.crosstab(q, c["stratum"]).reindex(index=quarters, columns=list(STRATA), fill_value=0)
    return pd.DataFrame(dict(
        quarter=[str(p) for p in quarters],
        quarter_start=[p.start_time.date() for p in quarters],
        quarter_end=[p.end_time.date() for p in quarters],
        before_cutoff=[p.end_time < cutoff for p in quarters],
        n_first_pasc_codes=by.sum(axis=1).to_numpy(),
        n_index_early=by["early"].to_numpy(),
        n_index_late=by["late"].to_numpy(),
    ))


def pasc_codes_before_cutoff(df: pd.DataFrame, cutoff: pd.Timestamp = PERIOD_CUTOFF) -> pd.DataFrame:
    """Share of the cases' first PASC codes recorded before ``cutoff``: whole cohort, then by index stratum."""
    c = _cases_with_code(df)
    rows = []
    for name in ("all", *STRATA):
        g = c if name == "all" else c[c["stratum"] == name]
        before = int((g["first_pacs_date"] < cutoff).sum())
        rows.append(dict(population="analysis cohort cases", index_stratum=name, index_date_rule=STRATUM_RULE[name],
                         cutoff=str(cutoff.date()), n_cases_with_code=len(g), n_first_code_before_cutoff=before,
                         n_first_code_on_or_after_cutoff=len(g) - before,
                         share_before_cutoff=before / len(g) if len(g) else np.nan))
    return pd.DataFrame(rows)


def window_sort_key(w: str) -> tuple:
    return tuple(int(x) for x in w[1:].split("_"))



# ---------------------------------------------------------------------------- one combined table

SUMMARY_COHORT_COLUMNS = [
    "n_patients", "n_cases", "n_controls", "case_prevalence", "train_cases_per_split",
    "days_to_first_pasc_median", "days_to_first_pasc_q1", "days_to_first_pasc_q3",
    "control_followup_days_median", "control_followup_days_q1", "control_followup_days_q3",
    "control_followup_days_p10",
    "first_pasc_code_before_cutoff_n", "first_pasc_code_before_cutoff_share",
    "cohort_first_pasc_code_before_cutoff_share",
]


def combined_summary(paired_wide: pd.DataFrame, cohort: pd.DataFrame, codes_before: pd.DataFrame,
                     rows_by_estimator: dict) -> pd.DataFrame:
    """Every reported number in one table, one row per estimator x stratum x window.

    The stratum's cohort figures (cohort_by_stratum, pasc_codes_before_cutoff) are repeated on each of
    its rows; the whole-cohort share of first PASC codes before the cutoff is a constant column. Adds the
    number of splits in which Boruta selected no mechanism column (the two arms are then identical).
    """
    c = cohort[cohort["stratum"].isin(STRATA)].drop(columns=["index_date_rule", "n_cases_with_pasc_date"])
    b = codes_before.set_index("index_stratum")
    c = c.assign(first_pasc_code_before_cutoff_n=c["stratum"].map(b["n_first_code_before_cutoff"]),
                 first_pasc_code_before_cutoff_share=c["stratum"].map(b["share_before_cutoff"]),
                 cohort_first_pasc_code_before_cutoff_share=float(b.loc["all", "share_before_cutoff"]))
    nomech = []
    for est, rows in rows_by_estimator.items():
        full = rows[rows["arm"] == "full"]
        n = (full["n_mech_cols"] == 0).groupby([full["stratum"], full["feature_window"]]).sum()
        nomech.append(pd.DataFrame(dict(estimator=est, stratum=n.index.get_level_values(0),
                                        window=n.index.get_level_values(1),
                                        splits_without_mechanism_columns=n.to_numpy().astype(int))))
    out = (paired_wide.rename(columns={"median_train_cases": "train_cases_per_split"})
           .merge(c, on="stratum", how="left", validate="many_to_one")
           .merge(pd.concat(nomech, ignore_index=True), on=["estimator", "stratum", "window"], how="left",
                  validate="one_to_one"))
    lead = ["estimator", "stratum", "index_date_rule", "window", "config", "reference_config"]
    model = ["n_splits", "splits_without_mechanism_columns", "matched_median_n_features",
             "mechanism_median_n_features"]
    metric = [c for c in paired_wide.columns if c.startswith(("AUROC_", "AUPRC_"))] + ["bh_group_size"]
    order = lead + SUMMARY_COHORT_COLUMNS + model + metric
    missing = set(out.columns) - set(order)
    if missing:
        raise AssertionError(f"columns left out of the combined table: {sorted(missing)}")
    return out[order]
