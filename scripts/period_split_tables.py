#!/usr/bin/env python
"""Tables of the index-period sensitivity analysis (scripts/run_period_split.py).

Fits nothing. Writes to results/ablation/perc97/period_split/ (the summary tables of both estimators):

  paired_wilcoxon_bh.csv          one row per estimator x stratum x window: median AUROC / AUPRC of the
                                  matched clinical and the mechanism model; median paired difference
                                  (mechanism - matched), its IQR, % of splits > 0, Wilcoxon signed-rank p and
                                  BH-adjusted p (within estimator x stratum x metric over the windows, as in
                                  paired_ablation_wilcoxon_bh.csv)
  paired_wilcoxon_bh_long.csv     the same statistics, one row per metric (paired_tests layout)
  period_split_summary.csv        everything in one table: the rows of paired_wilcoxon_bh.csv with the
                                  stratum's cohort figures, training cases, first PASC codes before the
                                  cutoff and the splits in which no mechanism column was selected
  cohort_by_stratum.csv           per stratum and overall: patients, cases, case prevalence; days from index
                                  date to the first PASC code (cases): median, IQR; control follow-up: median,
                                  IQR, 10th percentile
  pasc_codes_before_cutoff.csv    share of the cases' first PASC codes recorded before 2021-10-01 (whole
                                  cohort, then by index stratum)
  pasc_codes_by_quarter.csv       first PASC codes per calendar quarter (whole cohort, and by index stratum)
  training_cases_per_split.csv    cases in the training part of every split, per stratum and window
  ablation_all_rows.csv, pair_verification.csv   RF rows and the per-pair patient / column check

and next to the LightGBM rows (results/ablation_lgbm/perc97/period_split/): ablation_all_rows.csv,
pair_verification.csv and rf_crosscheck.csv (every LightGBM pair against the stratum's RF pair).

The descriptive tables need only the cohort cache, so they are written even before any model has run.

Usage:
  python scripts/period_split_tables.py
  python scripts/period_split_tables.py --smoke      # read the _smoke/ probes instead
"""
import argparse
import glob
import json
import os

import pandas as pd

import _bootstrap  # noqa: E402,F401
from pasc.config.paths import (  # noqa: E402
    COHORT_DIR, PERIOD_SPLIT_LGBM_RESULTS_DIR, PERIOD_SPLIT_RESULTS_DIR,
)
from pasc.cohort.combined import DATA_CUTOFF  # noqa: E402
from pasc.analysis.ablation import verify_against_rf, verify_pairs  # noqa: E402
from pasc.analysis.period import (  # noqa: E402
    MECH_CONFIG, MIN_TRAIN_CASES, STRATA, assign_period, cohort_by_stratum, combined_summary,
    followup_days_at_cutoff, low_training_cases, pasc_codes_before_cutoff, pasc_codes_by_quarter, summarize_period, window_sort_key,
)

ALL_WINDOWS = ["w0_21", "w0_30", "w0_60", "w0_90", "w30_60", "w60_90"]
MIN_DAYS_POST_ACUTE = 90       # case rule of scripts/run_main_analysis.py
MIN_FOLLOWUP_DAYS = int(os.environ.get("PASC_MIN_FOLLOWUP_DAYS", "365"))   # its confirmed-negative gate


def load_rows(root):
    """Concatenated per-split rows and {(stratum, window, config, iteration): columns record}."""
    files = sorted(glob.glob(os.path.join(root, "*", "w*", "*", f"ablation_{MECH_CONFIG}.csv")))
    files = [f for f in files if f.split(os.sep)[-4] in STRATA]
    if not files:
        return pd.DataFrame(), {}
    rows = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    cols = {}
    for f in files:
        stratum, window = f.split(os.sep)[-4], f.split(os.sep)[-3]
        cpath = os.path.join(os.path.dirname(f), f"ablation_columns_{MECH_CONFIG}.json")
        if os.path.exists(cpath):
            with open(cpath) as fh:
                for r in json.load(fh):
                    cols[(stratum, window, MECH_CONFIG, int(r["iteration"]))] = r
    return rows, cols


def _per_stratum(cols, stratum):
    return {k[1:]: v for k, v in cols.items() if k[0] == stratum}


def model_tables(rf_root, lgbm_root, out_dir):
    rf, rf_cols = load_rows(rf_root)
    if rf.empty:
        print(f"No RF period rows under {rf_root}; paired tables skipped")
        return None, None
    rf.to_csv(os.path.join(rf_root, "ablation_all_rows.csv"), index=False)
    ver = verify_pairs(rf)
    ver.to_csv(os.path.join(rf_root, "pair_verification.csv"), index=False)
    full = rf[rf.arm == "full"]
    if not full["full_is_main_pipeline_fit"].astype(bool).all():
        raise AssertionError("some RF full arms are not the main pipeline's fit")
    print(f"RF: {len(rf)} arm rows; pairs verified (same patients, baseline columns): {int(ver.ok.sum())}/{len(ver)}")

    summaries = [("RF", rf)]
    lgbm, lgbm_cols = load_rows(lgbm_root)
    if not lgbm.empty:
        lgbm.to_csv(os.path.join(lgbm_root, "ablation_all_rows.csv"), index=False)
        lver = verify_pairs(lgbm)
        lver.to_csv(os.path.join(lgbm_root, "pair_verification.csv"), index=False)
        xc = []
        for s in sorted(lgbm.stratum.unique()):
            x = verify_against_rf(lgbm[lgbm.stratum == s], rf[rf.stratum == s],
                                  _per_stratum(lgbm_cols, s), _per_stratum(rf_cols, s))
            x.insert(0, "stratum", s)
            xc.append(x)
        xc = pd.concat(xc, ignore_index=True)
        xc.to_csv(os.path.join(lgbm_root, "rf_crosscheck.csv"), index=False)
        print(f"LightGBM: {len(lgbm)} arm rows; pairs verified: {int(lver.ok.sum())}/{len(lver)}; "
              f"matching the RF pair: {int(xc.ok.sum())}/{len(xc)}")
        summaries.append(("LGBM", lgbm))
    else:
        print(f"No LightGBM period rows under {lgbm_root}; LightGBM summary skipped")

    wide, long = [], []
    for est, rows in summaries:
        windows = sorted(rows.feature_window.unique(), key=window_sort_key)
        w, lg = summarize_period(rows, est, windows)
        wide.append(w)
        long.append(lg)
        n_pairs = rows[rows.arm == "full"].groupby(["stratum", "feature_window"]).size()
        if (n_pairs != n_pairs.max()).any() or n_pairs.max() < 100:
            print(f"  NOTE {est}: splits per stratum x window {n_pairs.to_dict()} (100 expected for the final tables)")
    wide = pd.concat(wide, ignore_index=True)
    long = pd.concat(long, ignore_index=True)
    wide.to_csv(os.path.join(out_dir, "paired_wilcoxon_bh.csv"), index=False)
    long.to_csv(os.path.join(out_dir, "paired_wilcoxon_bh_long.csv"), index=False)

    pd.set_option("display.width", 240)
    show = ["estimator", "stratum", "window", "n_splits"]
    for m in ("AUROC", "AUPRC"):
        show += [f"{m}_median_matched", f"{m}_median_mechanism", f"{m}_diff_median",
                 f"{m}_pct_splits_positive", f"{m}_p_bh"]
    print("\nMECHANISM - MATCHED CLINICAL MODEL, PER INDEX PERIOD")
    print(wide[show].round(4).to_string(index=False))

    # training cases per split
    files = sorted(glob.glob(os.path.join(rf_root, "*", "w*", "*", "training_cases.csv")))
    files = [f for f in files if f.split(os.sep)[-4] in STRATA]
    if files:
        tc = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        tc.to_csv(os.path.join(out_dir, "training_cases_per_split.csv"), index=False)
        low = low_training_cases(tc)
        summ = tc.groupby("stratum").n_train_pos.agg(["min", "median", "max"])
        print(f"\nTraining cases per split:\n{summ.to_string()}")
        if len(low):
            print(f"WARNING: {len(low)} stratum x window x split rows have fewer than {MIN_TRAIN_CASES} training "
                  f"cases: {sorted(low.stratum.unique())}")
    return wide, dict(summaries)


def descriptive_tables(out_dir):
    cohort = pd.read_parquet(os.path.join(COHORT_DIR, "combined_strict_all_patients.parquet"))
    ids = None
    for w in ALL_WINDOWS:
        d = pd.read_parquet(os.path.join(COHORT_DIR, f"enhanced_{w}_strict_all_patients.parquet"),
                            columns=["person_id", "label"])
        if ids is None:
            ids = d
        elif set(d.person_id) != set(ids.person_id):
            raise AssertionError(f"{w}: the analysis cohort differs from {ALL_WINDOWS[0]}")
    if cohort.person_id.duplicated().any():
        raise AssertionError("cohort table: person_id is not unique")
    df = ids.merge(cohort.drop(columns=["label"]), on="person_id", how="left", validate="one_to_one")
    lab = ids.merge(cohort[["person_id", "label"]], on="person_id", how="left", suffixes=("", "_cohort"))
    if df.covid_index_date.isna().any() or not (lab.label == lab.label_cohort).all():
        raise AssertionError("analysis cohort and cohort table disagree (missing index dates or labels)")
    df["followup_days"] = followup_days_at_cutoff(df, DATA_CUTOFF).to_numpy()
    df["stratum"] = assign_period(df.covid_index_date)

    # the analysis cohort must satisfy the main run's case rule and confirmed-negative gate
    cases, controls = df[df.label == 1], df[df.label == 0]
    dtp = (pd.to_datetime(cases.first_pacs_date) - pd.to_datetime(cases.covid_index_date)).dt.days
    issues = {"cases without a PASC date": int(dtp.isna().sum()),
              f"cases with first code < {MIN_DAYS_POST_ACUTE} d": int((dtp < MIN_DAYS_POST_ACUTE).sum()),
              f"controls with follow-up < {MIN_FOLLOWUP_DAYS} d": int((controls.followup_days < MIN_FOLLOWUP_DAYS).sum())}
    for k, v in issues.items():
        if v:
            print(f"WARNING: {v} {k}")

    cbs = cohort_by_stratum(df)
    cbs.to_csv(os.path.join(out_dir, "cohort_by_stratum.csv"), index=False)
    before = pasc_codes_before_cutoff(df)
    before.to_csv(os.path.join(out_dir, "pasc_codes_before_cutoff.csv"), index=False)
    quarters = pasc_codes_by_quarter(df)
    quarters.to_csv(os.path.join(out_dir, "pasc_codes_by_quarter.csv"), index=False)

    pd.set_option("display.width", 240)
    print("\nCOHORT BY INDEX PERIOD")
    print(cbs.round(4).to_string(index=False))
    print("\nFIRST PASC CODES BEFORE THE CUTOFF")
    print(before.round(4).to_string(index=False))
    small = quarters[(quarters.n_first_pasc_codes > 0) & (quarters.n_first_pasc_codes < 11)]
    print(f"\nFirst PASC codes per quarter: {len(quarters)} quarters written"
          + (f"; {len(small)} have 1-10 codes (small cells: check before any export)" if len(small) else ""))
    return cbs, before


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rf-root", default=str(PERIOD_SPLIT_RESULTS_DIR))
    ap.add_argument("--lgbm-root", default=str(PERIOD_SPLIT_LGBM_RESULTS_DIR))
    ap.add_argument("--out-dir", default=None, help="summary tables (default: the RF root)")
    ap.add_argument("--smoke", action="store_true", help="read the _smoke/ probes of run_period_split.py")
    args = ap.parse_args()
    rf_root, lgbm_root = args.rf_root, args.lgbm_root
    if args.smoke:
        rf_root, lgbm_root = os.path.join(rf_root, "_smoke"), os.path.join(lgbm_root, "_smoke")
    out_dir = args.out_dir or rf_root
    os.makedirs(out_dir, exist_ok=True)

    cbs, before = descriptive_tables(out_dir)
    print()
    wide, rows = model_tables(rf_root, lgbm_root, out_dir)
    if wide is not None:
        summary = combined_summary(wide, cbs, before, rows)
        summary.to_csv(os.path.join(out_dir, "period_split_summary.csv"), index=False)
        print(f"\nCombined table: period_split_summary.csv ({len(summary)} rows x {summary.shape[1]} columns)")
    print(f"\nSaved to: {out_dir}")


if __name__ == "__main__":
    main()
