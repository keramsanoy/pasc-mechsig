#!/usr/bin/env python
"""Paired statistics for the mechanism ablation (scripts/run_mechanism_ablation.py).

Reads results/ablation/perc<PERC>/<window>/strict/ablation_<config>.csv and
results/main/perc<PERC>/all_iterations.csv, re-verifies that both arms of every pair were fitted
on identical patients and identical baseline columns, and writes next to the ablation tables:

  ablation_all_rows.csv            every (window, config, repeat, arm) row, concatenated
  pair_verification.csv            one row per pair: patient / baseline-column check outcome
  paired_ablation_wilcoxon_bh.csv  full - base per repeat: median, IQR, share positive, Wilcoxon,
                                   BH within one group per mechanism configuration (6 windows),
                                   AUROC and AUPRC corrected separately -- the convention of
                                   scripts/paired_tests.py
  ablation_decomposition.csv       per repeat: original lift (mech - baseline, each with its own
                                   Boruta), ablation lift (full - base) and reselection
                                   (base - original baseline); original = ablation + reselection
  ablation_vs_original.csv         median / IQR / share positive of the three quantities per
                                   (window, config, metric), with the max identity residual

Nothing under results/main/ is modified.

With --estimator lgbm it reads results/ablation_lgbm/perc<PERC>/ (scripts/run_mechanism_ablation.py
--estimator lgbm) instead and writes there:

  ablation_all_rows.csv            every LightGBM (window, config, repeat, arm) row
  pair_verification.csv            both arms on identical patients, comparator = clinical subset
  rf_crosscheck.csv                every pair against the RF ablation pair: same test and
                                   balanced-training patients, comparator columns equal to the
                                   RF comparator's (abort on any failure)
  paired_ablation_wilcoxon_bh.csv  as above (augmented - comparator; BH within variant x metric
                                   over the windows, alpha 0.05) plus median AUROC/AUPRC and
                                   n_features per arm and the hyperparameter policy

When the own-selection baselines (baseline_ext, _no_td, _no_eng) are on disk it also writes,
all within LightGBM:

  baseline_patient_check.csv                  each baseline row on the patients of its mechanism pair
  ablation_decomposition.csv / ablation_vs_original.csv
                                              original lift (mechsig - baseline, own selections) =
                                              ablation lift (full - base) + reselection
                                              (base - baseline on its own selection)
  paired_original_reselection_wilcoxon_bh.csv Wilcoxon + BH for the original lift and the
                                              reselection effect (one group per variant and quantity)

The decomposition against the RF results/main/ is not used for LightGBM. Nothing under results/ablation/
is modified.

Usage:
  python scripts/ablation_tests.py                 # perc97
  python scripts/ablation_tests.py --perc 97 --out-dir /path
  python scripts/ablation_tests.py --estimator lgbm
"""
import argparse
import glob
import json
import os

import pandas as pd

import _bootstrap  # noqa: E402,F401
from pasc.config.paths import MAIN_RESULTS_DIR, ABLATION_RESULTS_DIR, ABLATION_LGBM_RESULTS_DIR  # noqa: E402
from pasc.analysis.paired import paired_tests  # noqa: E402
from pasc.analysis.ablation import (  # noqa: E402
    ABLATION_REFERENCE, LGBM_BASELINES, LGBM_VARIANTS, ablation_decomposition, ablation_groups,
    ablation_long_to_paired_input, lgbm_original_groups, lgbm_original_table, lgbm_summary,
    summarize_decomposition, verify_against_rf, verify_baseline_patients, verify_pairs,
)


def load_ablation_tables(root, configs=None):
    """Concatenated ablation_<config>.csv rows and {(window, config, iteration): columns record}."""
    files = sorted(glob.glob(os.path.join(root, "w*", "*", "ablation_*.csv")))
    files = [f for f in files if not os.path.basename(f).startswith("ablation_columns_")]
    if configs is not None:
        files = [f for f in files if os.path.basename(f)[len("ablation_"):-len(".csv")] in configs]
    rows = pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
    cols = {}
    for f in files:
        cfg = os.path.basename(f)[len("ablation_"):-len(".csv")]
        win = os.path.basename(os.path.dirname(os.path.dirname(f)))
        cpath = os.path.join(os.path.dirname(f), f"ablation_columns_{cfg}.json")
        if os.path.exists(cpath):
            with open(cpath) as fh:
                for r in json.load(fh):
                    cols[(win, cfg, int(r["iteration"]))] = r
    return files, rows, cols


def _sorted_windows(abl):
    return sorted(abl.feature_window.unique(), key=lambda w: tuple(int(x) for x in w[1:].split("_")))


def main_lgbm(args):
    lgbm_dir = os.path.join(args.lgbm_root, f"perc{args.perc}")
    rf_dir = os.path.join(args.ablation_root, f"perc{args.perc}")
    out_dir = args.out_dir or lgbm_dir
    os.makedirs(out_dir, exist_ok=True)

    files, abl, lgbm_cols = load_ablation_tables(lgbm_dir)
    if not files:
        raise SystemExit(f"no ablation_<config>.csv under {lgbm_dir}; "
                         f"run scripts/run_mechanism_ablation.py --estimator lgbm first")
    abl.to_csv(os.path.join(out_dir, "ablation_all_rows.csv"), index=False)
    print(f"Loaded {len(abl)} LightGBM arm rows from {len(files)} files "
          f"({abl.config.nunique()} configs x {abl.feature_window.nunique()} windows)")

    ver = verify_pairs(abl)
    ver.to_csv(os.path.join(out_dir, "pair_verification.csv"), index=False)
    print(f"Pairs verified (identical patients, comparator = clinical subset): {int(ver.ok.sum())}/{len(ver)}")

    mech = abl[abl.config.isin(LGBM_VARIANTS)]
    _, rf, rf_cols = load_ablation_tables(rf_dir, configs=set(mech.config.unique()))
    if rf.empty:
        raise SystemExit(f"no RF ablation tables under {rf_dir}; the cross-check needs them")
    xc = verify_against_rf(mech, rf, lgbm_cols, rf_cols)
    xc.to_csv(os.path.join(out_dir, "rf_crosscheck.csv"), index=False)
    print(f"Pairs matching the RF ablation (patients, comparator columns): {int(xc.ok.sum())}/{len(xc)}")

    configs = list(mech.config.unique())
    pt = paired_tests(ablation_long_to_paired_input(mech), groups=ablation_groups(configs),
                      windows=_sorted_windows(abl))
    summ = lgbm_summary(mech, pt)
    summ.to_csv(os.path.join(out_dir, "paired_ablation_wilcoxon_bh.csv"), index=False)
    pd.set_option("display.width", 240)
    print("\nLIGHTGBM PAIRED WILCOXON + BH (augmented - comparator; hyperparameters re-tuned per arm)")
    show = ["variant", "window", "metric", "augmented_median_AUROC", "comparator_median_AUROC",
            "augmented_median_AUPRC", "comparator_median_AUPRC", "median", "q1", "q3",
            "share_positive", "p_wilcoxon", "p_bh", "sig_bh_0.05", "n_pairs"]
    print(summ[show].round(4).to_string(index=False))

    # Own-selection baselines: the LightGBM original comparison and its decomposition
    have = [m for m in configs if ABLATION_REFERENCE[m] in set(abl.config)]
    if have:
        bv = verify_baseline_patients(abl[abl.config.isin(LGBM_BASELINES) | abl.config.isin(have)])
        bv.to_csv(os.path.join(out_dir, "baseline_patient_check.csv"), index=False)
        print(f"\nOwn-selection baseline rows on the patients of their mechanism pair: {int(bv.ok.sum())}/{len(bv)}")
        sub = abl[abl.config.isin(have) | abl.config.isin([ABLATION_REFERENCE[m] for m in have])]
        decomp = ablation_decomposition(lgbm_original_table(sub), sub[sub.config.isin(have)], model="LGBM")
        decomp.to_csv(os.path.join(out_dir, "ablation_decomposition.csv"), index=False)
        dsum = summarize_decomposition(decomp)
        dsum.to_csv(os.path.join(out_dir, "ablation_vs_original.csv"), index=False)
        po = paired_tests(ablation_long_to_paired_input(sub), groups=lgbm_original_groups(have),
                          windows=_sorted_windows(abl))
        po["variant"] = po.group.str.split("_", n=1).str[1]
        po["quantity"] = po.group.str.split("_", n=1).str[0]
        po.to_csv(os.path.join(out_dir, "paired_original_reselection_wilcoxon_bh.csv"), index=False)
        print("\nLIGHTGBM DECOMPOSITION (median per repeat; original = ablation + reselection)")
        print(dsum[dsum.quantity != "identity_residual_max_abs"]
              .pivot_table(index=["config", "feature_window", "metric"], columns="quantity",
                           values="median", sort=False).round(4).to_string())
        resid = dsum[dsum.quantity == "identity_residual_max_abs"]["median"].max()
        print(f"max |original - (ablation + reselection)|: {resid:.2e}")
        print("\nPAIRED WILCOXON + BH: original (mechsig vs own-selection baseline), "
              "reselection (comparator vs own-selection baseline)")
        print(po[["quantity", "variant", "window", "metric", "median", "q1", "q3", "share_positive",
                  "p_bh", "sig_bh_0.05", "n_pairs"]].round(4).to_string(index=False))
    else:
        print("\nNo own-selection baselines on disk (baseline_ext*); decomposition skipped")
    print(f"\nSaved to: {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perc", type=int, default=97)
    ap.add_argument("--main-root", default=str(MAIN_RESULTS_DIR))
    ap.add_argument("--ablation-root", default=str(ABLATION_RESULTS_DIR))
    ap.add_argument("--lgbm-root", default=str(ABLATION_LGBM_RESULTS_DIR))
    ap.add_argument("--estimator", choices=("rf", "lgbm"), default="rf")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    if args.estimator == "lgbm":
        return main_lgbm(args)

    abl_dir = os.path.join(args.ablation_root, f"perc{args.perc}")
    out_dir = args.out_dir or abl_dir
    os.makedirs(out_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(abl_dir, "w*", "*", "ablation_*.csv")))
    files = [f for f in files if not os.path.basename(f).startswith("ablation_columns_")]
    if not files:
        raise SystemExit(f"no ablation_<config>.csv under {abl_dir}; run scripts/run_mechanism_ablation.py first")
    abl = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    abl.to_csv(os.path.join(out_dir, "ablation_all_rows.csv"), index=False)
    print(f"Loaded {len(abl)} arm rows from {len(files)} files "
          f"({abl.config.nunique()} configs x {abl.feature_window.nunique()} windows)")

    full = abl[abl.arm == "full"]
    if "reproduces_original" in full.columns:
        n_bad = int((full.reproduces_original == False).sum())  # noqa: E712
        print(f"Full arm reproduces the original mechanism repeat: {len(full) - n_bad}/{len(full)}"
              + ("" if n_bad == 0 else "  <-- WARNING: mismatches present"))

    ver = verify_pairs(abl)
    ver.to_csv(os.path.join(out_dir, "pair_verification.csv"), index=False)
    print(f"Pairs verified (identical patients and baseline columns in both arms): {int(ver.ok.sum())}/{len(ver)}")

    windows = sorted(abl.feature_window.unique(), key=lambda w: tuple(int(x) for x in w[1:].split("_")))
    configs = [c for c in abl.config.unique()]
    pt = paired_tests(ablation_long_to_paired_input(abl), groups=ablation_groups(configs), windows=windows)
    pt.to_csv(os.path.join(out_dir, "paired_ablation_wilcoxon_bh.csv"), index=False)

    main_path = os.path.join(args.main_root, f"perc{args.perc}", "all_iterations.csv")
    if os.path.exists(main_path):
        main_df = pd.read_csv(main_path)
        decomp = ablation_decomposition(main_df, abl)
        decomp.to_csv(os.path.join(out_dir, "ablation_decomposition.csv"), index=False)
        summ = summarize_decomposition(decomp)
        summ.to_csv(os.path.join(out_dir, "ablation_vs_original.csv"), index=False)
        pd.set_option("display.width", 220)
        print("\nABLATION vs ORIGINAL (median paired difference per window; AUPRC primary)")
        print(summ[summ.quantity != "identity_residual_max_abs"]
              .pivot_table(index=["config", "feature_window", "metric"], columns="quantity",
                           values="median", sort=False).round(4).to_string())
        resid = summ[summ.quantity == "identity_residual_max_abs"]["median"].max()
        print(f"\nmax |original - (ablation + reselection)| over all pairs: {resid:.2e}")
    else:
        print(f"\n{main_path} not found -- decomposition against the original comparison skipped")

    print("\nPAIRED WILCOXON + BH (full - base)")
    print(pt.round(4).to_string(index=False))
    print(f"\nSaved to: {out_dir}")


if __name__ == "__main__":
    main()
