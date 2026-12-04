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

Usage:
  python scripts/ablation_tests.py                 # perc97
  python scripts/ablation_tests.py --perc 97 --out-dir /path
"""
import argparse
import glob
import os

import pandas as pd

import _bootstrap  # noqa: E402,F401
from pasc.config.paths import MAIN_RESULTS_DIR, ABLATION_RESULTS_DIR  # noqa: E402
from pasc.analysis.paired import paired_tests  # noqa: E402
from pasc.analysis.ablation import (  # noqa: E402
    ablation_decomposition, ablation_groups, ablation_long_to_paired_input, summarize_decomposition,
    verify_pairs,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perc", type=int, default=97)
    ap.add_argument("--main-root", default=str(MAIN_RESULTS_DIR))
    ap.add_argument("--ablation-root", default=str(ABLATION_RESULTS_DIR))
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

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
