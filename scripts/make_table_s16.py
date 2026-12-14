#!/usr/bin/env python
"""
scripts/make_table_s16.py -- values of Supplementary Table S16: features with the largest SHAP attribution.

Fits nothing. Reads the SHAP summary of the main random-forest run,
results/main/perc97/<window>/strict/shap_<config>_RF.csv (written by scripts/run_main_analysis.py: one row
per repeat and Boruta-selected feature, `mean_abs_shap` = mean |SHAP| over the explained test patients,
stored as the per-class array "[v v]"; both entries are equal for a binary forest, the first is used).

Per feature: mean_abs_shap_over_100 = the sum of its per-repeat values divided by the 100 repeats (a repeat
in which Boruta did not select the feature counts as 0), and n_repeats_selected = the number of repeats that
selected it. Writes results/paper/table_s16_shap_top<k>_<config>_<window>.csv with the top k features.
Defaults: mechsig_all at w0_90, top 10.

Mechanism share, for the same configuration in all six windows: the share of the total mean |SHAP| that
falls on mechanism features. Which selected columns are mechanism and which clinical is taken per repeat
from the fixed-selection comparison, results/ablation/perc97/<window>/strict/ablation_columns_<config>.json
(`mech_cols` and `baseline_cols`, written by scripts/run_mechanism_ablation.py for the same selection); the
script checks that they cover exactly the features in the SHAP file. Reported pooled over the 100 repeats
(mechanism |SHAP| summed over repeats / all |SHAP| summed over repeats), with the median and quartiles of the
per-repeat shares beside it. Writes results/paper/table_s16_mechanism_share_<config>.csv.

Usage:
  python scripts/make_table_s16.py
  python scripts/make_table_s16.py --config mechsig_all --window w60_90 --top 10
"""
import argparse
import json
import os
import re

import pandas as pd

import _bootstrap  # noqa: E402,F401  (makes `pasc` importable from a plain clone)
from pasc.config.paths import ABLATION_RESULTS_DIR, MAIN_RESULTS_DIR, PAPER_RESULTS_DIR  # noqa: E402

N_REPEATS = 100
WINDOWS = ["w0_21", "w0_30", "w0_60", "w0_90", "w30_60", "w60_90"]
_NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def first_value(cell) -> float:
    """The first number of a stored value such as "[0.0116 0.0116]" (or a plain number)."""
    found = _NUM.findall(str(cell))
    if not found:
        raise ValueError(f"no number in mean_abs_shap value {cell!r}")
    return float(found[0])


def top_features(shap: pd.DataFrame, top: int) -> pd.DataFrame:
    """Rank features by mean |SHAP| over all repeats (unselected = 0) with their selection counts."""
    if shap.iteration.nunique() != N_REPEATS:
        raise SystemExit(f"expected SHAP values for {N_REPEATS} repeats, found {shap.iteration.nunique()}")
    if shap.duplicated(["iteration", "feature"]).any():
        raise SystemExit("a feature appears twice in one repeat")
    v = shap.mean_abs_shap.map(first_value)
    agg = (v.groupby(shap.feature).agg(mean_abs_shap_over_100=lambda s: s.sum() / N_REPEATS,
                                       n_repeats_selected="size")
           .sort_values("mean_abs_shap_over_100", ascending=False).reset_index())
    agg.insert(0, "rank", range(1, len(agg) + 1))
    return agg.head(top)


def mechanism_share(shap: pd.DataFrame, columns: list) -> dict:
    """Share of mean |SHAP| on mechanism columns, pooled over repeats and per repeat.

    ``columns`` holds one record per repeat with ``iteration``, ``mech_cols`` and ``baseline_cols``.
    """
    by_iter = {r["iteration"]: r for r in columns}
    v = shap.mean_abs_shap.map(first_value)
    mech_total, all_total, per_repeat = 0.0, 0.0, []
    for it, g in v.groupby(shap.iteration):
        r = by_iter.get(it)
        if r is None:
            raise SystemExit(f"repeat {it}: no column record")
        mech, clin = set(r["mech_cols"]), set(r["baseline_cols"])
        feats = set(shap.feature[g.index])
        if mech & clin or feats != mech | clin:
            raise SystemExit(f"repeat {it}: SHAP features are not exactly the mechanism + clinical columns")
        m = float(g[shap.feature[g.index].isin(mech)].sum())
        t = float(g.sum())
        mech_total, all_total = mech_total + m, all_total + t
        per_repeat.append(m / t)
    s = pd.Series(per_repeat)
    if len(s) != N_REPEATS:
        raise SystemExit(f"expected {N_REPEATS} repeats, found {len(s)}")
    return dict(mechanism_share_pct=100 * mech_total / all_total, per_split_median_pct=100 * s.median(),
                per_split_q25_pct=100 * s.quantile(0.25), per_split_q75_pct=100 * s.quantile(0.75), n_splits=len(s))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--config", default="mechsig_all")
    ap.add_argument("--window", default="w0_90")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()

    def shap_path(window):
        path = MAIN_RESULTS_DIR / "perc97" / window / "strict" / f"shap_{args.config}_RF.csv"
        if not path.exists():
            raise SystemExit(f"{path} not found: run `make model` first")
        return path

    table = top_features(pd.read_csv(shap_path(args.window)), args.top)
    table.insert(1, "window", args.window)
    table.insert(1, "config", args.config)
    os.makedirs(PAPER_RESULTS_DIR, exist_ok=True)
    out = PAPER_RESULTS_DIR / f"table_s16_shap_top{args.top}_{args.config}_{args.window}.csv"
    table.to_csv(out, index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print(f"\nwrote {out}\n")

    shares = []
    for window in WINDOWS:
        cpath = ABLATION_RESULTS_DIR / "perc97" / window / "strict" / f"ablation_columns_{args.config}.json"
        if not cpath.exists():
            raise SystemExit(f"{cpath} not found: run `make ablation` first")
        with open(cpath) as f:
            columns = json.load(f)
        shares.append(dict(config=args.config, window=window,
                           **mechanism_share(pd.read_csv(shap_path(window)), columns)))
    shares = pd.DataFrame(shares)
    out = PAPER_RESULTS_DIR / f"table_s16_mechanism_share_{args.config}.csv"
    shares.to_csv(out, index=False)
    print(shares.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
