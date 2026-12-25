#!/usr/bin/env python
"""
scripts/make_table_s16.py -- values of Supplementary Table S16: SHAP attribution of the mechanism model.

Fits nothing. Reads the nested run of the combined feature set (arm B, random forest, full cohort) in
results/nested/perc97/<window>/strict/:

  shap_nested_mechsig_all_RF.csv         one row per split and model column, mean |SHAP| over the test patients
  nested_columns_mechsig_all.json        the mechanism columns of each split's model

Writes to results/paper/:
  table_s16a_shap_top<k>_<window>.csv    the k columns with the largest mean |SHAP| over the 100 splits (a split
                                         whose model lacks the column counts as 0) and the number of splits using them
  table_s16b_mechanism_share.csv         per window: share of the total mean |SHAP| on mechanism columns (pooled over
                                         the splits; median and quartiles of the per-split shares beside it), and the
                                         part of that share on laboratory and blood-count columns

Usage:
  python scripts/make_table_s16.py
  python scripts/make_table_s16.py --window w60_90 --top 20
"""
import argparse
import json
import os

import pandas as pd

import _bootstrap  # noqa: E402,F401  (makes `pasc` importable from a plain clone)
from pasc.analysis.nested import shap_mechanism_share, shap_top_features  # noqa: E402
from pasc.config.paths import NESTED_RESULTS_DIR, PAPER_RESULTS_DIR  # noqa: E402

N_SPLITS = 100
CONFIG = "mechsig_all"
WINDOWS = ["w0_21", "w0_30", "w0_60", "w0_90", "w30_60", "w60_90"]
LABORATORY = ("f_lab_", "f_cbc_")


def load(window: str):
    """(SHAP rows, {split: mechanism columns}) of one window; every planned split must be there once."""
    d = NESTED_RESULTS_DIR / "perc97" / window / "strict"
    shap_path, col_path = d / f"shap_nested_{CONFIG}_RF.csv", d / f"nested_columns_{CONFIG}.json"
    for path in (shap_path, col_path):
        if not path.exists():
            raise SystemExit(f"{path} not found: run the nested analysis first (hpc/submit_nested.sh all)")
    shap = pd.read_csv(shap_path)
    with open(col_path) as f:
        mech = {int(r["iteration"]): r["mech_selected"] for r in json.load(f)}
    if shap.duplicated(["iteration", "feature"]).any():
        raise SystemExit(f"{window}: a column appears twice in one split")
    if shap.iteration.nunique() != N_SPLITS or not set(shap.iteration) <= set(mech):
        raise SystemExit(f"{window}: expected {N_SPLITS} splits with their column records, "
                         f"found {shap.iteration.nunique()}")
    return shap, mech


def laboratory_part(shap: pd.DataFrame, mech: dict) -> float:
    """% of the mechanism attribution on laboratory and blood-count columns, pooled over the splits."""
    is_mech = pd.Series([f in set(mech[int(i)]) for i, f in zip(shap.iteration, shap.feature)], index=shap.index)
    m = shap[is_mech]
    total = m.mean_abs_shap.sum()
    return float("nan") if total == 0 else 100 * m[m.feature.str.startswith(LABORATORY)].mean_abs_shap.sum() / total


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--window", default="w0_90")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()
    data = {w: load(w) for w in WINDOWS}
    os.makedirs(PAPER_RESULTS_DIR, exist_ok=True)

    shap, mech = data[args.window]
    top = shap_top_features(shap, {c for cols in mech.values() for c in cols}, n_splits=N_SPLITS, top=args.top)
    out = PAPER_RESULTS_DIR / f"table_s16a_shap_top{args.top}_{args.window}.csv"
    top.to_csv(out, index=False)
    print(top.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"wrote {out}\n")

    share = pd.DataFrame([dict(window=w, **shap_mechanism_share(s, m), laboratory_part_pct=laboratory_part(s, m))
                          for w, (s, m) in data.items()])
    out = PAPER_RESULTS_DIR / "table_s16b_mechanism_share.csv"
    share.to_csv(out, index=False)
    print(share.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
