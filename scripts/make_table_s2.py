#!/usr/bin/env python
"""
scripts/make_table_s2.py -- values of Supplementary Table S2: laboratory results missing per analyte and window.

Needs the patient-level feature matrices: cohort_parquets/enhanced_<window>_strict_all_patients.parquet,
written by `make extract` (database access). Fits nothing and writes only aggregates.

For every window and laboratory analyte the matrix carries a measured flag, f_lab_<window>_<analyte>_measured
(1 = at least one recorded result inside the window). The script reads only these columns and writes
results/paper/table_s2_lab_missing.csv with one row per analyte and window: the number of patients, the
number with no recorded result and that number as a percentage of all patients, plus a wide table
table_s2_lab_missing_wide.csv (analytes x windows, percentage without a result).

Usage:
  python scripts/make_table_s2.py
"""
import os
import re

import pandas as pd
import pyarrow.parquet as pq

import _bootstrap  # noqa: E402,F401  (makes `pasc` importable from a plain clone)
from pasc.config.paths import COHORT_DIR, PAPER_RESULTS_DIR  # noqa: E402

WINDOWS = ["w0_21", "w0_30", "w0_60", "w0_90", "w30_60", "w60_90"]


def missing_by_analyte(flags: pd.DataFrame, window: str) -> pd.DataFrame:
    """Patients without a recorded result, per analyte, from the measured flags of one window."""
    pattern = re.compile(rf"^f_lab_{window}_(.+)_measured$")
    out = []
    for col in flags.columns:
        m = pattern.match(col)
        if not m:
            continue
        v = flags[col]
        if v.isna().any() or not set(v.unique()) <= {0, 1}:
            raise SystemExit(f"{window}: {col} is not a 0/1 flag without missing values")
        n_missing = int((v == 0).sum())
        out.append(dict(analyte=m.group(1), window=window, n_patients=len(v), n_no_result=n_missing,
                        pct_no_result=100 * n_missing / len(v)))
    if not out:
        raise SystemExit(f"{window}: no f_lab_{window}_<analyte>_measured columns found")
    return pd.DataFrame(out)


def main():
    tables = []
    for window in WINDOWS:
        path = COHORT_DIR / f"enhanced_{window}_strict_all_patients.parquet"
        if not path.exists():
            raise SystemExit(f"{path} not found: run `make extract` first (needs database access)")
        cols = [c for c in pq.read_schema(path).names if re.match(rf"^f_lab_{window}_.+_measured$", c)]
        tables.append(missing_by_analyte(pd.read_parquet(path, columns=cols), window))
    long = pd.concat(tables, ignore_index=True)
    if long.n_patients.nunique() != 1:
        raise SystemExit(f"the windows have different patient counts: {sorted(long.n_patients.unique())}")
    analytes = list(dict.fromkeys(long.analyte))
    wide = long.pivot(index="analyte", columns="window", values="pct_no_result").reindex(index=analytes,
                                                                                       columns=WINDOWS)
    os.makedirs(PAPER_RESULTS_DIR, exist_ok=True)
    long.to_csv(PAPER_RESULTS_DIR / "table_s2_lab_missing.csv", index=False)
    wide.to_csv(PAPER_RESULTS_DIR / "table_s2_lab_missing_wide.csv")
    print(f"patients per window: {long.n_patients.iloc[0]:,}\n% without a recorded result:")
    print(wide.to_string(float_format=lambda v: f"{v:.1f}"))
    print(f"\nwrote {PAPER_RESULTS_DIR / 'table_s2_lab_missing.csv'} and table_s2_lab_missing_wide.csv")


if __name__ == "__main__":
    main()
