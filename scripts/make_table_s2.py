#!/usr/bin/env python
"""
scripts/make_table_s2.py -- values of Supplementary Table S2: patients without a recorded result per window.

Needs the patient-level feature matrices: cohort_parquets/enhanced_<window>_strict_all_patients.parquet,
written by `make extract` (database access). Fits nothing and writes only aggregates.

Rows: the 15 laboratory analytes (measured flag f_lab_<window>_<analyte>_measured), the blood-count features
(a patient without a value has no usable count; the matrices keep missing values) and the antinuclear and
anti-CCP antibody tests (their test indicators). A result that was dropped because its unit is unknown and its
value implausible does not count as recorded. Writes to results/paper/ table_s2_lab_missing.csv with one row
per analyte and window: the number of patients, the number without a result and that number as a percentage of
all patients, plus table_s2_lab_missing_wide.csv (analytes x windows, percentage without a result).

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
# Blood-count feature -> column that has a value for every patient with a usable count
BLOOD_COUNTS = {"lymphocytes": "lymph_min", "monocytes": "mono_max", "eosinophils": "eos_max", "rdw": "rdw_peak",
                "nlr": "nlr_peak", "plr": "plr_peak", "sii": "sii_peak"}
TESTS = {"ana": "f_ind_enh_{w}_immuno_ana_ordered", "anti_ccp": "f_ind_enh_{w}_immuno_anti_ccp_ordered"}


def table_columns(names, window: str) -> dict:
    """Analyte -> column of one window's matrix; refuses a matrix without one of them."""
    pattern = re.compile(rf"^f_lab_{window}_(.+)_measured$")
    cols = {m.group(1): c for c in names if (m := pattern.match(c))}
    if not cols:
        raise SystemExit(f"{window}: no f_lab_{window}_<analyte>_measured columns found")
    cols.update({k: f"f_cbc_{window}_{c}" for k, c in BLOOD_COUNTS.items()})
    cols.update({k: c.format(w=window) for k, c in TESTS.items()})
    missing = [c for c in cols.values() if c not in set(names)]
    if missing:
        raise SystemExit(f"{window}: columns not in the matrix: {missing}")
    return cols


def missing_by_analyte(matrix: pd.DataFrame, columns: dict, window: str) -> pd.DataFrame:
    """Patients without a recorded result, per analyte."""
    out = []
    for analyte, col in columns.items():
        v = matrix[col]
        if analyte in BLOOD_COUNTS:
            n_missing = int(v.isna().sum())
            if n_missing == 0:
                raise SystemExit(f"{window}: {col} has no missing value, so the matrix was imputed before it was saved")
        else:
            if v.isna().any() or not set(v.unique()) <= {0, 1}:
                raise SystemExit(f"{window}: {col} is not a 0/1 flag without missing values")
            n_missing = int((v == 0).sum())
        out.append(dict(analyte=analyte, window=window, n_patients=len(v), n_no_result=n_missing,
                        pct_no_result=100 * n_missing / len(v)))
    return pd.DataFrame(out)


def main():
    tables = []
    for window in WINDOWS:
        path = COHORT_DIR / f"enhanced_{window}_strict_all_patients.parquet"
        if not path.exists():
            raise SystemExit(f"{path} not found: run `make extract` first (needs database access)")
        cols = table_columns(pq.read_schema(path).names, window)
        tables.append(missing_by_analyte(pd.read_parquet(path, columns=list(cols.values())), cols, window))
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
