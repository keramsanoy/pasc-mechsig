#!/usr/bin/env python
"""
scripts/make_fig_s1.py -- values of Supplementary Fig. S1: reproduced against extended baseline.

Fits nothing. Reads the main random-forest run, results/main/perc97/all_iterations.csv (written by
scripts/run_main_analysis.py), and writes results/paper/fig_s1_baselines.csv with one row per
configuration (baseline_antony = reproduced baseline, baseline_ext = extended baseline), window and
metric (AUROC, AUPRC): the median, 25th and 75th percentile of the test scores over the 100 splits.

Usage:
  python scripts/make_fig_s1.py
"""
import os

import pandas as pd

import _bootstrap  # noqa: E402,F401  (makes `pasc` importable from a plain clone)
from pasc.config.paths import MAIN_RESULTS_DIR, PAPER_RESULTS_DIR  # noqa: E402

CONFIGS = {"baseline_antony": "reproduced baseline", "baseline_ext": "extended baseline"}
WINDOWS = ["w0_21", "w0_30", "w0_60", "w0_90", "w30_60", "w60_90"]
N_SPLITS = 100
SOURCE = MAIN_RESULTS_DIR / "perc97" / "all_iterations.csv"


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """Median and quartiles of AUROC and AUPRC per configuration and window (one row per metric)."""
    out = []
    for config, model in CONFIGS.items():
        for window in WINDOWS:
            g = rows[(rows.config == config) & (rows.feature_window == window)]
            if len(g) != N_SPLITS or g.iteration.nunique() != N_SPLITS:
                raise SystemExit(f"{config}/{window}: expected {N_SPLITS} splits, found {len(g)}")
            for metric in ("auroc", "auprc"):
                s = g[metric].astype(float)
                out.append(dict(config=config, model=model, window=window, metric=metric.upper(),
                                median=s.median(), q25=s.quantile(0.25), q75=s.quantile(0.75), n_splits=len(s)))
    return pd.DataFrame(out)


def main():
    rows = pd.read_csv(SOURCE)
    for col, value in (("model", "RF"), ("mode", "strict")):
        if set(rows[col].astype(str)) != {value}:
            raise SystemExit(f"{SOURCE}: column {col} is not only {value!r}")
    df = summarize(rows)
    os.makedirs(PAPER_RESULTS_DIR, exist_ok=True)
    path = PAPER_RESULTS_DIR / "fig_s1_baselines.csv"
    df.to_csv(path, index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
