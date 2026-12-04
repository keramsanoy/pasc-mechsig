#!/usr/bin/env python
"""Three-arm decomposition tables for the paper, Random Forest and LightGBM side by side.

Fits nothing. Reads the existing per-split decompositions and writes ONLY to
results/ablation/perc97/decomposition/ (nothing in results/main/, the rest of results/ablation/ or
results/ablation_lgbm/ is written).

Arms, same patients in every split (seed 42 + 1000*i):
  own        clinical model, its own Boruta selection   RF: results/main  baseline_ext*
                                                        LGBM: results/ablation_lgbm baseline_ext*
  comparator clinical columns of the mechsig selection  arm "base" of the ablation
  augmented  every column of the mechsig selection      arm "full" of the ablation
               (RF: reproduces the main mechsig run exactly, checked by run_mechanism_ablation.py)
  total = augmented - own = mechanism (augmented - comparator) + feature_choice (comparator - own)

Inputs
  RF    results/ablation/perc97/ablation_decomposition.csv, ablation_all_rows.csv (scripts/ablation_tests.py),
        results/main/perc97/<window>/strict/iterations_baseline_ext*.csv
  LGBM  results/ablation_lgbm/perc97/ablation_decomposition.csv, ablation_all_rows.csv
        (scripts/ablation_tests.py --estimator lgbm)

Patient check for the RF own-selection model: the main run saved no patient ids. Its split is
train_test_split(test_size=0.2, random_state=seed, stratify=y) on the cached cohort, which depends only
on the labels and the seed, so the test ids are recomputed from person_id + label of
cohort_parquets/enhanced_<window>_strict_all_patients.parquet and their hash compared with the RF
ablation's test hash; the main run's seed (42 + 1000*i) and candidate-column count are checked too.
The LightGBM own-selection rows carry the hash of the rows they were fitted on.

Outputs (results/ablation/perc97/decomposition/)
  rf_decomposition_per_split.csv, lgbm_decomposition_per_split.csv
  rf_decomposition_summary.csv            one row per window x variant (wide)
  decomposition_summary_rf_lgbm_long.csv  RF and LightGBM stacked, one row per estimator x variant x
                                          window x metric x quantity, plain variant first
  baseline_patient_check.csv              RF own-selection model on the ablation's test patients
  manifests/manifest_decomposition.json
"""
import argparse
import importlib.metadata
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow.parquet as pyarrow_pq
from sklearn.model_selection import train_test_split

import _bootstrap  # noqa: E402,F401
from pasc.config.paths import (  # noqa: E402
    REPO_ROOT, COHORT_DIR, MAIN_RESULTS_DIR, ABLATION_RESULTS_DIR, ABLATION_LGBM_RESULTS_DIR,
)
from pasc.features.enhanced import build_enhanced_model_configs  # noqa: E402
from pasc.analysis.ablation import (  # noqa: E402
    ABLATION_REFERENCE, LGBM_VARIANTS, ids_hash, summarize_three_arm, three_arm_table, three_arm_wide,
)

WINDOWS = ["w0_21", "w0_30", "w0_60", "w0_90", "w30_60", "w60_90"]
BASELINES = [ABLATION_REFERENCE[m] for m in LGBM_VARIANTS]
CALENDAR_DROP_COLS = ["f_ext_index_year_month"]   # as scripts/run_main_analysis.py, PASC_DROP_INDEX_CALENDAR=1
VARIANT_ORDER = {"plain": 0, "no_td": 1, "no_eng": 2}
WINDOW_ORDER = {w: k for k, w in enumerate(WINDOWS)}


def rel(p):
    return os.path.relpath(p, REPO_ROOT)


def rf_own_rows(main_dir, rf_rows, cohort_dir):
    """RF own-selection rows from the main run, with test hashes recomputed from labels + seed."""
    own, checks = [], []
    full = rf_rows[(rf_rows.arm == "full") & rf_rows.config.isin(LGBM_VARIANTS)]
    for w in WINDOWS:
        pq = os.path.join(cohort_dir, f"enhanced_{w}_strict_all_patients.parquet")
        df = pd.read_parquet(pq, columns=["person_id", "label"])
        ids, y = df.person_id.to_numpy(), df.label.to_numpy(dtype=int)
        schema = set(pyarrow_pq.ParquetFile(pq).schema_arrow.names) - set(CALENDAR_DROP_COLS)
        with open(os.path.join(cohort_dir, f"enhanced_{w}_strict_families.json")) as fh:
            configs = build_enhanced_model_configs(json.load(fh))
        for b in BASELINES:
            n_cand = len([c for c in configs[b] if c in schema])
            it = pd.read_csv(os.path.join(main_dir, w, "strict", f"iterations_{b}.csv"))
            it = it[it.model == "RF"] if "model" in it.columns else it
            mech = next(m for m in LGBM_VARIANTS if ABLATION_REFERENCE[m] == b)
            ref = full[(full.config == mech) & (full.feature_window == w)].set_index("iteration")
            for r in it.itertuples():
                i, seed = int(r.iteration), int(r.seed)
                _, test_idx = train_test_split(np.arange(len(y)), test_size=0.2, random_state=seed, stratify=y)
                h = ids_hash(ids[test_idx])
                ok_seed = seed == 42 + 1000 * i
                ok_cand = int(r.n_features_initial) == n_cand
                ok_hash = i in ref.index and h == ref.loc[i, "test_hash"]
                ok_seed_ref = i in ref.index and int(ref.loc[i, "seed"]) == seed
                checks.append(dict(config=b, feature_window=w, iteration=i, seed=seed,
                                   seed_formula_ok=ok_seed, candidate_columns_ok=ok_cand,
                                   test_hash_matches_ablation=ok_hash, seed_matches_ablation=ok_seed_ref,
                                   n_test=len(test_idx), n_test_pos=int(y[test_idx].sum()),
                                   ok=ok_seed and ok_cand and ok_hash and ok_seed_ref,
                                   method="test ids recomputed from person_id + label + seed "
                                          "(main run stores no ids)"))
                own.append(dict(config=b, feature_window=w, iteration=i, seed=seed, auroc=r.auroc,
                                auprc=r.auprc, n_clinical_own=int(r.n_features_boruta), test_hash=h))
    checks = pd.DataFrame(checks)
    if not checks.ok.all():
        raise AssertionError(f"{int((~checks.ok).sum())} RF own-selection splits fail the patient check: "
                             f"{checks[~checks.ok].head(5).to_dict('records')}")
    return pd.DataFrame(own), checks


def lgbm_own_rows(lgbm_rows):
    b = lgbm_rows[lgbm_rows.config.isin(BASELINES) & (lgbm_rows.arm == "full")]
    return b.assign(n_clinical_own=b.n_cols)[["config", "feature_window", "iteration", "seed", "auroc", "auprc",
                                              "n_clinical_own", "test_hash"]]


def ordered(df, window_col):
    return (df.assign(_v=df.variant.map(VARIANT_ORDER), _w=df[window_col].map(WINDOW_ORDER))
            .sort_values([c for c in ("estimator",) if c in df.columns] + ["_v", "_w"], kind="stable")
            .drop(columns=["_v", "_w"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perc", type=int, default=97)
    args = ap.parse_args()
    rf_dir = os.path.join(str(ABLATION_RESULTS_DIR), f"perc{args.perc}")
    lg_dir = os.path.join(str(ABLATION_LGBM_RESULTS_DIR), f"perc{args.perc}")
    main_dir = os.path.join(str(MAIN_RESULTS_DIR), f"perc{args.perc}")
    out_dir = os.path.join(rf_dir, "decomposition")
    os.makedirs(os.path.join(out_dir, "manifests"), exist_ok=True)

    inputs = dict(rf_decomposition=os.path.join(rf_dir, "ablation_decomposition.csv"),
                  rf_rows=os.path.join(rf_dir, "ablation_all_rows.csv"),
                  lgbm_decomposition=os.path.join(lg_dir, "ablation_decomposition.csv"),
                  lgbm_rows=os.path.join(lg_dir, "ablation_all_rows.csv"))
    for p in inputs.values():
        if not os.path.exists(p):
            raise SystemExit(f"missing input {p}: run scripts/ablation_tests.py (and --estimator lgbm) first")
    rf_dec, rf_rows = pd.read_csv(inputs["rf_decomposition"]), pd.read_csv(inputs["rf_rows"])
    lg_dec, lg_rows = pd.read_csv(inputs["lgbm_decomposition"]), pd.read_csv(inputs["lgbm_rows"])

    rf_own, checks = rf_own_rows(main_dir, rf_rows, str(COHORT_DIR))
    checks.to_csv(os.path.join(out_dir, "baseline_patient_check.csv"), index=False)
    print(f"RF own-selection splits on the ablation's test patients: {int(checks.ok.sum())}/{len(checks)}")

    rf = three_arm_table(rf_dec, rf_rows, rf_own, "RF")
    lg = three_arm_table(lg_dec, lg_rows, lgbm_own_rows(lg_rows), "LightGBM")
    for name, t in (("RF", rf), ("LightGBM", lg)):
        n = t.groupby(["variant", "feature_window"]).size()
        if len(n) != 18 or (n != 100).any():
            raise AssertionError(f"{name}: expected 6 windows x 3 variants x 100 splits, got {n.to_dict()}")
        print(f"{name}: {len(t)} splits, identity and patient checks passed")
    ordered(rf, "feature_window").to_csv(os.path.join(out_dir, "rf_decomposition_per_split.csv"), index=False)
    ordered(lg, "feature_window").to_csv(os.path.join(out_dir, "lgbm_decomposition_per_split.csv"), index=False)

    summ = summarize_three_arm(pd.concat([rf, lg], ignore_index=True))
    summ = ordered(summ, "window")
    summ.to_csv(os.path.join(out_dir, "decomposition_summary_rf_lgbm_long.csv"), index=False)
    wide = ordered(three_arm_wide(summ[summ.estimator == "RF"]), "window")
    wide.to_csv(os.path.join(out_dir, "rf_decomposition_summary.csv"), index=False)

    pd.set_option("display.width", 250)
    show = summ[summ.metric == "AUPRC"].pivot_table(
        index=["estimator", "variant", "window"], columns="quantity", values="median", sort=False)
    print("\nMEDIAN AUPRC DIFFERENCES (total = mechanism + feature_choice per split)")
    print(show[["total", "mechanism", "feature_choice"]].round(4).to_string())

    versions = {d: importlib.metadata.version(d) for d in ("scikit-learn", "lightgbm", "numpy", "pandas", "scipy")}
    manifest = dict(timestamp=datetime.now().isoformat(timespec="seconds"), script=os.path.basename(__file__),
                    fitted=False, inputs={k: rel(v) for k, v in inputs.items()},
                    rf_own_selection_source=rel(os.path.join(main_dir, "<window>", "strict",
                                                             "iterations_baseline_ext*.csv")),
                    patient_check=checks.method.iloc[0], identity_tolerance=1e-12,
                    bh="within estimator x variant x metric x quantity, over 6 windows, alpha 0.05",
                    python=sys.version.split()[0], versions=versions,
                    outputs=sorted(rel(os.path.join(out_dir, f)) for f in os.listdir(out_dir) if f.endswith(".csv")))
    with open(os.path.join(out_dir, "manifests", "manifest_decomposition.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"\nSaved to: {rel(out_dir)}")


if __name__ == "__main__":
    main()
