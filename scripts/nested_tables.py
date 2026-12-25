#!/usr/bin/env python
"""
scripts/nested_tables.py -- tables of the strictly nested incremental analysis (fits nothing).

Reads the per-split rows of scripts/run_nested.py from results/nested/perc97 (random forest) and
results/nested_lgbm/perc97 (LightGBM), full cohort and index-period strata, re-verifies from the saved files
that every arm B / C row shares patients with its arm A row and carries arm A's clinical columns, and that every
LightGBM row uses the random forest row's patients and column count. It writes to results/nested/perc97:

  nested_all_rows.csv                 every row, both estimators, all strata
  nested_pair_check.csv               one row per (estimator, stratum, window, configuration, arm, split)
  armA_reproduction.csv               arm A refit against the saved extended baseline, per estimator / window /
                                      reference: splits reproduced, max |difference|, medians (refit and saved)
  nested_vs_baseline_rf_lgbm.csv      B - A per split: set, config, window, measure, estimator, n_pairs, median,
                                      q25, q75, pct_positive, p_bh (the columns of mech_vs_matched_rf_lgbm.csv).
                                      Wilcoxon signed-rank, BH within estimator x configuration x measure over the
                                      six windows, as in the fixed-selection comparison. Full cohort.
  nested_vs_baseline_detail.csv       the same with Wilcoxon p, share positive, medians of both arms, BH group size,
                                      every stratum and comparison (B-A, C-A, C-B)
  nested_absolute_medians.csv         median and IQR of AUROC / AUPRC per estimator, window and arm (the columns
                                      of paper1_absolute_medians.csv). model = baseline_ext* (arm A),
                                      nested_<config> (arm B), all_candidates_<config> (arm C). Full cohort.
  nested_period_rf_lgbm.csv           stratum + the B - A columns above, early and late index periods
  nested_period_absolute_medians.csv  stratum + the absolute-median columns, early and late
  nested_allcand_rf_lgbm.csv          comparison (C-A, C-B) + the B - A columns, full cohort (optional arm C)
  nested_mech_counts_per_split.csv    per split: arm A columns, mechanism candidates, after the prevalence filter,
                                      accepted by the nested Boruta pass, arm A columns Boruta would have rejected
  nested_mech_features_ge50.csv       per window: mechanism columns accepted in >= 50 % of the splits
  nested_shap_mechanism_share.csv     arm B random forest, mechsig_all: share of total mean |SHAP| on mechanism
                                      columns per window (pooled over splits; per-split median and quartiles)
  nested_shap_top10.csv               the ten columns with the largest mean |SHAP| per window (unused = 0)
  nested_checks.csv                   per estimator, stratum and window: splits with every leakage check true,
                                      window bounds and the temporal-composite gate from the run manifests
and the LightGBM subsets nested_vs_baseline_lgbm.csv / nested_absolute_medians_lgbm.csv to
results/nested_lgbm/perc97 (and the random-forest subsets *_rf.csv next to the combined files).

Usage:
  python scripts/nested_tables.py
  python scripts/nested_tables.py --require-complete      # fail unless every planned split is on disk
  python scripts/nested_tables.py --smoke                 # the PASC_NESTED_MAX_ITERS trees (<root>/_smoke)
  python scripts/nested_tables.py --subtypes [--smoke] [--require-complete]

--subtypes: the symptom-group runs (run_nested.py --cohort subtypes; Supplementary Table S17) under
results/nested_subtypes/perc97/<group>/, written to results/nested_subtypes/ (no p-values):
  nested_subtypes_per_split.csv       group, config, split, auroc_A/B, auprc_A/B, d_auroc, d_auprc (B - A),
                                      n_mech_selected, n_clin_rejected_in_run2
  nested_subtypes_summary.csv         per group and configuration: arm A and B medians, B - A median, q25, q75,
                                      % of splits with B > A, splits without an accepted mechanism column
  armA_subtype_reproduction.csv       arm A refit against the subtype run's extended baseline, per group
  nested_subtypes_checks.csv          per group and configuration: leakage and nesting checks re-verified from
                                      the saved rows and selections, window and case checks from the manifests
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

import _bootstrap  # noqa: E402,F401
from pasc.config.paths import (  # noqa: E402
    MAIN_RESULTS_DIR, ABLATION_LGBM_RESULTS_DIR, NESTED_RESULTS_DIR, NESTED_LGBM_RESULTS_DIR, REPO_ROOT,
    NESTED_SUBTYPE_RESULTS_DIR, SYMPTOM_GROUP_RESULTS_DIR,
)
from pasc.analysis.nested import (  # noqa: E402
    ABSOLUTE_COLUMNS, ARM_FILE, CHECK_COLUMNS, LONG_COLUMNS, absolute_medians, long_table,
    mechanism_counts_per_split, paired_vs_reference, planned_runs, selection_frequency, shap_mechanism_share,
    shap_top_features, verify_nested_pairs, SUBTYPE_CONFIGS, SUBTYPE_GROUPS, subtype_per_split, subtype_summary,
)
from pasc.analysis.period import window_sort_key  # noqa: E402

PERC = 97
N_SPLITS = 100
WINDOWS = ["w0_21", "w0_30", "w0_60", "w0_90", "w30_60", "w60_90"]
EXPECTED_W0_90 = {("RF", "AUROC"): 0.825, ("RF", "AUPRC"): 0.120, ("LGBM", "AUROC"): 0.829, ("LGBM", "AUPRC"): 0.130}
ROOTS = {"RF": NESTED_RESULTS_DIR / f"perc{PERC}", "LGBM": NESTED_LGBM_RESULTS_DIR / f"perc{PERC}"}
PREFIX = {v: k for k, v in ARM_FILE.items()}   # armA -> A, nested -> B, allcand -> C


def rel(p):
    return os.path.relpath(str(p), str(REPO_ROOT))


def stratum_dirs(root):
    """(stratum, window, dir) for every per-window output directory under ``root``."""
    out = []
    for w in WINDOWS:
        d = root / w / "strict"
        if d.is_dir():
            out.append(("all", w, d))
        for s in ("early", "late"):
            d = root / "period_split" / s / w / "strict"
            if d.is_dir():
                out.append((s, w, d))
    return out


def load(root):
    """Rows, nested_columns records and source files of one estimator."""
    rows, recs, source = [], [], {}
    for stratum, window, d in stratum_dirs(root):
        for path in sorted(glob.glob(str(d / "*.csv"))):
            base = os.path.basename(path)
            prefix = base.split("_", 1)[0]
            if prefix not in PREFIX:
                continue
            r = pd.read_csv(path)
            if r.empty:
                continue
            rows.append(r)
            for (m, cfg, arm), _ in r.groupby(["model", "config", "arm"]):
                source[(m, stratum, window, cfg, arm)] = rel(path)
        for path in sorted(glob.glob(str(d / f"{ARM_FILE['B']}_columns_*.json"))):
            cfg = os.path.basename(path)[len(ARM_FILE["B"]) + len("_columns_"):-len(".json")]
            with open(path) as fh:
                for rec in json.load(fh):
                    recs.append(dict(rec, stratum=stratum, config=cfg, feature_window=window))
    rows = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return rows, pd.DataFrame(recs), source


def as_flag(s: pd.Series) -> pd.Series:
    """A check column read back from CSV as True / False / NaN (bool, 1.0 / 0.0 after concatenation, or text)."""
    def one(v):
        if isinstance(v, str):
            return {"true": True, "1": True, "1.0": True, "false": False, "0": False, "0.0": False}.get(
                v.strip().lower(), np.nan)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        return bool(v)
    return s.map(one)


def reproduction(rows):
    """Arm A against the saved extended baseline (full cohort), with the saved medians beside the refit ones."""
    a = rows[(rows.arm == "A") & (rows.stratum == "all")]
    out = []
    for (est, win, ref), g in a.groupby(["model", "feature_window", "config"], sort=False):
        if est == "RF":
            saved = pd.read_csv(MAIN_RESULTS_DIR / f"perc{PERC}" / win / "strict" / f"iterations_{ref}.csv")
            saved = saved[saved.model == "RF"] if "model" in saved else saved
        else:
            p = ABLATION_LGBM_RESULTS_DIR / f"perc{PERC}" / win / "strict" / f"ablation_{ref}.csv"
            saved = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["arm", "iteration", "auroc", "auprc"])
            saved = saved[saved.arm == "full"]
        rep = as_flag(g.reproduces_saved) == True  # noqa: E712
        same = saved[saved.iteration.isin(g.iteration)]          # saved medians over the same splits
        out.append(dict(estimator=est, window=win, reference=ref, n_splits=len(g), n_reproduced=int(rep.sum()),
                        max_abs_diff_auroc=g.abs_diff_saved_auroc.max(), max_abs_diff_auprc=g.abs_diff_saved_auprc.max(),
                        median_auroc_refit=g.auroc.median(), median_auroc_saved=same.auroc.median(),
                        median_auprc_refit=g.auprc.median(), median_auprc_saved=same.auprc.median(),
                        n_saved_same_splits=len(same)))
    out = pd.DataFrame(out)
    if len(out):
        out = out.sort_values(["reference", "estimator", "window"],
                              key=lambda s: s.map(window_sort_key) if s.name == "window" else s).reset_index(drop=True)
    return out


def leakage_checks(rows):
    cols = [c for c in CHECK_COLUMNS if c in rows.columns]
    rows = rows.copy()
    ok = np.ones(len(rows), dtype=bool)
    for c in cols:
        f = as_flag(rows[c])
        ok &= (f.isna() | (f == True)).to_numpy()  # noqa: E712  (NaN = check not applicable to that arm)
    rows["_ok"] = ok
    out = (rows.groupby(["model", "stratum", "feature_window"])
           .agg(n_rows=("_ok", "size"), n_rows_all_checks_true=("_ok", "sum")).reset_index())
    manifests = []
    for est, root in ROOTS.items():
        for path in glob.glob(str(root / "manifests" / "*.json")):
            with open(path) as fh:
                m = json.load(fh)
            for w, c in (m.get("window_checks") or {}).items():
                manifests.append(dict(feature_window=w, **{k: c[k] for k in ("start_day", "end_day", "ends_by_day_90",
                                                                          "td_gate_checked", "td_composites_nonzero")}))
    if manifests:
        wc = (pd.DataFrame(manifests).sort_values("td_gate_checked", ascending=False)
              .drop_duplicates("feature_window"))
        out = out.merge(wc, on="feature_window", how="left")
    return out


def _read_json(path):
    with open(path) as fh:
        return json.load(fh)


def subtype_tables(smoke=False, require_complete=False):
    """The four symptom-group tables (see the module docstring). Fits nothing; raises on any failed check."""
    base = NESTED_SUBTYPE_RESULTS_DIR / f"perc{PERC}" / ("_smoke" if smoke else "")
    out_dir = NESTED_SUBTYPE_RESULTS_DIR / ("_smoke" if smoke else "")
    window = "w0_90"
    rows, check_rows, repro_rows = [], [], []
    for g in SUBTYPE_GROUPS:
        d = base / g / window / "strict"
        pa = d / f"{ARM_FILE['A']}_baseline_ext.csv"
        if not pa.exists():
            print(f"  {g}: no arm A rows yet ({rel(pa)})")
            continue
        a = pd.read_csv(pa).assign(group=g)
        sel_a = {int(r["iteration"]): list(r["selected"])
                 for r in _read_json(d / f"{ARM_FILE['A']}_columns_baseline_ext.json")}
        rows.append(a)
        a_by_it = a.set_index("iteration")

        # arm A against the subtype run's extended baseline (medians over the same splits)
        saved = pd.read_csv(SYMPTOM_GROUP_RESULTS_DIR / f"perc{PERC}" / window / "baseline_ext" / f"iterations_{g}.csv")
        saved = saved[saved["model"] == "RF"] if "model" in saved else saved
        same = saved[saved.iteration.isin(a.iteration)]
        rep = as_flag(a.reproduces_saved) == True  # noqa: E712
        repro_rows.append(dict(group=g, n_cases=int(saved.n_positive.iloc[0]), n_splits=len(a),
                               n_reproduced=int(rep.sum()), max_abs_diff_auroc=a.abs_diff_saved_auroc.max(),
                               max_abs_diff_auprc=a.abs_diff_saved_auprc.max(),
                               median_auroc_refit=a.auroc.median(), median_auroc_saved=same.auroc.median(),
                               median_auprc_refit=a.auprc.median(), median_auprc_saved=same.auprc.median()))

        # window and case checks recorded by the runs (the same in every manifest of the group)
        wc = {}
        for mp in sorted(glob.glob(str(base / g / "manifests" / "*.json"))):
            wc = (_read_json(mp).get("window_checks") or {}).get(window, wc)

        for cfg in ("baseline_ext",) + SUBTYPE_CONFIGS:
            arm = "A" if cfg == "baseline_ext" else "B"
            pr = pa if arm == "A" else d / f"{ARM_FILE['B']}_{cfg}.csv"
            if not pr.exists():
                print(f"  {g}/{cfg}: no rows yet")
                continue
            r = a if arm == "A" else pd.read_csv(pr).assign(group=g)
            if arm == "B":
                rows.append(r)
            ok = np.ones(len(r), dtype=bool)
            for c in CHECK_COLUMNS:
                if c in r:
                    f = as_flag(r[c])
                    ok &= (f.isna() | (f == True)).to_numpy()  # noqa: E712  (NaN = not applicable to the arm)
            chk = dict(group=g, config=cfg, arm=arm, n_splits=int(r.iteration.nunique()),
                       n_splits_all_leakage_checks_true=int(ok.sum()))
            if arm == "B":
                recs = {int(x["iteration"]): x for x in _read_json(d / f"{ARM_FILE['B']}_columns_{cfg}.json")}
                same_patients = keeps_clinical = counts_match = 0
                for x in r.to_dict("records"):
                    i = int(x["iteration"])
                    ra, rec = a_by_it.loc[i], recs[i]
                    same_patients += bool(ra["test_hash"] == x["test_hash"]
                                          and ra["train_bal_hash"] == x["train_bal_hash"])
                    keeps_clinical += list(rec["clinical_cols"]) == sel_a[i]
                    counts_match += bool(int(x["n_clinical_cols"]) == len(sel_a[i])
                                         and int(x["n_mech_cols"]) == len(rec["mech_selected"]))
                chk.update(n_splits_same_patients_as_armA=same_patients,
                           n_splits_armB_contains_every_armA_feature=keeps_clinical,
                           n_splits_column_counts_match_selections=counts_match,
                           n_splits_zero_mech=int((r.n_mech_cols == 0).sum()))
                if not (same_patients == keeps_clinical == counts_match == len(r)):
                    raise AssertionError(f"{g}/{cfg}: nesting or patient check failed: {chk}")
            else:
                chk.update(n_splits_reproducing_subtype_run=int(rep.sum()))
            chk.update({k: wc.get(k) for k in ("end_day", "ends_by_day_90", "td_composites_nonzero",
                                               "min_days_to_first_pasc_code", "n_cases_group",
                                               "candidates_match_saved_run")})
            if not ok.all():
                raise AssertionError(f"{g}/{cfg}: {int((~ok).sum())} splits fail a leakage check")
            check_rows.append(chk)
    if not rows:
        raise SystemExit(f"no symptom-group rows under {rel(base)}: run run_nested.py --cohort subtypes first")
    rows = pd.concat(rows, ignore_index=True)
    checks = pd.DataFrame(check_rows)
    n_expected = int(rows.iteration.max()) if smoke else N_SPLITS
    print("Splits on disk per group and configuration:")
    print(checks.pivot(index="group", columns="config", values="n_splits").to_string())
    if require_complete and (len(checks) != len(SUBTYPE_GROUPS) * (1 + len(SUBTYPE_CONFIGS))
                             or (checks.n_splits != n_expected).any()):
        raise SystemExit("incomplete: not every group and configuration has every split")

    per_split = subtype_per_split(rows)
    summary = subtype_summary(per_split)
    repro = pd.DataFrame(repro_rows)
    os.makedirs(out_dir, exist_ok=True)
    for name, df in (("nested_subtypes_per_split.csv", per_split), ("nested_subtypes_summary.csv", summary),
                     ("armA_subtype_reproduction.csv", repro), ("nested_subtypes_checks.csv", checks)):
        df.to_csv(out_dir / name, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("\nArm A against the subtype run's extended baseline")
        print(repro.round(4).to_string(index=False))
        print("\nB - A per group and configuration (no p-values)")
        print(summary.round(4).to_string(index=False))
        print("\nChecks")
        print(checks.to_string(index=False))
    print(f"\nSaved to: {rel(out_dir)}")


def main():
    ap = argparse.ArgumentParser(description="Tables of the nested incremental analysis (fits nothing)")
    ap.add_argument("--require-complete", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="read and write the _smoke/ trees of run_nested.py")
    ap.add_argument("--subtypes", action="store_true", help="the symptom-group runs (Supplementary Table S17)")
    args = ap.parse_args()
    if args.subtypes:
        return subtype_tables(smoke=args.smoke, require_complete=args.require_complete)
    if args.smoke:
        for est in ROOTS:
            ROOTS[est] = ROOTS[est] / "_smoke"

    loaded = {est: load(root) for est, root in ROOTS.items()}
    rows = pd.concat([v[0] for v in loaded.values() if len(v[0])], ignore_index=True)
    if rows.empty:
        raise SystemExit("no nested rows on disk: run scripts/run_nested.py first")
    recs = loaded["RF"][1]
    source = {k: v for est in loaded for k, v in loaded[est][2].items()}
    out_dir = ROOTS["RF"]
    os.makedirs(out_dir, exist_ok=True)
    rows.to_csv(out_dir / "nested_all_rows.csv", index=False)

    comp = (rows.groupby(["model", "stratum", "config", "arm", "feature_window"]).iteration.nunique()
            .unstack("feature_window").reindex(columns=WINDOWS))
    if not args.smoke:                     # a planned run without any row on disk counts as 0 splits
        planned = pd.MultiIndex.from_tuples(planned_runs(), names=comp.index.names)
        comp = comp.reindex(planned.union(comp.index))
    print("Splits on disk per estimator, stratum, configuration, arm and window:")
    print(comp.fillna(0).astype(int).to_string())
    if args.require_complete and (comp.fillna(0) != N_SPLITS).any().any():
        raise SystemExit("incomplete: not every (estimator, stratum, configuration, arm, window) has 100 splits")

    # pair checks from the saved tables
    pc = verify_nested_pairs(rows)
    rf = rows[rows.model == "RF"].set_index(["stratum", "feature_window", "config", "arm", "iteration"])
    lg = rows[rows.model == "LGBM"]
    xc = []
    for r in lg.to_dict("records"):
        k = (r["stratum"], r["feature_window"], r["config"], r["arm"], int(r["iteration"]))
        if k not in rf.index:
            xc.append(dict(ok=False, reason="no random forest row", **dict(zip(rf.index.names, k))))
            continue
        q = rf.loc[k]
        ok = (q.test_hash == r["test_hash"] and q.train_bal_hash == r["train_bal_hash"]
              and int(q.n_cols) == int(r["n_cols"]))
        xc.append(dict(ok=ok, reason="" if ok else "patients or columns differ", **dict(zip(rf.index.names, k))))
    xc = pd.DataFrame(xc)
    if len(xc) and not xc.ok.all():
        raise SystemExit(f"{int((~xc.ok).sum())} LightGBM rows differ from their random forest rows")
    pc.to_csv(out_dir / "nested_pair_check.csv", index=False)
    print(f"\nPairs verified (arm B/C on arm A's patients and clinical columns): {int(pc.ok.sum())}/{len(pc)}; "
          f"LightGBM rows matching the random forest rows: {int(xc.ok.sum()) if len(xc) else 0}/{len(xc)}")

    # arm A reproduction
    repro = reproduction(rows)
    repro.to_csv(out_dir / "armA_reproduction.csv", index=False)
    print("\nARM A REFIT vs SAVED EXTENDED BASELINE (full cohort)")
    print(repro.round(4).to_string(index=False))
    for (est, metric), want in EXPECTED_W0_90.items():
        g = repro[(repro.estimator == est) & (repro.window == "w0_90") & (repro.reference == "baseline_ext")]
        if len(g):
            got = float(g[f"median_{metric.lower()}_refit"].iloc[0])
            n = int(g.n_splits.iloc[0])
            print(f"  w0_90 {est} {metric}: refit median over {n} splits {got:.4f} (rounded {got:.3f}; published "
                  f"{want:.3f} over {N_SPLITS}) {'OK' if round(got, 3) == want else 'MISMATCH'}")

    # paired differences
    detail = pd.concat([paired_vs_reference(rows, arm="B", against="A"),
                        paired_vs_reference(rows, arm="C", against="A"),
                        paired_vs_reference(rows, arm="C", against="B")], ignore_index=True)
    detail.to_csv(out_dir / "nested_vs_baseline_detail.csv", index=False)
    ba = detail[detail.comparison == "B-A"]
    main_long = long_table(ba[ba.stratum == "all"]) if (ba.stratum == "all").any() else pd.DataFrame(columns=LONG_COLUMNS)
    main_long.to_csv(out_dir / "nested_vs_baseline_rf_lgbm.csv", index=False)
    for est, fname in (("RF", out_dir / "nested_vs_baseline_rf.csv"),
                       ("LGBM", ROOTS["LGBM"] / "nested_vs_baseline_lgbm.csv")):
        os.makedirs(os.path.dirname(fname), exist_ok=True)
        main_long[main_long.estimator == est].to_csv(fname, index=False)
    per = ba[ba.stratum != "all"]
    period = pd.concat([long_table(g).assign(stratum=s) for s, g in per.groupby("stratum")], ignore_index=True) \
        if len(per) else pd.DataFrame(columns=LONG_COLUMNS + ["stratum"])
    period[["stratum"] + LONG_COLUMNS].to_csv(out_dir / "nested_period_rf_lgbm.csv", index=False)
    ca = detail[(detail.comparison != "B-A") & (detail.stratum == "all")]
    allc = pd.concat([long_table(g).assign(comparison=c) for c, g in ca.groupby("comparison")], ignore_index=True) \
        if len(ca) else pd.DataFrame(columns=LONG_COLUMNS + ["comparison"])
    allc[["comparison"] + LONG_COLUMNS].to_csv(out_dir / "nested_allcand_rf_lgbm.csv", index=False)

    # absolute medians
    absm = absolute_medians(rows, source)
    full = absm[absm.stratum == "all"][ABSOLUTE_COLUMNS]
    full.to_csv(out_dir / "nested_absolute_medians.csv", index=False)
    full[full.estimator == "RF"].to_csv(out_dir / "nested_absolute_medians_rf.csv", index=False)
    full[full.estimator == "LGBM"].to_csv(ROOTS["LGBM"] / "nested_absolute_medians_lgbm.csv", index=False)
    absm[absm.stratum != "all"][["stratum"] + ABSOLUTE_COLUMNS].to_csv(
        out_dir / "nested_period_absolute_medians.csv", index=False)

    # selection counts and frequent mechanism columns (random-forest selections; LightGBM uses the same)
    if len(recs):
        mechanism_counts_per_split(recs).to_csv(out_dir / "nested_mech_counts_per_split.csv", index=False)
        freq = selection_frequency(recs)
        freq.to_csv(out_dir / "nested_mech_features_ge50.csv", index=False)

    # SHAP of the nested random forest, mechsig_all, full cohort
    shares, tops = [], []
    for w in WINDOWS:
        sp = ROOTS["RF"] / w / "strict" / "shap_nested_mechsig_all_RF.csv"
        if not sp.exists():
            continue
        shap = pd.read_csv(sp).drop_duplicates(["iteration", "feature"], keep="last")
        r = recs[(recs.stratum == "all") & (recs.config == "mechsig_all") & (recs.feature_window == w)]
        mech_by = {int(x.iteration): list(x.mech_selected) for x in r.itertuples()}
        shap = shap[shap.iteration.isin(mech_by)]
        n = shap.iteration.nunique()
        shares.append(dict(config="mechsig_all", window=w, **shap_mechanism_share(shap, mech_by)))
        allmech = {c for v in mech_by.values() for c in v} | set(shap.loc[as_flag(shap.is_mechanism) == True,  # noqa: E712
                                                                          "feature"])
        tops.append(shap_top_features(shap, allmech, n_splits=n, top=10).assign(window=w, n_splits=n))
    if shares:
        pd.DataFrame(shares).to_csv(out_dir / "nested_shap_mechanism_share.csv", index=False)
        top = pd.concat(tops, ignore_index=True)
        top[["window", "rank", "feature", "is_mechanism", "mean_abs_shap_over_splits", "n_splits_selected",
             "n_splits"]].to_csv(out_dir / "nested_shap_top10.csv", index=False)

    checks = leakage_checks(rows)
    checks.to_csv(out_dir / "nested_checks.csv", index=False)

    pd.set_option("display.width", 240)
    print("\nNESTED - BASELINE (B - A), full cohort")
    print(main_long.round(4).to_string(index=False))
    if len(period):
        print("\nNESTED - BASELINE (B - A), index periods")
        print(period[["stratum"] + LONG_COLUMNS].round(4).to_string(index=False))
    if shares:
        print("\nSHAP mechanism share, nested random forest, mechsig_all")
        print(pd.DataFrame(shares).round(1).to_string(index=False))
    print("\nLeakage and window checks")
    print(checks.to_string(index=False))
    print(f"\nSaved to: {rel(out_dir)} (LightGBM subsets also in {rel(ROOTS['LGBM'])})")


if __name__ == "__main__":
    main()
