#!/usr/bin/env python
"""
scripts/lgbm_sets_tables.py -- LightGBM for the individual mechanism sets: regression check and tables.

Fits nothing. Reads the paired LightGBM ablation of mechsig_viral, mechsig_immuno and mechsig_endo written by
hpc/submit_lgbm_sets.sh (scripts/run_mechanism_ablation.py --estimator lgbm --out-dir results/lgbm_robustness_sets)
and writes, under results/lgbm_robustness_sets/:

  all_iterations_lgbm_sets.csv  one row per (config, window, repeat, arm); arm "mech" = every column of the
                                RF Boruta selection (ablation arm "full"), "matched" = its clinical columns
                                only (ablation arm "base")
  summary_vs_matched.csv        mech - matched per (config, window, measure) in the column layout of
                                results/lgbm_robustness/table_B5_lgbm.csv ("arm" there = the variant: viral,
                                immuno, endo), plus both arms' medians. Wilcoxon + BH from
                                pasc.analysis.paired.paired_tests, one BH group per config and measure over the
                                six windows, as in the RF ablation's paired_ablation_wilcoxon_bh.csv
  summary_vs_reselected.csv     against baseline_ext on its own pinned RF selection, fitted with the same
                                LightGBM protocol (results/ablation_lgbm/perc97/<w>/strict/ablation_baseline_ext.csv,
                                no refit): Total = mech - reselected, Mech = mech - matched,
                                Choice = matched - reselected, per repeat; medians and % Total > 0
  rf_vs_lgbm_sets.csv           the same three quantities for the random forest from
                                results/ablation/perc97/ablation_decomposition.csv (original_lift, ablation_lift,
                                reselection), next to the LightGBM ones. The RF Mech medians are checked against
                                results/ablation/perc97/paired_ablation_wilcoxon_bh.csv
  mech_vs_matched_rf_lgbm.csv   figure-ready: mech - matched (median, IQR, % > 0, BH p) for the combined set and
                                the three sets, RF and LightGBM, one row per (set, window, measure, estimator)

--regression-check compares the mechsig_all rerun at w0_90 (results/lgbm_robustness_sets/_regression/) with
results/ablation_lgbm/perc97/w0_90/strict/ablation_mechsig_all.csv per repeat and arm, writes
_regression/regression_check.csv and exits 1 unless every AUROC and AUPRC differs by less than 1e-12.

Usage:
  python scripts/lgbm_sets_tables.py --regression-check
  python scripts/lgbm_sets_tables.py
"""
import argparse
import ast
import json
import os

import pandas as pd

import _bootstrap  # noqa: E402,F401  (makes `pasc` importable from a plain clone)
from pasc.config.paths import ABLATION_LGBM_RESULTS_DIR, ABLATION_RESULTS_DIR, LGBM_SETS_RESULTS_DIR  # noqa: E402
from pasc.analysis.paired import WINDOWS, paired_tests  # noqa: E402
from pasc.analysis.ablation import LGBM_SET_VARIANTS, ablation_groups, ablation_long_to_paired_input  # noqa: E402

N_REPEATS = 100
TOL = 1e-12
METRICS = ("auroc", "auprc")
ARM_NAME = {"full": "mech", "base": "matched"}
B5_COLUMNS = ["arm", "window", "estimator", "measure", "n_pairs", "median", "q25", "q75", "n_positive",
              "p_wilcoxon", "p_bh", "sig_bh_0.05", "bh_group_size"]
# per-pair checks run_mechanism_ablation.py records with every LightGBM row; all must be True
ROW_CHECKS = ["patients_identical", "baseline_cols_identical", "full_matches_saved_selection",
              "forced_in_both_arms", "prevalence_filter_passes", "rf_test_hash_match",
              "rf_train_bal_hash_match", "rf_baseline_cols_match", "rf_mech_cols_match"]


def die(msg):
    print(f"\nABORT: {msg}\n", flush=True)
    raise SystemExit(1)


def read_ablation(root, window, config):
    path = os.path.join(root, window, "strict", f"ablation_{config}.csv")
    if not os.path.exists(path):
        die(f"missing {path}")
    return pd.read_csv(path)


def _true(s):
    return s.astype(str).str.lower().eq("true")


def _order(df, window_col="window"):
    cfg = {c: k for k, c in enumerate(LGBM_SET_VARIANTS)}
    win = {w: k for k, w in enumerate(WINDOWS)}
    keys = [df["config"].map(cfg), df[window_col].map(win)] + ([df["measure"]] if "measure" in df else [])
    return df.assign(_k=list(zip(*keys))).sort_values("_k", kind="stable").drop(columns="_k").reset_index(drop=True)


# ----------------------------------------------------------------------------- regression check
def regression_check(args):
    new = read_ablation(os.path.join(args.out_dir, "_regression"), "w0_90", "mechsig_all")
    ref = read_ablation(args.lgbm_root, "w0_90", "mechsig_all")
    key = ["iteration", "arm"]
    for name, d in (("rerun", new), ("reference", ref)):
        if d.duplicated(key).any():
            die(f"{name}: duplicated (iteration, arm) rows")
        n = d.groupby("arm")["iteration"].nunique().to_dict()
        if n != {"base": N_REPEATS, "full": N_REPEATS}:
            die(f"{name}: expected {N_REPEATS} repeats per arm, found {n}")
    cols = key + ["seed", "auroc", "auprc", "test_hash", "train_bal_hash", "best_params", "best_iteration"]
    m = ref[cols].merge(new[cols], on=key, suffixes=("_ref", "_new"), validate="one_to_one")
    if len(m) != 2 * N_REPEATS:
        die(f"only {len(m)} of {2 * N_REPEATS} (repeat, arm) rows pair up")

    out = m[key].copy()
    for metric in METRICS:
        out[f"{metric}_ref"], out[f"{metric}_new"] = m[f"{metric}_ref"], m[f"{metric}_new"]
        out[f"{metric}_abs_diff"] = (m[f"{metric}_new"] - m[f"{metric}_ref"]).abs()
    out["seed_match"] = m.seed_ref == m.seed_new
    out["patients_match"] = (m.test_hash_ref == m.test_hash_new) & (m.train_bal_hash_ref == m.train_bal_hash_new)
    out["best_params_match"] = m.best_params_ref == m.best_params_new      # recorded, not asserted
    out["best_iteration_match"] = m.best_iteration_ref == m.best_iteration_new
    out["ok"] = ((out.auroc_abs_diff < TOL) & (out.auprc_abs_diff < TOL) & out.seed_match & out.patients_match)
    path = os.path.join(args.out_dir, "_regression", "regression_check.csv")
    out.to_csv(path, index=False)

    print("REGRESSION CHECK: mechsig_all, w0_90, LightGBM rerun vs results/ablation_lgbm")
    for metric in METRICS:
        d = out[f"{metric}_abs_diff"]
        print(f"  {metric.upper()}: max |diff| = {d.max():.3e}, exactly equal in {int((d == 0).sum())}/{len(d)}")
    print(f"  seeds equal {int(out.seed_match.sum())}/{len(out)}, patients equal {int(out.patients_match.sum())}"
          f"/{len(out)}, best params equal {int(out.best_params_match.sum())}/{len(out)}, "
          f"tree counts equal {int(out.best_iteration_match.sum())}/{len(out)}")
    print(f"  -> {path}")
    if not out.ok.all():
        bad = out[~out.ok]
        die(f"REGRESSION CHECK FAILED in {len(bad)} of {len(out)} rows (tolerance {TOL}):\n"
            f"{bad.head(10).to_string(index=False)}")
    print(f"REGRESSION CHECK PASSED: all {len(out)} (repeat, arm) rows within {TOL}")


# ----------------------------------------------------------------------------- inputs
def load_sets(root):
    abl = pd.concat([read_ablation(root, w, c) for c in LGBM_SET_VARIANTS for w in WINDOWS], ignore_index=True)
    if (abl.model != "LGBM").any():
        die("non-LightGBM rows in the individual-set output")
    if abl.duplicated(["config", "feature_window", "iteration", "arm"]).any():
        die("duplicated (config, window, repeat, arm) rows")
    n = abl.groupby(["config", "feature_window", "arm"])["iteration"].nunique()
    if len(n) != len(LGBM_SET_VARIANTS) * len(WINDOWS) * 2 or (n != N_REPEATS).any():
        die(f"incomplete: expected {N_REPEATS} repeats per (config, window, arm), found\n{n[n != N_REPEATS]}")
    failed = [c for c in ROW_CHECKS if not _true(abl[c]).all()]
    if failed:
        die(f"per-pair checks failed in the saved rows: {failed}")
    return abl


def load_reselected(root):
    b = pd.concat([read_ablation(root, w, "baseline_ext") for w in WINDOWS], ignore_index=True)
    if set(b.arm) != {"full"} or set(b.arm_role) != {"clinical_own_selection"} or (b.model != "LGBM").any():
        die("baseline_ext LightGBM rows are not the own-selection baseline")
    n = b.groupby("feature_window")["iteration"].nunique()
    if len(n) != len(WINDOWS) or (n != N_REPEATS).any() or b.duplicated(["feature_window", "iteration"]).any():
        die(f"baseline_ext LightGBM: expected {N_REPEATS} unique repeats in each of {len(WINDOWS)} windows")
    return b


# ----------------------------------------------------------------------------- outputs
def all_iterations(abl):
    out = pd.DataFrame(dict(
        config=abl.config, window=abl.feature_window, repeat=abl.iteration, seed=abl.seed,
        arm=abl.arm.map(ARM_NAME), estimator="LGBM", auroc=abl.auroc, auprc=abl.auprc,
        n_features=abl.n_cols, n_mech_features=abl.n_mech_cols.where(abl.arm == "full", 0),
        best_params=[json.dumps(ast.literal_eval(s), sort_keys=True) for s in abl.best_params],
        best_n_trees=abl.best_iteration,
    ))
    out["_a"] = out.arm.map({"matched": 0, "mech": 1})
    out = _order(out.sort_values(["repeat", "_a"]).drop(columns="_a"))
    return out


def summary_vs_matched(abl):
    pt = paired_tests(ablation_long_to_paired_input(abl), groups=ablation_groups(list(LGBM_SET_VARIANTS)),
                      windows=WINDOWS)
    pt["config"] = pt.config_a.str.split("::").str[0]
    med = abl.groupby(["config", "feature_window", "arm"])[list(METRICS)].median()
    out = pd.DataFrame(dict(
        arm=pt.config.map(LGBM_SET_VARIANTS), window=pt.window, estimator="LGBM", measure=pt.metric,
        n_pairs=pt.n_pairs, median=pt["median"], q25=pt.q1, q75=pt.q3,
        n_positive=(pt.share_positive * pt.n_pairs).round().astype(int), p_wilcoxon=pt.p_wilcoxon,
        p_bh=pt.p_bh, **{"sig_bh_0.05": pt["sig_bh_0.05"]}, bh_group_size=pt.bh_group_size,
        config=pt.config,
    ))
    out["median_matched"] = [med.loc[(c, w, "base"), m.lower()] for c, w, m in zip(out.config, out.window, out.measure)]
    out["median_mech"] = [med.loc[(c, w, "full"), m.lower()] for c, w, m in zip(out.config, out.window, out.measure)]
    out["pct_positive"] = 100.0 * pt.share_positive
    if (out.n_pairs != N_REPEATS).any():
        die("summary_vs_matched: a (config, window) has fewer than 100 pairs")
    return _order(out)[B5_COLUMNS + ["config", "median_matched", "median_mech", "pct_positive"]]


def lgbm_three_arm(abl, resel):
    """Per repeat: Total = mech - reselected, Mech = mech - matched, Choice = matched - reselected."""
    key = ["feature_window", "iteration"]
    keep = key + ["seed", "auroc", "auprc", "test_hash", "train_bal_hash"]
    r = resel[keep].rename(columns={c: f"{c}_resel" for c in keep if c not in key})
    rows = []
    for cfg in LGBM_SET_VARIANTS:
        a = abl[abl.config == cfg]
        m = (a[a.arm == "full"][keep].merge(a[a.arm == "base"][keep], on=key, suffixes=("_mech", "_matched"),
                                            validate="one_to_one")
             .merge(r, on=key, how="inner", validate="one_to_one"))
        if len(m) != len(WINDOWS) * N_REPEATS:
            die(f"{cfg}: {len(m)} mech/matched/reselected triples pair up, expected {len(WINDOWS) * N_REPEATS}")
        if not ((m.seed_mech == m.seed_resel) & (m.seed_matched == m.seed_resel)).all():
            die(f"{cfg}: seeds differ between the paired rows")
        if not ((m.test_hash_mech == m.test_hash_resel) & (m.train_bal_hash_mech == m.train_bal_hash_resel)).all():
            die(f"{cfg}: the reselected baseline was not fitted on the same patients")
        for metric in METRICS:
            m[f"{metric}_total"] = m[f"{metric}_mech"] - m[f"{metric}_resel"]
            m[f"{metric}_mechanism"] = m[f"{metric}_mech"] - m[f"{metric}_matched"]
            m[f"{metric}_choice"] = m[f"{metric}_matched"] - m[f"{metric}_resel"]
            resid = (m[f"{metric}_total"] - m[f"{metric}_mechanism"] - m[f"{metric}_choice"]).abs().max()
            if resid >= TOL:
                die(f"{cfg} {metric}: Total != Mech + Choice (max residual {resid:.2e})")
        rows.append(m.assign(config=cfg))
    return pd.concat(rows, ignore_index=True)


def summary_vs_reselected(tri):
    rows = []
    for (cfg, w), g in tri.groupby(["config", "feature_window"]):
        for metric in METRICS:
            rows.append(dict(
                config=cfg, arm=LGBM_SET_VARIANTS[cfg], window=w, estimator="LGBM", measure=metric.upper(),
                n_pairs=len(g),
                median_reselected=g[f"{metric}_resel"].median(), median_matched=g[f"{metric}_matched"].median(),
                median_mech=g[f"{metric}_mech"].median(),
                median_total=g[f"{metric}_total"].median(), median_mechanism=g[f"{metric}_mechanism"].median(),
                median_choice=g[f"{metric}_choice"].median(),
                pct_total_positive=100.0 * (g[f"{metric}_total"] > 0).mean(),
            ))
    return _order(pd.DataFrame(rows))


def _quantiles(s):
    return s.median(), s.quantile(.25), s.quantile(.75)


def rf_vs_lgbm(tri, rf_root):
    dec = pd.read_csv(os.path.join(rf_root, "ablation_decomposition.csv"))
    dec = dec[dec.config.isin(LGBM_SET_VARIANTS)]
    n = dec.groupby("config")["iteration"].size()
    if len(n) != len(LGBM_SET_VARIANTS) or (n != len(WINDOWS) * N_REPEATS).any():
        die(f"RF ablation_decomposition.csv: expected {len(WINDOWS) * N_REPEATS} repeats per set, found {n.to_dict()}")
    s5 = pd.read_csv(os.path.join(rf_root, "paired_ablation_wilcoxon_bh.csv")).set_index(["group", "metric", "window"])
    rf_q = dict(mechanism="ablation_lift", total="original_lift", choice="reselection")

    rows = []
    for cfg in LGBM_SET_VARIANTS:
        for w in WINDOWS:
            r_g = dec[(dec.config == cfg) & (dec.feature_window == w)]
            l_g = tri[(tri.config == cfg) & (tri.feature_window == w)]
            for metric in METRICS:
                row = dict(config=cfg, arm=LGBM_SET_VARIANTS[cfg], window=w, measure=metric.upper(),
                           n_pairs_rf=len(r_g), n_pairs_lgbm=len(l_g))
                for q, rf_col in rf_q.items():
                    rm, r1, r3 = _quantiles(r_g[f"{metric}_{rf_col}"])
                    lm, l1, l3 = _quantiles(l_g[f"{metric}_{q}"])
                    row.update({f"rf_{q}_median": rm, f"rf_{q}_q25": r1, f"rf_{q}_q75": r3,
                                f"lgbm_{q}_median": lm, f"lgbm_{q}_q25": l1, f"lgbm_{q}_q75": l3})
                row["rf_mechanism_pct_positive"] = 100.0 * (r_g[f"{metric}_ablation_lift"] > 0).mean()
                row["lgbm_mechanism_pct_positive"] = 100.0 * (l_g[f"{metric}_mechanism"] > 0).mean()
                row["mechanism_median_lgbm_minus_rf"] = row["lgbm_mechanism_median"] - row["rf_mechanism_median"]
                ref = s5.loc[(f"ablation_{cfg}", metric.upper(), w)]
                if (abs(ref["median"] - row["rf_mechanism_median"]) >= TOL or int(ref["n_pairs"]) != len(r_g)
                        or abs(ref["q1"] - row["rf_mechanism_q25"]) >= TOL
                        or abs(ref["q3"] - row["rf_mechanism_q75"]) >= TOL):
                    die(f"RF {cfg} {w} {metric}: ablation_decomposition.csv disagrees with "
                        f"paired_ablation_wilcoxon_bh.csv")
                rows.append(row)
    return pd.DataFrame(rows)


SET_LABEL = {"mechsig_all": "combined", **LGBM_SET_VARIANTS}


def mech_vs_matched_rf_lgbm(sets_summary, rf_root, lgbm_root):
    """Figure-ready long table: mech - matched for the combined set and the three sets, RF and LightGBM.

    RF: results/ablation/perc97/paired_ablation_wilcoxon_bh.csv. LightGBM combined:
    results/ablation_lgbm/perc97/paired_ablation_wilcoxon_bh.csv. LightGBM sets: summary_vs_matched.csv.
    """
    cols = ["config", "window", "measure", "n_pairs", "median", "q25", "q75", "pct_positive", "p_bh"]
    ren = {"metric": "measure", "q1": "q25", "q3": "q75"}
    rf = pd.read_csv(os.path.join(rf_root, "paired_ablation_wilcoxon_bh.csv")).rename(columns=ren)
    rf["config"] = rf.group.str.removeprefix("ablation_")
    lg = pd.read_csv(os.path.join(lgbm_root, "paired_ablation_wilcoxon_bh.csv")).rename(columns=ren)
    parts = []
    for est, d in (("RF", rf), ("LGBM", lg[lg.config == "mechsig_all"]), ("LGBM", sets_summary)):
        d = d[d.config.isin(SET_LABEL)].copy()
        if "pct_positive" not in d:
            d["pct_positive"] = 100.0 * d.share_positive
        parts.append(d[cols].assign(estimator=est))
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "set", out.config.map(SET_LABEL))
    n = out.groupby(["set", "estimator"]).size()
    if len(n) != 2 * len(SET_LABEL) or (n != 2 * len(WINDOWS)).any() or (out.n_pairs != N_REPEATS).any():
        die(f"mech_vs_matched_rf_lgbm: expected {2 * len(WINDOWS)} rows of {N_REPEATS} pairs per (set, estimator)")
    key = [out.set.map({s: k for k, s in enumerate(SET_LABEL.values())}),
           out.window.map({w: k for k, w in enumerate(WINDOWS)}), out.measure, out.estimator.map({"RF": 0, "LGBM": 1})]
    out = out.assign(_k=list(zip(*key))).sort_values("_k").drop(columns="_k").reset_index(drop=True)
    return out[["set", "config", "window", "measure", "estimator", "n_pairs", "median", "q25", "q75",
                "pct_positive", "p_bh"]]


def tables(args):
    abl = load_sets(args.out_dir)
    resel = load_reselected(args.lgbm_root)
    out = {}
    out["all_iterations_lgbm_sets.csv"] = all_iterations(abl)
    out["summary_vs_matched.csv"] = summary_vs_matched(abl)
    tri = lgbm_three_arm(abl, resel)
    out["summary_vs_reselected.csv"] = summary_vs_reselected(tri)
    out["rf_vs_lgbm_sets.csv"] = rf_vs_lgbm(tri, args.rf_root)
    out["mech_vs_matched_rf_lgbm.csv"] = mech_vs_matched_rf_lgbm(out["summary_vs_matched.csv"], args.rf_root,
                                                                 args.lgbm_root)
    for name, df in out.items():
        df.to_csv(os.path.join(args.out_dir, name), index=False)
        print(f"Wrote {name}: {len(df)} rows")

    coincide = abl[(abl.arm == "base") & _true(abl.arms_coincide)].groupby(["config", "feature_window"]).size()
    print(f"\nRepeats with no mechanism column selected (arms coincide, difference 0): "
          f"{int(coincide.sum())}{'' if coincide.empty else chr(10) + coincide.to_string()}")
    print(f"Mech/matched/reselected triples per config: {tri.groupby('config').size().to_dict()}")
    pd.set_option("display.width", 240)
    show = ["arm", "window", "measure", "median_matched", "median_mech", "median", "q25", "q75", "pct_positive",
            "p_bh"]
    print("\nsummary_vs_matched.csv\n" + out["summary_vs_matched.csv"][show].round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--regression-check", action="store_true")
    ap.add_argument("--out-dir", default=str(LGBM_SETS_RESULTS_DIR))
    ap.add_argument("--lgbm-root", default=os.path.join(str(ABLATION_LGBM_RESULTS_DIR), "perc97"))
    ap.add_argument("--rf-root", default=os.path.join(str(ABLATION_RESULTS_DIR), "perc97"))
    args = ap.parse_args()
    (regression_check if args.regression_check else tables)(args)


if __name__ == "__main__":
    main()
