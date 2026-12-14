"""Index-period sensitivity analysis on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from pasc.analysis.ablation import check_against_rf, run_paired_ablation_iteration, verify_pairs
from pasc.analysis.period import (
    PERIOD_CUTOFF, assign_period, cohort_by_stratum, followup_days_at_cutoff, low_training_cases,
    pasc_codes_before_cutoff, pasc_codes_by_quarter, period_row_columns, period_rows, run_stratum_iteration,
    summarize_period, training_case_counts,
)
from pasc.modeling.pipeline import run_single_iteration


def _synthetic(n=800, p=8, seed=7):
    """Columns f_0..f_3 play the clinical block (f_3 a forced control), f_4..f_7 the mechanism block."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[:, 4:] = (rng.random((n, p - 4)) < 0.3).astype(np.float32)
    logit = 1.5 * X[:, 0] + 2.0 * X[:, 5] - 2.5
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y, [f"f_{i}" for i in range(p)], 5000 + np.arange(n)


BASELINE = ["f_0", "f_1", "f_2", "f_3"]
FORCED = ["f_3"]
SMALL = dict(boruta_perc=97, boruta_max_iter=10, boruta_n_estimators=50)


def test_assign_period_puts_the_cutoff_day_in_the_late_stratum():
    d = pd.to_datetime(["2020-03-01", "2021-09-30", "2021-10-01", "2023-01-15"])
    assert list(assign_period(d)) == ["early", "early", "late", "late"]
    assert PERIOD_CUTOFF == pd.Timestamp("2021-10-01")
    with pytest.raises(ValueError):
        assign_period(pd.to_datetime(["2021-01-01", None]))


def test_training_case_counts_follow_the_stratified_split_and_flag_small_strata():
    y = np.r_[np.ones(250, int), np.zeros(5000, int)]
    c = training_case_counts(y, iterations=[1, 2, 3])
    assert list(c.seed) == [1042, 2042, 3042]
    assert (c.n_train_pos == 200).all() and (c.n_test_pos == 50).all()
    assert (c.n_train + c.n_test == len(y)).all()
    assert len(low_training_cases(c)) == 3 and len(low_training_cases(c, min_cases=200)) == 0


@pytest.mark.slow
def test_stratum_full_arm_is_the_main_pipeline_fit_and_base_is_its_clinical_part():
    X, y, names, ids = _synthetic()
    orig = run_single_iteration(X, y, names, iteration=1, model_type="RF", cohort_name="test",
                                random_state_base=42, compute_shap=False, forced_features=FORCED, **SMALL)
    pair, info = run_stratum_iteration(X, y, names, BASELINE, 1, person_ids=ids, forced_features=FORCED, **SMALL)
    assert pair.mech_cols, "the synthetic signal in f_5 should be selected"
    assert pair.full.columns == list(orig.selected_features) == info["selected"]
    assert pair.full.auroc == orig.auroc and pair.full.auprc == orig.auprc
    assert pair.full.best_params == orig.best_params
    assert info["n_features_filtered"] == orig.n_features_after_filter
    assert info["n_features_boruta"] == orig.n_features_after_boruta
    assert info["n_train_pos"] == training_case_counts(y, [1]).n_train_pos.iloc[0]
    assert pair.base.columns == [c for c in orig.selected_features if c in BASELINE]
    assert "f_3" in pair.base.columns and all(pair.checks.values())

    rows = period_rows(pair, stratum="late", window="w0_90", model_type="RF", n_train_pos=info["n_train_pos"],
                       n_features_initial=info["n_features_initial"],
                       n_features_filtered=info["n_features_filtered"], n_features_boruta=info["n_features_boruta"])
    assert {r["pair_id"] for r in rows} == {"late/w0_90/mechsig_all/1"}
    assert set().union(*map(set, rows)) <= set(period_row_columns("RF"))
    assert len(verify_pairs(pd.DataFrame(rows))) == 1

    # LightGBM on the stratum's RF selection: same patients and columns as the RF pair
    lgbm = run_paired_ablation_iteration(
        X, y, names, pair.baseline_cols + pair.mech_cols, BASELINE, 1, person_ids=ids, model_type="LGBM",
        forced_features=FORCED, fit_kwargs=dict(param_grid={"learning_rate": [0.1], "num_leaves": [7],
                                                            "min_child_samples": [10]}, max_estimators=50))
    rf_rows = {r["arm"]: r for r in rows}
    rf_cols = dict(baseline_cols=pair.baseline_cols, mech_cols=pair.mech_cols)
    assert all(check_against_rf(lgbm, rf_rows, rf_cols).values())
    assert lgbm.checks["prevalence_filter_passes"]
    lrows = period_rows(lgbm, stratum="late", window="w0_90", model_type="LGBM", n_train_pos=info["n_train_pos"],
                        n_features_initial=1, n_features_filtered=1, n_features_boruta=1)
    assert set().union(*map(set, lrows)) <= set(period_row_columns("LGBM"))


def _fake_rows():
    rng = np.random.default_rng(0)
    out = []
    for s, lift in (("early", 0.02), ("late", 0.0)):
        for w in ("w0_21", "w0_90"):
            for i in range(1, 21):
                base = 0.75 + rng.normal(0, .01)
                d = lift + rng.normal(0, .005)
                for arm, v, n_cols in (("base", base, 30), ("full", base + d, 60)):
                    out.append(dict(stratum=s, feature_window=w, config="mechsig_all", iteration=i, arm=arm,
                                    auroc=v, auprc=v / 5, n_cols=n_cols, n_train_pos=600 if s == "late" else 1000))
    return pd.DataFrame(out)


def test_summarize_period_one_row_per_stratum_and_window_with_bh_over_windows():
    rows = _fake_rows()
    wide, long = summarize_period(rows, "RF", ["w0_21", "w0_90"])
    assert len(wide) == 4 and set(zip(wide.stratum, wide.window)) == {(s, w) for s in ("early", "late")
                                                                       for w in ("w0_21", "w0_90")}
    assert len(long) == 8 and (long.bh_group_size == 2).all()
    r = wide[(wide.stratum == "early") & (wide.window == "w0_90")].iloc[0]
    g = rows[(rows.stratum == "early") & (rows.feature_window == "w0_90")].pivot(
        index="iteration", columns="arm", values="auroc")
    assert r["AUROC_diff_median"] == pytest.approx((g["full"] - g["base"]).median())
    assert r["AUROC_median_matched"] == pytest.approx(g["base"].median())
    assert r["AUROC_median_mechanism"] == pytest.approx(g["full"].median())
    assert r["AUROC_pct_splits_positive"] == pytest.approx(100 * ((g["full"] - g["base"]) > 0).mean())
    assert r["n_splits"] == 20 and r["median_train_cases"] == 1000 and r["mechanism_median_n_features"] == 60
    assert r["AUROC_p_bh"] < 0.05 and r["AUROC_p_bh"] >= r["AUROC_p_wilcoxon"]


def _cohort():
    return pd.DataFrame(dict(
        person_id=[1, 2, 3, 4, 5, 6],
        label=[1, 0, 0, 1, 1, 0],
        covid_index_date=pd.to_datetime(["2020-04-01", "2020-05-01", "2021-09-30",
                                         "2021-10-01", "2022-02-01", "2023-06-01"]),
        first_pacs_date=pd.to_datetime(["2021-07-01", None, None, "2022-03-01", "2022-08-01", None]),
        followup_days=[2000, 1500, 1700, 1600, 1400, 900],
    ))


def test_cohort_tables_count_cases_codes_and_followup_per_stratum():
    df = _cohort()
    df["stratum"] = assign_period(df.covid_index_date)
    t = cohort_by_stratum(df).set_index("stratum")
    assert t.loc["early", "n_patients"] == 3 and t.loc["early", "n_cases"] == 1
    assert t.loc["late", "n_cases"] == 2 and t.loc["all", "case_prevalence"] == pytest.approx(0.5)
    assert t.loc["early", "days_to_first_pasc_median"] == (pd.Timestamp("2021-07-01") - pd.Timestamp("2020-04-01")).days
    late_days = [(pd.Timestamp("2022-03-01") - pd.Timestamp("2021-10-01")).days,
                 (pd.Timestamp("2022-08-01") - pd.Timestamp("2022-02-01")).days]
    assert t.loc["late", "days_to_first_pasc_median"] == pytest.approx(np.median(late_days))
    assert t.loc["early", "control_followup_days_median"] == 1600
    assert t.loc["all", "control_followup_days_p10"] == pytest.approx(pd.Series([1500, 1700, 900]).quantile(.1))

    b = pasc_codes_before_cutoff(df).set_index("index_stratum")
    assert b.loc["all", "n_first_code_before_cutoff"] == 1 and b.loc["all", "share_before_cutoff"] == pytest.approx(1 / 3)
    assert b.loc["late", "n_first_code_before_cutoff"] == 0

    q = pasc_codes_by_quarter(df).set_index("quarter")
    assert list(q.index) == ["2021Q3", "2021Q4", "2022Q1", "2022Q2", "2022Q3"]   # gaps kept as zeros
    assert q.n_first_pasc_codes.tolist() == [1, 0, 1, 0, 1]
    assert q.loc["2021Q3", "before_cutoff"] and not q.loc["2021Q4", "before_cutoff"]
    assert q.n_index_early.sum() == 1 and q.n_index_late.sum() == 2


def test_followup_is_capped_at_the_data_cutoff_as_in_the_main_run():
    df = pd.DataFrame(dict(covid_index_date=pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-01"]),
                           obs_end=pd.to_datetime(["2027-01-01", "2025-06-01", None]),
                           death_date=pd.to_datetime([None, None, "2025-03-01"])))
    fu = followup_days_at_cutoff(df, pd.Timestamp("2026-05-28"))
    assert fu.tolist() == [(pd.Timestamp("2026-05-28") - pd.Timestamp("2025-01-01")).days,
                           (pd.Timestamp("2025-06-01") - pd.Timestamp("2025-01-01")).days,
                           (pd.Timestamp("2025-03-01") - pd.Timestamp("2025-01-01")).days]


def test_combined_summary_puts_cohort_figures_and_paired_statistics_on_one_row():
    from pasc.analysis.period import combined_summary
    rows = _fake_rows()
    rows["n_mech_cols"] = np.where(rows.arm == "full", 30, 0)
    rows.loc[(rows.stratum == "late") & (rows.feature_window == "w0_21") & (rows.iteration <= 3), "n_mech_cols"] = 0
    wide, _ = summarize_period(rows, "RF", ["w0_21", "w0_90"])
    df = _cohort()
    df["stratum"] = assign_period(df.covid_index_date)
    out = combined_summary(wide, cohort_by_stratum(df), pasc_codes_before_cutoff(df), {"RF": rows})
    assert len(out) == len(wide) == 4 and out.columns[:4].tolist() == ["estimator", "stratum", "index_date_rule", "window"]
    late21 = out[(out.stratum == "late") & (out.window == "w0_21")].iloc[0]
    assert late21.splits_without_mechanism_columns == 3 and late21.n_cases == 2 and late21.train_cases_per_split == 600
    early = out[out.stratum == "early"].iloc[0]
    assert early.first_pasc_code_before_cutoff_n == 1 and early.cohort_first_pasc_code_before_cutoff_share == pytest.approx(1 / 3)
    assert out.AUROC_diff_median.tolist() == wide.AUROC_diff_median.tolist()
