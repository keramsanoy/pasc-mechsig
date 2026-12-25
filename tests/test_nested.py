"""Strictly nested incremental analysis on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from pasc.analysis.nested import (
    LONG_COLUMNS, NESTED_CONFIGS, NESTED_REFERENCE, SET_LABEL, absolute_medians, check_candidate_pool, columns_record,
    long_table, mechanism_candidates,
    mechanism_counts_per_split, nested_row_columns, nested_rows, paired_vs_reference, planned_runs, run_nested_split,
    selection_frequency, shap_mechanism_share, shap_top_features, split_rows, verify_nested_pairs,
    SUBTYPE_GROUPS, SUBTYPE_PER_SPLIT_COLUMNS, SUBTYPE_SUMMARY_COLUMNS, subtype_blocklist_from_source,
    subtype_per_split, subtype_summary,
)
from pasc.config.paths import REPO_ROOT
from pasc.features.enhanced import build_enhanced_model_configs
from pasc.modeling import pipeline
from pasc.modeling.pipeline import run_single_iteration

SMALL = dict(boruta_perc=97, boruta_max_iter=10, boruta_n_estimators=50)
CLINICAL = ["c_0", "c_1", "c_2", "c_3", "c_eng"]
MECH = ["m_0", "m_1", "m_2"]
FORCED = ["c_eng"]
SMALL_RF_GRID = {"n_estimators": [50], "max_depth": [5, None], "min_samples_leaf": [1, 5]}
TINY_LGBM = dict(param_grid={"learning_rate": [0.1], "num_leaves": [7], "min_child_samples": [10]}, max_estimators=50)


def test_candidate_pool_is_compared_with_the_main_run_where_it_was_fitted(tmp_path):
    saved = tmp_path / "iterations.csv"
    pd.DataFrame({"n_features_initial": [12, 12]}).to_csv(saved, index=False)
    for config in NESTED_CONFIGS:
        assert check_candidate_pool(config, 12, saved)
        with pytest.raises(ValueError, match="drifted"):
            check_candidate_pool(config, 13, saved)
    missing = tmp_path / "none.csv"
    for config in ("mechsig_all_sym", "mechsig_viral", "mechsig_immuno", "mechsig_endo"):
        assert not check_candidate_pool(config, 12, missing)
    for config in ("mechsig_all", "mechsig_all_no_td", *set(NESTED_REFERENCE.values())):
        with pytest.raises(ValueError, match="missing main-run reference"):
            check_candidate_pool(config, 12, missing)


def _synthetic(n=700, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8)).astype(np.float32)
    X[:, 3:5] = (rng.random((n, 2)) < 0.3).astype(np.float32)        # c_3, c_eng binary
    X[:, 7] = (rng.random(n) < 0.004).astype(np.float32)              # m_2 rare: fails the 1 % filter
    logit = 1.4 * X[:, 0] + 1.2 * X[:, 5] - 2.5                       # c_0 and m_0 carry the signal
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y, CLINICAL + MECH, 1000 + np.arange(n)


def test_mechanism_candidates_follow_the_config_builder():
    families = {
        "antony_comorbidities": ["f_comor_a"], "antony_symptoms": ["f_sym_x"], "antony_drugs": ["f_drug_d"],
        "antony_demographics": ["f_age"], "antony_treatment": ["f_tx_los"],
        "ext_features": ["f_ext_bmi_last"], "engagement_controls": ["f_eng_n_encounters_pre_index_1y"],
        "mechsig_viral": ["f_ind_viral_a"], "mechsig_immuno": ["f_ind_immuno_b"], "mechsig_endo": ["f_ind_endo_c"],
        "mechsig_exploratory": [], "numeric_labs": ["f_lab_w0_90_crp_peak"], "cbc_indices": [],
        "lab_trajectories": [], "temporal_trends": [],
        "composites": ["f_comp_td_multisystem_late"], "symptom_proxies": ["f_comp_gi_endoscopy"], "cross_window_summaries": [],
    }
    configs = build_enhanced_model_configs(families)
    for cfg, ref in NESTED_REFERENCE.items():
        mech = mechanism_candidates(configs[cfg], configs[ref])
        assert configs[cfg] == configs[ref] + mech and not set(mech) & set(configs[ref])
        assert cfg in SET_LABEL
    assert "f_comp_td_multisystem_late" not in mechanism_candidates(configs["mechsig_all_no_td"],
                                                                     configs["baseline_ext_no_td"])
    with pytest.raises(ValueError):
        mechanism_candidates(["a", "b"], ["b", "a"])


def test_split_rows_is_the_main_pipeline_split():
    X, y, names, ids = _synthetic()
    tr, te, bal = split_rows(y, 1042)
    assert set(tr).isdisjoint(te) and len(tr) + len(te) == len(y)
    assert y[tr][bal].sum() * 2 == len(bal)                            # 1:1 undersampling of the training part


@pytest.mark.slow
def test_arm_a_refit_is_the_main_pipeline_fit_and_arm_b_nests_it(monkeypatch):
    monkeypatch.setattr(pipeline, "RF_PARAM_GRID", SMALL_RF_GRID)   # both sides use it; equality still holds
    X, y, names, ids = _synthetic()
    Xc = X[:, :len(CLINICAL)]
    orig = run_single_iteration(Xc, y, CLINICAL, iteration=1, model_type="RF", cohort_name="test",
                                random_state_base=42, compute_shap=False, forced_features=FORCED, **SMALL)
    ns = run_nested_split(X, y, names, 1, clinical_candidates=CLINICAL, mech_candidates=MECH, arms=("A", "B", "C"),
                          person_ids=ids, forced_features=FORCED, compute_shap=True, **SMALL)
    # arm A refitted from scratch = run_single_iteration on the clinical candidates
    assert ns.clinical == list(orig.selected_features) and ns.selection["A"]["source"] == "refit"
    assert ns.arms["A"].auroc == orig.auroc and ns.arms["A"].auprc == orig.auprc
    assert ns.arms["A"].best_params == orig.best_params
    # arm B keeps every arm A column, adds only accepted mechanism columns; the rare m_2 never reaches Boruta
    b = ns.selection["B"]
    assert ns.arms["B"].columns == ns.clinical + b["mech_selected"]
    assert "m_0" in b["mech_selected"] and "m_2" not in b["mech_selected"]
    assert b["n_mech_candidates"] == 3 and b["n_mech_filtered"] == 2
    assert set(b["clinical_rejected"]) <= set(ns.clinical) - set(FORCED)
    assert ns.arms["C"].columns == ns.clinical + MECH
    assert all(ns.checks.values())
    assert len({(a.train_bal_hash, a.test_hash) for a in ns.arms.values()}) == 1
    assert set(ns.shap) == set(ns.arms["B"].columns) and all(v >= 0 for v in ns.shap.values())

    # a given arm A selection gives the same fits, and arm B's Boruta pass is deterministic
    again = run_nested_split(X, y, names, 1, clinical_candidates=CLINICAL, mech_candidates=MECH, arms=("A", "B"),
                             clinical_selected=ns.clinical, person_ids=ids, forced_features=FORCED, **SMALL)
    assert again.selection["A"]["source"] == "given"
    assert again.arms["A"].auroc == ns.arms["A"].auroc and again.arms["B"].columns == ns.arms["B"].columns
    assert again.arms["B"].auroc == ns.arms["B"].auroc

    rows = nested_rows(ns, window="w0_90", stratum="all", config="mechsig_all", reference="baseline_ext",
                       saved={"A": (orig.auroc, orig.auprc)})
    assert [r["arm"] for r in rows] == ["A", "B", "C"]
    assert rows[0]["config"] == "baseline_ext" and rows[0]["reproduces_saved"] is True
    assert rows[1]["n_mech_cols"] == len(b["mech_selected"]) and rows[1]["n_clinical_cols"] == len(ns.clinical)
    assert set().union(*map(set, rows)) <= set(nested_row_columns("RF"))
    assert len(verify_nested_pairs(pd.DataFrame(rows))) == 2
    rec = columns_record(ns, "B")
    assert rec["clinical_cols"] == ns.clinical and rec["mech_selected"] == b["mech_selected"]

    # LightGBM on the random forest's selections: same patients and columns
    lg = run_nested_split(X, y, names, 1, clinical_candidates=CLINICAL, mech_candidates=MECH, arms=("A", "B"),
                          clinical_selected=ns.clinical, nested_selected=ns.arms["B"].columns, person_ids=ids,
                          model_type="LGBM", forced_features=FORCED, fit_kwargs=TINY_LGBM, **SMALL)
    assert lg.arms["B"].columns == ns.arms["B"].columns and lg.arms["A"].test_hash == ns.arms["A"].test_hash
    with pytest.raises(ValueError):
        run_nested_split(X, y, names, 1, clinical_candidates=CLINICAL, mech_candidates=MECH, arms=("B",),
                         clinical_selected=ns.clinical, model_type="LGBM", fit_kwargs=TINY_LGBM, **SMALL)


def test_nested_pass_refuses_a_clinical_column_the_filter_would_drop():
    X, y, names, ids = _synthetic()
    with pytest.raises(AssertionError):
        # m_2 is rare: posing as an arm A column, it fails the prevalence filter on the balanced sample
        run_nested_split(X, y, names, 1, clinical_candidates=CLINICAL + ["m_2"], mech_candidates=["m_0"],
                         arms=("B",), clinical_selected=["c_0", "m_2"], forced_features=FORCED, **SMALL)


def _fake_rows():
    rng = np.random.default_rng(0)
    out = []
    for est in ("RF", "LGBM"):
        for stratum in ("all", "early"):
            for w in ("w0_21", "w0_90"):
                for i in range(1, 21):
                    a = 0.80 + rng.normal(0, .01)
                    for arm, cfg, v in (("A", "baseline_ext", a), ("B", "mechsig_all", a + 0.01 + rng.normal(0, .003)),
                                        ("C", "mechsig_all", a + 0.005), ("B", "mechsig_viral", a)):
                        out.append(dict(model=est, stratum=stratum, feature_window=w, config=cfg,
                                        reference_config="baseline_ext", arm=arm, iteration=i, auroc=v, auprc=v / 6,
                                        test_hash=f"t{i}", train_bal_hash=f"b{i}", n_cols=40 if arm == "A" else 55,
                                        n_clinical_cols=40))
    return pd.DataFrame(out)


def test_paired_tables_have_the_figure_columns_and_bh_over_windows():
    rows = _fake_rows()
    assert verify_nested_pairs(rows).ok.all()
    ba = paired_vs_reference(rows, arm="B", against="A")
    assert set(ba.comparison) == {"B-A"} and (ba.n_pairs == 20).all()
    assert (ba.bh_group_size == 2).all()                                # 2 windows per (estimator, stratum, config, measure)
    g = ba[(ba.config == "mechsig_all") & (ba.estimator == "RF") & (ba.stratum == "all") & (ba.measure == "AUROC")]
    assert (g["median"] > 0.005).all() and (g.pct_positive > 90).all()
    v = ba[(ba.config == "mechsig_viral")]
    assert (v["median"] == 0).all() and (v.p_bh == 1).all()
    lt = long_table(ba[ba.stratum == "all"])
    assert list(lt.columns) == LONG_COLUMNS and set(lt.set) == {"combined", "viral"} and len(lt) == 2 * 2 * 2 * 2
    assert list(lt.window[:4]) == ["w0_21"] * 4
    cb = paired_vs_reference(rows, arm="C", against="B")
    assert set(cb.config) == {"mechsig_all"} and (cb["median"] < 0).all()

    absm = absolute_medians(rows, {})
    assert {"baseline_ext", "nested_mechsig_all", "all_candidates_mechsig_all"} <= set(absm.model)
    assert (absm.n_splits == 20).all()

    broken = rows.copy()
    broken.loc[(broken.arm == "B") & (broken.iteration == 3), "test_hash"] = "other"
    with pytest.raises(AssertionError):
        verify_nested_pairs(broken)


def test_selection_counts_frequency_and_shap_share():
    recs = pd.DataFrame([dict(stratum="all", config="mechsig_all", feature_window="w0_90", iteration=i, seed=42 + 1000 * i,
                              clinical_cols=["c_0", "c_1"], mech_selected=(["m_0", "m_1"] if i <= 3 else ["m_0"]),
                              n_mech_candidates=3, n_mech_filtered=2, clinical_rejected=["c_1"], flags=[])
                         for i in range(1, 7)])
    counts = mechanism_counts_per_split(recs)
    assert list(counts.n_mech_selected) == [2, 2, 2, 1, 1, 1] and (counts.n_clinical_cols == 2).all()
    freq = selection_frequency(recs)
    assert list(freq.feature) == ["m_0", "m_1"] and list(freq.n_splits_selected) == [6, 3]

    shap = pd.DataFrame([dict(iteration=i, feature=f, mean_abs_shap=v) for i in (1, 2)
                         for f, v in (("c_0", 3.0), ("m_0", 1.0))])
    s = shap_mechanism_share(shap, {1: ["m_0"], 2: ["m_0"]})
    assert s["mechanism_share_pct"] == pytest.approx(25.0) and s["n_splits"] == 2
    top = shap_top_features(shap, {"m_0"}, n_splits=4, top=10)
    assert list(top.feature) == ["c_0", "m_0"] and top.mean_abs_shap_over_splits.iloc[0] == pytest.approx(1.5)
    assert list(top.is_mechanism) == [False, True]


def test_subtype_blocklist_is_read_from_the_subtype_script():
    source = (REPO_ROOT / "scripts" / "run_symptom_groups.py").read_text()
    blocklist, resolve = subtype_blocklist_from_source(source)
    assert set(blocklist) == set(SUBTYPE_GROUPS)
    cols = ["f_age", "f_sym_hpo_dyspnea", "f_sym_hpo_cough", "f_sym_hpo_chest_pain", "f_ext_sym_palpitations",
            "f_ext_sym_tachycardia", "f_comor_chronic_pulm", "f_ind_sym_w0_90_resp_dx_any",
            "f_comp_td_post_acute_respiratory", "f_comp_td_post_acute_respiratory_n_windows"]
    assert resolve("cardiorespiratory", cols) == sorted(cols[1:])         # regex entries match window labels
    with pytest.raises(RuntimeError):                                        # a silent miss is refused
        resolve("cognitive", cols)


def test_subtype_tables_pair_arms_and_count_splits_without_mechanism_columns():
    def row(group, config, arm, it, auroc, auprc, n_mech=0, n_rej=0):
        return dict(group=group, config=config, arm=arm, iteration=it, auroc=auroc, auprc=auprc, n_mech_cols=n_mech,
                    n_clinical_rejected_by_nested_boruta=n_rej)
    rows = pd.DataFrame(
        [row("fatigue", "baseline_ext", "A", i, 0.80 + i / 100, 0.05) for i in (1, 2, 3)]
        + [row("fatigue", "mechsig_viral", "B", 1, 0.82, 0.06, 2, 1),
           row("fatigue", "mechsig_viral", "B", 2, 0.81, 0.04, 1, 0),
           row("fatigue", "mechsig_viral", "B", 3, 0.80 + 3 / 100, 0.05, 0, 0)])   # no mechanism column: B = A
    per = subtype_per_split(rows)
    assert list(per.columns) == SUBTYPE_PER_SPLIT_COLUMNS
    assert np.allclose(per.d_auroc, [0.01, -0.01, 0.0]) and np.allclose(per.d_auprc, [0.01, -0.01, 0.0])
    summ = subtype_summary(per)
    assert list(summ.columns) == SUBTYPE_SUMMARY_COLUMNS
    s = summ.iloc[0]
    assert s.n_splits == 3 and s.n_splits_zero_mech == 1
    assert np.isclose(s["pct_splits_d_auroc>0"], 100 / 3) and np.isclose(s.median_d_auroc, 0.0)
    bad = rows.copy()
    bad.loc[bad.index[-1], "auroc"] = 0.84                                   # no mechanism column, yet B != A
    with pytest.raises(AssertionError):
        subtype_per_split(bad)


def test_planned_runs_cover_every_configuration_with_both_estimators():
    runs = planned_runs()
    assert len(runs) == len(set(runs)) == 2 * (3 + 7 + 1 + 4)
    for est in ("RF", "LGBM"):
        assert {c for e, s, c, a in runs if (e, s, a) == (est, "all", "B")} == set(NESTED_REFERENCE)
        assert {c for e, s, c, a in runs if (e, s, a) == (est, "all", "A")} == set(NESTED_REFERENCE.values())
    assert NESTED_REFERENCE["mechsig_all_sym"] == "baseline_ext"
