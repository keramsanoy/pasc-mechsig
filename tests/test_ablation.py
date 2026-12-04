"""Paired ablation (selection held fixed) on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from pasc.analysis.ablation import (
    ABLATION_REFERENCE, ablation_decomposition, ablation_groups, ablation_long_to_paired_input,
    check_reference_nesting, pair_to_rows, run_paired_ablation_iteration, split_selection,
    summarize_decomposition, verify_pairs,
)
from pasc.analysis.paired import paired_tests
from pasc.features.enhanced import build_enhanced_model_configs
from pasc.modeling.pipeline import run_single_iteration


def _synthetic(n=600, p=8, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[:, 4:] = (rng.random((n, p - 4)) < 0.3).astype(np.float32)
    logit = 1.5 * X[:, 0] - 1.0 * X[:, 5] - 2.5
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    names = [f"f_{i}" for i in range(p)]
    ids = 1000 + np.arange(n)
    return X, y, names, ids


def test_split_selection_preserves_order_and_partitions():
    base, mech = split_selection(["m1", "b2", "b1", "m2"], ["b1", "b2", "b3"])
    assert base == ["b2", "b1"] and mech == ["m1", "m2"]
    with pytest.raises(ValueError):
        split_selection(["b1", "b1"], ["b1"])


def test_every_reference_nests_inside_its_mechanism_configuration():
    families = {
        "antony_comorbidities": ["f_comor_a"], "antony_symptoms": ["f_sym_x"], "antony_drugs": ["f_drug_d"],
        "antony_demographics": ["f_age"], "antony_treatment": ["f_tx_los"],
        "ext_features": ["f_ext_bmi_last"], "engagement_controls": ["f_eng_has_pcp_pre_index"],
        "mechsig_viral": ["f_ind_viral_a"], "mechsig_immuno": ["f_ind_immuno_b"], "mechsig_endo": ["f_ind_endo_c"],
        "mechsig_exploratory": [], "numeric_labs": ["f_lab_w0_90_crp_peak"], "cbc_indices": [],
        "lab_trajectories": [], "temporal_trends": [],
        "composites": ["f_comp_td_multisystem_late"], "cross_window_summaries": [],
    }
    configs = build_enhanced_model_configs(families)
    for mech, ref in ABLATION_REFERENCE.items():
        base_cols = check_reference_nesting(configs, mech)
        assert base_cols == configs[ref] and set(base_cols) < set(configs[mech])
    with pytest.raises(ValueError):
        check_reference_nesting(configs, "baseline_antony", reference="baseline_ext")


@pytest.mark.slow
def test_full_arm_reproduces_the_original_repeat_and_arms_share_patients():
    X, y, names, ids = _synthetic()
    forced = ["f_7"]
    orig = run_single_iteration(
        X, y, names, iteration=1, model_type="RF", cohort_name="test",
        random_state_base=42, boruta_max_iter=10, boruta_n_estimators=50,
        compute_shap=False, forced_features=forced, boruta_perc=97,
    )
    baseline_cols = ["f_0", "f_1", "f_4", "f_5", "f_7"]  # f_2, f_3, f_6 play the mechanism block
    pair = run_paired_ablation_iteration(
        X, y, names, orig.selected_features, baseline_cols, iteration=1,
        person_ids=ids, model_type="RF", random_state_base=42, forced_features=forced,
    )
    assert pair.seed == orig.seed == 1042
    assert pair.full.columns == list(orig.selected_features)
    assert pair.full.auroc == orig.auroc and pair.full.auprc == orig.auprc
    assert pair.full.best_params == orig.best_params
    assert all(pair.checks.values())
    assert pair.base.train_hash == pair.full.train_hash
    assert pair.base.train_bal_hash == pair.full.train_bal_hash
    assert pair.base.test_hash == pair.full.test_hash
    assert pair.base.n_test_pos == pair.full.n_test_pos == int(orig.y_test.sum())
    assert pair.base.columns == pair.baseline_cols == pair.full.columns[:len(pair.baseline_cols)]
    assert "f_7" in pair.base.columns and "f_7" in pair.full.columns
    assert set(pair.base.columns) < set(baseline_cols) | set()  # strictly baseline columns only
    assert set(pair.base.columns) <= set(baseline_cols)

    rows = pair_to_rows(pair, window="w0_90", config="mechsig_all", reference="baseline_ext",
                        orig_auroc=orig.auroc, orig_auprc=orig.auprc)
    df = pd.DataFrame(rows)
    assert set(df.arm) == {"base", "full"}
    assert bool(df[df.arm == "full"].reproduces_original.iloc[0])
    assert verify_pairs(df).ok.all()


@pytest.mark.slow
def test_no_mechanism_columns_selected_gives_coinciding_arms():
    X, y, names, ids = _synthetic()
    selected = ["f_0", "f_5", "f_7"]
    pair = run_paired_ablation_iteration(X, y, names, selected, baseline_cols=names, iteration=2,
                                         person_ids=ids, forced_features=["f_7"])
    assert pair.mech_cols == [] and "no_mechanism_columns_selected" in pair.flags
    assert pair.base is pair.full and pair.d_auroc == 0.0
    rows = pair_to_rows(pair, window="w0_90", config="mechsig_all", reference="baseline_ext")
    assert all(r["arms_coincide"] is True for r in rows if r["arm"] == "base")


@pytest.mark.slow
def test_no_baseline_columns_selected_yields_single_arm():
    X, y, names, ids = _synthetic()
    pair = run_paired_ablation_iteration(X, y, names, ["f_0", "f_5"], baseline_cols=["f_1"], iteration=3,
                                         person_ids=ids)
    assert pair.base is None and np.isnan(pair.d_auroc)
    assert "no_baseline_columns_selected" in pair.flags
    rows = pair_to_rows(pair, window="w0_90", config="mechsig_all", reference="baseline_ext")
    assert [r["arm"] for r in rows] == ["full"]
    assert verify_pairs(pd.DataFrame(rows)).ok.all()


def test_rejects_selected_columns_missing_from_matrix():
    X, y, names, ids = _synthetic()
    with pytest.raises(KeyError):
        run_paired_ablation_iteration(X, y, names, ["f_0", "nope"], baseline_cols=["f_0"], iteration=1)


def _tables(n=20, seed=0):
    """Synthetic all_iterations + ablation tables obeying full == mech_orig."""
    rng = np.random.default_rng(seed)
    main, abl = [], []
    for w in ("w0_90", "w60_90"):
        for it in range(1, n + 1):
            base_orig = 0.80 + rng.normal(0, 0.01)
            base_arm = base_orig + 0.005 + rng.normal(0, 0.002)   # reselection effect ~ +0.005
            full = base_arm + 0.02 + rng.normal(0, 0.002)         # ablation lift ~ +0.02
            main.append(dict(config="baseline_ext", feature_window=w, iteration=it, model="RF",
                             auroc=base_orig, auprc=base_orig / 8))
            main.append(dict(config="mechsig_all", feature_window=w, iteration=it, model="RF",
                             auroc=full, auprc=full / 8))
            common = dict(config="mechsig_all", feature_window=w, iteration=it, model="RF",
                          n_baseline_cols=5, n_mech_cols=3)
            abl.append(dict(arm="base", auroc=base_arm, auprc=base_arm / 8, **common))
            abl.append(dict(arm="full", auroc=full, auprc=full / 8, **common))
    return pd.DataFrame(main), pd.DataFrame(abl)


def test_decomposition_identity_and_summary():
    main, abl = _tables()
    d = ablation_decomposition(main, abl)
    assert len(d) == 40
    assert np.allclose(d.auroc_identity_residual, 0) and np.allclose(d.auprc_identity_residual, 0)
    assert abs(d.auroc_ablation_lift.median() - 0.02) < 0.003
    assert abs(d.auroc_reselection.median() - 0.005) < 0.003
    assert abs(d.auroc_original_lift.median() - 0.025) < 0.004
    s = summarize_decomposition(d)
    assert set(s.quantity) == {"original_lift", "ablation_lift", "reselection", "identity_residual_max_abs"}
    assert (s[(s.quantity == "ablation_lift") & (s.metric == "AUROC")].share_positive == 1.0).all()


def test_ablation_arms_pair_through_paired_tests():
    _, abl = _tables()
    out = paired_tests(ablation_long_to_paired_input(abl), groups=ablation_groups(["mechsig_all"]),
                       windows=["w0_90", "w60_90"])
    assert len(out) == 4  # 2 windows x 2 metrics
    assert (out.n_pairs == 20).all() and (out.config_a == "mechsig_all::full").all()
    assert out[out.metric == "AUROC"]["sig_bh_0.05"].all()
