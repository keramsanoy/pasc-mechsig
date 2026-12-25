"""The configuration builder produces the feature sets of the article with the right composition."""
import numpy as np
import pandas as pd
import pytest

from pasc.features.enhanced import (
    assemble_enhanced_feature_matrix, build_enhanced_model_configs, build_temporal_divergence_composites,
    is_symptom_proxy,
)

CONFIGS = {
    "baseline_antony", "baseline_antony_eng", "baseline_ext",
    "mechsig_viral", "mechsig_immuno", "mechsig_endo", "mechsig_all", "mechsig_all_sym",
    "baseline_ext_no_td", "mechsig_all_no_td",
    "baseline_ext_no_eng", "mechsig_viral_no_eng", "mechsig_immuno_no_eng",
    "mechsig_endo_no_eng", "mechsig_all_no_eng",
}


@pytest.fixture
def families():
    return {
        "antony_comorbidities": ["f_comor_a", "f_comor_b"],
        "antony_symptoms": ["f_sym_hpo_x"],
        "antony_drugs": ["f_drug_d"],
        "antony_demographics": ["f_age", "f_sex_female"],
        "antony_treatment": ["f_tx_los"],
        "ext_features": ["f_ext_bmi_last", "f_ext_index_year_month"],
        "engagement_controls": ["f_eng_n_encounters_pre_index_1y"],
        "mechsig_viral": ["f_ind_viral_w0_90_a"],
        "mechsig_immuno": ["f_ind_immuno_w0_90_b"],
        "mechsig_endo": ["f_ind_endo_w0_90_c"],
        "mechsig_exploratory": ["f_ind_expl_w0_90_tryptase_ordered"],
        "numeric_labs": ["f_lab_w0_90_crp_peak", "f_lab_w0_90_troponin_peak"],
        "cbc_indices": ["f_cbc_w0_90_nlr_peak", "f_cbc_w0_90_plr_peak"],
        "lab_trajectories": [],
        "temporal_trends": [],
        "composites": ["f_comp_w0_90_complement_ddimer", "f_comp_td_multisystem_late"],
        "symptom_proxies": ["f_ind_sym_w0_90_resp_dx_any", "f_comp_gi_endoscopy", "f_comp_td_post_acute_respiratory"],
        "cross_window_summaries": [],
    }


def test_all_configurations_are_built(families):
    configs = build_enhanced_model_configs(families)
    assert CONFIGS <= set(configs)


def test_configurations_nest(families):
    c = build_enhanced_model_configs(families)
    antony, ext = set(c["baseline_antony"]), set(c["baseline_ext"])
    assert antony < set(c["baseline_antony_eng"]) < ext
    for single in ("mechsig_viral", "mechsig_immuno", "mechsig_endo"):
        assert ext < set(c[single]) <= set(c["mechsig_all"])


def test_single_cluster_configurations_share_only_the_baseline(families):
    c = build_enhanced_model_configs(families)
    ext = set(c["baseline_ext"])
    added = {k: set(c[k]) - ext for k in ("mechsig_viral", "mechsig_immuno", "mechsig_endo")}
    assert added["mechsig_viral"].isdisjoint(added["mechsig_immuno"])
    assert added["mechsig_viral"].isdisjoint(added["mechsig_endo"])
    assert added["mechsig_immuno"].isdisjoint(added["mechsig_endo"])


def test_non_cluster_features_appear_in_mechsig_all_only(families):
    c = build_enhanced_model_configs(families)
    for col in ("f_ind_expl_w0_90_tryptase_ordered", "f_comp_td_multisystem_late"):
        assert col in c["mechsig_all"]
        for single in ("mechsig_viral", "mechsig_immuno", "mechsig_endo", "baseline_ext"):
            assert col not in c[single]


def test_refits_strip_exactly_one_family(families):
    c = build_enhanced_model_configs(families)
    for base in ("baseline_ext", "mechsig_all"):
        no_td = c[f"{base}_no_td"]
        assert not any(col.startswith("f_comp_td_") for col in no_td)
        assert set(no_td) == {col for col in c[base] if not col.startswith("f_comp_td_")}
        no_eng = c[f"{base}_no_eng"]
        assert not any(col.startswith("f_eng_") for col in no_eng)
        assert set(no_eng) == {col for col in c[base] if not col.startswith("f_eng_")}


def test_engagement_controls_are_in_every_configuration_from_baseline_ext_on(families):
    c = build_enhanced_model_configs(families)
    eng = set(families["engagement_controls"])
    for name in CONFIGS - {"baseline_antony"}:
        if name.endswith("_no_eng"):
            assert eng.isdisjoint(c[name])
        else:
            assert eng <= set(c[name])


def test_symptom_proxies_are_in_the_sensitivity_set_only(families):
    c = build_enhanced_model_configs(families)
    for name, cols in c.items():
        assert any(is_symptom_proxy(col) for col in cols) == (name == "mechsig_all_sym"), name
    assert c["mechsig_all_sym"] == c["mechsig_all"] + families["symptom_proxies"]
    with pytest.raises(ValueError):                    # a symptom proxy routed as a mechanism composite
        build_enhanced_model_configs({**families, "composites": ["f_comp_gi_endoscopy"]})


# ---------------------------------------------------------------- temporal composites and assembly

# One column per composite definition; a definition without any column is refused
TD_COLUMNS = ("f_lab_{w}_crp_abnormal_any", "f_ind_sym_{w}_resp_dx_any", "f_lab_{w}_ddimer_abnormal_any",
              "f_ind_enh_{w}_endo_pots_orthostatic", "f_ind_enh_{w}_immuno_new_rheum_dx",
              "f_ind_immuno_{w}_any_il6", "f_ind_enh_{w}_endo_dvt_pe", "f_ind_viral_{w}_any_cmv_dx")


def _window(label, **positive):
    """Two patients; ``positive`` names (without the window label) are 1 for patient 1."""
    cols = {c.format(w=label): [0, 0] for c in TD_COLUMNS}
    for c in TD_COLUMNS:
        if any(key in c for key in positive):
            cols[c.format(w=label)] = [1, 0]
    return pd.DataFrame({"person_id": [1, 2], **cols})


def _composites(windows, **kwargs):
    df = build_temporal_divergence_composites(windows, pd.DataFrame({"person_id": [1, 2]}), post_acute_days=30, **kwargs)
    return df.set_index("person_id")


def test_composites_use_only_sub_windows_inside_the_model_window():
    windows = {"w0_30": _window("w0_30", dvt_pe=1), "w30_60": _window("w30_60", dvt_pe=1),
               "w60_90": _window("w60_90", pots=1)}
    at_60_90 = _composites(windows, min_window_start_day=60, max_window_end_day=90)
    assert at_60_90.loc[1, "f_comp_td_unresolved_thrombosis"] == 0      # days 30-60 are outside
    assert at_60_90.loc[1, "f_comp_td_emerging_dysautonomia"] == 1
    at_0_60 = _composites(windows, min_window_start_day=0, max_window_end_day=60)
    assert at_0_60.loc[1, "f_comp_td_unresolved_thrombosis"] == 1
    assert at_0_60.loc[1, "f_comp_td_emerging_dysautonomia"] == 0
    at_0_90 = _composites(windows, min_window_start_day=0, max_window_end_day=90)
    assert at_0_90.loc[1, "f_comp_td_unresolved_thrombosis_n_windows"] == 1     # days 0-30 are not post-acute
    assert (_composites(windows, min_window_start_day=0, max_window_end_day=21) == 0).all().all()


def test_symptoms_do_not_count_in_the_multisystem_score():
    only_symptoms = _composites({"w30_60": _window("w30_60", resp_dx=1)})
    assert only_symptoms.loc[1, "f_comp_td_post_acute_respiratory"] == 1
    assert only_symptoms.loc[1, "f_comp_td_multisystem_late"] == 0
    three = _composites({"w30_60": _window("w30_60", dvt_pe=1, any_il6=1, any_cmv_dx=1)})
    assert three.loc[1, "f_comp_td_multisystem_late"] == 3


def test_missing_values_survive_the_assembly():
    p = [1, 2, 3]
    binary = pd.DataFrame({"person_id": [1], "f_ind_viral_w0_90_a": [1], "f_ind_immuno_w0_90_b": [0],
                           "f_ind_endo_w0_90_c": [0], "f_ind_expl_w0_90_d": [0], "f_ind_sym_w0_90_resp_dx_any": [1]})
    labs = pd.DataFrame({"person_id": [1, 2], "f_lab_w0_90_crp_peak": [12.0, np.nan], "f_lab_w0_90_crp_measured": [1, 0],
                         "f_lab_w0_90_crp_abnormal_any": [1, 0], "f_lab_w0_90_crp_abnormal_count": [1, 0]})
    cbc = pd.DataFrame({"person_id": [1], "f_cbc_w0_90_nlr_peak": [3.0]})
    comp = pd.DataFrame({"person_id": p, "f_comp_w0_90_cardiac_injury_score": [np.nan, 2.0, np.nan],
                         "f_comp_gi_endoscopy": [0, 1, 0]})
    df, ff = assemble_enhanced_feature_matrix(
        pd.DataFrame({"person_id": p, "f_age": [50, 60, 70]}), {"antony_demographics": ["f_age"]},
        {"w0_90": binary}, {"w0_90": labs}, {"w0_90": cbc}, composite_df=comp)
    df = df.set_index("person_id")
    assert df.f_lab_w0_90_crp_peak.isna().tolist() == [False, True, True]
    assert df.f_cbc_w0_90_nlr_peak.isna().tolist() == [False, True, True]
    assert df.f_comp_w0_90_cardiac_injury_score.isna().tolist() == [True, False, True]
    for flag in ("measured", "abnormal_any", "abnormal_count"):
        assert df[f"f_lab_w0_90_crp_{flag}"].tolist() == [1, 0, 0]
    assert df.f_ind_viral_w0_90_a.tolist() == [1, 0, 0]
    assert ff["symptom_proxies"] == ["f_ind_sym_w0_90_resp_dx_any", "f_comp_gi_endoscopy"]
    assert not [c for c in df.columns if c.endswith("_miss")]
    c = build_enhanced_model_configs(ff)
    assert set(c["mechsig_all_sym"]) == set(df.columns)
    assert set(c["mechsig_all_sym"]) - set(c["mechsig_all"]) == set(ff["symptom_proxies"])
