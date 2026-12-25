"""Feature definitions checked by running the extraction on a small synthetic OMOP database."""
import sys

import numpy as np
import pytest

from fake_omop import FakeOmop, cohort
from pasc.cohort.antony import compute_acute_window, upload_antony_cohort_temp
from pasc.config.paths import REPO_ROOT
from pasc.config.window import FEATURE_MAX_DAY
from pasc.features import antony, extended, signals
from pasc.features.enhanced import (
    CBC_SPECS, ENH_ENDO_INDICATOR_LIST, ENH_EXPLORATORY_INDICATOR_LIST, ENH_IMMUNO_INDICATOR_LIST,
    ENH_VIRAL_INDICATOR_LIST, NUMERIC_LAB_SPECS, SYMPTOM_PROXY_INDICATOR_LIST, EnhEndoIndicator,
    EnhImmunoIndicator, NumericLabSpec, SymptomProxyIndicator, _extract_gi_persistence, build_composite_features,
    extract_binary_signals_for_window, extract_cbc_indices, extract_numeric_labs,
    make_window_cohort, normalize_unit,
)
from pasc.features.indicators import (
    ENDO_INDICATOR_LIST, IMMUNO_INDICATOR_LIST, VIRAL_INDICATOR_LIST, ImmunoIndicator,
)
from pasc.features.retired import retired_conditions

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import check_diagnosis_names  # noqa: E402

LOINC_ID = {}


@pytest.fixture
def db():
    """Database with one concept per LOINC code of the laboratory analytes."""
    signals._CONCEPT_ID_CACHE.clear()      # concept lists are cached per process
    d = FakeOmop()
    codes = [c for spec in (*NUMERIC_LAB_SPECS.values(), *CBC_SPECS.values()) for c in spec.loinc_codes]
    for i, code in enumerate(dict.fromkeys(codes)):
        LOINC_ID[code] = 900_000 + i
        d.loinc(LOINC_ID[code], code)
    return d


def window(pids, start=0, end=90):
    return make_window_cohort(cohort(pids), start, end)


def by_person(df, col):
    return df.set_index("person_id")[col].to_dict()


def clinical(db, pids, discharge=None, end=90, start=0):
    """Upload the clinical cohort as the main script does; returns the cursor and the cohort."""
    cur = db.cursor()
    c = compute_acute_window(cohort(pids, discharge), acute_days=end, window_start=start, max_end_day=FEATURE_MAX_DAY)
    upload_antony_cohort_temp(cur, c)
    return cur, c


# ---------------------------------------------------------------- every query runs

def test_every_indicator_query_runs(db):
    cur = db.cursor()
    for prefix, lst in (("viral", VIRAL_INDICATOR_LIST), ("immuno", IMMUNO_INDICATOR_LIST),
                        ("endo", ENDO_INDICATOR_LIST), ("enh_viral", ENH_VIRAL_INDICATOR_LIST),
                        ("enh_immuno", ENH_IMMUNO_INDICATOR_LIST), ("enh_endo", ENH_ENDO_INDICATOR_LIST),
                        ("expl", ENH_EXPLORATORY_INDICATOR_LIST), ("sym", SYMPTOM_PROXY_INDICATOR_LIST)):
        df = extract_binary_signals_for_window(cur, window([1, 2]), lst, prefix, "w0_90")
        cols = [c for c in df.columns if c.startswith("f_ind_")]
        assert len(cols) == len(lst) and (df[cols] == 0).all().all()


def test_a_failing_query_stops_the_extraction(db):
    db.sql.execute("DROP TABLE CDMPHI.condition_occurrence")
    with pytest.raises(Exception):
        extract_binary_signals_for_window(db.cursor(), window([1]), [ImmunoIndicator.PNEUMONIA_DX], "immuno", "w0_90")


# ---------------------------------------------------------------- mechanism indicators

def test_new_diagnosis_and_new_drug_exclude_earlier_records(db):
    arthritis, methotrexate = 80809, 1305058
    db.concept(arthritis, "Rheumatoid arthritis", "Condition")
    db.concept(methotrexate, "methotrexate", "Drug", vocabulary="RxNorm", cls="Ingredient")
    for pid, days in {1: [10], 2: [-400, 10], 3: [0], 4: [-1], 5: [95]}.items():
        for d in days:
            db.condition(pid, arthritis, d)
            db.drug(pid, methotrexate, d)
    lst = [EnhImmunoIndicator.NEW_RHEUM_DX, EnhImmunoIndicator.DMARD_INITIATION]
    df = extract_binary_signals_for_window(db.cursor(), window([1, 2, 3, 4, 5]), lst, "enh_immuno", "w0_90")
    want = {1: 1, 2: 0, 3: 1, 4: 0, 5: 0}
    assert by_person(df, "f_ind_enh_w0_90_immuno_new_rheum_dx") == want
    assert by_person(df, "f_ind_enh_w0_90_immuno_dmard_initiation") == want
    # "new" refers to the index date, not to the start of a late window
    late = extract_binary_signals_for_window(db.cursor(), window([1, 2], 60, 90), lst, "enh_immuno", "w60_90")
    assert late.filter(like="f_ind_").to_numpy().sum() == 0
    db.condition(6, arthritis, 40), db.condition(6, arthritis, 70)
    late = extract_binary_signals_for_window(db.cursor(), window([6], 60, 90), lst, "enh_immuno", "w60_90")
    assert by_person(late, "f_ind_enh_w60_90_immuno_new_rheum_dx") == {6: 1}


def test_persistent_crp_is_above_ten_whatever_the_reference_range(db):
    crp = LOINC_ID["1988-5"]
    for pid, values in {1: (11, 12), 2: (9, 9), 3: (10, 10), 4: (50, 3)}.items():
        db.lab(pid, crp, 1, values[0], "mg/L", range_high=5)
        db.lab(pid, crp, 40, values[1], "mg/L", range_high=5)
    df = extract_binary_signals_for_window(db.cursor(), window([1, 2, 3, 4]), [ImmunoIndicator.PERSISTENT_CRP],
                                           "immuno", "w0_90")
    assert by_person(df, "f_ind_immuno_w0_90_persistent_crp") == {1: 1, 2: 0, 3: 0, 4: 0}


def test_covid_pneumonia_is_not_an_additional_pneumonia(db):
    pneumonia, covid_pneumonia, bacterial = 255848, 3661408, 257315
    db.concept(pneumonia, "Pneumonia", "Condition")
    db.concept(covid_pneumonia, "Pneumonia caused by SARS-CoV-2", "Condition", below=(pneumonia,))
    db.concept(bacterial, "Bacterial pneumonia", "Condition", below=(pneumonia,))
    db.condition(1, covid_pneumonia, 5), db.condition(2, bacterial, 5), db.condition(3, pneumonia, 5)
    df = extract_binary_signals_for_window(db.cursor(), window([1, 2, 3]), [ImmunoIndicator.PNEUMONIA_DX],
                                           "immuno", "w0_90")
    assert by_person(df, "f_ind_immuno_w0_90_pneumonia_dx") == {1: 0, 2: 1, 3: 1}


# ---------------------------------------------------------------- laboratory values

def test_troponin_is_the_ratio_to_the_upper_limit_of_each_assay(db):
    conventional, high_sensitivity, bnp = (LOINC_ID[c] for c in ("10839-9", "89579-7", "33762-6"))
    db.lab(1, conventional, 1, 0.08, "ng/mL")
    db.lab(2, high_sensitivity, 1, 28, "ng/L")
    db.lab(3, 0, 1, 7, "ng/L", source="HS-Troponin I")          # no concept, found by its source name
    db.lab(4, conventional, 1, 0.04, "ng/mL")                     # at the limit: not abnormal
    db.lab(5, high_sensitivity, 1, 14, "ng/L"), db.lab(5, bnp, 1, 500, "pg/mL")
    cur, w = db.cursor(), window([1, 2, 3, 4, 5, 6])
    labs = extract_numeric_labs(cur, w, NUMERIC_LAB_SPECS, "w0_90")
    peak = by_person(labs, "f_lab_w0_90_troponin_peak")
    assert [round(peak[p], 6) for p in (1, 2, 3, 4)] == [2.0, 2.0, 0.5, 1.0] and np.isnan(peak[6])
    assert by_person(labs, "f_lab_w0_90_troponin_abnormal_any") == {1: 1, 2: 1, 3: 0, 4: 0, 5: 0, 6: 0}
    comp = build_composite_features(cur, cohort([1, 2, 3, 4, 5, 6]), {"w0_90": labs}, {}, gi_window=(0, 90))
    score = by_person(comp, "f_comp_w0_90_cardiac_injury_score")
    assert round(score[1], 6) == 2.0 and score[5] == 4.0 and np.isnan(score[6])


def test_units_are_converted_or_dropped(db, capsys):
    crp, platelets, inr = LOINC_ID["1988-5"], LOINC_ID["777-3"], LOINC_ID["6301-6"]
    db.lab(1, crp, 1, 2, "mg/dL")                                 # -> 20 mg/L
    db.lab(2, crp, 1, 2, "furlongs")                              # unknown unit
    db.lab(3, crp, 1, 2, None)                                    # no unit, value fits
    db.lab(4, platelets, 1, 210, "K/uL"), db.lab(5, platelets, 1, 210000, "/uL"), db.lab(6, platelets, 1, 210000, None)
    db.lab(7, inr, 1, 1.2, None)
    labs = extract_numeric_labs(db.cursor(), window(range(1, 8)), NUMERIC_LAB_SPECS, "w0_90")
    crp_peak, plt_peak = by_person(labs, "f_lab_w0_90_crp_peak"), by_person(labs, "f_lab_w0_90_platelets_peak")
    assert crp_peak[1] == 20 and np.isnan(crp_peak[2]) and crp_peak[3] == 2
    assert plt_peak[4] == 210 and plt_peak[5] == 210 and np.isnan(plt_peak[6])
    assert by_person(labs, "f_lab_w0_90_crp_measured")[2] == 0   # a dropped result does not count as measured
    assert by_person(labs, "f_lab_w0_90_pt_inr_abnormal_any")[7] == 1
    assert "<11 of 7" in capsys.readouterr().out
    assert normalize_unit("X10E3/ \u00b5L") == "x10e3/ul" and normalize_unit(np.nan) == ""


def test_percentages_do_not_enter_the_blood_counts(db):
    neut, lymph = LOINC_ID["751-8"], LOINC_ID["731-0"]
    db.lab(1, neut, 1, 4.0, "K/uL"), db.lab(1, lymph, 1, 2.0, "K/uL")
    db.lab(2, neut, 1, 60, "%"), db.lab(2, lymph, 1, 30, "%")
    nlr = by_person(extract_cbc_indices(db.cursor(), window([1, 2]), "w0_90"), "f_cbc_w0_90_nlr_peak")
    assert nlr[1] == 2.0 and np.isnan(nlr[2])


def test_last_value_of_a_day_follows_time_then_record_number(db):
    crp = LOINC_ID["1988-5"]
    db.lab(1, crp, 5, 30, "mg/L", time="15:00:00"), db.lab(1, crp, 5, 5, "mg/L", time="08:00:00")     # latest time
    db.lab(2, crp, 5, 30, "mg/L", time="08:00:00"), db.lab(2, crp, 5, 5, "mg/L", time="08:00:00")     # equal times
    db.lab(3, crp, 5, 30, "mg/L", time="15:00:00"), db.lab(3, crp, 5, 5, "mg/L")                      # one time missing
    db.lab(4, crp, 6, 7, "mg/L", time="01:00:00"), db.lab(4, crp, 5, 30, "mg/L", time="23:00:00")     # the date comes first
    expected = {1: 30, 2: 5, 3: 5, 4: 7}
    for order in ("measurement_id", "measurement_id DESC"):       # the row order of the database must not matter
        db.sql.execute(f"CREATE TABLE CDMPHI.m2 AS SELECT * FROM CDMPHI.measurement ORDER BY {order}")
        db.sql.execute("DELETE FROM CDMPHI.measurement")
        db.sql.execute("INSERT INTO CDMPHI.measurement SELECT * FROM CDMPHI.m2")
        db.sql.execute("DROP TABLE CDMPHI.m2")
        labs = extract_numeric_labs(db.cursor(), window([1, 2, 3, 4]), NUMERIC_LAB_SPECS, "w0_90")
        assert by_person(labs, "f_lab_w0_90_crp_last") == expected


def test_persistent_positivity_with_both_results_on_one_day(db):
    pos, neg, pcr = 45877985, 45880296, 706163
    db.concept(pcr, "SARS-CoV-2 RNA", "Measurement", vocabulary="LOINC")
    results = {
        1: [(25, pos, "09:00:00"), (25, neg, "12:00:00")],        # positive first
        2: [(25, neg, "09:00:00"), (25, pos, "12:00:00")],        # negative first
        3: [(25, pos, "09:00:00"), (25, neg, "09:00:00")],        # equal times: the negative counts first
        4: [(25, pos, "09:00:00"), (25, neg, "00:00:00")],        # one time missing: the negative counts first
        5: [(5, pos, "09:00:00"), (25, pos, "00:00:00")],
        6: [(5, pos, "09:00:00"), (5, neg, "12:00:00"), (25, pos, "09:00:00")],
    }
    for pid, rows in results.items():
        for on, answer, time in rows:
            db.lab(pid, pcr, on, answer=answer, time=time)
    out = extract_binary_signals_for_window(db.cursor(), window(results), VIRAL_INDICATOR_LIST, "viral", "w0_90")
    flagged = lambda name: {p for p, v in by_person(out, f"f_ind_viral_w0_90_persistent_pos_sars_cov2_{name}").items() if v}
    assert flagged("strict") == flagged("14d") == {1, 5}
    assert flagged("any") == {5}


def test_missing_analyte_concept_stops_the_extraction(db):
    spec = NumericLabSpec("x", NUMERIC_LAB_SPECS["crp"].assays)
    db.sql.execute("DELETE FROM CDMPHI.concept")
    with pytest.raises(ValueError):
        extract_numeric_labs(db.cursor(), window([1]), {"x": spec}, "w0_90")


def test_gastrointestinal_procedures(db):
    names = {1: "Esophagogastroduodenoscopy, flexible, transoral; with biopsy, single or multiple",
             2: "Nasal/sinus endoscopy, surgical; with biopsy, polypectomy or debridement",
             3: "Ultrasonic guidance for needle placement (eg, biopsy, aspiration), imaging supervision",
             4: "Colonoscopy", 5: "Endoscopy, surgical, including video-assisted harvest of vein(s)"}
    for pid, name in names.items():
        db.concept(700 + pid, name, "Procedure")
        db.procedure(pid, 700 + pid, 5)
    df = build_composite_features(db.cursor(), cohort(names), {}, {}, gi_window=(0, 90))
    assert by_person(df, "f_comp_gi_endoscopy") == {1: 1, 2: 0, 3: 0, 4: 1, 5: 0}
    assert by_person(df, "f_comp_gi_biopsy") == {1: 1, 2: 0, 3: 0, 4: 0, 5: 0}


# ---------------------------------------------------------------- clinical features

def test_no_clinical_record_after_day_90(db):
    dyspnea, remdesivir, spo2, vent = 312437, 37499271, extended.SPO2_MEAS_CONCEPT_ID, extended.VENT_MODE_OBS_CONCEPT_ID
    db.concept(dyspnea, "Dyspnea", "Condition")
    db.concept(remdesivir, "remdesivir", "Drug", vocabulary="RxNorm", cls="Ingredient")
    db.loinc(910_001, extended.SARS_COV2_AB_LOINCS[0])
    db.insert("care_site", care_site_id=1, care_site_name="MICU")
    for pid, d in ((1, 100), (2, 80)):                            # both in hospital until day 120
        db.visit(pid, 1, 120, site=2)
        db.condition(pid, dyspnea, d), db.drug(pid, remdesivir, d), db.lab(pid, spo2, d, 80)
        db.observe(pid, vent, d)
        db.lab(pid, 910_001, d, answer=45884084)
    db.visit(1, 95, 110, site=1)                                  # admitted to intensive care after day 90
    cur, c = clinical(db, [1, 2], discharge={1: 120, 2: 120})
    assert ((c.acute_end - c.covid_index_date).dt.days == 90).all()
    severity = extended.extract_ext_acute_severity(cur).set_index("person_id")
    assert list(severity.f_ext_spo2_any) == [0, 1] and list(severity.f_ext_vent_any) == [0, 1]
    assert list(severity.f_ext_los_max) == [90, 90] and list(severity.f_ext_icu_site_kw) == [0, 0]
    assert list(severity.f_ext_n_admissions) == [1, 1]
    treatment = antony.extract_treatment_measures(cur).set_index("person_id")
    assert list(treatment.f_tx_los) == [90, 90] and list(treatment.f_tx_remdesivir) == [0, 1]
    assert list(treatment.f_tx_imv) == [0, 1]
    assert by_person(extended.extract_ext_serology(cur), "f_ext_sars_cov2_ab_ever_positive") == {1: 0, 2: 1}
    drugs = antony.extract_acute_drugs(cur)
    assert by_person(drugs, "f_drug_remdesivir") == {1: 0, 2: 1}


def test_short_stays_and_the_cohort_build_are_not_affected_by_the_limit():
    c = compute_acute_window(cohort([1, 2], {2: 120}), acute_days=21)
    assert list((c.acute_end - c.covid_index_date).dt.days) == [21, 120]
    c = compute_acute_window(cohort([1, 2], {2: 40}), acute_days=21, max_end_day=90)
    assert list((c.acute_end - c.covid_index_date).dt.days) == [21, 40]


def test_icu_is_matched_as_a_whole_word(db):
    sites = {1: "North 1 (SICU)", 2: "Occupational health", 3: "A_ICU_B", 4: "Difficulty clinic",
             5: "South 2 (CCU)", 6: "Pediatric Intensive Care", 7: "Critical care unit"}
    for pid, name in sites.items():
        db.insert("care_site", care_site_id=pid, care_site_name=name)
        db.visit(pid, 1, 3, site=pid)
    cur, _ = clinical(db, sites)
    icu = by_person(extended.extract_ext_acute_severity(cur), "f_ext_icu_site_kw")
    assert icu == {1: 1, 2: 0, 3: 1, 4: 0, 5: 1, 6: 1, 7: 1}


def test_smoking_and_alcohol_mean_current_use(db):
    status, tobacco, alcohol = 761009, 4062492, 37016963
    daily, never, former, not_asked, yes = 42709996, 4144272, 4310250, 46273465, 4005823
    db.observe(1, status, -10, daily)
    db.observe(2, status, -10, never)
    db.observe(3, status, -100, daily), db.observe(3, status, -10, former)       # stopped
    db.observe(4, status, -100, former), db.observe(4, status, -10, daily)       # started again
    db.observe(5, status, -100, daily), db.observe(5, status, -10, not_asked)    # last informative status counts
    db.observe(6, status, 5, daily)                                              # after the index date
    db.observe(7, tobacco, -10, yes), db.observe(7, status, -10, former)         # same day: smoking status first
    db.observe(1, alcohol, -10, 45766930), db.observe(2, alcohol, -10, 37204556), db.observe(3, alcohol, -10, 40298649)
    cur, _ = clinical(db, range(1, 9))
    df = extended.extract_ext_bmi_bp_lifestyle(cur)
    assert len(df) == 8
    assert by_person(df, "f_ext_smoking_any") == {1: 1, 2: 0, 3: 0, 4: 1, 5: 1, 6: 0, 7: 0, 8: 0}
    assert by_person(df, "f_ext_alcohol_any") == {1: 1, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0}


def test_only_covid_vaccines_since_the_first_vaccination_count(db):
    db.concept(724907, "SARS-COV-2 (COVID-19) vaccine, mRNA", "Drug", vocabulary="CVX")
    db.drug(1, 0, -5, "COVID-19 PFIZER BIVALENT (12 YEARS AND OLDER)")
    db.drug(2, 0, -5, "PNEUMOCOCCAL VACCINE (PFIZER)")
    db.drug(3, 724907, -5, "x")
    db.drug(4, 724907, -90, "x")                                  # before 14 December 2020
    db.drug(5, 0, -5, "JOHNSON AND JOHNSON COVID-19 VACCINE EUA")
    db.drug(6, 0, 5, "COVID-19 VACCINE")                          # after the index date
    db.drug(7, 0, -5, "JOHNSON BABY SHAMPOO")
    cur, _ = clinical(db, range(1, 8))
    df = extended.extract_ext_vaccination(cur)
    assert by_person(df, "f_ext_vax_any") == {1: 1, 2: 0, 3: 1, 4: 0, 5: 1, 6: 0, 7: 0}
    assert by_person(df, "f_ext_vax_mrna_any") == {1: 1, 2: 0, 3: 1, 4: 0, 5: 0, 6: 0, 7: 0}
    assert by_person(df, "f_ext_vax_vector_any") == {1: 0, 2: 0, 3: 0, 4: 0, 5: 1, 6: 0, 7: 0}


def test_serology_period_uses_the_first_positive_result(db):
    db.loinc(910_001, "94563-4")
    positive, negative = 45884084, 45878583
    db.lab(1, 910_001, -300, answer=negative), db.lab(1, 910_001, 5, answer=positive)   # May 2020, March 2021
    db.lab(2, 910_001, 5, answer=negative)
    db.lab(3, 910_001, 5, 12.5)
    cur, _ = clinical(db, [1, 2, 3, 4])
    df = extended.extract_ext_serology(cur).set_index("person_id")
    assert list(df.columns) == [f"f_ext_sars_cov2_ab_{c}" for c in
                                ("ever_positive", "ever_negative", "wave_at_first_positive", "n_tests",
                                 "n_titer_measurements")]
    assert list(df.loc[1]) == [1, 1, 2, 2, 0] and list(df.loc[2]) == [0, 1, 0, 1, 0]
    assert list(df.loc[3]) == [0, 0, 0, 0, 1] and list(df.loc[4]) == [0] * 5


def test_additional_symptoms(db):
    for cid, name, below in ((315078, "Palpitations", ()), (77670, "Chest pain", ()), (436962, "Insomnia", (435524,)),
                             (442588, "Obstructive sleep apnea syndrome", (435524,)), (444070, "Tachycardia", ()),
                             (313217, "Atrial fibrillation", (444070,)), (443432, "Impaired cognition", ()),
                             (4182210, "Dementia", (443432,))):
        db.concept(cid, name, "Condition", below=below)
    cases = {1: 315078, 2: 77670, 3: 436962, 4: 442588, 5: 444070, 6: 313217, 7: 443432, 8: 4182210}
    for pid, cid in cases.items():
        db.condition(pid, cid, 3)
    cur, _ = clinical(db, cases)
    df = extended.extract_ext_additional_symptoms(cur).set_index("person_id")
    hits = {c.replace("f_ext_sym_", ""): list(df.index[df[c] == 1]) for c in df.columns}
    assert hits == {"palpitations": [1], "neurocog": [7], "insomnia": [3], "tachycardia": [5]}


def test_symptom_corrections_of_the_omop2obo_mapping(db):
    from pasc.features.omop2obo import HPO_ALL_SYMPTOM_TERMS as HPO
    for cid, name, below in ((312437, "Dyspnea", ()), (317009, "Asthma", ()), (31967, "Nausea", ()),
                             (441408, "Vomiting", ()), (27674, "Nausea and vomiting", (31967, 441408)),
                             (26727, "Hematemesis", (441408,)), (442752, "Muscle pain", ()),
                             (315558, "Intermittent claudication", ()), (4289517, "Loss of taste", ()),
                             (4272240, "Malaise", ()), (259153, "Pain in throat", ()), (4147326, "Sore throat", ())):
        db.concept(cid, name, "Condition", below=below)
    mapping = {317009: {HPO["f_sym_hpo_dyspnea"]}, 442752: {HPO["f_sym_hpo_myalgia"]},
               315558: {HPO["f_sym_hpo_myalgia"]}, 254761: {HPO["f_sym_hpo_cough"]}}
    cases = dict(enumerate((312437, 317009, 27674, 26727, 442752, 315558, 259153, 254761), 1))
    for pid, cid in cases.items():
        db.condition(pid, cid, 3)
    cur, _ = clinical(db, cases)
    df = antony.extract_acute_symptoms_hpo(cur, mapping).set_index("person_id")
    assert set(df.columns) == set(HPO)
    hits = {c.replace("f_sym_hpo_", ""): list(df.index[df[c] == 1]) for c in df.columns if df[c].any()}
    assert hits == {"dyspnea": [1], "nausea": [3], "vomiting": [3], "myalgia": [5], "sore_throat": [7], "cough": [8]}


def test_complete_clinical_matrix_is_built(db):
    """The orchestrator runs every clinical query and returns one row per patient."""
    for ids, _ in antony.SYMPTOM_SNOMED_OVERRIDES.values():
        for cid in ids:
            db.concept(cid, "symptom", "Condition")
    db.concept(80809, "Rheumatoid arthritis", "Condition")
    db.concept(442793, "Complication due to diabetes mellitus", "Condition", below=(201820,))
    db.concept(201820, "Diabetes mellitus", "Condition")
    db.condition(1, 442793, -5), db.condition(2, 201820, -5), db.condition(3, 80809, -5)
    db.concept(1, "drug x", "Drug", vocabulary="RxNorm", cls="Ingredient"), db.drug(1, 1, 5)
    db.visit(1, -30, -29), db.visit(1, 2, 3)
    cur, c = clinical(db, [1, 2, 3])
    df, families = extended.build_combined_feature_matrix(cur, c, include_mechanistic=False)
    assert len(df) == 3 and families["engagement_controls"] == ["f_eng_n_encounters_pre_index_1y"]
    assert list(df.f_eng_n_encounters_pre_index_1y) == [1, 0, 0]
    assert list(df.f_comor_diabetes_complicated) == [1, 0, 0] and list(df.f_comor_diabetes_uncomplicated) == [0, 1, 0]
    assert list(df.f_comor_rheumatic) == [0, 0, 1]
    assert not [c for c in df.columns if "titer_log" in c or "anti_n" in c or "anti_s" in c or "immunoprofile" in c
                or "insurance" in c or "has_pcp" in c]


# ---------------------------------------------------------------- diagnosis hierarchy and retired concepts

def comorbidities(db, pids):
    return antony.extract_comorbidities(clinical(db, pids)[0])


def test_retired_diagnoses_are_found_by_replacement_and_by_the_list(db):
    db.concept(201820, "Diabetes mellitus", "Condition")
    db.concept(201826, "Type 2 diabetes mellitus", "Condition", below=(201820,))
    db.concept(442793, "Complication due to diabetes mellitus", "Condition")
    db.concept(443392, "Malignant neoplastic disease", "Condition")
    db.concept(432851, "Metastatic malignant neoplasm", "Condition", below=(443392,))
    db.concept(7_000_001, "History of event", "Observation", below=(443392,))
    db.retired(4193704, "Type 2 diabetes mellitus without complication")           # in the list
    db.retired(4198296, "Type 2 diabetes mellitus with neuropathic arthropathy")   # in the list, a complication
    db.retired(78097, "Metastatic malignant neoplasm to bone")                     # in the list
    db.retired(7_000_002, "Old name of a cancer", maps_to=432851)                  # official replacement
    db.retired(7_000_003, "H/O: cancer", maps_to=7_000_001)                        # replacement is no diagnosis
    db.retired(7_000_004, "Retired without any replacement")
    for pid, cid in {1: 4193704, 2: 4198296, 3: 78097, 4: 7_000_002, 5: 7_000_003, 6: 7_000_004, 7: 201826}.items():
        db.condition(pid, cid, -10)
    cur, _ = clinical(db, range(1, 8))
    df = antony.extract_comorbidities(cur)
    assert len(df) == 7                    # creating the table of retired concepts keeps the uploaded cohort
    ones = lambda col: {p for p, v in by_person(df, col).items() if v}
    assert ones("f_comor_diabetes_uncomplicated") == {1, 7}
    assert ones("f_comor_diabetes_complicated") == {2}
    assert ones("f_comor_cancer") == {3, 4}


def test_retired_diagnoses_enter_indicators_and_their_exclusions(db):
    pneumonia, covid = 255848, 3661408
    db.concept(pneumonia, "Pneumonia", "Condition")
    db.concept(75650, "Proteinuria", "Condition")
    db.concept(200219, "Abdominal pain", "Condition")
    db.concept(194696, "Dysmenorrhea", "Condition", below=(200219,))
    db.concept(covid, "Pneumonia caused by SARS-CoV-2", "Condition", below=(pneumonia,))
    db.retired(443410, "Infective pneumonia")
    db.retired(4056481, "Isolated proteinuria with specified morphological lesion")
    db.retired(7_000_010, "Old name of menstrual pain", maps_to=194696)
    db.retired(7_000_011, "Old name of abdominal pain", maps_to=200219)
    db.condition(1, 443410, 5), db.condition(2, 4056481, 5), db.condition(3, 7_000_010, 5), db.condition(4, 7_000_011, 5)
    run = lambda ind, prefix: extract_binary_signals_for_window(db.cursor(), window([1, 2, 3, 4]), [ind], prefix, "w0_90")
    hits = lambda df: {p for p, v in df.set_index("person_id").filter(like="f_ind_").iloc[:, 0].items() if v}
    assert hits(run(ImmunoIndicator.PNEUMONIA_DX, "immuno")) == {1}
    assert hits(run(EnhEndoIndicator.PROTEINURIA_DX, "enh_endo")) == {2}
    assert hits(run(SymptomProxyIndicator.GI_DX_ANY, "sym")) == {4}


def test_drug_and_procedure_queries_do_not_use_the_retired_diagnoses():
    for ind in (*ENH_ENDO_INDICATOR_LIST, *IMMUNO_INDICATOR_LIST, *ENH_IMMUNO_INDICATOR_LIST, *ENDO_INDICATOR_LIST):
        assert ("retired" in signals._hierarchy(FakeOmop().cursor(), ind.value.table)) == ind.value.table.endswith(
            "condition_occurrence")


def test_comorbidities_with_more_than_one_ancestor(db):
    cases = {   # column: concept that is not below the first ancestor
        "f_comor_cad": 317576, "f_comor_obesity": 4215968, "f_comor_cerebrovascular": 443454,
        "f_comor_hypertension": 442604, "f_comor_pvd": 442774, "f_comor_chronic_pulm": 255841,
        "f_comor_depression": 3656234, "f_comor_hemiplegia": 374914,
    }
    for pid, cid in enumerate(cases.values(), 1):
        db.concept(cid, f"concept {cid}", "Condition"), db.condition(pid, cid, -1)
    df = comorbidities(db, range(1, 9)).set_index("person_id")
    for pid, col in enumerate(cases, 1):
        assert df.index[df[col] == 1].tolist() == [pid], col


def test_traumatic_bleeding_is_not_a_cerebrovascular_disease(db):
    db.concept(376713, "Cerebral hemorrhage", "Condition")
    db.concept(42872427, "Cerebral hemorrhage due to trauma", "Condition", below=(376713,))
    db.condition(1, 376713, -1), db.condition(2, 42872427, -1), db.condition(3, 376713, -1), db.condition(3, 42872427, -1)
    assert by_person(comorbidities(db, [1, 2, 3]), "f_comor_cerebrovascular") == {1: 1, 2: 0, 3: 1}


def test_jaw_and_venous_claudication_are_not_peripheral_vascular_disease(db):
    db.concept(442774, "Intermittent claudication", "Condition")
    db.concept(36712806, "Intermittent claudication of right lower limb", "Condition", below=(442774,))
    db.concept(4186213, "Jaw claudication", "Condition", below=(442774,))
    db.concept(4316222, "Venous intermittent claudication", "Condition", below=(442774,))
    for pid, cid in enumerate((442774, 36712806, 4186213, 4316222), 1):
        db.condition(pid, cid, -1)
    assert by_person(comorbidities(db, [1, 2, 3, 4]), "f_comor_pvd") == {1: 1, 2: 1, 3: 0, 4: 0}


def test_arterial_thrombosis_excludes_type_2_infarction_by_source_name(db):
    db.concept(4329847, "Myocardial infarction", "Condition"), db.concept(443454, "Cerebral infarction", "Condition")
    for pid, (cid, name) in enumerate([
            (4329847, "Myocardial infarction"), (4329847, "Myocardial infarction type 2"),
            (4329847, "Type 2 MI (myocardial infarction)"), (4329847, None),
            (443454, "Cerebral infarction, type 2 diabetes")], 1):
        db.condition(pid, cid, 5, source=name)
    df = extract_binary_signals_for_window(db.cursor(), window(range(1, 6)), [EnhEndoIndicator.ARTERIAL_THROMBOSIS],
                                           "enh_endo", "w0_90")
    assert by_person(df, "f_ind_enh_w0_90_endo_arterial_thrombosis") == {1: 1, 2: 0, 3: 0, 4: 1, 5: 1}


def test_arrhythmia_includes_ventricular_tachycardia_and_the_loinc_answer(db):
    db.concept(4103295, "Ventricular tachycardia", "Condition"), db.condition(1, 4103295, 5), db.condition(3, 45877319, 5)
    df = extract_binary_signals_for_window(db.cursor(), window([1, 2, 3]), [EnhEndoIndicator.ARRHYTHMIA_DX], "enh_endo", "w0_90")
    assert by_person(df, "f_ind_enh_w0_90_endo_arrhythmia_dx") == {1: 1, 2: 0, 3: 1}


def test_nausea_alone_and_vomiting_alone_are_gastrointestinal_symptoms(db):
    db.concept(31967, "Nausea", "Condition"), db.concept(441408, "Vomiting", "Condition")
    db.concept(27674, "Nausea and vomiting", "Condition", below=(31967, 441408))
    db.concept(26727, "Hematemesis", "Condition", below=(441408,))
    for pid, cid in {1: 31967, 2: 441408, 3: 27674, 4: 26727}.items():
        db.condition(pid, cid, 40)
    want = {1: 1, 2: 1, 3: 1, 4: 0}
    gi = _extract_gi_persistence(db.cursor(), cohort([1, 2, 3, 4]), 0, 90)
    assert by_person(gi, "f_comp_gi_nausea_vomiting") == want
    df = extract_binary_signals_for_window(db.cursor(), window([1, 2, 3, 4]), [SymptomProxyIndicator.GI_DX_ANY], "sym", "w0_90")
    assert by_person(df, "f_ind_sym_w0_90_gi_dx_any") == want


def test_menstrual_pain_is_not_a_gastrointestinal_symptom(db):
    db.concept(200219, "Abdominal pain", "Condition"), db.concept(194696, "Dysmenorrhea", "Condition", below=(200219,))
    db.condition(1, 200219, 40), db.condition(2, 194696, 40)
    gi = _extract_gi_persistence(db.cursor(), cohort([1, 2]), 0, 90)
    assert by_person(gi, "f_comp_gi_abdominal_pain") == {1: 1, 2: 0}


def test_name_search_lists_what_the_features_miss(db, tmp_path):
    db.concept(443392, "Malignant neoplastic disease", "Condition")
    db.concept(255848, "Pneumonia", "Condition")
    db.concept(7_000_020, "Carcinoma without a place in the hierarchy", "Condition")
    db.concept(7_000_021, "Family history of cancer", "Condition")
    db.retired(78097, "Metastatic malignant neoplasm to bone"), db.concept(432851, "x", "Condition", below=(443392,))
    for cid in (443392, 255848, 7_000_020, 7_000_021, 78097):
        db.condition(1, cid, -5)
    out = check_diagnosis_names.run(db.cursor(), tmp_path / "names.csv")
    assert out[["feature", "concept_id", "patients"]].values.tolist() == [["f_comor_cancer", 7_000_020, "<11"]]


def test_retired_list_is_complete_and_has_no_duplicates():
    rows = retired_conditions()
    assert len({r[0] for r in rows}) == len(rows) and all(all(r) for r in rows)
    assert not {r[0] for r in rows} & {r[2] for r in rows}      # nothing stands for another retired concept
