"""
Unified feature extraction: Antony et al. families A-E, extended covariates, engagement controls, mechanism indicators.

Wraps three layers:
  1. Antony baseline (families A-E) via antony_features.py functions (unchanged)
  2. Extended baseline features (BMI/BP/lifestyle, acute severity, variant wave,
     vaccination, additional symptoms, has_documented_covid flag) — new SQL
     referencing '#antony_cohort' temp table
  3. Mechanistic signals via mech_signals_common.build_signals (unchanged)

Does NOT modify any existing modules.
"""

import pandas as pd

from pasc.features.antony import (
    extract_comorbidities,
    extract_acute_symptoms,
    extract_acute_symptoms_hpo,
    extract_acute_drugs,
    extract_demographics,
    extract_treatment_measures,
    _fetch_df,
)
from pasc.features.signals import prepare_temp_cohort, build_signals
from pasc.features.indicators import (
    VIRAL_INDICATOR_LIST,
    IMMUNO_INDICATOR_LIST,
    ENDO_INDICATOR_LIST,
)

from pasc.features.retired import condition_ancestor
from pasc.config.window import FEATURE_MAX_DAY
from pasc.config.omop import CDM_SCHEMA  # OMOP schema name; set OMOP_CDM_SCHEMA to override

# Concept IDs (from feature_engineering.py — duplicated here to avoid modifying it)
BMI_CONCEPT_ID = 3038553
SBP_CONCEPT_ID = 3004249
DBP_CONCEPT_ID = 3012888
SPO2_MEAS_CONCEPT_ID = 3013502
VENT_MODE_OBS_CONCEPT_ID = 3004921
ICU_OBS_CONCEPT_ID = 1259883
ICU_MEAS_CONCEPT_ID = 706367
INPATIENT_VISIT_CONCEPT_IDS = (9201, 262)

# Smoking and alcohol: structured social-history fields and their answers.  Only the
# most recent informative answer on or before the index date counts.  "Not asked",
# "never assessed", "unknown" and "smoker, current status unknown" (4298794) are not
# informative.  Names are the OMOP concept names; answers in quotation marks are the
# source answers behind non-standard concepts.
SMOKING_STATUS_FIELDS = (
    761009,    # Smoking assessment
    4062492,   # Tobacco usage screening (used only if there is no smoking assessment that day)
)
SMOKING_CURRENT_ANSWERS = (
    42709996,  # Smokes tobacco daily
    37395605,  # "Current some day smoker"
    762498,    # Light tobacco smoker
    762499,    # Heavy tobacco smoker
    4005823,   # Tobacco user
)
SMOKING_NOT_CURRENT_ANSWERS = (
    4144272,   # Never smoked tobacco
    45765920,  # "Never" (tobacco user)
    4310250,   # Ex-smoker
    4052032,   # Stopped smoking
    4184633,   # Passive smoker
)
ALCOHOL_STATUS_FIELDS = (37016963,)        # Assessment of alcohol use
ALCOHOL_CURRENT_ANSWERS = (45766930,)      # Admits alcohol use ("Yes")
ALCOHOL_NOT_CURRENT_ANSWERS = (
    45772705,  # "No"
    40298649,  # "Not currently"
    37204556,  # "Never"
)

COVID_VAX_ANY_CVX = [
    724907, 724906, 702866, 702678, 724904, 702676, 724905,
    702664, 702672, 702679, 702677, 702666, 905420
]
COVID_VAX_MRNA_CVX = [724907, 724906, 702678, 702676, 702677, 905420]
COVID_VAX_VECTOR_CVX = [702866, 724905]
# First COVID-19 vaccination in the United States outside of trials
COVID_VAX_FIRST_DATE = "2020-12-14"
# A source name counts as COVID-19 vaccine if it contains "covid" and one of these words
COVID_VAX_MRNA_WORDS = ("pfizer", "biontech", "comirnaty", "moderna", "spikevax")
COVID_VAX_VECTOR_WORDS = ("janssen", "johnson", "astrazeneca", "vaxzevria")
COVID_VAX_OTHER_WORDS = ("vaccin", "vacc", "novavax")

# Whole words that identify an intensive care unit in care-site names and source values
ICU_WORDS = ("icu", "micu", "sicu", "picu", "cicu", "ccu", "intensive", "critical care")

# Serology (SARS-CoV-2 antibody) concept IDs
SARS_COV2_AB_LOINCS = [
    "94661-6",   # SARS-CoV-2 IgG+IgM (primary serostatus)
    "94563-4",   # SARS-CoV-2 IgG
    "94769-7",   # SARS-CoV-2 total Ab titer (quantitative)
    "94505-5",   # SARS-CoV-2 IgG titer (quantitative)
    "94762-2",   # SARS-CoV-2 Ab (secondary positivity)
    "94564-2",   # SARS-CoV-2 IgM
]
# Positive / Negative / Equivocal interpretation concept IDs (LOINC Answer,
# domain 'Meas Value'). Verified against CDMPHI.concept on 2026-04-25.
# Prior versions had 45877985 ("Detected") miscoded as Negative — fixed here.
SARS_COV2_AB_POSITIVE_CONCEPT_IDS = (
    45884084,  # Positive       (LA6576-8)
    45877985,  # Detected       (LA11882-0)
    45881802,  # Reactive       (LA15255-5)
)
SARS_COV2_AB_NEGATIVE_CONCEPT_IDS = (
    45878583,  # Negative       (LA6577-6)
    45880296,  # Not detected   (LA11883-8)
    45884092,  # Nonreactive    (LA15256-3)
)
SARS_COV2_AB_EQUIVOCAL_CONCEPT_IDS = (
    45884087,  # Equivocal      (LA11885-3)
    45884091,  # Indeterminate  (LA11884-6)
    45877990,  # Inconclusive   (LA9663-1)
)


def _any_like(expr, patterns):
    """SQL condition: lower-case ``expr`` matches one of the LIKE patterns."""
    return "(" + " OR ".join(f"LOWER({expr}) LIKE '{p}'" for p in patterns) + ")"


def _has_word(expr, words):
    """SQL condition: ``expr`` contains one of ``words`` as a whole word.

    Separators are turned into spaces first, so 'A_ICU_B' and '(CCU)'
    match while 'difficulty' and 'occupational' do not.
    """
    text = f"LOWER({expr})"
    for sep in "_/()-.,;:[]":
        text = f"REPLACE({text}, '{sep}', ' ')"
    text = f"(' ' || {text} || ' ')"
    return "(" + " OR ".join(f"{text} LIKE '% {w} %'" for w in words) + ")"


def _status_sql(flag, fields, current, not_current):
    """Two CTEs: the most recent informative status of a social-history field as 0/1."""
    ids = lambda xs: ", ".join(str(x) for x in xs)
    priority = " ".join(f"WHEN {f} THEN {i}" for i, f in enumerate(fields))
    return f"""
    {flag}_ranked AS (
        SELECT
            c.person_id,
            CASE WHEN o.value_as_concept_id IN ({ids(current)}) THEN 1 ELSE 0 END AS is_current,
            ROW_NUMBER() OVER (
                PARTITION BY c.person_id
                ORDER BY o.observation_date DESC,
                         CASE o.observation_concept_id {priority} END,
                         CASE WHEN o.value_as_concept_id IN ({ids(current)}) THEN 0 ELSE 1 END
            ) AS rn
        FROM cohort c
        JOIN {CDM_SCHEMA}.observation o
          ON o.person_id = c.person_id
         AND o.observation_date <= c.covid_index_date
         AND o.observation_concept_id IN ({ids(fields)})
         AND o.value_as_concept_id IN ({ids(tuple(current) + tuple(not_current))})
    ),
    {flag}_last AS (
        SELECT person_id, is_current AS {flag} FROM {flag}_ranked WHERE rn = 1
    )"""


# ============================================================================
# Extended Feature: BMI / BP / Lifestyle (pre-index window)
# ============================================================================

def extract_ext_bmi_bp_lifestyle(cur):
    """
    Extract BMI, blood pressure, and lifestyle features from the pre-index
    window (on or before covid_index_date).

    f_ext_smoking_any and f_ext_alcohol_any are 1 only for current use according to the
    most recent informative status; former, never and not recorded are 0.

    References '#antony_cohort' temp table.

    Returns:
        DataFrame with person_id + feature columns.
    """
    print("\n[Ext] Extracting BMI/BP/lifestyle features...")

    sql = f"""
    WITH cohort AS (
        SELECT person_id, covid_index_date
        FROM "#antony_cohort"
    ),

    bmi_ranked AS (
        SELECT
            c.person_id,
            CAST(m.value_as_number AS DOUBLE) AS bmi_value,
            ROW_NUMBER() OVER (
                PARTITION BY c.person_id
                ORDER BY m.measurement_date DESC, m.measurement_id DESC
            ) AS rn
        FROM cohort c
        JOIN {CDM_SCHEMA}.measurement m
          ON m.person_id = c.person_id
         AND m.measurement_date <= c.covid_index_date
         AND m.measurement_concept_id = {BMI_CONCEPT_ID}
         AND m.value_as_number IS NOT NULL
    ),
    bmi_last AS (
        SELECT person_id, bmi_value AS f_ext_bmi_last
        FROM bmi_ranked WHERE rn = 1
    ),

    sbp_ranked AS (
        SELECT
            c.person_id,
            CAST(m.value_as_number AS DOUBLE) AS sbp_value,
            ROW_NUMBER() OVER (
                PARTITION BY c.person_id
                ORDER BY m.measurement_date DESC, m.measurement_id DESC
            ) AS rn
        FROM cohort c
        JOIN {CDM_SCHEMA}.measurement m
          ON m.person_id = c.person_id
         AND m.measurement_date <= c.covid_index_date
         AND m.measurement_concept_id = {SBP_CONCEPT_ID}
         AND m.value_as_number IS NOT NULL
    ),
    sbp_last AS (
        SELECT person_id, sbp_value AS f_ext_sbp_last
        FROM sbp_ranked WHERE rn = 1
    ),

    dbp_ranked AS (
        SELECT
            c.person_id,
            CAST(m.value_as_number AS DOUBLE) AS dbp_value,
            ROW_NUMBER() OVER (
                PARTITION BY c.person_id
                ORDER BY m.measurement_date DESC, m.measurement_id DESC
            ) AS rn
        FROM cohort c
        JOIN {CDM_SCHEMA}.measurement m
          ON m.person_id = c.person_id
         AND m.measurement_date <= c.covid_index_date
         AND m.measurement_concept_id = {DBP_CONCEPT_ID}
         AND m.value_as_number IS NOT NULL
    ),
    dbp_last AS (
        SELECT person_id, dbp_value AS f_ext_dbp_last
        FROM dbp_ranked WHERE rn = 1
    ),

{_status_sql("f_ext_smoking_any", SMOKING_STATUS_FIELDS, SMOKING_CURRENT_ANSWERS, SMOKING_NOT_CURRENT_ANSWERS)},
{_status_sql("f_ext_alcohol_any", ALCOHOL_STATUS_FIELDS, ALCOHOL_CURRENT_ANSWERS, ALCOHOL_NOT_CURRENT_ANSWERS)}

    SELECT
        c.person_id,
        b.f_ext_bmi_last,
        s.f_ext_sbp_last,
        d.f_ext_dbp_last,
        COALESCE(sm.f_ext_smoking_any, 0) AS f_ext_smoking_any,
        COALESCE(al.f_ext_alcohol_any, 0) AS f_ext_alcohol_any
    FROM cohort c
    LEFT JOIN bmi_last b  ON b.person_id = c.person_id
    LEFT JOIN sbp_last s  ON s.person_id = c.person_id
    LEFT JOIN dbp_last d  ON d.person_id = c.person_id
    LEFT JOIN f_ext_smoking_any_last sm ON sm.person_id = c.person_id
    LEFT JOIN f_ext_alcohol_any_last al ON al.person_id = c.person_id
    """

    df = _fetch_df(cur, sql, "Querying BMI/BP/lifestyle")
    print(f"  Extracted ext BMI/BP/lifestyle for {len(df):,} patients")
    return df


# ============================================================================
# Extended Feature: Acute Severity
# ============================================================================

def extract_ext_acute_severity(cur):
    """
    Extract acute COVID severity features (hospitalization, ICU, SpO2,
    ventilation) from the acute phase window.  Inpatient visits are cut at
    FEATURE_MAX_DAY days after the index date, so nothing later is used.

    References '#antony_cohort' temp table.

    Returns:
        DataFrame with person_id + severity feature columns.
    """
    print("\n[Ext] Extracting acute severity features...")

    inp_visit_ids = ", ".join(str(x) for x in INPATIENT_VISIT_CONCEPT_IDS)

    sql = f"""
    WITH cohort AS (
        SELECT person_id, covid_index_date, acute_start, acute_end, is_inpatient
        FROM "#antony_cohort"
    ),

    inpatient_visits AS (
        SELECT
            c.person_id,
            c.acute_start,
            vo.visit_occurrence_id,
            vo.care_site_id,
            vo.visit_start_date,
            CASE WHEN COALESCE(vo.visit_end_date, vo.visit_start_date) > ADD_DAYS(c.covid_index_date, {FEATURE_MAX_DAY})
                 THEN ADD_DAYS(c.covid_index_date, {FEATURE_MAX_DAY})
                 ELSE COALESCE(vo.visit_end_date, vo.visit_start_date) END AS visit_end_date
        FROM cohort c
        JOIN {CDM_SCHEMA}.visit_occurrence vo
          ON vo.person_id = c.person_id
         AND vo.visit_concept_id IN ({inp_visit_ids})
         AND vo.visit_start_date <= c.acute_end
         AND vo.visit_start_date <= ADD_DAYS(c.covid_index_date, {FEATURE_MAX_DAY})
    ),

    acute_inpatient_visits AS (
        SELECT
            person_id, visit_occurrence_id, care_site_id, visit_start_date, visit_end_date,
            (DAYS_BETWEEN(visit_start_date, visit_end_date) + 1) AS los_days
        FROM inpatient_visits
        WHERE visit_end_date >= acute_start
    ),

    hosp_agg AS (
        SELECT
            c.person_id,
            CASE WHEN COUNT(aiv.visit_occurrence_id) > 0 THEN 1 ELSE 0 END AS f_ext_hosp_acute,
            MAX(aiv.los_days) AS f_ext_los_max,
            COUNT(aiv.visit_occurrence_id) AS f_ext_n_admissions
        FROM cohort c
        LEFT JOIN acute_inpatient_visits aiv
          ON aiv.person_id = c.person_id
        GROUP BY c.person_id
    ),

    icu_obs AS (
        SELECT
            c.person_id,
            MAX(CASE WHEN o.observation_concept_id = {ICU_OBS_CONCEPT_ID}
                       OR {_has_word("o.observation_source_value", ICU_WORDS)}
                 THEN 1 ELSE 0 END) AS f_ext_icu_obs
        FROM cohort c
        LEFT JOIN acute_inpatient_visits aiv
          ON aiv.person_id = c.person_id
        LEFT JOIN {CDM_SCHEMA}.observation o
          ON o.person_id = c.person_id
         AND o.observation_date BETWEEN aiv.visit_start_date AND aiv.visit_end_date
         AND (o.observation_concept_id = {ICU_OBS_CONCEPT_ID}
              OR {_has_word("o.observation_source_value", ICU_WORDS)})
        GROUP BY c.person_id
    ),

    icu_care_site_meas AS (
        SELECT
            c.person_id,
            MAX(
                CASE
                    WHEN m.measurement_concept_id = {ICU_MEAS_CONCEPT_ID} THEN 1
                    ELSE 0
                END
            ) AS f_ext_icu_care_site
        FROM cohort c
        LEFT JOIN acute_inpatient_visits aiv
          ON aiv.person_id = c.person_id
        LEFT JOIN {CDM_SCHEMA}.measurement m
          ON m.person_id = c.person_id
         AND m.measurement_date BETWEEN aiv.visit_start_date AND aiv.visit_end_date
         AND m.measurement_concept_id = {ICU_MEAS_CONCEPT_ID}
        GROUP BY c.person_id
    ),

    icu_care_site_name AS (
        SELECT
            c.person_id,
            MAX(
                CASE
                    WHEN {_has_word("cs.care_site_name", ICU_WORDS)}
                    THEN 1 ELSE 0
                END
            ) AS f_ext_icu_site_kw
        FROM cohort c
        LEFT JOIN acute_inpatient_visits aiv
          ON aiv.person_id = c.person_id
        LEFT JOIN {CDM_SCHEMA}.visit_occurrence vo
          ON vo.visit_occurrence_id = aiv.visit_occurrence_id
        LEFT JOIN {CDM_SCHEMA}.care_site cs
          ON cs.care_site_id = vo.care_site_id
        GROUP BY c.person_id
    ),

    spo2_agg AS (
        SELECT
            c.person_id,
            MAX(CASE WHEN m.measurement_concept_id = {SPO2_MEAS_CONCEPT_ID} THEN 1 ELSE 0 END) AS f_ext_spo2_any,
            MIN(CAST(m.value_as_number AS DOUBLE)) AS f_ext_spo2_min
        FROM cohort c
        LEFT JOIN acute_inpatient_visits aiv ON aiv.person_id = c.person_id
        LEFT JOIN {CDM_SCHEMA}.measurement m
          ON m.person_id = c.person_id
         AND m.measurement_date BETWEEN aiv.visit_start_date AND aiv.visit_end_date
         AND m.measurement_concept_id = {SPO2_MEAS_CONCEPT_ID}
         AND m.value_as_number IS NOT NULL
        GROUP BY c.person_id
    ),

    vent_mode AS (
        SELECT
            c.person_id,
            MAX(CASE WHEN o.observation_concept_id = {VENT_MODE_OBS_CONCEPT_ID} THEN 1 ELSE 0 END) AS f_ext_vent_any
        FROM cohort c
        LEFT JOIN acute_inpatient_visits aiv ON aiv.person_id = c.person_id
        LEFT JOIN {CDM_SCHEMA}.observation o
          ON o.person_id = c.person_id
         AND o.observation_date BETWEEN aiv.visit_start_date AND aiv.visit_end_date
         AND o.observation_concept_id = {VENT_MODE_OBS_CONCEPT_ID}
        GROUP BY c.person_id
    )

    SELECT
        c.person_id,
        COALESCE(h.f_ext_hosp_acute, 0) AS f_ext_hosp_acute,
        COALESCE(h.f_ext_n_admissions, 0) AS f_ext_n_admissions,
        CASE WHEN COALESCE(h.f_ext_hosp_acute, 0) = 1 THEN h.f_ext_los_max ELSE 0 END AS f_ext_los_max,
        COALESCE(io.f_ext_icu_obs, 0) AS f_ext_icu_obs,
        COALESCE(ics.f_ext_icu_care_site, 0) AS f_ext_icu_care_site,
        COALESCE(icsk.f_ext_icu_site_kw, 0) AS f_ext_icu_site_kw,
        CASE
            WHEN COALESCE(io.f_ext_icu_obs, 0) = 1
              OR COALESCE(ics.f_ext_icu_care_site, 0) = 1
              OR COALESCE(icsk.f_ext_icu_site_kw, 0) = 1
            THEN 1 ELSE 0
        END AS f_ext_icu_any,
        COALESCE(sa.f_ext_spo2_any, 0) AS f_ext_spo2_any,
        sa.f_ext_spo2_min,
        COALESCE(vm.f_ext_vent_any, 0) AS f_ext_vent_any
    FROM cohort c
    LEFT JOIN hosp_agg h          ON h.person_id = c.person_id
    LEFT JOIN icu_obs io          ON io.person_id = c.person_id
    LEFT JOIN icu_care_site_meas ics ON ics.person_id = c.person_id
    LEFT JOIN icu_care_site_name icsk ON icsk.person_id = c.person_id
    LEFT JOIN spo2_agg sa         ON sa.person_id = c.person_id
    LEFT JOIN vent_mode vm        ON vm.person_id = c.person_id
    """

    df = _fetch_df(cur, sql, "Querying acute severity")
    df = df.drop_duplicates(subset=["person_id"])
    print(f"  Extracted ext acute severity for {len(df):,} patients")
    return df


# ============================================================================
# Extended Feature: Variant Wave (pure pandas, no SQL)
# ============================================================================

def add_ext_variant_wave(cohort_df):
    """
    Add variant wave proxy features based on covid_index_date.

    Wave periods based on NYC serosurvey data from:
      Carreño, J. M. et al. (2024). SARS-CoV-2 serosurvey across multiple waves
      of the COVID-19 pandemic in New York City between 2020–2023.
      Nature Communications, 15, 5847. https://doi.org/10.1038/s41467-024-50052-2

    | Wave | Period                    | Dominant Variants                      |
    |------|---------------------------|----------------------------------------|
    |  1   | Feb 9 – Aug 30, 2020      | Ancestral SARS-CoV-2, D614G           |
    |  2   | Aug 31, 2020 – Jun 20, 2021 | Iota (B.1.529), Alpha (B.1.1.7)    |
    |  3   | Jun 21 – Oct 31, 2021     | Delta (B.1.617.2)                      |
    |  4   | Nov 1, 2021 – Mar 6, 2022 | Delta (B.1.617.2), Omicron BA.1       |
    |  5   | Mar 7 – Jul 18, 2022      | Omicron BA.2, BA.5                     |
    | F/U  | Aug 21 – Oct 2, 2023      | Not wave-assigned (follow-up)          |
    """
    print("\n[Ext] Adding variant wave features...")

    df = cohort_df.copy()
    idx = pd.to_datetime(df["covid_index_date"], errors="coerce")

    # NOTE (2026-04 ablation): f_ext_wave_unclassified REMOVED.
    # Rationale: the five classified wave dummies only cover 2020-02-09 through
    # 2022-07-18, so f_ext_wave_unclassified == 1 is effectively "indexed after
    # mid-2022" (with a negligible pre-Feb-2020 sliver). That is not a variant
    # proxy; it conflates three label-correlated confounders:
    #   (a) shorter observable follow-up time for late-indexed patients,
    #   (b) U09.9 / PASC coding adoption (introduced Oct 2021, uptake rose
    #       through 2022–2023),
    #   (c) MSHS care-pattern era (telehealth mix, Long COVID clinics).
    # SHAP on baseline_ext at w0_21 ranked f_ext_wave_unclassified as the
    # #2 most important feature (mean |SHAP| ≈ 0.038, above f_age and every
    # mechanistic signal). Era/follow-up should be controlled via dedicated
    # continuous features (index_year, followup_days) rather than smuggled in
    # through an "other" wave bin. Patients outside the five defined wave
    # periods now simply have all wave dummies = 0.
    wave_cols = [
        "f_ext_wave_ancestral_1",
        "f_ext_wave_iota_alpha_2",
        "f_ext_wave_delta_3",
        "f_ext_wave_delta_omicron_4",
        "f_ext_wave_omicron_ba2_ba5_5",
    ]
    for c in wave_cols:
        df[c] = 0

    # Wave 1: Feb 9 – Aug 30, 2020  (Ancestral SARS-CoV-2, D614G)
    df.loc[(idx >= "2020-02-09") & (idx <= "2020-08-30"), "f_ext_wave_ancestral_1"] = 1
    # Wave 2: Aug 31, 2020 – Jun 20, 2021  (Iota B.1.529, Alpha B.1.1.7)
    df.loc[(idx >= "2020-08-31") & (idx <= "2021-06-20"), "f_ext_wave_iota_alpha_2"] = 1
    # Wave 3: Jun 21 – Oct 31, 2021  (Delta B.1.617.2)
    df.loc[(idx >= "2021-06-21") & (idx <= "2021-10-31"), "f_ext_wave_delta_3"] = 1
    # Wave 4: Nov 1, 2021 – Mar 6, 2022  (Delta B.1.617.2, Omicron BA.1)
    df.loc[(idx >= "2021-11-01") & (idx <= "2022-03-06"), "f_ext_wave_delta_omicron_4"] = 1
    # Wave 5: Mar 7 – Jul 18, 2022  (Omicron BA.2, BA.5)
    df.loc[(idx >= "2022-03-07") & (idx <= "2022-07-18"), "f_ext_wave_omicron_ba2_ba5_5"] = 1
    # Patients outside all five wave periods keep all wave dummies = 0
    # (no "unclassified" bin — see rationale comment above).

    # Continuous calendar-time control: index year + fractional month in a
    # single monotonic feature (e.g. Jan 2020 -> 2020.0, Jul 2021 -> 2021.5).
    # Unlike the five wave dummies (which only span 2020-02 .. 2022-07 and are
    # all-zero afterwards), this covers the full index range and gives the
    # model an explicit handle on era/follow-up/PASC-coding-adoption drift
    # rather than leaving late-indexed patients calendar-blind.
    df["f_ext_index_year_month"] = idx.dt.year + (idx.dt.month - 1) / 12.0
    # Guard against NaT index dates (should not occur given the >=2020-01-01
    # eligibility filter, but keep the model NaN-safe): fall back to the
    # cohort median calendar value.
    n_missing = int(df["f_ext_index_year_month"].isna().sum())
    if n_missing:
        median_cal = df["f_ext_index_year_month"].median()
        df["f_ext_index_year_month"] = df["f_ext_index_year_month"].fillna(median_cal)
        print(f"  [calendar] {n_missing} rows had missing index date; "
              f"filled f_ext_index_year_month with median {median_cal:.3f}")

    wave_cols = wave_cols + ["f_ext_index_year_month"]
    print(f"  Added {len(wave_cols)} variant wave + calendar features")
    return df, wave_cols


# ============================================================================
# Extended Feature: Vaccination
# ============================================================================

def extract_ext_vaccination(cur):
    """
    Extract pre-index COVID-19 vaccination features.

    A record counts if its concept is a COVID-19 vaccine or its source name contains
    "covid" and a vaccine word or maker, and if it was given on or after
    COVID_VAX_FIRST_DATE and before the index date.
    References '#antony_cohort' temp table.
    """
    print("\n[Ext] Extracting vaccination features...")

    def _sql_in(int_list):
        return ", ".join(str(x) for x in int_list)

    src = "de.drug_source_value"
    contains = lambda words: _any_like(src, [f"%{w}%" for w in words])

    sql = f"""
    WITH cohort AS (
        SELECT person_id, covid_index_date
        FROM "#antony_cohort"
    ),

    vax_any AS (
        SELECT concept_id FROM {CDM_SCHEMA}.concept
        WHERE concept_id IN ({_sql_in(COVID_VAX_ANY_CVX)})
    ),

    vax_mrna AS (
        SELECT concept_id FROM {CDM_SCHEMA}.concept
        WHERE concept_id IN ({_sql_in(COVID_VAX_MRNA_CVX)})
    ),

    vax_vector AS (
        SELECT concept_id FROM {CDM_SCHEMA}.concept
        WHERE concept_id IN ({_sql_in(COVID_VAX_VECTOR_CVX)})
    ),

    vax_raw AS (
        SELECT
            c.person_id,
            de.drug_exposure_start_date AS vax_date,
            CASE WHEN vm.concept_id IS NOT NULL OR {contains(COVID_VAX_MRNA_WORDS)}
                 THEN 1 ELSE 0 END AS has_mrna,
            CASE WHEN vv.concept_id IS NOT NULL OR {contains(COVID_VAX_VECTOR_WORDS)}
                 THEN 1 ELSE 0 END AS has_vector
        FROM cohort c
        JOIN {CDM_SCHEMA}.drug_exposure de
          ON de.person_id = c.person_id
         AND de.drug_exposure_start_date < c.covid_index_date
         AND de.drug_exposure_start_date >= '{COVID_VAX_FIRST_DATE}'
         AND (de.drug_concept_id IN (SELECT concept_id FROM vax_any)
              OR (LOWER({src}) LIKE '%covid%'
                  AND {contains(COVID_VAX_MRNA_WORDS + COVID_VAX_VECTOR_WORDS + COVID_VAX_OTHER_WORDS)}))
        LEFT JOIN vax_mrna vm   ON vm.concept_id = de.drug_concept_id
        LEFT JOIN vax_vector vv ON vv.concept_id = de.drug_concept_id
    ),

    dose_days AS (
        SELECT
            person_id, vax_date,
            MAX(has_mrna) AS has_mrna,
            MAX(has_vector) AS has_vector
        FROM vax_raw
        GROUP BY person_id, vax_date
    ),

    agg AS (
        SELECT
            c.person_id,
            CASE WHEN COUNT(dd.vax_date) > 0 THEN 1 ELSE 0 END AS f_ext_vax_any,
            COUNT(dd.vax_date) AS f_ext_vax_dose_count,
            CASE WHEN COUNT(dd.vax_date) >= 3 THEN 1 ELSE 0 END AS f_ext_vax_boosted,
            MAX(COALESCE(dd.has_mrna, 0)) AS f_ext_vax_mrna_any,
            MAX(COALESCE(dd.has_vector, 0)) AS f_ext_vax_vector_any
        FROM cohort c
        LEFT JOIN dose_days dd ON dd.person_id = c.person_id
        GROUP BY c.person_id
    )

    SELECT * FROM agg
    """

    df = _fetch_df(cur, sql, "Querying vaccination features")
    df = df.drop_duplicates(subset=["person_id"])
    print(f"  Extracted ext vaccination for {len(df):,} patients")
    return df


# ============================================================================
# Extended Feature: Additional Acute Symptoms (NOT in Antony Family B)
# ============================================================================

def extract_ext_additional_symptoms(cur):
    """
    Extract acute-phase symptoms beyond Antony Family B.
    Includes: palpitations, neurocognitive issues, insomnia, tachycardia.
    Window: acute_start to acute_end (same as Antony symptoms).
    """
    print("\n[Ext] Extracting additional acute symptoms...")

    hierarchy = condition_ancestor(cur)

    def below(ids):
        return (f"SELECT descendant_concept_id FROM {hierarchy} x "
                f"WHERE ancestor_concept_id IN ({ids})")

    sql = f"""
    WITH cohort AS (
        SELECT person_id, acute_start, acute_end
        FROM "#antony_cohort"
    ),
    acute_conditions AS (
        SELECT DISTINCT c.person_id, co.condition_concept_id
        FROM cohort c
        JOIN {CDM_SCHEMA}.condition_occurrence co
          ON co.person_id = c.person_id
         AND co.condition_start_date BETWEEN c.acute_start AND c.acute_end
    ),
    symptom_ancestors AS (
        SELECT ac.person_id, ac.condition_concept_id, ca.ancestor_concept_id
        FROM acute_conditions ac
        JOIN {hierarchy} ca
          ON ca.descendant_concept_id = ac.condition_concept_id
    )
    SELECT
        c.person_id,
        MAX(CASE WHEN sa.ancestor_concept_id = 315078 THEN 1 ELSE 0 END) AS f_ext_sym_palpitations,
        -- Neurocognitive disorder, impaired cognition; without dementia and intellectual disability
        MAX(CASE WHEN sa.ancestor_concept_id IN (46271045, 443432)
                  AND sa.condition_concept_id NOT IN ({below("4182210, 40277917")})
                 THEN 1 ELSE 0 END) AS f_ext_sym_neurocog,
        MAX(CASE WHEN sa.ancestor_concept_id = 436962 THEN 1 ELSE 0 END) AS f_ext_sym_insomnia,
        -- Tachycardia; without atrial fibrillation and atrial flutter
        MAX(CASE WHEN sa.ancestor_concept_id = 444070
                  AND sa.condition_concept_id NOT IN ({below("313217, 314665")})
                 THEN 1 ELSE 0 END) AS f_ext_sym_tachycardia
    FROM cohort c
    LEFT JOIN symptom_ancestors sa ON sa.person_id = c.person_id
    GROUP BY c.person_id
    """

    df = _fetch_df(cur, sql, "Querying additional symptoms")
    print(f"  Extracted ext additional symptoms for {len(df):,} patients")
    return df


# ============================================================================
# Extended baseline: chronic viral hepatitis (pre-COVID comorbidities)
# ============================================================================

# OMOP ancestor concept IDs for Hep B/C — queried via concept_ancestor for broad
# matching (covers all descendant condition concepts).
_CHRONIC_INFECTION_ANCESTORS = {
    "f_ext_hepatitis_b": 4281232,   # Viral hepatitis type B
    "f_ext_hepatitis_c": 197494,    # Hepatitis C
}


def extract_ext_chronic_infections(cur):
    """
    Extract pre-COVID chronic viral hepatitis B/C as baseline comorbidities.

    Window: on or before covid_index_date (same as Antony comorbidity logic).
    Uses concept_ancestor hierarchy for broad matching.

    Returns:
        DataFrame with person_id + binary columns (f_ext_hepatitis_b, f_ext_hepatitis_c)
    """
    print("\n[Ext] Extracting chronic viral hepatitis (Hep B/C)...")

    case_exprs = []
    for col_name, ancestor_id in _CHRONIC_INFECTION_ANCESTORS.items():
        case_exprs.append(
            f"MAX(CASE WHEN ca.ancestor_concept_id = {ancestor_id} THEN 1 ELSE 0 END) AS {col_name}"
        )
    case_sql = ",\n        ".join(case_exprs)

    sql = f"""
    WITH cohort AS (
        SELECT person_id, covid_index_date
        FROM "#antony_cohort"
    ),
    baseline_conditions AS (
        SELECT DISTINCT
            c.person_id,
            co.condition_concept_id
        FROM cohort c
        JOIN {CDM_SCHEMA}.condition_occurrence co
          ON co.person_id = c.person_id
         AND co.condition_start_date <= c.covid_index_date
    ),
    cond_ancestors AS (
        SELECT
            bc.person_id,
            ca.ancestor_concept_id
        FROM baseline_conditions bc
        JOIN {condition_ancestor(cur)} ca
          ON ca.descendant_concept_id = bc.condition_concept_id
    )
    SELECT
        c.person_id,
        {case_sql}
    FROM cohort c
    LEFT JOIN cond_ancestors ca
      ON ca.person_id = c.person_id
    GROUP BY c.person_id
    """

    df = _fetch_df(cur, sql, "Querying chronic Hep B/C comorbidities")
    print(f"  Extracted chronic infection features for {len(df):,} patients")
    return df


# ============================================================================
# Extended Feature: SARS-CoV-2 Serology (Baseline_ext)
# ============================================================================

def extract_ext_serology(cur, include_tested_flag=False):
    """
    Extract SARS-CoV-2 serology features from OMOP measurement.

    Uses all antibody results up to the end of the acute window (acute_end), including
    results before the index date, but nothing after it.

      - f_ext_sars_cov2_ab_ever_positive: any positive interpretation
      - f_ext_sars_cov2_ab_ever_negative: any negative interpretation
      - f_ext_sars_cov2_ab_wave_at_first_positive: period (1-6) of the first positive
        result, 0 without a positive result
      - f_ext_sars_cov2_ab_n_tests: number of results with an interpretation
      - f_ext_sars_cov2_ab_n_titer_measurements: number of numeric results above 0

    Titer values themselves are not used: the assays are not on a common scale.

    Args:
        cur: HANA cursor with `"#antony_cohort"` populated.
        include_tested_flag: If True, add `f_ext_sars_cov2_ab_tested` = 1 for patients
            with at least one interpreted result.
    """
    print("\n[Ext] Extracting SARS-CoV-2 serology features...")

    loinc_codes = ",".join(f"'{lc}'" for lc in SARS_COV2_AB_LOINCS)
    pos_ids = ",".join(str(x) for x in SARS_COV2_AB_POSITIVE_CONCEPT_IDS)
    neg_ids = ",".join(str(x) for x in SARS_COV2_AB_NEGATIVE_CONCEPT_IDS)

    sql = f"""
    WITH cohort AS (
        SELECT person_id, acute_end
        FROM "#antony_cohort"
    ),

    serology AS (
        SELECT
            c.person_id,
            m.measurement_date,
            CASE WHEN m.value_as_concept_id IN ({pos_ids}) THEN 1 ELSE 0 END AS is_positive,
            CASE WHEN m.value_as_concept_id IN ({neg_ids}) THEN 1 ELSE 0 END AS is_negative,
            CASE WHEN CAST(m.value_as_number AS DOUBLE) > 0 THEN 1 ELSE 0 END AS has_titer
        FROM cohort c
        JOIN {CDM_SCHEMA}.measurement m
          ON m.person_id = c.person_id
         AND m.measurement_date <= c.acute_end
        JOIN {CDM_SCHEMA}.concept cm
          ON cm.concept_id = m.measurement_concept_id
         AND UPPER(cm.concept_code) IN ({loinc_codes})
    ),

    agg AS (
        SELECT
            person_id,
            MAX(is_positive) AS ever_positive,
            MAX(is_negative) AS ever_negative,
            MIN(CASE WHEN is_positive = 1 THEN measurement_date END) AS first_positive_date,
            SUM(is_positive + is_negative) AS n_tests,
            SUM(has_titer) AS n_titer_measurements
        FROM serology
        GROUP BY person_id
    )

    SELECT
        c.person_id,
        COALESCE(a.ever_positive, 0) AS f_ext_sars_cov2_ab_ever_positive,
        COALESCE(a.ever_negative, 0) AS f_ext_sars_cov2_ab_ever_negative,
        CASE
            WHEN a.first_positive_date IS NULL THEN 0
            WHEN a.first_positive_date BETWEEN '2020-02-09' AND '2020-08-30' THEN 1
            WHEN a.first_positive_date BETWEEN '2020-08-31' AND '2021-06-20' THEN 2
            WHEN a.first_positive_date BETWEEN '2021-06-21' AND '2021-10-31' THEN 3
            WHEN a.first_positive_date BETWEEN '2021-11-01' AND '2022-03-06' THEN 4
            WHEN a.first_positive_date BETWEEN '2022-03-07' AND '2022-07-18' THEN 5
            ELSE 6
        END AS f_ext_sars_cov2_ab_wave_at_first_positive,
        COALESCE(a.n_tests, 0) AS f_ext_sars_cov2_ab_n_tests,
        COALESCE(a.n_titer_measurements, 0) AS f_ext_sars_cov2_ab_n_titer_measurements
    FROM cohort c
    LEFT JOIN agg a ON a.person_id = c.person_id
    """
    df = _fetch_df(cur, sql, "Querying SARS-CoV-2 serology")
    cols = [c for c in df.columns if c.startswith("f_ext_")]
    df[cols] = df[cols].fillna(0).astype(int)

    if include_tested_flag:
        df["f_ext_sars_cov2_ab_tested"] = (df["f_ext_sars_cov2_ab_n_tests"] > 0).astype("int8")

    print(f"  Extracted serology features for {len(df):,} patients")
    return df


def extract_mechanistic_signals(cur, cohort_df):
    """
    Extract all three mechanistic signal families using the acute phase window.

    Maps acute_start/acute_end -> postcovid_window_start/postcovid_window_end
    for compatibility with mech_signals_common.

    Returns:
        tuple of (viral_df, immuno_df, endo_df, viral_cols, immuno_cols, endo_cols)
    """
    print("\n" + "=" * 80)
    print("MECHANISTIC SIGNAL EXTRACTION (acute phase window)")
    print("=" * 80)

    # Build the window DataFrame for mech_signals_common
    window_df = cohort_df[["person_id", "covid_index_date"]].copy()
    window_df["postcovid_window_start"] = pd.to_datetime(cohort_df["acute_start"])
    window_df["postcovid_window_end"] = pd.to_datetime(cohort_df["acute_end"])
    window_df = window_df.drop_duplicates(subset=["person_id"])

    # Upload to #cohort_temp
    prepare_temp_cohort(cur, window_df)

    # Viral persistence
    print("\n[MechSig] Extracting viral persistence signals...")
    viral_df = build_signals(cur, window_df, VIRAL_INDICATOR_LIST, mechanism_prefix="viral")
    viral_cols = [c for c in viral_df.columns if c.startswith("f_ind_viral_")]
    print(f"  Viral features: {len(viral_cols)}")

    # Immunoinflammatory
    print("\n[MechSig] Extracting immunoinflammatory signals...")
    immuno_df = build_signals(cur, window_df, IMMUNO_INDICATOR_LIST, mechanism_prefix="immuno")
    immuno_cols = [c for c in immuno_df.columns if c.startswith("f_ind_immuno_")]
    print(f"  Immuno features: {len(immuno_cols)}")

    # Endothelial dysfunction
    print("\n[MechSig] Extracting endothelial dysfunction signals...")
    endo_df = build_signals(cur, window_df, ENDO_INDICATOR_LIST, mechanism_prefix="endo")
    endo_cols = [c for c in endo_df.columns if c.startswith("f_ind_endo_")]
    print(f"  Endo features: {len(endo_cols)}")

    return viral_df, immuno_df, endo_df, viral_cols, immuno_cols, endo_cols


# ============================================================================
# Type hygiene
# ============================================================================

def _apply_type_hygiene(df, ext_cols, flag_cols):
    """Clean up types: flags to int, numeric with missing indicators."""
    for col in flag_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(int)

    # Numeric columns: coerce types (missing indicators disabled)
    numeric_ext = ["f_ext_bmi_last", "f_ext_sbp_last", "f_ext_dbp_last", "f_ext_spo2_min", "f_ext_los_max"]
    for col in numeric_ext:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            # COMMENTED OUT: missingness indicators (*_missing) are healthcare-
            # engagement proxies, not mechanism features.  f_ext_bmi_last_missing
            # (SHAP 0.044) predicts U09.9 via "patient had MSHS contact", not
            # biology.  Healthcare engagement is now captured by dedicated
            # f_eng_* features (Step 5) and controlled for explicitly.
            # See Al-Aly 2021, Crosskey 2025 on ascertainment confounding.
            # miss_col = f"{col}_missing"
            # if miss_col not in df.columns:
            #     df[miss_col] = df[col].isna().astype(int)

    return df


# ============================================================================
# Step 5: Healthcare-engagement control features (ascertainment adjustment)
# ============================================================================

def extract_engagement_features(cur, cohort_df):
    """
    Extract the healthcare-engagement control: number of visits in the year before the
    index date (f_eng_n_encounters_pre_index_1y).

    It is forced into every configuration from baseline_ext onward (never dropped by
    Boruta), so that mechanism features are not rewarded for encoding contact with the
    health system.  Counts from the acute window or later are not used, because they
    follow the testing and coding of the outcome itself.

    Args:
        cur: Active HANA cursor (with `"#antony_cohort"` temp table populated).
        cohort_df: DataFrame with at least `person_id` column.

    Returns:
        (engagement_df, engagement_cols)
    """
    print("\n  Extracting healthcare-engagement control feature...")
    col = "f_eng_n_encounters_pre_index_1y"

    sql = f"""
    SELECT
        ac.person_id,
        COUNT(DISTINCT vo.visit_occurrence_id) AS {col}
    FROM "#antony_cohort" ac
    JOIN {CDM_SCHEMA}.visit_occurrence vo
      ON vo.person_id = ac.person_id
     AND vo.visit_start_date BETWEEN ADD_DAYS(ac.covid_index_date, -365) AND ADD_DAYS(ac.covid_index_date, -1)
    GROUP BY ac.person_id
    """
    visits = _fetch_df(cur, sql, "Pre-index encounters (1y)")

    result = cohort_df[["person_id"]].drop_duplicates().merge(visits, on="person_id", how="left")
    result[col] = result[col].fillna(0).astype(int)
    n_nonzero = (result[col] > 0).sum()
    print(f"      {col:45s}: {n_nonzero:6,} non-zero ({100*n_nonzero/len(result):.1f}%)")
    return result[["person_id", col]], [col]


# ============================================================================
# Orchestrator
# ============================================================================

def build_combined_feature_matrix(
    cur,
    cohort_df,
    include_treatment=True,
    include_extended=True,
    include_mechanistic=True,
    include_engagement=True,
    use_hpo_symptoms=False,
    include_tested_flag=False,
):
    """
    Build the complete feature matrix for one cohort.

    Expects '#antony_cohort' temp table to already be populated
    (done by combined_cohort.build_combined_cohorts).

    Args:
        cur: Database cursor
        cohort_df: DataFrame with person_id, label, has_documented_covid, etc.
        include_treatment: Include Family E treatment measures
        include_extended: Include extended baseline features
        include_mechanistic: Include mechanistic signal features
        include_engagement: Include healthcare-engagement control features (Step 5)
        use_hpo_symptoms: Map acute symptoms through OMOP2OBO HPO terms (thesis 3.4.1)
        include_tested_flag: Emit f_ext_sars_cov2_ab_tested (not used in the thesis)

    Returns:
        tuple of (feature_df, feature_families)
        where feature_families maps family name -> list of column names
    """
    print("\n" + "=" * 80)
    print("BUILDING COMBINED FEATURE MATRIX")
    print("=" * 80)

    result = cohort_df[["person_id", "label", "covid_index_date"]].copy()

    # ---- Antony Families A–E ----
    comorbidities = extract_comorbidities(cur)
    if use_hpo_symptoms:
        from pasc.features.omop2obo import (
            load_omop2obo_condition_mappings, build_concept_to_hpo_lookup,
            TRUSTED_CATEGORIES,
        )
        mapping_df = load_omop2obo_condition_mappings(quality_filter=TRUSTED_CATEGORIES)
        concept_to_hpo = build_concept_to_hpo_lookup(mapping_df)
        symptoms = extract_acute_symptoms_hpo(cur, concept_to_hpo)
    else:
        symptoms = extract_acute_symptoms(cur)
    drugs = extract_acute_drugs(cur)
    demographics = extract_demographics(cur)

    result = result.merge(comorbidities, on="person_id", how="left")
    result = result.merge(symptoms, on="person_id", how="left")
    result = result.merge(drugs, on="person_id", how="left")
    result = result.merge(demographics, on="person_id", how="left")

    comor_cols = [c for c in comorbidities.columns if c.startswith("f_comor_")]
    sym_cols = [c for c in symptoms.columns if c.startswith("f_sym_")]
    drug_cols = [c for c in drugs.columns if c.startswith("f_drug_")]
    demo_cols = [c for c in demographics.columns if c.startswith("f_")]
    treatment_cols = []

    if include_treatment:
        treatment = extract_treatment_measures(cur)
        result = result.merge(treatment, on="person_id", how="left")
        treatment_cols = [c for c in treatment.columns if c.startswith("f_tx_")]
        result[treatment_cols] = result[treatment_cols].fillna(0)

    # Fill NaNs for binary families
    for cols in [comor_cols, sym_cols, drug_cols]:
        result[cols] = result[cols].fillna(0).astype(int)

    # ---- Extended Features ----
    ext_bmi_cols = []
    ext_severity_cols = []
    ext_wave_cols = []
    ext_vax_cols = []
    ext_sym_cols = []
    ext_covid_flag_cols = []
    ext_chronic_inf_cols = []
    ext_serology_cols = []

    if include_extended:
        # BMI / BP / Lifestyle
        bmi_bp = extract_ext_bmi_bp_lifestyle(cur)
        result = result.merge(bmi_bp, on="person_id", how="left")
        ext_bmi_cols = [c for c in bmi_bp.columns if c.startswith("f_ext_")]

        # Acute severity
        severity = extract_ext_acute_severity(cur)
        result = result.merge(severity, on="person_id", how="left")
        ext_severity_cols = [c for c in severity.columns if c.startswith("f_ext_")]

        # Variant wave (pandas-only)
        result, ext_wave_cols = add_ext_variant_wave(result)

        # Vaccination
        vax = extract_ext_vaccination(cur)
        result = result.merge(vax, on="person_id", how="left")
        ext_vax_cols = [c for c in vax.columns if c.startswith("f_ext_")]

        # Additional acute symptoms
        add_sym = extract_ext_additional_symptoms(cur)
        result = result.merge(add_sym, on="person_id", how="left")
        ext_sym_cols = [c for c in add_sym.columns if c.startswith("f_ext_")]

        # Chronic viral hepatitis B/C (pre-COVID comorbidities → baseline_ext)
        chronic_inf = extract_ext_chronic_infections(cur)
        result = result.merge(chronic_inf, on="person_id", how="left")
        ext_chronic_inf_cols = [c for c in chronic_inf.columns if c.startswith("f_ext_")]

        # SARS-CoV-2 serology (baseline exposure / immunological history → baseline_ext)
        serology = extract_ext_serology(cur, include_tested_flag=include_tested_flag)
        result = result.merge(serology, on="person_id", how="left")
        ext_serology_cols = [c for c in serology.columns if c.startswith("f_ext_")]

        ext_covid_flag_cols = []

        # Type hygiene
        all_ext_flag_cols = (
            [c for c in ext_severity_cols if c != "f_ext_spo2_min" and c != "f_ext_los_max"]
            + ext_sym_cols
            + ext_chronic_inf_cols
        )
        result = _apply_type_hygiene(result, ext_bmi_cols, all_ext_flag_cols)

        # Fill binary ext features
        for cols in [ext_sym_cols, ext_vax_cols]:
            for c in cols:
                if c in result.columns:
                    result[c] = result[c].fillna(0).astype(int)

    # ---- Mechanistic Signals ----
    viral_cols = []
    immuno_cols = []
    endo_cols = []

    if include_mechanistic:
        viral_df, immuno_df, endo_df, viral_cols, immuno_cols, endo_cols = \
            extract_mechanistic_signals(cur, cohort_df)

        result = result.merge(viral_df, on="person_id", how="left")
        result = result.merge(immuno_df, on="person_id", how="left")
        result = result.merge(endo_df, on="person_id", how="left")

        for cols in [viral_cols, immuno_cols, endo_cols]:
            result[cols] = result[cols].fillna(0).astype(int)

    # ---- Build feature families dict ----
    all_ext_cols = ext_bmi_cols + ext_severity_cols + ext_wave_cols + ext_vax_cols + ext_sym_cols + ext_covid_flag_cols + ext_chronic_inf_cols + ext_serology_cols
    # Add missing indicator columns that were created by _apply_type_hygiene
    missing_ind_cols = [c for c in result.columns if c.endswith("_missing") and c.startswith("f_ext_")]
    all_ext_cols = list(dict.fromkeys(all_ext_cols + missing_ind_cols))  # deduplicate, preserve order

    # ---- Engagement controls (Step 5) ----
    eng_cols = []
    if include_engagement:
        eng_df, eng_cols = extract_engagement_features(cur, cohort_df)
        result = result.merge(eng_df, on="person_id", how="left")
        for c in eng_cols:
            result[c] = result[c].fillna(0).astype(int)

    feature_families = {
        "antony_comorbidities": comor_cols,
        "antony_symptoms": sym_cols,
        "antony_drugs": drug_cols,
        "antony_demographics": demo_cols,
        "antony_treatment": treatment_cols,
        "ext_features": all_ext_cols,
        "engagement_controls": eng_cols,
        "mechsig_viral": viral_cols,
        "mechsig_immuno": immuno_cols,
        "mechsig_endo": endo_cols,
    }

    # Summary
    print("\n" + "=" * 80)
    print("COMBINED FEATURE MATRIX SUMMARY")
    print("=" * 80)
    print(f"  Patients:       {len(result):,}")
    total = 0
    for family, cols in feature_families.items():
        if cols:
            print(f"    {family:30s}: {len(cols)} features")
            total += len(cols)
    print(f"    {'TOTAL':30s}: {total} features")
    print("=" * 80)

    result = result.drop(columns=["covid_index_date"], errors="ignore")

    return result, feature_families


# ============================================================================
# Model configuration builder
# ============================================================================

def build_model_configs(feature_families):
    """
    Build the 6 model configs from the feature families dict.

    Returns:
        dict of config_name -> list of feature column names
    """
    antony_families = ["antony_comorbidities", "antony_symptoms", "antony_drugs",
                       "antony_demographics", "antony_treatment"]
    antony_cols = []
    for fam in antony_families:
        antony_cols.extend(feature_families.get(fam, []))

    ext_cols = feature_families.get("ext_features", [])
    viral_cols = feature_families.get("mechsig_viral", [])
    immuno_cols = feature_families.get("mechsig_immuno", [])
    endo_cols = feature_families.get("mechsig_endo", [])

    baseline_ext = antony_cols + ext_cols

    configs = {
        "baseline_antony": antony_cols,
        "baseline_ext": baseline_ext,
        "mechsig_viral": baseline_ext + viral_cols,
        "mechsig_immuno": baseline_ext + immuno_cols,
        "mechsig_endo": baseline_ext + endo_cols,
        "mechsig_all": baseline_ext + viral_cols + immuno_cols + endo_cols,
    }

    print("\nModel configurations:")
    for name, cols in configs.items():
        print(f"  {name:25s}: {len(cols)} features")

    return configs
