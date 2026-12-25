"""
Importable mechanistic signal indicator definitions.

Binary indicator definitions of the three mechanism clusters (thesis 3.4.2, Tables A.1-A.3),
consumed by enhanced_mech_signals.py and mech_signals_common.py.

Usage:
    from pasc.features.indicators import (
        ViralIndicator, VIRAL_INDICATOR_LIST,
        ImmunoIndicator, IMMUNO_INDICATOR_LIST,
        EndoIndicator, ENDO_INDICATOR_LIST,
    )
"""

from enum import Enum
from pasc.features.signals import (
    ConceptSourceKind,
    ConceptSpec,
    IndicatorKind,
    IndicatorSpec,
)


# SARS-CoV-2 RNA tests used by the viral-persistence indicators: the five concepts of the cohort definition
# and eight LOINC codes, all looked up in CDMPHI.concept. LOINC 94558-4 is the only antigen test in the list.
_SARS_COV2_TEST_CONCEPTS = (
    ConceptSpec(
        kind=ConceptSourceKind.DIRECT_IDS,
        direct_ids=(706169, 586526, 706170, 706163, 723476),
    ),
    ConceptSpec(
        kind=ConceptSourceKind.LOINC_CODES,
        loinc_codes=(
            "94500-6",  # RNA, respiratory specimen, NAA with probe detection
            "94309-2",  # RNA, specimen, NAA with probe detection
            "94759-8",  # RNA, nasopharynx, NAA with probe detection
            "94660-8",  # RNA, serum or plasma, NAA with probe detection
            "94306-8",  # RNA panel, specimen, NAA with probe detection
            "94531-1",  # RNA panel, respiratory specimen, NAA with probe detection
            "94534-5",  # RdRp gene, respiratory specimen, NAA with probe detection
            "94565-9",  # RNA, nasopharynx, NAA with non-probe detection
            "94308-4",  # N gene, specimen, nucleic acid test
            "95406-5",  # RNA, nose, NAA with probe detection
            "94640-0",  # S gene, respiratory specimen, NAA with probe detection
            "94558-4",  # Antigen, respiratory specimen, rapid immunoassay
        ),
    ),
)


# ============================================================================
# Canonical SARS-CoV-2 PCR/antigen value_as_concept_id sets
# ----------------------------------------------------------------------------
# Source: concept-id audit (2026-05-01) cross-referenced against the
# OMOP standard vocabulary on Mount Sinai CDMPHI. 45877985 is "Detected", a
# positive result.
# ============================================================================
COVID_PCR_POSITIVE_VALUES = (45884084, 45877985, 36715206)   # Positive, Detected, Presumptive positive
# Confirmed-positive subset -- excludes 36715206 'Presumptive positive' (an
# UNCONFIRMED positive).  Used by the repeated-positive / persistence viral
# indicators, where a presumptive positive is not evidence the virus failed to
# clear.  COVID_PCR_POS_OR_NEG_VALUES intentionally keeps the full set.
COVID_PCR_POSITIVE_VALUES_STRICT = (45884084, 45877985)      # Positive, Detected
COVID_PCR_NEGATIVE_VALUES = (45880296, 45878583, 1261264)    # Not detected, Negative, Non-reactive
COVID_PCR_INCONCLUSIVE_VALUES = (45877990, 46237613, 45884199)
# Combined pos+neg, used by MEAS_PERSISTENT_POSITIVITY handlers that need
# to detect run-breaks (positive followed by negative => not persistent).
COVID_PCR_POS_OR_NEG_VALUES = COVID_PCR_POSITIVE_VALUES + COVID_PCR_NEGATIVE_VALUES


# COVID-19 itself is not a second infection: these are left out of the pneumonia and respiratory-infection indicators.
COVID_RESPIRATORY_ANCESTORS = (
    3661408,   # Pneumonia caused by SARS-CoV-2
    40479642,  # Pneumonia caused by severe acute respiratory syndrome coronavirus
)
# Recorded in early 2020 for COVID-19 pneumonia. The concept itself is left out, its specific descendants stay.
UNSPECIFIED_VIRAL_PNEUMONIA = (261326,)   # Viral pneumonia

# Forms that act locally: excluded where the definition means systemic treatment.
LOCAL_DRUG_FORMS = (
    "%cream%", "%ointment%", "%lotion%", "%topical%", "% gel%", "%eye%", "%ear %", "%ophth%", "%otic%", "%nasal%",
    "%suppos%", "%rectal%", "%enema%", "%shampoo%", "%foam%", "%mouth%",
)
# Heparin that keeps a catheter or line open is not anticoagulation.
HEPARIN_LINE_SOLUTIONS = (
    "%flush%", "%heparin%lock%", "%100 unit/ml%syringe%", "%10 unit/ml%syringe%", "%1,000 unit/500 ml%",
    "%2,000 unit/1,000 ml%", "%4,000 unit/1,000 ml%", "%5,000 unit/500 ml%",
)


# ============================================================================
# Viral Persistence
# ============================================================================

class ViralIndicator(Enum):
    """Viral persistence and reactivation indicators."""

    REPEATED_COVID_DX = IndicatorSpec(
        label="Repeated COVID-19 diagnoses (>=2 episodes >=30d apart)",
        kind=IndicatorKind.COND_EPISODES_GAP,
        table="CDMPHI.condition_occurrence",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DIRECT_IDS, direct_ids=(37311061,)),
        ),
        episode_gap_days=30,
        min_episodes=2,
    )

    REPEATED_POS_SARS_COV2_TEST = IndicatorSpec(
        label="Repeated positive PCR/antigen tests (>=2 positives)",
        kind=IndicatorKind.MEAS_REPEAT_AT_LEAST_N,
        table="CDMPHI.measurement",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DIRECT_IDS, direct_ids=(706169, 586526, 706170, 706163, 723476)),
        ),
        value_concept_ids=COVID_PCR_POSITIVE_VALUES_STRICT,  # confirmed positives only (excl. 36715206 presumptive); handler value filter now enforced (defect-2)
        min_count_per_person=2,
    )

    # Persistent positivity: positive -> positive with no negative in between, which separates persistence from
    # reinfection (Proal et al. Nat Immunol 2023; Chen et al. eLife 2023). The strict variant needs a positive at
    # least 21 days after the index date, so it is zero in windows that end before day 21. The query reads
    # positive and negative results, from value_as_concept_id or, where that is NULL, from the result text.
    PERSISTENT_POS_SARS_COV2_STRICT = IndicatorSpec(
        label="Persistent SARS-CoV-2 positivity (index pos + >=1 in-window positive >=21d post-index, no intervening negative)",
        kind=IndicatorKind.MEAS_PERSISTENT_POSITIVITY,
        table="CDMPHI.measurement",
        concepts_any_of=_SARS_COV2_TEST_CONCEPTS,
        value_concept_ids=COVID_PCR_POS_OR_NEG_VALUES,  # was: (45884084, 45877985) — both pos; needs negatives too for run-break detection
        min_post_acute_day=21,
        index_is_anchor_positive=True,
    )

    # Sensitivity-analysis variant of strict persistence at a 14-day threshold.
    # Clinical motivation: CDC acute isolation guidance is 10 days for mild and
    # 20 days for severe; 14 days operationalises "delayed clearance past
    # typical mild-case shedding" while remaining inside the recommended
    # monitoring window for severe cases. Used as a threshold sensitivity
    # analysis against the 21-day strict variant, NOT as a replacement.
    PERSISTENT_POS_SARS_COV2_14D = IndicatorSpec(
        label=("Persistent SARS-CoV-2 positivity (index pos + >=1 in-window "
               "positive >=14d post-index, no intervening negative)"),
        kind=IndicatorKind.MEAS_PERSISTENT_POSITIVITY,
        table="CDMPHI.measurement",
        concepts_any_of=_SARS_COV2_TEST_CONCEPTS,
        value_concept_ids=COVID_PCR_POS_OR_NEG_VALUES,
        min_post_acute_day=14,
        index_is_anchor_positive=True,
    )

    # Less-strict variant: any >=2 positives with no intervening negative,
    # no post-acute anchor. Captures prolonged-shedder + reservoir combined.
    PERSISTENT_POS_SARS_COV2_ANY = IndicatorSpec(
        label="Persistent SARS-CoV-2 positivity (>=2 positives, no negative between; any timing)",
        kind=IndicatorKind.MEAS_PERSISTENT_POSITIVITY,
        table="CDMPHI.measurement",
        concepts_any_of=_SARS_COV2_TEST_CONCEPTS,
        value_concept_ids=COVID_PCR_POS_OR_NEG_VALUES,  # was: (45884084, 45877985)
    )

    # PCR and other DNA tests only; the source patterns require "pcr" because "%ebv%" also finds antibody tests.
    EBV_PCR_ANY_VALUE = IndicatorSpec(
        label="EBV DNA test (any result/value recorded)",
        kind=IndicatorKind.MEAS_ANY_RECORDED,
        table="CDMPHI.measurement",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DIRECT_IDS, direct_ids=(
                3050637,  # EBV DNA [Log #/volume] in Specimen
                3032629,  # EBV DNA [#/volume] in Cerebral spinal fluid
                3043849,  # EBV DNA [Units/volume] in Serum or Plasma
                3037329,  # EBV DNA [#/volume] in Blood
                3017470,  # EBV DNA [Presence] in Tissue
                3014258,  # EBV DNA [Presence] in Specimen
                3000453,  # EBV DNA [#/volume] in Specimen
                3050079,  # EBV DNA [#/volume] in Serum or Plasma
                1761893,  # EBV DNA [Log #/volume] in Serum or Plasma
                1761344,  # EBV DNA [Log #/volume] in Blood
            )),
        ),
        source_value_patterns=("%ebv%pcr%", "%epstein%pcr%"),
        require_any_value=True,
    )

    CMV_PCR_ANY_VALUE = IndicatorSpec(
        label="CMV DNA test (any result/value recorded)",
        kind=IndicatorKind.MEAS_ANY_RECORDED,
        table="CDMPHI.measurement",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DIRECT_IDS, direct_ids=(
                43055120,  # CMV DNA [Units/volume] in Serum or Plasma
                43055121,  # CMV DNA [log units/volume] in Serum or Plasma
                3036319,   # CMV DNA [Presence] in Blood
                3020229,   # CMV DNA [Presence] in Specimen
                3011927,   # CMV DNA [Presence] in Cerebral spinal fluid
            )),
            ConceptSpec(kind=ConceptSourceKind.DESCENDANTS, ancestor_ids=(37172169,)),   # CMV DNA arbitrary concentration
        ),
        exclude_source_patterns=("%elisa%",),   # an antibody test mapped to a DNA concept
        require_any_value=True,
    )

    HHV6_PCR_ANY_VALUE = IndicatorSpec(
        label="HHV-6 DNA test (any result/value recorded)",
        kind=IndicatorKind.MEAS_ANY_RECORDED,
        table="CDMPHI.measurement",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DIRECT_IDS, direct_ids=(
                3047693,  # HHV-6 DNA panel - Specimen
                3049314,  # HHV-6 DNA [Log #/volume] in Specimen
                21493358,  # HHV-6 DNA [Presence] in Cerebral spinal fluid
                3031625,  # HHV-6 DNA [#/volume] in Blood
                3049401,  # HHV-6 DNA [Identifier] in Serum or Plasma
                3052811,  # HHV-6 DNA [Identifier] in Specimen
                1761324,  # HHV-6 DNA [Log #/volume] in Blood
                3029493,  # HHV-6 DNA [Presence] in Blood
                3965815,  # HHV-6 DNA [Units/volume] in Blood
            )),
        ),
        require_any_value=True,
    )

    INFLUENZA_A_DX = IndicatorSpec(
        label="Influenza A diagnosis",
        kind=IndicatorKind.COND_ANY_RECORDED,
        table="CDMPHI.condition_occurrence",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DESCENDANTS, ancestor_ids=(
                40483537,  # Influenza caused by Influenza A virus
            )),
        ),
    )

    INFLUENZA_B_DX = IndicatorSpec(
        label="Influenza B diagnosis",
        kind=IndicatorKind.COND_ANY_RECORDED,
        table="CDMPHI.condition_occurrence",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DESCENDANTS, ancestor_ids=(
                4080680,   # Influenza caused by Influenza B virus
            )),
        ),
    )

    HEPATITIS_E_DX = IndicatorSpec(
        label="Hepatitis E diagnosis",
        kind=IndicatorKind.COND_ANY_RECORDED,
        table="CDMPHI.condition_occurrence",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DESCENDANTS, ancestor_ids=(
                45769824,  # Viral hepatitis E
            )),
        ),
    )

    RSV_DX = IndicatorSpec(
        label="Respiratory syncytial virus (RSV) diagnosis",
        kind=IndicatorKind.COND_ANY_RECORDED,
        table="CDMPHI.condition_occurrence",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DESCENDANTS, ancestor_ids=(
                437222,    # Respiratory syncytial virus infection
            )),
        ),
    )

    CMV_DX = IndicatorSpec(
        label="Cytomegalovirus (CMV) diagnosis",
        kind=IndicatorKind.COND_ANY_RECORDED,
        table="CDMPHI.condition_occurrence",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DESCENDANTS, ancestor_ids=(
                440032,    # Cytomegalovirus infection
            )),
        ),
    )

    REMDESIVIR = IndicatorSpec(
        label="Remdesivir exposure (any; descendants)",
        kind=IndicatorKind.DRUG_ANY_RECORDED,
        table="CDMPHI.drug_exposure",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DESCENDANTS, ancestor_ids=(37499271,)),
        ),
    )

    NIRMATRELVIR = IndicatorSpec(
        label="Nirmatrelvir exposure (any; descendants)",
        kind=IndicatorKind.DRUG_ANY_RECORDED,
        table="CDMPHI.drug_exposure",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DESCENDANTS, ancestor_ids=(702530,)),
        ),
    )

    RITONAVIR = IndicatorSpec(
        label="Ritonavir exposure (any; descendants)",
        kind=IndicatorKind.DRUG_ANY_RECORDED,
        table="CDMPHI.drug_exposure",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DESCENDANTS, ancestor_ids=(1748921,)),
        ),
    )

    # ATC class 21603127 (direct acting antivirals) also holds HIV, herpes, hepatitis and influenza drugs.
    OTHER_COVID_DAAS = IndicatorSpec(
        label="Other COVID-19 antiviral: molnupiravir",
        kind=IndicatorKind.DRUG_ANY_RECORDED,
        table="CDMPHI.drug_exposure",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DESCENDANTS, ancestor_ids=(
                702536,    # molnupiravir
            )),
        ),
    )

    ANY_COVID_ANTIVIRAL = IndicatorSpec(
        label="Any COVID-19 antiviral: remdesivir, nirmatrelvir or molnupiravir",
        kind=IndicatorKind.DRUG_ANY_RECORDED,
        table="CDMPHI.drug_exposure",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DESCENDANTS, ancestor_ids=(
                37499271,  # remdesivir
                702530,    # nirmatrelvir
                702536,    # molnupiravir
            )),
        ),
    )

    REPEATED_COVID_ANTIVIRAL = IndicatorSpec(
        label="Repeated COVID-19 antiviral treatment (>=2 courses, >=14d apart)",
        kind=IndicatorKind.DRUG_EPISODES_GAP,
        table="CDMPHI.drug_exposure",
        rxnorm_ingredient_names=("REMDESIVIR", "NIRMATRELVIR", "MOLNUPIRAVIR"),
        episode_gap_days=14,
        min_episodes=2,
    )

    RECURRENT_RESPIRATORY_INFECTION = IndicatorSpec(
        label="Recurrent respiratory tract infections (>=2 episodes >=30d apart), without COVID-19",
        kind=IndicatorKind.COND_EPISODES_GAP,
        table="CDMPHI.condition_occurrence",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DESCENDANTS, ancestor_ids=(
                4181583,   # Upper respiratory infection
                4175297,   # Lower respiratory tract infection
                255848,    # Pneumonia
                260139,    # Acute bronchitis
            )),
        ),
        exclude_ancestor_ids=COVID_RESPIRATORY_ANCESTORS,
        exclude_concept_ids=UNSPECIFIED_VIRAL_PNEUMONIA,
        episode_gap_days=30,
        min_episodes=2,
    )


VIRAL_INDICATOR_LIST = [
    # ── SARS-CoV-2 persistence + herpesvirus reactivation only ──
    ViralIndicator.REPEATED_POS_SARS_COV2_TEST,
    # Persistent positivity (new) -- tighter reservoir-hypothesis operationalization
    ViralIndicator.PERSISTENT_POS_SARS_COV2_STRICT,
    ViralIndicator.PERSISTENT_POS_SARS_COV2_14D,    # v3 threshold sensitivity (14d)
    ViralIndicator.PERSISTENT_POS_SARS_COV2_ANY,
    ViralIndicator.REPEATED_COVID_DX,
    ViralIndicator.EBV_PCR_ANY_VALUE,
    ViralIndicator.CMV_PCR_ANY_VALUE,
    ViralIndicator.CMV_DX,
    ViralIndicator.HHV6_PCR_ANY_VALUE,
    # Antiviral treatment (kept — exposure, not workup)
    ViralIndicator.REMDESIVIR,
    ViralIndicator.NIRMATRELVIR,
    ViralIndicator.RITONAVIR,
    ViralIndicator.OTHER_COVID_DAAS,
    ViralIndicator.ANY_COVID_ANTIVIRAL,
    ViralIndicator.REPEATED_COVID_ANTIVIRAL,
]


# ============================================================================
# Immuno-Inflammatory
# ============================================================================

class ImmunoIndicator(Enum):
    """Immuno-inflammatory dysregulation indicators."""

    ANY_IL6 = IndicatorSpec(
        label="Cytokine activity: IL-6 measured (any result recorded) [measurement + observation]",
        kind=IndicatorKind.MEAS_OR_OBS_ANY,
        table="CDMPHI.measurement",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.LOINC_CODES, loinc_codes=("26881-3",)),
            ConceptSpec(kind=ConceptSourceKind.DIRECT_IDS, direct_ids=(4332015, 42529420)),
        ),
        obs_concept_ids=(4150054,),
        require_any_value=True,
    )

    ANY_TNFA = IndicatorSpec(
        label="Cytokine activity: TNF-alpha measured (any result recorded) [measurement + observation]",
        kind=IndicatorKind.MEAS_OR_OBS_ANY,
        table="CDMPHI.measurement",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.NAME_PATTERN, name_patterns=("%TNF%ALPHA%", "%TUMOR NECROSIS FACTOR%"), domain_id="Measurement"),
            ConceptSpec(kind=ConceptSourceKind.DIRECT_IDS, direct_ids=(4225604,)),
        ),
        obs_concept_ids=(4216487,),
        exclude_concept_ids=(46235360,),   # TNF receptor superfamily member 1A
        require_any_value=True,
    )

    ANY_IL12 = IndicatorSpec(
        label="Cytokine activity: IL-12 measured (any result recorded)",
        kind=IndicatorKind.MEAS_ANY_RECORDED,
        table="CDMPHI.measurement",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DESCENDANTS, ancestor_ids=(3034621,)),  # was: 37046229 (non-standard)
        ),
        require_any_value=True,
    )

    ANY_LYMPH_ABS = IndicatorSpec(
        label="Immune cell imbalance: Lymphocyte absolute count measured (any result)",
        kind=IndicatorKind.MEAS_ANY_RECORDED,
        table="CDMPHI.measurement",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.LOINC_CODES, loinc_codes=("731-0", "26474-7")),
            ConceptSpec(kind=ConceptSourceKind.DIRECT_IDS, direct_ids=(37208689,)),
            ConceptSpec(kind=ConceptSourceKind.DESCENDANTS, ancestor_ids=(4254663,)),
        ),
        require_any_value=True,
    )

    ANY_NEUT_ABS = IndicatorSpec(
        label="Immune cell imbalance: Neutrophil absolute count measured (any result)",
        kind=IndicatorKind.MEAS_ANY_RECORDED,
        table="CDMPHI.measurement",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.LOINC_CODES, loinc_codes=("751-8", "26499-4")),
            ConceptSpec(kind=ConceptSourceKind.DIRECT_IDS, direct_ids=(4148615,)),
        ),
        require_any_value=True,
    )

    NLR_COMPUTABLE = IndicatorSpec(
        label="Immune cell imbalance: NLR computable (neutrophils & lymphocytes numeric same date)",
        kind=IndicatorKind.MEAS_PAIRED_SAME_DATE_NUMERIC,
        table="CDMPHI.measurement",
        left_concepts=ConceptSpec(kind=ConceptSourceKind.LOINC_CODES, loinc_codes=("731-0", "26474-7")),
        right_concepts=ConceptSpec(kind=ConceptSourceKind.LOINC_CODES, loinc_codes=("751-8", "26499-4")),
    )

    PERSISTENT_CRP = IndicatorSpec(
        label="Repeated inflammatory labs: CRP > 10 mg/L in >=2 episodes >=30d apart",
        kind=IndicatorKind.MEAS_ELEV_EPISODES_GAP,
        table="CDMPHI.measurement",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.LOINC_CODES, loinc_codes=("1988-5", "30522-7")),
            ConceptSpec(kind=ConceptSourceKind.DIRECT_IDS, direct_ids=(4208414,)),
        ),
        elevated_above=10.0,
        allowed_units=("mg/l", ""),
        episode_gap_days=30,
        min_episodes=2,
    )

    NEUTROPHIL_ANTIBODY_OBS = IndicatorSpec(
        label="Immune cell imbalance: Neutrophil antibody observed (any result recorded) [OBSERVATION domain]",
        kind=IndicatorKind.OBS_ANY_RECORDED,
        table="CDMPHI.observation",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DIRECT_IDS, direct_ids=(35624339,)),
        ),
        require_any_value=True,
    )

    IMMUNOMOD_DRUGS = IndicatorSpec(
        label="Immunomodulatory therapy: systemic corticosteroids, DMARDs, biologics and JAK inhibitors",
        kind=IndicatorKind.DRUG_INGREDIENT_DESC,
        table="CDMPHI.drug_exposure",
        rxnorm_ingredient_names=(
            "prednisone", "prednisolone", "methylprednisolone", "dexamethasone", "hydrocortisone",
            "methotrexate", "azathioprine", "mycophenolate mofetil", "leflunomide", "sulfasalazine", "hydroxychloroquine",
            "adalimumab", "infliximab", "etanercept", "rituximab", "tocilizumab", "abatacept", "ustekinumab",
            "tofacitinib", "baricitinib", "upadacitinib",
        ),
        source_value_patterns=(
            "%prednisone%", "%dexamethasone%", "%methylprednisolone%",
            "%methotrexate%", "%hydroxychloroquine%", "%rituximab%", "%tocilizumab%",
        ),
        exclude_source_patterns=LOCAL_DRUG_FORMS,
    )

    PNEUMONIA_DX = IndicatorSpec(
        label="Pneumonia diagnosis, without COVID-19 pneumonia",
        kind=IndicatorKind.COND_ANY_RECORDED,
        table="CDMPHI.condition_occurrence",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DESCENDANTS, ancestor_ids=(
                255848,    # Pneumonia
            )),
        ),
        exclude_ancestor_ids=COVID_RESPIRATORY_ANCESTORS,
        exclude_concept_ids=UNSPECIFIED_VIRAL_PNEUMONIA,
    )

    LYME_DISEASE_DX = IndicatorSpec(
        label="Lyme disease diagnosis",
        kind=IndicatorKind.COND_ANY_RECORDED,
        table="CDMPHI.condition_occurrence",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DESCENDANTS, ancestor_ids=(
                440638,    # Lyme disease
            )),
        ),
    )

    # Vaginal and skin candidiasis are left out: they are common without immunosuppression.
    OPPORTUNISTIC_INFECTION = IndicatorSpec(
        label="Opportunistic infection suggesting immunosuppression",
        kind=IndicatorKind.COND_ANY_RECORDED,
        table="CDMPHI.condition_occurrence",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.DESCENDANTS, ancestor_ids=(
                29735,     # Candidiasis of mouth
                28974,     # Candidiasis of the esophagus
                260041,    # Candidiasis of lung
                4331364,   # Candidemia
                440653,    # Toxoplasmosis
                440035,    # Cryptococcosis
                433134,    # Histoplasmosis
                434281,    # Aspergillosis
                438350,    # Pneumocystosis
            )),
        ),
    )


IMMUNO_INDICATOR_LIST = [
    # ── autoimmunity + cytokine/complement activation ──
    # Cytokines (now cross-domain: measurement + observation)
    ImmunoIndicator.ANY_IL6,
    ImmunoIndicator.ANY_TNFA,
    ImmunoIndicator.ANY_IL12,
    # Immune cell markers
    ImmunoIndicator.ANY_LYMPH_ABS,
    ImmunoIndicator.ANY_NEUT_ABS,
    ImmunoIndicator.NLR_COMPUTABLE,
    # Persistent inflammation
    ImmunoIndicator.PERSISTENT_CRP,
    # Immunomodulatory therapy (exposure, not workup)
    ImmunoIndicator.IMMUNOMOD_DRUGS,
    ImmunoIndicator.NEUTROPHIL_ANTIBODY_OBS,
    # Acquired immune dysfunction markers (reclassified from viral / reframed)
    ImmunoIndicator.PNEUMONIA_DX,
    ImmunoIndicator.LYME_DISEASE_DX,
    ImmunoIndicator.OPPORTUNISTIC_INFECTION,
    ViralIndicator.INFLUENZA_A_DX,           # moved from viral (Phetsouphanh 2022)
    ViralIndicator.INFLUENZA_B_DX,           # moved from viral
    ViralIndicator.RSV_DX,                   # moved from viral
    ViralIndicator.HEPATITIS_E_DX,           # moved from viral (acute infection)
    ViralIndicator.RECURRENT_RESPIRATORY_INFECTION,  # moved from viral
]


# ============================================================================
# Endothelial Dysfunction & Thrombosis
# ============================================================================

class EndoIndicator(Enum):
    """Endothelial dysfunction and immune thrombosis indicators."""

    # COMPLEMENT_ACTIVITY removed 2026-07-17: superseded by the EnhImmuno
    # complement panel (C3/C4/CH50 ordered).  Its LOINC 11572-5 was actually RF.
    ANTICOAG_THERAPY = IndicatorSpec(
        label="Anticoagulation therapy (heparin/DOACs/warfarin)",
        kind=IndicatorKind.DRUG_INGREDIENT_DESC,
        table="CDMPHI.drug_exposure",
        rxnorm_ingredient_names=(
            "HEPARIN", "WARFARIN", "APIXABAN", "RIVAROXABAN",
            "DABIGATRAN ETEXILATE", "EDOXABAN", "ENOXAPARIN",
            "DALTEPARIN", "FONDAPARINUX",
        ),
        source_value_patterns=(
            "%heparin%", "%warfarin%", "%apixaban%", "%eliquis%",
            "%rivaroxaban%", "%xarelto%", "%enoxaparin%", "%lovenox%",
        ),
        exclude_source_patterns=HEPARIN_LINE_SOLUTIONS,
        notes="Uses ingredient name matching + descendants (RxNorm); validate locally",
    )

    APHERESIS = IndicatorSpec(
        label="Apheresis (plasmapheresis / therapeutic plasma exchange)",
        kind=IndicatorKind.PROC_NAME_PATTERN,
        table="CDMPHI.procedure_occurrence",
        concept_name_patterns=(
            "%PLASMAPHERESIS%",
            "%THERAPEUTIC PLASMA EXCHANGE%",
            "%PLASMA EXCHANGE%",
        ),
        notes="Low frequency but specific; validate concept set locally",
    )

    REPEATED_DDIMER_TESTING = IndicatorSpec(
        label="Repeated D-dimer testing (>=2 rows)",
        kind=IndicatorKind.MEAS_REPEAT_AT_LEAST_N,
        table="CDMPHI.measurement",
        concepts_any_of=(
            ConceptSpec(kind=ConceptSourceKind.LOINC_CODES, loinc_codes=("48065-7",)),  # was: ("48065-7", "3246-6", "71425-3"); 3246-6 deprecated, 71425-3 = NT-proBNP (wrong analyte)
        ),
        min_count_per_person=2,
        notes="Row-count proxy for data richness (not episode-based)",
    )

    REPEATED_ANTICOAG_EXPOSURE = IndicatorSpec(
        label="Repeated anticoagulant exposure (>=2 rows)",
        kind=IndicatorKind.DRUG_REPEAT_AT_LEAST_N,
        table="CDMPHI.drug_exposure",
        rxnorm_ingredient_names=(
            "HEPARIN", "WARFARIN", "APIXABAN", "RIVAROXABAN",
            "DABIGATRAN ETEXILATE", "EDOXABAN", "ENOXAPARIN",
            "DALTEPARIN", "FONDAPARINUX",
        ),
        min_count_per_person=2,
        exclude_source_patterns=HEPARIN_LINE_SOLUTIONS,
        notes="Row-count proxy for data richness; ingredient descendants via RxNorm",
    )


ENDO_INDICATOR_LIST = [
    # ── thrombo-inflammation + vascular/cardiac/renal injury ──
    EndoIndicator.ANTICOAG_THERAPY,
    EndoIndicator.APHERESIS,
    EndoIndicator.REPEATED_DDIMER_TESTING,
    EndoIndicator.REPEATED_ANTICOAG_EXPOSURE,
]
