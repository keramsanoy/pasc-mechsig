# Feature Codings & Concept Reference

Every concept ID, LOINC code, RxNorm ingredient, SNOMED ancestor and `source_value` pattern behind the
features. The code is authoritative.

1. [`baseline_antony`](#1-baseline_antony): reproduction of Antony et al. (families A–E)
2. [`baseline_ext`](#2-baseline_ext): routine extension
3. [Mechanism features](#3-mechanism-features) (generated from the code by
   `python scripts/make_feature_catalog.py --docs`)
4. [Symptom mapping with OMOP2OBO](#4-symptom-mapping-with-omop2obo)
5. [Rules and concept resolution](#5-rules-and-concept-resolution)

`scripts/check_concepts.py` compares every concept with the CDM vocabulary before an extraction. The official
names it expects are in [expected_concepts.csv](../src/pasc/config/expected_concepts.csv).

**Descendants of a diagnosis** include concepts that the vocabulary has retired but the records still use. They take
the place of their official replacement or of the concept given in
[retired_conditions.csv](../src/pasc/config/retired_conditions.csv); see
[retired.py](../src/pasc/features/retired.py).

**Windows.** Clinical features of the acute phase use the feature window. For inpatients discharged later it
runs to the discharge date, but never beyond day 90 after the index date (`FEATURE_MAX_DAY` in
[window.py](../src/pasc/config/window.py)). Mechanism features always end with the feature window.

---

## 1. `baseline_antony`

Built in [antony.py](../src/pasc/features/antony.py).

### 1A. Comorbidities

`condition_occurrence` on or before the index date, with all descendants of these ancestors:

| Feature | Ancestors |
|---|---|
| f_comor_mi | 4329847 Myocardial infarction |
| f_comor_chf | 316139 Heart failure |
| f_comor_pvd | 321052 Peripheral vascular disease, 442774 Intermittent claudication, without the descendants of 4186213 Jaw claudication and 4316222 Venous intermittent claudication |
| f_comor_cerebrovascular | 381591 Cerebrovascular disease, 443454 Cerebral infarction, 376713 Cerebral hemorrhage, without the descendants of 42872427 Cerebral hemorrhage due to trauma and 4174299 Perinatal intracranial hemorrhage |
| f_comor_dementia | 4182210 Dementia |
| f_comor_chronic_pulm | 255573 Chronic obstructive lung disease, 317009 Asthma, 256449 Bronchiectasis, 4119786 Interstitial lung disease, 4197819 Fibrosis of lung, 255841 Chronic bronchitis |
| f_comor_rheumatic | the 16 ancestors in `RHEUMATIC_ANCESTOR_IDS`, shared with the indicator `NEW_RHEUM_DX` |
| f_comor_peptic_ulcer | 4027663 Peptic ulcer |
| f_comor_liver_mild | 4212540 Chronic liver disease |
| f_comor_diabetes_complicated | 442793 Complication due to diabetes mellitus |
| f_comor_diabetes_uncomplicated | 201820 Diabetes mellitus, without the descendants of 442793 |
| f_comor_hemiplegia | 374022 Hemiplegia, 192606 Paraplegia, 4065756 Hemiparesis, 44782781 Hemiplegia and/or hemiparesis following stroke, 374914 Tetraplegia |
| f_comor_renal | 46271022 Chronic kidney disease |
| f_comor_cancer | 443392 Malignant neoplasm |
| f_comor_hiv | 439727 HIV |
| f_comor_cardiovascular | 134057 Disorder of cardiovascular system |
| f_comor_cad | 4185932 Ischemic heart disease, 317576 Coronary arteriosclerosis |
| f_comor_obesity | 433736 Obesity, 4215968 Obese |
| f_comor_depression | 440383 Depressive disorder, 3656234 Depressive episode |
| f_comor_anxiety | 442077 Anxiety disorder |
| f_comor_autoimmune | 434621 Autoimmune disease |
| f_comor_hypertension | 316866 Hypertensive disorder, 442604 Hypertensive heart disease, 201313 Hypertensive renal disease |

### 1B. Acute symptoms

`condition_occurrence` in the acute window. The columns `f_sym_hpo_*` use the
[OMOP2OBO mapping](#4-symptom-mapping-with-omop2obo) to the HPO term, except for the symptoms whose mapping does
not fit; those use SNOMED descendants (`SYMPTOM_SNOMED_OVERRIDES`):

| Symptom | Definition |
|---|---|
| fever, cough, fatigue, headache, anosmia, diarrhea, chest pain, arthralgia, abdominal pain, dizziness, rhinorrhea, congestion | concepts mapped to HP:0001945, HP:0012735, HP:0012378, HP:0002315, HP:0000458, HP:0002014, HP:0100749, HP:0002829, HP:0002027, HP:0002321, HP:0031417, HP:0001742 |
| myalgia | concepts mapped to HP:0003326, without those named "claudication" |
| dyspnea | descendants of 312437 Dyspnea |
| nausea | descendants of 31967 Nausea |
| vomiting | descendants of 441408 Vomiting, without 26727 Hematemesis |
| ageusia | descendants of 4289517 Loss of taste |
| malaise | descendants of 4272240 Malaise |
| sore throat | descendants of 259153 Pain in throat and 4147326 Sore throat symptom |

### 1C. Acute drugs

`drug_exposure` in the acute window, mapped to RxNorm ingredients. Ingredients recorded in at least 1 % of the
whole cohort become columns `f_drug_<ingredient>`; this threshold is applied before the train-test split and does
not use the outcome. `f_drug_corticosteroid_any` is the union of prednisone, dexamethasone, methylprednisolone,
hydrocortisone, prednisolone, betamethasone and triamcinolone.

### 1D. Demographics

`f_age` at the index date, `f_sex_female` (8532), `f_sex_male` (8507), `f_sex_unknown`. Race and ethnicity are used
for the cohort description only.

### 1E. Inpatient treatment

| Feature | Definition |
|---|---|
| f_tx_los | days from the index date to discharge, at most 90 |
| f_tx_imv | procedure below 4230167, procedure 2106469 (CPT code of emergency endotracheal intubation, a non-standard concept) or ventilation mode observation 3004921 |
| f_tx_ecmo | procedure below 4052536, or a procedure whose name starts with "extracorporeal membrane oxygenation" |
| f_tx_remdesivir | drug below 37499271 |

---

## 2. `baseline_ext`

Built in [extended.py](../src/pasc/features/extended.py), added to `baseline_antony`.

### 2A. Body measures and lifestyle, on or before the index date

| Feature | Definition |
|---|---|
| f_ext_bmi_last, f_ext_sbp_last, f_ext_dbp_last | last numeric value of 3038553, 3004249, 3012888 |
| f_ext_smoking_any | current smoking: the most recent informative answer to 761009 (smoking assessment), else 4062492 (tobacco usage screening), is one of `SMOKING_CURRENT_ANSWERS` |
| f_ext_alcohol_any | current alcohol use: the most recent informative answer to 37016963 (assessment of alcohol use) is 45766930 |

Former use, never, and no recorded status are 0. "Not asked", "unknown" and "smoker, current status unknown" are
not informative and are skipped.

### 2B. Acute severity

Inpatient visits (9201, 262) are cut at day 90 after the index date.

| Feature | Definition |
|---|---|
| f_ext_hosp_acute, f_ext_n_admissions, f_ext_los_max | inpatient visits that overlap the acute window: any, number, longest stay |
| f_ext_icu_obs | observation 1259883, or a source value with an intensive care word |
| f_ext_icu_care_site | measurement 706367 |
| f_ext_icu_site_kw | care site of such a visit with an intensive care word |
| f_ext_icu_any | any of the three |
| f_ext_spo2_any, f_ext_spo2_min | oxygen saturation 3013502: any, lowest value |
| f_ext_vent_any | ventilation mode observation 3004921 |

Intensive care words, matched as whole words: icu, micu, sicu, picu, cicu, ccu, intensive, critical care.

### 2C. Variant waves

| Feature | Index date |
|---|---|
| f_ext_wave_ancestral_1 | 2020-02-09 to 2020-08-30 |
| f_ext_wave_iota_alpha_2 | 2020-08-31 to 2021-06-20 |
| f_ext_wave_delta_3 | 2021-06-21 to 2021-10-31 |
| f_ext_wave_delta_omicron_4 | 2021-11-01 to 2022-03-06 |
| f_ext_wave_omicron_ba2_ba5_5 | 2022-03-07 to 2022-07-18 |

Other index dates have 0 in all five. `f_ext_index_year_month` is extracted but withheld from every model
(`PASC_DROP_INDEX_CALENDAR`).

### 2D. COVID-19 vaccination before the index date

A drug record on or after 14 December 2020 counts if its concept is in `COVID_VAX_ANY_CVX`, or if its source name
contains "covid" and one of: pfizer, biontech, comirnaty, moderna, spikevax (mRNA), janssen, johnson, astrazeneca,
vaxzevria (vector), vaccin, vacc, novavax. Features: `f_ext_vax_any`, `f_ext_vax_dose_count` (distinct dates),
`f_ext_vax_boosted` (three or more), `f_ext_vax_mrna_any`, `f_ext_vax_vector_any`.

### 2E. Additional acute symptoms

`condition_occurrence` in the acute window, with all descendants:

| Feature | Ancestors | Without the descendants of |
|---|---|---|
| f_ext_sym_palpitations | 315078 Palpitations | |
| f_ext_sym_neurocog | 46271045 Neurocognitive disorder, 443432 Impaired cognition | 4182210 Dementia, 40277917 Intellectual disability |
| f_ext_sym_insomnia | 436962 Insomnia | |
| f_ext_sym_tachycardia | 444070 Tachycardia | 313217 Atrial fibrillation, 314665 Atrial flutter |

### 2F. Chronic viral hepatitis

`f_ext_hepatitis_b` 4281232 and `f_ext_hepatitis_c` 197494, on or before the index date.

### 2G. SARS-CoV-2 antibody tests, up to the end of the acute window

Tests with LOINC 94661-6, 94563-4, 94769-7, 94505-5, 94762-2 or 94564-2. Positive: 45884084, 45877985, 45881802;
negative: 45878583, 45880296, 45884092.

| Feature | Definition |
|---|---|
| f_ext_sars_cov2_ab_ever_positive, _ever_negative | any positive, any negative result |
| f_ext_sars_cov2_ab_n_tests | number of positive or negative results |
| f_ext_sars_cov2_ab_wave_at_first_positive | period (1 to 5 as in 2C, 6 = other date) of the first positive result; 0 = none |
| f_ext_sars_cov2_ab_n_titer_measurements | number of numeric results |

### 2H. Engagement control

`f_eng_n_encounters_pre_index_1y`: visits that start in the 365 days before the index date. It is forced past the
prevalence filter and Boruta into every model from `baseline_ext` on.

Counts of utilization in the acute window were removed during development, because they acted as near-sufficient
statistics for the mechanism test indicators, and a post-acute encounter count was removed because it leaked the
outcome.

---

## 3. Mechanism features

<!-- generated by scripts/make_feature_catalog.py --docs: begin -->

### Indicators: viral

| Indicator | Event | Rule | Codes |
|---|---|---|---|
| REPEATED_POS_SARS_COV2_TEST | Repeated positive PCR/antigen tests (>=2 positives) | MEAS_REPEAT_AT_LEAST_N, at least 2 records | concepts: 706169; 586526; 706170; 706163; 723476<br>results: 45884084; 45877985 |
| PERSISTENT_POS_SARS_COV2_STRICT | Persistent SARS-CoV-2 positivity (index pos + >=1 in-window positive >=21d post-index, no intervening negative) | MEAS_PERSISTENT_POSITIVITY, positive on day 21 or later, the index date counts as the first positive | concepts: 706169; 586526; 706170; 706163; 723476<br>LOINC: 94500-6; 94309-2; 94759-8; 94660-8; 94306-8; 94531-1; 94534-5; 94565-9; 94308-4; 95406-5; 94640-0; 94558-4<br>results: 45884084; 45877985; 36715206; 45880296; 45878583; 1261264 |
| PERSISTENT_POS_SARS_COV2_14D | Persistent SARS-CoV-2 positivity (index pos + >=1 in-window positive >=14d post-index, no intervening negative) | MEAS_PERSISTENT_POSITIVITY, positive on day 14 or later, the index date counts as the first positive | concepts: 706169; 586526; 706170; 706163; 723476<br>LOINC: 94500-6; 94309-2; 94759-8; 94660-8; 94306-8; 94531-1; 94534-5; 94565-9; 94308-4; 95406-5; 94640-0; 94558-4<br>results: 45884084; 45877985; 36715206; 45880296; 45878583; 1261264 |
| PERSISTENT_POS_SARS_COV2_ANY | Persistent SARS-CoV-2 positivity (>=2 positives, no negative between; any timing) | MEAS_PERSISTENT_POSITIVITY | concepts: 706169; 586526; 706170; 706163; 723476<br>LOINC: 94500-6; 94309-2; 94759-8; 94660-8; 94306-8; 94531-1; 94534-5; 94565-9; 94308-4; 95406-5; 94640-0; 94558-4<br>results: 45884084; 45877985; 36715206; 45880296; 45878583; 1261264 |
| REPEATED_COVID_DX | Repeated COVID-19 diagnoses (>=2 episodes >=30d apart) | COND_EPISODES_GAP, at least 2 episodes, 30 or more days apart | concepts: 37311061 |
| EBV_PCR_ANY_VALUE | EBV DNA test (any result/value recorded) | MEAS_ANY_RECORDED, with a result | concepts: 3050637; 3032629; 3043849; 3037329; 3017470; 3014258; 3000453; 3050079; 1761893; 1761344<br>source value like: `%ebv%pcr%; %epstein%pcr%` |
| CMV_PCR_ANY_VALUE | CMV DNA test (any result/value recorded) | MEAS_ANY_RECORDED, with a result | concepts: 43055120; 43055121; 3036319; 3020229; 3011927<br>descendants of: 37172169<br>source value not like: `%elisa%` |
| CMV_DX | Cytomegalovirus (CMV) diagnosis | COND_ANY_RECORDED | descendants of: 440032 |
| HHV6_PCR_ANY_VALUE | HHV-6 DNA test (any result/value recorded) | MEAS_ANY_RECORDED, with a result | concepts: 3047693; 3049314; 21493358; 3031625; 3049401; 3052811; 1761324; 3029493; 3965815 |
| REMDESIVIR | Remdesivir exposure (any; descendants) | DRUG_ANY_RECORDED | descendants of: 37499271 |
| NIRMATRELVIR | Nirmatrelvir exposure (any; descendants) | DRUG_ANY_RECORDED | descendants of: 702530 |
| RITONAVIR | Ritonavir exposure (any; descendants) | DRUG_ANY_RECORDED | descendants of: 1748921 |
| OTHER_COVID_DAAS | Other COVID-19 antiviral: molnupiravir | DRUG_ANY_RECORDED | descendants of: 702536 |
| ANY_COVID_ANTIVIRAL | Any COVID-19 antiviral: remdesivir, nirmatrelvir or molnupiravir | DRUG_ANY_RECORDED | descendants of: 37499271; 702530; 702536 |
| REPEATED_COVID_ANTIVIRAL | Repeated COVID-19 antiviral treatment (>=2 courses, >=14d apart) | DRUG_EPISODES_GAP, at least 2 episodes, 14 or more days apart | ingredients: REMDESIVIR; NIRMATRELVIR; MOLNUPIRAVIR |
| EBV_EARLY_ANTIGEN | EBV early antigen antibody (reactivation marker) | MEAS_ANY_RECORDED, with a result | concepts: 3029892; 3006627; 3011390<br>source value like: `%ebv%early antigen%; %ebv%ea-d%` |
| EBV_VCA_IGM | EBV capsid IgM (acute infection or reactivation marker) | MEAS_ANY_RECORDED, with a result | concepts: 3007844<br>source value like: `%ebv%vca%igm%; %ebv%capsid%igm%` |
| SARS_COV2_NUCLEOCAPSID_IGG | SARS-CoV-2 nucleocapsid IgG (prior infection marker) | MEAS_ANY_RECORDED, with a result | concepts: 1988397<br>source value like: `%nucleocapsid%igg%; %sars%cov%nucleocapsid%; %covid%nucleocapsid%` |
| SARS_COV2_IGG_MEASURED | SARS-CoV-2 IgG measured (any target) | MEAS_ANY_RECORDED, with a result | concepts: 706177; 723474; 1988202<br>source value like: `%sars%igg%; %covid%igg%` |
| SARS_COV2_IGM | SARS-CoV-2 IgM (early/acute humoral response) | MEAS_ANY_RECORDED, with a result | concept name like: `%SARS%COV%2%IGM%`<br>source value like: `%sars%cov%igm%; %covid%igm%` |

### Indicators: immunoinflammatory

| Indicator | Event | Rule | Codes |
|---|---|---|---|
| ANY_IL6 | Cytokine activity: IL-6 measured (any result recorded) [measurement + observation] | MEAS_OR_OBS_ANY, with a result | concepts: 4332015; 42529420; 4150054<br>LOINC: 26881-3 |
| ANY_TNFA | Cytokine activity: TNF-alpha measured (any result recorded) [measurement + observation] | MEAS_OR_OBS_ANY, with a result | concepts: 4225604; 4216487<br>concept name like: `%TNF%ALPHA%; %TUMOR NECROSIS FACTOR%`<br>not the concepts: 46235360 |
| ANY_IL12 | Cytokine activity: IL-12 measured (any result recorded) | MEAS_ANY_RECORDED, with a result | descendants of: 3034621 |
| ANY_LYMPH_ABS | Immune cell imbalance: Lymphocyte absolute count measured (any result) | MEAS_ANY_RECORDED, with a result | concepts: 37208689<br>descendants of: 4254663<br>LOINC: 731-0; 26474-7 |
| ANY_NEUT_ABS | Immune cell imbalance: Neutrophil absolute count measured (any result) | MEAS_ANY_RECORDED, with a result | concepts: 4148615<br>LOINC: 751-8; 26499-4 |
| NLR_COMPUTABLE | Immune cell imbalance: NLR computable (neutrophils & lymphocytes numeric same date) | MEAS_PAIRED_SAME_DATE_NUMERIC | LOINC: 731-0; 26474-7; 751-8; 26499-4 |
| PERSISTENT_CRP | Repeated inflammatory labs: CRP > 10 mg/L in >=2 episodes >=30d apart | MEAS_ELEV_EPISODES_GAP, at least 2 episodes, 30 or more days apart, above 10 | concepts: 4208414<br>LOINC: 1988-5; 30522-7<br>units: mg/l; (none) |
| IMMUNOMOD_DRUGS | Immunomodulatory therapy: systemic corticosteroids, DMARDs, biologics and JAK inhibitors | DRUG_INGREDIENT_DESC | ingredients: prednisone; prednisolone; methylprednisolone; dexamethasone; hydrocortisone; methotrexate; azathioprine; mycophenolate mofetil; leflunomide; sulfasalazine; hydroxychloroquine; adalimumab; infliximab; etanercept; rituximab; tocilizumab; abatacept; ustekinumab; tofacitinib; baricitinib; upadacitinib<br>source value like: `%prednisone%; %dexamethasone%; %methylprednisolone%; %methotrexate%; %hydroxychloroquine%; %rituximab%; %tocilizumab%`<br>source value not like: `%cream%; %ointment%; %lotion%; %topical%; % gel%; %eye%; %ear %; %ophth%; %otic%; %nasal%; %suppos%; %rectal%; %enema%; %shampoo%; %foam%; %mouth%` |
| NEUTROPHIL_ANTIBODY_OBS | Immune cell imbalance: Neutrophil antibody observed (any result recorded) [OBSERVATION domain] | OBS_ANY_RECORDED, with a result | concepts: 35624339 |
| PNEUMONIA_DX | Pneumonia diagnosis, without COVID-19 pneumonia | COND_ANY_RECORDED | descendants of: 255848<br>not the descendants of: 3661408; 40479642<br>not the concepts: 261326 |
| LYME_DISEASE_DX | Lyme disease diagnosis | COND_ANY_RECORDED | descendants of: 440638 |
| OPPORTUNISTIC_INFECTION | Opportunistic infection suggesting immunosuppression | COND_ANY_RECORDED | descendants of: 29735; 28974; 260041; 4331364; 440653; 440035; 433134; 434281; 438350 |
| INFLUENZA_A_DX | Influenza A diagnosis | COND_ANY_RECORDED | descendants of: 40483537 |
| INFLUENZA_B_DX | Influenza B diagnosis | COND_ANY_RECORDED | descendants of: 4080680 |
| RSV_DX | Respiratory syncytial virus (RSV) diagnosis | COND_ANY_RECORDED | descendants of: 437222 |
| HEPATITIS_E_DX | Hepatitis E diagnosis | COND_ANY_RECORDED | descendants of: 45769824 |
| RECURRENT_RESPIRATORY_INFECTION | Recurrent respiratory tract infections (>=2 episodes >=30d apart), without COVID-19 | COND_EPISODES_GAP, at least 2 episodes, 30 or more days apart | descendants of: 4181583; 4175297; 255848; 260139<br>not the descendants of: 3661408; 40479642<br>not the concepts: 261326 |
| COMPLEMENT_C3_ORDERED | Complement C3 test with result | MEAS_ANY_RECORDED, with a result | LOINC: 4485-9<br>source value like: `%complement c3%; %complement 3%` |
| COMPLEMENT_C4_ORDERED | Complement C4 test with result | MEAS_ANY_RECORDED, with a result | LOINC: 4498-2<br>source value like: `%complement c4%; %complement 4%`<br>not the concepts: 3022420 |
| COMPLEMENT_CH50_ORDERED | Complement CH50/AH50 test with result | MEAS_ANY_RECORDED, with a result | LOINC: 4532-8<br>concept name like: `%COMPLEMENT%CH50%; %COMPLEMENT%AH50%; %COMPLEMENT%TOTAL%HEMOLYTIC%`<br>source value like: `%ch50%; %total complement%; %total hemolytic%` |
| ANA_ORDERED | ANA test with result | MEAS_ANY_RECORDED, with a result | LOINC: 8061-4; 42254-3; 5048-4<br>source value like: `%antinuclear%antibod%; %ana %screen%; %ana %titer%` |
| RF_ORDERED | Rheumatoid factor with result | MEAS_ANY_RECORDED, with a result | LOINC: 11572-5<br>source value like: `%rheumatoid factor%` |
| ANTI_CCP_ORDERED | Anti-CCP antibody with result | MEAS_ANY_RECORDED, with a result | LOINC: 53027-9<br>concept name like: `%ANTI%CCP%; %CYCLIC CITRULLINATED PEPTIDE%`<br>source value like: `%anti%ccp%; %cyclic citrullinated%` |
| ANTIPHOSPHOLIPID_ORDERED | Any antiphospholipid antibody test with result (aCL, B2GP1, LAC) | MEAS_ANY_RECORDED, with a result | concepts: 3019174; 3032493; 40759273; 3034807; 3010297<br>concept name like: `%ANTIPHOSPHOLIPID%; %ANTICARDIOLIPIN%; %BETA-2 GLYCOPROTEIN%; %B2 GLYCOPROTEIN%; %LUPUS ANTICOAGULANT%`<br>source value like: `%antiphospholipid%; %anticardiolipin%; %lupus anticoag%; %beta-2 glycoprotein%` |
| NEW_RHEUM_DX | New rheumatologic diagnosis (none before the index date) | COND_ANY_RECORDED, none before the index date | descendants of: 80809; 257628; 134442; 80182; 80800; 254443; 255348; 313223; 606328; 4101602; 436642; 314963; 4290976; 314381; 42535714; 196431 |
| JAK_INHIBITOR | JAK inhibitor exposure in window | DRUG_INGREDIENT_DESC | ingredients: tofacitinib; baricitinib; ruxolitinib; upadacitinib<br>source value like: `%tofacitinib%; %xeljanz%; %baricitinib%; %olumiant%; %ruxolitinib%`<br>source value not like: `%cream%; %ointment%; %lotion%; %topical%; % gel%; %eye%; %ear %; %ophth%; %otic%; %nasal%; %suppos%; %rectal%; %enema%; %shampoo%; %foam%; %mouth%` |
| DMARD_INITIATION | DMARD started (none before the index date) | DRUG_INGREDIENT_DESC, none before the index date | ingredients: methotrexate; hydroxychloroquine; sulfasalazine; leflunomide; azathioprine; mycophenolate; mycophenolate mofetil; mycophenolic acid<br>source value like: `%methotrexate%; %hydroxychloroquine%; %plaquenil%; %sulfasalazine%; %leflunomide%`<br>source value not like: `%intrathecal%; %chemo%; %bicarb%` |
| IVIG_EXPOSURE | IVIG exposure in window | DRUG_INGREDIENT_DESC | ingredients: immunoglobulin G<br>source value like: `%immune glob%(g%; %immune glob%g %; %gamunex%; %gammagard%; %privigen%; %octagam%`<br>source value not like: `%hyperimmune%; %placebo%; %rho(d)%; %rhogam%; %hepatitis%; %tetanus%; %rabies%; %botul%; %cytomeg%; %varicella%; %thymocyte%` |
| ANY_IL1B | IL-1β measured (any result recorded) | MEAS_ANY_RECORDED, with a result | concept name like: `%INTERLEUKIN%1%BETA%`<br>source value like: `%il-1%beta%; %il1b%; %interleukin 1b%` |
| CD4_COUNT | CD4+ T-cell count ordered | MEAS_ANY_RECORDED, with a result | LOINC: 24467-3<br>source value like: `%cd4%count%; %cd4%abs%; %t-helper%` |
| DSDNA_ANTIBODY | Anti-dsDNA antibody with result | MEAS_ANY_RECORDED, with a result | LOINC: 5130-0; 6457-6; 34187-5<br>source value like: `%dsdna%; %double stranded dna%` |
| THYROID_AUTOANTIBODY | Thyroid autoantibody with result (TPO or thyroglobulin Ab) | MEAS_ANY_RECORDED, with a result | LOINC: 5382-7; 8098-6<br>source value like: `%thyroid peroxidase%ab%; %anti%tpo%; %thyroglobulin%ab%` |

### Indicators: endothelial

| Indicator | Event | Rule | Codes |
|---|---|---|---|
| ANTICOAG_THERAPY | Anticoagulation therapy (heparin/DOACs/warfarin) | DRUG_INGREDIENT_DESC | ingredients: HEPARIN; WARFARIN; APIXABAN; RIVAROXABAN; DABIGATRAN ETEXILATE; EDOXABAN; ENOXAPARIN; DALTEPARIN; FONDAPARINUX<br>source value like: `%heparin%; %warfarin%; %apixaban%; %eliquis%; %rivaroxaban%; %xarelto%; %enoxaparin%; %lovenox%`<br>source value not like: `%flush%; %heparin%lock%; %100 unit/ml%syringe%; %10 unit/ml%syringe%; %1,000 unit/500 ml%; %2,000 unit/1,000 ml%; %4,000 unit/1,000 ml%; %5,000 unit/500 ml%` |
| APHERESIS | Apheresis (plasmapheresis / therapeutic plasma exchange) | PROC_NAME_PATTERN | concept name like: `%PLASMAPHERESIS%; %THERAPEUTIC PLASMA EXCHANGE%; %PLASMA EXCHANGE%` |
| REPEATED_DDIMER_TESTING | Repeated D-dimer testing (>=2 rows) | MEAS_REPEAT_AT_LEAST_N, at least 2 records | LOINC: 48065-7 |
| REPEATED_ANTICOAG_EXPOSURE | Repeated anticoagulant exposure (>=2 rows) | DRUG_REPEAT_AT_LEAST_N, at least 2 records | ingredients: HEPARIN; WARFARIN; APIXABAN; RIVAROXABAN; DABIGATRAN ETEXILATE; EDOXABAN; ENOXAPARIN; DALTEPARIN; FONDAPARINUX<br>source value not like: `%flush%; %heparin%lock%; %100 unit/ml%syringe%; %10 unit/ml%syringe%; %1,000 unit/500 ml%; %2,000 unit/1,000 ml%; %4,000 unit/1,000 ml%; %5,000 unit/500 ml%` |
| VWF_ORDERED | von Willebrand factor test with result | MEAS_ANY_RECORDED, with a result | LOINC: 6014-5; 27816-8<br>source value like: `%von willebrand%; %vwf%` |
| FACTOR_VIII_ORDERED | Factor VIII activity with result | MEAS_ANY_RECORDED, with a result | LOINC: 3209-4<br>source value like: `%factor viii%; %factor 8%activity%` |
| DVT_PE | DVT or PE diagnosis | COND_ANY_RECORDED | descendants of: 4133004; 440417<br>not the descendants of: 40479606 |
| ARTERIAL_THROMBOSIS | Arterial thrombotic event (MI, stroke), without TIA | COND_ANY_RECORDED | concepts: 4329847<br>descendants of: 312327; 443454; 4310996<br>not the concepts: 37309626<br>source value not like: `%myocardial infarction type 2%; %myocardial infarction, type 2%; %type 2 myocardial infarction%; %type 2 mi (%` |
| MYOCARDITIS_PERICARDITIS | Myocarditis or pericarditis diagnosis | COND_ANY_RECORDED | descendants of: 314383; 4138837 |
| AKI_DIAGNOSIS | Acute kidney injury diagnosis | COND_ANY_RECORDED | concepts: 761083<br>descendants of: 197320; 444044; 40481064 |
| PROTEINURIA_DX | Proteinuria / albuminuria diagnosis or observation | COND_NAME_PATTERN | concept name like: `%PROTEINURIA%; %ALBUMINURIA%`<br>not named: `%ANEMIA%` |
| POTS_ORTHOSTATIC | POTS or orthostatic intolerance diagnosis | COND_NAME_PATTERN | concept name like: `%POSTURAL ORTHOSTATIC TACHYCARDIA%; %ORTHOSTATIC HYPOTENSION%; %ORTHOSTATIC INTOLERANCE%` |
| ANTIPLATELET_THERAPY | Antiplatelet therapy in window | DRUG_INGREDIENT_DESC | ingredients: clopidogrel; prasugrel; ticagrelor; dipyridamole; aspirin; cangrelor; cilostazol<br>source value like: `%clopidogrel%; %plavix%; %ticagrelor%; %brilinta%` |
| ARRHYTHMIA_DX | Arrhythmia diagnosis (any type) | COND_ANY_RECORDED | concepts: 45877319<br>descendants of: 44784217; 4103295 |

### Indicators: mast cell (combined set only)

| Indicator | Event | Rule | Codes |
|---|---|---|---|
| TRYPTASE_ORDERED | Tryptase test ordered | MEAS_ANY_RECORDED | concepts: 4007807<br>source value like: `%tryptase%` |
| H1_H2_BLOCKER | H1 or H2 blocker exposure in window | DRUG_INGREDIENT_DESC | ingredients: cetirizine; loratadine; fexofenadine; diphenhydramine; hydroxyzine; famotidine; ranitidine; levocetirizine; desloratadine; cimetidine; nizatidine<br>source value like: `%cetirizine%; %zyrtec%; %loratadine%; %claritin%; %fexofenadine%; %allegra%; %diphenhydramine%; %benadryl%; %famotidine%; %pepcid%`<br>source value not like: `%mouthwash%; %lidocaine%; %topical%; %cream%` |
| LEUKOTRIENE_ANTAGONIST | Leukotriene antagonist exposure in window | DRUG_INGREDIENT_DESC | ingredients: montelukast; zafirlukast<br>source value like: `%montelukast%; %singulair%; %zafirlukast%` |
| URTICARIA_DX | Urticaria or flushing diagnosis | COND_NAME_PATTERN | concept name like: `%URTICARIA%; %FLUSHING%; %ANGIOEDEMA%`<br>not named: `%MENOPAUS%; %CLIMACTERIC%` |

### Indicators: symptom proxies (sensitivity set only)

| Indicator | Event | Rule | Codes |
|---|---|---|---|
| GI_DX_ANY | GI diagnosis (diarrhea, abdominal pain, nausea or vomiting) in window | COND_ANY_RECORDED | descendants of: 196523; 200219; 31967; 441408<br>not the descendants of: 194696; 26727 |
| RESP_DX_ANY | Respiratory symptoms (cough, dyspnea) in window | COND_ANY_RECORDED | descendants of: 254761; 312437 |

### Laboratory analytes and blood counts

Results are converted to the unit in the table. A result without a unit, or with an unknown one, is used
only if it lies in the plausible range. Troponin results are divided by the upper limit of their assay.

| Feature | Set | LOINC | Unit | Recorded as | Converted | Plausible | Divided by | Abnormal |
|---|---|---|---|---|---|---|---|---|
| crp | immunoinflammatory | 1988-5; 30522-7; 71426-1 | mg/L | mg/l | mg/dl x 10; ug/ml x 1 | 0 to 1000 |  | >10 |
| esr | immunoinflammatory | 30341-2; 18184-2; 4537-7 | mm/hr | mm/hr; mm | mm/h x 1; mm/1hr x 1; mm/1h x 1 | 0 to 200 |  | >20 |
| ferritin | immunoinflammatory | 2276-4 | ng/mL | ng/ml | ug/l x 1 | 0 to 200000 |  | >300 |
| ddimer | endothelial | 48065-7; 48066-5; 48067-3; 71427-9 | ug/mL FEU | ug/mlfeu; mg/lfeu | ng/mlfeu x 0.001; ug/lfeu x 0.001 | 0 to 200 |  | >0.5 |
| fibrinogen | endothelial | 3255-7 | mg/dL | mg/dl | g/l x 100 | 10 to 3000 |  | >400 |
| albumin | immunoinflammatory | 1751-7 | g/dL | g/dl | g/l x 0.1 | 0.3 to 8 |  | <3.5 |
| ldh | immunoinflammatory | 2532-0; 14805-6; 14804-9 | U/L | u/l; iu/l | units/l x 1; unit/l x 1 | 10 to 50000 |  | >250 |
| creatinine | endothelial | 2160-0 | mg/dL | mg/dl | umol/l x 0.0113122 | 0.05 to 50 |  | >1.2 |
| ast | endothelial | 1920-8 | U/L | u/l; iu/l | units/l x 1; unit/l x 1 | 1 to 50000 |  | >40 |
| alt | endothelial | 1742-6 | U/L | u/l; iu/l | units/l x 1; unit/l x 1 | 1 to 50000 |  | >40 |
| troponin | endothelial | 6598-7; 10839-9; 49563-0 | ratio to the upper limit of the assay | ng/ml | ug/l x 1; ng/l x 0.001; pg/ml x 0.001 | 0 to 1000 | 0.04 | >1 |
| troponin | endothelial | 89579-7; without a code: `%hs%tropon%` | ratio to the upper limit of the assay | ng/l | pg/ml x 1; ng/ml x 1000 | 0 to 1000000 | 14.0 | >1 |
| nt_probnp | endothelial | 33762-6; 83107-3 | pg/mL | pg/ml | ng/l x 1 | 0 to 1000000 |  | >125 |
| lactate | immunoinflammatory | 2524-7; 2519-7; 2518-9; 32693-4 | mmol/L | mmol/l | meq/l x 1 | 0 to 50 |  | >2 |
| platelets | endothelial | 777-3; 26515-7 | 10^3/uL | k/ul; x103/ul; x10e3/ul; thous/ul; x10; /mm | k/mm3 x 1; k/cumm x 1; th/ul x 1; thousand/ul x 1; 10*3/ul x 1; 10^3/ul x 1; x10^3/ul x 1; x10*3/ul x 1; 10e3/ul x 1; x10(3)/ul x 1; 10*9/l x 1; 10^9/l x 1; x10^9/l x 1; x10e9/l x 1; /ul x 0.001; cells/ul x 0.001; /mm3 x 0.001; cells/mm3 x 0.001; /cumm x 0.001 | 0 to 5000 |  | >400 |
| pt_inr | endothelial | 34714-6; 6301-6 | INR |  | ratio x 1; inr x 1 | 0.5 to 50 |  | >1.1 |
| Neutrophil-to-lymphocyte ratio | immunoinflammatory | neutrophils_abs: 751-8; 26499-4 \| lymphocytes_abs: 731-0; 26474-7 | ratio |  |  |  |  |  |
| Systemic immune-inflammation index | immunoinflammatory | platelets: 777-3; 26515-7 \| neutrophils_abs: 751-8; 26499-4 \| lymphocytes_abs: 731-0; 26474-7 | 10^3/uL |  |  |  |  |  |
| Platelet-to-lymphocyte ratio | endothelial | platelets: 777-3; 26515-7 \| lymphocytes_abs: 731-0; 26474-7 | ratio |  |  |  |  |  |
| Red-cell distribution width | endothelial | rdw: 788-0; 30385-9 | % |  |  |  |  |  |
| Lymphocyte count | immunoinflammatory | lymphocytes_abs: 731-0; 26474-7 | 10^3/uL |  |  |  |  | <1.0 |
| Monocyte count | immunoinflammatory | monocytes_abs: 742-7; 26484-6 | 10^3/uL |  |  |  |  | >1.0 |
| Eosinophil count | immunoinflammatory | eosinophils_abs: 711-2; 26449-9 | 10^3/uL |  |  |  |  | >0.5 |

### Composites

| Composite | Set | Components | Rule | Windows | Columns |
|---|---|---|---|---|---|
| Complement and D-dimer | immunoinflammatory | complement test (C3, C4 or CH50); abnormal D-dimer | both present | the model's window | f_comp_<window>_complement_ddimer |
| Complement, CRP and D-dimer | immunoinflammatory | complement test (C3, C4 or CH50); abnormal CRP; abnormal D-dimer | flag if all are present; count 0-3 | the model's window | f_comp_<window>_complement_crp_ddimer; f_comp_<window>_complement_crp_ddimer_count |
| Cardiac injury | endothelial | abnormal troponin; abnormal NT-proBNP | flag if any is present; score = larger of the troponin peak ratio and the NT-proBNP peak / 125 | the model's window | f_comp_<window>_cardiac_injury; f_comp_<window>_cardiac_injury_score |
| Renal injury | endothelial | abnormal creatinine | flag; ratio = creatinine peak / 1.2 | the model's window | f_comp_<window>_renal_injury; f_comp_<window>_renal_injury_ratio |
| Gastrointestinal burden | symptom proxies (sensitivity set only) | diarrhea, abdominal pain, nausea and vomiting diagnoses; gastrointestinal endoscopy; gastrointestinal biopsy; proton-pump inhibitor; antidiarrheal drug | one flag each; any of the seven; count 0-7 | the model's window | f_comp_gi_chronic_diarrhea; f_comp_gi_abdominal_pain; f_comp_gi_nausea_vomiting; f_comp_gi_endoscopy; f_comp_gi_biopsy; f_comp_gi_ppi; f_comp_gi_antidiarrheal; f_comp_gi_any; f_comp_gi_burden_score |
| Prolonged inflammation | immunoinflammatory | crp_abnormal_any; esr_abnormal_any | flag if any component is 1; number of such sub-windows | sub-windows that start on day 30 or later and lie inside the model's window | f_comp_td_crp_esr_elevated; f_comp_td_crp_esr_elevated_n_windows |
| Late respiratory | symptom proxies (sensitivity set only) | sym_resp_dx_any | flag if any component is 1; number of such sub-windows | sub-windows that start on day 30 or later and lie inside the model's window | f_comp_td_post_acute_respiratory; f_comp_td_post_acute_respiratory_n_windows |
| Sustained coagulation | endothelial | ddimer_abnormal_any; endo_repeated_ddimer_testing | flag if any component is 1; number of such sub-windows | sub-windows that start on day 30 or later and lie inside the model's window | f_comp_td_sustained_coag; f_comp_td_sustained_coag_n_windows |
| Emerging dysautonomia | endothelial | enh_endo_pots_orthostatic | flag if any component is 1; number of such sub-windows | sub-windows that start on day 30 or later and lie inside the model's window | f_comp_td_emerging_dysautonomia; f_comp_td_emerging_dysautonomia_n_windows |
| Late autoimmune | immunoinflammatory | enh_immuno_ana_ordered; enh_immuno_antiphospholipid_ordered; enh_immuno_new_rheum_dx | flag if any component is 1; number of such sub-windows | sub-windows that start on day 30 or later and lie inside the model's window | f_comp_td_late_autoimmune; f_comp_td_late_autoimmune_n_windows |
| Persistent cytokine | immunoinflammatory | immuno_any_il6; immuno_any_tnfa | flag if any component is 1; number of such sub-windows | sub-windows that start on day 30 or later and lie inside the model's window | f_comp_td_persistent_cytokine; f_comp_td_persistent_cytokine_n_windows |
| Unresolved thrombosis | endothelial | enh_endo_dvt_pe; enh_endo_arterial_thrombosis | flag if any component is 1; number of such sub-windows | sub-windows that start on day 30 or later and lie inside the model's window | f_comp_td_unresolved_thrombosis; f_comp_td_unresolved_thrombosis_n_windows |
| Multisystem late | combined set only | any viral, immunoinflammatory and endothelial indicator (no symptom proxy) | number of the three sets with an indicator, 0-3 | sub-windows that start on day 30 or later and lie inside the model's window | f_comp_td_multisystem_late |

<!-- generated by scripts/make_feature_catalog.py --docs: end -->

---

## 4. Symptom mapping with OMOP2OBO

[omop2obo.py](../src/pasc/features/omop2obo.py) reads
`data/omop2obo/OMOP2OBO_v2.0.0_N3C_Enclave_CSV_concept_set_expression_items.csv` (see the README) and keeps the
automatic and manual one-to-one and one-to-many mappings (`TRUSTED_CATEGORIES`); cosine-similarity mappings are
excluded. A symptom column is 1 if a diagnosis in the acute window is mapped to its HPO term. The overrides in
[1B](#1b-acute-symptoms) replace the mapping where it does not fit the symptom.

---

## 5. Rules and concept resolution

### 5A. `IndicatorKind` → SQL shape

Defined in [signals.py](../src/pasc/features/signals.py).

| Kind | Semantics |
|---|---|
| `MEAS_ANY_RECORDED` | ≥1 row in `measurement` matching concepts |
| `MEAS_NUMERIC_ANY` | ≥1 measurement row with `value_as_number IS NOT NULL` |
| `MEAS_NUMERIC_THRESHOLD` | ≥1 measurement with `value_as_number ≥ threshold` |
| `MEAS_ELEVATED_OR_ANY` | `value_as_number > range_high` **or** any recorded |
| `MEAS_PAIRED_SAME_DATE_NUMERIC` | two measurement concepts on same `measurement_date`, both numeric |
| `MEAS_REPEAT_AT_LEAST_N` | `GROUP BY person_id HAVING COUNT(*) ≥ N` |
| `MEAS_ELEV_EPISODES_GAP` | ≥N episodes, ≥`gap_days` apart, of results above the fixed limit `elevated_above`; `range_high` is not used, and results in other units than `allowed_units` are ignored |
| `MEAS_PERSISTENT_POSITIVITY` | positive results without a negative in between, optionally anchored on the index date and a minimum day |
| `MEAS_OR_OBS_ANY` | UNION of measurement + observation rows |
| `OBS_ANY_RECORDED` | ≥1 row in `observation` |
| `COND_ANY_RECORDED` | ≥1 row in `condition_occurrence` |
| `COND_EPISODES_GAP` | ≥N condition episodes with gap clustering |
| `COND_NAME_PATTERN` | `UPPER(concept_name) LIKE` any pattern |
| `PROC_ANY_RECORDED` | ≥1 row in `procedure_occurrence` |
| `PROC_NAME_PATTERN` | procedure name LIKE any pattern |
| `DRUG_ANY_RECORDED` | ≥1 row in `drug_exposure` |
| `DRUG_INGREDIENT_DESC` | ingredient via `concept_ancestor` descendants |
| `DRUG_REPEAT_AT_LEAST_N` | `COUNT(*) ≥ N` in `drug_exposure` |
| `DRUG_EPISODES_GAP` | ≥N drug episodes with gap clustering |
| `VISIT_SPECIALTY_NAME` | provider specialty LIKE pattern via `visit_occurrence ↔ provider` |

### 5B. `ConceptSourceKind` → concept resolution

| Kind | Resolution |
|---|---|
| `DIRECT_IDS` | use the provided concept IDs as-is |
| `LOINC_CODES` | `WHERE vocabulary_id='LOINC' AND concept_code IN (...)` |
| `DESCENDANTS` | `SELECT descendant_concept_id FROM concept_ancestor WHERE ancestor_concept_id IN (...)` |
| `NAME_PATTERN` | `UPPER(concept_name) LIKE` against `concept`, optionally filtered by `domain_id` |
| `MIXED` | union of `DIRECT_IDS` + `LOINC_CODES` |

### 5C. Source-value fallback

In addition to concept-based lookup, `source_value_patterns` are applied as

```sql
OR LOWER(<domain>_source_value) LIKE '<pattern1>'
OR LOWER(<domain>_source_value) LIKE '<pattern2>' ...
```

to catch locally-coded strings that never resolve to a standard concept
(common for in-house lab panels, brand-name drug entries, and non-OMOP-mapped
notes). Exclusions (`exclude_*`) apply to every record, however it was found. With `none_before_index`, only
patients without a matching record before the index date count.

### 5D. Caching

Resolved concept ID sets are memoised in `_CONCEPT_ID_CACHE`
(process-lifetime) to avoid repeat `concept`/`concept_ancestor` round-trips.

### 5E. Several results on one day

| Features | Rule for results of one person on one day |
|---|---|
| Last value of the 15 laboratory analytes, `f_lab_<window>_<analyte>_last`: CRP, ESR, ferritin, D-dimer, fibrinogen, albumin, LDH, creatinine, AST, ALT, troponin, NT-proBNP, lactate, platelets, INR | 1. The latest result by time of day (`measurement_datetime`). 2. If any result of that analyte on that day has no time, the times of that day are ignored. Midnight (00:00:00) counts as no time. 3. If times are ignored or equal, the result with the highest `measurement_id` |
| `PERSISTENT_POS_SARS_COV2_STRICT`, `PERSISTENT_POS_SARS_COV2_14D`, `PERSISTENT_POS_SARS_COV2_ANY` | 1. Positive and negative results are ordered by time of day. 2. If any of them has no time (midnight counts as none), the times of that day are ignored. 3. If times are ignored or equal, the negative result comes first, so a positive result of the same day starts a new run |
| `f_comp_td_multisystem_late` | No rule of its own; it follows the persistent-positivity indicators |
| Blood-count features | Results of one blood count on one day are averaged; ratios are formed from these daily means |
| Last body mass index, systolic and diastolic blood pressure | Latest date, then the highest `measurement_id` |
| Smoking, alcohol | Latest date, then a fixed order of the record fields, then current use before former or never |

The order within a day does not matter for the peak, median, abnormal count, abnormal flag and measured flag of an
analyte, nor for the other indicators and composites.

---

## Appendix: OMOP domain → where each feature family lives

| Domain | Used by |
|---|---|
| `condition_occurrence` | Family A/B, extended comorbidities/symptoms, all `COND_*` indicators |
| `measurement` | BMI/BP/SpO₂, serology, all numeric labs, CBC, all `MEAS_*` indicators |
| `observation` | smoking / alcohol / vent-mode / ICU markers, all `OBS_*` indicators |
| `drug_exposure` | Family C, vaccination, corticosteroids, antivirals, anticoagulants, all `DRUG_*` indicators |
| `procedure_occurrence` | Family E (ventilation, ECMO), gastrointestinal endoscopy and biopsy, apheresis |
| `visit_occurrence` | length of stay, intensive care, visits before the index date |

The clinical features use the cohort temp table `"#antony_cohort"` (`acute_start`,
`acute_end`, `covid_index_date`). The mechanism features use `#cohort_temp`
(`postcovid_window_start`, `postcovid_window_end`), whose end is always the end of the
feature window.
