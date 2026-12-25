#!/usr/bin/env python
"""
scripts/make_table_s1.py -- Supplementary Table S1 (and Table 1, a selection of its rows): cohort characteristics.

Needs the patient-level files: the cohort table and the feature matrices of days 0-90 (demographics,
comorbidities, vaccination, waves) and 0-21 (inpatient care and ventilation in the acute window), and race and
ethnicity from the person table, which scripts/make_table1.py caches in results/descriptives/ on its first run
with database access. Fits nothing and writes only aggregates to results/paper/table_s1_cohort.csv.

Standardized mean differences (absolute): continuous (m1 - m0) / sqrt((s1^2 + s0^2) / 2); binary
(p1 - p0) / sqrt((p1 q1 + p0 q0) / 2); one value per categorical variable from the multinomial
Mahalanobis distance (Yang and Dalton 2012). The one for sex includes the few patients of unknown sex. Ages,
BMI and blood pressures outside the BOUNDS below are implausible and counted as missing in this table only.

Usage:
  python scripts/make_table_s1.py
"""
import os

import numpy as np
import pandas as pd

import _bootstrap  # noqa: E402,F401  (makes `pasc` importable from a plain clone)
from pasc.config.paths import COHORT_DIR, DESCRIPTIVES_DIR, PAPER_RESULTS_DIR  # noqa: E402

CHARLSON = dict(mi=1, chf=1, pvd=1, cerebrovascular=1, dementia=1, chronic_pulm=1, rheumatic=1, peptic_ulcer=1,
                liver_mild=1, diabetes_uncomplicated=1, diabetes_complicated=2, hemiplegia=2, renal=2, cancer=2, hiv=6)
COMORBIDITIES = (("Cardiovascular disease", "f_comor_cardiovascular"),
                 ("Chronic pulmonary disease", "f_comor_chronic_pulm"), ("Anxiety", "f_comor_anxiety"),
                 ("Depression", "f_comor_depression"), ("Obesity", "f_comor_obesity"),
                 ("Autoimmune disease", "f_comor_autoimmune"), ("Congestive heart failure", "f_comor_chf"))
WAVES = (("Ancestral", "f_ext_wave_ancestral_1"), ("Iota/Alpha", "f_ext_wave_iota_alpha_2"),
         ("Delta", "f_ext_wave_delta_3"), ("Delta/Omicron", "f_ext_wave_delta_omicron_4"),
         ("Omicron (BA.2/BA.5)", "f_ext_wave_omicron_ba2_ba5_5"))
RACE = (("White", "Non-Hispanic white"), ("Black", "Non-Hispanic black"), ("Hispanic / Latino", "Hispanic / Latino"),
        ("Asian / other / unknown", "Asian / other / unknown"), ("Unknown / unmatched", None))
CLINICAL = ("f_ext_bmi_last", "f_ext_sbp_last")
BOUNDS = {"f_age": (0, 120), "f_ext_bmi_last": (10, 80), "f_ext_sbp_last": (50, 300)}


def smd_continuous(x, y):
    a, b = x[y == 1].dropna(), x[y == 0].dropna()
    return abs(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)


def smd_categorical(codes, y):
    """Yang and Dalton: distance between the category proportions of cases and controls (binary: the usual SMD)."""
    p = pd.crosstab(codes, y, normalize="columns")
    p = p.iloc[1:]                                        # one category is redundant
    t, c = p[1].to_numpy(), p[0].to_numpy()
    s = np.where(np.eye(len(t), dtype=bool), (t * (1 - t) + c * (1 - c)) / 2, -(np.outer(t, t) + np.outer(c, c)) / 2)
    return float(np.sqrt((t - c) @ np.linalg.pinv(s) @ (t - c)))


def build(d: pd.DataFrame) -> pd.DataFrame:
    """Rows of the table. ``d``: label, age, matrix columns, inpatient, ventilation, race_bucket, follow-up."""
    y = d.label.astype(int)
    d = d.assign(**{c: d[c].where(d[c].between(*b)) for c, b in BOUNDS.items()})
    rows = []

    def add(section, row, stat, values, smd=None):
        for group, v in values.items():
            rows.append(dict(section=section, characteristic=row, statistic=stat, group=group, **v, smd=smd))

    def by_group(f):
        return {"controls": f(d[y == 0]), "cases": f(d[y == 1])}

    def share(section, row, flag, smd=None):
        flag = flag.astype(bool)
        add(section, row, "n (%)", by_group(lambda g: dict(value=int(flag[g.index].sum()),
                                                            low=100 * flag[g.index].mean())), smd)

    def quartiles(section, row, x, smd=None):
        add(section, row, "median [Q1, Q3]", by_group(lambda g: dict(
            value=x[g.index].median(), low=x[g.index].quantile(.25), high=x[g.index].quantile(.75))), smd)

    add("", "Patients", "n", by_group(lambda g: dict(value=len(g))))
    add("Demographics", "Age (years)", "mean (SD)",
        by_group(lambda g: dict(value=g.f_age.mean(), low=g.f_age.std())), smd_continuous(d.f_age, y))
    sex = pd.Series(np.select([d.f_sex_female == 1, d.f_sex_male == 1], ["female", "male"], "unknown"), index=d.index)
    share("Demographics", "Female sex", d.f_sex_female, smd_categorical(sex, y))
    race = d.race_bucket.fillna("unmatched")
    for i, (label, bucket) in enumerate(RACE):
        share("Race and ethnicity", label, race == (bucket or "unmatched"), smd_categorical(race, y) if i == 0 else None)
    charlson = sum(d[f"f_comor_{k}"] * w for k, w in CHARLSON.items())
    charlson -= d.f_comor_diabetes_uncomplicated * d.f_comor_diabetes_complicated      # complicated diabetes counts alone
    quartiles("Clinical measures", "Charlson index", charlson, smd_continuous(charlson, y))
    for label, col in (("BMI (kg/m2)", CLINICAL[0]), ("Systolic BP (mmHg)", CLINICAL[1])):
        quartiles("Clinical measures", label, d[col], smd_continuous(d[col], y))
    for label, col in COMORBIDITIES:
        share("Comorbidities", label, d[col], smd_categorical(d[col], y))
    share("Acute window", "Acute inpatient care", d.inpatient, smd_categorical(d.inpatient, y))
    share("Acute window", "Mechanical ventilation", d.ventilation, smd_categorical(d.ventilation, y))
    doses = d.f_ext_vax_dose_count
    group = pd.cut(doses, [-1, 0, 2, np.inf], labels=["Unvaccinated", "1-2 doses", "3 or more doses"]).astype(str)
    for i, label in enumerate(("Unvaccinated", "1-2 doses", "3 or more doses")):
        share("Vaccination at the index date", label, group == label, smd_categorical(group, y) if i == 0 else None)
    wave = pd.Series("Uncategorized", index=d.index)
    for label, col in WAVES:
        wave[d[col] == 1] = label
    for i, label in enumerate([w[0] for w in WAVES] + ["Uncategorized"]):
        share("Pandemic wave", label, wave == label, smd_categorical(wave, y) if i == 0 else None)
    quartiles("Follow-up", "Duration (days)", d.followup_days)
    days = (d.first_pacs_date - d.covid_index_date).dt.days[y == 1]
    rows.append(dict(section="Follow-up", characteristic="Days to first PASC code", statistic="median", group="cases",
                     value=days.median()))
    return pd.DataFrame(rows, columns=["section", "characteristic", "statistic", "group", "value", "low", "high",
                                       "smd"]).rename(columns={"low": "pct_sd_or_q1", "high": "q3"})


def main():
    race_path = DESCRIPTIVES_DIR / "race_ethnicity_by_person.parquet"
    if not race_path.exists():
        raise SystemExit(f"{race_path} not found: run scripts/make_table1.py once with database access")
    cols = ["person_id", "label", "f_age", "f_sex_female", "f_sex_male", "f_ext_vax_dose_count", *CLINICAL,
            *(f"f_comor_{k}" for k in CHARLSON), *(c for _, c in COMORBIDITIES), *(c for _, c in WAVES)]
    d = pd.read_parquet(COHORT_DIR / "enhanced_w0_90_strict_all_patients.parquet", columns=list(dict.fromkeys(cols)))
    acute = pd.read_parquet(COHORT_DIR / "enhanced_w0_21_strict_all_patients.parquet",
                            columns=["person_id", "f_ext_hosp_acute", "f_ext_vent_any"])
    cohort = pd.read_parquet(COHORT_DIR / "combined_strict_all_patients.parquet",
                             columns=["person_id", "covid_index_date", "first_pacs_date", "followup_days"])
    race = pd.read_parquet(race_path, columns=["person_id", "race_bucket"])
    n = len(d)
    d = (d.merge(acute.rename(columns={"f_ext_hosp_acute": "inpatient", "f_ext_vent_any": "ventilation"}),
                 on="person_id", how="left", validate="1:1")
         .merge(cohort, on="person_id", how="left", validate="1:1")
         .merge(race, on="person_id", how="left", validate="1:1"))
    if len(d) != n or d[["inpatient", "ventilation", "followup_days"]].isna().any().any():
        raise SystemExit("the matrices and the cohort table hold different patients")
    table = build(d)
    os.makedirs(PAPER_RESULTS_DIR, exist_ok=True)
    out = PAPER_RESULTS_DIR / "table_s1_cohort.csv"
    small = table.statistic.eq("n (%)") & table.value.between(1, 10)
    table["value"] = table.value.astype(object)
    table.loc[small, ["value", "pct_sd_or_q1"]] = ["<11", np.nan]
    table.to_csv(out, index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.2f}", na_rep=""))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
