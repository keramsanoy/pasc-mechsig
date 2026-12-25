#!/usr/bin/env python
"""
scripts/make_feature_catalog.py -- Supplementary Tables S4-S8 and Supplementary Data 1-3, read from the code.

Needs no data and no database: every row comes from the definitions the extraction uses, so the tables cannot
differ from the code. Writes to results/paper/:

  table_s4_viral.csv, table_s5_immunoinflammatory.csv, table_s6_endothelial_mast_cell.csv
                                  indicator, recorded event, trigger
  table_symptom_proxies.csv       the two symptom indicators, in the sensitivity set mechsig_all_sym only
  table_s7_composites.csv         composite, feature set, components, output
  table_s8_laboratory.csv         analyte, LOINC codes, unit, abnormal limit; blood-count features
  indicator_concept_sets.csv      Supplementary Data 1: the full rule of every indicator
  lab_analytes.csv                Supplementary Data 2: codes, unit factors, plausible ranges, limits, summaries
  composites.csv                  Supplementary Data 3: components, rule, windows and output columns

Usage:
  python scripts/make_feature_catalog.py
  python scripts/make_feature_catalog.py --docs     # rewrite section 3 of docs/FEATURE_CODINGS_REFERENCE.md instead
"""
import argparse
import inspect
import os

import pandas as pd

import _bootstrap  # noqa: E402,F401  (makes `pasc` importable from a plain clone)
from pasc.config.paths import PAPER_RESULTS_DIR, REPO_ROOT  # noqa: E402
from pasc.features import enhanced as enh  # noqa: E402
from pasc.features import indicators as ind  # noqa: E402
from pasc.features.signals import ConceptSourceKind, IndicatorKind as K  # noqa: E402

INDICATOR_SETS = (
    ("viral", (ind.VIRAL_INDICATOR_LIST, enh.ENH_VIRAL_INDICATOR_LIST)),
    ("immunoinflammatory", (ind.IMMUNO_INDICATOR_LIST, enh.ENH_IMMUNO_INDICATOR_LIST)),
    ("endothelial", (ind.ENDO_INDICATOR_LIST, enh.ENH_ENDO_INDICATOR_LIST)),
    ("mast cell (combined set only)", (enh.ENH_EXPLORATORY_INDICATOR_LIST,)),
    ("symptom proxies (sensitivity set only)", (enh.SYMPTOM_PROXY_INDICATOR_LIST,)),
)

TRIGGER = {
    K.MEAS_ANY_RECORDED: "Test performed", K.MEAS_OR_OBS_ANY: "Test performed",
    K.MEAS_PAIRED_SAME_DATE_NUMERIC: "Both tests on the same day", K.MEAS_REPEAT_AT_LEAST_N: "Test repeated",
    K.MEAS_ELEV_EPISODES_GAP: "Elevated result", K.MEAS_PERSISTENT_POSITIVITY: "Positive result",
    K.OBS_ANY_RECORDED: "Observation recorded",
    K.COND_ANY_RECORDED: "Diagnosis recorded", K.COND_NAME_PATTERN: "Diagnosis recorded",
    K.COND_EPISODES_GAP: "Repeated diagnosis",
    K.PROC_ANY_RECORDED: "Procedure performed", K.PROC_NAME_PATTERN: "Procedure performed",
    K.DRUG_ANY_RECORDED: "Treatment given", K.DRUG_INGREDIENT_DESC: "Treatment given",
    K.DRUG_REPEAT_AT_LEAST_N: "Repeated treatment", K.DRUG_EPISODES_GAP: "Repeated treatment",
}


def trigger(spec):
    """What sets the indicator. A repeated test counts as a measured result if only positive results count."""
    if spec.kind == K.MEAS_REPEAT_AT_LEAST_N and spec.value_concept_ids:
        return "Positive result"
    return TRIGGER[spec.kind]


LAB_SUMMARIES = ("peak", "median", "last", "abnormal_count", "abnormal_any", "measured")

# Blood-count features: name, LOINC groups (CBC_SPECS keys, "platelets" from the analytes), unit, abnormal limit,
# column suffixes of extract_cbc_indices
BLOOD_COUNTS = (
    ("Neutrophil-to-lymphocyte ratio", ("neutrophils_abs", "lymphocytes_abs"), "ratio", "",
     ("nlr_peak", "nlr_median", "nlr_slope")),
    ("Systemic immune-inflammation index", ("platelets", "neutrophils_abs", "lymphocytes_abs"), "10^3/uL", "",
     ("sii_peak", "sii_median")),
    ("Platelet-to-lymphocyte ratio", ("platelets", "lymphocytes_abs"), "ratio", "", ("plr_peak", "plr_median")),
    ("Red-cell distribution width", ("rdw",), "%", "", ("rdw_peak", "rdw_median")),
    ("Lymphocyte count", ("lymphocytes_abs",), "10^3/uL", "<1.0",
     ("persistent_lymphopenia", "low_lymph_count", "lymph_min", "lymph_delta", "lymph_slope")),
    ("Monocyte count", ("monocytes_abs",), "10^3/uL", ">1.0", ("monocytosis", "high_mono_count", "mono_max")),
    ("Eosinophil count", ("eosinophils_abs",), "10^3/uL", ">0.5", ("eosinophilia", "high_eos_count", "eos_max")),
)

# Composites computed inside the model's window ({w} = window label)
COMPOSITES = (
    ("Complement and D-dimer", "complement test (C3, C4 or CH50); abnormal D-dimer", "both present",
     ("f_comp_{w}_complement_ddimer",)),
    ("Complement, CRP and D-dimer", "complement test (C3, C4 or CH50); abnormal CRP; abnormal D-dimer",
     "flag if all are present; count 0-3",
     ("f_comp_{w}_complement_crp_ddimer", "f_comp_{w}_complement_crp_ddimer_count")),
    ("Cardiac injury", "abnormal troponin; abnormal NT-proBNP",
     "flag if any is present; score = larger of the troponin peak ratio and the NT-proBNP peak / 125",
     ("f_comp_{w}_cardiac_injury", "f_comp_{w}_cardiac_injury_score")),
    ("Renal injury", "abnormal creatinine", "flag; ratio = creatinine peak / 1.2",
     ("f_comp_{w}_renal_injury", "f_comp_{w}_renal_injury_ratio")),
    ("Gastrointestinal burden",
     "diarrhea, abdominal pain, nausea and vomiting diagnoses; gastrointestinal endoscopy; gastrointestinal biopsy; "
     "proton-pump inhibitor; antidiarrheal drug", "one flag each; any of the seven; count 0-7",
     ("f_comp_gi_chronic_diarrhea", "f_comp_gi_abdominal_pain", "f_comp_gi_nausea_vomiting", "f_comp_gi_endoscopy",
      "f_comp_gi_biopsy", "f_comp_gi_ppi", "f_comp_gi_antidiarrheal", "f_comp_gi_any", "f_comp_gi_burden_score")),
)
TEMPORAL_LABEL = {
    "f_comp_td_crp_esr_elevated": "Prolonged inflammation",
    "f_comp_td_post_acute_respiratory": "Late respiratory",
    "f_comp_td_sustained_coag": "Sustained coagulation",
    "f_comp_td_emerging_dysautonomia": "Emerging dysautonomia",
    "f_comp_td_late_autoimmune": "Late autoimmune",
    "f_comp_td_persistent_cytokine": "Persistent cytokine",
    "f_comp_td_unresolved_thrombosis": "Unresolved thrombosis",
}
TEMPORAL_WINDOWS = "sub-windows that start on day 30 or later and lie inside the model's window"
SET_NAME = {"viral": "viral", "immuno": "immunoinflammatory", "endo": "endothelial"}


def _join(values) -> str:
    return "; ".join(str(v) for v in values)


def feature_set(col: str) -> str:
    """Feature set of a laboratory, blood-count or composite column, by the routing the models use."""
    if enh.is_symptom_proxy(col):
        return "symptom proxies (sensitivity set only)"
    route = (enh._route_labs_to_mechanism if col.startswith("f_lab_") else
             enh._route_cbc_to_mechanism if col.startswith("f_cbc_") else enh._route_composites_to_mechanism)
    sets = [SET_NAME[k] for k, cols in route([col]).items() if col in cols]
    return _join(sets) or "combined set only"


def indicators() -> pd.DataFrame:
    """One row per indicator with its complete rule."""
    source = {m: inspect.getsource(m).splitlines() for m in (ind, enh)}
    rows = []
    for name, lists in INDICATOR_SETS:
        for member in (x for lst in lists for x in lst):
            s = member.value
            module = ind if type(member).__module__ == ind.__name__ else enh
            line = next(i for i, text in enumerate(source[module], 1)
                        if text.startswith(f"    {member.name} = IndicatorSpec("))
            specs = [*s.concepts_any_of, *(c for c in (s.left_concepts, s.right_concepts) if c is not None)]
            part = lambda kind, field: _join(v for c in specs if kind is None or c.kind == kind
                                             for v in getattr(c, field))
            path = os.path.relpath(module.__file__, REPO_ROOT)
            rows.append(dict(
                feature_set=name, indicator=member.name, recorded_event=s.label, trigger=trigger(s),
                omop_table=s.table, rule=s.kind.value,
                concept_ids=_join([*(v for c in specs for v in c.direct_ids), *s.obs_concept_ids]),
                descendants_of=part(ConceptSourceKind.DESCENDANTS, "ancestor_ids"),
                loinc_codes=part(None, "loinc_codes"),
                concept_name_patterns=_join([*(v for c in specs for v in c.name_patterns), *s.concept_name_patterns]),
                source_value_patterns=_join(s.source_value_patterns),
                rxnorm_ingredients=_join(s.rxnorm_ingredient_names), result_concept_ids=_join(s.value_concept_ids),
                excluded_with_descendants=_join(s.exclude_ancestor_ids),
                excluded_concept_ids=_join(s.exclude_concept_ids),
                excluded_name_patterns=_join(s.exclude_name_patterns),
                excluded_source_patterns=_join(s.exclude_source_patterns),
                result_required=s.require_any_value or s.require_numeric_value,
                minimum_records=s.min_count_per_person, minimum_episodes=s.min_episodes,
                episode_gap_days=s.episode_gap_days, positive_on_or_after_day=s.min_post_acute_day,
                index_test_counts_as_first_positive=s.index_is_anchor_positive,
                elevated_above=s.elevated_above, allowed_units=_join(u or "(none)" for u in s.allowed_units),
                none_before_index=s.none_before_index, always_zero=s.constant_zero, source=f"{path}:{line}",
            ))
    return pd.DataFrame(rows)


def laboratory() -> pd.DataFrame:
    """One row per analyte and assay, then the blood-count features."""
    rows = []
    for name, spec in enh.NUMERIC_LAB_SPECS.items():
        limit = f">{spec.normal_high:g}" if spec.normal_high is not None else f"<{spec.normal_low:g}"
        for a in spec.assays:
            rows.append(dict(
                feature_set=feature_set(f"f_lab_w0_90_{name}_peak"), analyte=name, loinc_codes=_join(a.loinc_codes),
                source_patterns_without_code=_join(a.unmapped_source_patterns), unit=spec.unit_hint,
                recorded_units=_join(a.units),
                converted_units=_join(f"{u} x {f:g}" for u, f in dict(a.other_units or {}).items()),
                plausible_without_unit=_join(a.plausible) if a.plausible else "",
                divided_by_upper_limit=a.upper_limit if a.upper_limit != 1 else None,
                abnormal=limit, columns=_join(f"f_lab_<window>_{name}_{s}" for s in LAB_SUMMARIES)))
    for name, parts, unit, limit, suffixes in BLOOD_COUNTS:
        specs = {p: enh.CBC_SPECS.get(p) or enh.NUMERIC_LAB_SPECS[p] for p in parts}
        rows.append(dict(
            feature_set=feature_set(f"f_cbc_w0_90_{suffixes[0]}"), analyte=name,
            loinc_codes=" | ".join(f"{p}: {_join(s.loinc_codes)}" for p, s in specs.items()), unit=unit,
            abnormal=limit, columns=_join(f"f_cbc_<window>_{s}" for s in suffixes)))
    return pd.DataFrame(rows)


def composites() -> pd.DataFrame:
    rows = [dict(composite=name, feature_set=feature_set(cols[0].format(w="w0_90")), components=parts, rule=rule,
                 windows="the model's window", columns=_join(c.format(w="<window>") for c in cols))
            for name, parts, rule, cols in COMPOSITES]
    for col, parts in enh._TD_DEFINITIONS.items():
        rows.append(dict(composite=TEMPORAL_LABEL[col], feature_set=feature_set(col), components=_join(parts),
                         rule="flag if any component is 1; number of such sub-windows", windows=TEMPORAL_WINDOWS,
                         columns=_join((col, f"{col}_n_windows"))))
    rows.append(dict(composite="Multisystem late", feature_set=feature_set("f_comp_td_multisystem_late"),
                     components="any viral, immunoinflammatory and endothelial indicator (no symptom proxy)",
                     rule="number of the three sets with an indicator, 0-3", windows=TEMPORAL_WINDOWS,
                     columns="f_comp_td_multisystem_late"))
    return pd.DataFrame(rows)


def markdown() -> str:
    """Section 3 of the codings reference: every indicator, laboratory analyte and composite with its codes."""
    labels = (("concept_ids", "concepts"), ("descendants_of", "descendants of"), ("loinc_codes", "LOINC"),
              ("concept_name_patterns", "concept name like"), ("rxnorm_ingredients", "ingredients"),
              ("source_value_patterns", "source value like"), ("result_concept_ids", "results"),
              ("excluded_with_descendants", "not the descendants of"), ("excluded_concept_ids", "not the concepts"),
              ("excluded_name_patterns", "not named"), ("excluded_source_patterns", "source value not like"),
              ("allowed_units", "units"))
    settings = (("result_required", "with a result"), ("minimum_records", "at least {} records"),
                ("minimum_episodes", "at least {} episodes"), ("episode_gap_days", "{} or more days apart"),
                ("positive_on_or_after_day", "positive on day {} or later"),
                ("index_test_counts_as_first_positive", "the index date counts as the first positive"),
                ("elevated_above", "above {}"), ("none_before_index", "none before the index date"))
    esc = lambda text: str(text).replace("|", "\\|")
    out = []
    data = indicators()
    for name, group in data.groupby("feature_set", sort=False):
        out += [f"### Indicators: {name}", "", "| Indicator | Event | Rule | Codes |", "|---|---|---|---|"]
        for r in group.to_dict("records"):
            codes = "<br>".join(f"{text}: {f'`{r[k]}`' if '%' in str(r[k]) else r[k]}" for k, text in labels if r[k])
            rule = [r["rule"]] + [text.format(f"{r[k]:g}" if not isinstance(r[k], bool) else "") for k, text in settings
                                  if r[k] is not None and r[k] == r[k] and r[k] is not False]
            out.append(f"| {r['indicator']} | {esc(r['recorded_event'])} | {esc(', '.join(rule))} | {esc(codes)} |")
        out.append("")
    labs = laboratory().fillna("")
    out += ["### Laboratory analytes and blood counts", "",
            "Results are converted to the unit in the table. A result without a unit, or with an unknown one, is used",
            "only if it lies in the plausible range. Troponin results are divided by the upper limit of their assay.", "",
            "| Feature | Set | LOINC | Unit | Recorded as | Converted | Plausible | Divided by | Abnormal |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in labs.to_dict("records"):
        loinc = r["loinc_codes"] + (f"; without a code: `{r['source_patterns_without_code']}`"
                                    if r["source_patterns_without_code"] else "")
        out.append("| " + " | ".join(esc(v) for v in (
            r["analyte"], r["feature_set"], loinc, r["unit"], r["recorded_units"], r["converted_units"],
            r["plausible_without_unit"].replace("; ", " to "), r["divided_by_upper_limit"], r["abnormal"])) + " |")
    out += ["", "### Composites", "", "| Composite | Set | Components | Rule | Windows | Columns |", "|---|---|---|---|---|---|"]
    out += ["| " + " | ".join(esc(v) for v in r) + " |" for r in composites().itertuples(index=False)]
    return "\n".join(out)


def update_docs():
    path = REPO_ROOT / "docs" / "FEATURE_CODINGS_REFERENCE.md"
    begin, end = (f"<!-- generated by scripts/make_feature_catalog.py --docs: {x} -->" for x in ("begin", "end"))
    before, rest = path.read_text().split(begin)
    path.write_text(before + begin + "\n\n" + markdown() + "\n\n" + end + rest.split(end)[1])
    print(f"updated {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--docs", action="store_true", help="update the codings reference instead of writing the tables")
    if ap.parse_args().docs:
        return update_docs()
    os.makedirs(PAPER_RESULTS_DIR, exist_ok=True)
    data1, data2, data3 = indicators(), laboratory(), composites()
    short = ["feature_set", "indicator", "recorded_event", "trigger"]
    is_set = lambda *names: data1.feature_set.str.startswith(names)
    out = {
        "table_s4_viral.csv": data1.loc[is_set("viral"), short[1:]],
        "table_s5_immunoinflammatory.csv": data1.loc[is_set("immuno"), short[1:]],
        "table_s6_endothelial_mast_cell.csv": data1.loc[is_set("endothelial", "mast"), short],
        "table_symptom_proxies.csv": data1.loc[is_set("symptom"), short[1:]],
        "table_s7_composites.csv": data3[["feature_set", "composite", "components", "rule", "windows"]],
        "table_s8_laboratory.csv": data2[["feature_set", "analyte", "loinc_codes", "unit", "abnormal"]],
        "indicator_concept_sets.csv": data1, "lab_analytes.csv": data2, "composites.csv": data3,
    }
    for name, df in out.items():
        df.to_csv(PAPER_RESULTS_DIR / name, index=False)
        print(f"{name}: {len(df)} rows")
    print(f"wrote {PAPER_RESULTS_DIR}")


if __name__ == "__main__":
    main()
