#!/usr/bin/env python
"""
scripts/check_diagnosis_names.py -- (db) search the recorded diagnoses by name for codes the features miss.

The diagnosis features are defined by concept (with descendants), because names also match other things: "gangrene"
finds hernias, "myocardial infarction" a family history. This check is the counterpart. For every feature it lists the
recorded diagnosis concepts whose name contains the feature's words but which the feature does not count, so that a
missing or retired code is noticed. The list contains false hits and is meant to be read; it stops nothing.

Writes results/extraction_checks/diagnosis_names.csv: feature, concept, name, number of patients in the database
(1-10 as "<11"), standard flag. Called by scripts/check_concepts.py.

Usage:
  python scripts/check_diagnosis_names.py
"""
import re

import pandas as pd

import _bootstrap  # noqa: E402,F401  (makes `pasc` importable from a plain clone)
from pasc.config.omop import CDM_SCHEMA  # noqa: E402
from pasc.features import antony, enhanced, extended, indicators  # noqa: E402
from pasc.features.retired import condition_ancestor  # noqa: E402
from pasc.features.signals import resolve_concept_ids, run_query  # noqa: E402

NOT_A_DIAGNOSIS = (r"family history|^fh:|history of|^h/o|screening|suspected|exposure|fear of|at (high |increased )?risk|"
                   r"risk of|susceptib|pseudo|counsel|vaccin|without diagnosis|poisoning|adverse (reaction|effect)")
# feature: (words, further names to ignore)
CLINICAL_WORDS = {
    "f_comor_mi": (r"myocardial infarct|\bn?stemi\b", ""),
    "f_comor_chf": (r"heart failure|cardiac failure|ventricular failure|cardiomyopath", ""),
    "f_comor_pvd": (r"peripheral (vascular|arter|angiopath|circul)|claudication|atheroscler.*(limb|extremit|leg)|gangrene",
                    r"coronary|hernia"),
    "f_comor_cerebrovascular": (r"cerebrovasc|cerebral (infarct|hemorr|isch|aneur|arter|thromb|embol)|stroke|carotid|"
                                r"intracerebral|subarachnoid", r"traum|injury|birth|perinatal"),
    "f_comor_dementia": (r"dementia|alzheimer|lewy|pick's", ""),
    "f_comor_chronic_pulm": (r"asthma|chronic obstruct.*(pulm|lung)|emphysema|chronic bronchitis|bronchiectas|"
                             r"interstitial (lung|pulm)|pulmonary fibrosis|pneumoconios", r"subcutaneous|mediastinal"),
    "f_comor_rheumatic": (r"rheumatoid|lupus|scleroderma|systemic scleros|sj.*gren|dermatomyos|polymyos|polymyalgia|"
                          r"vasculitis|polyangiitis|arteritis|behcet", ""),
    "f_comor_peptic_ulcer": (r"peptic|gastric ulcer|duodenal ulcer|gastrojejunal ulcer", ""),
    "f_comor_liver_mild": (r"cirrhosis|chronic hepatitis|chronic.*liver|hepatic fibrosis", ""),
    "f_comor_diabetes": (r"diabet", r"prediabet|pre-diabet|insipidus"),
    "f_comor_hemiplegia": (r"hemipleg|parapleg|hemipares|quadripleg|tetrapleg|parapares", r"migraine"),
    "f_comor_renal": (r"chronic (kidney|renal)|end.stage renal|end stage kidney", ""),
    "f_comor_cancer": (r"malignan|cancer|carcinoma|lymphoma|leukemia|myeloma|sarcoma|melanoma|metasta",
                       r"benign|uncertain|in situ|hypertens|nonmalignant|non-malignant"),
    "f_comor_hiv": (r"human immunodef|\bhiv\b", ""),
    "f_comor_cad": (r"coronary (arter|athero|scler)|angina|ischemic heart", r"congenital|anomal"),
    "f_comor_obesity": (r"\bobes", r"nonobese"),
    "f_comor_depression": (r"depress", r"bipolar|st segment"),
    "f_comor_anxiety": (r"anxi|\bpanic|phobi", ""),
    "f_comor_autoimmune": (r"autoimmun|lupus|rheumatoid|graves|hashimoto|vitiligo|myasthenia", ""),
    "f_comor_hypertension": (r"hypertens|pre-eclampsia", r"pulmonary|ocular|portal|intracranial|venous"),
    "f_ext_hepatitis_b": (r"hepatitis b\b|type b viral", ""),
    "f_ext_hepatitis_c": (r"hepatitis c\b|type c viral", ""),
}
INDICATOR_WORDS = {
    "CMV_DX": (r"cytomegal", ""), "PNEUMONIA_DX": (r"pneumoni", ""), "LYME_DISEASE_DX": (r"\blyme|borreli", ""),
    "OPPORTUNISTIC_INFECTION": (r"candid|toxoplas|cryptococ|histoplas|aspergil|pneumocyst", ""),
    "INFLUENZA_A_DX": (r"influenza.*\ba\b", r"haemophilus|parainfl"),
    "INFLUENZA_B_DX": (r"influenza.*\bb\b", r"haemophilus|parainfl"), "RSV_DX": (r"syncytial", ""),
    "HEPATITIS_E_DX": (r"hepatitis e\b", ""),
    "RECURRENT_RESPIRATORY_INFECTION": (r"respiratory (tract )?infect|acute bronchitis|pneumoni", ""),
    "NEW_RHEUM_DX": (r"rheumatoid|lupus|systemic scleros|sj.*gren|myositis|polymyalgia|polyangiitis|arteritis", ""),
    "DVT_PE": (r"deep v.*thromb|pulmonary embol|embolus of pulm", ""),
    "ARTERIAL_THROMBOSIS": (r"myocardial infarct|cerebral infarct|ischemic stroke", r"\bold\b"),
    "MYOCARDITIS_PERICARDITIS": (r"myocarditis|pericarditis|perimyo|myoperi", ""),
    "AKI_DIAGNOSIS": (r"acute (kidney|renal|tubular)|acute.*(kidney injury|renal failure)", ""),
    "PROTEINURIA_DX": (r"proteinuri|albuminuri", ""),
    "POTS_ORTHOSTATIC": (r"orthosta|postural.*tachy|dysautonom", ""),
    "ARRHYTHMIA_DX": (r"arrhythm|atrial fib|atrial flutt|tachycardia|dysrhyth", ""),
    "URTICARIA_DX": (r"urticari|angioedema|flushing", ""),
    "GI_DX_ANY": (r"diarrh|abdominal pain|nausea|vomiting", ""),
    "RESP_DX_ANY": (r"cough|dyspnea|breath", ""),
}


def _comorbidities() -> dict:
    """{feature: (ancestors, excluded ancestors)}; both diabetes features together."""
    as_tuple = lambda x: x if isinstance(x, tuple) else (x,)
    out = {f: (as_tuple(i), antony.COMORBIDITY_EXCLUDED.get(f, ())) for f, i in antony.COMORBIDITY_ANCESTORS.items()}
    out["f_comor_diabetes"] = ((antony.DIABETES_UNCOMPLICATED_ANCESTOR, antony.DIABETES_COMPLICATED_ANCESTOR), ())
    return out | {f: ((i,), ()) for f, i in extended._CHRONIC_INFECTION_ANCESTORS.items()}


def _indicators() -> dict:
    lists = [v for m in (indicators, enhanced) for k, v in vars(m).items() if k.endswith("_INDICATOR_LIST")]
    return {i.name: i.value for lst in lists for i in lst if i.name in INDICATOR_WORDS}


def caught(cur, recorded: pd.DataFrame) -> dict:
    """{feature: set of recorded diagnosis concepts that the feature counts}."""
    clinical, mechanism = _comorbidities(), _indicators()
    wanted = {a for f in CLINICAL_WORDS for ids in clinical[f] for a in ids}
    wanted |= {a for s in mechanism.values() for a in s.exclude_ancestor_ids}
    rows = run_query(cur, f"SELECT ancestor_concept_id, descendant_concept_id FROM {condition_ancestor(cur)} x "
                          f"WHERE ancestor_concept_id IN ({', '.join(map(str, sorted(wanted)))})")
    rows.columns = ["a", "d"]
    below = rows.astype("int64").groupby("a")["d"].agg(set).to_dict()
    union = lambda ids: set().union(*(below.get(a, set()) for a in ids))
    out = {f: union(clinical[f][0]) - union(clinical[f][1]) for f in CLINICAL_WORDS}
    like = lambda patterns: "|".join(p.strip("%").replace("%", ".*") for p in patterns)
    for name, s in mechanism.items():
        ids = {int(c) for spec in s.concepts_any_of for c in resolve_concept_ids(cur, spec, s.table)}
        if s.concept_name_patterns:
            hit = recorded.name.str.contains(like(s.concept_name_patterns), case=False)
            if s.exclude_name_patterns:
                hit &= ~recorded.name.str.contains(like(s.exclude_name_patterns), case=False)
            ids |= set(recorded.concept_id[hit])
        out[name] = ids - union(s.exclude_ancestor_ids) - set(s.exclude_concept_ids)
    return out


def missing(recorded: pd.DataFrame, found: dict) -> pd.DataFrame:
    """Recorded diagnoses that carry a feature's words but are not counted, most frequent first."""
    rows = []
    for feature, (words, ignore) in (CLINICAL_WORDS | INDICATOR_WORDS).items():
        no = NOT_A_DIAGNOSIS + (f"|{ignore}" if ignore else "")
        named = recorded[recorded.name.map(lambda n: bool(re.search(words, n, re.I)) and not re.search(no, n, re.I))]
        rows.append(named[~named.concept_id.isin(found[feature])].sort_values("patients", ascending=False)
                    .assign(feature=feature))
    return pd.concat(rows, ignore_index=True)[["feature", "concept_id", "name", "patients", "standard"]]


def run(cur, path) -> pd.DataFrame:
    recorded = run_query(cur, f"""
        SELECT u.condition_concept_id, n.concept_name, COALESCE(n.standard_concept, '-') AS standard, u.patients
        FROM (SELECT condition_concept_id, COUNT(DISTINCT person_id) AS patients
              FROM {CDM_SCHEMA}.condition_occurrence GROUP BY condition_concept_id) u
        JOIN {CDM_SCHEMA}.concept n ON n.concept_id = u.condition_concept_id
        WHERE u.condition_concept_id <> 0
    """)
    recorded.columns = ["concept_id", "name", "standard", "patients"]
    recorded = recorded.astype({"concept_id": "int64", "patients": "int64"})
    out = missing(recorded, caught(cur, recorded))
    out["patients"] = [("<11" if n < 11 else str(n)) for n in out.patients]
    out.to_csv(path, index=False)
    print(f"name search: {len(out)} recorded diagnoses carry the words of a feature that does not count them; "
          f"to be read: {path}")
    return out


if __name__ == "__main__":
    from pasc.config.paths import RESULTS_DIR
    from pasc.db import connect
    folder = RESULTS_DIR / "extraction_checks"
    folder.mkdir(parents=True, exist_ok=True)
    run(connect().cursor(), folder / "diagnosis_names.csv")
