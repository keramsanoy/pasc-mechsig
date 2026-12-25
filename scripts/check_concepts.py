#!/usr/bin/env python
"""
scripts/check_concepts.py -- (db) check every concept used by the feature code against the CDM vocabulary.

Collects the concept IDs, LOINC codes and RxNorm ingredient names from the source of the cohort and feature
modules, looks each one up in the concept table (read-only) and compares the official name with the reference in
src/pasc/config/expected_concepts.csv, which was checked by hand. Run it before every extraction: a vocabulary
update or a mistyped ID then stops the extraction instead of changing a feature silently.

The IDs and names in src/pasc/config/retired_conditions.csv (diagnosis concepts that are no longer standard) are
checked in the same way. Afterwards scripts/check_diagnosis_names.py searches the recorded diagnoses by name for
codes that the diagnosis features miss.

Writes results/extraction_checks/concepts.csv (official name, domain, vocabulary, standard and valid flag, status),
vocabulary_version.csv and diagnosis_names.csv. Exit code 1 if a concept does not exist, has another name than the reference, or a LOINC
code or ingredient has no standard concept. Concepts without a reference name are listed for a check by hand.

Usage:
  python scripts/check_concepts.py
  python scripts/check_concepts.py --list      # what would be looked up; no database
"""
import argparse
import csv
import io
import os
import re
import sys
import tokenize

import _bootstrap  # noqa: E402,F401  (makes `pasc` importable from a plain clone)
from pasc.config.omop import CDM_SCHEMA  # noqa: E402
from pasc.config.paths import REPO_ROOT, RESULTS_DIR  # noqa: E402
from pasc.features.retired import retired_conditions  # noqa: E402

MODULES = ("cohort/antony.py", "features/antony.py", "features/extended.py", "features/enhanced.py",
           "features/indicators.py", "features/omop2obo.py")
REFERENCE = REPO_ROOT / "src" / "pasc" / "config" / "expected_concepts.csv"
OUT_DIR = RESULTS_DIR / "extraction_checks"
NOT_CONCEPTS = {50_000, 200_000, 1_000_000}               # limits of laboratory values
SHORT_IDS = {8507, 8532}                                  # gender concepts; other IDs have five or more digits
FSTRING = getattr(tokenize, "FSTRING_MIDDLE", -1)


def used_concepts():
    """({concept ID: first location}, {LOINC code: first location}) in the source, comments and docstrings excluded."""
    ids, loinc = {}, {}
    for module in MODULES:
        path = REPO_ROOT / "src" / "pasc" / module
        previous = tokenize.NEWLINE
        for t in tokenize.generate_tokens(io.StringIO(path.read_text()).readline):
            where = f"{module}:{t.start[0]}"
            found = []
            if t.type == tokenize.NUMBER and re.fullmatch(r"[\d_]+", t.string):
                found = [int(t.string)]
            elif t.type in (tokenize.STRING, FSTRING):
                docstring = t.type == tokenize.STRING and previous in (tokenize.NEWLINE, tokenize.INDENT, tokenize.NL)
                if not docstring:
                    found = [int(m) for m in re.findall(r"(?<![\d.:-])\d{4,10}(?![\d-])", t.string)]
                    for code in re.findall(r"(?<![\d-])\d{3,6}-\d(?!\d)", t.string):
                        loinc.setdefault(code, where)
            for i in found:
                if (i >= 10_000 or i in SHORT_IDS) and i not in NOT_CONCEPTS:
                    ids.setdefault(i, where)
            if t.type not in (tokenize.COMMENT,):
                previous = t.type
    return ids, loinc


def retired_list_names() -> dict:
    """{concept ID: official name} of the retired diagnoses and of the concepts they stand for."""
    return {i: n for old, old_name, new, new_name in retired_conditions() for i, n in ((old, old_name), (new, new_name))}


def used_ingredients():
    from pasc.features import enhanced, indicators
    lists = [v for m in (indicators, enhanced) for k, v in vars(m).items() if k.endswith("_INDICATOR_LIST")]
    return sorted({n.lower() for lst in lists for ind in lst for n in ind.value.rxnorm_ingredient_names})


def fetch(cur, where: str) -> list:
    cur.execute(f"SELECT concept_id, concept_name, domain_id, vocabulary_id, concept_class_id, standard_concept, "
                f"concept_code, invalid_reason FROM {CDM_SCHEMA}.concept WHERE {where}")
    cols = ("concept_id", "concept_name", "domain_id", "vocabulary_id", "concept_class_id", "standard_concept",
            "concept_code", "invalid_reason")
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def compare(ids, loinc, ingredients, found_ids, found_loinc, found_ingredients, reference):
    """One row per concept with its status: ok, no reference, name differs, not found."""
    rows = []
    by_id = {int(r["concept_id"]): r for r in found_ids}
    for i, where in sorted(ids.items()):
        r = by_id.get(i)
        expected = reference.get(i, "")
        status = ("not found" if r is None else "no reference" if not expected
                  else "ok" if r["concept_name"].strip() == expected.strip() else "name differs")
        rows.append(dict(kind="concept_id", used=i, location=where, status=status, expected_name=expected, **(r or {})))
    for kind, used, found, key in (("loinc", loinc, found_loinc, "concept_code"),
                                   ("ingredient", dict.fromkeys(ingredients, "indicator"), found_ingredients, "concept_name")):
        for name, where in sorted(used.items()):
            hits = [r for r in found if str(r[key]).lower() == name.lower()]
            standard = [r for r in hits if r["standard_concept"] == "S"]
            best = (standard or hits or [{}])[0]
            rows.append(dict(kind=kind, used=name, location=where, expected_name="",
                             status="ok" if standard else "no standard concept" if hits else "not found", **best))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--list", action="store_true", help="print what would be looked up and stop")
    args = ap.parse_args()
    ids, loinc = used_concepts()
    ingredients = used_ingredients()
    with open(REFERENCE, newline="") as f:
        reference = {int(r["concept_id"]): r["concept_name"] for r in csv.DictReader(f)}
    for i, name in retired_list_names().items():
        ids.setdefault(i, "config/retired_conditions.csv")
        reference.setdefault(i, name)
    print(f"{len(ids)} concept IDs, {len(loinc)} LOINC codes, {len(ingredients)} ingredients")
    if args.list:
        print("IDs without a reference name:", {i: w for i, w in ids.items() if i not in reference})
        print("reference names no longer used:", sorted(set(reference) - set(ids)))
        return 0

    from pasc.db import connect
    cur = connect().cursor()
    quote = lambda xs: ", ".join("'" + str(x).replace("'", "''") + "'" for x in xs)
    rows = compare(ids, loinc, ingredients,
                   fetch(cur, f"concept_id IN ({', '.join(map(str, sorted(ids)))})"),
                   fetch(cur, f"vocabulary_id = 'LOINC' AND concept_code IN ({quote(sorted(loinc))})"),
                   fetch(cur, "vocabulary_id = 'RxNorm' AND concept_class_id = 'Ingredient' "
                              f"AND LOWER(concept_name) IN ({quote(ingredients)})"), reference)
    cur.execute(f"SELECT vocabulary_version FROM {CDM_SCHEMA}.vocabulary WHERE vocabulary_id = 'None'")
    version = [r[0] for r in cur.fetchall()]

    os.makedirs(OUT_DIR, exist_ok=True)
    fields = ["kind", "used", "location", "status", "expected_name", "concept_id", "concept_name", "domain_id",
              "vocabulary_id", "concept_class_id", "standard_concept", "concept_code", "invalid_reason"]
    with open(OUT_DIR / "concepts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    (OUT_DIR / "vocabulary_version.csv").write_text("vocabulary_version\n" + "\n".join(map(str, version)) + "\n")
    print(f"vocabulary {version}; wrote {OUT_DIR / 'concepts.csv'}")
    problems = [r for r in rows if r["status"] not in ("ok", "no reference")]
    for r in rows:
        if r["status"] != "ok":
            print(f"  {r['status']}: {r['kind']} {r['used']} ({r['location']}) official name "
                  f"{r.get('concept_name')!r}, expected {r['expected_name']!r}")
    print("all concepts agree with the reference" if not problems else f"{len(problems)} concepts need attention")
    if not problems:
        import check_diagnosis_names
        check_diagnosis_names.run(cur, OUT_DIR / "diagnosis_names.csv")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
