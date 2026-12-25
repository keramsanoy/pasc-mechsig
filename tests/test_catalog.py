"""The published feature tables are generated from the code; these tests keep the two together."""
import sys

import pandas as pd
import pytest

from fake_omop import cohort
from pasc.config.paths import REPO_ROOT
from pasc.features.enhanced import (
    CBC_SPECS, NUMERIC_LAB_SPECS, build_composite_features, build_temporal_divergence_composites,
    extract_cbc_indices, extract_numeric_labs,
)
from test_configs import _window
from test_extraction import LOINC_ID, db, window  # noqa: F401  (fixture)

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import check_concepts  # noqa: E402
import make_feature_catalog as catalog  # noqa: E402


def _columns(table):
    cols = {c for cell in table["columns"] for c in cell.split("; ")}
    return {c.replace("<window>", "w0_90") for c in cols}


def _features(df):
    return set(df.columns) - {"person_id"}


def test_catalogue_names_every_column_the_extraction_makes(db):  # noqa: F811
    for spec in (*NUMERIC_LAB_SPECS.values(), *CBC_SPECS.values()):
        code, unit = spec.loinc_codes[0], ("%" if spec is CBC_SPECS["rdw"] else None)
        db.lab(1, LOINC_ID[code], 1, 2, unit), db.lab(1, LOINC_ID[code], 5, 3, unit)
    cur, w, people = db.cursor(), window([1, 2]), cohort([1, 2])
    labs = extract_numeric_labs(cur, w, NUMERIC_LAB_SPECS, "w0_90")
    counts = extract_cbc_indices(cur, w, "w0_90")
    assert _columns(catalog.laboratory()) == _features(labs) | _features(counts)
    composites = _features(build_composite_features(cur, people, {"w0_90": labs}, {}, gi_window=(0, 90)))
    temporal = _features(build_temporal_divergence_composites(
        {"w30_60": _window("w30_60")}, people))
    assert _columns(catalog.composites()) == composites | temporal


def test_codings_reference_is_up_to_date():
    text = (REPO_ROOT / "docs" / "FEATURE_CODINGS_REFERENCE.md").read_text()
    assert catalog.markdown() in text, "run: python scripts/make_feature_catalog.py --docs"


def test_five_mechanism_indicators_need_a_measured_result():
    table = catalog.indicators()
    measured = table[table.trigger.isin(["Positive result", "Elevated result"])]
    assert len(measured) == 5 and "REPEATED_POS_SARS_COV2_TEST" in set(measured.indicator)
    assert table.set_index("indicator").trigger["REPEATED_DDIMER_TESTING"] == "Test repeated"


def test_every_concept_in_the_code_has_a_location_and_the_reference_no_leftovers():
    ids, loinc = check_concepts.used_concepts()
    reference = set(pd.read_csv(check_concepts.REFERENCE).concept_id)
    assert not reference - set(ids)
    assert {"89579-7", "1988-5"} <= set(loinc) and all(ids.values())
    assert 94769 not in ids and "94769-7" not in loinc       # antibody test, not an antigen test


@pytest.mark.parametrize("found, expected, status", [
    ("Pneumonia", "Pneumonia", "ok"), ("Melena", "Pneumonia", "name differs"), ("Pneumonia", "", "no reference"),
    (None, "Pneumonia", "not found")])
def test_concept_check_compares_the_official_name(found, expected, status):
    hits = [] if found is None else [dict(concept_id=1, concept_name=found)]
    rows = check_concepts.compare({1: "x.py:1"}, {}, [], hits, [], [], {1: expected} if expected else {})
    assert [r["status"] for r in rows] == [status]
