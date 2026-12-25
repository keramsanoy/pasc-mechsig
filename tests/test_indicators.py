"""Indicator catalogue: 20 viral, 32 immunoinflammatory, 14 endothelial, 4 mast-cell, 2 symptom proxies."""
from pasc.features.enhanced import (
    ENH_ENDO_INDICATOR_LIST,
    ENH_EXPLORATORY_INDICATOR_LIST,
    ENH_IMMUNO_INDICATOR_LIST,
    ENH_VIRAL_INDICATOR_LIST,
    SYMPTOM_PROXY_INDICATOR_LIST,
)
from pasc.features.indicators import ENDO_INDICATOR_LIST, IMMUNO_INDICATOR_LIST, VIRAL_INDICATOR_LIST


def _names(*lists):
    return [ind.name for lst in lists for ind in lst]


def test_cluster_sizes():
    assert len(VIRAL_INDICATOR_LIST) + len(ENH_VIRAL_INDICATOR_LIST) == 20
    assert len(IMMUNO_INDICATOR_LIST) + len(ENH_IMMUNO_INDICATOR_LIST) == 32
    assert len(ENDO_INDICATOR_LIST) + len(ENH_ENDO_INDICATOR_LIST) == 14
    assert len(ENH_EXPLORATORY_INDICATOR_LIST) == 4  # mast-cell indicators outside the clusters
    assert sorted(_names(SYMPTOM_PROXY_INDICATOR_LIST)) == ["GI_DX_ANY", "RESP_DX_ANY"]  # in no mechanism set


def test_indicator_names_are_unique_within_and_across_clusters():
    names = _names(VIRAL_INDICATOR_LIST, ENH_VIRAL_INDICATOR_LIST,
                   IMMUNO_INDICATOR_LIST, ENH_IMMUNO_INDICATOR_LIST,
                   ENDO_INDICATOR_LIST, ENH_ENDO_INDICATOR_LIST,
                   ENH_EXPLORATORY_INDICATOR_LIST, SYMPTOM_PROXY_INDICATOR_LIST)
    assert len(names) == len(set(names)) == 72


def test_every_indicator_names_a_cdm_event_table():
    tables = {"CDMPHI.measurement", "CDMPHI.observation", "CDMPHI.condition_occurrence",
              "CDMPHI.procedure_occurrence", "CDMPHI.drug_exposure", "CDMPHI.visit_occurrence"}
    for lst in (VIRAL_INDICATOR_LIST, ENH_VIRAL_INDICATOR_LIST, IMMUNO_INDICATOR_LIST,
                ENH_IMMUNO_INDICATOR_LIST, ENDO_INDICATOR_LIST, ENH_ENDO_INDICATOR_LIST,
                ENH_EXPLORATORY_INDICATOR_LIST, SYMPTOM_PROXY_INDICATOR_LIST):
        for ind in lst:
            spec = ind.value
            assert spec.table in tables or spec.constant_zero, (ind.name, spec.table)


def test_duplicate_pcr_indicators_are_gone():
    names = _names(VIRAL_INDICATOR_LIST, ENH_VIRAL_INDICATOR_LIST)
    assert {"CMV_PCR_ANY", "EBV_PCR_ANY"}.isdisjoint(names)
    assert {"CMV_PCR_ANY_VALUE", "EBV_PCR_ANY_VALUE"} <= set(names)


def test_wrong_concept_ids_are_not_used():
    """IDs whose official name does not fit the features."""
    wrong = {4103703, 258780, 313219, 433701, 4266367, 37396514, 4189605}
    for lst in (VIRAL_INDICATOR_LIST, ENH_VIRAL_INDICATOR_LIST, IMMUNO_INDICATOR_LIST, ENH_IMMUNO_INDICATOR_LIST,
                ENDO_INDICATOR_LIST, ENH_ENDO_INDICATOR_LIST, ENH_EXPLORATORY_INDICATOR_LIST,
                SYMPTOM_PROXY_INDICATOR_LIST):
        for ind in lst:
            for c in ind.value.concepts_any_of:
                assert wrong.isdisjoint({*c.direct_ids, *c.ancestor_ids}), ind.name
                assert "94769-7" not in c.loinc_codes, ind.name
