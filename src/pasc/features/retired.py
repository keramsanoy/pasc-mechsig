"""Hierarchy for diagnosis queries that also covers concepts the vocabulary has retired.

``concept_ancestor`` contains standard concepts only. A diagnosis that a later vocabulary release has retired stays in
``condition_occurrence`` under its old concept and then lies below no ancestor, so every query on the hierarchy
misses it. :func:`condition_ancestor` returns the hierarchy together with these concepts. A retired concept gets the
ancestors of

1. the standard diagnosis that the vocabulary names as its replacement (relationship "Maps to"), and
2. for the concepts without such a replacement, the standard diagnosis given in ``config/retired_conditions.csv``,
   which was compiled by hand.

Only diagnoses are extended; drug and procedure queries use ``concept_ancestor`` itself.
"""
import csv
from functools import lru_cache

from pasc.config.omop import CDM_SCHEMA
from pasc.config.paths import REPO_ROOT

RETIRED_CONDITIONS = REPO_ROOT / "src" / "pasc" / "config" / "retired_conditions.csv"
TABLE = '"#retired_ancestor"'           # local temporary table of the database session


@lru_cache(maxsize=1)
def retired_conditions() -> tuple:
    """Rows of the hand-made list: (retired ID, its name, ID it stands for, name of that concept)."""
    with open(RETIRED_CONDITIONS, newline="") as f:
        return tuple((int(r["concept_id"]), r["concept_name"], int(r["stands_for_id"]), r["stands_for_name"])
                     for r in csv.DictReader(f))


def _exists(cur) -> bool:
    try:
        cur.execute(f"SELECT COUNT(*) FROM {TABLE}")
        cur.fetchall()
        return True
    except Exception:      # no rollback: it could empty the cohort table uploaded just before
        return False


def _create(cur) -> None:
    cur.execute(f"CREATE LOCAL TEMPORARY TABLE {TABLE} (ancestor_concept_id BIGINT, descendant_concept_id BIGINT)")
    not_standard = "COALESCE(rc.standard_concept, '-') <> 'S'"
    cur.execute(f"""
        INSERT INTO {TABLE}
        SELECT DISTINCT ca.ancestor_concept_id, rc.concept_id
        FROM (SELECT DISTINCT condition_concept_id FROM {CDM_SCHEMA}.condition_occurrence) seen
        JOIN {CDM_SCHEMA}.concept rc ON rc.concept_id = seen.condition_concept_id AND {not_standard}
        JOIN {CDM_SCHEMA}.concept_relationship r
          ON r.concept_id_1 = rc.concept_id AND r.relationship_id = 'Maps to' AND r.invalid_reason IS NULL
        JOIN {CDM_SCHEMA}.concept sc
          ON sc.concept_id = r.concept_id_2 AND sc.standard_concept = 'S' AND sc.domain_id = 'Condition'
        JOIN {CDM_SCHEMA}.concept_ancestor ca ON ca.descendant_concept_id = sc.concept_id
    """)
    groups: dict = {}
    for retired_id, _, stands_for, _ in retired_conditions():
        groups.setdefault(stands_for, []).append(retired_id)
    for stands_for, ids in groups.items():
        cur.execute(f"""
            INSERT INTO {TABLE}
            SELECT ca.ancestor_concept_id, rc.concept_id
            FROM {CDM_SCHEMA}.concept rc
            JOIN {CDM_SCHEMA}.concept_ancestor ca ON ca.descendant_concept_id = {stands_for}
            WHERE rc.concept_id IN ({', '.join(map(str, ids))}) AND {not_standard}
        """)
    cur.connection.commit()
    cur.execute(f"SELECT COUNT(DISTINCT descendant_concept_id) FROM {TABLE}")
    print(f"  Hierarchy extended by {cur.fetchall()[0][0]:,} retired diagnosis concepts", flush=True)


def condition_ancestor(cur) -> str:
    """SQL subquery (ancestor_concept_id, descendant_concept_id) to use in place of concept_ancestor for diagnoses."""
    if not _exists(cur):
        _create(cur)
    return (f"(SELECT ancestor_concept_id, descendant_concept_id FROM {CDM_SCHEMA}.concept_ancestor "
            f"UNION ALL SELECT ancestor_concept_id, descendant_concept_id FROM {TABLE})")
