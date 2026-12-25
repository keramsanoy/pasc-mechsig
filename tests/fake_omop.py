"""A small OMOP database in SQLite that runs the SAP HANA SQL of the feature extraction.

Synthetic patients only.  It covers what the extraction uses: session-local temporary
tables, DAYS_BETWEEN, ADD_DAYS and TO_VARCHAR for times.  Day numbers in the helpers are relative to INDEX.
"""
import datetime as dt
import re
import sqlite3

import pandas as pd

INDEX = dt.date(2021, 3, 1)
TABLES = {
    "concept": ["concept_id", "concept_name", "domain_id", "vocabulary_id", "concept_class_id",
                "standard_concept", "concept_code", "invalid_reason"],
    "concept_ancestor": ["ancestor_concept_id", "descendant_concept_id", "min_levels_of_separation"],
    "concept_relationship": ["concept_id_1", "concept_id_2", "relationship_id", "invalid_reason"],
    "person": ["person_id", "birth_datetime", "gender_concept_id", "race_concept_id", "ethnicity_concept_id"],
    "condition_occurrence": ["person_id", "condition_concept_id", "condition_source_value", "condition_start_date"],
    "procedure_occurrence": ["person_id", "procedure_concept_id", "procedure_source_value", "procedure_date"],
    "drug_exposure": ["person_id", "drug_concept_id", "drug_source_value", "drug_exposure_start_date"],
    "measurement": ["person_id", "measurement_id", "measurement_concept_id", "measurement_source_value",
                    "measurement_date", "measurement_datetime", "value_as_number", "value_as_concept_id", "value_source_value",
                    "range_high", "unit_concept_id", "unit_source_value", "measurement_source_concept_id"],
    "observation": ["person_id", "observation_concept_id", "observation_source_value", "observation_date",
                    "value_as_number", "value_as_concept_id", "value_as_string"],
    "visit_occurrence": ["person_id", "visit_occurrence_id", "visit_concept_id", "visit_start_date",
                         "visit_end_date", "care_site_id", "provider_id"],
    "care_site": ["care_site_id", "care_site_name"],
    "provider": ["provider_id", "specialty_concept_id", "specialty_source_value"],
}


def day(n: int) -> str:
    return (INDEX + dt.timedelta(days=n)).isoformat()


class _Cursor:
    def __init__(self, db):
        self.connection, self._c, self.description = db, db.sql.cursor(), None

    @staticmethod
    def _translate(q):
        q = re.sub(r"CREATE LOCAL TEMPORARY (COLUMN )?TABLE", "CREATE TEMP TABLE", q)
        return re.sub(r'(?<!")#cohort_temp', '"#cohort_temp"', q)

    def execute(self, q, params=None):
        self._c.execute(self._translate(q), params or ())
        self.description = [(d[0].upper(),) for d in self._c.description or ()]

    def executemany(self, q, rows):
        self._c.executemany(self._translate(q), [tuple(str(v) if isinstance(v, dt.date) else v for v in r)
                                                 for r in rows])

    def fetchall(self):
        return self._c.fetchall()

    def fetchone(self):
        return self._c.fetchone()


class FakeOmop:
    """Add concepts and records, then pass ``cursor()`` to the extraction functions."""

    def __init__(self):
        self.sql = sqlite3.connect(":memory:")
        self.sql.execute("ATTACH ':memory:' AS CDMPHI")
        self.sql.execute("PRAGMA case_sensitive_like = ON")      # as in SAP HANA
        parse = lambda x: dt.date.fromisoformat(str(x)[:10])
        self.sql.create_function("DAYS_BETWEEN", 2, lambda a, b: (parse(b) - parse(a)).days if a and b else None)
        self.sql.create_function("ADD_DAYS", 2,
                                 lambda a, n: (parse(a) + dt.timedelta(days=n)).isoformat() if a else None)
        self.sql.create_function("TO_VARCHAR", 2, lambda a, fmt: {"HH24:MI:SS": a[11:19]}[fmt] if a else None)
        for name, cols in TABLES.items():
            self.sql.execute(f"CREATE TABLE CDMPHI.{name} ({', '.join(cols)})")
        self._next = 0

    def cursor(self):
        self.sql.commit()                  # the extraction rolls back after a failed DROP TABLE
        return _Cursor(self)

    def commit(self):
        self.sql.commit()

    def rollback(self):
        self.sql.rollback()

    def isconnected(self):
        return True

    def insert(self, table, **values):
        cols = TABLES[table]
        unknown = set(values) - set(cols)
        assert not unknown, f"{table} has no column {unknown}"
        self.sql.execute(f"INSERT INTO CDMPHI.{table} VALUES ({','.join('?' * len(cols))})",
                         [values.get(c) for c in cols])

    def concept(self, cid, name, domain, code=None, vocabulary="SNOMED", cls="", standard="S", below=()):
        self.insert("concept", concept_id=cid, concept_name=name, domain_id=domain, vocabulary_id=vocabulary,
                    concept_class_id=cls, standard_concept=standard, concept_code=code or str(cid))
        for anc in (cid, *below):
            self.insert("concept_ancestor", ancestor_concept_id=anc, descendant_concept_id=cid,
                        min_levels_of_separation=int(anc != cid))

    def retired(self, cid, name, maps_to=None, invalid="U"):
        """A diagnosis concept that is no longer standard: not in concept_ancestor, with or without a replacement."""
        self.insert("concept", concept_id=cid, concept_name=name, domain_id="Condition", vocabulary_id="SNOMED",
                    concept_code=str(cid), invalid_reason=invalid)
        if maps_to is not None:
            self.insert("concept_relationship", concept_id_1=cid, concept_id_2=maps_to, relationship_id="Maps to")

    def loinc(self, cid, code, name="lab"):
        self.concept(cid, name, "Measurement", code=code, vocabulary="LOINC", cls="Lab Test")

    def condition(self, pid, cid, on, source="x"):
        self.insert("condition_occurrence", person_id=pid, condition_concept_id=cid, condition_source_value=source,
                    condition_start_date=day(on))

    def procedure(self, pid, cid, on, source="x"):
        self.insert("procedure_occurrence", person_id=pid, procedure_concept_id=cid, procedure_source_value=source,
                    procedure_date=day(on))

    def drug(self, pid, cid, on, source="x"):
        self.insert("drug_exposure", person_id=pid, drug_concept_id=cid, drug_source_value=source,
                    drug_exposure_start_date=day(on))

    def lab(self, pid, cid, on, value=None, unit=None, source="x", answer=None, range_high=None, time="00:00:00"):
        self._next += 1
        self.insert("measurement", person_id=pid, measurement_id=self._next, measurement_concept_id=cid,
                    measurement_source_value=source, measurement_date=day(on),
                    measurement_datetime=f"{day(on)} {time}", value_as_number=value,
                    value_as_concept_id=answer, range_high=range_high, unit_source_value=unit)

    def observe(self, pid, cid, on, answer=None, source="x"):
        self.insert("observation", person_id=pid, observation_concept_id=cid, observation_source_value=source,
                    observation_date=day(on), value_as_concept_id=answer)

    def visit(self, pid, start, end=None, concept=9201, site=None):
        self._next += 1
        self.insert("visit_occurrence", person_id=pid, visit_occurrence_id=self._next, visit_concept_id=concept,
                    visit_start_date=day(start), visit_end_date=None if end is None else day(end), care_site_id=site)


def cohort(pids, discharge=None) -> pd.DataFrame:
    """Cohort table; ``discharge`` maps a person to the discharge day of an inpatient."""
    discharge = discharge or {}
    return pd.DataFrame(dict(
        person_id=list(pids), covid_index_date=pd.Timestamp(INDEX), label=0,
        is_inpatient=[int(p in discharge) for p in pids],
        discharge_date=[pd.Timestamp(day(discharge[p])) if p in discharge else pd.NaT for p in pids],
        age_at_index=50, gender_concept_id=8532, first_pacs_date=pd.NaT,
    ))
