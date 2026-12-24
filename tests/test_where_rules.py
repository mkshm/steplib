"""WHERE rules: boolean operators, attribute paths, unknown and unevaluable outcomes."""

from __future__ import annotations

import pytest

from step21 import Schema, WhereStats, validate

from support import model_of

SCHEMA = """
SCHEMA d;
ENTITY base; END_ENTITY;
ENTITY marker SUBTYPE OF (base); END_ENTITY;
ENTITY holder;
  target : base;
  partner : OPTIONAL holder;
END_ENTITY;
ENTITY rule_host;
  link : OPTIONAL holder;
  label : STRING;
WHERE
  {rule}
END_ENTITY;
END_SCHEMA;
"""


def _run(rule: str, data: str) -> tuple[list[int | None], WhereStats]:
    """Return (violating ids, stats) for one rule."""
    schema = Schema.from_express(SCHEMA.replace("{rule}", f"wr1 : {rule};"))
    r = validate(model_of(data, schema="D"), schema, check_where=True)
    stats = r.where_stats
    assert stats is not None
    return [i.instance_id for i in r if i.code == "where"], stats


def _outcome(rule: str, data: str) -> tuple[list[int | None], int, int]:
    """Return (violating ids, rules evaluated, evaluations) for one rule."""
    ids, stats = _run(rule, data)
    return ids, stats.rules_supported, stats.evaluations


HOST_WITH_LINK = "#1=MARKER();#2=HOLDER(#1,$);#3=RULE_HOST(#2,'x');"
HOST_WITHOUT_LINK = "#3=RULE_HOST($,'x');"


@pytest.mark.parametrize(
    ("rule", "data", "violated"),
    [
        # EXISTS on an attribute
        ("EXISTS(link)", HOST_WITH_LINK, False),
        ("EXISTS(link)", HOST_WITHOUT_LINK, True),
        # NOT and AND
        ("NOT EXISTS(link)", HOST_WITH_LINK, True),
        ("EXISTS(link) AND EXISTS(label)", HOST_WITH_LINK, False),
        ("EXISTS(link) AND EXISTS(label)", HOST_WITHOUT_LINK, True),
        ("(EXISTS(link)) OR (EXISTS(label))", HOST_WITHOUT_LINK, False),
        # TYPEOF along an attribute path through another instance
        ("'D.MARKER' IN TYPEOF(link\\holder.target)", HOST_WITH_LINK, False),
        ("'D.HOLDER' IN TYPEOF(link\\holder.target)", HOST_WITH_LINK, True),
        ("'D.HOLDER' IN TYPEOF(SELF\\rule_host.link)", HOST_WITH_LINK, False),
        # USEDIN with an entity-only role counts references from any attribute
        # USEDIN needs a SCHEMA.ENTITY.ATTR role; anything else matches nothing
        ("SIZEOF(USEDIN(SELF, 'D.HOLDER')) = 0", HOST_WITH_LINK, False),
        ("SIZEOF(USEDIN(SELF, 'RULE_HOST.LINK')) > 0", HOST_WITH_LINK, True),
        ("SIZEOF(USEDIN(link\\holder.target, 'D.HOLDER.TARGET')) = 1",
         HOST_WITH_LINK, False),
        # TYPEOF of a STRING is ['STRING']: a definite FALSE
        ("'D.MARKER' IN TYPEOF(label)", HOST_WITH_LINK, True),
        # arithmetic, comparisons, strings, functions
        ("LENGTH(label) + 1 = 2", HOST_WITH_LINK, False),
        ("label LIKE 'y'", HOST_WITH_LINK, True),
        ("SIZEOF(QUERY(h <* USEDIN(link\\holder.target, '') | h.partner = h)) = 0",
         HOST_WITH_LINK, False),
    ],
)  # fmt: skip
def test_rule_outcomes(rule: str, data: str, *, violated: bool) -> None:
    ids, supported, _ = _outcome(rule, data)
    assert supported == 1
    assert (3 in ids) is violated


@pytest.mark.parametrize(
    "rule",
    [
        # $ is indeterminate: comparing it is UNKNOWN (TYPEOF(?) is the
        # empty set, 15.25, so membership in it is a definite FALSE) ...
        "link = link",
        # ... and UNKNOWN survives OR FALSE, AND TRUE and NOT
        "(link = link) OR FALSE",
        "(link = link) AND EXISTS(label)",
        "NOT (link = link)",
        "link.target :=: link.target",
    ],
)
def test_unknown_is_never_reported(rule: str) -> None:
    ids, stats = _run(rule, HOST_WITHOUT_LINK)
    assert (stats.rules_supported, stats.evaluations, stats.unknown) == (1, 1, 1)
    assert ids == []


@pytest.mark.parametrize(
    ("rule", "reason"),
    [
        ("EXISTS(nonexistent)", "unresolved name"),
        ("'D.MARKER' IN TYPEOF(nonexistent)", "unresolved name"),
        ("EXISTS(label\\holder.target)", "group qualifier on STRING"),
        ("EXISTS(nonexistent) OR NOT EXISTS(label)", "unresolved name"),
        ("NOT EXISTS(nonexistent)", "unresolved name"),
        ("no_such_function(link) > 0", "unknown function"),
        ("label + 1 > 0", "operator + on STRING and INTEGER"),
    ],
)
def test_unevaluable_rules_are_counted_not_reported(rule: str, reason: str) -> None:
    ids, stats = _run(rule, HOST_WITH_LINK)
    assert ids == []
    assert (stats.rules_supported, stats.evaluations, stats.errors) == (0, 0, 1)
    assert any(reason in r for r in stats.failures), stats.failures


@pytest.mark.parametrize(
    "rule",
    ["(EXISTS(link)", "EXISTS(link) EXISTS(label)"],  # broken: entity skipped
)
def test_unparseable_rules_are_skipped(rule: str) -> None:
    ids, supported, evaluations = _outcome(rule, HOST_WITHOUT_LINK)
    assert (ids, supported, evaluations) == ([], 0, 0)


def test_complex_instance_attribute_lookup() -> None:
    data = "#1=MARKER();#2=HOLDER(#1,$);#3=(BASE()RULE_HOST(#2,'x'));"
    ids, _, evaluations = _outcome("EXISTS(link)", data)
    assert evaluations == 1
    assert ids == []
    missing = "#3=(BASE()RULE_HOST($,'x'));"
    assert _outcome("EXISTS(link)", missing)[0] == [3]
    assert _outcome("EXISTS(nonexistent)", missing)[0] == []


def test_rule_on_entity_with_unknown_supertype_is_unknown() -> None:
    schema = Schema.from_express("""
    SCHEMA d;
    ENTITY e SUBTYPE OF (missing); a : INTEGER;
    WHERE wr1 : EXISTS(a);
    END_ENTITY;
    END_SCHEMA;
    """)
    r = validate(model_of("#1=E(1);", schema="D"), schema, check_where=True)
    assert not any(i.code == "where" for i in r)
