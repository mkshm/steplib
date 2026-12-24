"""UUIDs of annotations: UUID_ATTRIBUTE subtypes and UUID-named anchors."""

from __future__ import annotations

import step21

from step21_render import build_scene
from step21_render.pmi import Uuid
from step21_render.summary import annotation_details, report
from step21_render.uuids import assign_uuids, uuid_targets
from test_conformance import with_sections
from test_links import Part, by_name
from test_pmi import TOL

U1 = "0f8fad5b-d9cb-469f-a165-70867728950e"
U2 = "7c9e6679-7425-50e0-a8ec-5a2b8f4c3d10"
U3 = "16fd2706-8baf-433b-82eb-8c7fada847da"
U4 = "6ba7b810-9dad-41d1-80b4-00c04fd430c8"
U5 = "c56a4180-65aa-42ec-a945-5fd21dec0538"


def _part() -> tuple[Part, dict[str, int]]:
    p = Part()
    b, f = p.b, p.faces
    ids: dict[str, int] = {}
    ids["note"] = p.note("tolerance")
    ids["callout"] = b.add(f"DRAUGHTING_CALLOUT('',(#{ids['note']}))")
    measure = b.add("LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.1),$)")
    ids["tolerance"] = b.add(
        f"FLATNESS_TOLERANCE('t','',#{measure},#{p.aspect('SHAPE_ASPECT', f[0])})"
    )
    p.presents(ids["tolerance"], ids["callout"])
    ids["plain"] = p.note("plain")
    ids["anchored"] = p.note("anchored")
    # On the semantic PMI, as a set; on the callout, as lists (complex).
    ids["v4"] = b.add(
        f"V4_UUID_ATTRIBUTE('{U1}',UUID_SET_ITEM((#{ids['tolerance']},#{f[1]})))"
    )
    ids["hash"] = b.add(
        "(HASH_BASED_V5_UUID_ATTRIBUTE('SHA-1')"
        f"UUID_ATTRIBUTE('{U2}',UUID_LIST_ITEM(((#{ids['callout']}),(#{f[2]}))))"
        "V5_UUID_ATTRIBUTE())"
    )
    # On the occurrence, untyped; the same item twice; a v5 with location.
    ids["v5"] = b.add(f"V5_UUID_ATTRIBUTE('{U3}',(#{ids['note']},#{ids['note']}))")
    b.add(f"UUID_ATTRIBUTE_WITH_APPROXIMATE_LOCATION('{U5}',(#{ids['note']}),$,$)")
    # Ignored: no identifier, too few attributes, a dangling item.
    b.add(f"V4_UUID_ATTRIBUTE('',(#{ids['plain']}))")
    b.add("V4_UUID_ATTRIBUTE('x')")
    b.add(f"V4_UUID_ATTRIBUTE('{U4}',(#99999))")
    return p, ids


def test_uuids_of_annotations() -> None:
    p, ids = _part()
    anchors = (
        f"ANCHOR;<urn:uuid:{U4.upper()}>=#{ids['anchored']};"
        f"<{U4}>=#{ids['anchored']};<not-a-uuid>=#{ids['plain']};"
        f"<{U5}>=(#{ids['plain']});ENDSEC;"
    )
    scene = build_scene(step21.loads(with_sections(p.b, anchors)), tolerance=TOL)
    note = by_name(scene, "tolerance")
    assert note.definitions == (ids["tolerance"],)
    assert note.uuids == (
        Uuid(U3, "v5", "occurrence", ids["note"], ids["v5"]),
        Uuid(U5, "unversioned", "occurrence", ids["note"], ids["v5"] + 1),
        Uuid(U2, "v5, hash SHA-1", "callout", ids["callout"], ids["hash"]),
        Uuid(U1, "v4", "semantics", ids["tolerance"], ids["v4"]),
    )
    assert by_name(scene, "anchored").uuids == (
        Uuid(U4.upper(), "anchor", "occurrence", ids["anchored"]),
        Uuid(U4, "anchor", "occurrence", ids["anchored"]),
    )
    assert by_name(scene, "plain").uuids == ()
    assert scene.stats.uuid_annotations == 2
    rows = annotation_details(scene, note)
    assert ("UUID", f"{U1} (v4; semantics #{ids['tolerance']})") in rows
    assert [k for k, _ in rows].count("UUID") == 4
    assert ("UUID", "") not in annotation_details(scene, by_name(scene, "plain"))
    pmi = dict(dict(report(scene))["PMI"])
    assert pmi["with UUIDs"] == "2"


def test_anchors_survive_a_reference_section() -> None:
    p, ids = _part()
    text = with_sections(
        p.b,
        f"ANCHOR;<{U4}>=#{ids['plain']};ENDSEC;REFERENCE;#9000=<#{U4}>;ENDSEC;",
    )
    scene = build_scene(step21.loads(text), tolerance=TOL)
    assert by_name(scene, "plain").uuids == (
        Uuid(U4, "anchor", "occurrence", ids["plain"]),
    )


def test_hash_without_function_and_no_annotations() -> None:
    model = step21.loads(
        Part()
        .b.text()
        .replace(
            "ENDSEC;END",
            f"#9001=HASH_BASED_V5_UUID_ATTRIBUTE('{U1}',(#1));"
            f"#9002=(UUID_ATTRIBUTE('{U2}',(#1))V4_UUID_ATTRIBUTE()"
            "HASH_BASED_V5_UUID_ATTRIBUTE(1));"
            "#9003=(V4_UUID_ATTRIBUTE()UUID_ATTRIBUTE_WITH_APPROXIMATE_LOCATION($,$));"
            "ENDSEC;END",
            1,
        )
    )
    found = uuid_targets(model)
    assert found[1] == [(U1, "v5, hash", 9001), (U2, "v5, hash", 9002)]
    assert assign_uuids(model, []) == 0
