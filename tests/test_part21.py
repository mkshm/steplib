r"""ISO 10303-21:2016 clause by clause: the reader, the writer and `validate`.

Each requirement comes as a violation and its nearest legal counterpart,
where `validate`'s integrity layer judges it, and the clause's own example
tables run as printed.

- 5.2, 5.6: control characters (U+0000-U+001F, U+007F) are ignored wherever
  they appear, within tokens and strings too, so a line break inside `#12`
  or `'ab'` is no break at all; a byte order mark before the file is
  tolerated. Offsets (`Token.start`, errors, signatures) stay the source's.
- 6.4: the examples of integers, reals, strings (6.4.3.2-6.4.3.4) and entity
  instance names; names of only zeros are no names (6.4.4.3/6.4.4.4), and an
  integer names an entity or a value, not both.
- Table 3: a typed parameter wraps exactly one parameter; any record of a
  complex instance may have a user-defined keyword.
- 9.1: anchor names are unique; anchored names are defined.
- 10.1: a REFERENCE name is associated once and defined in no data section,
  and it is defined for the data that uses it (no `dangling-ref`).
- 11.1: the DATA sections' parameter lists.

Deliberate leniencies of the reader, each pinned below (it reads what a
writer gets wrong, the standard's text is what `dumps` writes):

- small letters in keywords, enumerations, hexadecimal digits and the
  exponent `e` are read (Table 2 has capitals only);
- a reverse solidus not starting a directive is read as itself, and an
  `\X2\` run whose length is not a multiple of four is kept as written;
- `\N\` and `\F\` in a string become a newline and a form feed by default,
  for callers that print them; 13 says they "do not contribute to the
  effective contents of the string", which `print_directives=False` gives.
"""

from __future__ import annotations

import contextlib
import re
import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import step21
from step21 import (
    Binary,
    EntityRef,
    StepSyntaxError,
    TypedParameter,
    ValueRef,
    decode_string,
    dumps,
    loads,
    tokenize,
    validate,
)

from support import model_of, step_text

_HEADER = (
    "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('x'),'4;1');\n"
    "FILE_NAME('a','2020-01-01T00:00:00',(''),(''),'','','');\n"
    "FILE_SCHEMA(({schemas}));\nENDSEC;\n"
)


def _file(body: str, *, schemas: str = "'S'") -> str:
    """A file: the header, `body` (sections), the end."""
    return _HEADER.format(schemas=schemas) + body + "END-ISO-10303-21;\n"


def _codes(text: str) -> list[tuple[str, str]]:
    """The integrity issues of a file, as (code, message)."""
    return [(i.code, i.message) for i in validate(loads(text))]


# -- 5.2, 5.6: control characters are ignored ------------------------------------


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        ("#1=A(12\n3);", [123]),  # within an INTEGER
        ("#1=A(-1.\r\n5E\n2);", [-150.0]),  # within a REAL, CR LF
        ("#1=A('ab\ncd');", ["abcd"]),  # within a STRING
        ("#1=A('ab\n');", ["ab"]),  # ... at its end
        ("#1=A('a\tb\x7fc');", ["abc"]),  # tab and DEL
        ("#1=A(.T\nRUE.);", [step21.Enumeration("TRUE")]),  # an ENUMERATION
        ('#1=A("0\nF");', [Binary(0xF, 4)]),  # a BINARY
        ("#1=A(#\n2);#2=B();", [EntityRef(2)]),  # an instance name
        ("#1=POI\nNT(1);", [1]),  # a KEYWORD
        ("#1=A(LENGTH_\nMEASURE(2.));", [TypedParameter("LENGTH_MEASURE", [2.0])]),
    ],
)
def test_line_breaks_within_tokens_are_ignored(
    record: str, expected: list[object]
) -> None:
    model = loads(_file(f"DATA;\n{record}\nENDSEC;\n"))
    inst = model[1]
    assert inst.parameters == expected
    if "POI" in record:
        assert inst.keyword == "POINT"


@pytest.mark.parametrize("control", ["\t", "\x0c", "\x0b", "\x00", "\x1a", "\x7f"])
def test_other_control_characters_separate_nothing(control: str) -> None:
    # Ignored between tokens as much as within them.
    text = _file(f"DATA;{control}\n#1{control}={control}A(1,{control}2);ENDSEC;\n")
    assert loads(text)[1].parameters == [1, 2]


def test_a_byte_order_mark_before_the_file_is_tolerated() -> None:
    assert loads("\ufeff" + _file("DATA;\n#1=A(1);\nENDSEC;\n"))[1].parameters == [1]


def test_offsets_stay_in_the_source_text() -> None:
    plain = list(tokenize("#12 =\nA(1);"))
    assert [(t.value, t.start) for t in plain[:3]] == [("#12", 0), ("=", 4), ("A", 6)]
    tokens = list(tokenize("#1\n2=A(1);"))
    assert [(t.kind, t.value, t.start) for t in tokens[:3]] == [
        ("ENTITY", "#12", 0),
        ("EQ", "=", 4),
        ("KEYWORD", "A", 5),
    ]
    # An error after a token split by a line break is located in the source.
    bad = _file("DATA;\n#1=A(12\n3);\n#2=B(?);\nENDSEC;\n")
    with pytest.raises(StepSyntaxError) as caught:
        loads(bad)
    line = bad.splitlines()[caught.value.line - 1]  # type: ignore[operator]
    assert line == "#2=B(?);" and line[caught.value.column - 1] == "?"  # type: ignore[operator]
    # So is one while scanning, and the signatures after the end are found.
    with pytest.raises(StepSyntaxError, match="unexpected character"):
        list(tokenize("#1\n2=A(1);\n\u00e9"))
    signed = loads(
        _file("DATA;\n#1=A(1\n2);\nENDSEC;\n") + "SIGNATURE\nYWJj\nENDSEC;\n"
    )
    assert [s.content for s in signed.exchange.signatures] == ["YWJj"]


@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.tuples(st.integers(0, 10**6), st.sampled_from(["\n", "\r\n", "\t", "\x0c"])),
        max_size=12,
    )
)
def test_control_characters_anywhere_change_nothing(
    breaks: list[tuple[int, str]],
) -> None:
    """Line breaks put anywhere in a file leave its meaning as it was (5.6)."""
    text = _file(
        "DATA;\n#10=A('text, with \\X2\\03C0\\X0\\',12,-3.5E-2,.ENUM.,"
        "(#11,$,*),\"1F\",B(7));\n#11=(C(1)D('x'));\nENDSEC;\n"
    )
    broken = text
    for at, control in sorted(breaks, reverse=True):
        k = at % (len(text) + 1)
        broken = broken[:k] + control + broken[k:]
    assert dumps(loads(broken)) == dumps(loads(text))


# -- 6.4: the simple data types, on the clause's examples ------------------------


@pytest.mark.parametrize(
    ("text", "value"),
    [("16", 16), ("+12", 12), ("-349", -349), ("012", 12), ("00", 0)],
)
def test_6_4_1_valid_integers(text: str, value: int) -> None:
    assert model_of(f"#1=A({text});")[1].parameters == [value]


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("+0.0E0", 0.0),
        ("-0.0E-0", 0.0),
        ("1.5", 1.5),
        ("-32.178E+02", -3217.8),
        ("0.25E8", 25e6),
        ("0.E25", 0.0),
        ("2.", 2.0),
        ("5.0", 5.0),
    ],
)
def test_6_4_2_valid_reals(text: str, value: float) -> None:
    (got,) = model_of(f"#1=A({text});")[1].parameters
    assert isinstance(got, float) and got == pytest.approx(value)


@pytest.mark.parametrize("text", ["1.2E3.", "3.E", ".5"])
def test_6_4_2_invalid_reals(text: str) -> None:
    with pytest.raises(StepSyntaxError):
        model_of(f"#1=A({text});")


def test_6_4_2_a_comma_is_no_part_of_a_real() -> None:
    # In a parameter list `1,000.00` is two parameters, not one thousand.
    assert model_of("#1=A(1,000.00);")[1].parameters == [1, 0.0]


@pytest.mark.parametrize("text", ["1E05", "1"])
def test_6_4_2_no_full_stop_is_no_real(text: str) -> None:
    # Not REALs: `1` is an INTEGER, `1E05` an INTEGER then a keyword.
    try:
        values = model_of(f"#1=A({text});")[1].parameters
    except StepSyntaxError:
        return
    assert not any(isinstance(v, float) for v in values)


@pytest.mark.parametrize(
    ("stored", "contents"),
    [
        # 6.4.3.2
        ("CAT", "CAT"),
        ("Don''t", "Don't"),
        ("''", "'"),
        ("", ""),
        ("\\S\\Drger", "Ärger"),
        ("h\\S\\ttel", "hôtel"),
        ("\\PE\\\\S\\*\\S\\U\\S\\b", "Њет"),
        # 6.4.3.3
        ("\\X2\\03C0\\X0\\", "π"),
        ("\\X2\\03B103B203B3\\X0\\", "αβγ"),
        ("\\X4\\0001F638\\X0\\", "\U0001f638"),
        ("\\X4\\0001F6380001F596\\X0\\", "\U0001f638\U0001f596"),
        # 6.4.3.4
        ("see \\X\\A7 4.1", "see § 4.1"),
        ("line one\\X\\0Aline two", "line one\nline two"),
        # 6.4.3.1: UTF-8 characters as they are
        ("π and \U0001f638", "π and \U0001f638"),
    ],
)
def test_6_4_3_strings(stored: str, contents: str) -> None:
    assert model_of(f"#1=A('{stored}');")[1].parameters == [contents]


def test_6_4_3_3_the_x4_example_as_printed_is_seven_digits() -> None:
    # The standard prints '\X4\001F638\X0\', seven hexadecimal digits where
    # \X4\ takes groups of eight: it is no EXTENDED4 directive and is kept.
    assert decode_string("\\X4\\001F638\\X0\\") != "\U0001f638"


@pytest.mark.parametrize(("text", "ident"), [("#12", 12), ("#023", 23)])
def test_6_4_4_3_entity_instance_names(text: str, ident: int) -> None:
    model = model_of(f"{text}=A();#1=B({text});")
    assert ident in model and model[1].parameters == [EntityRef(ident)]


@pytest.mark.parametrize("text", ["#Faraday", "#439A6", "#+23", "#00.1", "74"])
def test_6_4_4_3_invalid_entity_instance_names(text: str) -> None:
    with pytest.raises(StepSyntaxError):
        model_of(f"{text}=A();")


@pytest.mark.parametrize("data", ["#0=A();", "#000=A();#1=B(#000);", "#1=B(@0);"])
def test_6_4_4_names_of_only_zeros(data: str) -> None:
    before = "REFERENCE;@0=<x.stp#v>;ENDSEC;" if "@0" in data else ""
    codes = {c for c, _ in _codes(step_text(data, before_data=before))}
    assert "instance-name" in codes


def test_6_4_4_one_integer_names_an_entity_or_a_value() -> None:
    reference = "REFERENCE;@1=<o.stp#v>;ENDSEC;"
    assert _codes(step_text("#1=A(@1);", before_data=reference)) == [
        (
            "instance-name",
            "#1 and @1: an entity and a value instance name use the same "
            "integer (6.4.4.3)",
        )
    ]
    assert _codes(step_text("#2=A(@1);", before_data=reference)) == []


# -- Table 3 ---------------------------------------------------------------------


def test_typed_parameters_wrap_one_parameter() -> None:
    def arity(param: str) -> list[tuple[str, str]]:
        return _codes(step_text(f"#1=A({param});"))

    assert arity("B(1)") == []
    assert arity("B((1,2))") == []  # one parameter, a LIST
    assert arity("B(C(1))") == []
    assert arity("B(1,2)") == [
        ("typed-parameter", "typed parameter B has 2 parameters, not one (Table 3)")
    ]
    assert arity("B()") == [
        ("typed-parameter", "typed parameter B has 0 parameters, not one (Table 3)")
    ]
    assert [c for c, _ in arity("(C(D(1,2)))")] == ["typed-parameter"]  # nested


def test_user_defined_keywords_in_complex_instances() -> None:
    # SIMPLE_RECORD = KEYWORD ..., and KEYWORD includes USER_DEFINED_KEYWORD.
    model = model_of("#1=(A(1)!B(2)C());#2=(!X()!Y(3));")
    assert model[1].keywords == ["A", "!B", "C"]
    assert model[2].keywords == ["!X", "!Y"]
    assert loads(dumps(model))[1].keywords == ["A", "!B", "C"]


# -- 9.1, 10.1: anchors and references ---------------------------------------------


def test_10_names_the_reference_section_defines_are_defined() -> None:
    reference = "REFERENCE;#10=<other.stp#shape>;@20=<other.stp#size>;ENDSEC;"
    assert _codes(step_text("#1=A(#10,@20);", before_data=reference)) == []
    # Without the REFERENCE section neither is defined.
    assert _codes(step_text("#1=A(#10,@20);")) == [
        ("dangling-ref", "references #10, which is not defined"),
        ("dangling-ref", "references @20, which is not defined"),
    ]


def test_10_1_a_reference_name_is_associated_once() -> None:
    twice = "REFERENCE;#10=<a.stp#x>;#10=<b.stp#y>;ENDSEC;"
    assert _codes(step_text("#1=A(#10);", before_data=twice)) == [
        ("reference", "#10 is associated twice in the REFERENCE section (10.1)")
    ]
    # #10 and @10 are different names (though they clash otherwise, 6.4.4.3).
    once = "REFERENCE;#10=<a.stp#x>;@11=<b.stp#y>;ENDSEC;"
    assert _codes(step_text("#1=A(#10,@11);", before_data=once)) == []


def test_10_1_a_reference_name_is_in_no_data_section() -> None:
    reference = "REFERENCE;#1=<a.stp#x>;ENDSEC;"
    assert _codes(step_text("#1=A(1);", before_data=reference)) == [
        (
            "reference",
            "#1 is defined in the REFERENCE section and in a data section (10.1)",
        )
    ]


def test_9_1_anchor_names_are_unique_and_anchored_names_defined() -> None:
    def anchors(section: str) -> list[tuple[str, str]]:
        return _codes(step_text("#10=A();", before_data=f"ANCHOR;{section}ENDSEC;"))

    assert anchors("<a>=#10;<b>=#10;<c>=$;<d>=(1,<p.jpg>) {k:#10};") == []
    assert anchors("<a>=1;<a>=2;") == [("anchor", "anchor <a> is defined twice (9.1)")]
    assert anchors("<a>=(#10,#99);") == [
        ("dangling-ref", "anchor <a> references #99, which is not defined")
    ]
    assert anchors("<a>=#10 {k:@5};") == [
        ("dangling-ref", "anchor <a> references @5, which is not defined")
    ]


# -- 11.1: data sections -------------------------------------------------------------


@pytest.mark.parametrize(
    ("sections", "schemas", "message"),
    [
        (
            "DATA;#1=A();ENDSEC;DATA('b',('S'));#2=A();ENDSEC;",
            "'S'",
            "data section 1 has no parameters: with more than one data section "
            "each names itself and its schema (11.1)",
        ),
        (
            "DATA;#1=A();ENDSEC;",
            "'S','T'",
            "the only data section names no schema, but FILE_SCHEMA lists more "
            "than one (11.1)",
        ),
        (
            "DATA(('S'));#1=A();ENDSEC;",
            "'S'",
            "data section 1: its parameters shall be a name STRING and a LIST of "
            "one schema name STRING (11.1)",
        ),
        (
            "DATA('a',('S','T'));#1=A();ENDSEC;",
            "'S','T'",
            "data section 1: its parameters shall be a name STRING and a LIST of "
            "one schema name STRING (11.1)",
        ),
        (
            "DATA('a',('S'));#1=A();ENDSEC;DATA('a',('S'));#2=A();ENDSEC;",
            "'S'",
            "data section name 'a' is used twice (11.1)",
        ),
        (
            "DATA('a',('T'));#1=A();ENDSEC;",
            "'S'",
            "data section 'a': schema 'T' is not in FILE_SCHEMA (11.1)",
        ),
    ],
)
def test_11_1_data_section_parameters(
    sections: str, schemas: str, message: str
) -> None:
    assert _codes(_file(sections, schemas=schemas)) == [("data-section", message)]


@pytest.mark.parametrize(
    ("sections", "schemas"),
    [
        ("DATA;#1=A();ENDSEC;", "'S'"),
        ("", "'S','T'"),  # no data section at all (NOTE 1)
        ("DATA('a',('S'));#1=A();ENDSEC;", "'S'"),
        (
            "DATA('a',('S'));#1=A();ENDSEC;DATA('b',('t { 1 2 3 }'));#2=A();ENDSEC;",
            "'S','T { 1 2 3 }'",
        ),
    ],
)
def test_11_1_legal_data_sections(sections: str, schemas: str) -> None:
    assert _codes(_file(sections, schemas=schemas)) == []


# -- the scanner: string literals in linear time ------------------------------------

#: The STRING token's alternatives, as a plain backtracking pattern: the
#: reference for where a string ends (the scanner's own is possessive, with
#: `_Strings` where its greedy parse cannot close the string).
_STRING_UNITS = [
    r"[^'\\]",
    r"''",
    r"\\X2\\[0-9A-Fa-f]*\\X0\\",
    r"\\X4\\[0-9A-Fa-f]*\\X0\\",
    r"\\X\\[0-9A-Fa-f]{2}",
    r"\\S\\.",
    r"\\P[A-Za-z]\\",
    r"\\[NF]\\",
    r"\\\\",
    r"\\",
]
_BACKTRACKING = re.compile("'(?:" + "|".join(_STRING_UNITS) + ")*'", re.DOTALL)


def _first_string(text: str) -> int | None:
    """The length of the first token if it is a STRING, None on an error."""
    try:
        tok = next(iter(tokenize(text)))
    except StepSyntaxError:
        return None
    assert tok.kind == "STRING" and tok.start == 0
    return len(tok.value)


#: What string bodies are made of: the directives' pieces and plain text.
_PIECES = ["'", "''", "\\", "\\\\", "\\S\\", "\\X2\\", "\\X0\\", "\\X\\", "\\P"]
_PIECES += ["S", "X", "2", "4", "0", "P", "N", "F", "A7", "a", " ", ","]


@settings(max_examples=400, deadline=None)
@given(
    st.lists(
        st.sampled_from(_PIECES),
        max_size=12,
    )
)
def test_strings_end_where_the_pattern_says(parts: list[str]) -> None:
    text = "'" + "".join(parts)
    m = _BACKTRACKING.match(text)
    assert _first_string(text) == (m.end() if m else None)


@pytest.mark.parametrize(
    ("text", "length"),
    [
        # \\ is an escaped backslash, so the S\ after it starts no directive
        ("'\\\\S\\'' ", 6),
        ("'\\\\S\\','x'", 6),
        # \S\' is the shifted quote when nothing else closes the string ...
        ("'a\\S\\''", 7),
        # ... and an escaped quote '' gives way to a closing one at the end
        ("'ab''", 4),
        ("'see \\X\\A7 4.1'", 15),
    ],
)
def test_string_ends(text: str, length: int) -> None:
    assert _first_string(text) == length


@pytest.mark.parametrize(
    "text",
    [
        # Backtracking into the pattern was exponential on these: 44
        # repetitions took over a minute before 2.12.0.
        "'" + "\\S\\" * 5000,
        "'" + "\\S\\" * 5000 + "'",
        "'" * 100_001,
        "#1=A(" + "'a''," * 20_000,
        "/* c */" * 20_000 + "?",
    ],
)
def test_hostile_strings_scan_in_linear_time(text: str) -> None:
    start = time.perf_counter()
    with contextlib.suppress(StepSyntaxError):
        list(tokenize(text))
    assert time.perf_counter() - start < 2.0


def test_signatures_scan_in_linear_time() -> None:
    """Each SIGNATURE without an ENDSEC once rescanned the rest: quadratic."""
    text = step_text("#1=A(1);") + "SIGNATURE " * 400_000
    start = time.perf_counter()
    assert loads(text).exchange.signatures == []
    assert time.perf_counter() - start < 2.0


def test_signatures_end_at_the_first_endsec() -> None:
    tail = "SIGNATURE abc ENDSEC; SIGNATURE ENDSEC ; xSIGNATURE d ENDSEC;SIGNATURE e"
    found = loads(step_text("#1=A(1);") + tail).exchange.signatures
    assert [s.content for s in found] == ["abc", "", "d"]


@pytest.mark.parametrize(
    ("data", "before"),
    [
        ("#1=A(" + "(" * 101 + ")" * 101 + ");", ""),
        ("#1=A(" + "B(" * 101 + "1" + ")" * 101 + ");", ""),
        ("#1=A(1);", "ANCHOR;<a>=" + "(" * 101 + ")" * 101 + ";ENDSEC;"),
    ],
    ids=["lists", "typed", "anchor"],
)
def test_deep_nesting_is_a_syntax_error(data: str, before: str) -> None:
    """Not a RecursionError: Python's limit was reached at 330 levels."""
    with pytest.raises(StepSyntaxError, match="nested more than 100 deep"):
        loads(step_text(data, before_data=before))
    with pytest.raises(StepSyntaxError):  # far deeper fails the same way
        loads(step_text("#1=A(" + "(" * 100_000 + ");"))


def test_nesting_up_to_the_limit_is_read() -> None:
    model = model_of("#1=A(" + "(" * 100 + ")" * 100 + ");")
    value = model[1][0]  # Any: the accessor, as in an application
    for _ in range(99):
        (value,) = value
    assert value == []


@pytest.mark.parametrize(
    ("data", "before"),
    [
        ("#1=A(" + "9" * 5000 + ");", ""),
        ("#" + "9" * 5000 + "=A(1);", ""),
        ("#1=A(#" + "9" * 5000 + ");", ""),
        ("#1=A(@" + "9" * 5000 + ");", ""),
        ("#1=A(1);", "REFERENCE;#" + "9" * 5000 + "=<x.stp#1>;ENDSEC;"),
    ],
    ids=["integer", "instance", "reference", "value", "reference-section"],
)
def test_integers_python_cannot_convert_are_syntax_errors(
    data: str, before: str
) -> None:
    """Not a ValueError (decimal conversion stops at 4300 digits)."""
    with pytest.raises(StepSyntaxError, match="5000 digits is too long"):
        loads(step_text(data, before_data=before))


def test_separators_at_the_end_end_the_tokens() -> None:
    assert [t.value for t in tokenize("#1 /* c */ \\N\\\n")] == ["#1"]


def test_a_failing_token_does_not_let_a_comment_swallow_text() -> None:
    with pytest.raises(StepSyntaxError) as caught:
        list(tokenize("#1=A(1); /* c1 */ ? /* c2 */ #2=B();"))
    assert caught.value.pos == 18


# -- the reader's leniencies, pinned -----------------------------------------------


def test_small_letters_are_read() -> None:
    model = model_of('#1=point(.milli.,1.5e3,"0a");')
    assert model[1].keyword == "point"
    assert model[1].parameters == [step21.Enumeration("milli"), 1500.0, Binary(10, 4)]


def test_malformed_directives_are_kept_as_written() -> None:
    assert decode_string("a\\b") == "a\\b"
    assert decode_string("\\X2\\03C\\X0\\") == "\\X2\\03C\\X0\\"


def test_print_directives_contribute_nothing_when_asked() -> None:
    text = step_text("#1=A('one\\N\\two\\F\\');")
    assert loads(text)[1].parameters == ["one\ntwo\f"]
    assert loads(text, print_directives=False)[1].parameters == ["onetwo"]
    # As token separators they are nothing (13).
    assert model_of("#1=A(1,\\N\\2);")[1].parameters == [1, 2]


def test_value_instance_names_resolve_nowhere_but_references() -> None:
    reference = "REFERENCE;@7=<lib.stp#pi>;ENDSEC;"
    model = loads(step_text("#1=A(@7);", before_data=reference))
    assert model[1].parameters == [ValueRef(7)]
    assert model.exchange.references[0].is_value
