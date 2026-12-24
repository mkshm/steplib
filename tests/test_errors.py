"""Malformed input: tokenizer, parser and string-directive error paths."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import step21
from step21 import StepDecodeError, StepReferenceError, StepSyntaxError
from step21.strings import decode_string
from step21.tokenizer import TokenStream

from support import model_of, step_text

HEADER = (
    "ISO-10303-21;HEADER;FILE_DESCRIPTION((''),'2;1');"
    "FILE_NAME('x','t',(''),(''),'','','');FILE_SCHEMA(('AP242'));ENDSEC;"
)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("ISO-10303-21;DATA;", "expected keyword 'HEADER'"),
        ("ISO-10303-21;HEADER;", "unterminated HEADER section"),
        (HEADER + "ANCHOR;", "unterminated ANCHOR section"),
        (HEADER + "ANCHOR;<a>=", "expected anchor item"),
        (HEADER + "REFERENCE;", "unterminated REFERENCE section"),
        (HEADER + "REFERENCE;FOO=<x>;", "expected #name or @name"),
        (HEADER + "DATA;", "unterminated DATA section"),
        (HEADER + "DATA;FOO;", "expected #name entity instance"),
        (HEADER + "DATA;#1=T();#1=T();", "duplicate entity id #1"),
        (HEADER + "DATA;#1=5;", "expected a keyword, found '5'"),
        (HEADER + "DATA;#1=", "expected a keyword, found end of input"),
        (HEADER + "DATA;#1=T(1 2);", "expected ',' or ')'"),
        (HEADER + "DATA;#1=T(1", "unterminated parameter list"),
        (HEADER + "DATA;#1=T(", "expected a parameter"),
        (HEADER + "DATA;#1=T(=);", "where a value was expected"),
        (HEADER + "DATA;#1=T(~);", "unexpected character '~'"),
        (HEADER + "DATA;#1=T();ENDSEC;", "expected END but reached end of input"),
    ],
)
def test_syntax_errors(text: str, message: str) -> None:
    with pytest.raises(StepSyntaxError, match=re.escape(message)) as info:
        step21.loads(text)
    assert info.value.line == 1
    assert info.value.column is not None


def test_syntax_error_line_and_column() -> None:
    with pytest.raises(StepSyntaxError) as info:
        step21.loads(HEADER + "\nDATA;\n  #1=T(~);")
    assert (info.value.line, info.value.column) == (3, 8)
    assert "(line 3, column 8)" in str(info.value)


def test_syntax_error_without_position() -> None:
    err = StepSyntaxError("plain")
    assert (err.pos, err.line, err.column) == (None, None, None)
    assert str(err) == "plain"


def test_duplicate_id_across_data_sections() -> None:
    text = HEADER + "DATA;#1=T();ENDSEC;DATA;#1=U();ENDSEC;END-ISO-10303-21;"
    step21.loads(text, raw=True)  # each section on its own is fine
    with pytest.raises(StepReferenceError, match="defined more than once"):
        step21.loads(text)


def _sections(*sections: str) -> str:
    return (
        HEADER
        + "".join(f"DATA;{records}ENDSEC;" for records in sections)
        + "END-ISO-10303-21;"
    )


def test_identical_duplicates_can_be_merged() -> None:
    """ISO 10303-21 clause 11 forbids them; identical copies are harmless."""
    text = _sections("#1=T(1,2.5,'a');#2=U(#1);#1=T(1,2.5,'a');#1=T(1,2.5,'a');")
    with pytest.raises(StepSyntaxError, match="duplicates='merge'"):
        step21.loads(text)
    m = step21.loads(text, duplicates="merge")
    assert m.duplicates == [1, 1] and m.exchange.duplicates == [1, 1]
    assert sorted(m.instances) == [1, 2] and m[2].deref(m[2][0]) is m[1]
    assert step21.loads(step21.dumps(m)).instances.keys() == {1, 2}  # conforms
    raw = step21.loads(text, raw=True, duplicates="merge")
    assert raw.duplicates == [1, 1] and len(raw.data_sections[0].instances) == 2


@pytest.mark.parametrize(
    ("first", "second", "same"),
    [
        ("T(1.0)", "T(1.)", True),  # one REAL, two spellings
        ("T(1.E2)", "T(100.)", True),
        ("T('\\X2\\00E9\\X0\\')", "T('\\X\\E9')", True),  # both 'é'
        ("T(TYPED(1),(1,2),$,*,.E.,#3)", "T(TYPED(1),(1,2),$,*,.E.,#3)", True),
        ("(A(1)B('x'))", "(A(1)B('x'))", True),  # complex instances
        ("T(1)", "T(1.)", False),  # INTEGER and REAL
        ("T(.T.)", "T(1)", False),
        ("T(TYPED(1))", "T(OTHER(1))", False),
        ("T((1,2))", "T((1,2,3))", False),
        ("T(1)", "U(1)", False),
        ("(A(1)B('x'))", "(A(1))", False),
        ("T(#3)", "T(@3)", False),
    ],
)
def test_which_duplicates_are_identical(first: str, second: str, same: bool) -> None:
    text = _sections(f"#1={first};#3=P();#1={second};")
    if same:
        m = step21.loads(text, duplicates="merge")
        assert m.duplicates == [1]
        assert step21.same_instance(m[1], step21.loads(_sections(f"#1={second};"))[1])
    else:
        with pytest.raises(
            StepSyntaxError, match="duplicate entity id #1, differently"
        ):
            step21.loads(text, duplicates="merge")


def test_duplicates_across_data_sections_can_be_merged() -> None:
    same = _sections("#1=T(1);#2=U(#1);", "#1=T(1);#3=V(#1);")
    m = step21.loads(same, duplicates="merge")
    assert m.duplicates == [1] and sorted(m.instances) == [1, 2, 3]
    assert m[3].deref(m[3][0]) is m[1]
    # Dropped from its section too, so the structure stays well formed.
    assert list(m.exchange.data_sections[1].instances) == [3]
    assert step21.loads(step21.dumps(m)).instances.keys() == {1, 2, 3}
    with pytest.raises(StepReferenceError, match="duplicates='merge'"):
        step21.loads(same)
    differ = _sections("#1=T(1);", "#1=T(2);")
    with pytest.raises(StepReferenceError, match="more than once, differently"):
        step21.loads(differ, duplicates="merge")


def test_loading_a_file_with_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "dup.stp"
    path.write_text(_sections("#1=T(1);#1=T(1);"))
    assert step21.load(path, duplicates="merge").duplicates == [1]
    assert step21.loads(_sections("#1=T(1);")).duplicates == []


def test_user_defined_keyword() -> None:
    m = model_of("#1=!MY_ENTITY(1,!MY_TYPE(2));")
    assert m[1].keyword == "!MY_ENTITY"


def test_anchor_item_list() -> None:
    ex = step21.loads(
        step_text("#3=T();", before_data="ANCHOR;<a>=(1,(#3,<u>),());ENDSEC;"),
        raw=True,
    )
    assert ex.anchors[0].item == [1, [step21.EntityRef(3), step21.Resource("u")], []]


def test_token_stream_api() -> None:
    ts = TokenStream("FOO ;")
    assert ts.text == "FOO ;"
    with pytest.raises(StepSyntaxError, match="expected keyword 'BAR'"):
        ts.expect_keyword("BAR")
    assert ts.expect("SEMI").value == ";"
    assert ts.peek() is None
    with pytest.raises(StepSyntaxError, match=r"expected keyword 'BAZ'.*end of input"):
        ts.expect_keyword("BAZ")


# --------------------------------------------------------------------------
# String control directives
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (r"\PZ\x", "unknown code page directive"),
        (r"\X4\00110000\X0\ ", "out of range"),
        (r"\PF\\S\!", "invalid \\\\S\\\\ directive"),  # 0xA1 undefined in 8859-6
    ],
)
def test_decode_errors(raw: str, message: str) -> None:
    with pytest.raises(StepDecodeError, match=message):
        decode_string(raw)


def test_decode_code_page_switch_and_stray_backslash() -> None:
    assert decode_string(r"\PB\\S\!") == "Ą"  # ISO-8859-2 0xA1
    assert decode_string("a\\b") == "a\\b"  # a lone backslash is kept
    assert decode_string(r"x\F\y") == "x\fy"
    assert decode_string(r"x\F\y", print_directives=False) == "xy"
