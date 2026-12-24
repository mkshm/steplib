"""Property-based round-trip tests (Hypothesis)."""

from __future__ import annotations

import math

from hypothesis import given
from hypothesis import strategies as st

from step21 import Binary, dumps, loads
from step21.serializer import format_binary, format_real, format_value
from step21.strings import decode_string, encode_string

from support import model_of, one_instance

finite_floats = st.floats(allow_nan=False, allow_infinity=False)


@given(st.text())
def test_string_codec_roundtrip(s: str) -> None:
    encoded = encode_string(s)
    assert all(0x20 <= ord(c) <= 0x7E for c in encoded)  # pure printable ASCII
    assert decode_string(encoded) == s


@given(st.text())
def test_string_survives_parse_and_serialise(s: str) -> None:
    inst = one_instance(format_value(s))
    assert inst[0] == s
    assert loads(dumps(model_of(f"#1=T({format_value(s)});")))[1][0] == s


@given(finite_floats)
def test_real_roundtrip(x: float) -> None:
    text = format_real(x)
    assert "." in text
    parsed = one_instance(text)[0]
    assert isinstance(parsed, float)
    assert parsed == x
    assert math.copysign(1.0, parsed) == math.copysign(1.0, x)


@given(st.integers(min_value=-(2**63), max_value=2**63))
def test_integer_roundtrip(n: int) -> None:
    assert one_instance(format_value(n))[0] == n


@st.composite
def binaries(draw: st.DrawFn) -> Binary:
    nbits = draw(st.integers(min_value=0, max_value=256))
    value = draw(st.integers(min_value=0, max_value=max(0, 2**nbits - 1)))
    return Binary(value, nbits)


@given(binaries())
def test_binary_roundtrip(b: Binary) -> None:
    parsed = one_instance(format_binary(b))[0]
    assert parsed == b
