"""Recursive-descent parser for the ISO 10303-21:2016 exchange structure.

The parser follows Table 3 (clause 5.5) of the standard directly: every
production below names the grammar rule it implements. It produces the object
model in `step21.model`.
"""

from __future__ import annotations

import re

from .exceptions import StepSyntaxError
from .model import (
    DERIVED,
    OMITTED,
    Anchor,
    AnchorItem,
    Binary,
    ConstantRef,
    DataSection,
    Duplicates,
    EntityInstance,
    EntityRef,
    Enumeration,
    ExchangeStructure,
    HeaderSection,
    Parameter,
    Reference,
    Resource,
    Signature,
    SimpleRecord,
    TypedParameter,
    ValueRef,
    _merge_hint,
    same_instance,
)
from .strings import decode_string
from .tokenizer import Token, TokenStream, strip_controls

__all__ = ["Parser", "parse"]

# Trailing signature sections, scanned from the raw text after the end marker:
# each start, then its end searched once (one lazy pattern for both rescans the
# rest of the text from every start that has no end: quadratic).
_SIGNATURE = re.compile(r"SIGNATURE\b")
_ENDSEC = re.compile(r"\bENDSEC\s*;")

#: How deeply lists and typed parameters may nest. Real files nest a few
#: levels; the limit keeps a hostile file from exhausting Python's recursion
#: (here and in everything that walks the values) and fails it cleanly.
MAX_NESTING = 100


class Parser:
    """Parses one exchange structure from source text."""

    def __init__(
        self,
        text: str,
        *,
        print_directives: bool = True,
        duplicates: Duplicates = "error",
    ) -> None:
        """Prepare to parse `text`.

        Args:
            text: The complete exchange-structure source.
            print_directives: Passed through to `decode_string` for every
                string literal.
            duplicates: An id defined twice in one DATA section: see
                `Duplicates` (repeats across sections are `StepModel`'s).
        """
        self._text = text
        self._ts = TokenStream(text)
        self._print_directives = print_directives
        self._duplicates = duplicates
        self._dropped: list[int] = []
        self._depth = 0

    # -- helpers ---------------------------------------------------------
    def _err(self, message: str, tok: Token | None) -> StepSyntaxError:
        pos = len(self._text) if tok is None else self._ts.source(tok.start)
        return StepSyntaxError(message, pos=pos, text=self._text)

    def _peek_kind(self) -> str | None:
        tok = self._ts.peek()
        return None if tok is None else tok.kind

    def _at_keyword(self, word: str) -> bool:
        tok = self._ts.peek()
        return tok is not None and tok.kind == "KEYWORD" and tok.value.upper() == word

    # -- entry point -----------------------------------------------------
    def parse(self) -> ExchangeStructure:
        """Parse the whole exchange structure.

        Returns:
            The parsed structure, with its sections unmerged.

        Raises:
            StepSyntaxError: The text violates the Part 21 grammar.
            StepDecodeError: A string literal holds an invalid control
                directive.
        """
        ts = self._ts
        ts.expect("BEGIN")
        ts.expect("SEMI")

        exchange = ExchangeStructure()
        exchange.header = self._header_section()

        if self._at_keyword("ANCHOR"):
            exchange.anchors = self._anchor_section()
        if self._at_keyword("REFERENCE"):
            exchange.references = self._reference_section()

        while self._at_keyword("DATA"):
            exchange.data_sections.append(self._data_section())
        exchange.duplicates = self._dropped

        ts.expect("END")
        ts.expect("SEMI")

        exchange.signatures = self._signatures(ts.last_end)
        return exchange

    # -- HEADER_SECTION --------------------------------------------------
    def _header_section(self) -> HeaderSection:
        ts = self._ts
        ts.expect_keyword("HEADER")
        ts.expect("SEMI")
        header = HeaderSection()
        while not self._at_keyword("ENDSEC"):
            tok = ts.peek()
            if tok is None:
                raise self._err("unterminated HEADER section", tok)
            header.records.append(self._header_entity())
        ts.expect_keyword("ENDSEC")
        ts.expect("SEMI")
        return header

    def _header_entity(self) -> SimpleRecord:
        # HEADER_ENTITY = KEYWORD "(" [ PARAMETER_LIST ] ")" ";" .
        rec = self._simple_record()
        self._ts.expect("SEMI")
        return rec

    # -- ANCHOR_SECTION --------------------------------------------------
    def _anchor_section(self) -> list[Anchor]:
        ts = self._ts
        ts.expect_keyword("ANCHOR")
        ts.expect("SEMI")
        anchors: list[Anchor] = []
        while True:
            tok = ts.peek()
            if tok is None:
                raise self._err("unterminated ANCHOR section", tok)
            if tok.kind == "KEYWORD" and tok.value.upper() == "ENDSEC":
                break
            anchors.append(self._anchor())
        ts.expect_keyword("ENDSEC")
        ts.expect("SEMI")
        return anchors

    def _anchor(self) -> Anchor:
        # ANCHOR = ANCHOR_NAME "=" ANCHOR_ITEM { ANCHOR_TAG } ";" .
        ts = self._ts
        name_tok = ts.expect("RESOURCE")
        ts.expect("EQ")
        item = self._anchor_item()
        tags: dict[str, AnchorItem] = {}
        while self._peek_kind() == "LBRACE":
            ts.next()
            tag_name = ts.expect("KEYWORD").value
            ts.expect("COLON")
            tags[tag_name] = self._anchor_item()
            ts.expect("RBRACE")
        ts.expect("SEMI")
        return Anchor(name=name_tok.value[1:-1], item=item, tags=tags)

    def _anchor_item(self) -> AnchorItem:
        # ANCHOR_ITEM = "$" | INTEGER | REAL | STRING | ENUMERATION | BINARY
        #             | RHS_OCCURRENCE_NAME | RESOURCE | ANCHOR_ITEM_LIST .
        ts = self._ts
        tok = ts.peek()
        if tok is None:
            raise self._err("expected anchor item", tok)
        if tok.kind == "RESOURCE":
            ts.next()
            return Resource(tok.value[1:-1])
        if tok.kind == "LPAREN":
            if self._depth >= MAX_NESTING:
                raise self._err(
                    f"anchor items nested more than {MAX_NESTING} deep", tok
                )
            self._depth += 1
            try:
                return self._anchor_item_list()
            finally:
                self._depth -= 1
        return self._value()  # reuses the scalar/ref grammar

    def _anchor_item_list(self) -> list[AnchorItem]:
        ts = self._ts
        ts.expect("LPAREN")
        items: list[AnchorItem] = []
        if self._peek_kind() not in (None, "RPAREN"):
            items.append(self._anchor_item())
            while self._peek_kind() == "COMMA":
                ts.next()
                items.append(self._anchor_item())
        ts.expect("RPAREN")
        return items

    # -- REFERENCE_SECTION ----------------------------------------------
    def _reference_section(self) -> list[Reference]:
        ts = self._ts
        ts.expect_keyword("REFERENCE")
        ts.expect("SEMI")
        refs: list[Reference] = []
        while True:
            tok = ts.peek()
            if tok is None:
                raise self._err("unterminated REFERENCE section", tok)
            if tok.kind == "KEYWORD" and tok.value.upper() == "ENDSEC":
                break
            # REFERENCE = LHS_OCCURRENCE_NAME "=" RESOURCE ";" .
            if tok.kind not in ("ENTITY", "VALUE"):
                raise self._err(
                    f"expected #name or @name in REFERENCE section, found "
                    f"{tok.value!r}",
                    tok,
                )
            ts.next()
            self._int(tok.value[1:], tok)  # a name its users can convert
            ts.expect("EQ")
            resource = ts.expect("RESOURCE")
            ts.expect("SEMI")
            refs.append(
                Reference(
                    name=tok.value,
                    resource=resource.value[1:-1],
                    is_value=tok.kind == "VALUE",
                )
            )
        ts.expect_keyword("ENDSEC")
        ts.expect("SEMI")
        return refs

    # -- DATA_SECTION ----------------------------------------------------
    def _data_section(self) -> DataSection:
        ts = self._ts
        ts.expect_keyword("DATA")
        section = DataSection()
        if self._peek_kind() == "LPAREN":
            section.parameters = self._list()
        ts.expect("SEMI")
        instances = section.instances
        while True:
            tok = ts.peek()
            if tok is None:
                raise self._err("unterminated DATA section", tok)
            if tok.kind == "KEYWORD" and tok.value.upper() == "ENDSEC":
                break
            if tok.kind != "ENTITY":
                raise self._err(
                    f"expected #name entity instance, found {tok.value!r}", tok
                )
            inst = self._entity_instance()
            if inst.id in instances:
                first = instances[inst.id]
                if self._duplicates == "merge" and same_instance(first, inst):
                    self._dropped.append(inst.id)  # the first one stays
                    continue
                raise self._err(
                    f"duplicate entity id #{inst.id}" + _merge_hint(self._duplicates),
                    tok,
                )
            instances[inst.id] = inst
        ts.expect_keyword("ENDSEC")
        ts.expect("SEMI")
        return section

    def _entity_instance(self) -> EntityInstance:
        # ENTITY_INSTANCE_NAME "=" ( SIMPLE_RECORD | SUBSUPER_RECORD ) ";" .
        ts = self._ts
        name_tok = ts.expect("ENTITY")
        ident = self._int(name_tok.value[1:], name_tok)
        ts.expect("EQ")
        if self._peek_kind() == "LPAREN":
            records = self._subsuper_record()
        else:
            records = [self._simple_record()]
        ts.expect("SEMI")
        return EntityInstance(id=ident, records=records)

    def _subsuper_record(self) -> list[SimpleRecord]:
        # SUBSUPER_RECORD = "(" SIMPLE_RECORD { SIMPLE_RECORD } ")" .
        ts = self._ts
        ts.expect("LPAREN")
        records = [self._simple_record()]
        while self._peek_kind() in ("KEYWORD", "USER_KEYWORD"):
            records.append(self._simple_record())
        ts.expect("RPAREN")
        return records

    def _simple_record(self) -> SimpleRecord:
        # SIMPLE_RECORD = KEYWORD "(" [ PARAMETER_LIST ] ")" .
        ts = self._ts
        kw = ts.next()
        if kw is None or kw.kind not in ("KEYWORD", "USER_KEYWORD"):
            raise self._err(
                f"expected a keyword, found "
                f"{'end of input' if kw is None else repr(kw.value)}",
                kw,
            )
        ts.expect("LPAREN")
        params = self._parameter_list_until_rparen()
        return SimpleRecord(keyword=kw.value, parameters=params)

    # -- parameters ------------------------------------------------------
    def _parameter_list_until_rparen(self) -> list[Parameter]:
        """Parse `[ PARAMETER { "," PARAMETER } ] ")"`, consuming the `)`."""
        ts = self._ts
        params: list[Parameter] = []
        if self._peek_kind() == "RPAREN":
            ts.next()
            return params
        params.append(self._parameter())
        while True:
            tok = ts.next()
            if tok is None:
                raise self._err("unterminated parameter list", tok)
            if tok.kind == "RPAREN":
                return params
            if tok.kind != "COMMA":
                raise self._err(
                    f"expected ',' or ')' in parameter list, found {tok.value!r}", tok
                )
            params.append(self._parameter())

    def _list(self) -> list[Parameter]:
        # LIST = "(" [ PARAMETER { "," PARAMETER } ] ")" .
        self._ts.expect("LPAREN")
        return self._parameter_list_until_rparen()

    def _parameter(self) -> Parameter:
        # PARAMETER = TYPED_PARAMETER | UNTYPED_PARAMETER | OMITTED_PARAMETER .
        ts = self._ts
        tok = ts.peek()
        if tok is None:
            raise self._err("expected a parameter", tok)
        kind = tok.kind
        if kind not in ("LPAREN", "KEYWORD", "USER_KEYWORD"):
            return self._value()
        if self._depth >= MAX_NESTING:
            raise self._err(f"parameters nested more than {MAX_NESTING} deep", tok)
        self._depth += 1
        try:
            if kind == "LPAREN":
                return self._list()
            # TYPED_PARAMETER = KEYWORD "(" PARAMETER ")" .
            ts.next()
            ts.expect("LPAREN")
            inner = self._parameter_list_until_rparen()
            return TypedParameter(keyword=tok.value, parameters=inner)
        finally:
            self._depth -= 1

    def _int(self, digits: str, tok: Token) -> int:
        """`digits` as an integer, or a syntax error if Python cannot convert it.

        Decimal conversion is limited (`sys.get_int_max_str_digits`, 4300
        digits by default) because it is quadratic.
        """
        try:
            return int(digits)
        except ValueError:
            raise self._err(
                f"integer of {len(digits)} digits is too long", tok
            ) from None

    def _value(self) -> Parameter:
        """Parse a scalar, reference or sentinel (UNTYPED_PARAMETER minus LIST)."""
        tok = self._ts.next()
        if tok is None:  # pragma: no cover - both callers peek for EOF first
            raise self._err("expected a value but reached end of input", tok)
        kind = tok.kind
        if kind == "INT":
            return self._int(tok.value, tok)
        if kind == "REAL":
            return float(tok.value)
        if kind == "STRING":
            # Line breaks and other control characters in a string literal
            # are not part of it (5.2, 5.6).
            return decode_string(
                strip_controls(tok.value[1:-1]),
                print_directives=self._print_directives,
            )
        if kind == "ENUM":
            return Enumeration(tok.value[1:-1])
        if kind == "ENTITY":
            return EntityRef(self._int(tok.value[1:], tok))
        if kind == "VALUE":
            return ValueRef(self._int(tok.value[1:], tok))
        if kind == "CONST_ENTITY":
            return ConstantRef(tok.value[1:], value_instance=False)
        if kind == "CONST_VALUE":
            return ConstantRef(tok.value[1:], value_instance=True)
        if kind == "DOLLAR":
            return OMITTED
        if kind == "STAR":
            return DERIVED
        if kind == "BINARY":
            return self._binary(tok.value)
        raise self._err(
            f"unexpected token {tok.value!r} where a value was expected", tok
        )

    @staticmethod
    def _binary(literal: str) -> Binary:
        body = literal[1:-1]  # strip the surrounding quotation marks
        unused = int(body[0])  # 0-3 unused (high) bits of the first digit
        hexpart = body[1:]
        raw = int(hexpart, 16) if hexpart else 0
        nbits = max(0, len(hexpart) * 4 - unused)
        # The unused bits are the leading (most-significant) bits; mask them off
        # rather than shifting, so the retained bit string is the low nbits.
        value = raw & ((1 << nbits) - 1) if nbits else 0
        return Binary(value=value, nbits=nbits)

    # -- signatures ------------------------------------------------------
    def _signatures(self, end_offset: int) -> list[Signature]:
        text, found, pos = self._text, [], end_offset
        while (start := _SIGNATURE.search(text, pos)) is not None:
            end = _ENDSEC.search(text, start.end())
            if end is None:  # nor for any later start
                break
            content = text[start.end() : end.start()].strip()
            found.append(Signature(scheme="", content=content))
            pos = end.end()
        return found


def parse(
    text: str, *, print_directives: bool = True, duplicates: Duplicates = "error"
) -> ExchangeStructure:
    r"""Parse `text` into an `ExchangeStructure`.

    Args:
        text: The complete exchange-structure source.
        print_directives: Whether `\N\`/`\F\` in strings become newline and
            formfeed (see `decode_string`).
        duplicates: An id defined twice in one DATA section: `"error"`
            raises; `"merge"` drops a repeat identical to the first definition
            (recorded in `ExchangeStructure.duplicates`) and raises on one
            that differs.

    Returns:
        The parsed structure, with its sections unmerged.
    """
    return Parser(
        text, print_directives=print_directives, duplicates=duplicates
    ).parse()
