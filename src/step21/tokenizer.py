r"""Lexical scanner for the ISO 10303-21 clear-text encoding.

The scanner turns the exchange structure into a stream of tokens following the
WSN token table of ISO 10303-21:2016 (clause 5.4). Comments `/* … */`, spaces
and the `\N\`/`\F\` print directives act as token separators and are
discarded. String and binary literals are returned undecoded, so the parser
decides how to interpret them.

Control characters (U+0000 to U+001F and U+007F: line feed, carriage return,
tab, form feed, ...) are outside the basic alphabet and are *ignored*
wherever they appear, even within a token (5.2, 5.6 NOTE): `#12` broken over
two lines is `#12`. Most files only break lines between tokens, where
ignoring a line break and treating it as a separator are the same, so the
scanner first looks for a control character between two characters that
could be one token (`_SPLIT`). If there is none it scans the text as it is,
control characters separating tokens (those left inside a string literal are
removed when the parser decodes it, `strip_controls`); otherwise it scans a
copy without them and maps offsets back to the text (`_Cleaned`). Either way
every offset a token or an error reports is in the text given.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from typing import NamedTuple, cast

from .exceptions import StepSyntaxError

__all__ = ["Token", "TokenStream", "strip_controls", "tokenize"]


class Token(NamedTuple):
    """One lexical token.

    Attributes:
        kind: The token class, e.g. `"KEYWORD"`, `"STRING"`, `"ENTITY"`.
        value: The source text of the token (without control characters
            when one split it; a string literal may still hold some).
        start: 0-based offset of the token in the source text.
    """

    kind: str
    value: str
    start: int


# The master pattern.  Order matters: longer / more specific alternatives come
# first so that, for example, a REAL is never split into INTEGER "." INTEGER
# and the two multi-character section markers win over a bare keyword.
_MASTER = re.compile(
    r"""
      (?P<COMMENT>   /\*.*?\*/ )
    | (?P<WS>        [ \x00-\x1f\x7f]+ )         # space, ignored controls
    | (?P<PRINT>     \\[NF]\\ )                 # \N\ \F\ print directives
    | (?P<BEGIN>     ISO-10303-21 )
    | (?P<END>       END-ISO-10303-21 )
    | (?P<REAL>      [+-]?\d+\.\d*(?:[Ee][+-]?\d+)? )
    | (?P<INT>       [+-]?\d+ )
    | (?P<STRING>    '
                       (?: [^'\\]
                         | ''                                   # escaped quote
                         | \\X2\\[0-9A-Fa-f]*\\X0\\             # \X2\ … \X0\
                         | \\X4\\[0-9A-Fa-f]*\\X0\\             # \X4\ … \X0\
                         | \\X\\[0-9A-Fa-f]{2}                  # \X\HH
                         | \\S\\.                                # \S\x  (x may be ')
                         | \\P[A-Za-z]\\                        # \Pc\
                         | \\[NF]\\                              # \N\ \F\
                         | \\\\                                  # \\
                         | \\                                    # stray backslash
                       )* ' )
    | (?P<BINARY>    " [0-3][0-9A-Fa-f]* " )
    | (?P<ENUM>      \. [A-Za-z_][A-Za-z0-9_]* \. )
    | (?P<RESOURCE>  < [^>]* > )                # RESOURCE / ANCHOR_NAME
    | (?P<ENTITY>    \#\d+ )
    | (?P<CONST_ENTITY> \#[A-Za-z_][A-Za-z0-9_]* )
    | (?P<VALUE>     @\d+ )
    | (?P<CONST_VALUE>  @[A-Za-z_][A-Za-z0-9_]* )
    | (?P<USER_KEYWORD> ![A-Za-z_][A-Za-z0-9_]* )
    | (?P<KEYWORD>   [A-Za-z_][A-Za-z0-9_]* )
    | (?P<LPAREN>    \( )
    | (?P<RPAREN>    \) )
    | (?P<SEMI>      ; )
    | (?P<COMMA>     , )
    | (?P<EQ>        = )
    | (?P<DOLLAR>    \$ )
    | (?P<STAR>      \* )
    | (?P<LBRACE>    \{ )                       # anchor tag delimiters
    | (?P<RBRACE>    \} )
    | (?P<COLON>     : )
    """,
    re.DOTALL | re.VERBOSE,
)

_SKIP = frozenset({"COMMENT", "WS", "PRINT"})

#: A run of control characters: outside the basic alphabet, so ignored (5.2).
_CONTROLS = re.compile(r"[\x00-\x1f\x7f]+")
#: A run of them between two characters that could belong to one token (no
#: space, separator punctuation or apostrophe either side): scanning the
#: text as it is would split that token.
_SPLIT = re.compile(r"[^\x00-\x20\x7f;,()='][\x00-\x1f\x7f]+[^\x00-\x20\x7f;,()=']")
#: A byte order mark: not part of the exchange structure, tolerated first.
_BOM = "\ufeff"


def strip_controls(text: str) -> str:
    """`text` without control characters (U+0000-U+001F, U+007F).

    Args:
        text: Any text, e.g. the body of a string literal.

    Returns:
        The text as the exchange structure means it (5.2).
    """
    return _CONTROLS.sub("", text) if _CONTROLS.search(text) else text


class _Cleaned:
    """A text without its control characters, and offsets back into it."""

    __slots__ = ("_removed", "_starts", "text")

    def __init__(self, text: str) -> None:
        self.text = _CONTROLS.sub("", text)
        # Per run: where it was in the cleaned text, and the characters
        # removed up to and including it.
        self._starts: list[int] = []
        self._removed: list[int] = []
        total = 0
        for m in _CONTROLS.finditer(text):
            self._starts.append(m.start() - total)
            total += m.end() - m.start()
            self._removed.append(total)

    def start(self, pos: int) -> int:
        """The source offset of the character at cleaned offset `pos`."""
        i = bisect_right(self._starts, pos)
        return pos + (self._removed[i - 1] if i else 0)

    def end(self, pos: int) -> int:
        """The source offset just past the character before cleaned `pos`."""
        i = bisect_left(self._starts, pos)
        return pos + (self._removed[i - 1] if i else 0)


def _scan(text: str, start: int = 0) -> Iterator[Token]:
    """The tokens of `text` from `start`, offsets in `text`."""
    pos = start
    n = len(text)
    scan = _MASTER.match
    while pos < n:
        m = scan(text, pos)
        if m is None:
            raise StepSyntaxError(
                f"unexpected character {text[pos]!r}", pos=pos, text=text
            )
        pos = m.end()
        # Every alternative in _MASTER is a named group, so a match always has one.
        kind = cast(str, m.lastgroup)
        if kind in _SKIP:
            continue
        yield Token(kind, m.group(), m.start())


def _source(text: str) -> tuple[str, _Cleaned | None, int]:
    """What to scan: the text or its cleaned copy, and the first offset."""
    first = 1 if text.startswith(_BOM) else 0
    if _SPLIT.search(text, first) is None:
        return text, None, first
    cleaned = _Cleaned(text)
    return cleaned.text, cleaned, 1 if cleaned.text.startswith(_BOM) else 0


def tokenize(text: str) -> Iterator[Token]:
    """Scan `text` into tokens, dropping comments, separators and print directives.

    Control characters are ignored, even within a token (see the module).

    Args:
        text: The complete exchange-structure source.

    Returns:
        Each significant `Token` in source order, its `start` an offset in
        `text`. A character that cannot start any token raises
        `StepSyntaxError` when the iteration reaches it.
    """
    scanned, cleaned, first = _source(text)
    if cleaned is None:
        return _scan(scanned, first)  # no generator layer per token
    return _relocating(scanned, first, cleaned, text)


def _relocating(
    scanned: str, first: int, cleaned: _Cleaned, text: str
) -> Iterator[Token]:
    """The tokens of the cleaned `scanned`, offsets mapped into `text`."""
    try:
        for tok in _scan(scanned, first):
            yield Token(tok.kind, tok.value, cleaned.start(tok.start))
    except StepSyntaxError as exc:
        raise _relocated(exc, cleaned, text) from None


def _relocated(exc: StepSyntaxError, cleaned: _Cleaned, text: str) -> StepSyntaxError:
    """`exc`, raised in the cleaned text, located in the source `text`."""
    pos = exc.pos if exc.pos is not None else len(cleaned.text)
    return StepSyntaxError(exc.reason, pos=cleaned.start(pos), text=text)


class TokenStream:
    """One-token-lookahead view over `tokenize`.

    The parser only ever needs to look one token ahead, so the stream keeps a
    single buffered token and records the end offset of the last consumed token
    (used to locate the trailing signature sections). Its tokens' offsets are
    the scanned text's: when control characters split a token that is a copy
    without them (see the module), so `source` maps an offset back.
    """

    __slots__ = ("_cleaned", "_end", "_it", "_peeked", "_scanned", "_text")

    def __init__(self, text: str) -> None:
        self._text = text
        self._scanned, self._cleaned, first = _source(text)
        # The relocating wrapper only where offsets need mapping.
        self._it = (
            _scan(self._scanned, first)
            if self._cleaned is None
            else self._tokens(first)
        )
        self._peeked: Token | None = None
        self._end = 0  # in the scanned text

    def _tokens(self, first: int) -> Iterator[Token]:
        cleaned = cast(_Cleaned, self._cleaned)
        try:
            yield from _scan(self._scanned, first)
        except StepSyntaxError as exc:
            raise _relocated(exc, cleaned, self._text) from None

    def source(self, pos: int) -> int:
        """The offset in `text` of a token's `start` (the scanned text's).

        Args:
            pos: An offset in the scanned text, e.g. `Token.start`.

        Returns:
            The same place in the source text.
        """
        return pos if self._cleaned is None else self._cleaned.start(pos)

    @property
    def last_end(self) -> int:
        """Offset in `text` just past the most recently consumed token."""
        if self._cleaned is None:
            return self._end
        return self._cleaned.end(self._end)

    @property
    def text(self) -> str:
        """The full source text being scanned."""
        return self._text

    def peek(self) -> Token | None:
        """Return the next token without consuming it.

        Returns:
            The next token, or `None` at end of input.
        """
        if self._peeked is None:
            self._peeked = next(self._it, None)
        return self._peeked

    def next(self) -> Token | None:
        """Consume and return the next token.

        Returns:
            The consumed token, or `None` at end of input.
        """
        tok = self._peeked
        if tok is None:
            tok = next(self._it, None)
        else:
            self._peeked = None
        if tok is not None:
            self._end = tok.start + len(tok.value)
        return tok

    def expect(self, kind: str) -> Token:
        """Consume the next token, requiring it to be of `kind`.

        Args:
            kind: The required token kind.

        Returns:
            The consumed token.

        Raises:
            StepSyntaxError: Input ended or the token is of another kind.
        """
        tok = self.next()
        if tok is None:
            raise StepSyntaxError(
                f"expected {kind} but reached end of input",
                pos=len(self._text),
                text=self._text,
            )
        if tok.kind != kind:
            raise StepSyntaxError(
                f"expected {kind} but found {tok.kind} {tok.value!r}",
                pos=self.source(tok.start),
                text=self._text,
            )
        return tok

    def expect_keyword(self, word: str) -> Token:
        """Consume a KEYWORD token whose upper-cased text equals `word`.

        Args:
            word: The required keyword, in upper case.

        Returns:
            The consumed token.

        Raises:
            StepSyntaxError: Input ended or the next token is not `word`.
        """
        tok = self.next()
        if tok is None or tok.kind != "KEYWORD" or tok.value.upper() != word:
            found = "end of input" if tok is None else f"{tok.value!r}"
            pos = len(self._text) if tok is None else self.source(tok.start)
            raise StepSyntaxError(
                f"expected keyword {word!r} but found {found}", pos=pos, text=self._text
            )
        return tok
