r"""Lexical scanner for the ISO 10303-21 clear-text encoding.

The scanner turns the exchange structure into a stream of tokens following the
WSN token table of ISO 10303-21:2016 (clause 5.4). Comments `/* … */`, white
space and the `\N\`/`\F\` print directives act as token separators and are
discarded. String and binary literals are returned with their delimiters
stripped but otherwise undecoded, so the parser decides how to interpret them.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import NamedTuple, cast

from .exceptions import StepSyntaxError

__all__ = ["Token", "TokenStream", "tokenize"]


class Token(NamedTuple):
    """One lexical token.

    Attributes:
        kind: The token class, e.g. `"KEYWORD"`, `"STRING"`, `"ENTITY"`.
        value: The exact source text of the token.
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
    | (?P<WS>        [ \t\r\n]+ )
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


def tokenize(text: str) -> Iterator[Token]:
    """Scan `text` into tokens, dropping comments, white space and print directives.

    Args:
        text: The complete exchange-structure source.

    Yields:
        Each significant `Token` in source order.

    Raises:
        StepSyntaxError: A character cannot start any token.
    """
    pos = 0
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


class TokenStream:
    """One-token-lookahead view over `tokenize`.

    The parser only ever needs to look one token ahead, so the stream keeps a
    single buffered token and records the end offset of the last consumed token
    (used to locate the trailing signature sections).

    Attributes:
        last_end: Offset just past the most recently consumed token.
    """

    __slots__ = ("_it", "_peeked", "_text", "last_end")

    def __init__(self, text: str) -> None:
        self._text = text
        self._it = tokenize(text)
        self._peeked: Token | None = None
        self.last_end = 0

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
            self.last_end = tok.start + len(tok.value)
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
                pos=tok.start,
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
            pos = len(self._text) if tok is None else tok.start
            raise StepSyntaxError(
                f"expected keyword {word!r} but found {found}", pos=pos, text=self._text
            )
        return tok
