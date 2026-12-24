"""Shared typing helpers for path-or-file-object arguments."""

from __future__ import annotations

import os
from typing import Protocol

__all__ = ["BinaryOrTextReader", "StrPath", "TextReader", "TextWriter"]

#: A filesystem path accepted by `open`.
type StrPath = str | os.PathLike[str]


class TextReader(Protocol):
    """Any object with a `read()` returning text, e.g. an open text file."""

    def read(self) -> str:
        """Return the remaining contents as text."""
        ...


class BinaryOrTextReader(Protocol):
    """Any object with a `read()` returning text or bytes."""

    def read(self) -> str | bytes:
        """Return the remaining contents as text or bytes."""
        ...


class TextWriter(Protocol):
    """Any object with a `write(str)` method, e.g. an open text file."""

    def write(self, s: str, /) -> object:
        """Write `s`."""
        ...
