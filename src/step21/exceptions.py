"""Exceptions for the step21 package."""

from __future__ import annotations


class StepError(Exception):
    """Base class for all errors raised by `step21`."""


class StepSyntaxError(StepError):
    """Raised when the clear-text encoding violates the ISO 10303-21 grammar.

    The error carries the 1-based `line` and `column` of the offending
    character when they are known, so callers can point a user at the fault.

    Attributes:
        reason: The description of the fault, without its location.
        pos: 0-based character offset of the fault, if known.
        line: 1-based line number of the fault, if known.
        column: 1-based column number of the fault, if known.
    """

    def __init__(
        self,
        message: str,
        *,
        pos: int | None = None,
        line: int | None = None,
        column: int | None = None,
        text: str | None = None,
    ) -> None:
        """Build the error, deriving line/column from `pos` when possible.

        Args:
            message: Human-readable description of the fault.
            pos: 0-based offset into `text` where the fault occurs.
            line: 1-based line number, if already known.
            column: 1-based column number, if already known.
            text: The full source text; with `pos` it lets the line and
                column be computed.
        """
        self.reason = message
        self.pos = pos
        self.line = line
        self.column = column
        if line is None and pos is not None and text is not None:
            line = text.count("\n", 0, pos) + 1
            column = pos - (text.rfind("\n", 0, pos))
            self.line = line
            self.column = column
        if line is not None:
            message = f"{message} (line {line}, column {column})"
        super().__init__(message)


class StepReferenceError(StepError):
    """Raised when an entity/value reference cannot be resolved."""


class StepDecodeError(StepError):
    """Raised when a string control directive cannot be decoded."""
