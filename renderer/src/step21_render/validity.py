r"""How well a file conforms to ISO 10303-21 and to AP242 (ISO 10303-242).

**ISO 10303-21:2016** (the exchange structure). The file parsed with
`step21`'s parser for the whole edition-3 grammar, which is what clauses 5-7
and 9-14 require of its syntax. On top of that `header_issues` checks
clause 8 (the header section), and `step21.validate` without a schema the
data's integrity (references to undefined instances, malformed binaries,
enumerations and reals):

* `header-missing`, `header-duplicate`, `header-order`: one each of
  `FILE_DESCRIPTION`, `FILE_NAME`, `FILE_SCHEMA`, in that order, before any
  other header entity (8.1);
* `header-attributes`, `header-type`: their attribute counts and types
  (`STRING (256)`, `LIST [1:?] OF STRING (256)`; 8.2.2-8.2.4);
* `implementation-level`: `"4;1"`, `"4;2"` or `"4;3"`, or `"3;1"` / `"2;1"`
  with their restrictions (no anchor, reference or signature section, no
  `SCHEMA_POPULATION`, no EXPRESS constants; for `"2;1"` also one data
  section without parameters and no `FILE_POPULATION`, `SECTION_LANGUAGE`
  or `SECTION_CONTEXT`) (8.2.2);
* `time-stamp`: ISO 8601 extended date `T` time of day, optional zone (8.2.3);
* `schema-name`: capital letters only, no schema twice (8.2.4);
* `duplicate-id`: an entity instance name defined more than once (clause
  11 requires each to be unique). The renderer reads such files when every
  repeat is identical to the first definition (`step21.load(...,
  duplicates="merge")`, so no reference is ambiguous) and reports each id
  here; a repeat that differs still stops the file from opening.

Not checked: whether a `"3;1"` file encodes characters above U+007F only with
`\X2\`/`\X4\` (the parser decodes strings), and short names of enumeration
values in a `"2;1"` file.

**AP242.** `FILE_SCHEMA` should name `AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_
MIM_LF`; the data is validated (`step21.validate`) against the AP242 MIM long
form (`docs/mim_lf.exp`, ISO/TS 10303-442, AP242 edition 4): entity names,
attribute counts and types, aggregates, `INVERSE` and `UNIQUE` rules and
complex-instance structure; optionally (slow) every WHERE, domain and global
rule. Only definite violations are reported. Files written for earlier
editions may differ from it in places. The schema file is ISO's and is not
part of this package: it is looked for in the repository, or for the packaged
app in `%LOCALAPPDATA%/step21-render`.
"""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import step21
from step21 import OMITTED, ConstantRef, Issue, Schema, StepModel, ValidationResult

from .progress import Progress, Task
from .references import resolve_references
from .short_names import expand_short_names, read_short_names

#: The AP242 MIM long form's schema name.
AP242_SCHEMA = "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF"

#: Values of `implementation_level` and what they declare (8.2.2).
LEVELS = {
    "4;1": "edition 3, conformance class 1",
    "4;2": "edition 3, conformance class 2",
    "4;3": "edition 3, conformance class 3",
    "3;1": "edition 2, conformance class 1",
    "2;1": "edition 1, conformance class 1",
}

_TIME_STAMP = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}(?::?\d{2})?)?"
)
_HEADER = ("FILE_DESCRIPTION", "FILE_NAME", "FILE_SCHEMA")
_STRING_256 = 256


def default_schema_file() -> Path:
    """Where the AP242 MIM long form is looked for (it may not be there)."""
    if getattr(sys, "frozen", False):
        base = Path(os.environ.get("LOCALAPPDATA", Path.home()))
        return base / "step21-render" / "mim_lf.exp"
    return Path(__file__).resolve().parents[3] / "docs" / "mim_lf.exp"


def schema_names(model: StepModel) -> list[str]:
    """The schema names `FILE_SCHEMA` declares, without object identifiers."""
    return [s.split("{")[0].strip().upper() for s in model.header.schemas]


def is_ap242(model: StepModel) -> bool:
    """Whether `FILE_SCHEMA` names the AP242 MIM long form."""
    return AP242_SCHEMA in schema_names(model)


# --------------------------------------------------------------------------
# ISO 10303-21 clause 8
# --------------------------------------------------------------------------
def _error(code: str, message: str) -> Issue:
    return Issue("error", code, message)


def _strings(value: Any, what: str, out: list[Issue], *, aggregate: bool) -> None:
    """Check a `STRING (256)` or a `LIST [1:?] OF STRING (256)` value."""
    if value is OMITTED:
        out.append(_error("header-type", f"{what} is $, but it is not optional"))
        return
    if aggregate:
        if not isinstance(value, list) or not value:
            out.append(_error("header-type", f"{what} is not a list of strings"))
            return
        for v in value:
            _strings(v, what, out, aggregate=False)
        return
    if not isinstance(value, str):
        out.append(_error("header-type", f"{what} is not a string"))
    elif len(value) > _STRING_256:
        out.append(_error("header-type", f"{what} is longer than 256 characters"))


def _values(value: Any) -> Iterator[Any]:
    """Every value in a parameter, nested aggregates and typed values included."""
    yield value
    if isinstance(value, list):
        for v in value:
            yield from _values(v)
    elif isinstance(value, step21.TypedParameter):
        for v in value.parameters:
            yield from _values(v)


def _uses_constants(model: StepModel) -> bool:
    return any(
        isinstance(v, ConstantRef)
        for inst in model
        for record in inst.records
        for p in record.parameters
        for v in _values(p)
    )


def header_issues(model: StepModel) -> list[Issue]:
    """Clause 8 (the header section) of ISO 10303-21:2016; see the module."""
    out: list[Issue] = []
    header = model.header
    keywords = [r.keyword.upper() for r in header.records]
    for name in _HEADER:
        count = keywords.count(name)
        if not count:
            out.append(_error("header-missing", f"no {name} in the header"))
        elif count > 1:
            out.append(_error("header-duplicate", f"{count} {name} records"))
    if all(k in keywords for k in _HEADER) and keywords[:3] != list(_HEADER):
        out.append(
            _error(
                "header-order",
                "FILE_DESCRIPTION, FILE_NAME and FILE_SCHEMA must come first, "
                "in that order",
            )
        )
    arity = {"FILE_DESCRIPTION": 2, "FILE_NAME": 7, "FILE_SCHEMA": 1}
    records = {}
    for name in _HEADER:
        record = next((r for r in header.records if r.keyword.upper() == name), None)
        if record is None:
            continue
        if len(record.parameters) != arity[name]:
            out.append(
                _error(
                    "header-attributes",
                    f"{name} has {len(record.parameters)} attributes, "
                    f"not {arity[name]}",
                )
            )
            continue
        records[name] = record.parameters
    if "FILE_DESCRIPTION" in records:
        description, level = records["FILE_DESCRIPTION"]
        _strings(description, "FILE_DESCRIPTION.description", out, aggregate=True)
        _strings(level, "FILE_DESCRIPTION.implementation_level", out, aggregate=False)
        if isinstance(level, str):
            out += _level_issues(model, level)
    if "FILE_NAME" in records:
        p = records["FILE_NAME"]
        names = (
            "name",
            "time_stamp",
            "author",
            "organization",
            "preprocessor_version",
            "originating_system",
            "authorization",
        )
        for attribute, value in zip(names, p, strict=True):
            listed = attribute in ("author", "organization")
            _strings(value, f"FILE_NAME.{attribute}", out, aggregate=listed)
        stamp = p[1]
        if isinstance(stamp, str) and not _TIME_STAMP.fullmatch(stamp.strip()):
            out.append(
                _error(
                    "time-stamp",
                    f"FILE_NAME.time_stamp {stamp!r} is not an ISO 8601 date "
                    "and time (YYYY-MM-DDThh:mm:ss, optional zone)",
                )
            )
    if "FILE_SCHEMA" in records:
        (identifiers,) = records["FILE_SCHEMA"]
        _strings(identifiers, "FILE_SCHEMA.schema_identifiers", out, aggregate=True)
        if isinstance(identifiers, list):
            names_ = [
                s.split("{")[0].strip() for s in identifiers if isinstance(s, str)
            ]
            for name in names_:
                if name != name.upper():
                    out.append(
                        _error("schema-name", f"schema name {name!r} has small letters")
                    )
            for name, n in Counter(n.upper() for n in names_).items():
                if n > 1:
                    out.append(
                        _error("schema-name", f"schema {name} is named {n} times")
                    )
    return out


def _level_issues(model: StepModel, level: str) -> list[Issue]:
    """The implementation level and the restrictions of `"3;1"` and `"2;1"`."""
    level = level.strip()
    if level not in LEVELS:
        return [
            _error(
                "implementation-level",
                f"implementation level {level!r} is none of "
                + ", ".join(repr(k) for k in LEVELS),
            )
        ]
    if level.startswith("4;"):
        return []
    ex = model.exchange
    keywords = {r.keyword.upper() for r in ex.header.records}
    broken: list[str] = []
    if ex.anchors:
        broken.append("an anchor section")
    if ex.references:
        broken.append("a reference section")
    if ex.signatures:
        broken.append("a signature section")
    if "SCHEMA_POPULATION" in keywords:
        broken.append("SCHEMA_POPULATION")
    if _uses_constants(model):
        broken.append("references to EXPRESS constants")
    if level == "2;1":
        if len(ex.data_sections) != 1:
            broken.append(f"{len(ex.data_sections)} data sections")
        elif ex.data_sections[0].parameters:
            broken.append("DATA with parameters")
        broken += sorted(
            k
            for k in ("FILE_POPULATION", "SECTION_LANGUAGE", "SECTION_CONTEXT")
            if k in keywords
        )
    return [
        _error(
            "implementation-level",
            f"implementation level {level!r} does not allow {what}",
        )
        for what in broken
    ]


def duplicate_issues(model: StepModel) -> list[Issue]:
    """Clause 11: ids defined more than once (identical copies, merged)."""
    return [
        Issue(
            "error",
            "duplicate-id",
            f"defined {count + 1} times (identical copies, read as one)",
            id_,
        )
        for id_, count in Counter(model.duplicates).items()
    ]


def part21_issues(model: StepModel) -> list[Issue]:
    """Clauses 8 and 11 findings, then the data's integrity (`step21.validate`)."""
    return (
        header_issues(model) + duplicate_issues(model) + step21.validate(model).issues
    )


# --------------------------------------------------------------------------
# AP242
# --------------------------------------------------------------------------
_SCHEMAS: dict[Path, Schema] = {}
_SCHEMAS_LOCK = threading.Lock()


def load_schema(path: Path) -> Schema:
    """The schema in an EXPRESS file, read once per process.

    Raises:
        OSError: If the file cannot be read.
        step21.StepError: If it is not EXPRESS.
    """
    key = path.resolve()
    with _SCHEMAS_LOCK:
        if key not in _SCHEMAS:
            _SCHEMAS[key] = step21.load_express(key)
        return _SCHEMAS[key]


def prepared(model: StepModel) -> StepModel:
    """The model as AP242 sees it: short names expanded, references resolved."""
    model = expand_short_names(model, read_short_names())
    return resolve_references(model, Counter())


type Status = Literal["idle", "running", "done", "failed"]


@dataclass(slots=True)
class Ap242Run:
    """One validation against the AP242 schema.

    Attributes:
        rules: WHERE, domain and global rules were evaluated too.
        status: `"running"`, `"done"` or `"failed"`.
        result: The issues, when done.
        error: Why it failed.
        seconds: How long it took (so far, while running).
        started: When it started (`time.perf_counter`).
    """

    rules: bool
    status: Status = "running"
    result: ValidationResult | None = None
    error: str = ""
    seconds: float = 0.0
    started: float = 0.0


class Validator:
    """A file's validity: Part 21 at once, AP242 in a background thread.

    Args:
        model: The file as parsed.
        schema_path: The AP242 MIM long form (`default_schema_file()` if None).
        notify: Called (from the worker thread) when a run finishes.
        progress: Where runs report (a task each, without a fraction:
            `step21.validate` cannot say how far it is).
    """

    def __init__(
        self,
        model: StepModel,
        schema_path: Path | None = None,
        notify: Callable[[], None] | None = None,
        progress: Progress | None = None,
    ) -> None:
        self.model = model
        self.schema_path = default_schema_file() if schema_path is None else schema_path
        self.notify = notify
        self.progress = progress
        self._part21: list[Issue] | None = None
        self.run: Ap242Run | None = None
        self._thread: threading.Thread | None = None

    @property
    def part21(self) -> list[Issue]:
        """The Part 21 findings (computed once)."""
        if self._part21 is None:
            self._part21 = part21_issues(self.model)
        return self._part21

    @property
    def schema_available(self) -> bool:
        """Whether the AP242 schema file is there."""
        return self.schema_path.is_file()

    @property
    def running(self) -> bool:
        """Whether a run is in progress."""
        return self.run is not None and self.run.status == "running"

    def start(self, *, rules: bool = False) -> bool:
        """Validate against AP242 in the background (unless already running).

        Returns:
            Whether a run started.
        """
        if self.running or not self.schema_available:
            return False
        run = Ap242Run(rules=rules, started=time.perf_counter())
        self.run = run
        task = (
            None
            if self.progress is None
            else self.progress.start(
                "AP242 validation" + (" with rules" if rules else ""), "loading schema"
            )
        )
        self._thread = threading.Thread(
            target=self._work, args=(run, task), name="ap242-validation", daemon=True
        )
        self._thread.start()
        return True

    def _work(self, run: Ap242Run, task: Task | None = None) -> None:
        try:
            schema = load_schema(self.schema_path)
            if task is not None:
                task.update(None, "validating")
            run.result = step21.validate(
                prepared(self.model), schema, integrity=False, check_where=run.rules
            )
            run.status = "done"
        # Any error ends the run as failed: one the validator raises on
        # malformed data must never leave the page (and the status bar's
        # task) waiting forever.
        except Exception as exc:  # reported as the run's error
            run.error = f"{type(exc).__name__}: {exc}"
            run.status = "failed"
        run.seconds = time.perf_counter() - run.started
        if task is not None:
            task.finish(run.error)
        if self.notify is not None:
            self.notify()

    def wait(self, timeout: float | None = None) -> None:
        """Wait for the run in progress to finish (for tests and scripts)."""
        if self._thread is not None:
            self._thread.join(timeout)
