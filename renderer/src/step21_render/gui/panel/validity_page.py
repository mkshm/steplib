"""STEP Info > Validity: conformance to ISO 10303-21 and to AP242."""

from __future__ import annotations

from collections import Counter

from step21 import Issue

from ...validity import LEVELS, Validator, is_ap242, schema_names
from .. import widgets as w
from ..core import Rect, Ui
from .base import Frame, ViewState

#: Issues listed at most (the counts by code cover the rest).
MOST = 200


def _verdict(issues: list[Issue]) -> str:
    errors = sum(i.severity == "error" for i in issues)
    warnings = len(issues) - errors
    if not issues:
        return "conforms (no findings)"
    return f"{errors} error(s), {warnings} warning(s)"


class ValidityPage:
    """The file checked against ISO 10303-21 and AP242 (see `validity`).

    The Part 21 checks run when the page is first shown; the AP242 structure
    check starts then too, in the background, for an AP242 file whose
    schema file is there. Its rules (WHERE, domain and global) run on request.

    Args:
        validator: The file's validator (kept across re-tessellation).

    Attributes:
        code: The AP242 code shown (index into the run's codes; 0 = all).
    """

    menu = "STEP Info"
    name = "Validity"

    def __init__(self, validator: Validator) -> None:
        self.validator = validator
        self.scroll = w.ScrollArea()
        self.code = 0
        self._started = False

    def label(self) -> str:
        """The page's menu text."""
        return "Validity (Part 21, AP242)"

    def codes(self) -> list[str | None]:
        """Filter choices: None (all), then each code of the last AP242 run."""
        run = self.validator.run
        if run is None or run.result is None:
            return [None]
        found = Counter(i.code for i in run.result.issues)
        return [None, *(c for c, _ in found.most_common())]

    def build(self, ui: Ui, body: Rect, state: ViewState, frame: Frame) -> None:
        """Lay the findings out in `body`, scrolled."""
        del state  # validity does not depend on the view
        v = self.validator
        if not self._started:
            self._started = True
            if v.run is None and is_ap242(v.model):
                v.start()
        frame.redraw |= self.scroll.layout(ui, body, lambda: self._content(ui, frame))

    def _issues(self, ui: Ui, issues: list[Issue]) -> None:
        for issue in issues[:MOST]:
            where = "file" if issue.instance_id is None else f"#{issue.instance_id}"
            color = ui.theme.text if issue.severity == "error" else ui.theme.dim
            w.label(ui, f"{where} {issue.code}: {issue.message}", color)
        if len(issues) > MOST:
            w.label(ui, f"... and {len(issues) - MOST} more", ui.theme.dim)

    def _content(self, ui: Ui, frame: Frame) -> None:
        v, dim = self.validator, ui.theme.dim
        model = v.model
        w.heading(ui, "ISO 10303-21:2016")
        description = model.header.file_description
        level = ""
        if description is not None and len(description.parameters) > 1:
            level = str(description.parameters[1])
        meaning = LEVELS.get(level.strip(), "not a level of this edition")
        w.pair(ui, "Syntax", "parsed (edition 3 grammar)", key_chars=14)
        w.pair(ui, "Level", f"{level or '?'} ({meaning})", key_chars=14)
        w.pair(ui, "Result", _verdict(v.part21), key_chars=14)
        self._issues(ui, v.part21)

        w.heading(ui, "AP242 (ISO 10303-242)")
        names = model.header.schemas
        ap242 = is_ap242(model)
        w.pair(ui, "FILE_SCHEMA", ", ".join(names) or "(none)", key_chars=14)
        if not ap242:
            others = ", ".join(schema_names(model)) or "no schema"
            w.label(ui, f"Not an AP242 file ({others}).", ui.theme.heading)
        if not v.schema_available:
            w.label(
                ui,
                f"The AP242 schema (ISO's MIM long form) is not at {v.schema_path}: "
                "copy mim_lf.exp there to check against AP242.",
                ui.theme.heading,
            )
            return
        w.pair(ui, "Schema", v.schema_path.name + " (AP242 ed. 4 MIM)", key_chars=14)
        run = v.run
        if run is None:
            if w.button(ui, "Check against AP242" + ("" if ap242 else " anyway")):
                v.start()
                frame.redraw = True
            return
        if run.status == "running":
            what = (
                "structure and rules (this can take a minute)"
                if run.rules
                else ("structure")
            )
            w.label(ui, f"Checking {what}...", ui.theme.heading)
        elif run.status == "failed":
            w.label(ui, f"The check failed: {run.error}", ui.theme.heading)
        elif run.result is not None:
            scope = "structure and rules" if run.rules else "structure"
            w.pair(ui, "Checked", f"{scope} in {run.seconds:.1f} s", key_chars=14)
            w.pair(ui, "Result", _verdict(run.result.issues), key_chars=14)
            stats = run.result.where_stats
            if stats is not None:
                w.pair(
                    ui,
                    "Rules",
                    f"{stats.rules_total} rules, {stats.evaluations:,} evaluations, "
                    f"{stats.errors:,} could not be completed",
                    key_chars=14,
                )
        r = ui.row()
        if r is not None:
            gap = 2 * ui.scale
            half = (r.w - gap) / 2
            idle = not v.running
            if w.button(ui, "Check structure", Rect(r.x, r.y, half, r.h), enabled=idle):
                v.start()
                self.code = 0
            right = Rect(r.x + half + gap, r.y, half, r.h)
            if w.button(ui, "Add rules (slow)", right, enabled=idle):
                v.start(rules=True)
                self.code = 0
        if run.result is None or run.status != "done":
            return
        issues = run.result.issues
        found = Counter(i.code for i in issues)
        if found:
            w.heading(ui, "Findings by code")
            for code, n in found.most_common():
                w.pair(ui, code, str(n), key_chars=14)
            codes = self.codes()
            self.code %= len(codes)
            wanted = codes[self.code]
            if w.button(ui, f"Show: {wanted or 'all codes'}", key="code"):
                self.code = (self.code + 1) % len(codes)
                frame.redraw = True
            self._issues(ui, [i for i in issues if wanted in (None, i.code)])
        w.label(
            ui,
            "Only definite violations are reported. The schema is AP242 "
            "edition 4's; files written for earlier editions may differ from "
            "it in places.",
            dim,
        )
