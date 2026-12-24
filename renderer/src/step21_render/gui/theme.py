"""Colours of the GUI, as a replaceable `Theme`."""

from __future__ import annotations

from dataclasses import dataclass

type RGBA = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class Theme:
    """The colours widgets draw with.

    Attributes:
        background: Panel fill.
        text: Ordinary text.
        dim: Secondary text, check box frames, scroll thumbs.
        heading: Section headings and their rules.
        widget: Button and track fill.
        hover: Fill under the cursor.
        accent: Checked boxes, the open tab, marked rows' edge.
        selected: Selected rows.
        marked: Marked (hovered elsewhere) rows.
        error: Failures (the status bar's last task, when it failed).
    """

    background: RGBA = (0.15, 0.16, 0.18, 0.96)
    text: RGBA = (0.92, 0.93, 0.95, 1.0)
    dim: RGBA = (0.62, 0.65, 0.70, 1.0)
    heading: RGBA = (1.0, 0.72, 0.42, 1.0)
    widget: RGBA = (0.24, 0.26, 0.30, 1.0)
    hover: RGBA = (0.32, 0.35, 0.40, 1.0)
    accent: RGBA = (1.0, 0.45, 0.0, 1.0)
    selected: RGBA = (0.55, 0.28, 0.06, 1.0)
    marked: RGBA = (0.30, 0.24, 0.17, 1.0)
    error: RGBA = (1.0, 0.42, 0.38, 1.0)


#: The default: a dark theme whose accent matches the highlight orange.
DARK = Theme()
