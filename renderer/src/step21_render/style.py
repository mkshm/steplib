"""Colours from STEP presentation styles (ISO 10303-46)."""

from __future__ import annotations

from typing import Any

from step21 import EntityInstance, EntityRef, Enumeration, StepModel

from .errors import BAD_DATA
from .geometry import number, params, ref, refs
from .mesh import RGB

_PREDEFINED: dict[str, RGB] = {
    "red": (1.0, 0.0, 0.0),
    "green": (0.0, 1.0, 0.0),
    "blue": (0.0, 0.0, 1.0),
    "yellow": (1.0, 1.0, 0.0),
    "magenta": (1.0, 0.0, 1.0),
    "cyan": (0.0, 1.0, 1.0),
    "black": (0.0, 0.0, 0.0),
    "white": (1.0, 1.0, 1.0),
}

#: Style entities followed to a surface colour.
SURFACE_STYLES = (
    "PRESENTATION_STYLE_ASSIGNMENT",
    "PRESENTATION_STYLE_BY_CONTEXT",
    "SURFACE_STYLE_USAGE",
    "SURFACE_SIDE_STYLE",
    "SURFACE_STYLE_FILL_AREA",
    "FILL_AREA_STYLE",
    "FILL_AREA_STYLE_COLOUR",
    "SURFACE_STYLE_RENDERING",
    "SURFACE_STYLE_RENDERING_WITH_PROPERTIES",
)

#: Style entities followed to the colour of an annotation: its curve style,
#: or the fill-area style of filled text and arrowheads.
ANNOTATION_STYLES = (
    "PRESENTATION_STYLE_ASSIGNMENT",
    "PRESENTATION_STYLE_BY_CONTEXT",
    "CURVE_STYLE",
    "FILL_AREA_STYLE",
    "FILL_AREA_STYLE_COLOUR",
)


def style_colour(
    owner: EntityInstance, styles: Any, path: tuple[str, ...] = SURFACE_STYLES
) -> RGB | None:
    """Find the first colour reachable from a STYLED_ITEM's styles.

    Args:
        owner: The styled item (it knows its model).
        styles: Its `styles` parameter.
        path: The style entities that are followed.

    Returns:
        The colour, or None if none is reached through `path`.
    """
    queue = refs(owner, styles)
    seen: set[int] = set()
    # The style of the inside counts only if nothing else gives a colour.
    inside: list[EntityInstance] = []
    while queue or inside:
        late = not queue
        inst = inside.pop(0) if late else queue.pop(0)
        if inst.id in seen and not late:
            continue
        seen.add(inst.id)
        if inst.has_type("COLOUR_RGB"):
            p = params(inst, "COLOUR_RGB")
            return number(p[1]), number(p[2]), number(p[3])
        if inst.has_type("DRAUGHTING_PRE_DEFINED_COLOUR"):
            name = params(inst, "DRAUGHTING_PRE_DEFINED_COLOUR")[0]
            if isinstance(name, str) and name.lower() in _PREDEFINED:
                return _PREDEFINED[name.lower()]
            continue
        if inst.has_type("SURFACE_STYLE_USAGE") and not late:
            side = params(inst, "SURFACE_STYLE_USAGE")[0]
            if isinstance(side, Enumeration) and side.name.upper() == "NEGATIVE":
                inside.append(inst)
                continue
        if any(inst.has_type(k) for k in path):
            for rec in inst.records:
                for value in rec.parameters:
                    if isinstance(value, EntityRef):
                        queue.append(ref(inst, value))
                    elif isinstance(value, list):
                        queue.extend(refs(inst, value))
    return None


def styled_colours(model: StepModel) -> dict[int, RGB]:
    """Map item ids to the surface colour of their STYLED_ITEMs."""
    out: dict[int, RGB] = {}
    for keyword in ("STYLED_ITEM", "OVER_RIDING_STYLED_ITEM"):  # overrides win
        for si in model.by_type(keyword):
            p = params(si, keyword)
            if len(p) >= 3 and isinstance(p[2], EntityRef):
                try:
                    rgb = style_colour(si, p[1])
                except BAD_DATA:  # a broken style colours nothing
                    continue
                if rgb is not None:
                    out[p[2].id] = rgb
    return out
