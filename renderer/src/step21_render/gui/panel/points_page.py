"""Operation > Surface points: exact points and normals on the grouped faces.

The faces, and each group's spacing and edge offset, come from the Point
groups page; this page chooses the coordinate system and writes the file,
group after group (`points.sample_groups`).
"""

from __future__ import annotations

import copy
import math
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ...alignment import Solved
from ...point_groups import check_group
from ...points import PointJob, brep_bodies, estimate_group, free_path, safe_suffix
from ...progress import Progress
from ...scene import Scene
from .. import widgets as w
from ..core import Rect, Ui
from ..theme import RGBA
from .base import Frame, ViewState

if TYPE_CHECKING:
    from ...point_groups import PointGroup
    from .alignments_page import AlignmentsPage
    from .point_groups_page import PointGroupsPage

#: Spacing range, as fractions of the model's diagonal (log scale between).
SPACING = (2e-4, 5e-2)
#: Largest edge offset, as a fraction of the model's diagonal.
OFFSET = 5e-2
#: The minimum-points slider's top (more can be typed).
MIN_POINTS = 50


def nice(value: float) -> float:
    """`value` rounded to two significant digits."""
    if value <= 0.0:
        return 0.0
    digits = 1 - math.floor(math.log10(value))
    return round(value, digits)


def writable(folder: Path) -> bool:
    """Whether a file can be created in `folder`."""
    try:
        with tempfile.TemporaryFile(dir=folder):
            return True
    except OSError:
        return False


def output_folder(folder: Path) -> Path:
    """`folder`, or Documents (or home) when files cannot be written there."""
    if writable(folder):
        return folder
    documents = Path.home() / "Documents"
    return documents if documents.is_dir() and writable(documents) else Path.home()


def unit_name(length_unit: float | None) -> str:
    """A model length unit's name (millimetres per unit given)."""
    names = {1.0: "mm", 10.0: "cm", 1000.0: "m", 25.4: "in", 304.8: "ft"}
    if length_unit is None:
        return "units"
    return next((n for k, n in names.items() if math.isclose(length_unit, k)), "units")


class PointsPage:
    """Surface points: two sliders and a button that writes a `.xyz` file.

    Args:
        scene: The scene (its bodies keep their B-rep items).
        folder: Where files are written (the STEP file's folder).
        notify: Called from the worker thread when the job progresses.
        progress: Where the job reports (a task per file written).

    Attributes:
        groups: The Point groups page whose groups are written.
        job: The last job, if any.
    """

    menu = "Operation"
    name = "Surface points"

    def __init__(
        self,
        scene: Scene,
        folder: Path | None = None,
        notify: Callable[[], None] | None = None,
        progress: Progress | None = None,
        alignments: AlignmentsPage | None = None,
        groups: PointGroupsPage | None = None,
    ) -> None:
        self.scene = scene
        self.alignments = alignments
        self.groups = groups
        self.coordinates: str | None = None  # an alignment's name
        self.lines: list[str] = []
        self.folder = Path.cwd() if folder is None else folder
        self.notify, self.progress = notify, progress
        self.scroll = w.ScrollArea()
        self.job: PointJob | None = None
        lo, hi = scene.bounds()
        self.diagonal = float(np.linalg.norm(hi - lo)) or 1.0
        self.unit = unit_name(scene.length_unit)

    def label(self) -> str:
        """The page's menu text."""
        return self.name

    def chosen_groups(self) -> list[PointGroup]:
        """The groups written, in export order (none without the groups page)."""
        return [] if self.groups is None else list(self.groups.groups)

    def save(self) -> PointJob:
        """Start writing a new file of the groups' points.

        The file goes to `folder`, or to Documents when that is read-only.
        """
        stem = Path(self.scene.name).stem or "model"
        folder = output_folder(self.folder)
        chosen = self.chosen_alignment()
        suffix = "" if chosen is None else safe_suffix(chosen[0])
        groups = copy.deepcopy(self.chosen_groups())
        try:
            path = free_path(folder, stem, suffix)
        except OSError as exc:  # the folder stopped taking files meanwhile
            job = PointJob(folder / f"{stem}-points.xyz", groups, status="failed")
            job.error = f"{type(exc).__name__}: {exc}"
            self.job = job
            return job
        job = PointJob(path, groups)
        job.alignment = chosen
        self.job = job
        job.start(self.scene, self.notify, self.progress)
        return job

    def chosen_alignment(self) -> tuple[str, Solved] | None:
        """The alignment the points are written in (None: STEP coordinates)."""
        source, name = self.alignments, self.coordinates
        if source is None or name is None:
            return None
        a = next((x for x in source.alignments if x.name == name), None)
        return None if a is None or a.solved is None else (a.name, a.solved)

    def build(self, ui: Ui, body: Rect, state: ViewState, frame: Frame) -> None:
        """Lay the page out in `body`, scrolled."""
        del state  # the points do not depend on the view
        self.lines = []
        if self.coordinates is not None and self.chosen_alignment() is None:
            self.coordinates = None  # removed or no longer solved
        frame.redraw |= self.scroll.layout(ui, body, lambda: self._content(ui, frame))

    def _content(self, ui: Ui, frame: Frame) -> None:
        dim, u = ui.theme.dim, self.unit
        w.heading(ui, "Points on the B-rep surfaces")
        bodies = len(brep_bodies(self.scene))
        if not bodies:
            w.label(ui, "The model has no B-rep faces to put points on.", dim)
            return
        w.heading(ui, "Groups (export order)")
        groups = self.chosen_groups()
        ready = any(g.features for g in groups)
        if not ready:
            self._say(ui, "Add a group on the Point groups page to export points.", dim)
        for i, g in enumerate(groups):
            others = [o.name for o in groups if o is not g]
            errors = check_group(g, others, self.diagonal)
            if errors:
                ready = False
                for message in errors.values():
                    self._say(ui, f"{i + 1}. {g.name}: {message}", ui.theme.error)
                continue
            about = estimate_group(self.scene, g)
            self._say(
                ui,
                f"{i + 1}. {g.name}: every {g.spacing:g} {u}, edge offset "
                f"{g.offset:g} {u}, "
                + (f"at least {g.min_points:,} per face, " if g.min_points else "")
                + f"~{about:,} points",
            )
        if self.groups is not None and self.groups.editing is not None:
            ready = False
            self._say(
                ui,
                "A group is being edited on the Point groups page: Save or "
                "Cancel it there first.",
                ui.theme.heading,
            )
        self._coordinates(ui, frame)
        ui.space()
        job = self.job
        running = job is not None and job.status == "running"
        if ready and w.button(ui, "Save .xyz file", enabled=not running):
            self.save()
            frame.redraw = True
        w.label(ui, f"Folder: {self.folder}", dim)
        if job is not None:
            self._job(ui, job)
        w.heading(ui, "About")
        w.label(
            ui,
            "Each point is evaluated on the face's own surface (plane, "
            "cylinder, cone, sphere, torus, B-spline, swept), not on the "
            "tessellated mesh, with the face's outward unit normal: one "
            f"'x y z i j k' line per point, in {u}, group after group, "
            "features in the order picked. Rows a spacing apart run along "
            "the surface, points a spacing apart along each row; a cylinder "
            "or cone goes in full rings, all its faces together. A point is "
            "kept inside its face and at least the edge offset from the "
            "feature's harsh edges (faces meeting at an angle, or an open "
            "border; not tangent edges such as a fillet's). A face left with "
            "fewer than its group's minimum points is sampled finer, or "
            "nearer its edges, until it has them. Faces in no "
            f"group get none. {bodies} B-rep "
            "item(s).",
            dim,
        )

    def _say(self, ui: Ui, text: str, color: RGBA | None = None) -> None:
        self.lines.append(text)
        w.label(ui, text, color)

    def _pair(self, ui: Ui, key: str, value: str) -> None:
        self.lines.append(f"{key.strip()}: {value}")
        w.pair(ui, key, value)

    def _coordinates(self, ui: Ui, frame: Frame) -> None:
        """The coordinate system choice: STEP or a solved alignment."""
        w.heading(ui, "Coordinates")
        rows: list[tuple[str, str, str | None]] = [
            ("points:coords:step", "STEP (the file's origin)", None)
        ]
        if self.alignments is not None:
            rows += [
                (f"points:coords:{i}", a.name, a.name)
                for i, a in enumerate(self.alignments.alignments)
                if a.solved is not None
            ]
        for key, text, name in rows:
            if w.selectable(ui, key, [(text, 0.0)], selected=name == self.coordinates):
                self.coordinates = name
                frame.redraw = True

    def _job(self, ui: Ui, job: PointJob) -> None:
        w.heading(ui, "Last file")
        w.pair(ui, "File", job.path.name)
        system = "STEP" if job.alignment is None else job.alignment[0]
        self.lines.append(f"Coordinates: {system}")
        w.pair(ui, "Coordinates", system)
        if job.path.parent != self.folder:
            w.label(ui, f"(the STEP file's folder is read-only: in {job.path.parent})")
        w.pair(ui, "Groups", f"{len(job.groups)}")
        if job.status == "running":
            w.label(
                ui,
                f"Sampling faces: step {job.done} of {job.total}..."
                if job.total
                else "Reading the solids...",
                ui.theme.heading,
            )
            return
        if job.status == "failed" or job.cloud is None:
            w.label(ui, f"Failed: {job.error}", ui.theme.heading)
            return
        cloud = job.cloud
        w.pair(ui, "Points", f"{len(cloud):,} in {job.seconds:.1f} s")
        for g, n in zip(job.groups, cloud.counts, strict=False):
            self._pair(ui, f"  {g.name}", f"{n:,}")
        if cloud.missing:
            self._say(
                ui,
                f"{cloud.missing} picked faces are no longer in the model (skipped).",
                ui.theme.heading,
            )
        w.pair(ui, "Faces", f"{cloud.faces:,} ({cloud.empty_faces:,} got none)")
        if cloud.denser:
            w.pair(
                ui,
                "Sampled finer",
                f"{cloud.denser:,} faces (for the minimum points)",
            )
        if cloud.short:
            self._say(
                ui,
                f"{cloud.short:,} faces still have fewer than the minimum points.",
                ui.theme.heading,
            )
        if cloud.reoriented:
            w.pair(
                ui, "Normals reversed", f"{cloud.reoriented:,} faces (into the solid)"
            )
        if cloud.unverified:
            w.pair(
                ui, "Normals unchecked", f"{cloud.unverified:,} faces (as in the file)"
            )
        if cloud.failed:
            failed = ", ".join(f"{k} x{n}" for k, n in cloud.failed.most_common())
            w.pair(ui, "Not sampled", failed)
        if cloud.skipped:
            skipped = ", ".join(f"{k} x{n}" for k, n in cloud.skipped.most_common())
            w.pair(ui, "Not B-rep", skipped)
