"""Interactive glfw window around `GpuScene`, with an info and controls panel.

Mouse: left-drag orbits about the point of the model under the cursor (or,
off the model, about the view's centre) with no limit, over the top too;
right/middle-drag pans, wheel zooms; hovering over
a piece of PMI highlights it and the geometry it applies to (orange; its
datum features green) and names it in the title bar; clicking it selects it
(in the panel too), clicking empty space clears the selection. While a
Coordinate Systems step waits for a face, a click picks the face under the
cursor instead (Esc cancels).
Keys: 1-7 named views (iso, front, back, left, right, top, bottom), F fit,
E toggle edges, O toggle orthographic, P toggle PMI, A toggle the file's
origin (arrows along +X, +Y, +Z in red, green, blue), V / Shift+V next /
previous saved view (its camera and its PMI; after the last, back to the
default PMI), X toggle the saved view's section, Shift+X keep its other side,
S save a screenshot PNG, Tab show/hide the panel, Q/Esc quit.
Orbiting, the named views and F keep the saved view's PMI and section; F then fits the
model in its direction.

A menu bar runs across the top of the window: **STEP Info** (the model's
characteristics, a PMI browser, the mesh and how watertight it is) and
**Operation** (point groups picked on faces, the surface points written
for them), **Coordinate Systems** (alignments built on picked faces, their
matrix) and
**Settings** (tessellation accuracy and watertight tolerance; the display
controls). The page chosen opens in the panel on the right
(`gui.panel.InfoPanel`, drawn with `gui` in the same OpenGL context and
thread); `gui=False` starts with it closed. Applying new settings saves them
to the per-user settings file and, given `rebuild`, tessellates the model
again. The window is redrawn only when something changed.

Work that takes a while runs in daemon threads (`progress.Job`): loading the
file (`run_viewer(load=...)` opens the window at once, empty, and shows the
model when it is ready), tessellating it again, the AP242 validation and the
surface points. Each reports to one `progress.Progress`, which the status bar
along the bottom of the window shows (`gui.status`); while anything runs, the
window is redrawn a few times a second so the bar moves. Threads never touch
OpenGL: the window's thread takes a finished job's scene and uploads it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import glfw
import moderngl
import numpy as np

from .alignment import Solved
from .camera import OrbitCamera
from .errors import GLUnavailableError
from .features import FacePick, face_at
from .geometry import FloatArray
from .gui import Rect, Ui, UiInput, bar_height, build_status, status_height
from .gui.gl import UiRenderer
from .gui.panel import (
    AlignmentsPage,
    InfoPanel,
    MatrixPage,
    Page,
    PointGroupsPage,
    PointsPage,
    SettingsPage,
    ViewState,
    default_pages,
)
from .mesh import RGB
from .picking import AnnotationPicker, SurfacePicker
from .pmi import Annotation, SavedView
from .png import write_png
from .progress import Job, Progress
from .render import GpuScene
from .scene import ProgressCallback, Scene, SceneStats
from .section import Region
from .settings import Settings, save_settings
from .validity import Validator

_VIEW_KEYS = {
    glfw.KEY_1: "iso",
    glfw.KEY_2: "front",
    glfw.KEY_3: "back",
    glfw.KEY_4: "left",
    glfw.KEY_5: "right",
    glfw.KEY_6: "top",
    glfw.KEY_7: "bottom",
}

#: Keys a focused text field takes, by the name `UiInput.keys` uses.
_EDIT_KEYS = {
    glfw.KEY_BACKSPACE: "backspace",
    glfw.KEY_DELETE: "delete",
    glfw.KEY_LEFT: "left",
    glfw.KEY_RIGHT: "right",
    glfw.KEY_HOME: "home",
    glfw.KEY_END: "end",
    glfw.KEY_ENTER: "enter",
    glfw.KEY_KP_ENTER: "enter",
    glfw.KEY_ESCAPE: "escape",
    glfw.KEY_TAB: "tab",
}

HELP = __doc__ or ""

#: A press and release closer than this (pixels) is a click, not a drag.
_CLICK = 4.0
#: Seconds between redraws while a background task runs (the bar moves).
_TICK = 0.2

#: Tessellates the model again with new settings, reporting its progress.
type Rebuild = Callable[[Settings, ProgressCallback], Scene]


@dataclass
class _State:
    camera: OrbitCamera
    edges: bool
    pmi: bool = True
    origin: bool = True
    view: int | None = None
    #: The point a left-drag orbits about (None: the camera's target).
    pivot: FloatArray | None = None
    button: int | None = None
    last: tuple[float, float] = (0.0, 0.0)
    pressed: tuple[float, float] = (0.0, 0.0)
    shots: int = 0
    shot: bool = False
    hover: Annotation | None = None
    selected: Annotation | None = None
    described: Annotation | None = None
    dirty: bool = True
    panel_open: bool = True
    section: bool = True
    flip: bool = False
    ui: UiInput = field(default_factory=UiInput)
    apply: Settings | None = None
    #: The scene being built in the background, and its settings.
    job: Job[Scene] | None = None
    job_settings: Settings | None = None
    #: Whether that job loads the file (fit the camera, open `saved_name`).
    first: bool = False
    saved_name: str | None = None


class _Live:
    """What changes when the model is tessellated again."""

    def __init__(
        self,
        ctx: Any,
        scene: Scene,
        settings: Settings,
        path: Path | None,
        messages: list[str],
        validator: Validator | None,
        folder: Path | None = None,
        notify: Callable[[], None] | None = None,
        progress: Progress | None = None,
        step_file: Path | None = None,
        clipboard: Callable[[str], None] | None = None,
    ) -> None:
        self.ctx, self.settings, self.path = ctx, settings, path
        self.step_file, self.clipboard = step_file, clipboard
        self.scene = scene
        self.validator = validator
        self.folder, self.notify = folder, notify
        self.progress = progress or Progress(notify)
        self.gpu = GpuScene(ctx, scene)
        self.picker = AnnotationPicker(self.gpu.annotations)
        self._surface: SurfacePicker | None = None
        self.panel = InfoPanel(scene, self._pages(messages))

    @property
    def surface(self) -> SurfacePicker:
        """Finds the point of the model under the cursor (made when needed)."""
        if self._surface is None:
            self._surface = SurfacePicker(self.scene.mesh())
        return self._surface

    def _pages(self, messages: list[str]) -> list[Page]:
        return default_pages(
            self.scene,
            self.settings,
            self.path,
            messages,
            self.validator,
            self.folder,
            self.notify,
            self.progress,
            self.step_file,
            self.clipboard,
        )

    @property
    def alignments(self) -> AlignmentsPage | None:
        """The Alignments page."""
        return self.panel.find(AlignmentsPage)

    @property
    def point_groups(self) -> PointGroupsPage | None:
        """The Point groups page."""
        return self.panel.find(PointGroupsPage)

    def replace(self, scene: Scene, settings: Settings, messages: list[str]) -> None:
        """Show another tessellation of the model (the same page open)."""
        shown, bar = type(self.panel.pages[self.panel.page]), self.panel.bar
        self.gpu.release()
        self.scene, self.settings = scene, settings
        self.gpu = GpuScene(self.ctx, scene)
        self.picker = AnnotationPicker(self.gpu.annotations)
        self._surface = None
        before = self.panel.find(PointsPage)
        kept = self.panel.find(AlignmentsPage)
        groups = self.panel.find(PointGroupsPage)
        self.panel = InfoPanel(scene, self._pages(messages))
        self.panel.bar = bar
        self.panel.show(shown)  # pages may have come (Validity, once loaded)
        after = self.panel.find(PointsPage)
        if before is not None and after is not None:  # keep the job
            after.job = before.job
            after.coordinates = before.coordinates
        if kept is not None:  # the alignments and the editor, on the new faces
            pages = self.panel.pages
            for i, page in enumerate(pages):
                if isinstance(page, AlignmentsPage):
                    pages[i] = kept
                elif isinstance(page, MatrixPage):
                    page.source = kept
                elif isinstance(page, PointsPage):
                    page.alignments = kept
            kept.rebuilt(scene)
        if groups is not None:  # the groups and the editor, on the new faces
            pages = self.panel.pages
            for i, page in enumerate(pages):
                if isinstance(page, PointGroupsPage):
                    pages[i] = groups
                elif isinstance(page, PointsPage):
                    page.groups = groups
            groups.rebuilt(scene)


class _Window:
    """The window's geometry.

    The menu bar on top; under it the 3D view on the left, the panel on the
    right.
    """

    def __init__(self, window: Any, live: _Live, state: _State) -> None:
        self.window, self.live, self.state = window, live, state

    @property
    def ratio(self) -> float:
        """Framebuffer pixels per window unit (2 on a Retina display)."""
        fw, _ = glfw.get_framebuffer_size(self.window)
        w, _ = glfw.get_window_size(self.window)
        return fw / w if w else 1.0

    @property
    def scale(self) -> int:
        """Font scale: 2 framebuffer pixels per font pixel at 100%."""
        sx, _ = glfw.get_window_content_scale(self.window)
        return max(1, round(2 * sx))

    def bar_height(self) -> int:
        """The menu bar's height in framebuffer pixels."""
        return bar_height(self.scale)

    def bar_units(self) -> float:
        """The menu bar's height in window units."""
        return self.bar_height() / self.ratio

    def status_height(self) -> int:
        """The status bar's height in framebuffer pixels."""
        return status_height(self.scale)

    def status_units(self) -> float:
        """The status bar's height in window units."""
        return self.status_height() / self.ratio

    def panel_width(self) -> int:
        """The panel's width in framebuffer pixels (0 when closed)."""
        if not self.state.panel_open:
            return 0
        fw, _ = glfw.get_framebuffer_size(self.window)
        return min(InfoPanel.width(self.scale), fw // 2)

    def view_size(self) -> tuple[float, float]:
        """The 3D view's size in window units."""
        w, h = glfw.get_window_size(self.window)
        return (
            w - self.panel_width() / self.ratio,
            h - self.bar_units() - self.status_units(),
        )

    def aspect(self) -> float:
        """The 3D view's aspect ratio."""
        w, h = self.view_size()
        return w / max(h, 1)

    def in_ui(self, x: float, y: float) -> bool:
        """Whether a cursor (window units) is over the GUI.

        While a menu is open everything is: a click outside it closes it.
        """
        if y < self.bar_units() or self.live.panel.bar.open is not None:
            return True
        if y >= self.bar_units() + self.view_size()[1]:
            return True  # the status bar
        return x >= self.view_size()[0] and self.panel_width() > 0


def run_viewer(
    scene: Scene | None,
    *,
    width: int = 1280,
    height: int = 960,
    camera: OrbitCamera | None = None,
    edges: bool = True,
    background: RGB = (1.0, 1.0, 1.0),
    pmi: bool = True,
    saved_view: SavedView | None = None,
    gui: bool = True,
    section: bool = True,
    flip_section: bool = False,
    settings: Settings | None = None,
    settings_path: Path | None = None,
    messages: list[str] | None = None,
    rebuild: Rebuild | None = None,
    schema_path: Path | None = None,
    output_dir: Path | None = None,
    load: Callable[[ProgressCallback], Scene] | None = None,
    name: str = "",
    saved_name: str | None = None,
    step_file: Path | None = None,
) -> None:
    """Open a window showing `scene` until it is closed.

    Args:
        scene: The scene, or None to open the window empty and `load` it.
        width: Window width.
        height: Window height.
        camera: The initial camera (fitted to the scene).
        edges: Draw B-rep edges.
        background: Clear colour.
        pmi: Draw annotations.
        saved_view: Start in this saved view (one of `scene.views`).
        gui: Show the info and controls panel (Tab toggles it).
        section: Section views cut the geometry (X toggles it).
        flip_section: They keep the other side (Shift+X toggles it).
        settings: The settings `scene` was tessellated with (the defaults if
            None).
        settings_path: The per-user settings file, where applied settings
            are saved (not saved if None).
        messages: What could not be used from that file (shown on the
            Settings page).
        rebuild: Tessellates the model again with new settings, in a
            background thread (without it, they take effect the next time
            the file is opened).
        schema_path: The AP242 MIM long form for the Validity page
            (`validity.default_schema_file()` if None).
        output_dir: Where the Operation menu writes files (the current
            directory if None).
        load: Reads and tessellates the file in a background thread (when
            `scene` is None), reporting its progress; what it raises is shown
            in the status bar.
        name: The file's name while it loads.
        saved_name: Open this saved view once `load` has loaded the scene
            (the status bar says so if the file has none of that name).
        step_file: The STEP file shown: its alignments (Coordinate Systems)
            are stored by its content, beside the settings; None: they are
            not stored.

    Raises:
        GLUnavailableError: If glfw or an OpenGL 3.3 context is unavailable.
    """
    if scene is None and load is None:
        raise ValueError("run_viewer needs a scene or a way to load one")
    if not glfw.init():
        raise GLUnavailableError("glfw could not be initialised (no display?)")
    try:
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
        glfw.window_hint(glfw.SAMPLES, 8)
        glfw.window_hint(glfw.SCALE_TO_MONITOR, True)
        shown = scene or Scene(name=name, bodies=[], stats=SceneStats())
        window = glfw.create_window(
            width, height, f"{shown.name} - step21-render", None, None
        )
        if not window:
            raise GLUnavailableError("could not open an OpenGL 3.3 window")
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        ctx = moderngl.create_context()
        awake = [True]  # background threads report until the window closes

        def wake() -> None:
            if awake[0]:
                state.dirty = True
                glfw.post_empty_event()

        progress = Progress(wake)
        validator = (
            None
            if shown.model is None
            else Validator(shown.model, schema_path, wake, progress)
        )
        live = _Live(
            ctx,
            shown,
            settings or Settings(),
            settings_path,
            list(messages or []),
            validator,
            output_dir,
            wake,
            progress,
            step_file,
            lambda text: glfw.set_clipboard_string(window, text),
        )
        overlay = UiRenderer(ctx)
        state = _State(
            camera or OrbitCamera(),
            edges,
            pmi,
            panel_open=gui,
            section=section,
            flip=flip_section,
        )
        geometry = _Window(window, live, state)
        live.gpu.fit_camera(state.camera, geometry.aspect())
        if saved_view is not None and saved_view in shown.views:
            state.view = shown.views.index(saved_view)
            saved_view.apply(state.camera, geometry.aspect(), shown.bounds())
        print(HELP.strip())
        if shown.views:
            print("saved views: " + ", ".join(v.name for v in shown.views))
        frame = _install_callbacks(geometry, ctx, overlay, background)
        _title(window, live.scene, state)
        if scene is None and load is not None:
            state.job = Job(f"Loading {name}", load, progress).start()
            state.job_settings, state.first = live.settings, True
            state.saved_name = saved_name
            glfw.set_window_title(window, f"{name} - loading... - step21-render")
        while not glfw.window_should_close(window):
            if state.job is not None and state.job.done:
                _take(geometry, state.job, schema_path)
                state.dirty = True
            if state.dirty:
                state.dirty = False
                frame()
                glfw.swap_buffers(window)
            if state.apply is not None:
                _apply(geometry, state.apply, rebuild)
                state.apply = None
                state.dirty = True
            if state.dirty:  # an action in the frame asks for another
                continue
            if progress.busy:  # redraw now and then: the status bar moves
                glfw.wait_events_timeout(_TICK)
                state.dirty = True
            else:
                glfw.wait_events()
        awake[0] = False
        overlay.release()
        live.gpu.release()
    finally:
        glfw.terminate()


def _apply(geometry: _Window, settings: Settings, rebuild: Rebuild | None) -> None:
    """Save new settings and, given `rebuild`, tessellate the model again.

    In a background thread; a later request supersedes one still running
    (whose result is dropped). Shown by `_take` when it is done.
    """
    live, state, window = geometry.live, geometry.state, geometry.window
    messages: list[str] = []
    if live.path is not None:
        try:
            save_settings(settings, live.path)
        except OSError as exc:
            messages.append(f"not saved: {exc}")
    meshes_stay = settings.same_meshes(live.settings) and state.job is None
    if rebuild is None or meshes_stay:
        messages = messages or ["Saved; used the next time a file is opened."]
        page = live.panel.find(SettingsPage)
        if page is not None:
            page.messages = messages
            if meshes_stay:
                live.settings = page.applied = settings
        return
    glfw.set_window_title(window, f"{live.scene.name} - tessellating...")
    print(f"tessellating again: {settings}")
    page = live.panel.find(SettingsPage)
    if page is not None:
        page.messages = messages

    def work(report: ProgressCallback) -> Scene:
        return rebuild(settings, report)

    state.job = Job(f"Tessellating {live.scene.name}", work, live.progress).start()
    state.job_settings, state.first = settings, False


def _take(geometry: _Window, job: Job[Scene], schema_path: Path | None) -> None:
    """Show what a finished background job built (on the window's thread)."""
    live, state, window = geometry.live, geometry.state, geometry.window
    state.job = None
    scene = job.result
    if scene is None:  # the status bar shows why
        print(f"step21-render: {job.name} failed: {job.error}")
        _title(window, live.scene, state)
        return
    settings = state.job_settings or live.settings
    messages: list[str] = []
    page = live.panel.find(SettingsPage)
    if page is not None:
        messages = page.messages
    if state.first and live.validator is None and scene.model is not None:
        live.validator = Validator(scene.model, schema_path, live.notify, live.progress)
    live.replace(scene, settings, messages)
    state.hover = state.selected = state.described = None
    if state.view is not None and state.view >= len(scene.views):
        state.view = None
    if state.first:
        state.first = False
        live.gpu.fit_camera(state.camera, geometry.aspect())
        if scene.views:
            print("saved views: " + ", ".join(v.name for v in scene.views))
        if not scene.bodies:
            live.progress.start(f"Loading {scene.name}").finish(
                "no renderable shape geometry"
            )
        if state.saved_name is not None:
            try:
                chosen = scene.view(state.saved_name)  # as the command line
            except KeyError:
                names = ", ".join(v.name for v in scene.views) or "none"
                live.progress.start(f"Saved view {state.saved_name}").finish(
                    f"the file has none of that name (it has: {names})"
                )
            else:
                state.view = scene.views.index(chosen)
                chosen.apply(state.camera, geometry.aspect(), scene.bounds())
            state.saved_name = None
    _title(window, scene, state)


def _label(a: Annotation) -> str:
    what = ", ".join(s.split("+")[-1].lower() for s in a.semantics)
    linked = "" if a.applies_to or a.datums else " (not linked to geometry)"
    return f"{a.name or '#' + str(a.step_id)}" + (f" ({what})" if what else "") + linked


def _title(window: Any, scene: Scene, state: _State) -> None:
    view = "" if state.view is None else f" [{scene.views[state.view].name}]"
    shown = state.hover or state.selected
    hover = "" if shown is None else " - " + _label(shown)
    glfw.set_window_title(window, f"{scene.name}{view}{hover} - step21-render")


def describe(a: Annotation) -> str:
    """A one-line console description of an annotation and its links."""
    h, d = a.applies_to, a.datums
    parts = [f"#{a.step_id} {a.name!r}", " / ".join(a.semantics) or "no semantics"]
    if h or d:
        parts.append(
            f"{len(h.items)} face(s)/edge(s), {len(h.lines)} curve segment(s), "
            f"{len(h.points)} point(s); datums: {len(d.items)}"
        )
    else:
        parts.append("not linked to geometry")
    return ": ".join(parts[:2]) + " - " + parts[2]


def _install_callbacks(
    geometry: _Window,
    ctx: Any,
    overlay: UiRenderer,
    background: RGB,
) -> Any:
    """Install the glfw callbacks; return the function that draws a frame."""
    window, state, live = geometry.window, geometry.state, geometry.live

    def hover(x: float, y: float) -> None:
        picked = None
        if state.pmi and not geometry.in_ui(x, y):
            w, h = geometry.view_size()
            scene = live.scene
            view = None if state.view is None else scene.views[state.view]
            top = geometry.bar_units()
            i = live.picker.pick(state.camera, w, h, x, y - top, live.gpu.shown(view))
            picked = None if i is None else live.gpu.annotations[i]
        if picked is not state.hover:
            state.hover = picked
            state.dirty = True
            # Gaps in a callout's lettering drop the pick for a moment:
            # describe an annotation once until another one is hovered.
            if picked is not None and picked is not state.described:
                state.described = picked
                print(describe(picked))
            _title(window, live.scene, state)

    def pivot(x: float, y: float) -> FloatArray | None:
        """The visible point of the model under the cursor, if any."""
        w, h = geometry.view_size()
        scene = live.scene
        region: Region = ()
        if state.section and state.view is not None:
            region = scene.views[state.view].region(flip=state.flip)
        top = geometry.bar_units()
        return live.surface.pick(state.camera, w, h, x, y - top, region)

    def pick_face(x: float, y: float) -> None:
        """Hand the face under the cursor to the page waiting for one."""
        w, h = geometry.view_size()
        region: Region = ()
        if state.section and state.view is not None:
            region = live.scene.views[state.view].region(flip=state.flip)
        top = geometry.bar_units()
        hit = live.surface.pick_triangle(state.camera, w, h, x, y - top, region)
        found = None if hit is None else face_at(live.scene, hit[0])
        page = waiting()
        if hit is None or found is None or page is None:
            print("no face there")
            return
        point = hit[1]
        page.picked(
            FacePick(
                found[0], found[1], (float(point[0]), float(point[1]), float(point[2]))
            )
        )
        state.dirty = True

    def screenshot(bottom: int, width: int, height: int) -> None:
        raw = ctx.screen.read(
            viewport=(0, bottom, width, height), components=3, alignment=1
        )
        image = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)[::-1]
        stem = Path(live.scene.name).stem or "step21-render"
        while True:  # the next number not taken (an earlier session's shots stay)
            state.shots += 1
            path = Path(f"{stem}-{state.shots}.png")
            try:
                write_png(path, np.ascontiguousarray(image), exclusive=True)
            except FileExistsError:
                continue
            except OSError as exc:
                print(f"screenshot not saved: {exc}")
                return
            break
        print(f"saved {path}")

    def act(action: str, value: object) -> None:
        """Do what a key or the panel asked for."""
        scene, gpu = live.scene, live.gpu
        if action == "edges":
            state.edges = bool(value)
        elif action == "pmi":
            state.pmi = bool(value)
            hover(*glfw.get_cursor_pos(window))
        elif action == "origin":
            state.origin = bool(value)
        elif action == "ortho":
            state.camera.orthographic = bool(value)
        elif action == "section":
            state.section = bool(value)
        elif action == "flip":
            state.flip = bool(value)
        elif action == "view" and isinstance(value, str):
            state.camera.set_view(value)
        elif action == "fit":
            gpu.fit_camera(state.camera, geometry.aspect())
        elif action == "saved":
            state.view = value if isinstance(value, int) else None
            if state.view is None:
                state.camera.roll = 0.0
                gpu.fit_camera(state.camera, geometry.aspect())
                print("all PMI (default visibility)")
            else:
                chosen = scene.views[state.view]
                chosen.apply(state.camera, geometry.aspect(), scene.bounds())
                print(f"saved view {chosen.name}")
            hover(*glfw.get_cursor_pos(window))
        elif action == "select":
            state.selected = value if isinstance(value, Annotation) else None
            if state.selected is not None and state.selected is not state.described:
                state.described = state.selected
                print(describe(state.selected))
        elif action == "screenshot":
            state.shot = True
        elif action == "panel":
            state.panel_open = bool(value)
            ui_mouse(*glfw.get_cursor_pos(window))
        elif action == "settings" and isinstance(value, Settings):
            state.apply = value
        state.dirty = True
        _title(window, live.scene, state)

    def open_page() -> object | None:
        panel = live.panel
        return panel.pages[panel.page] if state.panel_open else None

    def picking_pages() -> list[AlignmentsPage | PointGroupsPage]:
        return [p for p in (live.alignments, live.point_groups) if p is not None]

    def waiting() -> AlignmentsPage | PointGroupsPage | None:
        """The page waiting for a face (a click in the view picks one).

        Only while that page is open: leaving it ends pick mode, so clicks
        select annotations again.
        """
        found = None
        for page in picking_pages():
            if not page.waiting:
                continue
            if open_page() is page:
                found = page
            else:
                page.cancel_pick()
        return found

    def editing() -> str | None:
        """What is being edited (an alignment or a point group), if anything."""
        page = live.alignments
        if page is not None and page.editing is not None:
            return "an alignment"
        groups = live.point_groups
        if groups is not None and groups.editing is not None:
            return "a point group"
        return None

    def shown_alignment() -> Solved | None:
        """The alignment the open Coordinate Systems page shows, if any."""
        page = open_page()
        if isinstance(page, (AlignmentsPage, MatrixPage)):
            return page.shown()
        return None

    def taken_faces() -> list[tuple[int, int]]:
        page = open_page()
        if not isinstance(page, PointGroupsPage) or page.editing is None:
            return []
        return page.taken()

    def picked_faces() -> list[tuple[int, int]]:
        page = open_page()
        if not isinstance(page, (AlignmentsPage, PointGroupsPage)):
            return []
        return page.faces()

    def frame() -> None:
        fw, fh = glfw.get_framebuffer_size(window)
        mh, sh = geometry.bar_height(), geometry.status_height()
        if fw == 0 or fh <= mh + sh:
            return
        pw = geometry.panel_width()
        vh = fh - mh - sh  # the 3D view, between the menu and status bars
        scene, panel = live.scene, live.panel
        ctx.screen.use()
        ctx.viewport = (0, 0, fw, fh)
        ctx.clear(*background, 1.0, depth=1.0)
        ctx.viewport = (0, sh, fw - pw, vh)  # OpenGL counts from the bottom
        live.gpu.draw(
            state.camera,
            (fw - pw) / vh,
            edges=state.edges,
            pmi=state.pmi,
            view=None if state.view is None else scene.views[state.view],
            background=background,
            highlight=state.hover or state.selected,
            section=state.section,
            flip_section=state.flip,
            origin=state.origin,
            alignment=shown_alignment(),
            picked_faces=picked_faces(),
            taken_faces=taken_faces(),
        )
        if state.shot:  # the 3D view only, before the GUI covers anything
            state.shot = False
            screenshot(sh, fw - pw, vh)
        # The menu bar takes the input first (its list may cover the panel)
        # and is drawn last (on top). Each frame consumes a copy of the input.
        inp = replace(state.ui)
        menu_ui = Ui(inp, geometry.scale)
        if panel.build_menu(menu_ui, Rect(0, 0, fw, mh)) and not state.panel_open:
            state.panel_open = True
            state.dirty = True  # the panel's width changes the 3D view
        actions = []
        if pw:
            ui = Ui(inp, geometry.scale)
            actions = panel.build(
                ui,
                Rect(fw - pw, mh, pw, vh),
                ViewState(
                    edges=state.edges,
                    pmi=state.pmi,
                    origin=state.origin,
                    ortho=state.camera.orthographic,
                    saved=state.view,
                    selected=state.selected,
                    hover=state.hover,
                    section=state.section,
                    flip=state.flip,
                ),
            )
            overlay.draw(ui.vertices(), fw, fh, ui.font)
            if panel.redraw:
                state.dirty = True
        status_ui = Ui(UiInput(), geometry.scale)  # takes no input
        running, last = live.progress.snapshot()
        build_status(
            status_ui, Rect(0, fh - sh, fw, sh), running, last, live.progress.clock()
        )
        overlay.draw(status_ui.vertices(), fw, fh, status_ui.font)
        overlay.draw(menu_ui.vertices(), fw, fh, menu_ui.font)
        if state.ui.clicked and not inp.clicked:  # a menu opened or closed
            state.dirty = True
        state.ui.clicked, state.ui.scroll = False, 0.0
        state.ui.chars, state.ui.keys = "", ()
        for action, value in actions:
            act(action, value)

    def ui_mouse(x: float, y: float) -> None:
        r = geometry.ratio
        state.ui.mouse = (x * r, y * r) if geometry.in_ui(x, y) else None

    def on_button(_w: Any, button: int, action: int, _mods: int) -> None:
        x, y = glfw.get_cursor_pos(window)
        if action == glfw.PRESS and state.button is None and geometry.in_ui(x, y):
            if button == glfw.MOUSE_BUTTON_LEFT or live.panel.bar.open is not None:
                ui_mouse(x, y)
                state.ui.clicked = True
                state.ui.down = button == glfw.MOUSE_BUTTON_LEFT
                state.dirty = True
            return
        if action == glfw.RELEASE and state.ui.down:  # a drag in the GUI ends
            state.ui.down = False
            ui_mouse(x, y)
            state.dirty = True
            return
        if action == glfw.PRESS and live.panel.wants_keys:
            # A click in the 3D view ends typing in a field, as a click
            # elsewhere in the panel does.
            state.ui.keys += ("enter",)
            state.dirty = True
        if action == glfw.PRESS:
            state.button = button
            state.pressed = (x, y)
            if button == glfw.MOUSE_BUTTON_LEFT:
                state.pivot = pivot(x, y)
        elif state.button is not None:
            moved = abs(x - state.pressed[0]) + abs(y - state.pressed[1])
            if state.button == glfw.MOUSE_BUTTON_LEFT and moved < _CLICK:
                if waiting() is not None:
                    pick_face(x, y)
                else:
                    hover(x, y)
                    act("select", state.hover)
                    live.panel.reveal(state.hover)
            state.button = None
        state.last = (x, y)

    def on_move(_w: Any, x: float, y: float) -> None:
        dx, dy = x - state.last[0], y - state.last[1]
        state.last = (x, y)
        if state.button == glfw.MOUSE_BUTTON_LEFT:
            camera = state.camera
            # Upside down (over a pole) Z points down: turn the other way so
            # the model follows the mouse.
            turn = 0.4 * dx if camera.upside_down() else -0.4 * dx
            camera.orbit(turn, 0.4 * dy, state.pivot)
            camera.enclose(*live.gpu.bounds)
            state.dirty = True
        elif state.button in (glfw.MOUSE_BUTTON_RIGHT, glfw.MOUSE_BUTTON_MIDDLE):
            _, h = geometry.view_size()
            state.camera.pan(dx / max(h, 1), -dy / max(h, 1))
            state.camera.enclose(*live.gpu.bounds)
            state.dirty = True
        elif state.ui.down:  # dragging a slider: follow the cursor anywhere
            r = geometry.ratio
            state.ui.mouse = (x * r, y * r)
            state.dirty = True
        else:
            before = state.ui.mouse
            ui_mouse(x, y)
            if state.ui.mouse is not None or before is not None:
                state.dirty = True  # hover effects in the GUI
            hover(x, y)

    def on_scroll(_w: Any, _x: float, y: float) -> None:
        cx, cy = glfw.get_cursor_pos(window)
        if geometry.in_ui(cx, cy):
            ui_mouse(cx, cy)
            state.ui.scroll += y
        else:
            state.camera.zoom(0.88**y)
        state.dirty = True

    def on_char(_w: Any, codepoint: int) -> None:
        if live.panel.wants_keys:
            state.ui.chars += chr(codepoint)
            state.dirty = True

    def on_key(_w: Any, key: int, _code: int, action: int, mods: int) -> None:
        if live.panel.wants_keys:  # a text field has the keyboard
            if action in (glfw.PRESS, glfw.REPEAT) and key in _EDIT_KEYS:
                state.ui.keys += (_EDIT_KEYS[key],)
                state.dirty = True
            return
        if action != glfw.PRESS:
            return
        scene = live.scene
        if key == glfw.KEY_ESCAPE and live.panel.bar.open is not None:
            live.panel.bar.open = None
            ui_mouse(*glfw.get_cursor_pos(window))
            state.dirty = True
        elif key == glfw.KEY_ESCAPE and (picking := waiting()) is not None:
            picking.cancel_pick()
            state.dirty = True
        elif key == glfw.KEY_ESCAPE and (what := editing()) is not None:
            # Esc would quit and lose what is being built.
            print(f"{what} is being edited: Save or Cancel it (Q quits)")
        elif key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
            glfw.set_window_should_close(window, True)
        elif key in _VIEW_KEYS:
            act("view", _VIEW_KEYS[key])
        elif key == glfw.KEY_F:
            act("fit", None)
        elif key == glfw.KEY_E:
            act("edges", not state.edges)
        elif key == glfw.KEY_O:
            act("ortho", not state.camera.orthographic)
        elif key == glfw.KEY_P:
            act("pmi", not state.pmi)
        elif key == glfw.KEY_A:
            act("origin", not state.origin)
        elif key == glfw.KEY_V and scene.views:
            # Cycle: view 0 .. view n-1, then None (all default PMI).
            n = len(scene.views)
            order: list[int | None] = [*range(n), None]
            step = -1 if mods & glfw.MOD_SHIFT else 1
            act("saved", order[(order.index(state.view) + step) % (n + 1)])
        elif key == glfw.KEY_X:
            if mods & glfw.MOD_SHIFT:
                act("flip", not state.flip)
            else:
                act("section", not state.section)
        elif key == glfw.KEY_S:
            act("screenshot", None)
        elif key == glfw.KEY_TAB:
            act("panel", not state.panel_open)

    def on_refresh(_w: Any) -> None:
        # Windows blocks the loop while a window is resized: draw from here.
        frame()
        glfw.swap_buffers(window)

    def on_resize(_w: Any, _width: int, _height: int) -> None:
        state.dirty = True

    glfw.set_mouse_button_callback(window, on_button)
    glfw.set_cursor_pos_callback(window, on_move)
    glfw.set_scroll_callback(window, on_scroll)
    glfw.set_key_callback(window, on_key)
    glfw.set_char_callback(window, on_char)
    glfw.set_window_refresh_callback(window, on_refresh)
    glfw.set_framebuffer_size_callback(window, on_resize)
    return frame
