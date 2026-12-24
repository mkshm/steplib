"""Command line: `step21-render part.stp [-o image.png] [options]`.

Without `-o` the model opens in an interactive window; with `-o` it is
rendered offscreen to a PNG. `--stats` only tessellates and prints statistics
(no OpenGL needed). `--classify X,Y,Z` (repeatable) says whether each point
is inside the material of the B-rep solids, outside, on a boundary or
unknown, and exits (no OpenGL needed either). The window has a menu bar
(STEP Info, Settings) whose pages open in a panel on its right (closed at
first with `--no-gui`). Graphical PMI is drawn unless `--no-pmi`;
`--saved-view` starts in one of the file's saved views (its camera and its
annotations).

Tessellation accuracy and the watertight tolerance come from the per-user
settings file (`settings.config_path()`), read at start and created with the
defaults if missing; `--quality` overrides its accuracy for one run.

Exit status: 0 on success, 1 when nothing renderable was found or OpenGL is
unavailable, 2 when the file cannot be read or parsed.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import step21

from . import __version__
from .cache import MeshCache
from .camera import VIEWS, OrbitCamera
from .errors import GLUnavailableError
from .mesh import RGB
from .pmi import SavedView
from .png import write_png
from .scene import DEFAULT_COLOR, ProgressCallback, Scene, build_scene, read_model
from .settings import Settings, config_path, load_settings
from .short_names import read_short_names

#: Bytes `_not_part21` reads from the start of a file.
_PEEK = 4096


def _size(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", text)
    if not match or int(match[1]) == 0 or int(match[2]) == 0:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT, got {text!r}")
    return int(match[1]), int(match[2])


def _point(text: str) -> tuple[float, float, float]:
    parts = re.split(r"[\s,;]+", text.strip())
    try:
        values = tuple(float(v) for v in parts)
    except ValueError:
        values = ()
    if len(values) != 3 or not all(np.isfinite(values)):
        raise argparse.ArgumentTypeError(f"expected X,Y,Z, got {text!r}")
    return values[0], values[1], values[2]


def _colour(text: str) -> RGB:
    match = re.fullmatch(r"#?([0-9a-fA-F]{6})", text.strip())
    if not match:
        raise argparse.ArgumentTypeError(
            f"expected a hex colour like #ffffff, got {text!r}"
        )
    value = int(match[1], 16)
    return ((value >> 16) / 255.0, ((value >> 8) & 255) / 255.0, (value & 255) / 255.0)


#: Extensions of STEP files (Part 21 text, zipped, Part 28 XML): never written.
STEP_SUFFIXES = frozenset({".stp", ".step", ".p21", ".stpz", ".stpx"})


def output_refusal(output: str, source: str) -> str | None:
    """Why `-o output` must not be written, or `None` when it may be.

    STEP files are read-only for this program, so the PNG may not replace the
    file being rendered (also through a link), a file with a STEP extension,
    or an existing file whose content is a STEP exchange structure.

    Args:
        output: The `-o` path.
        source: The STEP file being rendered.

    Returns:
        The reason, worded for an error message, or `None`.
    """
    out = Path(output)
    if out.suffix.lower() in STEP_SUFFIXES:
        return f"{output} has a STEP file extension"
    try:
        same = out.resolve() == Path(source).resolve() or (
            out.exists() and os.path.samefile(out, source)
        )
    except OSError:  # the source is missing: load reports that
        same = False
    if same:
        return f"{output} is the STEP file being rendered"
    try:
        with out.open("rb") as fh:
            head = fh.read(64)
    except OSError:  # missing (the usual case) or unreadable: not a STEP file
        return None
    if head.removeprefix(b"\xef\xbb\xbf").lstrip().startswith(b"ISO-10303-21"):
        return f"{output} is a STEP file"
    return None


def build_parser() -> argparse.ArgumentParser:
    """The argument parser."""
    p = argparse.ArgumentParser(
        prog="step21-render",
        description="Render the shape geometry of a STEP (ISO 10303-21) file "
        "with OpenGL.",
    )
    p.add_argument("file", help="STEP file (.stp/.step)")
    p.add_argument(
        "-o",
        "--output",
        help="write a PNG instead of opening a window (never over a STEP file)",
    )
    p.add_argument(
        "--size",
        type=_size,
        default=(1600, 1200),
        metavar="WxH",
        help="image or window size (default 1600x1200)",
    )
    p.add_argument("--view", choices=sorted(VIEWS), default="iso", help="initial view")
    p.add_argument(
        "--azimuth", type=float, help="camera azimuth in degrees (overrides --view)"
    )
    p.add_argument("--elevation", type=float, help="camera elevation in degrees")
    p.add_argument("--ortho", action="store_true", help="orthographic projection")
    p.add_argument("--no-edges", action="store_true", help="do not draw B-rep edges")
    p.add_argument(
        "--origin",
        action="store_true",
        help="draw the file's origin as arrows along +X, +Y, +Z (in a PNG; the "
        "window shows it until A is pressed)",
    )
    p.add_argument(
        "--no-pmi", action="store_true", help="do not draw graphical PMI (annotations)"
    )
    p.add_argument(
        "--saved-view",
        metavar="NAME",
        help="start in this saved view of the file (see --stats for the names)",
    )
    p.add_argument(
        "--no-section",
        action="store_true",
        help="do not cut the geometry in a saved view that is a section",
    )
    p.add_argument(
        "--flip-section",
        action="store_true",
        help="keep the other side of a section (some files write it reversed)",
    )
    p.add_argument(
        "--no-gui",
        action="store_true",
        help="start with the info and controls panel hidden (Tab shows it)",
    )
    p.add_argument(
        "--background", type=_colour, default=(1.0, 1.0, 1.0), metavar="#RRGGBB"
    )
    p.add_argument(
        "--color",
        type=_colour,
        default=DEFAULT_COLOR,
        metavar="#RRGGBB",
        help="colour for unstyled geometry",
    )
    p.add_argument(
        "--quality",
        choices=("draft", "normal", "fine"),
        help="tessellation accuracy (default: the settings file's)",
    )
    p.add_argument(
        "--show-hidden",
        action="store_true",
        help="also draw items marked invisible (e.g. supplemental geometry)",
    )
    p.add_argument(
        "--short-names",
        metavar="FILE",
        help="ISO's short-names.txt, for files that abbreviate entity names",
    )
    p.add_argument(
        "--schema",
        metavar="FILE",
        help="AP242 MIM long form for the Validity page (default: the "
        "repository's docs/mim_lf.exp, if present)",
    )
    p.add_argument(
        "--stats",
        action="store_true",
        help="print tessellation statistics and exit (no OpenGL needed)",
    )
    p.add_argument(
        "--classify",
        metavar="X,Y,Z",
        type=_point,
        action="append",
        help="say whether a point (model units) is inside the material of the "
        "B-rep solids, outside, on a boundary or unknown, and exit (repeatable; "
        "no OpenGL needed)",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def format_stats(scene: Scene) -> str:
    """A human-readable summary of a scene."""
    s, g = scene.stats, scene.geometry
    mesh = scene.mesh()
    lo, hi = scene.bounds()
    kinds = ", ".join(sorted({b.kind for b in scene.bodies}))
    unit = f"{scene.length_unit:g} mm" if scene.length_unit else "unknown"
    lines = [
        f"file:        {scene.name}",
        f"bodies:      {len(scene.bodies)}" + (f" ({kinds})" if kinds else ""),
        f"faces:       {s.faces} ({s.fallback_faces} fallback, "
        f"{s.failed_faces} failed)",
        f"topology:    {g.faces} faces, {g.edges} edges, {g.vertices} vertices",
        "surfaces:    "
        + (", ".join(f"{k} {n}" for k, n in g.surfaces.most_common()) or "(none)"),
        f"triangles:   {mesh.triangle_count} ({mesh.vertex_count} mesh vertices)",
        f"edges:       {len(scene.edges())} segments",
        f"bounds:      {np.array2string(lo, precision=4)} .. "
        f"{np.array2string(hi, precision=4)}",
        f"unit:        {unit}",
        f"hidden:      {s.hidden_items} item(s) skipped",
        f"pmi:         {s.annotations} annotation(s), "
        f"{s.hidden_annotations} hidden by default, "
        f"{s.linked_annotations} linked to geometry",
        "views:       " + (", ".join(v.name for v in scene.views) or "(none)"),
        f"sewn:        {s.sewn_solids} boolean operand(s) sewn by position"
        + (f" (widest gap {s.sewn_gap:.0e} of size)" if s.sewn_solids else "")
        + (f", {s.unsewn_solids} not watertight" if s.unsewn_solids else ""),
        f"time:        {s.seconds:.2f} s",
    ]
    if s.cache:
        lines.append(f"mesh cache:  {s.cache}")
    if s.unsupported:
        lines.append(
            "unsupported: "
            + ", ".join(f"{k} x{v}" for k, v in s.unsupported.most_common())
        )
    return "\n".join(lines)


def classify_points(scene: Scene, points: Sequence[tuple[float, float, float]]) -> int:
    """Print where each point is relative to the scene's material.

    Returns:
        The exit status: 0, or 1 when the scene has no B-rep solid.
    """
    from .material import MaterialClassifier

    classifier = MaterialClassifier(scene)
    if not classifier.solids:
        skipped = ", ".join(sorted(classifier.skipped)) or "nothing drawn"
        print(
            f"step21-render: no B-rep solid to classify against ({skipped})",
            file=sys.stderr,
        )
        return 1
    for point in points:
        result = classifier.classify(point)
        names = ", ".join(
            f"{scene.bodies[i].name or '#' + str(scene.bodies[i].step_id)}"
            for i in result.bodies
        )
        coords = " ".join(f"{c:g}" for c in point)
        print(f"{coords}: {result.state}" + (f" ({names})" if names else ""))
    for reason, count in sorted(classifier.failed.items()):
        print(f"step21-render: {count} face(s) not read: {reason}", file=sys.stderr)
    return 0


def _camera(args: argparse.Namespace) -> OrbitCamera:
    camera = OrbitCamera(orthographic=args.ortho)
    camera.set_view(args.view)
    if args.azimuth is not None:
        camera.azimuth = args.azimuth
    if args.elevation is not None:
        camera.elevation = (args.elevation + 180.0) % 360.0 - 180.0
    return camera


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: Arguments (default `sys.argv[1:]`).

    Returns:
        The exit status.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.output is not None:
        refusal = output_refusal(args.output, args.file)
        if refusal is not None:  # STEP files are read-only: exits with status 2
            parser.error(f"will not write the PNG: {refusal}")
    settings, messages = load_settings()
    for message in messages:
        print(f"step21-render: {message}", file=sys.stderr)
    if args.quality is not None:
        settings = settings.with_quality(args.quality)
    name = os.path.basename(args.file)
    # The file and its contents, once read (by any thread).
    read: list[tuple[step21.StepModel, bytes]] = []

    def tessellate(chosen: Settings, progress: ProgressCallback | None = None) -> Scene:
        if not read:
            if progress is not None:
                progress(None, "reading")
            read.append(read_model(args.file))
        model, contents = read[0]
        return build_scene(
            model,
            name=name,
            settings=chosen,
            show_hidden=args.show_hidden,
            default_color=args.color,
            pmi=not args.no_pmi or args.saved_view is not None,
            short_names=short_names,
            progress=progress,
            cache=MeshCache(contents) if chosen.cache_meshes else None,
        )

    try:
        short_names = read_short_names(args.short_names)
    except OSError as exc:
        print(f"step21-render: cannot read {args.short_names}: {exc}", file=sys.stderr)
        return 2
    if not (args.output or args.stats or args.classify):
        # Say so now, not in a window: the file is read in a thread, and its
        # errors go to the status bar.
        problem = _not_part21(args.file)
        if problem:
            print(f"step21-render: cannot read {args.file}: {problem}", file=sys.stderr)
            return 2
        return _view(args, settings, messages, tessellate)  # pragma: no cover
    try:
        scene = tessellate(settings)
    except (OSError, step21.StepError) as exc:
        print(f"step21-render: cannot read {args.file}: {exc}", file=sys.stderr)
        return 2
    saved: SavedView | None = None
    if args.saved_view is not None:
        try:
            saved = scene.view(args.saved_view)
        except KeyError:
            names = ", ".join(v.name for v in scene.views) or "none"
            print(
                f"step21-render: no saved view {args.saved_view!r} "
                f"(the file has: {names})",
                file=sys.stderr,
            )
            return 1
    if args.stats:
        print(format_stats(scene))
        if not args.classify:
            return 0 if scene.bodies else 1
    if args.classify:
        return classify_points(scene, args.classify)
    if not scene.bodies:
        print(
            f"step21-render: no renderable shape geometry in {args.file}",
            file=sys.stderr,
        )
        return 1
    width, height = args.size
    camera = _camera(args)
    try:
        if args.output:
            from .render import OffscreenRenderer

            renderer = OffscreenRenderer()
            try:
                if saved is not None:
                    saved.apply(camera, width / height, scene.bounds())
                else:
                    lo, hi = scene.bounds()
                    camera.fit(lo, hi, width / height)
                image = renderer.render(
                    scene,
                    width=width,
                    height=height,
                    camera=camera,
                    edges=not args.no_edges,
                    background=args.background,
                    pmi=not args.no_pmi,
                    saved_view=saved,
                    section=not args.no_section,
                    flip_section=args.flip_section,
                    origin=args.origin,
                )
            finally:
                renderer.release()
            write_png(args.output, image)
            print(f"wrote {args.output} ({width}x{height})")
    except GLUnavailableError as exc:
        print(f"step21-render: {exc}", file=sys.stderr)
        return 1
    return 0


def _not_part21(path: str) -> str:
    """Why `path` is no ISO 10303-21 file at a glance ("" if it may be one).

    It must open, and its start (comments may come first) must name the
    standard; the rest is for the parser to judge.
    """
    try:
        with open(path, "rb") as file:
            start = file.read(_PEEK)
    except OSError as exc:
        return str(exc)
    if b"ISO-10303-21" not in start:
        return "not an ISO 10303-21 (STEP) file"
    return ""


def _view(
    args: argparse.Namespace,
    settings: Settings,
    messages: list[str],
    tessellate: Callable[[Settings, ProgressCallback | None], Scene],
) -> int:  # pragma: no cover - needs a display and a person at it
    """Open the viewer at once; it reads the file in a background thread."""
    from .viewer import run_viewer

    width, height = args.size
    try:
        run_viewer(
            None,
            width=width,
            height=height,
            camera=_camera(args),
            edges=not args.no_edges,
            background=args.background,
            pmi=not args.no_pmi,
            gui=not args.no_gui,
            section=not args.no_section,
            flip_section=args.flip_section,
            settings=settings,
            settings_path=config_path(),
            messages=messages,
            rebuild=tessellate,
            schema_path=Path(args.schema) if args.schema else None,
            output_dir=Path(args.file).resolve().parent,
            load=lambda report: tessellate(settings, report),
            name=os.path.basename(args.file),
            saved_name=args.saved_view,
            step_file=Path(args.file),
        )
    except GLUnavailableError as exc:
        print(f"step21-render: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    sys.exit(main())
