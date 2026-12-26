"""OpenGL 3.3 drawing (moderngl): shared GPU scene + offscreen rendering."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any, cast

import moderngl
import numpy as np
from numpy.typing import NDArray

from .alignment import Solved
from .camera import OrbitCamera
from .errors import GLUnavailableError, RenderError
from .geometry import FloatArray
from .mesh import RGB
from .pmi import Annotation, Highlight, SavedView
from .scene import Scene
from .section import MAX_PLANES, Plane, Region, cross_section

_CLIP = """
uniform int u_clip_count;
uniform vec4 u_clip[32];
uniform int u_clause[32];
uniform int u_plane[32];
uniform int u_cap;
in vec3 v_position;
// Is p in the section's region? Plane `forced` counts as having p on its
// positive side or not, as told.
bool kept(vec3 p, int forced, bool told) {
    bool found = u_clip_count == 0;
    for (int i = 0; i < u_clip_count; i++) {
        if (i > 0 && u_clause[i] != u_clause[i - 1]) {
            if (!found) return false;
            found = false;
        }
        found = found || (u_plane[i] == forced
                          ? told : dot(u_clip[i], vec4(p, 1.0)) >= 0.0);
    }
    return found;
}
// Faces and edges are drawn inside the region; the cap of a plane (u_cap)
// only where that plane is the region's boundary.
bool clipped(vec3 p) {
    if (u_cap < 0) return !kept(p, -1, false);
    return !kept(p, u_cap, true) || kept(p, u_cap, false);
}
"""

_MESH_VS = """
#version 330
uniform mat4 u_view;
uniform mat4 u_proj;
in vec3 in_position;
in vec3 in_normal;
in vec3 in_color;
out vec3 v_normal;
out vec3 v_color;
out vec3 v_view_pos;
out vec3 v_position;
void main() {
    v_position = in_position;
    vec4 p = u_view * vec4(in_position, 1.0);
    v_view_pos = p.xyz;
    v_normal = mat3(u_view) * in_normal;
    v_color = in_color;
    gl_Position = u_proj * p;
}
"""

_MESH_FS = (
    "#version 330"
    + _CLIP
    + """
uniform bool u_ortho;
uniform vec4 u_tint;
in vec3 v_normal;
in vec3 v_color;
in vec3 v_view_pos;
out vec4 f_color;
void main() {
    if (clipped(v_position)) discard;
    vec3 v = u_ortho ? vec3(0.0, 0.0, 1.0) : normalize(-v_view_pos);
    float len = length(v_normal);
    vec3 n = len > 1e-6 ? v_normal / len : v;
    if (dot(n, v) < 0.0) n = -n;  // two-sided lighting
    vec3 key = normalize(vec3(0.35, 0.55, 1.0));
    vec3 fill = normalize(vec3(-0.7, -0.3, 0.45));
    float diffuse = 0.50 * max(dot(n, key), 0.0) + 0.20 * max(dot(n, fill), 0.0);
    float spec = 0.12 * pow(max(dot(n, normalize(key + v)), 0.0), 40.0);
    vec3 base = mix(v_color, u_tint.rgb, u_tint.a);
    f_color = vec4(min(base * (0.26 + diffuse) + vec3(spec), vec3(1.0)), 1.0);
}
"""
)

_LINE_VS = """
#version 330
uniform mat4 u_view;
uniform mat4 u_proj;
in vec3 in_position;
out vec3 v_position;
void main() {
    v_position = in_position;
    gl_Position = u_proj * u_view * vec4(in_position, 1.0);
}
"""

_LINE_FS = (
    "#version 330"
    + _CLIP
    + """
uniform vec3 u_color;
out vec4 f_color;
void main() {
    if (clipped(v_position)) discard;
    f_color = vec4(u_color, 1.0);
}
"""
)


_PMI_VS = """
#version 330
uniform mat4 u_view;
uniform mat4 u_proj;
in vec3 in_position;
in vec3 in_color;
out vec3 v_color;
out vec3 v_position;
void main() {
    v_color = in_color;
    v_position = in_position;
    gl_Position = u_proj * u_view * vec4(in_position, 1.0);
}
"""

# A colour that would vanish against the background (white PMI is common:
# CAD systems draw it on a dark background) becomes black or white.
_PMI_FS = (
    "#version 330"
    + _CLIP
    + """
uniform vec3 u_background;
uniform vec4 u_override;
in vec3 v_color;
out vec4 f_color;
void main() {
    if (clipped(v_position)) discard;
    vec3 c = mix(v_color, u_override.rgb, u_override.a);
    if (distance(c, u_background) < 0.3) {
        float luma = dot(u_background, vec3(0.299, 0.587, 0.114));
        c = luma > 0.5 ? vec3(0.0) : vec3(1.0);
    }
    f_color = vec4(c, 1.0);
}
"""
)

# The faces a section cuts open: flat, hatched on screen.
_CAP_FS = (
    "#version 330"
    + _CLIP
    + """
in vec3 v_color;
out vec4 f_color;
void main() {
    if (clipped(v_position)) discard;
    float stripe = abs(fract((gl_FragCoord.x - gl_FragCoord.y) / 12.0) - 0.5) * 12.0;
    f_color = vec4(v_color * mix(0.35, 0.95, smoothstep(0.4, 1.2, stripe)), 1.0);
}
"""
)


def _ranges(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge `(first, count)` spans that follow each other."""
    out: list[tuple[int, int]] = []
    for first, count in spans:
        if not count:
            continue
        if out and out[-1][0] + out[-1][1] == first:
            out[-1] = (out[-1][0], out[-1][1] + count)
        else:
            out.append((first, count))
    return out


#: Colour of the geometry a highlighted annotation applies to.
HIGHLIGHT_COLOR: RGB = (1.0, 0.45, 0.0)
#: Colour of its datum features.
DATUM_COLOR: RGB = (0.0, 0.65, 0.3)


def _mat(matrix: FloatArray) -> bytes:
    """Column-major float32 bytes for a GLSL `mat4` uniform."""
    return np.ascontiguousarray(matrix.T, dtype=np.float32).tobytes()


GL_BACKEND_ENV = "STEP21_RENDER_GL_BACKEND"


def create_offscreen_context() -> Any:
    """Create a windowless OpenGL 3.3 context.

    The environment variable `STEP21_RENDER_GL_BACKEND` names a moderngl
    standalone backend (e.g. `egl`, headless: no display needed); unset, the
    platform default is used. The tests set it to `egl`.

    Raises:
        GLUnavailableError: If no context can be created (no GPU/driver).
    """
    backend = os.environ.get(GL_BACKEND_ENV)
    try:
        if backend:
            # moderngl's stub types each `**settings` value as a dict.
            return moderngl.create_standalone_context(require=330, backend=backend)  # type: ignore[arg-type]
        return moderngl.create_standalone_context(require=330)
    except Exception as exc:  # moderngl raises plain Exception subclasses
        raise GLUnavailableError(f"cannot create an OpenGL 3.3 context: {exc}") from exc


#: Colour of the faces an alignment step picked.
PICKED_COLOR: RGB = (0.15, 0.75, 0.85)
#: Faces another point group holds (dimmer, so the group being edited stands out).
TAKEN_COLOR: RGB = (0.55, 0.45, 0.75)

#: The colours of the origin's X, Y and Z arrows.
AXIS_COLORS: tuple[RGB, RGB, RGB] = (
    (0.85, 0.12, 0.12),
    (0.10, 0.60, 0.16),
    (0.12, 0.30, 0.90),
)

#: Stroke letters for the arrows' labels: segments in a [-1, 1] square.
_LETTERS: dict[str, tuple[tuple[tuple[float, float], tuple[float, float]], ...]] = {
    "X": (((-1.0, -1.0), (1.0, 1.0)), ((-1.0, 1.0), (1.0, -1.0))),
    "Y": (
        ((-1.0, 1.0), (0.0, 0.0)),
        ((1.0, 1.0), (0.0, 0.0)),
        ((0.0, 0.0), (0.0, -1.0)),
    ),
    "Z": (
        ((-1.0, 1.0), (1.0, 1.0)),
        ((1.0, 1.0), (-1.0, -1.0)),
        ((-1.0, -1.0), (1.0, -1.0)),
    ),
}

_SIDES = 16


def alignment_colors() -> tuple[RGB, RGB, RGB]:
    """An alignment's axis colours: the origin's, halfway to white."""
    r, g, b = (tuple((c + 1.0) / 2.0 for c in rgb) for rgb in AXIS_COLORS)
    return (r[0], r[1], r[2]), (g[0], g[1], g[2]), (b[0], b[1], b[2])


def origin_arrows(
    length: float,
    axes: FloatArray | None = None,
    colors: Sequence[RGB] = AXIS_COLORS,
) -> FloatArray:
    """Triangles of three arrows from the origin along three axes.

    Args:
        length: Each arrow's length.
        axes: The unit axes as rows (default +X, +Y, +Z).
        colors: Their colours.

    Returns:
        `(position, colour)` rows (n, 6), three per triangle: for each axis
        a thin shaft and a cone, `length` long in all.
    """
    angles = np.linspace(0.0, 2.0 * np.pi, _SIDES + 1)
    ring = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # (sides+1, 2)
    shaft, head, base = 0.02 * length, 0.07 * length, 0.75 * length
    rows = []
    rows_of = np.eye(3) if axes is None else np.asarray(axes, dtype=np.float64)
    for axis, colour in zip(rows_of, colors, strict=True):
        u = np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))])
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)  # u, v: perpendicular to the axis
        circle = ring[:, :1] * u + ring[:, 1:] * v  # (sides+1, 3)
        a, b = circle[:-1], circle[1:]
        tris = []
        for r0, z0, r1, z1 in ((shaft, 0.0, shaft, base), (head, base, 0.0, length)):
            p0, p1 = r0 * a + z0 * axis, r0 * b + z0 * axis
            q0, q1 = r1 * a + z1 * axis, r1 * b + z1 * axis
            tris += [np.stack([p0, p1, q1], 1), np.stack([p0, q1, q0], 1)]
        centre = np.tile(base * axis, (_SIDES, 1))
        tris.append(
            np.stack([centre, head * b + base * axis, head * a + base * axis], 1)
        )
        pts = np.concatenate(tris).reshape(-1, 3)
        rows.append(np.hstack([pts, np.tile(colour, (len(pts), 1))]))
    return np.concatenate(rows)


#: A prime after a letter (an alignment's X', Y', Z'): a short stroke.
_PRIME = (((1.6, 1.4), (1.4, 0.6)),)


def origin_labels(
    length: float,
    right: FloatArray,
    up: FloatArray,
    axes: FloatArray | None = None,
    colors: Sequence[RGB] = AXIS_COLORS,
    *,
    prime: bool = False,
) -> FloatArray:
    """Line segments spelling X, Y and Z past the arrows' tips, facing the eye.

    Args:
        length: The arrows' length.
        right: The screen's right direction in model space (unit).
        up: The screen's up direction in model space (unit).
        axes: The axes as rows (default +X, +Y, +Z).
        colors: Their colours.
        prime: Write X', Y', Z' (an alignment's axes).

    Returns:
        `(position, colour)` rows (n, 6), two per segment.
    """
    size = 0.06 * length
    rows = []
    rows_of = np.eye(3) if axes is None else np.asarray(axes, dtype=np.float64)
    for axis, letter, colour in zip(rows_of, "XYZ", colors, strict=True):
        centre = axis * (length + 2.2 * size)
        strokes = _LETTERS[letter] + (_PRIME if prime else ())
        for start, end in strokes:
            for x, y in (start, end):
                rows.append([*(centre + size * (x * right + y * up)), *colour])
    return np.asarray(rows, dtype=np.float64)


class GpuScene:
    """A scene uploaded to the GPU, drawable into the current framebuffer.

    Vertex positions are stored relative to the scene centre so float32 keeps
    precision for parts far from the origin.

    Args:
        ctx: The moderngl context.
        scene: The tessellated scene.
    """

    def __init__(self, ctx: Any, scene: Scene) -> None:
        self.ctx = ctx
        lo, hi = scene.bounds()
        self.bounds = (lo, hi)
        self.center = (lo + hi) / 2
        mesh = scene.mesh()
        self._mesh_prog = ctx.program(vertex_shader=_MESH_VS, fragment_shader=_MESH_FS)
        self._line_prog = ctx.program(vertex_shader=_LINE_VS, fragment_shader=_LINE_FS)
        self._resources: list[Any] = [self._mesh_prog, self._line_prog]
        self._mesh_vao: Any = None
        self._line_vao: Any = None
        if mesh.triangle_count:
            # An index outside the vertex buffer is undefined behaviour in
            # OpenGL (a read of other memory, or a crash, depending on the
            # driver): every mesh source checks its indices; this is the last.
            if mesh.triangles.min() < 0 or mesh.triangles.max() >= len(mesh.positions):
                raise RenderError("a triangle refers to a vertex the mesh lacks")
            data = np.hstack([mesh.positions - self.center, mesh.normals, mesh.colors])
            vbo = ctx.buffer(np.ascontiguousarray(data, dtype=np.float32).tobytes())
            ibo = ctx.buffer(
                np.ascontiguousarray(mesh.triangles, dtype=np.uint32).tobytes()
            )
            self._mesh_vao = ctx.vertex_array(
                self._mesh_prog,
                [(vbo, "3f 3f 3f", "in_position", "in_normal", "in_color")],
                index_buffer=ibo,
            )
            self._resources += [vbo, ibo, self._mesh_vao]
        edges = scene.edges()
        if len(edges):
            lines = np.ascontiguousarray(
                edges.reshape(-1, 3) - self.center, dtype=np.float32
            )
            lbo = ctx.buffer(lines.tobytes())
            self._line_vao = ctx.vertex_array(
                self._line_prog, [(lbo, "3f", "in_position")]
            )
            self._resources += [lbo, self._line_vao]
        # Where each face's triangles and each edge's segments are in the
        # uploaded buffers (a face is there once per placement of its body).
        self._face_spans: dict[int, list[tuple[int, int]]] = {}
        self._body_face_spans: dict[tuple[int, int], list[tuple[int, int]]] = {}
        self._edge_spans: dict[int, list[tuple[int, int]]] = {}
        tri_at = seg_at = 0
        for index, body in enumerate(scene.bodies):
            for face_id, (first, count) in body.face_ranges.items():
                self._face_spans.setdefault(face_id, []).append((tri_at + first, count))
                self._body_face_spans[(index, face_id)] = [(tri_at + first, count)]
            for edge_id, (first, count) in body.edge_ranges.items():
                self._edge_spans.setdefault(edge_id, []).append((seg_at + first, count))
            tri_at += body.mesh.triangle_count
            seg_at += len(body.edges)
        self._marker = max(float(np.linalg.norm(hi - lo)), 1e-9) * 0.008
        # What a section may cut open, and the cut faces of the sections
        # drawn so far: (plane number, area, outline) vertex arrays.
        self._solids = [b.mesh for b in scene.bodies if b.closed]
        self._caps: dict[Region, list[tuple[int, Any, Any]]] = {}
        self._clip_margin = max(float(np.linalg.norm(hi - lo)), 1e-9) * 1e-5
        self._cap_prog = ctx.program(vertex_shader=_PMI_VS, fragment_shader=_CAP_FS)
        self._resources.append(self._cap_prog)
        self._extras: dict[tuple[int, str], Any] = {}
        self.annotations: list[Annotation] = list(scene.annotations)
        self._pmi_prog = ctx.program(vertex_shader=_PMI_VS, fragment_shader=_PMI_FS)
        self._resources.append(self._pmi_prog)
        self._pmi_lines: Any = None
        self._pmi_tris: Any = None
        self._line_spans: list[tuple[int, int]] = []
        self._tri_spans: list[tuple[int, int]] = []
        line_data, tri_data = [], []
        line_at = tri_at = 0
        for a in self.annotations:
            n_line, n_tri = len(a.lines) * 2, len(a.triangles) * 3
            self._line_spans.append((line_at, n_line))
            self._tri_spans.append((tri_at, n_tri))
            line_at += n_line
            tri_at += n_tri
            rgb = np.asarray(a.color, dtype=np.float64)
            if n_line:
                pts = a.lines.reshape(-1, 3) - self.center
                line_data.append(np.hstack([pts, np.tile(rgb, (n_line, 1))]))
            if n_tri:
                pts = a.triangles.reshape(-1, 3) - self.center
                tri_data.append(np.hstack([pts, np.tile(rgb, (n_tri, 1))]))
        self._pmi_lines = self._pmi_array(line_data)
        self._pmi_tris = self._pmi_array(tri_data)
        # The file's origin: arrows along its axes, and their letters
        # (rewritten every frame to face the eye).
        self._axis_length = max(float(np.linalg.norm(hi - lo)), 1e-9) * 0.2
        arrows = origin_arrows(self._axis_length)
        arrows[:, :3] -= self.center
        self._origin = self._array(self._pmi_prog, [arrows])
        self._origin_vertices = len(arrows)
        label_rows = len(origin_labels(1.0, np.eye(3)[0], np.eye(3)[1]))
        self._label_buffer = ctx.buffer(reserve=label_rows * 6 * 4)
        self._labels = ctx.vertex_array(
            self._pmi_prog,
            [(self._label_buffer, "3f 3f", "in_position", "in_color")],
        )
        self._resources += [self._label_buffer, self._labels]
        # An alignment's axes: the same arrows, rewritten when drawn.
        self._align_buffer = ctx.buffer(reserve=len(arrows) * 6 * 4)
        self._align = ctx.vertex_array(
            self._pmi_prog,
            [(self._align_buffer, "3f 3f", "in_position", "in_color")],
        )
        prime_rows = len(origin_labels(1.0, np.eye(3)[0], np.eye(3)[1], prime=True))
        self._align_label_buffer = ctx.buffer(reserve=prime_rows * 6 * 4)
        self._align_labels = ctx.vertex_array(
            self._pmi_prog,
            [(self._align_label_buffer, "3f 3f", "in_position", "in_color")],
        )
        self._resources += [
            self._align_buffer,
            self._align,
            self._align_label_buffer,
            self._align_labels,
        ]

    def _pmi_array(self, parts: list[FloatArray]) -> Any:
        """A vertex array of `(position, colour)` rows, or None if empty."""
        if not parts:
            return None
        return self._array(self._pmi_prog, parts)

    def _array(self, prog: Any, parts: list[FloatArray]) -> Any:
        """A vertex array of `(position)` or `(position, colour)` rows."""
        data = np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)
        buffer = self.ctx.buffer(data.tobytes())
        names = ["in_position", "in_color"][: data.shape[1] // 3]
        layout = " ".join(["3f"] * len(names))
        vao = self.ctx.vertex_array(prog, [(buffer, layout, *names)])
        self._resources += [buffer, vao]
        return vao

    @staticmethod
    def _planes(region: Region) -> list[Plane]:
        """The different planes of a region."""
        return list(dict.fromkeys(plane for clause in region for plane in clause))

    def _clip(self, prog: Any, region: Region, cap: int = -1) -> None:
        """Make a program draw only inside a region (or one plane's cap)."""
        numbers = {plane: i for i, plane in enumerate(self._planes(region))}
        rows = [(i, plane) for i, clause in enumerate(region) for plane in clause]
        planes = np.zeros((MAX_PLANES, 4), dtype=np.float32)
        clauses, ids = np.zeros((2, MAX_PLANES), dtype=np.int32)
        for k, (i, plane) in enumerate(rows):
            # Relative to the centre, and a little into the kept side: a face
            # lying in the plane is cut away and leaves its place to the cap.
            normal = np.array(plane[:3])
            offset = plane[3] + float(normal @ self.center) - self._clip_margin
            planes[k] = (*normal, offset)
            clauses[k], ids[k] = i, numbers[plane]
        prog["u_clip"].write(planes.tobytes())
        prog["u_clause"].write(clauses.tobytes())
        prog["u_plane"].write(ids.tobytes())
        prog["u_clip_count"].value = len(rows)
        prog["u_cap"].value = cap

    def _cut_faces(self, region: Region) -> list[tuple[int, Any, Any]]:
        """`(plane number, area, outline)` of every face a region cuts open."""
        if region not in self._caps:
            made: list[tuple[int, Any, Any]] = []
            for number, (a, b, c, d) in enumerate(self._planes(region)):
                areas, outlines = [], []
                for mesh in self._solids:
                    if not mesh.triangle_count:
                        continue
                    area, outline = cross_section(
                        mesh.positions,
                        mesh.triangles,
                        (a, b, c, d - self._clip_margin),
                    )
                    if len(area):
                        pts = area.reshape(-1, 3) - self.center
                        rgb = mesh.colors.mean(axis=0)
                        areas.append(np.hstack([pts, np.tile(rgb, (len(pts), 1))]))
                        outlines.append(outline.reshape(-1, 3) - self.center)
                if areas:
                    made.append(
                        (
                            number,
                            self._array(self._cap_prog, areas),
                            self._array(self._line_prog, outlines),
                        )
                    )
            self._caps[region] = made
        return self._caps[region]

    def _extra(self, key: tuple[int, str], h: Highlight, rgb: RGB) -> Any:
        """Vertex arrays `(lines, triangles)` of a highlight's own geometry.

        The lines are its curves and a small cross at each point, the
        triangles the faces the scene does not draw (cached; None if empty).
        """
        if key not in self._extras:
            parts = [h.lines.reshape(-1, 3)]
            r = self._marker
            for axis in np.eye(3):  # a small 3-D cross at each point
                parts.append(
                    np.stack(
                        [h.points - r * axis, h.points + r * axis], axis=1
                    ).reshape(-1, 3)
                )
            colour = np.asarray(rgb, np.float64)
            arrays = []
            for pts in (np.concatenate(parts), h.triangles.reshape(-1, 3)):
                rows = np.hstack([pts - self.center, np.tile(colour, (len(pts), 1))])
                arrays.append(self._pmi_array([rows]) if len(rows) else None)
            self._extras[key] = tuple(arrays)
        return self._extras[key]

    def _tint_faces(self, faces: Sequence[tuple[int, int]], rgb: RGB) -> None:
        """Tint faces of placed bodies, `(body index, face id)` each."""
        spans = [s for ref in faces for s in self._body_face_spans.get(ref, ())]
        if self._mesh_vao is None or not spans:
            return
        self._mesh_prog["u_tint"].value = (*rgb, 0.8)
        self.ctx.polygon_offset = (1.0, 1.0)  # the depth the faces were drawn at
        for first, count in _ranges(sorted(spans)):
            self._mesh_vao.render(
                moderngl.TRIANGLES, vertices=3 * count, first=3 * first
            )
        self.ctx.polygon_offset = (0.0, 0.0)
        self._mesh_prog["u_tint"].value = (0.0, 0.0, 0.0, 0.0)

    def _draw_highlight(
        self,
        key: tuple[int, str],
        h: Highlight,
        rgb: RGB,
        background: RGB,
        region: Region,
    ) -> None:
        faces = [s for i in h.items for s in self._face_spans.get(i, ())]
        if self._mesh_vao is not None and faces:
            self._mesh_prog["u_tint"].value = (*rgb, 0.8)
            self.ctx.polygon_offset = (1.0, 1.0)  # the depth the faces were drawn at
            for first, count in _ranges(sorted(faces)):
                self._mesh_vao.render(
                    moderngl.TRIANGLES, vertices=3 * count, first=3 * first
                )
            self.ctx.polygon_offset = (0.0, 0.0)
            self._mesh_prog["u_tint"].value = (0.0, 0.0, 0.0, 0.0)
        edges = [s for i in h.items for s in self._edge_spans.get(i, ())]
        if self._line_vao is not None and edges:
            self._line_prog["u_color"].value = tuple(rgb)
            for first, count in _ranges(sorted(edges)):
                self._line_vao.render(
                    moderngl.LINES, vertices=2 * count, first=2 * first
                )
        lines, triangles = self._extra(key, h, rgb)
        self._pmi_prog["u_background"].value = tuple(background)
        if triangles is not None:
            self._clip(self._pmi_prog, region)
            triangles.render(moderngl.TRIANGLES)
            self._clip(self._pmi_prog, ())
        if lines is not None:
            # Axes and datum target points are usually inside the solid or on
            # its surface: draw them over everything.
            self.ctx.disable(moderngl.DEPTH_TEST)
            lines.render(moderngl.LINES)
            self.ctx.enable(moderngl.DEPTH_TEST)

    def shown(self, view: SavedView | None = None) -> list[int]:
        """Indices of the annotations drawn, by default or in a saved view."""
        return [
            i
            for i, a in enumerate(self.annotations)
            if (view.shows(a) if view is not None else not a.hidden)
        ]

    def fit_camera(self, camera: OrbitCamera, aspect: float) -> None:
        """Point `camera` at the whole scene."""
        camera.fit(self.bounds[0], self.bounds[1], aspect)

    def draw(
        self,
        camera: OrbitCamera,
        aspect: float,
        *,
        edges: bool = True,
        edge_color: RGB = (0.08, 0.09, 0.11),
        pmi: bool = True,
        view: SavedView | None = None,
        background: RGB = (1.0, 1.0, 1.0),
        highlight: Annotation | None = None,
        highlight_color: RGB = HIGHLIGHT_COLOR,
        datum_color: RGB = DATUM_COLOR,
        section: bool = True,
        flip_section: bool = False,
        origin: bool = False,
        alignment: Solved | None = None,
        picked_faces: Sequence[tuple[int, int]] = (),
        taken_faces: Sequence[tuple[int, int]] = (),
    ) -> None:
        """Draw into the currently bound framebuffer (already cleared).

        Args:
            camera: The camera.
            aspect: Viewport width over height.
            edges: Draw B-rep edges.
            edge_color: Their colour.
            pmi: Draw annotations.
            view: Draw only the annotations this saved view shows (by
                default, those not made invisible).
            background: The clear colour (annotations keep contrast with it).
            highlight: Colour the geometry this annotation applies to (and
                its datum features) on top of the scene, and draw the
                annotation itself in `highlight_color` (shown or not).
            highlight_color: The colour of what the annotation applies to.
            datum_color: The colour of its datum features.
            section: Cut the geometry the way `view` does, if it clips.
            flip_section: Keep the other side of the section's planes.
            origin: Draw the file's origin: arrows along +X, +Y and +Z
                (red, green, blue), over everything else.
            alignment: Draw this alignment's axes too (lighter colours,
                letters X', Y', Z'), at its origin along the rows of R.
            picked_faces: Tint these faces, `(body index, face id)` each:
                the faces an alignment step or the point group being
                edited picked (only that placement of a reused part).
            taken_faces: Tint these in `TAKEN_COLOR`: faces other point
                groups hold (under `picked_faces`, which win).
        """
        ctx = self.ctx
        region: Region = ()
        if section and view is not None:
            region = view.region(flip=flip_section)
        for prog in (self._mesh_prog, self._line_prog):
            self._clip(prog, region)
        self._clip(self._pmi_prog, ())
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        shift = np.eye(4)
        shift[:3, 3] = self.center
        view_m = camera.view() @ shift
        proj = camera.projection(aspect)
        if self._mesh_vao is not None:
            self._mesh_prog["u_view"].write(_mat(view_m))
            self._mesh_prog["u_proj"].write(_mat(proj))
            self._mesh_prog["u_ortho"].value = camera.orthographic
            self._mesh_prog["u_tint"].value = (0.0, 0.0, 0.0, 0.0)
            # Push faces back a little so coincident edge lines win the depth test.
            ctx.polygon_offset = (1.0, 1.0)
            self._mesh_vao.render(moderngl.TRIANGLES)
            ctx.polygon_offset = (0.0, 0.0)
        if region:
            self._draw_caps(region, view_m, proj, edge_color if edges else None)
        if edges and self._line_vao is not None:
            self._line_prog["u_view"].write(_mat(view_m))
            self._line_prog["u_proj"].write(_mat(proj))
            self._line_prog["u_color"].value = tuple(edge_color)
            self._line_vao.render(moderngl.LINES)
        if pmi and (self._pmi_lines is not None or self._pmi_tris is not None):
            self._pmi_prog["u_view"].write(_mat(view_m))
            self._pmi_prog["u_proj"].write(_mat(proj))
            self._pmi_prog["u_background"].value = tuple(background)
            self._pmi_prog["u_override"].value = (0.0, 0.0, 0.0, 0.0)
            shown = self.shown(view)
            for vao, spans, mode in (
                (self._pmi_tris, self._tri_spans, moderngl.TRIANGLES),
                (self._pmi_lines, self._line_spans, moderngl.LINES),
            ):
                if vao is None:
                    continue
                for first, count in _ranges([spans[i] for i in shown]):
                    vao.render(mode, vertices=count, first=first)
        if highlight is not None and highlight in self.annotations:
            # The annotation itself, in the highlight colour, even when it
            # is not shown (PMI off, hidden, or not in the saved view): it
            # was asked for.
            i = next(k for k, a in enumerate(self.annotations) if a is highlight)
            self._pmi_prog["u_view"].write(_mat(view_m))
            self._pmi_prog["u_proj"].write(_mat(proj))
            self._pmi_prog["u_background"].value = tuple(background)
            ctx.depth_func = "<="  # over its own first pass
            self._pmi_prog["u_override"].value = (*highlight_color, 1.0)
            for vao, spans, mode in (
                (self._pmi_tris, self._tri_spans, moderngl.TRIANGLES),
                (self._pmi_lines, self._line_spans, moderngl.LINES),
            ):
                first, count = spans[i]
                if vao is not None and count:
                    vao.render(mode, vertices=count, first=first)
            self._pmi_prog["u_override"].value = (0.0, 0.0, 0.0, 0.0)
            ctx.depth_func = "<"
        if highlight is not None:
            # Highlights are drawn where the geometry already is: let equal
            # depths pass.
            for prog in (self._line_prog, self._pmi_prog):
                prog["u_view"].write(_mat(view_m))
                prog["u_proj"].write(_mat(proj))
            ctx.depth_func = "<="
            self._draw_highlight(
                (highlight.step_id, "datum"),
                highlight.datums,
                datum_color,
                background,
                region,
            )
            self._draw_highlight(
                (highlight.step_id, "main"),
                highlight.applies_to,
                highlight_color,
                background,
                region,
            )
            ctx.depth_func = "<"
        for faces, rgb in ((taken_faces, TAKEN_COLOR), (picked_faces, PICKED_COLOR)):
            if faces:
                ctx.depth_func = "<="
                self._tint_faces(faces, rgb)
                ctx.depth_func = "<"
        if origin:
            self._draw_origin(camera, view_m, proj, background)
        if alignment is not None:
            self._draw_alignment(camera, view_m, proj, background, alignment)

    def _draw_alignment(
        self,
        camera: OrbitCamera,
        view_m: FloatArray,
        proj: FloatArray,
        bg: RGB,
        alignment: Solved,
    ) -> None:
        """Draw an alignment's arrows and letters over everything."""
        axes, shift = alignment.rotation, alignment.origin - self.center
        colors = alignment_colors()
        arrows = origin_arrows(self._axis_length, axes, colors)
        arrows[:, :3] += shift
        rotation = camera.view()[:3, :3]
        labels = origin_labels(
            self._axis_length, rotation[0], rotation[1], axes, colors, prime=True
        )
        labels[:, :3] += shift
        self._align_buffer.write(
            np.ascontiguousarray(arrows, dtype=np.float32).tobytes()
        )
        self._align_label_buffer.write(
            np.ascontiguousarray(labels, dtype=np.float32).tobytes()
        )
        prog = self._pmi_prog
        prog["u_view"].write(_mat(view_m))
        prog["u_proj"].write(_mat(proj))
        prog["u_background"].value = tuple(bg)
        prog["u_override"].value = (0.0, 0.0, 0.0, 0.0)
        self._clip(prog, ())
        self.ctx.disable(moderngl.DEPTH_TEST)
        each = len(arrows) // 3
        depth = rotation[2] @ axes.T  # each axis's component towards the eye
        for axis in sorted(range(3), key=lambda k: float(depth[k])):
            self._align.render(moderngl.TRIANGLES, vertices=each, first=axis * each)
        self._align_labels.render(moderngl.LINES)
        self.ctx.enable(moderngl.DEPTH_TEST)

    def _draw_origin(
        self, camera: OrbitCamera, view_m: FloatArray, proj: FloatArray, bg: RGB
    ) -> None:
        """Draw the origin's arrows and letters over everything."""
        rotation = camera.view()[:3, :3]
        labels = origin_labels(self._axis_length, rotation[0], rotation[1])
        labels[:, :3] -= self.center
        self._label_buffer.write(
            np.ascontiguousarray(labels, dtype=np.float32).tobytes()
        )
        prog = self._pmi_prog
        prog["u_view"].write(_mat(view_m))
        prog["u_proj"].write(_mat(proj))
        prog["u_background"].value = tuple(bg)
        prog["u_override"].value = (0.0, 0.0, 0.0, 0.0)
        self._clip(prog, ())
        # Usually inside the solid or behind it: drawn on top, the arrow
        # farthest from the eye first (each is one flat colour).
        self.ctx.disable(moderngl.DEPTH_TEST)
        each = self._origin_vertices // 3
        for axis in sorted(range(3), key=lambda k: float(rotation[2, k])):
            self._origin.render(moderngl.TRIANGLES, vertices=each, first=axis * each)
        self._labels.render(moderngl.LINES)
        self.ctx.enable(moderngl.DEPTH_TEST)

    def _draw_caps(
        self, region: Region, view_m: FloatArray, proj: FloatArray, edges: RGB | None
    ) -> None:
        """Draw the faces (and, in a colour, the edges) a region cuts open."""
        for prog in (self._cap_prog, self._line_prog):
            prog["u_view"].write(_mat(view_m))
            prog["u_proj"].write(_mat(proj))
        for number, area, outline in self._cut_faces(region):
            self._clip(self._cap_prog, region, number)
            self.ctx.polygon_offset = (1.0, 1.0)
            area.render(moderngl.TRIANGLES)
            self.ctx.polygon_offset = (0.0, 0.0)
            if edges is not None:
                self._line_prog["u_color"].value = tuple(edges)
                self._clip(self._line_prog, region, number)
                outline.render(moderngl.LINES)
        self._clip(self._line_prog, region)

    def release(self) -> None:
        """Free the GPU objects."""
        for res in reversed(self._resources):
            res.release()
        self._resources.clear()


class OffscreenRenderer:
    """Renders scenes to images without a window.

    Args:
        ctx: An existing moderngl context; a standalone one is created if None.
    """

    def __init__(self, ctx: Any = None) -> None:
        self.ctx = ctx if ctx is not None else create_offscreen_context()

    def render(
        self,
        scene: Scene,
        *,
        width: int = 1280,
        height: int = 960,
        camera: OrbitCamera | None = None,
        view: str = "iso",
        edges: bool = True,
        background: RGB = (1.0, 1.0, 1.0),
        samples: int = 8,
        pmi: bool = True,
        saved_view: SavedView | None = None,
        highlight: Annotation | None = None,
        section: bool = True,
        flip_section: bool = False,
        origin: bool = False,
        alignment: Solved | None = None,
        picked_faces: Sequence[tuple[int, int]] = (),
        taken_faces: Sequence[tuple[int, int]] = (),
    ) -> NDArray[np.uint8]:
        """Render `scene` and return an (height, width, 3) RGB image.

        Args:
            scene: The scene.
            width: Image width in pixels.
            height: Image height in pixels.
            camera: Camera to use; by default the saved view's camera, or a
                camera fitted to the scene and set to `view`.
            view: A named view (see `camera.VIEWS`) for the default camera.
            edges: Draw B-rep edges as lines.
            background: Clear colour.
            samples: MSAA samples (clamped to what the GPU supports).
            pmi: Draw annotations.
            saved_view: Draw only the annotations this saved view shows,
                and (without `camera`) look the way it does.
            highlight: Colour the geometry this annotation applies to.
            section: Cut the geometry the way `saved_view` does, if it clips.
            flip_section: Keep the other side of the section's planes.
            origin: Draw arrows along the file's +X, +Y and +Z axes.
            alignment: Draw this alignment's axes too.
            picked_faces: Tint these faces, `(body index, face id)` each.
            taken_faces: Tint these in `TAKEN_COLOR` (under `picked_faces`).

        Returns:
            The image, top row first.

        Raises:
            ValueError: For a non-positive size.
        """
        if width <= 0 or height <= 0:
            raise ValueError("image size must be positive")
        ctx = self.ctx
        aspect = width / height
        gpu = GpuScene(ctx, scene)
        if camera is None:
            camera = OrbitCamera()
            if saved_view is not None:
                saved_view.apply(camera, aspect, scene.bounds())
            else:
                camera.set_view(view)
                gpu.fit_camera(camera, aspect)
        samples = max(0, min(samples, int(ctx.max_samples)))
        color = ctx.renderbuffer((width, height), 4, samples=samples)
        depth = ctx.depth_renderbuffer((width, height), samples=samples)
        fbo = ctx.framebuffer(color_attachments=[color], depth_attachment=depth)
        resolved = ctx.renderbuffer((width, height), 4)
        out = ctx.framebuffer(color_attachments=[resolved])
        try:
            fbo.use()
            ctx.viewport = (0, 0, width, height)
            fbo.clear(*background, 1.0, depth=1.0)
            gpu.draw(
                camera,
                aspect,
                edges=edges,
                pmi=pmi,
                view=saved_view,
                background=background,
                highlight=highlight,
                section=section,
                flip_section=flip_section,
                origin=origin,
                alignment=alignment,
                picked_faces=picked_faces,
                taken_faces=taken_faces,
            )
            ctx.copy_framebuffer(out, fbo)
            raw = cast(bytes, out.read(components=3, alignment=1))
        finally:
            for obj in (out, resolved, fbo, depth, color):
                obj.release()
            gpu.release()
        image = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
        return np.ascontiguousarray(image[::-1])

    def release(self) -> None:
        """Release the context."""
        self.ctx.release()
