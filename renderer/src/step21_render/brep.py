"""Walk B-rep topology (solids, shells, faces, loops, edges) and tessellate it."""

from __future__ import annotations

import contextlib
import itertools
import math
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from step21 import EntityInstance, EntityRef

from .curves import Curve, curve_from_entity
from .errors import BAD_DATA, RenderError, UnsupportedEntityError
from .geometry import FloatArray, Tolerance, is_true, kind, params, point, ref, refs
from .stitch import conform, edge_stops
from .surfaces import Surface, surface_from_entity
from .tessellate import (
    FaceLoop,
    FaceMesh,
    LoopPiece,
    planar_fallback,
    refill,
    tessellate_face,
    untangle,
    whole_surface,
)

#: Items that are tessellated as B-rep topology.
BREP_ROOTS = (
    "MANIFOLD_SOLID_BREP",
    "BREP_WITH_VOIDS",
    "FACETED_BREP",
    "SHELL_BASED_SURFACE_MODEL",
    "FACE_BASED_SURFACE_MODEL",
    "CLOSED_SHELL",
    "OPEN_SHELL",
    "ADVANCED_FACE",
)

_FACE_TYPES = ("ADVANCED_FACE", "FACE_SURFACE", "FACE")

#: Subtypes first: a complex instance has its supertypes' records too.
#: keyword -> (parameter indices holding child items, orientation index).
_CONTAINERS: dict[str, tuple[tuple[int, ...], int | None]] = {
    "ORIENTED_FACE": ((2,), 3),
    "ORIENTED_CLOSED_SHELL": ((2,), 3),
    "ORIENTED_OPEN_SHELL": ((2,), 3),
    "CLOSED_SHELL": ((1,), None),
    "OPEN_SHELL": ((1,), None),
    "CONNECTED_FACE_SET": ((1,), None),
    "BREP_WITH_VOIDS": ((1, 2), None),
    "MANIFOLD_SOLID_BREP": ((1,), None),
    "FACETED_BREP": ((1,), None),
    "SHELL_BASED_SURFACE_MODEL": ((1,), None),
    "FACE_BASED_SURFACE_MODEL": ((1,), None),
}


@dataclass(slots=True)
class BrepStats:
    """Counters gathered while tessellating B-rep geometry.

    Attributes:
        faces: Faces tessellated.
        fallback_faces: Faces that needed the planar-projection fallback.
        failed_faces: Faces that produced no triangles at all.
        max_residual: Largest boundary-to-surface distance seen.
        unsupported: Entity kinds that were approximated, with counts.
        unprojected: Boundary vertices left off their face's surface (the
            projection onto it failed).
    """

    faces: int = 0
    fallback_faces: int = 0
    failed_faces: int = 0
    max_residual: float = 0.0
    unsupported: Counter[str] = field(default_factory=Counter)
    unprojected: int = 0


@dataclass(slots=True)
class TessellatedFace:
    """One tessellated face and the STEP ids that may carry its colour.

    Attributes:
        face_id: The face instance id.
        mesh: Its triangles.
    """

    face_id: int
    mesh: FaceMesh


def _surface_face(face: EntityInstance) -> str | None:
    """The keyword under which a face carries its surface, if it has one."""
    return next(
        (k for k in ("ADVANCED_FACE", "FACE_SURFACE") if face.has_type(k)), None
    )


def _bound_edges(face: EntityInstance) -> Iterator[int]:
    """Ids of the EDGE_CURVEs in a face's edge loops (nothing is sampled)."""
    keyword = next((t for t in _FACE_TYPES if face.has_type(t)), "FACE")
    for bound in refs(face, params(face, keyword)[1]):
        outer = bound.has_type("FACE_OUTER_BOUND")
        loop = ref(
            bound, params(bound, "FACE_OUTER_BOUND" if outer else "FACE_BOUND")[1]
        )
        if not loop.has_type("EDGE_LOOP"):
            continue
        for element in refs(loop, params(loop, "EDGE_LOOP")[1]):
            while element.has_type("ORIENTED_EDGE"):
                element = ref(element, params(element, "ORIENTED_EDGE")[3])
            if element.has_type("EDGE_CURVE"):
                yield element.id


def vertex_point(vertex: EntityInstance) -> FloatArray:
    """The coordinates of a VERTEX_POINT."""
    return point(ref(vertex, params(vertex, "VERTEX_POINT")[1]))


class BrepTessellator:
    """Tessellates B-rep items, sharing sampled edges between faces.

    Args:
        tol: Accuracy.
        angle_unit: Radians per plane-angle unit of the geometry's context.
    """

    def __init__(self, tol: Tolerance, angle_unit: float = 1.0) -> None:
        self.tol = tol
        self.angle_unit = angle_unit
        self.stats = BrepStats()
        #: Called after each face `tessellate` meshes (progress reports).
        self.on_face: Callable[[], None] | None = None
        #: Called when `tessellate` starts joining an item's faces.
        self.on_join: Callable[[], None] | None = None
        self._edges: dict[int, FloatArray] = {}
        # Each sampled edge's curve and the parameters of its samples.
        self._edge_curves: dict[int, tuple[Curve, FloatArray]] = {}
        self._surfaces: dict[int, Surface | None] = {}
        # Curved surfaces of the faces each edge bounds (see `edge_points`).
        self._edge_surfaces: dict[int, list[Surface]] = {}
        # Edges drawn as their chord, and the curve kind that was not read.
        self._unsupported_edges: dict[int, str] = {}
        #: Meshes faces elsewhere (see `parallel.FacePool`): given the
        #: tessellator, the item, its `(face, flipped)` list and the set of
        #: edges used, it returns a mesh (unflipped) or None for each face.
        self.parallel: (
            Callable[
                [
                    BrepTessellator,
                    EntityInstance,
                    list[tuple[EntityInstance, bool]],
                    set[int],
                ],
                list[FaceMesh | None],
            ]
            | None
        ) = None

    # ---------------------------------------------------------------- edges
    def edge_points(self, edge: EntityInstance) -> FloatArray:
        """Samples (n, 3) of an EDGE_CURVE from its start to its end vertex.

        Within `tol`, and, for an edge of a tessellated item that bounds
        curved faces, closer still: its chords leave each surface by at most
        the sag of an arc of `tol.angle` on the surface's smallest radius
        there, `rho (1 - cos(angle / 2))`, the accuracy the faces' interiors
        get. Points where a grid line cuts the bounds lie on these chords, so
        a coarser edge on a surface far smaller than the model (a fillet)
        would sink them below their neighbours and fold the triangles.
        """
        cached = self._edges.get(edge.id)
        if cached is not None:
            return cached
        p = params(edge, "EDGE_CURVE")
        v0, v1 = vertex_point(ref(edge, p[1])), vertex_point(ref(edge, p[2]))
        same_sense = is_true(p[4])
        closed = p[1] == p[2] or bool(np.allclose(v0, v1, rtol=0.0, atol=1e-12))
        try:
            curve = curve_from_entity(ref(edge, p[3]))
            a, b = (v0, v1) if same_sense else (v1, v0)
            ta, tb = (float(t) for t in curve.parameter(np.array([a, b])))
            if curve.period is not None:
                if tb <= ta + 1e-12 or closed:
                    tb += curve.period * math.ceil((ta - tb) / curve.period + 1e-12)
                    if tb <= ta + 1e-12:
                        tb += curve.period
            elif closed:
                ta, tb = curve.domain()
            ts = curve.sample_parameters(ta, tb, self.tol)
            pts = curve.evaluate(ts)
            sag = self._surface_sag(edge.id, pts)
            if sag < self.tol.sag:
                ts = curve.sample_parameters(ta, tb, replace(self.tol, sag=sag))
                pts = curve.evaluate(ts)
            pts[0], pts[-1] = a, b
            if not same_sense:
                pts, ts = pts[::-1].copy(), ts[::-1].copy()
            self._edge_curves[edge.id] = (curve, ts)
        except UnsupportedEntityError as exc:
            self.stats.unsupported[exc.keyword] += 1
            self._unsupported_edges[edge.id] = exc.keyword
            pts = np.array([v0, v1])
        self._edges[edge.id] = pts
        return pts

    def sampled_edges(
        self,
    ) -> Iterator[tuple[int, FloatArray, FloatArray | None, str | None]]:
        """`(edge id, samples, their curve parameters, unread curve kind)`.

        For every edge sampled so far; the parameters are None, and the kind
        is given, for an edge drawn as its chord.
        """
        for i, pts in self._edges.items():
            found = self._edge_curves.get(i)
            yield (
                i,
                pts,
                None if found is None else found[1],
                self._unsupported_edges.get(i),
            )

    def is_sampled(self, edge_id: int) -> bool:
        """Whether an edge has been sampled (by this tessellator or adopted)."""
        return edge_id in self._edges

    def adopt_edge(
        self,
        edge: EntityInstance,
        pts: FloatArray,
        ts: FloatArray | None,
        unsupported: str | None,
    ) -> None:
        """Take an edge's samples from a tessellator elsewhere (`sampled_edges`).

        They are what `edge_points` would give here (it is deterministic), so
        faces meshed there and here meet. Nothing changes for an edge sampled
        already.

        Raises:
            StepError: If the edge's curve cannot be read here after all.
        """
        if edge.id in self._edges:
            return
        if ts is not None:
            curve = curve_from_entity(ref(edge, params(edge, "EDGE_CURVE")[3]))
            self._edge_curves[edge.id] = (curve, ts)
        elif unsupported is not None:
            self.stats.unsupported[unsupported] += 1
            self._unsupported_edges[edge.id] = unsupported
        self._edges[edge.id] = pts

    def bound_edges(self, faces: Sequence[EntityInstance]) -> set[int]:
        """Ids of the EDGE_CURVEs bounding `faces` (nothing is sampled)."""
        found: set[int] = set()
        for face in faces:
            with contextlib.suppress(*BAD_DATA):  # the face reports it itself
                found.update(_bound_edges(face))
        return found

    def _surface_sag(self, edge_id: int, pts: FloatArray) -> float:
        """The sag the curved faces bounded by an edge allow (see `edge_points`)."""
        radius = math.inf
        for surface in self._edge_surfaces.get(edge_id, ()):
            uv = surface.invert(pts)
            k = surface.curvature(uv[:, 0], uv[:, 1])
            k = k[np.isfinite(k)]
            if len(k) and k.max() > 0.0:
                radius = min(radius, 1.0 / float(k.max()))
        return radius * (1.0 - math.cos(self.tol.angle / 2.0))

    def note_edges(self, faces: list[EntityInstance]) -> None:
        """Record the curved surfaces of `faces` on the edges bounding them."""
        for face in faces:
            try:
                surface, _ = self._face_surface(face)
                if surface is None or surface.planar:
                    continue
                for edge_id in _bound_edges(face):
                    known = self._edge_surfaces.setdefault(edge_id, [])
                    if all(s is not surface for s in known):
                        known.append(surface)
            except BAD_DATA:
                continue  # the face itself reports it when tessellated

    def edge_polylines(
        self, edge_ids: set[int], faces: Sequence[FaceMesh] = ()
    ) -> list[tuple[int, FloatArray]]:
        """`(edge id, points)` of the given (already sampled) edges, by id.

        With the edge's samples, the points where the (conformed) `faces`
        divide it, each on the edge's curve: the very vertices the faces have
        there (`_onto_surface`), so the lines run along the triangles' sides.
        Through the samples alone they would cut across the arc between two
        of them, leaving the mesh wherever a face bends round it.
        """
        stops = edge_stops(faces)
        out = []
        for i in sorted(edge_ids):
            samples = self._edges.get(i)
            if samples is None:
                continue
            at = sorted({*map(float, range(len(samples))), *stops.get(i, ())})
            if len(at) > len(samples):
                points = [self.edge_point(i, s) for s in at]
                samples = np.array([q for q in points if q is not None])
                if len(samples) != len(at):  # drawn as its chord
                    samples = self._edges[i]
            out.append((i, samples))
        return out

    def _oriented_edge(self, oe: EntityInstance, used: set[int]) -> LoopPiece:
        p = params(oe, "ORIENTED_EDGE")
        element = ref(oe, p[3])
        forward = is_true(p[4])
        if element.has_type("ORIENTED_EDGE"):
            inner = self._oriented_edge(element, used)
            return inner if forward else inner.reversed()
        if not element.has_type("EDGE_CURVE"):
            raise UnsupportedEntityError(kind(element))
        used.add(element.id)
        pts = self.edge_points(element)
        piece = LoopPiece(element.id, pts)
        start, end = params(element, "EDGE_CURVE")[1:3]
        piece.nodes[0] = ("v", ref(element, start).id)
        piece.nodes[-1] = ("v", ref(element, end).id)
        return piece if forward else piece.reversed()

    # ---------------------------------------------------------------- loops
    def face_loops(self, face: EntityInstance, used: set[int]) -> list[FaceLoop]:
        """Sample the bounds of a face, oriented as the face uses them."""
        loops = []
        keyword = next((t for t in _FACE_TYPES if face.has_type(t)), "FACE")
        bounds = params(face, keyword)[1]
        for bound in refs(face, bounds):
            bp = params(
                bound,
                "FACE_OUTER_BOUND"
                if bound.has_type("FACE_OUTER_BOUND")
                else "FACE_BOUND",
            )
            loop = ref(bound, bp[1])
            pieces: list[LoopPiece] = []
            if loop.has_type("EDGE_LOOP"):
                pieces = [
                    self._oriented_edge(oe, used)
                    for oe in refs(loop, params(loop, "EDGE_LOOP")[1])
                ]
            elif loop.has_type("POLY_LOOP"):
                corners = refs(loop, params(loop, "POLY_LOOP")[1])
                pts = np.array([point(c) for c in corners])
                ids = [c.id for c in (*corners, *corners[:1])]
                pieces = [
                    LoopPiece(
                        loop.id,
                        np.vstack([pts, pts[:1]]),
                        [("v", i) for i in ids],
                        [
                            ((min(i, j), max(i, j)), float(i > j), float(i < j))
                            for i, j in itertools.pairwise(ids)
                        ],
                    )
                ]
            elif not loop.has_type("VERTEX_LOOP"):
                raise UnsupportedEntityError(kind(loop))
            if not pieces:
                continue
            if not is_true(bp[2]):
                pieces = [pc.reversed() for pc in reversed(pieces)]
            loops.append(FaceLoop(pieces, outer=bound.has_type("FACE_OUTER_BOUND")))
        return loops

    # ---------------------------------------------------------------- faces
    def _surface(self, inst: EntityInstance) -> Surface | None:
        if inst.id not in self._surfaces:
            try:
                self._surfaces[inst.id] = surface_from_entity(inst, self.angle_unit)
            except UnsupportedEntityError as exc:
                self.stats.unsupported[exc.keyword] += 1
                self._surfaces[inst.id] = None
        return self._surfaces[inst.id]

    def _face_surface(self, face: EntityInstance) -> tuple[Surface | None, bool]:
        """`(surface, same_sense)` of a face (no surface for a plain FACE)."""
        keyword = _surface_face(face)
        if keyword is None:
            return None, True
        p = params(face, keyword)
        return self._surface(ref(face, p[2])), is_true(p[3])

    def face(self, face: EntityInstance, used: set[int]) -> FaceMesh:
        """Tessellate one face (ADVANCED_FACE, FACE_SURFACE or FACE).

        A face that cannot be read or meshed (an unsupported entity, values
        out of range: `BAD_DATA`) is a failed face with no triangles; the
        other faces of its item are meshed as usual.
        """
        self.stats.faces += 1
        try:
            return self._face(face, used)
        except BAD_DATA as exc:
            if isinstance(exc, UnsupportedEntityError):
                self.stats.unsupported[exc.keyword] += 1
            self.stats.failed_faces += 1
            return planar_fallback([])

    def _face(self, face: EntityInstance, used: set[int]) -> FaceMesh:
        loops = self.face_loops(face, used)
        surface, same_sense = self._face_surface(face)
        if surface is None:
            mesh = planar_fallback(loops)
            # A plain FACE (faceted B-rep) is planar by definition.
            mesh.fallback = not (_surface_face(face) is None and loops)
        elif not loops:
            try:
                mesh = whole_surface(surface, same_sense, self.tol)
            except RenderError:
                mesh = planar_fallback([])
        else:
            mesh = tessellate_face(surface, loops, same_sense, self.tol)
        if not (np.isfinite(mesh.positions).all() and np.isfinite(mesh.normals).all()):
            raise RenderError(f"#{face.id}: the face's mesh is not finite")
        if mesh.fallback:
            self.stats.fallback_faces += 1
        if len(mesh.triangles) == 0:
            self.stats.failed_faces += 1
        self.stats.max_residual = max(self.stats.max_residual, mesh.residual)
        return mesh

    # --------------------------------------------------------------- shells
    def faces_of(
        self, item: EntityInstance, flip: bool = False
    ) -> Iterator[tuple[EntityInstance, bool]]:
        """Yield `(face, flipped)` for every face of a B-rep item."""
        oriented = item.has_type("ORIENTED_FACE")
        if not oriented and any(item.has_type(t) for t in _FACE_TYPES):
            yield item, flip
            return
        for keyword, (child, orientation) in _CONTAINERS.items():
            if item.has_type(keyword):
                p = params(item, keyword)
                if orientation is not None:
                    flip ^= not is_true(p[orientation])
                for index in child:
                    value = p[index]
                    for sub in (
                        refs(item, value)
                        if isinstance(value, list)
                        else [ref(item, value)]
                    ):
                        yield from self.faces_of(sub, flip)
                return
        self.stats.unsupported[kind(item)] += 1

    @staticmethod
    def colour_carriers(item: EntityInstance) -> list[int]:
        """Ids of the item and the instances it refers to directly (its shells)."""
        ids = [item.id]
        for rec in item.records:
            for value in rec.parameters:
                if isinstance(value, EntityRef):
                    ids.append(value.id)
                elif isinstance(value, list):
                    ids.extend(v.id for v in value if isinstance(v, EntityRef))
        return ids

    def tessellate(
        self, item: EntityInstance
    ) -> tuple[list[TessellatedFace], list[tuple[int, FloatArray]]]:
        """Tessellate every face of a B-rep item.

        Returns:
            The faces and `(edge id, points)` of the edges they use, the
            points being the faces' own vertices along the edge.
        """
        used: set[int] = set()
        listed = list(self.faces_of(item))
        self.note_edges([face for face, _ in listed])
        ready: list[FaceMesh | None] = [None] * len(listed)
        if self.parallel is not None:
            ready = self.parallel(self, item, listed, used)
        meshes = []
        for (face, flipped), done in zip(listed, ready, strict=True):
            mesh = done
            if mesh is None:
                mesh = self.face(face, used)
                if self.on_face is not None:
                    self.on_face()
            if flipped:
                mesh = FaceMesh(
                    mesh.positions,
                    -mesh.normals,
                    mesh.triangles[:, [0, 2, 1]],
                    mesh.residual,
                    mesh.fallback,
                    mesh.nodes,
                    mesh.border,
                )
            meshes.append(mesh)
        if self.on_join is not None:
            self.on_join()
        meshes = conform(meshes)
        for k, ((face, flipped), mesh) in enumerate(zip(listed, meshes, strict=True)):
            try:
                self._onto_surface(face, flipped, mesh)
                if not np.isfinite(mesh.positions).all():
                    raise RenderError(f"#{face.id}: the face's mesh is not finite")
            except BAD_DATA:  # values the face could still be meshed with
                self.stats.failed_faces += 1
                meshes[k] = planar_fallback([])
        faces = [
            TessellatedFace(face.id, mesh)
            for (face, _), mesh in zip(listed, meshes, strict=True)
        ]
        return faces, self.edge_polylines(used, meshes)

    def edge_point(self, edge_id: int, at: float) -> FloatArray | None:
        """The point of a sampled edge at a position between its samples.

        `at` is a sample index or between two (`tessellate.Side`); between
        two, the curve at the parameter as far between theirs. None for an
        edge drawn as its chord (an unsupported curve).
        """
        found = self._edge_curves.get(edge_id)
        if found is None:
            return None
        k = int(at)
        if k == at:
            sample: FloatArray = self._edges[edge_id][k]
            return sample
        curve, ts = found
        t = ts[k] + (at - k) * (ts[k + 1] - ts[k])
        point: FloatArray = curve.evaluate(np.array([t]))[0]
        return point

    def _onto_surface(
        self, face: EntityInstance, flipped: bool, mesh: FaceMesh
    ) -> None:
        """Put a face's boundary vertices on its edges' curves, in place.

        Where a grid line cuts an edge's chord, the vertex moves to the edge
        curve itself, which lies on both faces' surfaces; both faces compute
        it the same way (`edge_point`), and `conform` has given both the
        vertex, so they still meet exactly. The interior is on the surface
        already, and edge samples and STEP vertices are on the curve. Every
        boundary vertex then takes its own surface's normal (not at a pole or
        apex, which has none; nor where the surface is further from it than
        a chord may sag, as when Newton went astray: counted in
        `stats.unprojected`). A planar face is triangulated again from its
        boundary (`tessellate.refill`); on a curved one, triangles that fold
        over since are flipped back where a flip helps (`tessellate.untangle`).
        """
        if mesh.fallback:
            return
        try:
            surface, same_sense = self._face_surface(face)
        except BAD_DATA:  # pragma: no cover - `face` reported it already
            return
        if surface is None:
            return
        index = []
        for i, node in enumerate(mesh.nodes[: len(mesh.positions)]):
            if node is None:
                continue
            index.append(i)
            if isinstance(node, tuple) and isinstance(node[0], int):
                point = self.edge_point(node[0], float(node[1]))
                if point is not None:
                    mesh.positions[i] = point
        if not index:
            return
        where = np.array(index, dtype=np.int64)
        uv = surface.invert(mesh.positions[where])
        # Within the domain: a point beyond a cone's apex would otherwise go
        # to its other nappe, whose normal is reversed.
        u0, u1, v0, v1 = surface.domain()
        if surface.period_u is None:
            uv[:, 0] = np.clip(uv[:, 0], u0, u1)
        if surface.period_v is None:
            uv[:, 1] = np.clip(uv[:, 1], v0, v1)
        on = surface.evaluate(uv[:, 0], uv[:, 1])
        normals = surface.normals(uv[:, 0], uv[:, 1])
        off = np.linalg.norm(on - mesh.positions[where], axis=1)
        good = np.isfinite(off) & (off <= 10.0 * self.tol.sag)
        self.stats.unprojected += int((~good).sum())
        sign = (1.0 if same_sense else -1.0) * (-1.0 if flipped else 1.0)
        # A pole or apex has no normal: keep the one from the triangles.
        singular = np.asarray(surface.singular(uv), dtype=bool)
        has_normal = good & ~singular & (np.linalg.norm(normals, axis=1) > 0.5)
        mesh.normals[where[has_normal]] = sign * normals[has_normal]
        if surface.planar:
            refill(mesh)
        else:
            untangle(mesh)
