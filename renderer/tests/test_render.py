"""Offscreen OpenGL rendering (skipped when no OpenGL 3.3 context exists)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
import step21
from numpy.typing import NDArray

from step21_render import (
    GLUnavailableError,
    OrbitCamera,
    Scene,
    build_scene,
    load_scene,
)
from step21_render.render import GpuScene, OffscreenRenderer, create_offscreen_context

from render_support import Brep, add_box
from support import DATA_DIR

pytestmark = pytest.mark.gl

WHITE = (1.0, 1.0, 1.0)


@pytest.fixture(scope="module")
def renderer() -> Iterator[OffscreenRenderer]:
    try:
        r = OffscreenRenderer()
    except GLUnavailableError as exc:
        pytest.skip(str(exc))
    yield r
    r.release()


def red_box(hi: tuple[float, float, float] = (2, 1, 1)) -> Scene:
    b = Brep()
    solid = add_box(b, (0, 0, 0), hi)
    b.rep([solid])
    b.paint(solid, (0.9, 0.1, 0.1))
    return build_scene(step21.loads(b.text()))


def coverage(image: NDArray[np.uint8]) -> float:
    """Fraction of pixels that are not the white background."""
    return float((image != 255).any(axis=2).mean())


def dark_pixels(image: NDArray[np.uint8]) -> int:
    return int((image.max(axis=2) < 60).sum())


def test_box_fills_the_centre_not_the_corners(renderer: OffscreenRenderer) -> None:
    # No edges: in the iso view the centre is the corner where three edges meet.
    image = renderer.render(red_box(), width=160, height=120, edges=False)
    assert image.shape == (120, 160, 3) and image.dtype == np.uint8
    centre = image[60, 80].astype(int)
    assert centre[0] > centre[1] + 40 and centre[0] > centre[2] + 40  # red
    for y, x in ((0, 0), (0, 159), (119, 0), (119, 159)):
        assert tuple(image[y, x]) == (255, 255, 255)
    assert 0.2 < coverage(image) < 0.95


def test_edges_are_drawn_dark(renderer: OffscreenRenderer) -> None:
    scene = red_box()
    with_edges = renderer.render(scene, width=200, height=150)
    without = renderer.render(scene, width=200, height=150, edges=False)
    assert dark_pixels(with_edges) > 50
    assert dark_pixels(without) == 0


def test_views_and_projection_change_the_image(renderer: OffscreenRenderer) -> None:
    # Lighting follows the camera, so the front and top views of the 2x1x1 box
    # (two 2x1 faces head-on) are the same picture: flatten it to tell them apart.
    flat = red_box((2, 1, 0.5))
    images = {
        view: renderer.render(flat, width=120, height=90, view=view)
        for view in ("iso", "front", "top")
    }
    assert not np.array_equal(images["iso"], images["front"])
    assert not np.array_equal(images["front"], images["top"])
    scene = red_box()
    camera = OrbitCamera(orthographic=True)
    camera.set_view("front")
    lo, hi = scene.bounds()
    camera.fit(lo, hi, 120 / 90)
    ortho = renderer.render(scene, width=120, height=90, camera=camera)
    # Seen head-on orthographically, the 2x1 face is a crisp rectangle.
    rows = np.flatnonzero((ortho != 255).any(axis=2).any(axis=1))
    cols = np.flatnonzero((ortho != 255).any(axis=2).any(axis=0))
    width, height = cols[-1] - cols[0] + 1, rows[-1] - rows[0] + 1
    assert width / height == pytest.approx(2.0, rel=0.08)


def test_origin_arrows_are_drawn_on_top(renderer: OffscreenRenderer) -> None:
    def coloured(image: NDArray[np.uint8], k: int) -> int:
        c = image.astype(int)
        others = np.delete(c, k, axis=2)
        return int((c[:, :, k] > others.max(axis=2) + 60).sum())

    scene = red_box()  # the origin is a corner of the box, at the back
    plain = renderer.render(scene, width=200, height=150, view="front")
    shown = renderer.render(scene, width=200, height=150, view="front", origin=True)
    assert coloured(plain, 1) == 0 and coloured(plain, 2) == 0
    # Seen from the front, Y points away: X (red on red is not told apart)
    # and Z show, and the letters.
    assert coloured(shown, 2) > 20
    iso = renderer.render(scene, width=400, height=300, origin=True)
    assert coloured(iso, 1) > 20 and coloured(iso, 2) > 20


def test_alignment_triad_is_drawn(renderer: OffscreenRenderer) -> None:
    import math

    from step21_render.alignment import Solved, rodrigues
    from step21_render.render import alignment_colors, origin_arrows, origin_labels

    def light(image: NDArray[np.uint8], k: int) -> int:
        """Pixels of the light colour of axis k (lighter than the plain axis)."""
        target = np.array([round(255 * c) for c in alignment_colors()[k]])
        c = image.astype(int)
        near = np.abs(c - target).max(axis=2) < 30
        tinted = c[:, :, k] > np.delete(c, k, axis=2).max(axis=2) + 30
        return int((near & tinted).sum())

    scene = red_box()
    turned = Solved(
        rodrigues(np.array([0.0, 0, 1]), math.pi / 4), np.array([0.5, 0.5, 1.0])
    )
    plain = renderer.render(scene, width=400, height=300)
    shown = renderer.render(scene, width=400, height=300, alignment=turned)
    assert light(plain, 1) == 0
    assert light(shown, 1) > 20 and light(shown, 2) > 20
    assert (plain != shown).any()
    # The arrows run along the rows of R from T; letters get a prime.
    axes = turned.rotation
    arrows = origin_arrows(1.0, axes)
    tips = arrows[np.argmax(arrows[:, :3] @ axes[0]), :3]
    assert np.allclose(tips, axes[0], atol=1e-9)
    assert len(origin_labels(1.0, np.eye(3)[0], np.eye(3)[1], axes, prime=True)) > len(
        origin_labels(1.0, np.eye(3)[0], np.eye(3)[1])
    )


def test_picked_faces_are_tinted(renderer: OffscreenRenderer) -> None:
    scene = red_box()
    body = scene.bodies[0]
    plain = renderer.render(scene, width=200, height=150)
    tinted = renderer.render(
        scene, width=200, height=150, picked_faces=[(0, f) for f in body.face_ranges]
    )
    assert (plain != tinted).any()


def test_tints_follow_the_placed_body(renderer: OffscreenRenderer) -> None:
    b = Brep()
    b.rep([add_box(b, (0, 0, 0), (1, 1, 1)), add_box(b, (3, 0, 0), (4, 1, 1))])
    scene = build_scene(step21.loads(b.text()))
    faces = list(scene.bodies[0].face_ranges)
    one = renderer.render(
        scene, width=200, height=150, picked_faces=[(0, f) for f in faces]
    )
    other = renderer.render(
        scene,
        width=200,
        height=150,
        picked_faces=[(1, f) for f in scene.bodies[1].face_ranges],
    )
    assert (one != other).any()


def test_taken_faces_are_tinted(renderer: OffscreenRenderer) -> None:
    scene = red_box()
    faces = list(scene.bodies[0].face_ranges)
    plain = renderer.render(scene, width=200, height=150)
    taken = renderer.render(
        scene, width=200, height=150, taken_faces=[(0, f) for f in faces]
    )
    picked = renderer.render(
        scene, width=200, height=150, picked_faces=[(0, f) for f in faces]
    )
    both = renderer.render(
        scene,
        width=200,
        height=150,
        picked_faces=[(0, f) for f in faces],
        taken_faces=[(0, f) for f in faces],
    )
    assert (plain != taken).any() and (taken != picked).any()
    assert np.array_equal(both, picked)  # the picked tint wins


def test_background_and_empty_scene(renderer: OffscreenRenderer) -> None:
    empty = build_scene(step21.loads(Brep().text()))
    image = renderer.render(empty, width=32, height=24, background=(0.0, 0.0, 0.0))
    assert not image.any()
    with pytest.raises(ValueError, match="positive"):
        renderer.render(empty, width=0, height=10)


def test_corpus_part_renders(renderer: OffscreenRenderer) -> None:
    scene = load_scene(DATA_DIR / "nist_ctc_01_asme1_ap242-e1.stp", quality="draft")
    image = renderer.render(scene, width=320, height=240)
    assert 0.1 < coverage(image) < 0.9


def test_gpu_scene_resources_are_released() -> None:
    try:
        ctx = create_offscreen_context()
    except GLUnavailableError as exc:
        pytest.skip(str(exc))
    try:
        gpu = GpuScene(ctx, red_box())
        camera = OrbitCamera()
        gpu.fit_camera(camera, 1.0)
        assert camera.distance > 0
        gpu.release()
        gpu.release()  # idempotent
    finally:
        ctx.release()


def test_missing_gl_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    import moderngl

    def boom(**_: object) -> None:
        raise RuntimeError("no GPU here")

    monkeypatch.setattr(moderngl, "create_standalone_context", boom)
    with pytest.raises(GLUnavailableError, match="no GPU here"):
        OffscreenRenderer()


def test_backend_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    import moderngl

    from step21_render.render import GL_BACKEND_ENV

    calls: list[dict[str, object]] = []

    def record(**kwargs: object) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(moderngl, "create_standalone_context", record)
    monkeypatch.setenv(GL_BACKEND_ENV, "egl")
    create_offscreen_context()
    monkeypatch.delenv(GL_BACKEND_ENV)
    create_offscreen_context()
    assert calls == [{"require": 330, "backend": "egl"}, {"require": 330}]
