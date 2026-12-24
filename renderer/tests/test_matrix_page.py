"""Coordinate Systems > Matrix: an alignment's transform, copyable."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from step21_render.alignment import Solved, rodrigues
from step21_render.alignment_store import Alignment
from step21_render.gui import Rect, Ui, UiInput
from step21_render.gui.panel import InfoPanel, ViewState
from step21_render.gui.panel.alignments_page import AlignmentsPage
from step21_render.gui.panel.matrix_page import MatrixPage, matrix_text
from step21_render.scene import Scene, SceneStats

TALL = Rect(0, 0, InfoPanel.width(2), 2000)
TURN = Solved(rodrigues(np.array([0.0, 0, 1]), math.pi / 2), np.array([1.0, 2, 3]))


def numbers(line: str) -> list[float]:
    return [float(x) for x in line.split()]


def test_matrix_text() -> None:
    r = matrix_text(TURN, False, "R").splitlines()
    assert len(r) == 3
    assert np.allclose(numbers(r[0]), [0, -1, 0]) or np.allclose(
        numbers(r[0]), [0, 1, 0]
    )
    assert np.allclose([numbers(x) for x in r], TURN.rotation, atol=1e-12)
    inverse = matrix_text(TURN, True, "R").splitlines()
    assert np.allclose([numbers(x) for x in inverse], TURN.rotation.T, atol=1e-12)
    assert np.allclose(numbers(matrix_text(TURN, False, "T")), [1, 2, 3])
    everything = matrix_text(TURN, False, "all").splitlines()
    assert len(everything) == 5
    assert everything[0] == "# column vectors: p' = R (p - T)"
    assert (
        matrix_text(TURN, True, "all").splitlines()[0]
        == "# column vectors: p = Rt p' + T"
    )
    # Rows of R are the alignment axes; R maps the X' axis onto (1, 0, 0).
    assert np.allclose(TURN.rotation @ TURN.rotation[0], [1, 0, 0])


def test_numbers_round_trip() -> None:
    odd = Solved(
        rodrigues(np.array([1.0, 2, 3]), 0.7), np.array([1e-9, -123456.789, 0.1])
    )
    rows = [numbers(x) for x in matrix_text(odd, False, "R").splitlines()]
    assert np.abs(np.array(rows) - odd.rotation).max() < 1e-12
    assert np.allclose(
        numbers(matrix_text(odd, False, "T")), odd.origin, rtol=0, atol=1e-12
    )


def empty_scene() -> Scene:
    return Scene(name="x.stp", bodies=[], stats=SceneStats())


class Driver:
    def __init__(self, page: MatrixPage) -> None:
        self.page = page
        self.panel = InfoPanel(empty_scene(), [page])
        self.ui = self.frame()

    def frame(self, mouse: tuple[float, float] | None = None) -> Ui:
        self.ui = Ui(UiInput(mouse=mouse, clicked=mouse is not None), 2)
        self.panel.build(self.ui, TALL, ViewState())
        return self.ui

    def click(self, key: str) -> None:
        self.frame()
        r = self.ui.widgets[key]
        self.frame((r.x + r.w / 2, r.y + r.h / 2))
        self.frame()


def source_with(*alignments: Alignment) -> AlignmentsPage:
    page = AlignmentsPage(empty_scene(), None)
    page.alignments = list(alignments)
    return page


def test_page_copies_and_switches() -> None:
    a = Alignment("Part A")
    a.solved = TURN
    copied: list[str] = []
    page = MatrixPage(source_with(a), copied.append)
    d = Driver(page)
    assert page.shown() is TURN  # the only alignment is chosen
    d.click("matrix:copy-all")
    assert copied[-1] == matrix_text(TURN, False, "all")
    assert "p' = R (p - T)" in "\n".join(page.lines)
    d.click("matrix:copy-r")
    assert copied[-1] == matrix_text(TURN, False, "R")
    d.click("matrix:copy-t")
    assert copied[-1] == matrix_text(TURN, False, "T")
    d.click("matrix:inverse")
    assert page.inverse
    d.click("matrix:copy-all")
    assert copied[-1] == matrix_text(TURN, True, "all")
    text = "\n".join(page.lines)
    assert "p = Rt p' + T" in text
    assert "90" in text  # the axis/angle, in degrees
    d.click("matrix:forward")
    assert not page.inverse


def test_choosing_among_alignments() -> None:
    a, b = Alignment("A"), Alignment("B")
    a.solved, b.solved = TURN, Solved(np.eye(3), np.zeros(3))
    page = MatrixPage(source_with(a, b), None)
    d = Driver(page)
    assert "matrix:copy-all" not in d.ui.widgets  # no clipboard: no buttons
    d.click("matrix:item:1")
    assert page.shown() is b.solved
    # Removing the chosen alignment falls back to the first.
    page.source.alignments.pop()
    d.frame()
    assert page.shown() is TURN


def test_no_alignments() -> None:
    page = MatrixPage(source_with(), None)
    Driver(page)
    assert "No alignments yet" in "\n".join(page.lines)
    assert page.shown() is None


def test_unsolved_alignment() -> None:
    page = MatrixPage(source_with(Alignment("A")), None)
    Driver(page)
    assert page.shown() is None
    assert "not solved" in "\n".join(page.lines)


def test_the_unit_is_shown(tmp_path: Path) -> None:
    del tmp_path
    scene = empty_scene()
    scene.length_unit = 25.4
    a = Alignment("A")
    a.solved = TURN
    source = AlignmentsPage(scene, None)
    source.alignments = [a]
    page = MatrixPage(source, None)
    panel = InfoPanel(scene, [page])
    panel.build(Ui(UiInput(), 2), TALL, ViewState())
    assert "(in)" in "\n".join(page.lines)


def test_the_chosen_alignment_is_kept_by_name() -> None:
    a, b, c = Alignment("A"), Alignment("B"), Alignment("C")
    for x in (a, b, c):
        x.solved = Solved(np.eye(3), np.zeros(3))
    c.solved = TURN
    page = MatrixPage(source_with(a, b, c), None)
    d = Driver(page)
    d.click("matrix:item:2")
    page.source.alignments.remove(a)
    d.frame()
    assert page.shown() is TURN
