"""The four-view preview picture (``preview.png``).

The drawing itself is done by the software renderer in ``_render``; this
file decides where the four cameras stand, puts the four views on one sheet
and labels them.

    1. The model is moved and scaled into a ball of radius 1, turned to face
       each camera and projected straight onto the picture (no perspective),
       so all four views share one scale.
    2. Each view is drawn at twice the wanted size and shrunk, which smooths
       the edges.
    3. A small label names each view.

If a model would need an unreasonable amount of work (hundreds of thousands
of large overlapping triangles) the views are drawn at a lower internal
resolution and enlarged; the caller is told through a warning.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from ._geometry import unit_ball
from ._images import png_bytes
from ._render import SUPERSAMPLE, Paint, choose_resolution, draw_view, light_levels

__all__ = ["render_preview", "BACKGROUND"]

BACKGROUND = (244, 243, 240)
"""The plain light background colour of the picture."""

_FIT = 0.92  # the model's bounding ball fills this share of each view
_SUB_UNITS = 256  # the renderer takes positions in 1/256 of a pixel

_DRAW_CAPTIONS = True  # set to False for a picture with no labels at all
_CAPTION_COLOR = (112, 112, 112)
_CAPTIONS = ("front", "side", "back", "3/4")
_SLOTS = ((0, 0), (0, 1), (1, 0), (1, 1))  # (row, column) of each view
_GLYPHS = {
    "a": (".....", ".....", ".###.", "....#", ".####", "#...#", ".####"),
    "b": ("#....", "#....", "####.", "#...#", "#...#", "#...#", "####."),
    "c": (".....", ".....", ".###.", "#....", "#....", "#...#", ".###."),
    "d": ("....#", "....#", ".####", "#...#", "#...#", "#...#", ".####"),
    "e": (".....", ".....", ".###.", "#...#", "#####", "#....", ".###."),
    "f": ("..##.", ".#...", "####.", ".#...", ".#...", ".#...", ".#..."),
    "i": ("..#..", ".....", ".##..", "..#..", "..#..", "..#..", ".###."),
    "k": ("#....", "#....", "#..#.", "#.#..", "##...", "#.#..", "#..#."),
    "n": (".....", ".....", "####.", "#...#", "#...#", "#...#", "#...#"),
    "o": (".....", ".....", ".###.", "#...#", "#...#", "#...#", ".###."),
    "r": (".....", ".....", "#.##.", "##..#", "#....", "#....", "#...."),
    "s": (".....", ".....", ".####", "#....", ".###.", "....#", "####."),
    "t": (".#...", ".#...", "####.", ".#...", ".#...", ".#..#", "..##."),
    "3": (".###.", "#...#", "....#", "..##.", "....#", "#...#", ".###."),
    "4": ("...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."),
    "/": ("....#", "....#", "...#.", "..#..", ".#...", "#....", "#...."),
}


def _view_matrices() -> list[np.ndarray]:
    """Camera frames for the four views.

    Each is a 3x3 array whose rows are, in model axes: the direction that
    points right on the picture, the direction that points up on the picture,
    and the direction from the model toward the camera.
    """
    front = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    right = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])  # camera on +X
    back = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])  # camera on -Z
    turn = math.radians(35.0)  # camera swung toward the piece's right side (+X)
    tilt = math.radians(20.0)  # and raised, looking slightly down
    st, ct = math.sin(turn), math.cos(turn)
    se, ce = math.sin(tilt), math.cos(tilt)
    three_quarter = np.array(
        [
            [ct, 0.0, -st],
            [-se * st, ce, -se * ct],
            [st * ce, se, ct * ce],
        ]
    )
    return [front, right, back, three_quarter]


def _render_view(
    points: np.ndarray,
    faces: np.ndarray,
    paint: Paint,
    normals: np.ndarray,
    matrix: np.ndarray,
    res: int,
    line_thickness: int,
) -> np.ndarray:
    """Draw one view; returns uint8 (res, res, 3).

    points float64 (N, 3) inside the unit ball, normals float64 (N, 3) unit
    length, matrix one camera frame.
    """
    k = 0.5 * res * _FIT
    half = 0.5 * res
    sx = np.rint((half + (points @ matrix[0]) * k) * _SUB_UNITS).astype(np.int64)
    sy = np.rint((half - (points @ matrix[1]) * k) * _SUB_UNITS).astype(np.int64)
    depth = np.clip(0.5 - 0.5 * (points @ matrix[2]), 0.0, 1.0)  # 0 = nearest
    lit_front, lit_back = light_levels(normals, matrix)
    image, _covered = draw_view(sx, sy, depth, faces, paint, lit_front, lit_back, res, line_thickness, BACKGROUND)
    return image


def _fit(view: np.ndarray, size: int) -> np.ndarray:
    """Bring a drawn view to exactly size x size pixels."""
    res = int(view.shape[0])
    if res == size:
        return view
    method = Image.Resampling.BOX if res > size else Image.Resampling.BILINEAR
    return np.asarray(Image.fromarray(view).resize((size, size), method))


def _draw_captions(sheet: np.ndarray, size: int) -> None:
    """Write a small label in the top-left corner of each view.

    The labels use a built-in 5x7 dot font, so they look the same on every
    computer.  They are left out when the views are too small for a label to
    fit in the corner without possibly touching the model.
    """
    if not _DRAW_CAPTIONS:
        return
    scale = max(1, size // 192)
    margin = max(2, size // 48)
    longest = max(len(text) for text in _CAPTIONS)
    width = (longest * 6 - 1) * scale
    height = 7 * scale
    # the model stays inside a circle of radius FIT * size / 2 around the middle
    dx = 0.5 * size - (margin + width)
    dy = 0.5 * size - (margin + height)
    if dx <= 0 or dy <= 0 or math.hypot(dx, dy) < 0.5 * _FIT * size + 2.0:
        return
    for text, (row, col) in zip(_CAPTIONS, _SLOTS):
        top = row * size + margin
        left = col * size + margin
        for index, char in enumerate(text):
            glyph = _GLYPHS.get(char)
            if glyph is None:
                continue
            for gy, line in enumerate(glyph):
                for gx, mark in enumerate(line):
                    if mark == "#":
                        y = top + gy * scale
                        x = left + (index * 6 + gx) * scale
                        sheet[y:y + scale, x:x + scale] = _CAPTION_COLOR


def render_preview(
    vertices: np.ndarray,
    faces: np.ndarray,
    paint: Paint,
    normals: np.ndarray,
    size: int,
) -> tuple[bytes, list[str]]:
    """Draw the four-view picture and return it as PNG bytes.

    Inputs: vertices float32 (N, 3), faces int32 (M, 3), ``paint`` the
    model's colours (its texture when it has one), normals float32 (N, 3)
    unit length, and ``size`` = the side of one view in pixels.  Output:
    (PNG bytes of a picture 2 * size wide and high, list of plain-language
    warnings).  Layout: front top-left, right side top-right, back
    bottom-left, three-quarter view bottom-right.
    """
    warnings: list[str] = []
    points, _centre, _radius = unit_ball(vertices, faces)
    views = _view_matrices()
    full = size * SUPERSAMPLE
    res, stride = choose_resolution(points, faces, views, full, 0.5 * full * _FIT, len(views))
    drawn_faces = faces if stride == 1 else np.ascontiguousarray(faces[::stride])
    drawn_paint = paint.every(stride)
    if stride > 1:
        warnings.append(
            "preview.png shows only part of the model, coarsely: the model is made of a very large "
            "number of big overlapping triangles, more than can be drawn in reasonable time"
        )
    elif res < size:
        warnings.append(
            "preview.png was drawn at reduced sharpness: the model is made of a very large number "
            "of big overlapping triangles"
        )

    normal_values = normals.astype(np.float64)
    thickness = max(1, int(math.ceil(1.5 * res / size)))

    sheet = np.empty((2 * size, 2 * size, 3), dtype=np.uint8)
    sheet[:] = BACKGROUND
    for matrix, (row, col) in zip(views, _SLOTS):
        view = _render_view(points, drawn_faces, drawn_paint, normal_values, matrix, res, thickness)
        sheet[row * size:(row + 1) * size, col * size:(col + 1) * size] = _fit(view, size)
    _draw_captions(sheet, size)

    return png_bytes(sheet), warnings
