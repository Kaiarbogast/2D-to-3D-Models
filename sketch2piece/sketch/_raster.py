"""From a map of flat colours to the finished working raster (private).

A ``Sheet`` is a drawing reduced to colour numbers at whatever size it was
examined at.  ``to_raster`` crops it to what was drawn, scales it onto the
working grid, numbers the regions and tidies specks away - repeating the
scaling when tidying removed something at the rim, so that what is left
always fills the grid - and remembers exactly which part of the source every
working pixel shows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Callable

import numpy as np

from contracts.sketch import MAX_PICTURE_SCALE, MIN_RASTER, SketchOptions

from ._fit import fill_pockets, fit_to_grid
from ._grid import bounding_box
from ._reading import MARGIN
from ._regions import rescue, segment

__all__ = ["Sheet", "Raster", "paper_slot", "to_raster", "picture_scale"]

_ROUNDS = 6

Colour = tuple[int, int, int]


@dataclass(frozen=True)
class Sheet:
    """A drawing as colour numbers, before it is brought to working size."""

    drawing: np.ndarray
    """(h, w) bool: where the drawing is."""
    labels: np.ndarray
    """(h, w) uint8 colour numbers (255 outside the drawing)."""
    count: int
    """How many colour numbers ``labels`` may hold (they run 0..count-1)."""
    shades: tuple[Colour, ...]
    """The colour of every colour number, including ``paper``."""
    paper: int
    """Colour number given to background that scaling closes off."""
    groups: tuple[int, ...] | None
    """For stacked drawings: which drawing each colour number belongs to."""
    left: float
    top: float
    fx: float
    fy: float
    """Map pixel (x, y) shows source position (left + x * fx, top + y * fy)."""
    token: Any = None
    """Whatever the caller wants to find again on the sheet finally used."""


@dataclass(frozen=True)
class Raster:
    labels: np.ndarray
    """(height, width) uint8: 0 = background, 1..N = regions, largest first."""
    numbers: tuple[int, ...]
    """For region id i + 1: the colour number of ``sheet`` it carries."""
    sheet: Sheet
    """The sheet the raster was made from."""
    ox: float
    sx: float
    oy: float
    sy: float
    """Raster column c begins at source position ox + c * sx, row r at
    oy + r * sy (source = whatever the sheet's left/top/fx/fy refer to)."""
    across: float
    """Longer side of what was drawn, in source pixels."""
    inner: tuple[int, int, int, int]
    """(left, top, columns, rows): the part of the raster the drawing was
    scaled onto - everything but the margin."""

    @property
    def shown(self) -> float:
        """Longer side, in source pixels, of the part of the source that the
        drawing's part of the raster shows."""
        return max(self.inner[2] * self.sx, self.inner[3] * self.sy)

    @property
    def span(self) -> int:
        """How many working pixels that longer side was scaled onto.  So
        ``shown / span`` is the number of source pixels one working pixel
        covers - the factor by which the drawing was reduced."""
        _, _, cols, rows = self.inner
        return cols if cols * self.sx >= rows * self.sy else rows

    @property
    def shown_box(self) -> tuple[float, float, float, float]:
        """That part of the source, as (left, top, right, bottom)."""
        left, top, cols, rows = self.inner
        return (
            self.ox + left * self.sx,
            self.oy + top * self.sy,
            self.ox + (left + cols) * self.sx,
            self.oy + (top + rows) * self.sy,
        )


def paper_slot(colors: tuple[Colour, ...], background: Colour, opts: SketchOptions) -> tuple[int, tuple[Colour, ...]]:
    """Which colour number a closed-off pocket of paper should get.

    Returns (number, colour list).  An existing paper-like colour is reused;
    otherwise the paper colour is added to the list if ``max_colors`` leaves
    room, and failing that the nearest existing colour is used.
    """
    shades = tuple(colors)
    if not shades:
        return 0, (background,)
    gaps = [sum((c[i] - background[i]) ** 2 for i in range(3)) for c in shades]
    nearest = min(range(len(shades)), key=lambda i: (gaps[i], i))
    if gaps[nearest] <= opts.background_tolerance**2 or len(shades) >= opts.max_colors:
        return nearest, shades
    return len(shades), shades + (background,)


def _span(labels: np.ndarray) -> int:
    """Longer side of the box around everything drawn (0 if nothing is)."""
    box = bounding_box(labels > 0)
    if box is None:
        return 0
    return max(box[2] - box[0] + 1, box[3] - box[1] + 1)


def to_raster(
    sheet: Sheet,
    side: int,
    fraction: float,
    refine: Callable[[Sheet, np.ndarray], Sheet | None] | None = None,
) -> Raster:
    """Bring a sheet to working size and number its regions.

    Inputs
        sheet     the drawing (at least one drawn pixel)
        side      longer side of the drawing on the working grid
        fraction  ``min_region_fraction``
        refine    optional: called as ``refine(sheet, kept)`` when tidying
                  has removed part of the drawing (``kept`` = what is left);
                  it may return a new, closer-up sheet of what is left, or
                  None to carry on with the same sheet

    Output
        A Raster in which the drawing spans ``side`` working pixels (or all
        but a pixel or two of it), with ``MARGIN`` background pixels on
        every side and at least MIN_RASTER pixels each way.
    """
    used = sheet
    fit = seg = None
    filled = False
    for _ in range(_ROUNDS):
        used = sheet
        fit = fit_to_grid(sheet.drawing, sheet.labels, sheet.count, side)
        cells = fill_pockets(fit.cells, sheet.paper)
        seg = segment(cells, len(sheet.shades), fraction, list(sheet.groups) if sheet.groups else None)
        if _span(seg.labels) >= side - 2:
            filled = True
            break
        kept = sheet.drawing & fit.back_project(seg.labels > 0, sheet.drawing.shape)
        left_over = int(kept.sum())
        if left_over == 0 or left_over >= int(sheet.drawing.sum()):
            break
        closer = refine(sheet, kept) if refine is not None else None
        sheet = closer if closer is not None else replace(sheet, drawing=kept)
    assert fit is not None and seg is not None

    x0, y0, x1, y1 = fit.box
    rows, cols = seg.labels.shape
    step_x = (x1 - x0 + 1) / float(cols)  # map pixels per working pixel
    step_y = (y1 - y0 + 1) / float(rows)
    start_x, start_y = float(x0), float(y0)
    stretch = 1.0
    if not filled:
        stretch = _span(seg.labels) / float(side)
        seg, (col, row, wide, high) = rescue(seg, side, fraction)
        start_x += col * step_x
        start_y += row * step_y
        step_x *= wide
        step_y *= high
        rows, cols = seg.labels.shape

    out_h = max(rows + 2 * MARGIN, MIN_RASTER)
    out_w = max(cols + 2 * MARGIN, MIN_RASTER)
    top, left = (out_h - rows) // 2, (out_w - cols) // 2
    labels = np.zeros((out_h, out_w), dtype=np.uint8)
    labels[top : top + rows, left : left + cols] = seg.labels

    box = bounding_box(sheet.drawing)
    assert box is not None
    across = max((box[2] - box[0] + 1) * sheet.fx, (box[3] - box[1] + 1) * sheet.fy) * stretch
    return Raster(
        labels=labels,
        numbers=tuple(seg.palette_index),
        sheet=used,
        ox=used.left + (start_x - left * step_x) * used.fx,
        sx=step_x * used.fx,
        oy=used.top + (start_y - top * step_y) * used.fy,
        sy=step_y * used.fy,
        across=float(across),
        inner=(left, top, cols, rows),
    )


_NEARLY = 0.025
"""A reduction this little above a whole number counts as that whole number.
(The contract allows up to 0.05; the other half is left as room for the
pixel or so by which the size of a drawing can be uncertain.)"""


def picture_scale(reduced: float) -> int:
    """How many picture pixels to keep per working pixel (rule G12).

    ``reduced`` is k: how many pixels of the original one working pixel
    covers (1 or less when the drawing was not made smaller).  The answer is
    the smallest whole number that is at least k - so the player's drawing
    is never made smaller than it was drawn - and never more than
    MAX_PICTURE_SCALE or less than 1.  A k a hair above a whole number
    (see ``_NEARLY``) counts as that whole number.
    """
    wanted = int(math.ceil(float(reduced) - _NEARLY))
    return max(1, min(MAX_PICTURE_SCALE, wanted))
