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

from ._fit import fill_pockets, fit_blocks, fit_to_grid
from ._grid import bounding_box, label_equal
from ._reading import MARGIN
from ._regions import rescue, segment, smooth_cells

__all__ = ["Sheet", "Raster", "paper_slot", "to_raster", "to_frame", "picture_scale"]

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
    crowded: tuple[tuple[int, bool], ...] = ()
    """Only from ``to_frame`` with ``base``: the extra drawings that could
    not keep a part of theirs because the stack had too many regions, each
    with a yes/no: did such a part touch anything else?"""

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


def to_frame(
    sheet: Sheet,
    factor: int,
    fraction: float,
    settle: Callable[[np.ndarray], np.ndarray] | None = None,
    half_alone: np.ndarray | None = None,
    papers: dict[int, int] | None = None,
    barred: np.ndarray | None = None,
    base: np.ndarray | None = None,
    floor: float | None = None,
) -> Raster | None:
    """Number the regions of a sheet that is already laid out on its working
    grid (a stack of drawings, rule A8): working pixel (r, c) is the block of
    ``factor`` x ``factor`` sheet pixels starting at (r * factor, c * factor).

    Unlike ``to_raster`` nothing is cropped, scaled or fitted again: the
    working grid is exactly the frame the caller chose, margin included.
    And the stack as a whole closes nothing off (rule A9): what is drawing
    and what is paper was settled picture by picture before the sheet was
    made, so paper that the pictures of a stack surround only together stays
    background.  Only what scaling shuts within ONE drawing is given to that
    drawing, as it is when the drawing is read on its own (``papers``).

    Inputs
        sheet       the drawings; its height and width are multiples of
                    ``factor``
        factor      sheet pixels per working pixel along each side (1 or more)
        fraction    ``min_region_fraction``
        settle      optional: called with the working pixels as first decided
                    ((rows, cols) int64 colour numbers, -1 = background); it
                    returns the ones to use.  The stack uses it to put back
                    the base drawing exactly as it was read on its own.
        half_alone  optional (rows, cols) bool: the working pixels that one
                    of the drawings on its own covers at least half of (see
                    ``fit_blocks``)
        papers      optional: for every drawing (the numbers in
                    ``sheet.groups``) the colour number for paper that this
                    drawing, by itself, closes off on the working grid
                    (see ``_close_alone``); without it no background is
                    closed off at all
        barred      optional (rows, cols) bool: working pixels where
                    something was rubbed out - background there is never
                    closed off
        base        optional, for a stack whose base keeps its own regions
                    (rule A10): (rows, cols) int64, the base's own reading
                    on this working grid - one colour number of its own for
                    every region of that reading (the numbers ``settle``
                    puts in), -1 where the base has no drawing.  A region
                    that still has every one of its working pixels comes out
                    exactly as it is - whatever lies next to it.  And the
                    base's regions take over nothing of another drawing:
                    where a part of another drawing is too small to stay and
                    is left out, the base shows again as far as it has
                    drawing there (and nothing was rubbed out there), and
                    the rest becomes background.
        floor       with ``base``: the smallest size a region of the base
                    may have (the one it has when the base is read on its
                    own); the other drawings' regions are measured against
                    the whole stack.  When there are too many regions, those
                    of the other drawings are given up first (see
                    ``Raster.crowded``).

    Output
        The Raster - its outermost rows and columns are always background -
        or None when no working pixel is left to show.
    """
    cells = fit_blocks(sheet.drawing, sheet.labels, sheet.count, factor, half_alone)
    cells = smooth_cells(cells, len(sheet.shades))
    if settle is not None:
        cells = settle(cells)
    cells = cells.copy()
    cells[0, :] = cells[-1, :] = -1
    cells[:, 0] = cells[:, -1] = -1
    if not (cells >= 0).any():
        return None
    if papers and sheet.groups:
        cells = _close_alone(cells, sheet.groups, papers, barred)
    groups = list(sheet.groups) if sheet.groups else None
    crowded: dict[int, bool] = {}
    if base is None or floor is None or groups is None:
        seg = segment(cells, len(sheet.shades), fraction, groups, smooth=False)
    else:
        colours = len(sheet.shades)
        of_other = np.asarray(groups, dtype=np.int64) != 0
        whole = np.bincount(base[base >= 0], minlength=colours)  # the size of every region of the base
        while True:
            sizes = np.bincount(cells[cells >= 0], minlength=colours)
            keep = set(np.flatnonzero((whole > 0) & (sizes == whole)).tolist())
            seg = segment(cells, colours, fraction, groups, smooth=False, floor=floor, keep=keep)
            for picture, touched in seg.crowded:  # in whichever round it happened
                crowded[picture] = crowded.get(picture, False) or touched
            # what was left out of another drawing: the base shows again
            # there.  Every round takes working pixels from the other
            # drawings and gives them none, so this ends.
            gone = (seg.labels == 0) & (base >= 0) & (cells >= 0)
            gone &= of_other[np.maximum(cells, 0)]
            if barred is not None:
                gone &= ~barred
            if not gone.any():
                break
            cells = np.where(gone, base, cells)
    rows, cols = seg.labels.shape
    box = bounding_box(seg.labels > 0)
    assert box is not None
    sx, sy = sheet.fx * factor, sheet.fy * factor
    return Raster(
        labels=seg.labels.astype(np.uint8),
        numbers=tuple(seg.palette_index),
        sheet=sheet,
        ox=sheet.left,
        sx=sx,
        oy=sheet.top,
        sy=sy,
        across=float(max((box[2] - box[0] + 1) * sx, (box[3] - box[1] + 1) * sy)),
        inner=(1, 1, cols - 2, rows - 2),
        crowded=tuple(sorted(crowded.items())),
    )


def _close_alone(
    cells: np.ndarray,
    groups: tuple[int, ...],
    papers: dict[int, int],
    barred: np.ndarray | None,
) -> np.ndarray:
    """Give paper that ONE drawing of a stack closes off on the working grid
    to that drawing.

    A stack closes nothing off as a whole (rule A9).  But bringing a drawing
    to working size can shut a slit in it that was open by a hair - just as
    it can when the drawing is read on its own (``fill_pockets``) - and the
    paper behind is then that drawing's own.

    Inputs
        cells   (rows, cols) int64 colour numbers, -1 = background
        groups  for every colour number, the drawing it belongs to
        papers  for a drawing, the colour number its closed-off paper gets
        barred  optional (rows, cols) bool, see ``to_frame``

    Output
        The working pixels to use (``cells`` itself when nothing changes).
        An area of background (joined through pixel sides) is closed off
        only when it cannot reach the rim of the grid without crossing
        working pixels of one single drawing; it then goes to that drawing
        (the one with most of its edge, if several qualify).  Paper that
        several drawings shut in only together stays background, and so
        does an area that holds a ``barred`` working pixel.
    """
    high, wide = cells.shape
    empty = np.ones((high + 2, wide + 2), dtype=bool)
    empty[1:-1, 1:-1] = cells < 0
    areas, _ = label_equal(empty, 4)
    inner = areas[1:-1, 1:-1]
    shut = (cells < 0) & (inner != areas[0, 0])
    if not shut.any():
        return cells
    if barred is not None and (shut & barred).any():
        shut &= ~np.isin(inner, np.unique(inner[shut & barred]))
        if not shut.any():
            return cells
    ids, first = np.unique(inner[shut], return_index=True)
    spots = np.flatnonzero(shut)[first]  # one working pixel of every area
    index = np.zeros(int(inner.max()) + 1, dtype=np.int64)
    index[ids] = np.arange(ids.size)
    group_of = np.asarray(groups, dtype=np.int64)
    owner = np.where(cells >= 0, group_of[np.maximum(cells, 0)], -1)
    width = int(group_of.max()) + 1
    votes = np.zeros(ids.size * width, dtype=np.int64)
    for here, there in (
        ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
        ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
        ((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
        ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
    ):
        touching = shut[here] & (owner[there] >= 0)
        votes += np.bincount(index[inner[here][touching]] * width + owner[there][touching], minlength=votes.size)
    table = votes.reshape(ids.size, width)

    reached: dict[int, np.ndarray] = {}

    def reaches_rim(number: int) -> np.ndarray:
        """Working pixels from which the rim of the grid can be reached
        without crossing drawing ``number``."""
        if number not in reached:
            free = np.ones((high + 2, wide + 2), dtype=bool)
            free[1:-1, 1:-1] = owner != number
            parts, _ = label_equal(free, 4)
            reached[number] = (parts[1:-1, 1:-1] == parts[0, 0]).ravel()
        return reached[number]

    given = np.full(ids.size, -1, dtype=np.int64)
    for i in range(ids.size):
        for number in np.argsort(-table[i], kind="stable").tolist():
            if table[i, number] == 0:
                break
            if number in papers and not reaches_rim(number)[spots[i]]:
                given[i] = papers[number]
                break
    if not (given >= 0).any():
        return cells
    out = cells.copy()
    out[shut] = given[index[inner[shut]]]
    return out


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
