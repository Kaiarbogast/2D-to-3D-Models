"""Bringing the drawing to the working size (private).

The drawing is cropped to what was actually drawn and scaled so that its
longer side fills the working grid.  Each working pixel is decided by a vote
of the picture pixels it covers - with one twist: anything thinner than a
working pixel (a pen line) would lose every vote, so thin lines are found
first and given priority.  That keeps outlines black and unbroken.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._grid import block_sum, bounding_box, label_equal, open_square, uniform_cover
from ._palette import NONE

__all__ = ["Fit", "fit_to_grid", "fill_pockets", "stretch_indices"]

_THIN_SHARE = 0.12
"""A thin line must cover at least this share of a working pixel's drawn
area to win it from the surrounding colour."""


def stretch_indices(source: int, target: int) -> np.ndarray:
    """For each of ``target`` evenly spread sample positions, the index of
    the source pixel it falls on.  With ``target >= source`` every source
    pixel is used at least once."""
    idx = ((np.arange(target, dtype=np.float64) + 0.5) * (source / float(target))).astype(np.int64)
    return np.minimum(idx, source - 1)


@dataclass(frozen=True)
class Fit:
    cells: np.ndarray
    """(rows, cols) int64 working grid: colour number, or -1 for background."""
    box: tuple[int, int, int, int]
    """(col_min, row_min, col_max, row_max) of the drawing in the source map."""
    factor: int
    """Sub-samples per working pixel along each side."""
    rows_of: np.ndarray
    cols_of: np.ndarray
    """Source row / column (relative to ``box``) of every sub-sample."""

    def back_project(self, keep: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        """Map a yes/no choice per working pixel back onto the source map.

        A source pixel is kept when any of its sub-samples lies in a kept
        working pixel.  Returns a bool array of ``shape``.
        """
        x0, y0, x1, y1 = self.box
        fine = np.repeat(np.repeat(keep, self.factor, axis=0), self.factor, axis=1)
        row_start = np.searchsorted(self.rows_of, np.arange(y1 - y0 + 1))
        col_start = np.searchsorted(self.cols_of, np.arange(x1 - x0 + 1))
        part = np.logical_or.reduceat(fine, row_start, axis=0)
        part = np.logical_or.reduceat(part, col_start, axis=1)
        out = np.zeros(shape, dtype=bool)
        out[y0 : y1 + 1, x0 : x1 + 1] = part
        return out


def _thin_lines(fine: np.ndarray, inside: np.ndarray, factor: int) -> np.ndarray:
    """Mark the sub-samples that belong to something thinner than a working
    pixel: no ``factor`` x ``factor`` square of their own colour covers them
    *and* none covers a direct neighbour of the same colour.  The second
    condition leaves out the ragged rim of broad areas, which is not a line.
    """
    core = uniform_cover(fine, factor)
    near = core.copy()
    h, w = fine.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ys = slice(max(0, dy), h + min(0, dy))
            xs = slice(max(0, dx), w + min(0, dx))
            yq = slice(max(0, -dy), h + min(0, -dy))
            xq = slice(max(0, -dx), w + min(0, -dx))
            near[ys, xs] |= core[yq, xq] & (fine[yq, xq] == fine[ys, xs])
    return inside & ~near


def fill_pockets(cells: np.ndarray, paper_color: int) -> np.ndarray:
    """Give background pixels that scaling has cut off from the outside the
    colour number ``paper_color``.

    Background must always connect to the rim of the picture; a pocket of
    paper that the drawing closes off is part of the drawing (like the white
    of an eye).  Returns ``cells`` itself when there is no such pocket.
    """
    empty = np.ones((cells.shape[0] + 2, cells.shape[1] + 2), dtype=bool)
    empty[1:-1, 1:-1] = cells < 0
    areas, _ = label_equal(empty, 4)
    pockets = (empty & (areas != areas[0, 0]))[1:-1, 1:-1]
    if not pockets.any():
        return cells
    return np.where(pockets, paper_color, cells)


def fit_to_grid(drawing: np.ndarray, labels: np.ndarray, colors: int, side: int) -> Fit:
    """Crop the drawing and scale it so its longer side is ``side`` pixels.

    Inputs
        drawing  (h, w) bool map of the drawing (at least one True pixel)
        labels   (h, w) uint8 colour numbers (NONE outside the drawing)
        colors   number of colour numbers in use
        side     length of the longer side of the result, in working pixels

    Output
        A Fit whose ``cells`` hold a colour number for every working pixel
        of the drawing and -1 elsewhere.
    """
    box = bounding_box(drawing)
    assert box is not None
    x0, y0, x1, y1 = box
    h, w = y1 - y0 + 1, x1 - x0 + 1
    longest = max(h, w)
    rows = side if h >= w else max(1, int(round(h * side / float(longest))))
    cols = side if w >= h else max(1, int(round(w * side / float(longest))))
    factor = max(1, -(-h // rows), -(-w // cols))
    rows_of = stretch_indices(h, rows * factor)
    cols_of = stretch_indices(w, cols * factor)
    inside = drawing[y0 : y1 + 1, x0 : x1 + 1][rows_of][:, cols_of]
    fine = labels[y0 : y1 + 1, x0 : x1 + 1][rows_of][:, cols_of]
    fine = np.where(inside, fine, NONE)

    if factor == 1:
        cells = np.where(inside, fine.astype(np.int64), -1)
        return Fit(cells, box, factor, rows_of, cols_of)

    half = (factor + 1) // 2
    drawn = block_sum(inside, factor)
    solid = drawn * 2 >= factor * factor
    thin_shape = inside & ~open_square(inside, factor)
    mask = solid | (block_sum(thin_shape, factor) >= half)
    if not mask.any():
        mask = drawn > 0

    block = (np.arange(rows * factor) // factor)[:, None] * cols + (np.arange(cols * factor) // factor)[None, :]
    slot = block * colors + fine.astype(np.int64)
    votes = np.bincount(slot[inside], minlength=rows * cols * colors).reshape(rows, cols, colors)
    thin_line = _thin_lines(fine, inside, factor)
    thin_votes = np.bincount(slot[thin_line], minlength=rows * cols * colors).reshape(rows, cols, colors)
    needed = np.maximum(half, np.ceil(_THIN_SHARE * drawn))[:, :, None]
    thin_votes = np.where(thin_votes >= needed, thin_votes, 0)
    by_line = thin_votes.max(axis=2) > 0
    # a tie goes to the rarer colour: a line exactly one working pixel wide
    # that straddles two pixels would otherwise lose both of them
    totals = np.bincount(fine[inside].astype(np.int64), minlength=colors)
    rank = np.empty(colors, dtype=np.int64)
    rank[np.argsort(totals, kind="stable")] = np.arange(colors)
    bonus = 0.5 * (colors - rank) / float(colors + 1)
    cells = np.where(
        by_line, (thin_votes + bonus).argmax(axis=2), (votes + bonus).argmax(axis=2)
    ).astype(np.int64)
    cells[~mask] = -1
    return Fit(cells, box, factor, rows_of, cols_of)
