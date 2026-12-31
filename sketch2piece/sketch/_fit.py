"""Bringing the drawing to the working size (private).

The drawing is cropped to what was actually drawn and scaled so that its
longer side fills the working grid.  Each working pixel is decided by a vote
of the picture pixels it covers - with one twist: a pen line about as wide
as a working pixel, or thinner, can lose every vote (half of it falls on
one working pixel, half on the next), so such lines are found first and
given priority.  That keeps outlines black and unbroken, and with them the
colours they hold apart.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._grid import block_sum, bounding_box, label_equal, open_square, uniform_cover, window_sum
from ._palette import NONE

__all__ = ["Fit", "fit_to_grid", "fit_blocks", "fill_pockets", "stretch_indices"]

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


def _narrow_square(factor: int) -> int:
    """Side of the smallest square a line must hold to count as 'medium'
    rather than 'thin' (see ``_line_parts``)."""
    return factor + 1 - factor % 2


def _line_parts(
    fine: np.ndarray, inside: np.ndarray, factor: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the sub-samples that belong to lines: things too narrow to be
    sure of a working pixel in a plain vote.

    Returns three yes/no maps:

    thin    no square ``_narrow_square(factor)`` across in its own colour
            covers the sub-sample.  Such a line can fall half on one working
            pixel and half on the next and lose both.
    medium  such a square covers it, but no square ``2 * factor - 1``
            across does - only that size holds a whole working pixel
            wherever it lies.  A line like this wins most of the time but
            can still be outvoted where it bends or changes width.
    joins   the thin sub-samples that hold two parts of their colour
            together (take one away and a one-pixel line falls in two).

    Left out of thin and medium: broad areas and the sub-samples lying
    right against one (the ragged rim of an area is not a line) - except
    the sub-sample where a line joins the area.  It is one that holds two
    parts of its colour together and stays, so the line is not cut off from
    what it runs into.
    """
    narrow = _narrow_square(factor)
    covered = uniform_cover(fine, narrow)
    broad = max(narrow, 2 * factor - 1)
    core = covered if broad == narrow else uniform_cover(fine, broad)
    h, w = fine.shape
    padded = np.full((h + 2, w + 2), -1, dtype=np.int16)
    padded[1:-1, 1:-1] = fine
    core_padded = np.zeros((h + 2, w + 2), dtype=bool)
    core_padded[1:-1, 1:-1] = core
    # the eight neighbours, walking round the sub-sample: E, NE, N, NW, W, SW, S, SE
    ring = ((0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1))
    same = []
    by_core = np.zeros((h, w), dtype=bool)
    for dy, dx in ring:
        there = padded[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx] == fine
        same.append(there)
        by_core |= there & core_padded[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx]
    # how many separate parts of its own colour the sub-sample touches
    # (the classic count: a missing side neighbour followed, going round,
    # by a present one starts a new part)
    parts = np.zeros((h, w), dtype=np.int8)
    for k in (0, 2, 4, 6):
        parts += ~same[k] & (same[k + 1] | same[(k + 2) % 8])
    joining = parts >= 2
    line = inside & ~core & (~by_core | joining)
    thin = line & ~covered
    return thin, line & covered, thin & joining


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

    cells = _vote(inside, fine, colors, rows, cols, factor, _rarity(inside, fine, colors))
    return Fit(cells, box, factor, rows_of, cols_of)


def _rarity(inside: np.ndarray, fine: np.ndarray, colors: int) -> np.ndarray:
    """For every colour number a rank, 0 = the commonest in the drawing as a
    whole, ``colors - 1`` = the rarest (ties: the lower number counts as rarer)."""
    totals = np.bincount(fine[inside].astype(np.int64), minlength=colors)
    rank = np.empty(colors, dtype=np.int32)
    rank[np.argsort(totals, kind="stable")] = np.arange(colors, dtype=np.int32)
    return np.int32(colors - 1) - rank


def _vote(inside: np.ndarray, fine: np.ndarray, colors: int, rows: int, cols: int, factor: int,
          rarity: np.ndarray, half_alone: np.ndarray | None = None, last_resort: bool = True) -> np.ndarray:
    """Decide every working pixel from its ``factor`` x ``factor`` sub-samples.

    Inputs
        inside  (rows * factor, cols * factor) bool: sub-samples on the drawing
        fine    same shape, colour number per sub-sample (NONE where not
                ``inside``)
        colors  number of colour numbers in use
        rarity  for every colour number its rank, rarest highest (all
                different, below ``colors``): who wins a tie
        half_alone   optional (rows, cols) bool, for stacked drawings: the
                working pixels that ONE drawing on its own covers at least
                half of.  Being half drawn on makes a working pixel part of
                the drawing only there - two drawings that each cover a
                little of it do not add up (rule A9).
        last_resort  True: when no working pixel at all qualifies, every one
                with anything drawn on it is taken

    Output
        (rows, cols) int64: a colour number for every working pixel of the
        drawing, -1 elsewhere.
    """
    if factor == 1:
        return np.where(inside, fine.astype(np.int64), -1)

    half = (factor + 1) // 2
    drawn = block_sum(inside, factor)
    block = (np.arange(rows * factor) // factor)[:, None] * cols + (np.arange(cols * factor) // factor)[None, :]
    slot = block * colors + fine.astype(np.int64)

    def count(which: np.ndarray) -> np.ndarray:
        """Per working pixel and colour: how many of these sub-samples."""
        tally = np.bincount(slot[which], minlength=rows * cols * colors)
        return tally.astype(np.int32).reshape(rows, cols, colors)

    votes = count(inside)
    thin, medium, joins = _line_parts(fine, inside, factor)
    has_thin = count(thin) > 0
    line_votes = count(thin | medium)
    join_votes = count(joins)
    # A line claims a working pixel when
    #  * a thin part of it runs through - at least half a pixel-width of the
    #    line lies there (a slanting line that falls on two working pixels
    #    always has that much in one of them) - and it really is a line
    #    passing through: this working pixel and the eight around it hold
    #    more than two pixel-widths of it (a stray speck, or a nick in the
    #    edge of a colour area, has less), or the piece in this pixel is
    #    what holds two parts of the colour together; or
    #  * enough of the line as a whole lies there - as much as the best of
    #    the (up to four) working pixels a medium line is spread over is
    #    certain to get.
    around = window_sum(window_sum(line_votes, -1, 1, 0), -1, 1, 1)
    share = ((_narrow_square(factor) + 1) // 2) ** 2
    passing = (around > 2 * factor) | (join_votes > 0)
    claims = (has_thin & (line_votes >= half) & passing) | (line_votes >= share)
    del has_thin, around, passing
    by_line = claims.any(axis=2)

    # A working pixel belongs to the drawing when at least half of it is
    # drawn on, when a thin shape (a lone pen line) runs through it, or when
    # a line claims it - the outline round a figure must not lose the
    # pixels it shares with the paper, or the colour inside would leak out.
    solid = drawn * 2 >= factor * factor
    if half_alone is not None:
        solid &= half_alone
    thin_shape = inside & ~open_square(inside, factor)
    mask = solid | (block_sum(thin_shape, factor) >= half) | by_line
    if last_resort and not mask.any():
        mask = drawn > 0

    # Who gets a working pixel.  Where lines claim it: the line with most
    # sub-samples that hold it together there (losing those would break
    # it; a dead end can spare a pixel), then the one with most line there.
    # Everywhere else: the colour with most sub-samples.  Ties go to the
    # colour that is rarer in the drawing as a whole - usually the pen.
    cells = (votes * np.int32(colors) + rarity).argmax(axis=2)
    if by_line.any():
        line_rank = join_votes
        line_rank *= np.int32(factor * factor + 1)
        line_rank += line_votes
        line_rank *= np.int32(colors)
        line_rank += rarity
        line_rank[~claims] = -1
        cells = np.where(by_line, line_rank.argmax(axis=2), cells)
    cells = cells.astype(np.int64)
    cells[~mask] = -1
    return cells


_BAND = 48
"""Working rows decided at a time by ``fit_blocks`` (keeps the tallies small
however many colours a stack of drawings holds)."""

_HALO = 3
"""Working rows looked at beyond a band, so that lines running through its
edge are judged exactly as they would be in one piece."""


def fit_blocks(drawing: np.ndarray, labels: np.ndarray, colors: int, factor: int,
               half_alone: np.ndarray | None = None) -> np.ndarray:
    """Decide the working pixels of a map that is already laid out on the
    working grid: working pixel (r, c) is the block of ``factor`` x
    ``factor`` map pixels starting at (r * factor, c * factor).  Nothing is
    cropped or scaled; the vote is the one ``fit_to_grid`` uses.

    Inputs
        drawing     (rows * factor, cols * factor) bool map of the drawing
        labels      same shape, uint8 colour numbers (NONE outside the drawing)
        colors      number of colour numbers in use
        factor      map pixels per working pixel along each side (1 or more)
        half_alone  optional (rows, cols) bool, for stacked drawings: the
                    working pixels that one drawing on its own covers at
                    least half of (see ``_vote``)

    Output
        (rows, cols) int64: a colour number for every working pixel of the
        drawing, -1 elsewhere (all -1 when nothing is drawn).
    """
    rows, cols = drawing.shape[0] // factor, drawing.shape[1] // factor
    fine = np.where(drawing, labels, NONE)
    if factor == 1 or not drawing.any():
        return np.where(drawing, fine.astype(np.int64), -1)
    rarity = _rarity(drawing, fine, colors)

    def decide(last_resort: bool) -> np.ndarray:
        out = np.full((rows, cols), -1, dtype=np.int64)
        for first in range(0, rows, _BAND):
            last = min(rows, first + _BAND)
            top, bottom = max(0, first - _HALO), min(rows, last + _HALO)
            inside = drawing[top * factor : bottom * factor]
            if not inside.any():
                continue
            part = fine[top * factor : bottom * factor]
            present = np.unique(part[inside]).astype(np.int64)
            slot = np.full(256, NONE, dtype=np.uint8)
            slot[present] = np.arange(present.size, dtype=np.uint8)
            order = np.empty(present.size, dtype=np.int32)
            order[np.argsort(rarity[present], kind="stable")] = np.arange(present.size, dtype=np.int32)
            cells = _vote(inside, slot[part], int(present.size), bottom - top, cols, factor, order,
                          None if half_alone is None else half_alone[top:bottom], last_resort)
            cells = cells[first - top : last - top]
            out[first:last] = np.where(cells >= 0, present[np.maximum(cells, 0)], -1)
        return out

    # the last resort (a drawing so faint that no working pixel qualifies) is
    # for the map as a whole, not for one band of it
    out = decide(False)
    if not (out >= 0).any():
        out = decide(True)
    return out
