"""Nearly closed outlines enclose (rule G13) (private).

Players rarely close their outlines exactly.  An area of paper that the
drawing almost surrounds - a head whose outline stops a little short of where
it began - is found here and added to the drawing, so that it becomes a
region of the paper's colour instead of staying background.  Nothing is drawn
shut: the added area simply ends at the opening.

How "almost" is judged.  For growing sizes r, everything within r of the
drawing is blocked off; paper that can then no longer be reached from outside
lies behind an opening narrower than about 2 r.  It counts as enclosed when
it is roomy for such an opening: the widest circle that fits inside it must
be several times wider than the opening (how many times is set by
``gap_ratio``).  A letter C, or the space between two legs, never qualifies -
by the time its mouth is blocked off nothing roomy is left behind it.

What is added.  All the paper that hangs together with such a roomy middle,
up to the opening - the area is taken as a whole, so a head whose inside is
crossed by whiskers and a mouth is still one head, chin included.

The drawing itself is never changed here: only paper is added to the yes/no
map of "what belongs to the drawing".
"""

from __future__ import annotations

import math

import numpy as np

from ._grid import bounding_box, label_equal

__all__ = ["chamfer", "enclose"]

_FAR = 1 << 28

_GENEROSITY = 1.75
"""An opening of width g counts as closed when g <= _GENEROSITY * gap_ratio * D
(D = widest circle inside the area).  The contract asks for "closed" up to
0.8 and "open" from 3.0; the sizes tried grow in steps of up to 20 %, so in
effect the limit lies between about 1.45 and 1.75."""

_STEP = 1.2
"""Growth of the sizes tried once they are past ``_EVERY``."""

_EVERY = 8
"""Up to this size every whole number of pixels is tried."""


def chamfer(mask: np.ndarray) -> np.ndarray:
    """Distance from every pixel to the nearest True pixel of ``mask``.

    Returned as int32 in THIRDS of a pixel (a step sideways counts 3, a
    diagonal step 4 - within a few per cent of the true distance at every
    angle).  A mask without any True pixel gives a very large number
    everywhere.
    """
    h, w = mask.shape
    dist = np.where(mask, np.int32(0), np.int32(_FAR))
    ramp = (3 * np.arange(w)).astype(np.int32)
    above = None
    for y in range(h):
        row = dist[y]
        if above is not None:
            row = np.minimum(row, above + 3)
            np.minimum(row[1:], above[:-1] + 4, out=row[1:])
            np.minimum(row[:-1], above[1:] + 4, out=row[:-1])
        row = np.minimum.accumulate(row - ramp) + ramp
        dist[y] = row
        above = row
    below = None
    for y in range(h - 1, -1, -1):
        row = dist[y]
        if below is not None:
            row = np.minimum(row, below + 3)
            np.minimum(row[1:], below[:-1] + 4, out=row[1:])
            np.minimum(row[:-1], below[1:] + 4, out=row[:-1])
        row = np.minimum.accumulate((row + ramp)[::-1])[::-1] - ramp
        dist[y] = row
        below = row
    return dist


def _sizes(limit: int):
    """The opening half-widths tried, smallest first, up to ``limit``."""
    r = 0
    while r <= limit:
        yield r
        r = r + 1 if r < _EVERY else max(r + 1, int(round(r * _STEP)))


def _search(solid: np.ndarray, ratio: float) -> tuple[np.ndarray, int]:
    """Find the almost enclosed areas of a yes/no map of the drawing.

    Inputs
        solid  (h, w) bool, True where the drawing is; the map should be
               cropped to the drawing
        ratio  ``gap_ratio`` (> 0)

    Output
        (pockets, count): a bool map of the paper pixels to add to the
        drawing, and how many separate areas that makes.

    For every size r in turn, everything within r of the drawing is blocked.
    Whenever that cuts something new off from the outside, the cut-off
    middles are looked at: one that is roomy for an opening of about 2 r
    makes an enclosed area of all the paper that hangs together with it
    and is not within r of what can still be reached from outside.  So an
    area is always judged as a whole - a head whose inside is crossed by
    whiskers is still one head - and it ends at its opening.
    """
    h, w = solid.shape
    allow = _GENEROSITY * ratio
    pad = int(math.ceil(allow * min(h, w) / 2.0)) + 3
    grid = np.zeros((h + 2 * pad, w + 2 * pad), dtype=bool)
    grid[pad:-pad, pad:-pad] = solid
    dist = chamfer(grid)
    widest = float(dist[pad:-pad, pad:-pad].max()) / 3.0
    top = min(pad - 3, int(math.floor((allow * (2.0 * widest - 1.0) + 0.5) / 2.0)))
    found = np.zeros(grid.shape, dtype=bool)
    reachable = None  # what could be reached from outside at the previous size
    for r in _sizes(pad - 3):
        if r > top:
            break
        free = dist > 3 * r
        areas, _ = label_equal(free, 4)
        outside = free & (areas == areas[0, 0])
        inner = free & ~outside
        fresh = inner.any() if reachable is None else bool((inner & reachable).any())
        reachable = outside
        if not fresh:
            continue  # nothing new was cut off at this size
        # how roomy is each cut-off middle?  (its widest inscribed circle)
        peak = np.zeros(int(areas.max()) + 1, dtype=np.int32)
        np.maximum.at(peak, areas[inner], dist[inner])
        opening = 2.0 * r - 0.5 if r > 0 else 0.5
        roomy = opening <= allow * (2.0 * peak / 3.0 - 1.0)
        core = inner & roomy[areas]
        if not core.any():
            continue
        # the paper that still counts as outside: all within r of what can
        # be reached; an enclosed area is whatever of the rest hangs
        # together with a roomy middle
        back = outside if r == 0 else chamfer(outside) <= 3 * r
        rest = ~grid & ~back
        parts, _ = label_equal(rest, 4)
        hit = np.zeros(int(parts.max()) + 1, dtype=bool)
        hit[parts[core & rest]] = True
        found |= rest & hit[parts]
    added = found[pad:-pad, pad:-pad]
    if not added.any():
        return added, 0
    lumps, _ = label_equal(added, 4)
    return added, int(np.unique(lumps[added]).size)


_FINE = 0.3
_FINEST = 3.0
"""The drawing is examined at about one sample per working pixel - or, for a
``gap_ratio`` below ``_FINE``, proportionally more (up to ``_FINEST``), since
the openings that matter are then narrower."""


def enclose(drawing: np.ndarray, ratio: float, side: int) -> tuple[np.ndarray, int]:
    """Add the almost enclosed areas of paper to a drawing (rule G13).

    Inputs
        drawing  (h, w) bool map of the drawing (paper the drawing closes
                 off completely is expected to be part of it already)
        ratio    ``gap_ratio``; 0 switches the search off
        side     how many working pixels the drawing will span.  A drawing
                 given in much finer pixels than that is examined in blocks
                 of pixels, which is much faster and loses nothing that
                 can be seen at working size.

    Output
        (drawing, count): the drawing with those areas added - the very same
        array when nothing was added - and the number of openings that were
        treated as closed.
    """
    if ratio <= 0.0:
        return drawing, 0
    box = bounding_box(drawing)
    if box is None:
        return drawing, 0
    detail = int(round(max(128, side) * min(_FINEST, max(1.0, _FINE / ratio))))
    x0, y0, x1, y1 = box
    crop = drawing[y0 : y1 + 1, x0 : x1 + 1]
    h, w = crop.shape
    if crop.all() or min(h, w) < 3:
        return drawing, 0
    block = max(1, -(-max(h, w) // max(16, int(detail))))
    if block == 1:
        pockets, count = _search(crop, ratio)
        if count == 0:
            return drawing, 0
        out = drawing.copy()
        out[y0 : y1 + 1, x0 : x1 + 1] |= pockets
        return out, count

    rows, cols = -(-h // block), -(-w // block)
    wide = np.zeros((rows * block, cols * block), dtype=bool)
    wide[:h, :w] = crop
    coarse = wide.reshape(rows, block, cols, block).any(axis=(1, 3))
    pockets, count = _search(coarse, ratio)
    if count == 0:
        return drawing, 0

    def spread(cells: np.ndarray) -> np.ndarray:
        return np.repeat(np.repeat(cells, block, axis=0), block, axis=1)[:h, :w]

    # Blocks that hold no drawing at all are settled: pocket or outside.
    # The paper pixels inside blocks that do hold some drawing go to
    # whichever of the two reaches them first (outside wins a tie).
    inside = spread(pockets)
    outside = spread(~coarse & ~pockets)
    undecided = ~crop & ~inside & ~outside
    for _ in range(block):
        if not undecided.any():
            break
        near_in = _beside(inside) & undecided
        near_out = _beside(outside) & undecided
        outside |= near_out
        inside |= near_in & ~near_out
        undecided &= ~(near_in | near_out)
    out = drawing.copy()
    out[y0 : y1 + 1, x0 : x1 + 1] |= inside
    return out, count


def _beside(mask: np.ndarray) -> np.ndarray:
    """True for every pixel with a True pixel directly above, below, left
    or right of it."""
    out = np.zeros_like(mask)
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out
