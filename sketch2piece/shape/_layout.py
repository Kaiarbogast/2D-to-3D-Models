"""Arranging the pieces in height: where the floor is, where the stand goes,
and how many millimetres one grid spacing is worth.

Input is the list of owner Fields already expressed on the building grid.

NOTHING IS LEFT OUT
    Everything that was drawn is kept, however small and wherever it is: the
    lowest drawn thing - whatever it is - is what stands on the stand (or is
    cut flat), and anything drawn apart from the rest simply hangs where it
    was drawn.

The figure only exists ABOVE the stand's top (or above the floor when there
is no stand): the thin slice that lies lower is cut away flat.  So nothing of
the figure can hang down beside a stand that is narrower than the drawing.
That slice is measured from the bottom edge of the drawing and kept thin - a
fiftieth of the drawing's height, never more than one step - and it never
swallows anything whole: where something drawn at the very bottom has
nothing standing over it (a line along the bottom, a speck, the end of a
hair), the cut goes just under that thing's top grid row instead.

THE SCALE
    The drawing's bounding box, less that thin slice, becomes the height
    above the stand.  That fixes how many millimetres a working pixel is
    worth, whatever the thickness and however much the smoothing rounded off
    a pointed top.  Only if a large piece of the drawing could not be built
    at all would the scale be taken from what was actually built instead, so
    that the piece is not stretched out of shape.
"""

from __future__ import annotations

import numpy as np

from ._fields import LATHE, Field
from ._surface import DISC, SQUARE, Scene

_SINK = 0.02
"""Share of the drawing's height that sinks into the stand - or, without a
stand, is cut off the foot to make it flat."""

_MIN_BITE = 0.5
"""Smallest sink / cut, in grid spacings (so the foot gets a real flat patch)."""

_MAX_SHARE = 0.04
"""...but never more than this share of the drawing's height."""

_STRETCH = 1.08
"""What was built may differ in height from what the scale expects by up to
this factor (it is then fitted in height only); beyond it the scale follows
what was built."""


class Layout:
    """Result of :func:`plan_layout`.

    scene         what the mesher needs (owners, floor, stand, cut height)
    mm_per_step   millimetres per grid spacing
    quads_floor   the surface will have at least about this many patches
    """

    __slots__ = ("scene", "mm_per_step", "quads_floor")

    def __init__(self, scene: Scene, mm_per_step: float, quads_floor: float):
        self.scene = scene
        self.mm_per_step = mm_per_step
        self.quads_floor = quads_floor


def _inside(f: Field) -> np.ndarray:
    return (f.s > 0) & (f.h > 0)


def _patches(f: Field) -> float:
    """About how many surface patches one owner needs on its own (its surface
    area in grid squares).  Kept on the low side: it only decides whether a
    coarser grid is tried before the surface is made."""
    inside = _inside(f)
    count = float(np.count_nonzero(inside))
    if count == 0.0:
        return 0.0
    if f.kind == LATHE and f.h2 is not None and f.d2 is not None:
        # spun: a ring of wall per row, and a flat ring wherever the radius changes
        r2 = np.where(inside, f.h2 + f.d2, 0).max(axis=1).astype(np.float64)
        steps = np.abs(np.diff(np.concatenate([[0.0], r2, [0.0]])))
        return 0.9 * float(2.0 * np.pi * np.sqrt(r2).sum() + np.pi * steps.sum())
    if f.depth is not None:
        # a slab: two faces and a wall all the way round the outline
        edges = np.count_nonzero(inside[:, 1:] != inside[:, :-1]) + np.count_nonzero(inside[1:] != inside[:-1])
        return 0.9 * (2.0 * count + 2.0 * float(f.depth) * float(edges))
    return 2.0 * count


def _edge(fields: list[Field], row: int, cols: np.ndarray, direction: int) -> float:
    """Height at which the outline is crossed next to grid row ``row``.

    ``cols`` are the grid columns that are inside on that row; ``direction``
    is -1 for the lower edge (the outline lies between ``row - 1`` and
    ``row``) or +1 for the upper edge.  The crossing is found the same way
    the mesher finds it - a straight line between the two grid values - and
    the lowest (or highest) one over all owners is returned.  Only the
    outline picture ``s`` is used, so the answer does not depend on how thick
    the piece is.
    """
    best = None
    for f in fields:
        a = row - f.j0
        if not 0 <= a < f.s.shape[0]:
            continue
        b = cols - f.i0
        b = b[(b >= 0) & (b < f.s.shape[1])]
        if b.size == 0:
            continue
        mine = (f.s[a, b] > 0) & (f.h[a, b] > 0)
        if not mine.any():
            continue
        b = b[mine]
        v_in = f.s[a, b].astype(np.float64)
        other = a + direction
        if 0 <= other < f.s.shape[0]:
            v_out = f.s[other, b].astype(np.float64)
        else:
            v_out = np.full(b.size, -1.0)
        t = np.where(v_out < 0.0, v_in / (v_in - np.minimum(v_out, -1e-9)), 0.5)
        reach = float(t.max())
        best = reach if best is None else max(best, reach)
    reach = 0.5 if best is None else min(max(best, 0.02), 0.98)
    return row + direction * reach


def plan_layout(
    fields: list[Field],
    cx: float,
    base: str | None,
    height_mm: float,
    base_height_mm: float,
    base_scale: float,
    width_steps: float,
    height_steps: float,
    sink_most: float,
    bottom_edge: float,
) -> Layout | None:
    """Decide floor, stand and scale.

    Inputs
        fields          owner Fields on the grid (order = owner number)
        cx              grid column of X = 0
        base            DISC, SQUARE or None (no stand: cut the bottom flat)
        height_mm       total height of the finished piece
        base_height_mm  thickness of the stand
        base_scale      stand width relative to the drawing's width
        width_steps     width of the drawing's bounding box in grid spacings
        height_steps    height of the drawing's bounding box in grid spacings
        sink_most       the most, in grid spacings, that may sink into the
                        stand or be cut off the foot
        bottom_edge     grid height of the bottom edge of the drawing's
                        bounding box

    Output
        a Layout, or None when no owner has a single grid point inside.
    """
    if not fields:
        return None
    j_min = min(f.j0 for f in fields)
    j_max = max(f.j0 + f.s.shape[0] for f in fields)
    i_min = min(f.i0 for f in fields)
    i_max = max(f.i0 + f.s.shape[1] for f in fields)
    union = np.zeros((j_max - j_min, i_max - i_min), dtype=bool)
    for f in fields:
        union[f.j0 - j_min : f.j0 - j_min + f.s.shape[0], f.i0 - i_min : f.i0 - i_min + f.s.shape[1]] |= _inside(f)
    if not union.any():
        return None

    rows = np.flatnonzero(union.any(axis=1))
    j_b = j_min + int(rows[0])
    j_t = j_min + int(rows[-1])
    y_b = _edge(fields, j_b, i_min + np.flatnonzero(union[rows[0]]), -1)
    y_t = _edge(fields, j_t, i_min + np.flatnonzero(union[rows[-1]]), +1)
    # the cut may never remove the top grid row
    limit = j_t - 0.5 if j_t > j_b else 0.5 * (y_b + j_b)
    foot = max(2.0 * float(np.count_nonzero(union)), max(_patches(f) for f in fields))

    # where the cut goes: a thin slice above the drawing's bottom edge
    bite = min(max(_SINK * height_steps, _MIN_BITE), max(sink_most, _MIN_BITE), _MAX_SHARE * height_steps)
    y_cut = min(max(bottom_edge + bite, y_b + min(_MIN_BITE, bite)), limit)
    # ... but the cut may not swallow anything whole: wherever something
    # drawn lies below the cut with nothing left standing over it (a line
    # along the bottom, a speck, the end of a hair), the cut goes just under
    # that thing's top grid row instead
    j_s = int(np.floor(y_cut)) + 1  # the lowest grid row that survives the cut
    while j_b < j_s <= j_t:
        below = union[j_b - j_min : j_s - j_min]
        row = union[j_s - j_min]
        near = row.copy()
        near[1:] |= row[:-1]
        near[:-1] |= row[1:]
        at_risk = below.any(axis=0) & ~near
        if not at_risk.any():
            break
        columns = below[:, at_risk]
        tops = columns.shape[0] - 1 - np.argmax(columns[::-1], axis=0)
        lowest = j_b + int(tops.min())
        limit = min(limit, lowest - 0.5 if lowest > j_b else 0.5 * (y_b + j_b))
        y_cut = min(y_cut, limit)
        j_new = int(np.floor(y_cut)) + 1
        if j_new >= j_s:
            break
        j_s = j_new
    # the height of the drawing that stays visible above the cut
    target = bottom_edge + height_steps - y_cut
    natural = y_t - y_cut
    as_drawn = target > 0.0 and natural * _STRETCH >= target >= natural / _STRETCH
    visible = target if as_drawn else natural

    if base is None:
        scene = Scene(fields, cx, y_cut, None, y_cut)
        return Layout(scene, height_mm / visible, foot)

    ratio = base_height_mm / (height_mm - base_height_mm)
    thick = ratio * visible
    if thick >= 1.5:
        y_top = y_cut
        if abs(y_top - np.rint(y_top)) < 0.05:
            # keep the stand's top clear of a grid row, so that the row
            # belongs either to the stand or to the figure
            y_top = float(np.rint(y_top)) + (0.05 if np.rint(y_top) + 0.05 <= limit else -0.05)
        if not as_drawn:
            thick = ratio * (y_t - y_top)
    else:
        # a stand thinner than the grid: put a grid row (m) on its mid-plane
        m_lo = float(np.floor(y_b + _MIN_BITE))
        m_hi = float(np.floor(limit - 0.5 * thick))
        y_top = None
        if as_drawn:
            m = min(max(float(np.rint(y_cut - 0.5 * thick)), m_lo), m_hi)
            y_top = m + 0.5 * thick
            natural = y_t - y_top
            left = bottom_edge + height_steps - y_top
            if not (left > 0.0 and natural * _STRETCH >= left >= natural / _STRETCH):
                y_top = None
        if y_top is None:
            m = min(max(float(np.floor(y_cut)), m_lo), m_hi)
            y_top = (m + 0.5 * ratio * y_t) / (1.0 + 0.5 * ratio)
            thick = ratio * (y_t - y_top)
    y_bot = y_top - thick
    mm_per_step = base_height_mm / thick
    half = max(0.5 * base_scale * width_steps, 0.18 * height_mm / mm_per_step)
    scene = Scene(fields, cx, y_bot, (DISC if base == DISC else SQUARE, half, y_bot, y_top), y_top)
    area = np.pi * half * half if base == DISC else 4.0 * half * half
    return Layout(scene, mm_per_step, foot + 2.0 * area)
