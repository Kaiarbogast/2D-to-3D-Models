"""Arranging the pieces in height: where the floor is, where the stand goes,
and how many millimetres one lattice step is worth.

Input is the list of owner Fields already expressed on the building lattice.
Tiny specks that are not attached to anything are left out here, before any
3-D work, so that the lowest and highest point of the piece are known in
advance.
"""

from __future__ import annotations

import numpy as np

from ._distance import pixel_components
from ._fields import LATHE, Field, _OUTSIDE, lathe_from_profile
from ._surface import DISC, SQUARE, Scene

_SPECK_FRACTION = 0.005
"""Separate blobs smaller than this share of the biggest blob are left out."""

_SINK = 0.04
"""How far the figure is pushed into the stand, as a share of its height."""

_CUT = 0.03
"""Without a stand: how much of the figure's foot is cut away to make it flat."""


class Layout:
    __slots__ = ("scene", "fields", "mm_per_step", "specks")

    def __init__(self, scene: Scene, fields: list[Field], mm_per_step: float, specks: int):
        self.scene = scene
        self.fields = fields
        self.mm_per_step = mm_per_step
        self.specks = specks


def _inside(f: Field) -> np.ndarray:
    return (f.s > 0) & (f.h > 0)


def plan_layout(
    fields: list[Field],
    cx: float,
    base: str | None,
    height_mm: float,
    base_height_mm: float,
    base_scale: float,
    width_steps: float,
) -> Layout | None:
    """Decide floor, stand and scale.

    Inputs
        fields          owner Fields on the lattice (order = owner number)
        cx              lattice column of X = 0
        base            DISC, SQUARE or None (no stand: cut the bottom flat)
        height_mm       total height of the finished piece
        base_height_mm  thickness of the stand
        base_scale      stand width relative to the drawing's width
        width_steps     width of the drawing's bounding box in lattice steps

    Output
        a Layout, or None when no owner has a single lattice node inside.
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

    label = pixel_components(union)
    names, areas = np.unique(label[union], return_counts=True)
    main = names[int(np.argmax(areas))]
    small = names[areas < _SPECK_FRACTION * areas.max()]
    out_fields = list(fields)
    if small.size:
        drop = np.isin(label, small)
        union &= ~drop
        for n, f in enumerate(fields):
            win = drop[f.j0 - j_min : f.j0 - j_min + f.s.shape[0], f.i0 - i_min : f.i0 - i_min + f.s.shape[1]]
            hit = win & _inside(f)
            if not hit.any():
                continue
            if f.kind == LATHE:
                r = f.r.copy()
                r[hit.any(axis=1)] = _OUTSIDE
                g = lathe_from_profile(r, f.j0, f.c0, f.k)
            else:
                g = Field(f.kind, f.k, f.j0, f.i0, np.where(win, np.float32(-1.0), f.s), f.h, r_ref=f.r_ref)
            g.z0 = f.z0
            out_fields[n] = g

    main_rows = np.flatnonzero((label == main).any(axis=1))
    all_rows = np.flatnonzero(union.any(axis=1))
    j_b = j_min + int(main_rows[0])
    h_main = int(main_rows[-1] - main_rows[0]) + 1
    j_t = j_min + int(all_rows[-1])
    h_fig = j_t - j_b + 1

    if base is None:
        cut = min(max(1, int(np.rint(_CUT * h_main))), h_main - 1)
        floor_y = j_b - 0.5 + cut if cut >= 1 else j_b - 0.25
        total = (j_t + 0.5) - floor_y
        scene = Scene(out_fields, cx, floor_y, None)
        return Layout(scene, out_fields, height_mm / total, int(small.size))

    sink = float(max(1, min(int(np.rint(_SINK * h_main)), h_main - 1)))
    if h_fig - sink < 1.0:
        sink = 0.5
    ratio = base_height_mm / (height_mm - base_height_mm)
    y_top = j_b - 0.5 + sink
    thick = ratio * (h_fig - sink)
    if thick < 1.5:
        # a stand thinner than the lattice: put a lattice row on its mid-plane
        m = float(np.floor(y_top - 1e-9))
        thick = ratio * ((j_t + 0.5) - m) / (1.0 + 0.5 * ratio)
        y_top = m + 0.5 * thick
    y_bot = y_top - thick
    mm_per_step = base_height_mm / thick
    half = max(0.5 * base_scale * width_steps, 0.18 * height_mm / mm_per_step)
    scene = Scene(out_fields, cx, y_bot, (DISC if base == DISC else SQUARE, half, y_bot, y_top))
    return Layout(scene, out_fields, mm_per_step, int(small.size))
