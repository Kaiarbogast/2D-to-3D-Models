"""Which colour of the drawing belongs where on the surface.

Colour never uses the building grid: everything here works on the label map
at the full detail of the drawing.

Each piece of geometry (the body, every part) gets two small pictures of
region numbers that are filled in EVERYWHERE, so a point of the surface that
lands a hair outside the outline, or underneath a neighbouring part, still
receives a colour of its own piece:

front  what is drawn there (outline strokes replaced by the neighbouring
       colour when the recipe says not to paint outlines) - used where the
       surface faces the viewer, and on the back in MIRROR mode
plain  the same, but with small details and outline strokes replaced by the
       nearest large colour area - used round the rim of the piece and on
       the undrawn back in PLAIN mode

A drawing without any FILL region has nothing to substitute; both pictures
then simply show what was drawn.
"""

from __future__ import annotations

import numpy as np

from contracts.sketch import RegionKind

from ._distance import spread_nearest


class Lookup:
    """Front and plain region-number pictures of one owner on a window of the
    drawing (``j0``/``i0`` = where the window's first pixel sits; row index
    grows upward)."""

    __slots__ = ("j0", "i0", "front", "plain", "same")

    def __init__(self, j0: int, i0: int, front: np.ndarray, plain: np.ndarray):
        self.j0 = j0
        self.i0 = i0
        self.front = front
        self.plain = plain
        self.same = bool(np.array_equal(front, plain))


def _box(mask: np.ndarray, margin: int) -> tuple[int, int, int, int]:
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        return 0, mask.shape[0], 0, mask.shape[1]
    return (
        max(0, int(rows[0]) - margin),
        min(mask.shape[0], int(rows[-1]) + 1 + margin),
        max(0, int(cols[0]) - margin),
        min(mask.shape[1], int(cols[-1]) + 1 + margin),
    )


def make_lookup(
    lab: np.ndarray,
    mine: np.ndarray,
    kinds: list,
    built: np.ndarray,
    paint_outlines: bool,
    has_fill: bool,
    margin: int,
    whole: bool,
) -> Lookup:
    """Prepare the lookup pictures of one owner.

    Inputs
        lab             region number per pixel (0 = nothing drawn)
        mine            bool picture of the pixels this owner owns
        kinds           ``kinds[rid]`` = RegionKind of region ``rid``
        built           bool per region number: region is separately built
        paint_outlines  False = outline strokes never supply a colour
        has_fill        False = the drawing has no FILL region at all, so
                        nothing is substituted anywhere
        margin          how far beyond its own pixels the owner may be asked
        whole           True = cover the whole picture (used for the body)

    When an owner has no pixel that is allowed to supply a colour, the
    nearest allowed pixel of the whole drawing is used (FILL regions first).
    """
    n = len(kinds)
    is_outline = np.array([k is RegionKind.OUTLINE for k in kinds], dtype=bool)
    is_fill = np.array([k is RegionKind.FILL for k in kinds], dtype=bool)
    everything = np.ones(n, dtype=bool)
    everything[0] = False
    if has_fill:
        ok_front = everything.copy() if paint_outlines else everything & ~is_outline
        ok_plain = ok_front & (is_fill | built[:n])
    else:
        ok_front = everything
        ok_plain = everything
    drawn = lab > 0
    if whole:
        ja, jb, ia, ib = 0, lab.shape[0], 0, lab.shape[1]
    else:
        ja, jb, ia, ib = _box(mine, margin)

    def filled(choices: list[np.ndarray]) -> np.ndarray | None:
        """Region numbers spread outward from the first non-empty choice of
        seed pixels."""
        for number, seed in enumerate(choices):
            if not seed.any():
                continue
            if number == 0 and not whole:  # own pixels: the window is enough
                return spread_nearest(lab[ja:jb, ia:ib], seed[ja:jb, ia:ib])
            return spread_nearest(lab, seed)[ja:jb, ia:ib]
        return None

    front = filled([mine & ok_front[lab], drawn & (ok_front & is_fill)[lab], drawn & ok_front[lab], drawn])
    if front is None:  # nothing drawn at all; the caller never gets here
        front = np.zeros((jb - ja, ib - ia), dtype=lab.dtype)
    plain = filled([mine & ok_plain[lab], drawn & ok_plain[lab]])
    if plain is None:
        plain = front
    return Lookup(ja, ia, front, plain)
