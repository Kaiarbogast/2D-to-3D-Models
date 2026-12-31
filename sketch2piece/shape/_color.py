"""Colouring the surface from the drawing.

Every vertex gets exactly one colour, copied unchanged from a region of the
drawing (or the stand colour).  The colour is found by looking straight down
the viewing direction at the vertex's position in the picture.

Each piece of geometry (the body, every part) has two small lookup pictures
of region numbers that are filled in EVERYWHERE, so a vertex that lands a
hair outside the outline, or underneath a neighbouring part, still receives
a colour of its own piece:

front  what is drawn there (outline strokes replaced by the neighbouring
       colour when the recipe says not to paint outlines)
plain  the same, but with small details and outline strokes replaced by the
       nearest large colour area - used for the undrawn back in PLAIN mode
"""

from __future__ import annotations

import numpy as np

from contracts.sketch import RegionKind

from ._distance import spread_nearest


class Lookup:
    """Front and plain region-number pictures of one owner on a window."""

    __slots__ = ("j0", "i0", "front", "plain")

    def __init__(self, j0: int, i0: int, front: np.ndarray, plain: np.ndarray):
        self.j0 = j0
        self.i0 = i0
        self.front = front
        self.plain = plain

    def at(self, rows: np.ndarray, cols: np.ndarray, use_front: np.ndarray) -> np.ndarray:
        """Region numbers at the given pixel positions (clamped to the window)."""
        r = np.clip(rows - self.j0, 0, self.front.shape[0] - 1)
        c = np.clip(cols - self.i0, 0, self.front.shape[1] - 1)
        return np.where(use_front, self.front[r, c], self.plain[r, c])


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
        margin          how far beyond its own pixels the owner may be asked
        whole           True = cover the whole picture (used for the body)

    When an owner has no pixel that is allowed to supply a colour, the
    nearest allowed pixel of the whole drawing is used; when the whole
    drawing has none, the restriction is dropped (something must be shown).
    """
    n = len(kinds)
    is_outline = np.array([k is RegionKind.OUTLINE for k in kinds], dtype=bool)
    is_fill = np.array([k is RegionKind.FILL for k in kinds], dtype=bool)
    ok_front = np.ones(n, dtype=bool) if paint_outlines else ~is_outline
    ok_front[0] = False
    ok_plain = ok_front & (is_fill | built[:n])
    drawn = lab > 0

    def filled(ok: np.ndarray) -> tuple[np.ndarray, int, int] | None:
        allowed = ok[lab]
        local = mine & allowed
        if local.any() and not whole:
            ja, jb, ia, ib = _box(mine, margin)
            return spread_nearest(lab[ja:jb, ia:ib], local[ja:jb, ia:ib]), ja, ia
        seed = local if local.any() else (drawn & allowed)
        if not seed.any():
            return None
        full = spread_nearest(lab, seed)
        if whole:
            return full, 0, 0
        ja, jb, ia, ib = _box(mine, margin)
        return full[ja:jb, ia:ib], ja, ia

    front = filled(ok_front)
    if front is None:
        everything = np.ones(n, dtype=bool)
        everything[0] = False
        front = filled(everything)
    if front is None:  # nothing drawn at all; the caller never gets here
        front = (np.zeros((1, 1), dtype=lab.dtype), 0, 0)
    plain = filled(ok_plain)
    if plain is None or plain[0].shape != front[0].shape:
        plain = front
    return Lookup(front[1], front[2], front[0], plain[0])
