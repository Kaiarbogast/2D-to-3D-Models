"""The texture: the picture that is wrapped onto the model.

The texture is a square sheet holding a few "colour maps" side by side.  Each
map is a piece of one owner's front or plain lookup picture (see _color.py),
enlarged to as many texture pixels per drawing pixel as the sheet allows, plus
one small block of flat colour for the stand.

* Enlarging keeps every texture pixel one exact region colour - nothing is
  blended - but smooths the borders between regions, so a diagonal colour
  edge in the drawing becomes a clean diagonal instead of a staircase.
* Round every map the edge colours are repeated for a few pixels, so that
  smooth sampling in a game does not pull in colours of a neighbouring map.
* A point of the surface is always sent to the CENTRE of a texture pixel.
  The picture moves by half a texture pixel at most, and in exchange every
  program reads exactly the same colour there, however it rounds.

THE PLAYER'S OWN PICTURE (rule G14 b)
    When the drawing itself is to be shown, the maps used by the surface
    that faces the viewer are painted in two layers: first the flat region
    colours exactly as above, then - over every spot that belongs to a
    region of the drawing - the player's picture at that spot, enlarged
    smoothly from the drawn pixels of the regions only (so paper never
    bleeds in from the side).  Spots on paper keep the flat colour.

    "Belongs to a region" is taken with a pixel or two to spare: the surface
    is only known to lie in front of its spot to within a few pixels, so the
    drawn pixels are carried outward by that little (each paper pixel next
    to the drawing takes the colours of the drawn pixel nearest to it).
    Without this, a thin line built a little wider than it was drawn would
    show its picture down the middle only.

Row 0 of a lookup picture is the BOTTOM of the drawing; row 0 of the texture
is the TOP, as contracts/mesh.py asks.
"""

from __future__ import annotations

import numpy as np

from ._distance import nearest_seed

_PAD = 4
"""Texture pixels of repeated edge colour round every map."""
_MARGIN = 2
"""Drawing pixels kept round the used part of a lookup picture."""
_MAX_SCALE = 16.0
"""Most texture pixels one drawing pixel is enlarged to."""
_STAND_BLOCK = 8
"""Side, in texture pixels, of the flat block of stand colour."""
_VOTE_BLOCK = 1_500_000
"""Texture pixels worked on at a time while smoothing colour borders."""


class Patch:
    """One colour map of the texture: a crop of a lookup picture and where
    it was put."""

    __slots__ = ("ids", "row_lo", "row_hi", "col_lo", "col_hi", "x0", "y0", "wide", "high", "scale")

    def __init__(self, ids: np.ndarray, row_lo: int, row_hi: int, col_lo: int, col_hi: int):
        self.ids = ids  # region numbers, row 0 = bottom
        self.row_lo = row_lo  # drawing rows / columns the crop covers (inclusive)
        self.row_hi = row_hi
        self.col_lo = col_lo
        self.col_hi = col_hi
        self.x0 = 0  # top-left texture pixel of the map
        self.y0 = 0
        self.wide = 1  # size of the map in texture pixels
        self.high = 1
        self.scale = 1.0  # texture pixels per drawing pixel

    def texel(self, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Texture pixel (column, row) for points given in drawing
        coordinates (pixel centres at whole numbers, rows growing upward).
        Points outside the map are moved to its nearest edge."""
        x = np.floor((cols - self.col_lo + 0.5) * self.scale)
        y = np.floor((self.row_hi + 0.5 - rows) * self.scale)
        tx = np.clip(x, 0, self.wide - 1).astype(np.int64) + self.x0
        ty = np.clip(y, 0, self.high - 1).astype(np.int64) + self.y0
        return tx, ty


def cut_patch(ids: np.ndarray, j0: int, i0: int, row_min: float, row_max: float, col_min: float, col_max: float) -> Patch:
    """Crop a lookup picture to the part of it the surface really uses.

    Inputs
        ids         a lookup picture (region numbers, row 0 = bottom)
        j0, i0      drawing row / column of its first pixel
        row_min ..  extent, in drawing coordinates, of the surface points
                    that will be coloured from this picture
    """
    h, w = ids.shape
    ja = int(np.clip(np.floor(row_min - j0 + 0.5) - _MARGIN, 0, h - 1))
    jb = int(np.clip(np.floor(row_max - j0 + 0.5) + _MARGIN, ja, h - 1))
    ia = int(np.clip(np.floor(col_min - i0 + 0.5) - _MARGIN, 0, w - 1))
    ib = int(np.clip(np.floor(col_max - i0 + 0.5) + _MARGIN, ia, w - 1))
    return Patch(ids[ja : jb + 1, ia : ib + 1], j0 + ja, j0 + jb, i0 + ia, i0 + ib)


def _shelves(sizes: list[tuple[int, int]], side: int) -> list[tuple[int, int]] | None:
    """Put rectangles (width, height) on shelves, tallest first.  Returns
    their top-left corners in the order given, or None if they do not fit."""
    order = sorted(range(len(sizes)), key=lambda n: (-sizes[n][1], -sizes[n][0], n))
    spots: list[tuple[int, int]] = [(0, 0)] * len(sizes)
    x = y = shelf = 0
    for n in order:
        w, h = sizes[n]
        if w > side:
            return None
        if x + w > side:
            y += shelf
            x = 0
            shelf = 0
        if y + h > side:
            return None
        spots[n] = (x, y)
        x += w
        shelf = max(shelf, h)
    return spots


def _arrange(patches: list[Patch], blocks: int, side: int) -> tuple[float, int, list[tuple[int, int]]]:
    """Find the largest enlargement at which all maps (and ``blocks`` flat
    blocks) fit on the sheet.  Returns (scale, padding, top-left corners)."""
    for pad in (_PAD, 2, 1, 0):

        def sizes(scale: float) -> list[tuple[int, int]]:
            out = []
            for p in patches:
                w = max(1, int(np.ceil((p.col_hi - p.col_lo + 1) * scale)))
                h = max(1, int(np.ceil((p.row_hi - p.row_lo + 1) * scale)))
                out.append((w + 2 * pad, h + 2 * pad))
            out.extend([(_STAND_BLOCK + 2 * pad, _STAND_BLOCK + 2 * pad)] * blocks)
            return out

        spots = _shelves(sizes(_MAX_SCALE), side)
        if spots is not None:
            return _MAX_SCALE, pad, spots
        lo = 1.0 / 4096.0
        best = _shelves(sizes(lo), side)
        if best is None:
            continue
        hi = _MAX_SCALE
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            spots = _shelves(sizes(mid), side)
            if spots is None:
                hi = mid
            else:
                lo, best = mid, spots
        return lo, pad, best
    raise ValueError("the colour maps do not fit on the texture")


def _enlarge(ids: np.ndarray, high: int, wide: int, scale: float) -> np.ndarray:
    """Enlarge a picture of region numbers to (high, wide) texture pixels,
    turning it upright (row 0 = top).

    Every texture pixel looks at the four drawing pixels around it; each of
    them votes for its region with a weight that falls off with distance, and
    the region with the most weight wins.  Inside one region that is simply
    the region; along a border it draws the border as a smooth line.
    """
    r0, c0, fr, fc, padded, mixed = _sampling(ids, high, wide, scale)
    rn = np.where(fr < 0.5, r0, r0 + 1) + 1
    cn = np.where(fc < 0.5, c0, c0 + 1) + 1
    out = padded[rn][:, cn]
    if not mixed.any():
        return out
    rows_per = max(1, _VOTE_BLOCK // max(1, wide))
    for top in range(0, high, rows_per):
        bottom = min(high, top + rows_per)
        ty, tx = np.nonzero(mixed[r0[top:bottom] + 1][:, c0 + 1])
        if ty.size == 0:
            continue
        ty += top
        out[ty, tx] = _vote(padded, r0[ty] + 1, c0[tx] + 1, fr[ty], fc[tx])
    return out


def _sampling(ids: np.ndarray, high: int, wide: int, scale: float):
    """Where the texture pixels of an enlarged map fall in the picture
    ``ids``: for every texture row / column the drawing pixel below-left of
    it (``r0``, ``c0``) and how far it lies toward the next one (``fr``,
    ``fc``); the picture with its edge repeated once (pixel (r, c) sits at
    ``padded[r + 1, c + 1]``); and which groups of four neighbouring pixels
    are not all one region (``mixed``)."""
    h, w = ids.shape
    cols = np.clip((np.arange(wide, dtype=np.float64) + 0.5) / scale - 0.5, -0.5, w - 0.5)
    rows = np.clip((h - 0.5) - (np.arange(high, dtype=np.float64) + 0.5) / scale, -0.5, h - 0.5)
    c0 = np.floor(cols).astype(np.int64)
    r0 = np.floor(rows).astype(np.int64)
    fc = (cols - c0).astype(np.float32)
    fr = (rows - r0).astype(np.float32)
    padded = np.pad(ids, 1, mode="edge")
    a = padded[:-1, :-1]
    mixed = (a != padded[:-1, 1:]) | (a != padded[1:, :-1]) | (a != padded[1:, 1:])
    return r0, c0, fr, fc, padded, mixed


def _vote(padded: np.ndarray, rr: np.ndarray, cc: np.ndarray, wr: np.ndarray, wc: np.ndarray) -> np.ndarray:
    """The region that wins at texture pixels lying among four drawing
    pixels of more than one region (see :func:`_enlarge`)."""
    corner = (padded[rr, cc], padded[rr, cc + 1], padded[rr + 1, cc], padded[rr + 1, cc + 1])
    weight = ((1 - wr) * (1 - wc), (1 - wr) * wc, wr * (1 - wc), wr * wc)
    best = corner[0].copy()
    best_score = np.full(rr.size, -1.0, dtype=np.float32)
    for n in range(4):
        score = np.zeros(rr.size, dtype=np.float32)
        for m in range(4):
            score += np.where(corner[m] == corner[n], weight[m], np.float32(0))
        better = score > best_score
        best = np.where(better, corner[n], best)
        best_score = np.where(better, score, best_score)
    return best


def regions_at(patch: Patch, tx: np.ndarray, ty: np.ndarray) -> np.ndarray:
    """The region number a laid-out map holds at the texture pixels
    (``tx``, ``ty``) - exactly what :func:`paint` would paint there (before
    any picture is laid over it), without painting the map.

    ``patch`` must have been placed by :func:`lay_out`; the pixels must lie
    inside the map (as the ones :meth:`Patch.texel` returns do)."""
    r0, c0, fr, fc, padded, mixed = _sampling(patch.ids, patch.high, patch.wide, patch.scale)
    y = np.asarray(ty, dtype=np.int64) - patch.y0
    x = np.asarray(tx, dtype=np.int64) - patch.x0
    out = padded[np.where(fr[y] < 0.5, r0[y], r0[y] + 1) + 1, np.where(fc[x] < 0.5, c0[x], c0[x] + 1) + 1]
    among = mixed[r0[y] + 1, c0[x] + 1]
    if among.any():
        ya, xa = y[among], x[among]
        out[among] = _vote(padded, r0[ya] + 1, c0[xa] + 1, fr[ya], fc[xa])
    return out


class Drawing:
    """The player's own picture, and where the working picture (the cropped
    label map, bottom row first, that the lookup pictures are cut from) lies
    in it.

    picture  uint8 (rows * scale, columns * scale, 3): what the player drew
    scale    picture pixels per working pixel (a whole number, 1 or more)
    drawn    bool (rows, columns): the working pixel may show the picture -
             it belongs to a region that is being built (not paper, not
             skipped), or lies right next to one
    row0, col0
             working pixel (row j counted upward, column i) of the lookup
             pictures is pixel (row0 - j, col0 + i) of ``drawn``

    Inputs of the constructor: the picture and its scale as the analysis
    holds them (they are not changed; a copy is made only if pixels have to
    be carried outward), ``drawn`` strictly as "belongs to a region that is
    being built", and ``reach`` - how many working pixels the drawn pixels
    are carried outward onto paper.
    """

    __slots__ = ("picture", "scale", "drawn", "row0", "col0")

    def __init__(self, picture: np.ndarray, scale: int, drawn: np.ndarray, row0: int, col0: int, reach: float = 0.0):
        self.scale = s = int(scale)
        self.row0 = int(row0)
        self.col0 = int(col0)
        if reach > 0.0 and drawn.any():
            dist_sq, src_row, src_col = nearest_seed(drawn, cap=reach + 1.0, want_index=True)
            rows, cols = np.nonzero((dist_sq <= np.float32(reach * reach)) & ~drawn)
            if rows.size:
                picture = picture.copy()
                drawn = drawn.copy()
                drawn[rows, cols] = True
                from_row = src_row[rows, cols].astype(np.int64) * s
                from_col = src_col[rows, cols].astype(np.int64) * s
                for a in range(s):
                    for b in range(s):
                        picture[rows * s + a, cols * s + b] = picture[from_row + a, from_col + b]
        self.picture = picture
        self.drawn = drawn


def _show(texture: np.ndarray, shown: np.ndarray, p: Patch, drawing: Drawing) -> None:
    """Lay the player's picture over one painted map: every texture pixel
    whose spot is a drawn working pixel takes the picture's colour there
    (enlarged smoothly, using drawn pixels only); the others are left alone.
    ``shown`` is marked True where the picture was laid."""
    s = drawing.scale
    rows, cols = drawing.drawn.shape
    # the spot of every texture column / row, in pixels of the drawing
    # (pixel n covers n .. n + 1; rows counted downward from the top)
    x = drawing.col0 + p.col_lo + (np.arange(p.wide, dtype=np.float64) + 0.5) / p.scale
    y = drawing.row0 - p.row_hi + (np.arange(p.high, dtype=np.float64) + 0.5) / p.scale
    wi = np.floor(x).astype(np.int64)
    wj = np.floor(y).astype(np.int64)
    in_x = (wi >= 0) & (wi < cols)
    in_y = (wj >= 0) & (wj < rows)
    if not in_x.any() or not in_y.any():
        return
    wi = np.clip(wi, 0, cols - 1)
    wj = np.clip(wj, 0, rows - 1)
    # the four picture pixels around the spot, and their shares
    xp = x * s - 0.5
    yp = y * s - 0.5
    x0 = np.floor(xp).astype(np.int64)
    y0 = np.floor(yp).astype(np.int64)
    fx = (xp - x0).astype(np.float32)
    fy = (yp - y0).astype(np.float32)
    xs = (np.clip(x0, 0, cols * s - 1), np.clip(x0 + 1, 0, cols * s - 1))
    ys = (np.clip(y0, 0, rows * s - 1), np.clip(y0 + 1, 0, rows * s - 1))
    share_x = (1 - fx, fx)
    share_y = (1 - fy, fy)
    rows_per = max(1, _VOTE_BLOCK // max(1, p.wide))
    for top in range(0, p.high, rows_per):
        bottom = min(p.high, top + rows_per)
        on = drawing.drawn[wj[top:bottom]][:, wi] & in_y[top:bottom, None] & in_x[None, :]
        if not on.any():
            continue
        total = np.zeros((bottom - top, p.wide, 3), dtype=np.float32)
        weight = np.zeros((bottom - top, p.wide), dtype=np.float32)
        for a in (0, 1):
            ya = ys[a][top:bottom]
            for b in (0, 1):
                xb = xs[b]
                share = share_y[a][top:bottom, None] * share_x[b][None, :]
                share = share * drawing.drawn[ya // s][:, xb // s]
                total += share[:, :, None] * drawing.picture[ya][:, xb]
                weight += share
        on &= weight > 0
        color = np.rint(total / np.maximum(weight, np.float32(1e-6))[:, :, None]).astype(np.uint8)
        block = texture[p.y0 + top : p.y0 + bottom, p.x0 : p.x0 + p.wide]
        np.copyto(block, color, where=on[:, :, None])
        shown[p.y0 + top : p.y0 + bottom, p.x0 : p.x0 + p.wide] = on


def lay_out(patches: list[Patch], side: int, with_stand: bool) -> tuple[int, tuple[int, int] | None]:
    """Decide where every map goes on a ``side`` x ``side`` sheet, as large
    as they all fit: fills in the placement fields of the patches.

    Returns (padding, top-left texture pixel of the stand's block or None).
    """
    scale, pad, spots = _arrange(patches, 1 if with_stand else 0, side)
    for p, (x, y) in zip(patches, spots):
        p.scale = scale
        p.wide = max(1, int(np.ceil((p.col_hi - p.col_lo + 1) * scale)))
        p.high = max(1, int(np.ceil((p.row_hi - p.row_lo + 1) * scale)))
        p.x0 = x + pad
        p.y0 = y + pad
    if not with_stand:
        return pad, None
    x, y = spots[len(patches)]
    return pad, (x + pad, y + pad)


def paint(
    patches: list[Patch],
    palette: np.ndarray,
    side: int,
    stand_color: np.ndarray | None,
    drawing: Drawing | None = None,
    show: list[bool] | None = None,
) -> tuple[np.ndarray, tuple[int, int] | None, np.ndarray | None]:
    """Lay the maps out on a ``side`` x ``side`` sheet and paint them.

    Inputs
        patches      the colour maps (at least one); their placement fields
                     are filled in here
        palette      (regions + 1, 3) uint8: colour of every region number
        side         side of the texture in pixels
        stand_color  colour of the stand, or None when there is no stand
        drawing      the player's own picture, or None for flat colours only
        show         with ``drawing``: for every map, True = lay the picture
                     over it (the maps of surface that faces the viewer)

    Output
        (texture, stand spot, shown) - the texture is uint8 (side, side, 3),
        row 0 = top; the stand spot is the (column, row) of a texture pixel
        in the middle of the stand's block, or None; ``shown`` is None
        without a drawing, else a bool picture of the sheet: True where the
        player's picture was laid.

    Without a drawing every pixel of the sheet holds a colour that is allowed
    on the model: region colours inside the maps and their padding, the stand
    colour in its block, and one of the drawing's own colours on the unused
    rest.  With a drawing that is still so wherever ``shown`` is False,
    except in the padding next to shown pixels (which repeats them).
    """
    pad, stand_at = lay_out(patches, side, stand_color is not None)
    shown = None if drawing is None else np.zeros((side, side), dtype=bool)
    first = patches[0]
    texture = np.empty((side, side, 3), dtype=np.uint8)
    texture[:, :] = palette[int(first.ids[first.ids.shape[0] - 1, 0])]

    def frame(x0: int, y0: int, wide: int, high: int) -> None:
        """Repeat the edge colours of a rectangle outward by ``pad`` pixels."""
        if pad == 0:
            return
        texture[y0 - pad : y0, x0 : x0 + wide] = texture[y0, x0 : x0 + wide]
        texture[y0 + high : y0 + high + pad, x0 : x0 + wide] = texture[y0 + high - 1, x0 : x0 + wide]
        texture[y0 - pad : y0 + high + pad, x0 - pad : x0] = texture[y0 - pad : y0 + high + pad, x0 : x0 + 1]
        texture[y0 - pad : y0 + high + pad, x0 + wide : x0 + wide + pad] = texture[
            y0 - pad : y0 + high + pad, x0 + wide - 1 : x0 + wide
        ]

    for number, p in enumerate(patches):
        texture[p.y0 : p.y0 + p.high, p.x0 : p.x0 + p.wide] = palette[_enlarge(p.ids, p.high, p.wide, p.scale)]
        if drawing is not None and show is not None and show[number]:
            _show(texture, shown, p, drawing)
        frame(p.x0, p.y0, p.wide, p.high)
    stand_spot = None
    if stand_at is not None:
        x, y = stand_at
        texture[y : y + _STAND_BLOCK, x : x + _STAND_BLOCK] = stand_color
        frame(x, y, _STAND_BLOCK, _STAND_BLOCK)
        stand_spot = (x + _STAND_BLOCK // 2, y + _STAND_BLOCK // 2)
    return texture, stand_spot, shown
