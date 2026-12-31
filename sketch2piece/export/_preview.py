"""The four-view preview picture, drawn by a small software renderer.

No graphics library is involved: triangles are filled with numpy.

HOW A VIEW IS DRAWN
    1. The model is moved and scaled into a ball of radius 1, turned to face
       the camera and projected straight onto the picture (no perspective),
       so all four views share one scale.
    2. Corner positions are snapped to 1/256 of a pixel.  For every pixel row
       a triangle crosses, the run of pixels inside it is worked out in whole
       numbers.  That makes the result exact, so neighbouring triangles can
       never leave a crack between them.
    3. Triangles of similar height are handled together in one numpy step
       (never a Python loop over all triangles), which is what makes a model
       of several hundred thousand triangles take a second or two.
    4. Per pixel the nearest triangle wins (a depth buffer).  Both sides of
       a triangle are drawn, so open or inside-out models still show up.
    5. Each visible pixel is coloured once: brightness is worked out per
       vertex from a soft light at the upper left front, and the lit vertex
       colours are blended across the triangle.  The outermost pixels of the
       model's outline are darkened a little, so that a white model is still
       visible on the light background.
    6. The view is drawn at twice the wanted size and shrunk, which smooths
       the edges.

    A view in which the model covers almost nothing (a flat piece seen
    exactly edge-on) gets its edges drawn as lines instead, so the model is
    visible in every quarter.

    If a model would need an unreasonable amount of work (hundreds of
    thousands of large overlapping triangles) the views are drawn at a lower
    internal resolution and enlarged; the caller is told through a warning.
"""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image

from ._geometry import unit_ball

__all__ = ["render_preview", "BACKGROUND"]

BACKGROUND = (244, 243, 240)
"""The plain light background colour of the picture."""

_SUPERSAMPLE = 2
_FIT = 0.92  # the model's bounding ball fills this share of each view
_SUB = 8  # sub-pixel bits: positions are snapped to 1/256 pixel
_ONE = 1 << _SUB
_HALF = _ONE >> 1

_ID_BITS = 24  # room for 16 million triangle numbers in a depth-buffer entry
_ID_MASK = np.uint64((1 << _ID_BITS) - 1)
_DEPTH_MAX = float((1 << 40) - 2)
_EMPTY = np.uint64(0xFFFFFFFFFFFFFFFF)

_ROW_CHUNK = 1 << 14  # pixel rows handled per numpy step
_PIX_CHUNK = 1 << 19  # pixels handled per numpy step (bounds memory)
_FACE_BLOCK = 1 << 19  # triangles prepared per step (bounds memory)
_SHADE_BLOCK = 1 << 20  # pixels coloured per step
_BUCKETS = np.array(
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 24, 28, 32, 40, 48, 64, 96, 128,
     192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 8192],
    dtype=np.int64,
)
_ARANGE = np.arange(int(_BUCKETS[-1]) + 1, dtype=np.int64)

_MIN_RES = 16
_BASE_BUDGET = 60e6  # pixel tests allowed for the whole picture ...
_PIXEL_BUDGET = 8.0  # ... or this many per drawn pixel, whichever is more
_OUTLINE_SAMPLES = 2_000_000  # line pixels drawn at most when a view falls back to edges
_OUTLINE_FACES = 400_000  # triangles looked at, at most, in that case

_LIGHT = np.array([-0.35, 0.45, 0.82], dtype=np.float64)
_LIGHT /= math.sqrt(float((_LIGHT * _LIGHT).sum()))
_AMBIENT = 0.50
_DIFFUSE = 0.56
_OUTLINE_SHADE = 0.60  # edge-on models are drawn as lines this much darker than their colour
_RIM_SHADE = 0.60  # the model's outline is darkened so a pale model shows on the pale background

_DRAW_CAPTIONS = True  # set to False for a picture with no labels at all
_CAPTION_COLOR = (112, 112, 112)
_CAPTIONS = ("front", "side", "back", "3/4")
_SLOTS = ((0, 0), (0, 1), (1, 0), (1, 1))  # (row, column) of each view
_GLYPHS = {
    "a": (".....", ".....", ".###.", "....#", ".####", "#...#", ".####"),
    "b": ("#....", "#....", "####.", "#...#", "#...#", "#...#", "####."),
    "c": (".....", ".....", ".###.", "#....", "#....", "#...#", ".###."),
    "d": ("....#", "....#", ".####", "#...#", "#...#", "#...#", ".####"),
    "e": (".....", ".....", ".###.", "#...#", "#####", "#....", ".###."),
    "f": ("..##.", ".#...", "####.", ".#...", ".#...", ".#...", ".#..."),
    "i": ("..#..", ".....", ".##..", "..#..", "..#..", "..#..", ".###."),
    "k": ("#....", "#....", "#..#.", "#.#..", "##...", "#.#..", "#..#."),
    "n": (".....", ".....", "####.", "#...#", "#...#", "#...#", "#...#"),
    "o": (".....", ".....", ".###.", "#...#", "#...#", "#...#", ".###."),
    "r": (".....", ".....", "#.##.", "##..#", "#....", "#....", "#...."),
    "s": (".....", ".....", ".####", "#....", ".###.", "....#", "####."),
    "t": (".#...", ".#...", "####.", ".#...", ".#...", ".#..#", "..##."),
    "3": (".###.", "#...#", "....#", "..##.", "....#", "#...#", ".###."),
    "4": ("...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."),
    "/": ("....#", "....#", "...#.", "..#..", ".#...", "#....", "#...."),
}


def _view_matrices() -> list[np.ndarray]:
    """Camera frames for the four views.

    Each is a 3x3 array whose rows are, in model axes: the direction that
    points right on the picture, the direction that points up on the picture,
    and the direction from the model toward the camera.
    """
    front = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    right = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])  # camera on +X
    back = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])  # camera on -Z
    turn = math.radians(35.0)  # camera swung toward the piece's right side (+X)
    tilt = math.radians(20.0)  # and raised, looking slightly down
    st, ct = math.sin(turn), math.cos(turn)
    se, ce = math.sin(tilt), math.cos(tilt)
    three_quarter = np.array(
        [
            [ct, 0.0, -st],
            [-se * st, ce, -se * ct],
            [st * ce, se, ct * ce],
        ]
    )
    return [front, right, back, three_quarter]


def _work_terms(points: np.ndarray, faces: np.ndarray, views: list[np.ndarray]) -> tuple[float, float, float]:
    """Sums from which the number of pixel tests at any resolution follows.

    With ``k`` pixels per unit length the four views together need about
    ``s2 * k * k + s1 * k + s0`` pixel-in-triangle tests.
    """
    s2 = 0.0
    s1 = 0.0
    m = int(faces.shape[0])
    for matrix in views:
        x = points @ matrix[0]
        y = points @ matrix[1]
        for start in range(0, m, _FACE_BLOCK):
            block = faces[start:start + _FACE_BLOCK]
            ia, ib, ic = block[:, 0], block[:, 1], block[:, 2]
            xa, xb, xc = x[ia], x[ib], x[ic]
            ya, yb, yc = y[ia], y[ib], y[ic]
            width = np.maximum(np.maximum(xa, xb), xc) - np.minimum(np.minimum(xa, xb), xc)
            height = np.maximum(np.maximum(ya, yb), yc) - np.minimum(np.minimum(ya, yb), yc)
            s2 += float(np.dot(width, height))
            s1 += float(width.sum() + height.sum())
    return s2, s1, 4.0 * m


def _choose_resolution(points: np.ndarray, faces: np.ndarray, views: list[np.ndarray], full: int) -> tuple[int, int]:
    """Pick the internal size of a view and how many triangles to draw.

    Returns (resolution, stride).  Normally that is (full, 1).  The
    resolution is lowered step by step while the estimated work is over
    budget; if even the smallest size is too much, only every ``stride``-th
    triangle is drawn.  This keeps the time bounded for any input.
    """
    s2, s1, s0 = _work_terms(points, faces, views)
    budget = max(_BASE_BUDGET, _PIXEL_BUDGET * 4.0 * full * full)

    def work(res: int) -> float:
        k = 0.5 * res * _FIT
        return s2 * k * k + s1 * k + s0

    res = full
    while res > _MIN_RES and work(res) > budget:
        res = max(_MIN_RES, (res * 3) // 4)
    stride = 1
    if work(res) > budget:
        stride = int(math.ceil(work(res) / budget))
    return res, max(1, stride)


def _raster_rows(g: dict, sl: slice, row_offset: int, h: int, zkey: np.ndarray, res: int) -> None:
    """Record the triangles ``g[...][sl]`` in the depth buffer ``zkey``.

    For each triangle, ``h`` pixel rows starting at its first row plus
    ``row_offset`` are handled.  On every row the run of pixels whose centre
    lies inside the triangle is found exactly (whole-number arithmetic), then
    all runs are written out in one step; per pixel the nearest entry wins.
    """
    k = sl.stop - sl.start
    # Work tables hold one value per (triangle, row).  The longer of the two
    # directions is put last, because numpy is fastest along the last axis.
    if k >= h:
        shape = (h, k)
        steps = _ARANGE[:h][:, None]

        def per(values: np.ndarray) -> np.ndarray:  # one value per triangle
            return values[sl]
    else:
        shape = (k, h)
        steps = _ARANGE[:h]

        def per(values: np.ndarray) -> np.ndarray:
            return values[sl][:, None]

    row = per(g["Y0"]) + (steps + row_offset)  # pixel rows
    py = (row << _SUB) + _HALF  # their centres, in sub-pixel units
    lo = np.empty(shape, dtype=np.int64)  # first / last pixel column of the run
    hi = np.empty(shape, dtype=np.int64)
    lo[...] = per(g["X0"])
    hi[...] = per(g["X1"])
    dead = row > per(g["Y1"])

    # A pixel is inside when, for each edge v -> w,
    #     a * (px - vx) + b * (py - vy) >= 0     with a = vy - wy, b = wx - vx.
    # With px = 256 * column + 128 this is  256 * a * column + r >= 0, which
    # bounds the column from below (a > 0) or from above (a < 0).
    for v, w in (("B", "C"), ("C", "A"), ("A", "B")):
        vx, vy = g[v + "X"], g[v + "Y"]
        wx, wy = g[w + "X"], g[w + "Y"]
        a = vy[sl] - wy[sl]
        r = py - per(vy)
        r *= per(wx) - per(vx)
        r += (a * (_HALF - vx[sl])) if k >= h else (a * (_HALF - vx[sl]))[:, None]
        level = a == 0
        divisor = np.where(level, 1, np.abs(a) << _SUB)
        rising = a > 0
        falling = a < 0
        if k < h:
            divisor, rising, falling, level_b = divisor[:, None], rising[:, None], falling[:, None], level[:, None]
        else:
            level_b = level
        q = r // divisor  # exact floor division
        np.minimum(hi, q, out=hi, where=falling)
        np.negative(q, out=q)
        np.maximum(lo, q, out=lo, where=rising)
        if level.any():
            dead |= level_b & (r < 0)

    count = hi - lo
    count += 1
    count[dead] = 0
    np.maximum(count, 0, out=count)
    per_row = count.ravel()
    total = int(per_row.sum())
    if total == 0:
        return

    # one entry per covered pixel
    row_id = np.repeat(np.arange(per_row.size), per_row)
    first = np.cumsum(per_row)
    first -= per_row
    offset = np.arange(total)
    offset -= first[row_id]
    pix = (row * res + lo).ravel()[row_id]
    pix += offset

    # Depth changes evenly along a run.  Both ends are kept inside the
    # triangle's own depth range, so rounding can never produce a wild value.
    gx = per(g["GX"])
    axf = per(g["AXF"])
    d_min = per(g["DMIN"])
    d_max = per(g["DMAX"])
    d_row = (row - per(g["AYF"])) * per(g["GY"])
    d_row += per(g["DA"])
    d_lo = (lo - axf) * gx
    d_lo += d_row
    d_hi = (hi - axf) * gx
    d_hi += d_row
    np.clip(d_lo, d_min, d_max, out=d_lo)
    np.clip(d_hi, d_min, d_max, out=d_hi)
    d_hi -= d_lo
    np.subtract(count, 1, out=count)
    np.maximum(count, 1, out=count)
    d_hi /= count  # depth step per pixel along the run
    depth = d_hi.ravel()[row_id]
    depth *= offset
    depth += d_lo.ravel()[row_id]
    depth *= _DEPTH_MAX
    key = depth.astype(np.uint64)
    key <<= np.uint64(_ID_BITS)
    fid = np.empty(shape, dtype=np.uint64)
    fid[...] = per(g["FID"])
    key |= fid.ravel()[row_id]
    np.minimum.at(zkey, pix, key)


def _raster_faces(
    faces: np.ndarray,
    first_id: int,
    sx: np.ndarray,
    sy: np.ndarray,
    depth: np.ndarray,
    zkey: np.ndarray,
    res: int,
) -> None:
    """Fill the depth buffer with one block of triangles."""
    ia = faces[:, 0].astype(np.intp)
    ib = faces[:, 1].astype(np.intp)
    ic = faces[:, 2].astype(np.intp)
    ax, ay = sx[ia], sy[ia]
    bx, by = sx[ib], sy[ib]
    cx, cy = sx[ic], sy[ic]
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    # pixel columns / rows whose centre lies inside the triangle's bounding box
    x0 = (np.minimum(np.minimum(ax, bx), cx) + (_HALF - 1)) >> _SUB
    x1 = (np.maximum(np.maximum(ax, bx), cx) - _HALF) >> _SUB
    y0 = (np.minimum(np.minimum(ay, by), cy) + (_HALF - 1)) >> _SUB
    y1 = (np.maximum(np.maximum(ay, by), cy) - _HALF) >> _SUB
    np.maximum(x0, 0, out=x0)
    np.maximum(y0, 0, out=y0)
    np.minimum(x1, res - 1, out=x1)
    np.minimum(y1, res - 1, out=y1)

    keep = np.flatnonzero((area != 0) & (x1 >= x0) & (y1 >= y0))
    if keep.size == 0:
        return
    bw = (x1 - x0 + 1)[keep]
    bh = (y1 - y0 + 1)[keep]
    cls = np.searchsorted(_BUCKETS, bh)  # triangles of similar height are handled together
    order = np.argsort(cls, kind="stable")
    keep = keep[order]
    cls = cls[order]
    bw = bw[order]
    bh = bh[order]

    # Make every triangle run the same way round on the picture by swapping
    # corners b and c where needed; the inside tests then need only ">= 0".
    flip = area[keep] < 0
    ka, kb, kc = ia[keep], ib[keep], ic[keep]
    kb, kc = np.where(flip, kc, kb), np.where(flip, kb, kc)
    g = {
        "AX": sx[ka], "AY": sy[ka],
        "BX": sx[kb], "BY": sy[kb],
        "CX": sx[kc], "CY": sy[kc],
        "X0": x0[keep], "X1": x1[keep],
        "Y0": y0[keep], "Y1": y1[keep],
        "FID": (keep + first_id).astype(np.uint64),
    }
    # how depth changes per pixel across each triangle
    da, db, dc = depth[ka], depth[kb], depth[kc]
    e1x = (g["BX"] - g["AX"]) / float(_ONE)
    e1y = (g["BY"] - g["AY"]) / float(_ONE)
    e2x = (g["CX"] - g["AX"]) / float(_ONE)
    e2y = (g["CY"] - g["AY"]) / float(_ONE)
    det = e1x * e2y - e1y * e2x  # > 0 after the swap above
    g["DA"] = da
    g["GX"] = ((db - da) * e2y - (dc - da) * e1y) / det
    g["GY"] = ((dc - da) * e1x - (db - da) * e2x) / det
    g["AXF"] = g["AX"] / float(_ONE) - 0.5  # corner a in pixel-index units
    g["AYF"] = g["AY"] / float(_ONE) - 0.5
    g["DMIN"] = np.minimum(np.minimum(da, db), dc)
    g["DMAX"] = np.maximum(np.maximum(da, db), dc)

    box = bw * bh
    running = np.cumsum(box)
    cuts = np.flatnonzero(np.diff(cls)) + 1
    starts = [0, *cuts.tolist()]
    stops = [*cuts.tolist(), int(cls.size)]
    for s, e in zip(starts, stops):
        h = int(_BUCKETS[int(cls[s])])
        most = max(1, _ROW_CHUNK // h)
        i = s
        while i < e:
            if int(box[i]) > _PIX_CHUNK:
                # one big triangle on its own, a band of rows at a time
                rows = int(bh[i])
                band = max(1, _PIX_CHUNK // int(bw[i]))
                for r in range(0, rows, band):
                    _raster_rows(g, slice(i, i + 1), r, min(band, rows - r), zkey, res)
                i += 1
                continue
            done = int(running[i - 1]) if i else 0
            j = int(np.searchsorted(running, done + _PIX_CHUNK, side="right"))
            j = max(i + 1, min(j, e, i + most))
            _raster_rows(g, slice(i, j), 0, h, zkey, res)
            i = j


def _shade(
    image: np.ndarray,
    zkey: np.ndarray,
    faces: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    colors: np.ndarray,
    lit_front: np.ndarray,
    lit_back: np.ndarray,
    res: int,
) -> int:
    """Colour every pixel that a triangle covers; returns how many there are.

    ``image`` is uint8 (res, res, 3) and ``zkey`` the finished depth buffer.
    The light is worked out once per vertex (``lit_front`` for a triangle
    seen from its outside, ``lit_back`` from its inside); the lit corner
    colours are then blended evenly across each triangle.
    """
    m = int(faces.shape[0])
    flat = image.reshape(res * res, 3)
    painted = 0
    band = max(1, _SHADE_BLOCK // res) * res
    for begin in range(0, res * res, band):
        keys = zkey[begin:begin + band]
        pix = np.flatnonzero(keys != _EMPTY)
        if pix.size == 0:
            continue
        painted += int(pix.size)
        fid = (keys[pix] & _ID_MASK).astype(np.intp)
        pix += begin
        rows = pix // res
        cols = pix - rows * res

        # the triangles that are actually visible in this band
        seen = np.zeros(m, dtype=bool)
        seen[fid] = True
        visible = np.flatnonzero(seen)
        slot = np.empty(m, dtype=np.intp)
        slot[visible] = np.arange(visible.size)

        ia = faces[visible, 0].astype(np.intp)
        ib = faces[visible, 1].astype(np.intp)
        ic = faces[visible, 2].astype(np.intp)
        axf = sx[ia] / float(_ONE)
        ayf = sy[ia] / float(_ONE)
        e1x = sx[ib] / float(_ONE) - axf
        e1y = sy[ib] / float(_ONE) - ayf
        e2x = sx[ic] / float(_ONE) - axf
        e2y = sy[ic] / float(_ONE) - ayf
        det = e1x * e2y - e1y * e2x  # never 0 for a drawn triangle
        # Rows count downward on the picture, so a triangle seen from its
        # outside (counter-clockwise in space) has a negative ``det`` here.
        outside = det < 0
        ca = colors[ia] * np.where(outside, lit_front[ia], lit_back[ia])[:, None]
        cb = colors[ib] * np.where(outside, lit_front[ib], lit_back[ib])[:, None]
        cc = colors[ic] * np.where(outside, lit_front[ic], lit_back[ic])[:, None]
        cb -= ca
        cc -= ca
        inv = 1.0 / det
        # colour = base + per_column * column + per_row * row   (pixel indices)
        # one line of ``plane`` per number: 3 base, 3 per column, 3 per row
        plane = np.empty((9, visible.size), dtype=np.float64)
        per_column = plane[3:6]
        per_row = plane[6:9]
        per_column[:] = (cb.T * e2y - cc.T * e1y) * inv
        per_row[:] = (cc.T * e1x - cb.T * e2x) * inv
        plane[0:3] = ca.T + per_column * (0.5 - axf) + per_row * (0.5 - ayf)

        mine = np.take(plane, slot[fid], axis=1)  # (9, pixels)
        rgb = mine[3:6]
        rgb *= cols.astype(np.float64)
        part = mine[6:9]
        part *= rows.astype(np.float64)
        rgb += part
        rgb += mine[0:3]
        np.clip(rgb, 0.0, 255.0, out=rgb)
        rgb += 0.5
        for channel in range(3):
            flat[pix, channel] = rgb[channel].astype(np.uint8)
    return painted


def _draw_rim(image: np.ndarray, covered: np.ndarray, width: int) -> None:
    """Darken the outermost ``width`` pixels of the model's silhouette.

    ``image`` is uint8 (res, res, 3), ``covered`` a bool (res, res) map of the
    pixels the model occupies.  The darker rim keeps the model's own hue and
    makes sure that even a white model - or one of exactly the background
    colour - can be seen against the light background.
    """
    inner = covered
    for _ in range(width):
        shrunk = inner.copy()
        shrunk[1:, :] &= inner[:-1, :]
        shrunk[:-1, :] &= inner[1:, :]
        shrunk[:, 1:] &= inner[:, :-1]
        shrunk[:, :-1] &= inner[:, 1:]
        shrunk[0, :] = False
        shrunk[-1, :] = False
        shrunk[:, 0] = False
        shrunk[:, -1] = False
        inner = shrunk
    rim = covered & ~inner
    image[rim] = (image[rim] * _RIM_SHADE + 0.5).astype(np.uint8)


def _draw_outline(
    image: np.ndarray,
    faces: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    depth: np.ndarray,
    colors: np.ndarray,
    res: int,
    thickness: int,
) -> None:
    """Draw the triangles' edges as lines.

    Used only when a view shows next to nothing (a flat model seen exactly
    edge-on, or a model with no size), so that the model is still visible.
    Lines take the blended colours of their two end points.
    """
    if faces.shape[0] > _OUTLINE_FACES:
        # an edge-on sheet of very many triangles: every n-th one is plenty
        faces = faces[:: int(math.ceil(faces.shape[0] / _OUTLINE_FACES))]
    m = int(faces.shape[0])
    start_v = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]]).astype(np.intp)
    stop_v = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]]).astype(np.intp)
    x1 = sx[start_v].astype(np.float64) / _ONE
    y1 = sy[start_v].astype(np.float64) / _ONE
    x2 = sx[stop_v].astype(np.float64) / _ONE
    y2 = sy[stop_v].astype(np.float64) / _ONE
    count = np.ceil(np.maximum(np.abs(x2 - x1), np.abs(y2 - y1))).astype(np.int64) + 1

    total = int(count.sum())
    if total > _OUTLINE_SAMPLES:
        # far more line than there are pixels: thin the edges out evenly
        step = int(math.ceil(total / _OUTLINE_SAMPLES))
        pick = np.arange(0, 3 * m, step)
        start_v, stop_v = start_v[pick], stop_v[pick]
        x1, y1, x2, y2, count = x1[pick], y1[pick], x2[pick], y2[pick], count[pick]
        np.minimum(count, 2 * res, out=count)
        total = int(count.sum())
        if total > 2 * _OUTLINE_SAMPLES:
            keep = max(1, int(np.searchsorted(np.cumsum(count), 2 * _OUTLINE_SAMPLES)))
            start_v, stop_v = start_v[:keep], stop_v[:keep]
            x1, y1, x2, y2, count = x1[:keep], y1[:keep], x2[:keep], y2[:keep], count[:keep]
            total = int(count.sum())

    edge = np.repeat(np.arange(count.size), count)
    first = np.cumsum(count) - count
    step_index = np.arange(total) - first[edge]
    t = step_index / np.maximum(count[edge] - 1, 1)
    x = x1[edge] + (x2[edge] - x1[edge]) * t
    y = y1[edge] + (y2[edge] - y1[edge]) * t
    col = np.clip(np.floor(x).astype(np.int64), 0, res - 1)
    row = np.clip(np.floor(y).astype(np.int64), 0, res - 1)
    d = depth[start_v[edge]] + (depth[stop_v[edge]] - depth[start_v[edge]]) * t
    np.clip(d, 0.0, 1.0, out=d)

    sample = np.arange(total, dtype=np.uint64)
    key = ((d * _DEPTH_MAX).astype(np.uint64) << np.uint64(_ID_BITS)) | sample
    lines = np.full(res * res, _EMPTY, dtype=np.uint64)
    np.minimum.at(lines, row * res + col, key)

    # thicken: every drawn pixel spreads to a thickness x thickness square
    grid = lines.reshape(res, res)
    before = thickness // 2
    padded = np.full((res + thickness - 1, res + thickness - 1), _EMPTY, dtype=np.uint64)
    padded[before:before + res, before:before + res] = grid
    thick = grid.copy()
    for dy in range(thickness):
        for dx in range(thickness):
            np.minimum(thick, padded[dy:dy + res, dx:dx + res], out=thick)

    drawn = np.flatnonzero(thick.ravel() != _EMPTY)
    if drawn.size == 0:
        return
    which = (thick.ravel()[drawn] & _ID_MASK).astype(np.intp)
    e = edge[which]
    tt = t[which][:, None]
    rgb = colors[start_v[e]] * (1.0 - tt) + colors[stop_v[e]] * tt
    rgb *= _OUTLINE_SHADE
    np.clip(rgb, 0.0, 255.0, out=rgb)
    image[drawn] = (rgb + 0.5).astype(np.uint8)


def _render_view(
    points: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    normals: np.ndarray,
    matrix: np.ndarray,
    res: int,
    line_thickness: int,
) -> np.ndarray:
    """Draw one view; returns uint8 (res, res, 3).

    points float64 (N, 3) inside the unit ball, colors float64 (N, 3) in
    0..255, normals float64 (N, 3) unit length, matrix one camera frame.
    """
    k = 0.5 * res * _FIT
    half = 0.5 * res
    sx = np.rint((half + (points @ matrix[0]) * k) * _ONE).astype(np.int64)
    sy = np.rint((half - (points @ matrix[1]) * k) * _ONE).astype(np.int64)
    depth = np.clip(0.5 - 0.5 * (points @ matrix[2]), 0.0, 1.0)  # 0 = nearest

    zkey = np.full(res * res, _EMPTY, dtype=np.uint64)
    m = int(faces.shape[0])
    for start in range(0, m, _FACE_BLOCK):
        _raster_faces(faces[start:start + _FACE_BLOCK], start, sx, sy, depth, zkey, res)

    image = np.empty((res, res, 3), dtype=np.uint8)
    image[:] = BACKGROUND
    # The light keeps its place relative to the camera (upper left front), so
    # every view is lit the same way.  Brightness per vertex, for a surface
    # seen from its outside and from its inside:
    towards_light = np.clip(normals @ (_LIGHT @ matrix), -1.0, 1.0)
    lit_front = _AMBIENT + _DIFFUSE * (0.5 + 0.5 * towards_light) ** 2
    lit_back = _AMBIENT + _DIFFUSE * (0.5 - 0.5 * towards_light) ** 2
    painted = _shade(image, zkey, faces, sx, sy, colors, lit_front, lit_back, res)
    if painted:
        _draw_rim(image, (zkey != _EMPTY).reshape(res, res), max(1, line_thickness - 1))

    # Less paint than a thin line across the model would need?  Then the view
    # is (nearly) edge-on: draw the edges so the model can still be seen.
    span = float(max(int(sx.max() - sx.min()), int(sy.max() - sy.min()))) / _ONE
    if painted < 1.5 * span + 9.0:
        _draw_outline(image.reshape(res * res, 3), faces, sx, sy, depth, colors, res, line_thickness)
    return image


def _fit(view: np.ndarray, size: int) -> np.ndarray:
    """Bring a drawn view to exactly size x size pixels."""
    res = int(view.shape[0])
    if res == size:
        return view
    method = Image.Resampling.BOX if res > size else Image.Resampling.BILINEAR
    return np.asarray(Image.fromarray(view).resize((size, size), method))


def _draw_captions(sheet: np.ndarray, size: int) -> None:
    """Write a small label in the top-left corner of each view.

    The labels use a built-in 5x7 dot font, so they look the same on every
    computer.  They are left out when the views are too small for a label to
    fit in the corner without possibly touching the model.
    """
    if not _DRAW_CAPTIONS:
        return
    scale = max(1, size // 192)
    margin = max(2, size // 48)
    longest = max(len(text) for text in _CAPTIONS)
    width = (longest * 6 - 1) * scale
    height = 7 * scale
    # the model stays inside a circle of radius FIT * size / 2 around the middle
    dx = 0.5 * size - (margin + width)
    dy = 0.5 * size - (margin + height)
    if dx <= 0 or dy <= 0 or math.hypot(dx, dy) < 0.5 * _FIT * size + 2.0:
        return
    for text, (row, col) in zip(_CAPTIONS, _SLOTS):
        top = row * size + margin
        left = col * size + margin
        for index, char in enumerate(text):
            glyph = _GLYPHS.get(char)
            if glyph is None:
                continue
            for gy, line in enumerate(glyph):
                for gx, mark in enumerate(line):
                    if mark == "#":
                        y = top + gy * scale
                        x = left + (index * 6 + gx) * scale
                        sheet[y:y + scale, x:x + scale] = _CAPTION_COLOR


def render_preview(
    vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    normals: np.ndarray,
    size: int,
) -> tuple[bytes, list[str]]:
    """Draw the four-view picture and return it as PNG bytes.

    Inputs: vertices float32 (N, 3), faces int32 (M, 3), colors uint8 (N, 3),
    normals float32 (N, 3) unit length, and ``size`` = the side of one view
    in pixels.  Output: (PNG bytes of a picture 2 * size wide and high,
    list of plain-language warnings).  Layout: front top-left, right side
    top-right, back bottom-left, three-quarter view bottom-right.
    """
    warnings: list[str] = []
    points, _centre, _radius = unit_ball(vertices, faces)
    views = _view_matrices()
    full = size * _SUPERSAMPLE
    res, stride = _choose_resolution(points, faces, views, full)
    drawn_faces = faces if stride == 1 else np.ascontiguousarray(faces[::stride])
    if stride > 1:
        warnings.append(
            "preview.png shows only part of the model, coarsely: the model is made of a very large "
            "number of big overlapping triangles, more than can be drawn in reasonable time"
        )
    elif res < size:
        warnings.append(
            "preview.png was drawn at reduced sharpness: the model is made of a very large number "
            "of big overlapping triangles"
        )

    colour_values = colors.astype(np.float64)
    normal_values = normals.astype(np.float64)
    thickness = max(1, int(math.ceil(1.5 * res / size)))

    sheet = np.empty((2 * size, 2 * size, 3), dtype=np.uint8)
    sheet[:] = BACKGROUND
    for matrix, (row, col) in zip(views, _SLOTS):
        view = _render_view(points, drawn_faces, colour_values, normal_values, matrix, res, thickness)
        sheet[row * size:(row + 1) * size, col * size:(col + 1) * size] = _fit(view, size)
    _draw_captions(sheet, size)

    buffer = io.BytesIO()
    Image.fromarray(sheet).save(buffer, format="PNG", compress_level=6)
    return buffer.getvalue(), warnings

