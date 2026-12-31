"""The small software renderer behind ``preview.png`` and the sprite sheet.

No graphics library is involved: triangles are filled with numpy.

HOW A VIEW IS DRAWN
    1. The caller places every vertex on the picture (straight projection, no
       perspective) and gives each a depth from 0 (nearest) to 1 (farthest).
    2. Corner positions are snapped to 1/256 of a pixel.  For every pixel row
       a triangle crosses, the run of pixels inside it is worked out in whole
       numbers.  That makes the result exact, so neighbouring triangles can
       never leave a crack between them.
    3. Triangles of similar height are handled together in one numpy step
       (never a Python loop over all triangles), which is what makes a model
       of several hundred thousand triangles take a second or two.
    4. Per pixel the nearest triangle wins (a depth buffer).  Both sides of
       a triangle are drawn, so open or inside-out models still show up.
    5. Each visible pixel is coloured once.  Brightness is worked out per
       vertex from a soft light at the upper left front and blended across
       the triangle.  The colour is the blend of the corner colours, or -
       for a mesh with a texture - the texture picture looked up at the
       blended (u, v) spot.  The outermost pixels of the model's outline are
       darkened a little, so that a pale model stands out from a pale
       background.

    A view in which the model covers almost nothing (a flat piece seen
    exactly edge-on) gets its edges drawn as lines instead, so the model is
    visible from every direction.

THE TEXTURE
    The picture is read with smooth (bilinear) blending between neighbouring
    texture pixels, and never beyond its border.  When the texture is much
    finer than the picture being drawn, a copy shrunk by a power of two is
    used, so fine detail is averaged instead of flickering.  (The average
    takes in neighbouring texture pixels, as every renderer's does - a
    texture should have a few pixels of the same colour around each of its
    islands.)

Callers draw at twice the wanted size and shrink, which smooths the edges.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

__all__ = ["Paint", "choose_resolution", "light_levels", "draw_view", "SUPERSAMPLE", "MIN_RES"]

SUPERSAMPLE = 2  # pictures are drawn this many times larger and shrunk
MIN_RES = 16  # a view is never drawn smaller than this, whatever the model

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
_SHADE_BLOCK = 1 << 16  # pixels coloured per step, at least (small steps stay in the processor's cache) ...
_SHADE_BLOCK_MAX = 1 << 20  # ... and at most: a step also costs a little per triangle of the model
_BUCKETS = np.array(
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 24, 28, 32, 40, 48, 64, 96, 128,
     192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 8192],
    dtype=np.int64,
)
_ARANGE = np.arange(int(_BUCKETS[-1]) + 1, dtype=np.int64)

_VIEW_BUDGET = 15e6  # pixel tests allowed per view ...
_PIXEL_BUDGET = 8.0  # ... or this many per pixel of the view, whichever is more ...
_FACE_BUDGET = 6.0  # ... plus this many per triangle (a fine mesh needs a few each)
_OUTLINE_SAMPLES = 2_000_000  # line pixels drawn at most when a view falls back to edges
_OUTLINE_FACES = 400_000  # triangles looked at, at most, in that case

_LIGHT = np.array([-0.35, 0.45, 0.82], dtype=np.float64)
_LIGHT /= math.sqrt(float((_LIGHT * _LIGHT).sum()))
_AMBIENT = 0.50
_DIFFUSE = 0.56
_OUTLINE_SHADE = 0.60  # edge-on models are drawn as lines this much darker than their colour
_RIM_SHADE = 0.60  # the model's outline is darkened so a pale model shows on a pale background

_MAX_LEVEL = 8  # the texture is shrunk by at most 2 ** this ...
_MIN_LEVEL_SIDE = 4  # ... and never below this many pixels a side


class Paint:
    """What the surface of the model is painted with.

    ``colors`` uint8 (N, 3) is the colour per vertex; it is always needed
    (meshes without a texture, and the lines of an edge-on view).
    ``texture`` uint8 (H, W, 3) with ``corner_uvs`` float32 (M, 3, 2) - the
    (u, v) spot of every triangle corner, u to the right, v down from the top
    left, both 0..1 - are given together or not at all.  Nothing is copied or
    changed; shrunken copies of the texture are made when first needed and
    kept for the following views.
    """

    def __init__(
        self,
        colors: np.ndarray,
        texture: np.ndarray | None = None,
        corner_uvs: np.ndarray | None = None,
    ) -> None:
        self.colors = colors.astype(np.float64)
        self.texture = texture
        self.uvs = corner_uvs
        self._levels: dict[int, tuple[np.ndarray, int, int]] = {}
        self._texels: float | None = None

    @property
    def textured(self) -> bool:
        """True when the surface takes its colour from a texture picture."""
        return self.texture is not None and self.uvs is not None

    def every(self, stride: int) -> "Paint":
        """The paint that goes with ``faces[::stride]``."""
        if stride == 1 or not self.textured:
            return self
        other = Paint.__new__(Paint)
        other.colors = self.colors
        other.texture = self.texture
        other.uvs = np.ascontiguousarray(self.uvs[::stride])
        other._levels = self._levels
        other._texels = None
        return other

    def _texel_area(self) -> float:
        """Twice the area, in texture pixels, that all triangles use together."""
        if self._texels is None:
            total = 0.0
            for start in range(0, int(self.uvs.shape[0]), _FACE_BLOCK):
                block = self.uvs[start:start + _FACE_BLOCK].astype(np.float64)
                e1u = block[:, 1, 0] - block[:, 0, 0]
                e1v = block[:, 1, 1] - block[:, 0, 1]
                e2u = block[:, 2, 0] - block[:, 0, 0]
                e2v = block[:, 2, 1] - block[:, 0, 1]
                total += float(np.abs(e1u * e2v - e1v * e2u).sum())
            self._texels = total * float(self.texture.shape[0]) * float(self.texture.shape[1])
        return self._texels

    def level_for(self, pixel_area: float) -> int:
        """Pick how far to shrink the texture for one view.

        ``pixel_area`` is twice the area, in picture pixels, of all triangles
        as drawn in that view.  Level L stands for the texture shrunk by
        2 ** L.  The level is chosen so that about one to two texture pixels
        land on a picture pixel where the surface faces the camera (on
        average half of a model's surface is turned away, hence the 2).
        """
        texels = self._texel_area()
        if not (pixel_area > 0.0 and texels > 0.0):
            return 0
        ratio = texels / (2.0 * pixel_area)
        if not ratio > 1.0:
            return 0
        level = int(math.floor(0.5 * math.log2(ratio)))
        short_side = min(int(self.texture.shape[0]), int(self.texture.shape[1]))
        most = 0
        while most < _MAX_LEVEL and (short_side >> (most + 1)) >= _MIN_LEVEL_SIDE:
            most += 1
        return max(0, min(level, most))

    def level(self, index: int) -> tuple[np.ndarray, int, int]:
        """The texture shrunk by 2 ** index: (pixels, width, height).

        ``pixels`` is one whole number per texture pixel, row after row,
        holding red + 256 * green + 65536 * blue.
        """
        got = self._levels.get(index)
        if got is None:
            picture = self.texture
            if index > 0:
                height, width = int(picture.shape[0]), int(picture.shape[1])
                size = (max(1, width >> index), max(1, height >> index))
                picture = np.asarray(Image.fromarray(picture).resize(size, Image.Resampling.BOX))
            packed = picture[:, :, 0].astype(np.uint32)
            packed |= picture[:, :, 1].astype(np.uint32) << 8
            packed |= picture[:, :, 2].astype(np.uint32) << 16
            got = (np.ascontiguousarray(packed).reshape(-1), int(picture.shape[1]), int(picture.shape[0]))
            self._levels[index] = got
        return got


def _sample(level: tuple[np.ndarray, int, int], u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Look the texture up at the spots (u, v); returns float64 (3, count).

    Texture pixel (i, j) has its centre at ((i + 0.5) / width,
    (j + 0.5) / height).  Between centres the four nearest pixels are blended
    (bilinear); outside the outermost centres the border pixel is used.
    """
    packed, width, height = level
    x = u * float(width)
    x -= 0.5
    np.clip(x, 0.0, width - 1.0, out=x)
    y = v * float(height)
    y -= 0.5
    np.clip(y, 0.0, height - 1.0, out=y)
    i0 = x.astype(np.intp)
    j0 = y.astype(np.intp)
    x -= i0  # how far toward the next pixel, 0..1
    y -= j0
    i1 = np.minimum(i0 + 1, width - 1)
    j0 *= width
    j1 = np.minimum(j0 + width, (height - 1) * width)
    p00 = packed[j0 + i0]
    p10 = packed[j0 + i1]
    p01 = packed[j1 + i0]
    p11 = packed[j1 + i1]
    w11 = x * y
    w10 = x - w11
    w01 = y - w11
    w00 = 1.0 - x - w01
    out = np.empty((3, u.size), dtype=np.float64)
    for channel in range(3):
        shift = 8 * channel
        total = ((p00 >> shift) & 255) * w00
        total += ((p10 >> shift) & 255) * w10
        total += ((p01 >> shift) & 255) * w01
        total += ((p11 >> shift) & 255) * w11
        out[channel] = total
    return out


def _work_terms(points: np.ndarray, faces: np.ndarray, views: list[np.ndarray]) -> tuple[float, float, float]:
    """Sums from which the number of pixel tests at any resolution follows.

    With ``k`` pixels per unit length the given views together need about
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
    return s2, s1, float(len(views)) * m


def choose_resolution(
    points: np.ndarray,
    faces: np.ndarray,
    views: list[np.ndarray],
    full: int,
    pixels_per_unit: float,
    count: int,
) -> tuple[int, int]:
    """Pick the internal size of a view and how many triangles to draw.

    Inputs
        points           float64 (N, 3), in any unit
        faces            int32 (M, 3)
        views            camera frames (3x3: picture-right, picture-up, toward
                         the camera) whose work is measured; may be a sample
                         of the views that will be drawn
        full             the wanted internal side of a view, in pixels
        pixels_per_unit  pixels that one unit of ``points`` spans at ``full``
        count            how many views will really be drawn

    Returns (resolution, stride).  Normally that is (full, 1).  The
    resolution is lowered step by step while the estimated work is over
    budget; if even the smallest size is too much, only every ``stride``-th
    triangle is drawn.  This keeps the time bounded for any input.  The
    budget is per view and far above what a real surface needs, even at the
    largest allowed size - only a heap of big overlapping triangles gets
    near it.
    """
    s2, s1, s0 = _work_terms(points, faces, views)
    share = float(count) / float(len(views))
    s2 *= share
    s1 *= share
    s0 *= share
    per_view = max(_VIEW_BUDGET, _PIXEL_BUDGET * full * full) + _FACE_BUDGET * float(faces.shape[0])
    budget = float(count) * per_view

    def work(res: int) -> float:
        k = pixels_per_unit * res / full
        return s2 * k * k + s1 * k + s0

    res = full
    while res > MIN_RES and work(res) > budget:
        res = max(MIN_RES, (res * 3) // 4)
    stride = 1
    if work(res) > budget:
        stride = int(math.ceil(work(res) / budget))
    return res, max(1, stride)


def light_levels(normals: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Brightness per vertex for one camera frame.

    The light keeps its place relative to the camera (upper left front), so
    every view is lit the same way.  normals float64 (N, 3) unit length;
    ``matrix`` rows are picture-right, picture-up and toward-the-camera in
    model axes.  Returns (seen from outside, seen from inside), each (N,).
    """
    towards_light = np.clip(normals @ (_LIGHT @ matrix), -1.0, 1.0)
    lit_front = _AMBIENT + _DIFFUSE * (0.5 + 0.5 * towards_light) ** 2
    lit_back = _AMBIENT + _DIFFUSE * (0.5 - 0.5 * towards_light) ** 2
    return lit_front, lit_back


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
) -> float:
    """Fill the depth buffer with one block of triangles.

    Returns twice the area, in pixels, of the block's triangles as drawn
    (hidden ones and both facings included).
    """
    ia = faces[:, 0].astype(np.intp)
    ib = faces[:, 1].astype(np.intp)
    ic = faces[:, 2].astype(np.intp)
    ax, ay = sx[ia], sy[ia]
    bx, by = sx[ib], sy[ib]
    cx, cy = sx[ic], sy[ic]
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    drawn_area = float(np.abs(area).sum(dtype=np.float64)) / float(_ONE * _ONE)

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
        return drawn_area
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
    return drawn_area


def _shade(
    image: np.ndarray,
    zkey: np.ndarray,
    faces: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    paint: Paint,
    level: tuple[np.ndarray, int, int] | None,
    lit_front: np.ndarray,
    lit_back: np.ndarray,
    res: int,
) -> int:
    """Colour every pixel that a triangle covers; returns how many there are.

    ``image`` is uint8 (res, res, 3) and ``zkey`` the finished depth buffer.
    The light is worked out once per vertex (``lit_front`` for a triangle
    seen from its outside, ``lit_back`` from its inside).  Without a texture
    (``level`` is None) the lit corner colours are blended evenly across each
    triangle.  With one, the corners' (u, v) spots and brightness are blended
    instead and the texture ``level`` is looked up per pixel.
    """
    m = int(faces.shape[0])
    flat = image.reshape(res * res, 3)
    colors = paint.colors
    painted = 0
    block = min(_SHADE_BLOCK_MAX, max(_SHADE_BLOCK, m))
    band = max(1, block // res) * res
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
        light_a = np.where(outside, lit_front[ia], lit_back[ia])
        light_b = np.where(outside, lit_front[ib], lit_back[ib])
        light_c = np.where(outside, lit_front[ic], lit_back[ic])
        # Three numbers per corner are blended across the triangle: the lit
        # colour (red, green, blue), or (u, v, brightness) with a texture.
        if level is None:
            qa = (colors[ia] * light_a[:, None]).T
            qb = (colors[ib] * light_b[:, None]).T
            qc = (colors[ic] * light_c[:, None]).T
        else:
            spots = paint.uvs[visible]
            qa = np.empty((3, visible.size), dtype=np.float64)
            qb = np.empty((3, visible.size), dtype=np.float64)
            qc = np.empty((3, visible.size), dtype=np.float64)
            for q, corner, light in ((qa, 0, light_a), (qb, 1, light_b), (qc, 2, light_c)):
                q[0] = spots[:, corner, 0]
                q[1] = spots[:, corner, 1]
                q[2] = light
        qb -= qa
        qc -= qa
        inv = 1.0 / det
        # value = base + per_column * column + per_row * row   (pixel indices)
        # one line of ``plane`` per number: 3 base, 3 per column, 3 per row
        plane = np.empty((9, visible.size), dtype=np.float64)
        per_column = plane[3:6]
        per_row = plane[6:9]
        per_column[:] = (qb * e2y - qc * e1y) * inv
        per_row[:] = (qc * e1x - qb * e2x) * inv
        plane[0:3] = qa + per_column * (0.5 - axf) + per_row * (0.5 - ayf)

        mine = np.take(plane, slot[fid], axis=1)  # (9, pixels)
        rgb = mine[3:6]
        rgb *= cols.astype(np.float64)
        part = mine[6:9]
        part *= rows.astype(np.float64)
        rgb += part
        rgb += mine[0:3]
        if level is not None:
            brightness = rgb[2]
            rgb = _sample(level, rgb[0], rgb[1])
            rgb *= brightness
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
    colour - can be seen against a light background.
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
) -> np.ndarray:
    """Draw the triangles' edges as lines; returns the pixels drawn on.

    Used only when a view shows next to nothing (a flat model seen exactly
    edge-on, or a model with no size), so that the model is still visible.
    Lines take the blended colours of their two end points.  ``image`` is
    uint8 (res * res, 3); the result holds positions in it.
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
        return drawn
    which = (thick.ravel()[drawn] & _ID_MASK).astype(np.intp)
    e = edge[which]
    tt = t[which][:, None]
    rgb = colors[start_v[e]] * (1.0 - tt) + colors[stop_v[e]] * tt
    rgb *= _OUTLINE_SHADE
    np.clip(rgb, 0.0, 255.0, out=rgb)
    image[drawn] = (rgb + 0.5).astype(np.uint8)
    return drawn


def draw_view(
    sx: np.ndarray,
    sy: np.ndarray,
    depth: np.ndarray,
    faces: np.ndarray,
    paint: Paint,
    lit_front: np.ndarray,
    lit_back: np.ndarray,
    res: int,
    line_thickness: int,
    background: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one view of the model.

    Inputs
        sx, sy          int64 (N,): where each vertex lands on the picture,
                        in 1/256 of a pixel; x runs right and y runs DOWN
                        from the top-left corner of the picture
        depth           float64 (N,), 0 (nearest) to 1 (farthest)
        faces           int32 (M, 3)
        paint           the Paint that goes with exactly these faces
        lit_front/back  float64 (N,) brightness per vertex (``light_levels``)
        res             side of the picture in pixels (at most 8192)
        line_thickness  width in pixels of the lines of an edge-on view; the
                        darkened outline is one pixel thinner
        background      colour of the pixels the model does not cover

    Returns ``(image, covered)``: uint8 (res, res, 3) and bool (res, res),
    True where the model was drawn.  At least one pixel is covered whenever
    any part of the model lies on the picture.
    """
    zkey = np.full(res * res, _EMPTY, dtype=np.uint64)
    m = int(faces.shape[0])
    drawn_area = 0.0
    for start in range(0, m, _FACE_BLOCK):
        drawn_area += _raster_faces(faces[start:start + _FACE_BLOCK], start, sx, sy, depth, zkey, res)

    image = np.empty((res, res, 3), dtype=np.uint8)
    image[:] = background
    level = paint.level(paint.level_for(drawn_area)) if paint.textured else None
    painted = _shade(image, zkey, faces, sx, sy, paint, level, lit_front, lit_back, res)
    covered = (zkey != _EMPTY).reshape(res, res)
    if painted:
        _draw_rim(image, covered, max(1, line_thickness - 1))

    # Less paint than a thin line across the model would need?  Then the view
    # is (nearly) edge-on: draw the edges so the model can still be seen.
    span = float(max(int(sx.max() - sx.min()), int(sy.max() - sy.min()))) / _ONE
    if painted < 1.5 * span + 9.0:
        drawn = _draw_outline(image.reshape(res * res, 3), faces, sx, sy, depth, paint.colors, res, line_thickness)
        covered.reshape(res * res)[drawn] = True
    return image, covered
