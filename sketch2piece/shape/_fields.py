"""2-D building fields for one piece of geometry (the body or one part).

For a mask of pixels this module works out

* ``s``  how far inside the outline each pixel is (positive inside) - this
         is what keeps the outline where it was drawn, and
* ``h``  how far the piece reaches toward the viewer at each pixel
         (its half-depth), by one of three methods:

  inflate  every pixel of the "skeleton" of the mask carries the biggest ball
           that fits inside the outline there; the piece is the union of all
           those balls, so limbs come out round at their own width and wide
           areas come out fat
  slab     the same half-depth everywhere
  lathe    the row-by-row half-width spun around a vertical axis

For inflate and slab the outline itself is rebuilt as the union of the same
inscribed discs.  That removes the pixel staircase of the drawing (a single
pixel step has no disc of its own) while keeping genuinely thin things.

Arrays are kept only on a window around the mask (``j0``/``i0`` say where the
window sits) so that many small parts stay cheap.  Row index grows UPWARD
here (the caller has already flipped the picture).
"""

from __future__ import annotations

import numpy as np

from ._distance import blur_1d, contour_distance, gaussian_blur, signed_distance

INFLATE = "inflate"
SLAB = "slab"
LATHE = "lathe"

_OUTLINE_BLUR = 1.0
"""Blur of the outline in drawing pixels (removes the pixel staircase)."""
_RIDGE_SLOPE = 0.97
"""A pixel is a skeleton pixel when the distance-to-outline climbs by less
than this much per pixel there (away from the skeleton it climbs by 1)."""
_RIDGE_SLOPE_EDGE = 0.25
"""The same test for thin things, made much stricter so that single-pixel
steps of the drawing do not count as skeleton."""
_THIN_DEPTH = 2.0
"""Things up to about twice this many drawing pixels wide count as thin."""
_RADIUS_TRIM = 0.25
"""Pixels taken off a radius measured between pixel centres (such distances
over-estimate an inscribed radius by up to half a pixel)."""
_SMALL_DISC = 2.5
_APRON = 3
"""How many pixels beyond a disc its outside distance is still recorded."""
_EDGE_BLUR = 0.5
"""Blur (pixels) that rounds the kinks where two small discs meet."""

_OUTSIDE = np.float32(-4.0)


class Field:
    """Fields of one owner on a window of the pixel grid (or of the building
    lattice once :func:`to_lattice` has been applied)."""

    __slots__ = ("kind", "k", "j0", "i0", "s", "h", "r", "c0", "z0", "r_ref")

    def __init__(self, kind, k, j0, i0, s, h, r=None, c0=0.0, r_ref=0.0):
        self.kind = kind
        self.k = float(k)
        self.j0 = int(j0)
        self.i0 = int(i0)
        self.s = s
        self.h = h
        self.r = r
        self.c0 = float(c0)
        self.z0 = 0.0
        self.r_ref = float(r_ref)

    @property
    def alive(self) -> bool:
        """True when at least one pixel is solidly inside."""
        return bool(self.s.size) and bool(((self.s > 0) & (self.h > 0)).any())

    @property
    def h_max(self) -> float:
        if not self.s.size:
            return 0.0
        inside = (self.s > 0) & (self.h > 0)
        return float(self.h[inside].max()) if inside.any() else 0.0

    def paste(self, shape: tuple[int, int], what: str = "h") -> np.ndarray:
        """The window written into a full-size array (zeros / 'outside' elsewhere).
        ``what`` is 'h' (half-depth where inside, else 0) or 'in' (bool)."""
        inside = (self.s > 0) & (self.h > 0)
        src = np.where(inside, self.h, 0).astype(np.float32) if what == "h" else inside
        out = np.zeros(shape, dtype=src.dtype)
        hh, ww = src.shape
        ja, jb = max(0, self.j0), min(shape[0], self.j0 + hh)
        ia, ib = max(0, self.i0), min(shape[1], self.i0 + ww)
        if ja < jb and ia < ib:
            out[ja:jb, ia:ib] = src[ja - self.j0 : jb - self.j0, ia - self.i0 : ib - self.i0]
        return out


def _window(mask: np.ndarray, margin: int) -> tuple[int, int, np.ndarray] | None:
    """Cut ``mask`` down to its bounding box plus ``margin`` empty pixels on
    every side (the window may stick out of the original array)."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    ja, jb = int(rows[0]), int(rows[-1]) + 1
    ia, ib = int(cols[0]), int(cols[-1]) + 1
    win = np.zeros((jb - ja + 2 * margin, ib - ia + 2 * margin), dtype=bool)
    win[margin : margin + jb - ja, margin : margin + ib - ia] = mask[ja:jb, ia:ib]
    return ja - margin, ia - margin, win


def inscribed_radius(mask: np.ndarray) -> float:
    """Radius in pixels of the largest disc that fits inside ``mask``
    (0 for an empty mask)."""
    w = _window(mask, 1)
    if w is None:
        return 0.0
    return float(signed_distance(w[2], 2.0).max())


def _steep(d: np.ndarray, limit) -> np.ndarray:
    """True where some neighbour is deeper inside by at least ``limit`` per
    pixel of distance (such a pixel is NOT on the skeleton)."""
    h, w = d.shape
    padded = np.pad(d, 1, mode="edge")
    out = np.zeros((h, w), dtype=bool)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            if dj == 0 and di == 0:
                continue
            dist = np.float32(np.hypot(dj, di))
            out |= (padded[1 + dj : 1 + dj + h, 1 + di : 1 + di + w] - d) >= limit * dist
    return out


def _on_skeleton(d: np.ndarray) -> np.ndarray:
    """True where an exact distance picture climbs more slowly than one pixel
    per pixel - which only happens on (or right beside) its skeleton."""
    padded = np.pad(d, 1, mode="edge")
    gy = (padded[2:, 1:-1] - padded[:-2, 1:-1]) * np.float32(0.5)
    gx = (padded[1:-1, 2:] - padded[1:-1, :-2]) * np.float32(0.5)
    return gx * gx + gy * gy < np.float32(_RIDGE_SLOPE * _RIDGE_SLOPE)


def _stamp_small(rad_map: np.ndarray, s: np.ndarray | None, hsq: np.ndarray, r_big: float) -> None:
    """Add many small discs at once (one neighbour offset at a time).
    ``rad_map`` holds a radius at every disc centre and 0 elsewhere.
    ``s`` (optional) receives the signed distance to the discs, ``hsq`` the
    squared ball height."""
    h, w = rad_map.shape
    reach = int(np.ceil(r_big)) + _APRON
    src = np.pad(np.where(rad_map > 0, rad_map, np.float32(-1.0e6)), reach, mode="constant", constant_values=-1.0e6)
    for dj in range(-reach, reach + 1):
        for di in range(-reach, reach + 1):
            dist = float(np.hypot(dj, di))
            if dist > r_big + _APRON:
                continue
            shifted = src[reach + dj : reach + dj + h, reach + di : reach + di + w]
            if s is not None:
                np.maximum(s, shifted - np.float32(dist), out=s)
            if dist < r_big:
                np.maximum(hsq, np.where(shifted > 0, shifted * shifted - np.float32(dist * dist), 0), out=hsq)


def _stamp_large(rad_map: np.ndarray, hsq: np.ndarray) -> None:
    """Add larger balls one at a time (``rad_map``: radius at centres, else 0)."""
    h, w = rad_map.shape
    jj, ii = np.nonzero(rad_map > 0)
    if jj.size == 0:
        return
    rad = rad_map[jj, ii]
    big = int(np.ceil(float(rad.max()))) + 2
    ax = np.arange(-big, big + 1, dtype=np.float32)
    dist_sq = ax[:, None] ** 2 + ax[None, :] ** 2
    for j, i, r in zip(jj.tolist(), ii.tolist(), rad.tolist()):
        n = int(r) + 1
        ja, jb = max(0, j - n), min(h, j + n + 1)
        ia, ib = max(0, i - n), min(w, i + n + 1)
        view = hsq[ja:jb, ia:ib]
        np.maximum(view, np.float32(r * r) - dist_sq[big + ja - j : big + jb - j, big + ia - i : big + ib - i], out=view)


def make_field(
    mask: np.ndarray,
    kind: str,
    k: float,
    u: int = 1,
    axis: float | None = None,
) -> Field | None:
    """Build the fields for one mask.

    Inputs
        mask   2-D bool array (row index grows upward)
        kind   INFLATE, SLAB or LATHE
        k      depth factor (1.0 = as deep as wide)
        u      how many working pixels one drawing pixel was enlarged to
               (1 = not enlarged); steps of that size are smoothed away
        axis   LATHE only: column of the spin axis (may be fractional)

    Output
        a Field, or None when the mask is empty.  A Field whose ``alive`` is
        False means the mask was too thin to survive.

    How the outline is made smooth without losing thin things: the main
    outline is a blurred distance picture of the mask (which removes the pixel
    staircase but would also erase anything about one pixel wide), measured
    again exactly so that every ball touches it; lines and tips that thin are
    added back from their own small discs.
    """
    if kind == LATHE:
        return _make_lathe(mask, k, 0.8 * u, axis)
    sigma = _OUTLINE_BLUR * u
    blur_r = int(np.ceil(3.0 * sigma))
    win = _window(mask, blur_r + _APRON + 2)
    if win is None:
        return None
    j0, i0, m = win
    raw = signed_distance(m, float(blur_r + 2))
    smooth = contour_distance(gaussian_blur(raw, sigma), float(_APRON))

    # the bulk: balls that touch the smooth outline
    bulk = (smooth > 0) & _on_skeleton(smooth)
    rad_bulk = np.where(bulk, smooth, np.float32(0)).astype(np.float32)

    # thin things: pixels that are as deep inside as any neighbour, close to the edge
    d_in = np.where(m, raw + np.float32(0.5), np.float32(0))
    thin = m & (d_in <= _THIN_DEPTH * u) & ~_steep(d_in, np.float32(_RIDGE_SLOPE_EDGE))
    rad_thin = np.where(thin, d_in - np.float32(_RADIUS_TRIM), np.float32(0)).astype(np.float32)

    hsq = np.zeros(m.shape, dtype=np.float32)
    s = smooth
    r_max = float(rad_bulk.max())
    if thin.any():
        fine = np.full(m.shape, -float(_APRON), dtype=np.float32)
        _stamp_small(rad_thin, fine, hsq, float(rad_thin.max()))
        s = np.maximum(smooth, gaussian_blur(fine, _EDGE_BLUR))
        r_max = max(r_max, float(rad_thin.max()))
    inside = s > 0
    if kind == SLAB:
        h = np.where(inside, np.float32(k * r_max), np.float32(0)).astype(np.float32)
    else:
        small = (rad_bulk > 0) & (rad_bulk <= _SMALL_DISC)
        if small.any():
            _stamp_small(np.where(small, rad_bulk, np.float32(0)), None, hsq, _SMALL_DISC)
        _stamp_large(np.where(small, np.float32(0), rad_bulk), hsq)
        hsq = np.maximum(hsq, np.where(inside, s * s, 0))
        h = np.where(inside, np.float32(k) * np.sqrt(hsq), 0).astype(np.float32)
    return Field(kind, k, j0, i0, s.astype(np.float32), h, r_ref=r_max)


def _make_lathe(mask: np.ndarray, k: float, sigma: float, axis: float | None) -> Field | None:
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    ja, jb = int(rows[0]), int(rows[-1]) + 1
    sub = mask[ja:jb]
    w = mask.shape[1]
    first = np.argmax(sub, axis=1)
    last = w - 1 - np.argmax(sub[:, ::-1], axis=1)
    has = sub.any(axis=1)
    half = np.where(has, (last - first + 1) * 0.5, 0.0)
    if axis is None:
        cols = np.flatnonzero(mask.any(axis=0))
        axis = 0.5 * (float(cols[0]) + float(cols[-1]))
    pad = 3
    r = np.full(jb - ja + 2 * pad, float(_OUTSIDE), dtype=np.float64)
    occ = np.zeros(r.size, dtype=bool)
    occ[pad : pad + jb - ja] = has
    vals = np.zeros(r.size, dtype=np.float64)
    vals[pad : pad + jb - ja] = half
    sm = blur_1d(vals, sigma, occ)
    r[occ] = sm[occ]
    return lathe_from_profile(r.astype(np.float32), ja - pad, float(axis), k)


def lathe_from_profile(r: np.ndarray, j0: int, c0: float, k: float) -> Field:
    """Build a LATHE Field (with its matching 2-D ``s`` and ``h`` pictures)
    from a radius-per-row profile; rows that are not occupied hold a negative
    radius."""
    r = r.astype(np.float32)
    r_max = float(r.max()) if r.size else 0.0
    reach = int(np.ceil(max(r_max, 0.0))) + 3
    i_lo = int(np.floor(c0)) - reach
    i_hi = int(np.ceil(c0)) + reach
    dx = np.arange(i_lo, i_hi + 1, dtype=np.float32) - np.float32(c0)
    s = r[:, None] - np.abs(dx)[None, :]
    hsq = np.maximum(r[:, None], 0) ** 2 - dx[None, :] ** 2
    h = np.float32(k) * np.sqrt(np.maximum(hsq, 0))
    h = np.where(s > 0, h, 0).astype(np.float32)
    return Field(LATHE, k, j0, i_lo, s.astype(np.float32), h, r=r, c0=c0, r_ref=max(r_max, 0.0))


def _sample_axis(n: int, origin: int, step: float) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Lattice positions that fall inside a window of ``n`` pixels starting at
    pixel ``origin`` when lattice node L sits at pixel L * step."""
    first = int(np.ceil(origin / step - 1e-9))
    last = int(np.floor((origin + n - 1) / step + 1e-9))
    nodes = np.arange(first, last + 1, dtype=np.float64)
    pos = np.clip(nodes * step - origin, 0.0, max(n - 1, 0))
    lo = np.minimum(np.floor(pos).astype(np.int64), max(n - 2, 0))
    frac = (pos - lo).astype(np.float32)
    hi = np.minimum(lo + 1, n - 1)
    return first, lo, hi, frac


def _resample(a: np.ndarray, j0: int, i0: int, step: float) -> tuple[int, int, np.ndarray]:
    jf, jl, jh, jt = _sample_axis(a.shape[0], j0, step)
    if_, il, ih, it = _sample_axis(a.shape[1], i0, step)
    if jl.size == 0 or il.size == 0:
        return jf, if_, np.zeros((jl.size, il.size), dtype=np.float32)
    rows = a[jl] * (1 - jt)[:, None] + a[jh] * jt[:, None]
    out = rows[:, il] * (1 - it)[None, :] + rows[:, ih] * it[None, :]
    return jf, if_, out.astype(np.float32)


def to_lattice(f: Field, step: float) -> Field:
    """Re-express a Field on the building lattice, whose nodes sit every
    ``step`` pixels.  Distances are converted to lattice steps.  With
    ``step == 1`` the Field is returned unchanged."""
    if step == 1.0:
        return f
    inv = np.float32(1.0 / step)
    if f.kind == LATHE:
        n = f.r.shape[0]
        first, lo, hi, frac = _sample_axis(n, f.j0, step)
        r = (f.r[lo] * (1 - frac) + f.r[hi] * frac) * inv if lo.size else np.zeros(0, np.float32)
        out = lathe_from_profile(r, first, f.c0 / step, f.k)
    else:
        j0, i0, s = _resample(f.s, f.j0, f.i0, step)
        _, _, h = _resample(f.h, f.j0, f.i0, step)
        h = np.where(s > 0, h, 0).astype(np.float32)
        out = Field(f.kind, f.k, j0, i0, s * inv, h * inv, r_ref=f.r_ref / step)
    out.z0 = float(np.rint(f.z0 / step))
    return out
