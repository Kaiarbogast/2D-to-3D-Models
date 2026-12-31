"""2-D building fields for one piece of geometry (the body or one part).

For a mask of pixels this module works out

* ``s``  how far inside the outline each pixel is (positive inside, negative
         outside) - this is what keeps the outline where it was drawn, and
* how far the piece reaches toward the viewer at each pixel, by one of three
  methods:

  inflate  every pixel of the "skeleton" of the mask carries the biggest ball
           that fits inside the outline there; the piece is the union of all
           those balls, so limbs come out round at their own width and wide
           areas come out fat
  slab     the same half-depth everywhere
  lathe    every row spun around a vertical axis, as far out as the row's
           farthest drawn pixel

The outline itself is a blurred copy of the drawn one.  That removes the
pixel staircase of the drawing, while genuinely thin things (which the blur
would erase) are added back from their own small discs.

NOTHING DRAWN IS LOST
    The building grid can only hold things that are about one grid spacing
    across.  So everything is built at least that big: a one-pixel hair
    becomes a thin ridge, a speck of dust a small bead, a one-row line a
    thin disc when spun (``thin`` in :func:`make_field` is that smallest
    radius).  Wide things are not touched by this.

HOW THE SOLID IS DESCRIBED
    :meth:`Field.solid` gives, for any point in space, a number that is
    positive inside the piece and negative outside, and that behaves like a
    plain distance to the surface on both sides of it.  The mesher finds the
    surface by drawing straight lines between such numbers, so "behaves like
    a distance" is what makes the surface land in the right place even on a
    coarse grid - in particular around the rim, where the front and the back
    of an inflated shape meet.

Arrays are kept only on a window around the mask (``j0``/``i0`` say where the
window sits) so that many small parts stay cheap.  Row index grows UPWARD
here (the caller has already flipped the picture).
"""

from __future__ import annotations

import numpy as np

from ._distance import blur_1d, contour_distance, gaussian_blur, nearest_seed, signed_distance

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
_APRON = 3
"""Outside the outline, distances are worked out at least this many pixels far."""
_LOST = 1.0
"""A drawn pixel lying more than this many drawing pixels outside the smooth
outline gets a small disc of its own, so that it is not lost."""
_EDGE_BLUR = 0.5
"""Blur (pixels) that rounds the kinks where two small discs meet."""
_RIM_FILL = 1.5
"""A ball is stretched by up to this many drawing pixels to meet the outline
(see :func:`make_field`)."""

_NO_BALL = np.float32(1.0e6)
"""Stands in (squared pixels) where no ball is anywhere near."""
_BIG = np.float32(1.0e12)


class Field:
    """Fields of one owner on a window of the pixel grid (or of the building
    grid once :func:`to_lattice` has been applied).

    kind    INFLATE, SLAB or LATHE
    k       depth factor (1.0 = as deep as wide)
    s       signed distance to the outline, positive inside
    h       half-depth where the piece exists, 0 elsewhere (for book-keeping:
            extents, placement of parts)
    depth   SLAB only: the half-depth of the slab
    h2, d2  INFLATE / LATHE only.  The piece is a union of balls (squashed
            front-to-back by ``k``).  For the ball that stands highest over
            a pixel, ``h2`` is its squared height above that pixel (negative
            beside the ball) and ``d2`` the squared distance to its centre.
    g2, e2  INFLATE only: the same two numbers for a second ball - the one
            that matters most for the rim near this pixel (see
            :func:`make_field`).  None when there is no second ball.
    z0      front/back position of the piece's mid-plane
    """

    __slots__ = ("kind", "k", "j0", "i0", "s", "h", "depth", "h2", "d2", "g2", "e2", "z0")

    def __init__(self, kind, k, j0, i0, s, h, depth=None, h2=None, d2=None, g2=None, e2=None):
        self.kind = kind
        self.k = float(k)
        self.j0 = int(j0)
        self.i0 = int(i0)
        self.s = s
        self.h = h
        self.depth = None if depth is None else float(depth)
        self.h2 = h2
        self.d2 = d2
        self.g2 = g2
        self.e2 = e2
        self.z0 = 0.0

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

    def without(self, gone: np.ndarray) -> "Field":
        """A copy in which the pixels marked in ``gone`` (same window) are
        outside the piece."""
        s = np.where(gone, np.float32(-1.0), self.s)
        h = np.where(gone, np.float32(0.0), self.h)
        out = Field(self.kind, self.k, self.j0, self.i0, s, h, self.depth, self.h2, self.d2, self.g2, self.e2)
        out.z0 = self.z0
        return out

    def solid(self, rows: slice, cols: slice, z: np.ndarray) -> np.ndarray:
        """Inside/outside number of the piece on a block of grid points.

        Inputs
            rows, cols  slices into this Field's window
            z           1-D float32 array: front/back position of the points,
                        measured from the piece's own mid-plane
        Output
            float32 array (rows, cols, len(z)): positive inside, negative
            outside, close to the distance from the surface near the surface.

        The piece is the outline pushed straight through (``s``) cut down to
        its depth: a flat lid for a slab; for inflated and spun shapes the
        union of balls, plus a slope rising from the outline wherever no
        ball reaches.
        """
        s = self.s[rows, cols][:, :, None]
        away = np.abs(z)[None, None, :]
        if self.depth is not None:
            return np.minimum(s, np.float32(self.depth) - away)
        k = np.float32(self.k)
        k2 = k * k
        zz = (z * z)[None, None, :]

        def ball(height_sq: np.ndarray, centre_sq: np.ndarray) -> np.ndarray:
            # a ball squashed by k:  k^2 * h2 - z^2  is zero on its surface;
            # dividing by the steepness there turns it into a distance
            steep = np.sqrt((k2 * k2) * centre_sq[rows, cols][:, :, None] + zz)
            np.maximum(steep, np.float32(1e-6), out=steep)
            steep *= np.float32(2.0)
            out = k2 * height_sq[rows, cols][:, :, None] - zz
            out /= steep
            return out

        val = ball(self.h2, self.d2)
        if self.g2 is not None:
            np.maximum(val, ball(self.g2, self.e2), out=val)
        slope = (k * s - away) * np.float32(1.0 / np.sqrt(1.0 + float(k2)))
        np.maximum(val, slope, out=val)
        np.minimum(val, s, out=val)
        return val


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


def _disc_union(rad_map: np.ndarray, cap: float) -> np.ndarray:
    """Signed distance to the union of many small discs (positive inside).
    ``rad_map`` holds a radius at every disc centre and 0 elsewhere; outside
    values stop at ``-cap``.

    For every pixel the disc that matters most is found with
    :func:`ball_union`, and the distance to that one disc is returned.  The
    edge of the union is exactly where it should be; deep inside, where
    several discs overlap, the number can be a little small, which is
    harmless."""
    t2, e2 = ball_union(rad_map, int(np.ceil(cap)) + 1)
    found = e2 < np.float32(0.5) * _NO_BALL
    dist = np.sqrt(np.maximum(t2 + e2, 0)) - np.sqrt(e2)
    return np.where(found, np.maximum(dist, np.float32(-cap)), np.float32(-cap)).astype(np.float32)


def ball_union(rad: np.ndarray, reach: int) -> tuple[np.ndarray, np.ndarray]:
    """Height of a union of balls over every pixel.

    Inputs
        rad    radius at every ball centre, 0 elsewhere (2-D float32)
        reach  how many pixels beyond the balls the answer is still needed

    Output
        (h2, d2), both float32.  For the ball that stands highest over a
        pixel - or, beside the balls, the one whose edge is nearest in the
        same sense - ``h2`` is  radius^2 - (distance to its centre)^2  (the
        squared height of the ball there; negative outside it) and ``d2``
        is the squared distance to its centre.  Where no ball centre lies
        within its own radius plus ``reach``, h2 = -1e6 and d2 = 1e6.

    Exact: the pixels are swept one direction at a time, trying every offset
    up to the largest radius plus ``reach`` (the squared distances add up
    over the two directions).  Ties are always broken the same way.
    """
    h, w = rad.shape
    seed = rad > 0
    if not seed.any():
        return np.full((h, w), -_NO_BALL, dtype=np.float32), np.full((h, w), _NO_BALL, dtype=np.float32)
    rad = rad.astype(np.float32)
    cost = np.where(seed, -(rad * rad), _BIG).astype(np.float32)  # squared distance minus squared radius
    size = np.where(seed, rad, np.float32(0)).astype(np.float32)
    limit = int(np.ceil(float(rad.max()))) + int(reach)
    for axis in (0, 1):
        n = cost.shape[axis]
        before_cost = cost.copy()
        before_size = size.copy()

        def part(a: np.ndarray, lo: int, hi: int) -> np.ndarray:
            return a[lo:hi] if axis == 0 else a[:, lo:hi]

        for d in range(1, min(limit, n - 1) + 1):
            dd = np.float32(d * d)
            for tgt, src in (((d, n), (0, n - d)), ((0, n - d), (d, n))):
                cand = part(before_cost, *src) + dd
                cur = part(cost, *tgt)
                better = cand < cur
                np.copyto(cur, cand, where=better)
                np.copyto(part(size, *tgt), part(before_size, *src), where=better)
    found = cost < np.float32(0.5) * _BIG
    h2 = np.where(found, -cost, -_NO_BALL).astype(np.float32)
    d2 = np.where(found, np.maximum(size * size + cost, 0), _NO_BALL).astype(np.float32)
    return h2, d2


def make_field(
    mask: np.ndarray,
    kind: str,
    k: float,
    u: int = 1,
    axis: float | None = None,
    reach: int = 0,
    thin: float = 0.0,
) -> Field | None:
    """Build the fields for one mask.

    Inputs
        mask   2-D bool array (row index grows upward)
        kind   INFLATE, SLAB or LATHE
        k      depth factor (1.0 = as deep as wide)
        u      how many working pixels one drawing pixel was enlarged to
               (1 = not enlarged); steps of that size are smoothed away
        axis   LATHE only: column of the spin axis (may be fractional)
        reach  how many pixels beyond the piece its fields must stay
               accurate (about two spacings of the building grid)
        thin   the smallest radius, in pixels, anything is built at (about
               three quarters of a grid spacing; 0 = no such floor)

    Output
        a Field, or None when the mask is empty.  Every pixel of the mask
        ends up inside the piece or within about a drawing pixel of it.

    How the outline is made smooth without losing thin things: the main
    outline is a blurred distance picture of the mask (which removes the pixel
    staircase but would also erase anything about one pixel wide), measured
    again exactly so that every ball touches it.  Lines, tips and specks too
    thin for that - or too thin for the building grid - are added back from
    small discs of their own, none smaller than ``thin``.
    """
    reach = max(0, int(reach))
    floor = max(0.0, float(thin))
    if kind == LATHE:
        return _make_lathe(mask, k, 0.8 * u, axis, max(3, reach) + int(np.ceil(floor)), floor, u)
    sigma = _OUTLINE_BLUR * u
    blur_r = int(np.ceil(3.0 * sigma))
    cap = float(max(_APRON, reach))
    win = _window(mask, max(blur_r + _APRON + 2, reach + 1 + int(np.ceil(floor))))
    if win is None:
        return None
    j0, i0, m = win
    raw = signed_distance(m, float(blur_r + 2))
    smooth = contour_distance(gaussian_blur(raw, sigma), cap)

    # the bulk: balls that touch the smooth outline
    bulk = (smooth > 0) & _on_skeleton(smooth)
    rad = np.where(bulk, smooth, np.float32(0)).astype(np.float32)

    # thin things: pixels that are as deep inside as any neighbour, and no
    # deeper than the blur can keep or the building grid can hold
    d_in = np.where(m, raw + np.float32(0.5), np.float32(0))
    own = np.maximum(d_in - np.float32(_RADIUS_TRIM), np.float32(floor))  # the disc a pixel would get
    ridge = m & (d_in <= max(_THIN_DEPTH * u, floor + 1.0)) & ~_steep(d_in, np.float32(_RIDGE_SLOPE_EDGE))
    seeds = np.where(ridge, own, np.float32(0)).astype(np.float32)
    s = smooth
    for _ in range(2):
        if seeds.any():
            fine = _disc_union(seeds, cap)
            # the blur only ever adds (it rounds the notches between discs)
            s = np.maximum(smooth, np.maximum(fine, gaussian_blur(fine, _EDGE_BLUR)))
        # anything drawn that is still well outside gets a disc of its own
        lost = m & (s < np.float32(-_LOST * u)) & (seeds == 0)
        if not lost.any():
            break
        seeds = np.where(lost, own, seeds).astype(np.float32)
    rad = np.maximum(rad, seeds)
    s = s.astype(np.float32)
    inside = s > 0
    r_max = float(rad.max())
    if kind == SLAB:
        depth = k * max(r_max, floor)
        h = np.where(inside, np.float32(depth), np.float32(0)).astype(np.float32)
        return Field(SLAB, k, j0, i0, s, h, depth=depth)
    h2, d2 = ball_union(rad, reach + 1)
    g2, e2 = _rim_balls(rad, s, np.float32(_RIM_FILL * u), reach + 1)
    tall = np.maximum(np.maximum(np.maximum(h2, g2), 0), s * s)  # at least the slope rising from the outline
    h = np.where(inside, np.float32(k) * np.sqrt(tall), 0).astype(np.float32)
    return Field(INFLATE, k, j0, i0, s, h, h2=h2, d2=d2, g2=g2, e2=e2)


def _rim_balls(rad: np.ndarray, s: np.ndarray, fill: np.float32, reach: int) -> tuple[np.ndarray, np.ndarray]:
    """The ball that shapes the rim near every pixel, stretched to meet the
    outline.

    A ball touches the outline at one point; right beside it the outline may
    run a fraction of a pixel further out (every drawn curve is a staircase
    of pixels).  Left alone, that hairline becomes a tiny ledge all round the
    rim.  So:

    * the ball chosen for a pixel is the one that would stand highest there
      if every ball were ``fill`` pixels bigger - near a rim that is the big
      ball that makes the rim, not some small ball that happens to sit in
      the hairline;
    * close to the outline the pixel is treated as lying as deep inside that
      ball as it lies inside the outline, as long as that moves it by no
      more than ``fill`` pixels.  Three drawing pixels in from the outline
      nothing is moved any more.

    Returns (g2, e2) in the sense of :func:`ball_union`.
    """
    big = np.where(rad > 0, rad + fill, np.float32(0)).astype(np.float32)
    g2, e2 = ball_union(big, reach)
    size = np.maximum(np.sqrt(np.maximum(g2 + e2, 0)) - fill, 0)  # the ball's true radius
    away = np.sqrt(e2)
    gap = np.clip(s - size + away, 0, fill)
    gap *= np.clip((np.float32(2.0) * fill - s) / fill, 0, 1)
    moved = np.maximum(away - gap, 0)
    e2 = (moved * moved).astype(np.float32)
    g2 = (size * size - e2).astype(np.float32)
    return g2, e2


def _make_lathe(
    mask: np.ndarray, k: float, sigma: float, axis: float | None, margin: int, floor: float, u: int
) -> Field | None:
    """A spun shape: every row becomes a circle around the axis, reaching as
    far out as the row's farthest drawn pixel (for a drawing that is the same
    on both sides of the axis that is simply half its width).  Rows where
    nothing is drawn end the shape with a flat cap.

    Nothing is built smaller than ``floor``: a row's circle has at least that
    radius; a run of rows shorter than twice that is lengthened equally at
    both ends until it is; and a brim only a row or two tall is made that
    tall as well, so that the building grid cannot slip past it.

    Beyond its ends the shape is described as if it simply carried on with
    the radius of its last row, and is then cut off flat at the end - that
    keeps the numbers near a cap as well-behaved as those near the sides."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    ja, jb = int(rows[0]), int(rows[-1]) + 1
    sub = mask[ja:jb]
    w = mask.shape[1]
    first = np.argmax(sub, axis=1)
    last = w - 1 - np.argmax(sub[:, ::-1], axis=1)
    has = sub.any(axis=1)
    if axis is None:
        cols = np.flatnonzero(mask.any(axis=0))
        axis = 0.5 * (float(cols[0]) + float(cols[-1]))
    c0 = float(axis)
    far = np.maximum(c0 - first, last - c0) + 0.5  # to the outer edge of the farthest pixel
    half = np.where(has, np.maximum(far, max(floor, 0.5)), 0.0)
    n = jb - ja + 2 * margin
    occ = np.zeros(n, dtype=bool)
    occ[margin : margin + jb - ja] = has
    vals = np.zeros(n, dtype=np.float64)
    vals[margin : margin + jb - ja] = half
    spread = int(np.ceil(floor - 0.5))  # rows either side of a thin brim that take its radius
    if spread > 0:
        vals = np.where(occ, np.maximum(vals, _thin_peaks(vals, spread, float(u))), vals)
    # smooth the staircase of the profile, but never pull a row in by more
    # than a drawing pixel (a one-row brim keeps its reach)
    sm = np.maximum(blur_1d(vals, sigma, occ), vals - float(u)).astype(np.float32)
    # every row: the radius of the nearest drawn row, and how far the row is
    # from the nearest end of the shape (positive inside)
    to_gap = np.sqrt(nearest_seed(~occ[:, None], want_index=False)[0][:, 0])
    to_row_sq, near_row, _ = nearest_seed(occ[:, None], want_index=True)
    near = near_row[:, 0]
    r = sm[near]
    ends = np.where(occ, to_gap - np.float32(0.5), np.float32(0.5) - np.sqrt(to_row_sq[:, 0])).astype(np.float32)
    if floor > 0.0:
        # runs of drawn rows that are too short to be held: lengthen them
        start = occ & ~np.concatenate([[False], occ[:-1]])
        run = np.cumsum(start) - 1  # run number of every drawn row
        length = np.bincount(run[occ], minlength=int(start.sum()))
        short = np.maximum(np.float32(floor) - np.float32(0.5) * length[run[near]], 0)
        ends = (ends + short).astype(np.float32)
    reach = int(np.ceil(max(float(r.max()), 0.0))) + margin
    i_lo = int(np.floor(c0)) - reach
    i_hi = int(np.ceil(c0)) + reach
    dx = np.arange(i_lo, i_hi + 1, dtype=np.float32) - np.float32(c0)
    rr = r[:, None]
    s = np.minimum(rr - np.abs(dx)[None, :], ends[:, None]).astype(np.float32)
    d2 = np.broadcast_to((dx * dx)[None, :], s.shape).astype(np.float32)
    h2 = (rr * rr - d2).astype(np.float32)
    h = np.where(s > 0, np.float32(k) * np.sqrt(np.maximum(h2, 0)), 0).astype(np.float32)
    return Field(LATHE, k, ja - margin, i_lo, s, h, h2=h2, d2=d2)


def _slide(a: np.ndarray, reach: int, pick) -> np.ndarray:
    """``pick`` (np.minimum or np.maximum) of every entry with its
    neighbours up to ``reach`` places away; beyond the ends counts as 0."""
    padded = np.concatenate([np.zeros(reach), a, np.zeros(reach)])
    out = a.copy()
    for d in range(1, reach + 1):
        out = pick(out, padded[reach - d : reach - d + a.size])
        out = pick(out, padded[reach + d : reach + d + a.size])
    return out


def _thin_peaks(profile: np.ndarray, reach: int, least: float) -> np.ndarray:
    """Widen the thin peaks of a row-by-row radius profile.

    A peak is thin when it stands out by more than ``least`` from the widest
    profile that never changes faster than ``reach`` rows allow (what is
    left after sliding a bar ``2 * reach + 1`` rows long along underneath
    it).  The result holds, around every thin peak, the peak's radius for
    ``reach`` rows either side, and 0 elsewhere.  Smooth profiles - a ball,
    a cone - have no thin peaks and come back as all zeros."""
    opened = _slide(_slide(profile, reach, np.minimum), reach, np.maximum)
    peaks = np.where(profile - opened > least, profile, 0.0)
    return _slide(peaks, reach, np.maximum)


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


def to_lattice(f: Field, step: float) -> Field:
    """Re-express a Field on the building grid, whose nodes sit every
    ``step`` pixels (``step`` may be smaller than 1: a grid finer than the
    pixels).  Lengths are converted to grid spacings.  With ``step == 1`` the
    Field is returned unchanged."""
    if step == 1.0:
        return f
    inv = np.float32(1.0 / step)
    jf, jl, jh, jt = _sample_axis(f.s.shape[0], f.j0, step)
    if_, il, ih, it = _sample_axis(f.s.shape[1], f.i0, step)

    def sample(a: np.ndarray) -> np.ndarray:
        if jl.size == 0 or il.size == 0:
            return np.zeros((jl.size, il.size), dtype=np.float32)
        rows = a[jl] * (1 - jt)[:, None] + a[jh] * jt[:, None]
        return (rows[:, il] * (1 - it)[None, :] + rows[:, ih] * it[None, :]).astype(np.float32)

    s = sample(f.s) * inv
    h = np.where(s > 0, sample(f.h) * inv, 0).astype(np.float32)
    if f.depth is not None:
        out = Field(f.kind, f.k, jf, if_, s, h, depth=f.depth / step)
    else:
        sq = inv * inv
        out = Field(f.kind, f.k, jf, if_, s, h, h2=sample(f.h2) * sq, d2=sample(f.d2) * sq)
        if f.g2 is not None:
            out.g2 = sample(f.g2) * sq
            out.e2 = sample(f.e2) * sq
    out.z0 = float(np.rint(f.z0 / step))
    return out
