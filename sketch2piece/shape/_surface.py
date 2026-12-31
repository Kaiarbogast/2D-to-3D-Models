"""From 2-D fields to a closed triangle surface ("surface nets").

The solid is described by a number at every node of a 3-D lattice (the
building grid): positive inside, negative outside.  The lattice is never held
in memory as a whole - it is visited a few rows at a time - so even large
drawings stay within a modest amount of memory.

WATERTIGHT BY CONSTRUCTION
    The surface gets one corner point per lattice cell it passes through and
    one four-sided patch per lattice edge that goes from inside to outside.
    Two patches then meet along every seam - except where the four nodes of
    one lattice face are inside / outside in a checkerboard pattern (two
    bits of the solid touching at a point): there four patches would share
    one seam.  Before the surface is made, every such face is removed by
    declaring one of its two outside nodes "just inside" (:func:`_unpinch`),
    which joins the two bits properly.  That is repeated until no
    checkerboard face is left, so every edge of the finished surface is
    shared by exactly two triangles.

Lattice coordinates used throughout: (j, i, k) = (up, right, toward viewer),
one unit = one lattice step.
"""

from __future__ import annotations

import numpy as np

from ._distance import graph_components
from ._fields import Field

_FAR = np.float32(-1.0e4)
_CHUNK_NODES = 3_000_000
_JOIN = np.float32(0.25)
"""Value given to a node that is declared inside to remove a pinch point:
the surface then passes about a quarter of a lattice step beyond it."""

DISC = "disc"
SQUARE = "square"


class Scene:
    """Everything the mesher needs, in lattice units.

    owners      list of Field (index = owner number)
    cx          lattice column where X = 0
    floor_y     lowest height of the solid (underside of the stand, or the
                flat-cut bottom)
    stand       None, or (DISC | SQUARE, half_width, y_bottom, y_top)
    clip_y      the owners (the figure) exist only above this height: the
                stand's top, or the floor when there is no stand
    """

    __slots__ = ("owners", "cx", "floor_y", "stand", "clip_y")

    def __init__(self, owners: list[Field], cx: float, floor_y: float, stand, clip_y: float | None = None):
        self.owners = owners
        self.cx = float(cx)
        self.floor_y = float(floor_y)
        self.stand = stand
        self.clip_y = float(floor_y if clip_y is None else clip_y)

    @property
    def stand_owner(self) -> int:
        return len(self.owners)


class _Extent:
    """Where one owner has material, row by row (for tight working windows)."""

    __slots__ = ("has", "imin", "imax", "hmax")

    def __init__(self, f: Field):
        inside = (f.s > 0) & (f.h > 0)
        self.has = inside.any(axis=1)
        n = inside.shape[1]
        self.imin = np.where(self.has, np.argmax(inside, axis=1), n)
        self.imax = np.where(self.has, n - 1 - np.argmax(inside[:, ::-1], axis=1), -1)
        self.hmax = np.where(inside, f.h, 0).max(axis=1) if inside.size else np.zeros(inside.shape[0])


class Surface:
    """Raw result of the extraction (lattice coordinates)."""

    __slots__ = ("pos", "cell", "owner", "quads", "flat")

    def __init__(self, pos, cell, owner, quads, flat):
        self.pos = pos  # (n, 3) float64, columns = x (right), y (up), z (viewer)
        self.cell = cell  # (n, 3) int64 lattice cell (j, i, k) of each vertex
        self.owner = owner  # (n,) owner number
        self.quads = quads  # (m, 4) vertex numbers, counter-clockwise from outside
        # (n, 2) float64: where the vertex belongs in x and z if its cell is
        # cut by a level plane (the floor, the stand's top) - see _nets_chunk
        self.flat = flat


def frame_bounds(scene: Scene) -> tuple[int, int, int, int, int, int] | None:
    """Lattice box (j_lo, j_hi, i_lo, i_hi, k_lo, k_hi), inclusive, that holds
    the whole solid with two spare nodes on every side.  None = nothing to build."""
    j_top = None
    i_lo = i_hi = None
    k_reach = 0.0
    for f in scene.owners:
        ext = _Extent(f)
        rows = np.flatnonzero(ext.has)
        if rows.size == 0:
            continue
        top = f.j0 + int(rows[-1])
        j_top = top if j_top is None else max(j_top, top)
        lo = f.i0 + int(ext.imin[rows].min())
        hi = f.i0 + int(ext.imax[rows].max())
        i_lo = lo if i_lo is None else min(i_lo, lo)
        i_hi = hi if i_hi is None else max(i_hi, hi)
        k_reach = max(k_reach, abs(f.z0) + float(ext.hmax.max()))
    if scene.stand is not None:
        _, half, y_bot, y_top = scene.stand
        top = int(np.ceil(y_top))
        j_top = top if j_top is None else max(j_top, top)
        lo = int(np.floor(scene.cx)) - int(np.ceil(half))
        hi = int(np.ceil(scene.cx)) + int(np.ceil(half))
        i_lo = lo if i_lo is None else min(i_lo, lo)
        i_hi = hi if i_hi is None else max(i_hi, hi)
        k_reach = max(k_reach, half)
    if j_top is None:
        return None
    kr = int(np.ceil(k_reach)) + 5
    j_lo = int(np.floor(scene.floor_y)) - 2
    return j_lo, j_top + 3, i_lo - 5, i_hi + 5, -kr, kr


def extract(scene: Scene, max_quads: int) -> Surface | int | None:
    """Walk the lattice and build the surface.

    Output
        a Surface; or None when no lattice node is inside (nothing to build);
        or an int - a rough guess of how many quads the whole surface would
        have - when it would exceed ``max_quads`` (the caller then retries
        with a coarser lattice).
    """
    bounds = frame_bounds(scene)
    if bounds is None:
        return None
    j_lo, j_hi, i_lo, i_hi, k_lo, k_hi = bounds
    if j_hi - j_lo < 2:
        return None
    n_i = i_hi - i_lo + 1
    n_k = k_hi - k_lo + 1
    extents = [_Extent(f) for f in scene.owners]
    rows_per = int(max(4, min(96, _CHUNK_NODES // max(1, n_i * n_k))))

    cell_ids: list[np.ndarray] = []
    cell_pos: list[np.ndarray] = []
    cell_own: list[np.ndarray] = []
    cell_flat: list[np.ndarray] = []
    quad_ids: list[np.ndarray] = []
    n_quads = 0

    # Neighbouring chunks share one lattice row.  ``carry`` hands the final
    # inside/outside state of that row (after pinch removal) to the next
    # chunk, which must not change it any more.
    carry = None
    ja = j_lo
    while ja < j_hi:
        jb = min(j_hi, ja + rows_per)
        built = _fill_chunk(scene, extents, ja, jb, carry)
        carry = None
        if built is not None:
            field, own, ia, ka = built
            _unpinch(field)
            last = field[-1] > 0
            if last.any():
                carry = (ia, ka, last)
            stand_owner = scene.stand_owner if scene.stand is not None else -1
            ids, pos, vown, quads, flat = _nets_chunk(field, own, ja, ia, ka, j_lo, i_lo, k_lo, n_i, n_k, stand_owner)
            if ids.size:
                cell_ids.append(ids)
                cell_pos.append(pos)
                cell_own.append(vown)
                cell_flat.append(flat)
            if quads.size:
                quad_ids.append(quads)
                n_quads += quads.shape[0]
                if n_quads > max_quads:
                    # what was found so far, scaled up to all the rows
                    return int(n_quads * (j_hi - j_lo) / max(1, jb - j_lo))
        ja = jb
    if not cell_ids or not quad_ids:
        return None
    ids = np.concatenate(cell_ids)
    pos = np.concatenate(cell_pos)
    own = np.concatenate(cell_own)
    flat = np.concatenate(cell_flat)
    flat[:, 0] -= scene.cx
    quads_lin = np.concatenate(quad_ids)
    quads = np.searchsorted(ids, quads_lin)
    quads = np.minimum(quads, ids.size - 1)
    good = (ids[quads] == quads_lin).all(axis=1)
    if not good.all():  # cannot happen on a padded lattice; never emit a hole
        quads = quads[good]
    jk, kk = np.divmod(ids, n_k)
    jj, ii = np.divmod(jk, n_i)
    cell = np.stack([jj + j_lo, ii + i_lo, kk + k_lo], axis=1)
    xyz = np.empty_like(pos)
    xyz[:, 0] = pos[:, 1] - scene.cx
    xyz[:, 1] = pos[:, 0]
    xyz[:, 2] = pos[:, 2]
    return Surface(xyz, cell, own.astype(np.int64), quads.astype(np.int64), flat)


def _fill_chunk(scene: Scene, extents: list[_Extent], ja: int, jb: int, carry=None):
    """Evaluate the solid on lattice rows ja..jb (inclusive).  Returns
    (values, owner, first column, first depth index) or None when empty.

    ``carry`` is None or (first column, first depth index, bool picture):
    which nodes of row ``ja`` the previous chunk left inside.  Row ``ja`` is
    made to agree with it exactly, so both chunks see the same solid there.
    """
    jobs = []
    lo_i = hi_i = lo_k = hi_k = None

    def widen(a, b, c, d):
        nonlocal lo_i, hi_i, lo_k, hi_k
        lo_i = a if lo_i is None else min(lo_i, a)
        hi_i = b if hi_i is None else max(hi_i, b)
        lo_k = c if lo_k is None else min(lo_k, c)
        hi_k = d if hi_k is None else max(hi_k, d)

    for num, (f, ext) in enumerate(zip(scene.owners, extents)):
        ra = max(ja, f.j0)
        rb = min(jb, f.j0 + f.s.shape[0] - 1)
        if ra > rb:
            continue
        loc = slice(ra - f.j0, rb - f.j0 + 1)
        has = ext.has[loc]
        if not has.any():
            continue
        ca = max(0, int(ext.imin[loc][has].min()) - 2)
        cb = min(f.s.shape[1] - 1, int(ext.imax[loc][has].max()) + 2)
        reach = int(np.ceil(float(ext.hmax[loc].max()))) + 2
        z0 = int(f.z0)
        jobs.append((num, f, ra, rb, ca, cb, z0 - reach, z0 + reach))
        widen(f.i0 + ca, f.i0 + cb, z0 - reach, z0 + reach)
    stand = scene.stand
    stand_rows = None
    if stand is not None:
        _, half, y_bot, y_top = stand
        ra = max(ja, int(np.floor(y_bot)) - 1)
        rb = min(jb, int(np.ceil(y_top)) + 1)
        if ra <= rb:
            stand_rows = (ra, rb)
            reach = int(np.ceil(half)) + 2
            widen(int(np.floor(scene.cx)) - reach, int(np.ceil(scene.cx)) + reach, -reach, reach)
    carried = None
    if carry is not None:
        c_i, c_k, c_in = carry
        ci, ck = np.nonzero(c_in)
        if ci.size:
            carried = (ci + c_i, ck + c_k)
            widen(int(carried[0].min()), int(carried[0].max()), int(carried[1].min()), int(carried[1].max()))
    if lo_i is None:
        return None
    lo_i -= 1
    hi_i += 1
    lo_k -= 1
    hi_k += 1
    n_j, n_i, n_k = jb - ja + 1, hi_i - lo_i + 1, hi_k - lo_k + 1
    field = np.full((n_j, n_i, n_k), _FAR, dtype=np.float32)
    own = np.zeros((n_j, n_i, n_k), dtype=np.uint8)

    for num, f, ra, rb, ca, cb, ka, kb in jobs:
        rows = slice(ra - f.j0, rb - f.j0 + 1)
        cols = slice(ca, cb + 1)
        z = np.arange(ka, kb + 1, dtype=np.float32) - np.float32(f.z0)
        val = f.solid(rows, cols, z)
        tgt = (
            slice(ra - ja, rb - ja + 1),
            slice(f.i0 + ca - lo_i, f.i0 + cb - lo_i + 1),
            slice(ka - lo_k, kb - lo_k + 1),
        )
        cur = field[tgt]
        better = val > cur
        np.copyto(cur, val, where=better)
        if num:
            np.copyto(own[tgt], np.uint8(num), where=better)

    # nothing of the figure exists below the stand's top (or below the floor)
    # (only rows at or just above that height can change sign or neighbour one)
    y = np.arange(ja, jb + 1, dtype=np.float32) - np.float32(scene.clip_y)
    n_low = int(np.count_nonzero(y < 2.0))
    if n_low:
        np.minimum(field[:n_low], y[:n_low, None, None], out=field[:n_low])

    if stand_rows is not None:
        shape, half, y_bot, y_top = stand
        ra, rb = stand_rows
        reach = int(np.ceil(half)) + 2
        ia = int(np.floor(scene.cx)) - reach
        ib = int(np.ceil(scene.cx)) + reach
        x = np.arange(ia, ib + 1, dtype=np.float32) - np.float32(scene.cx)
        z = np.arange(-reach, reach + 1, dtype=np.float32)
        if shape == DISC:
            side = np.float32(half) - np.sqrt(x[:, None] ** 2 + z[None, :] ** 2)
        else:
            side = np.minimum(np.float32(half) - np.abs(x)[:, None], np.float32(half) - np.abs(z)[None, :])
        yy = np.arange(ra, rb + 1, dtype=np.float32)
        slab = np.minimum(yy - np.float32(y_bot), np.float32(y_top) - yy)
        val = np.minimum(side[None, :, :], slab[:, None, None])
        tgt = (
            slice(ra - ja, rb - ja + 1),
            slice(ia - lo_i, ib - lo_i + 1),
            slice(-reach - lo_k, reach - lo_k + 1),
        )
        cur = field[tgt]
        better = val > cur
        np.copyto(cur, val, where=better)
        # the stand owns nothing above its top: a node up there that is
        # filled in later (to join two bits of the figure that touch at a
        # corner) belongs to the figure and is coloured like it
        np.copyto(own[tgt], np.uint8(scene.stand_owner), where=better & (yy <= np.float32(y_top))[:, None, None])

    # the row shared with the previous chunk: exactly as that chunk left it
    first = field[0]
    want = np.zeros(first.shape, dtype=bool)
    if carried is not None:
        want[carried[0] - lo_i, carried[1] - lo_k] = True
    first[want & (first <= 0)] = _JOIN
    first[~want & (first > 0)] = -_JOIN
    return field, own, lo_i, lo_k


_FACE_AXES = (
    ((0, 1, 0), (0, 0, 1)),
    ((1, 0, 0), (0, 1, 0)),
    ((1, 0, 0), (0, 0, 1)),
)
"""The three kinds of lattice face, each given by the two steps that span it."""


def _is_checker(inside: np.ndarray, j, i, k, d1, d2) -> np.ndarray:
    """True for the faces (base node (j, i, k), spanned by d1 and d2) whose
    corners are inside / outside in a checkerboard pattern."""
    a = inside[j, i, k]
    b = inside[j + d1[0], i + d1[1], k + d1[2]]
    c = inside[j + d2[0], i + d2[1], k + d2[2]]
    d = inside[j + d1[0] + d2[0], i + d1[1] + d2[1], k + d1[2] + d2[2]]
    return (a == d) & (b == c) & (a != b)


def _unpinch(field: np.ndarray) -> int:
    """Remove every pinch point from one chunk of lattice values, in place.

    A pinch point is a lattice face whose four corners are inside / outside
    in a checkerboard pattern.  For each one, the outside corner that is
    closer to being inside is given a small positive value, which joins the
    two inside corners through it.  That can create a new checkerboard next
    door, so the step is repeated until none is left; it always ends because
    nodes only ever change from outside to inside.

    The first row of the chunk is never changed (it is shared with the chunk
    before, which has already been turned into surface); a face touching it
    is always resolved through its corner in the second row.

    Returns the number of nodes changed.  The same input always gives the
    same result.
    """
    shape = field.shape
    n_j, n_i, n_k = shape
    inside = field > 0
    flat_field = field.reshape(-1)
    flat_inside = inside.reshape(-1)
    found = []
    for d1, d2 in _FACE_AXES:
        e = (d1[0] + d2[0], d1[1] + d2[1], d1[2] + d2[2])
        a = inside[: n_j - e[0], : n_i - e[1], : n_k - e[2]]
        d = inside[e[0] :, e[1] :, e[2] :]
        b = inside[d1[0] : n_j - d2[0], d1[1] : n_i - d2[1], d1[2] : n_k - d2[2]]
        c = inside[d2[0] : n_j - d1[0], d2[1] : n_i - d1[1], d2[2] : n_k - d1[2]]
        found.append(np.nonzero((a == d) & (b == c) & (a != b)))
    changed = 0
    while any(f[0].size for f in found):
        picks = []
        for (d1, d2), (j, i, k) in zip(_FACE_AXES, found):
            if j.size == 0:
                continue
            base_in = inside[j, i, k]
            # the two outside corners: the pair next to the base when the
            # base is inside, otherwise the base and its opposite corner
            p = [np.where(base_in, x + d1[n], x) for n, x in enumerate((j, i, k))]
            q = [np.where(base_in, x + d2[n], x + d1[n] + d2[n]) for n, x in enumerate((j, i, k))]
            free_p = p[0] > 0
            free_q = q[0] > 0
            use_q = free_q & (~free_p | (field[q[0], q[1], q[2]] > field[p[0], p[1], p[2]]))
            usable = free_p | free_q
            node = [np.where(use_q, q[n], p[n])[usable] for n in range(3)]
            picks.append(np.ravel_multi_index(node, shape))
        if not picks:
            break
        chosen = np.unique(np.concatenate(picks))
        if chosen.size == 0:
            break
        flat_field[chosen] = _JOIN
        flat_inside[chosen] = True
        changed += int(chosen.size)
        # only faces around the changed nodes can have become checkerboards
        nj, ni, nk = np.unravel_index(chosen, shape)
        found = []
        for d1, d2 in _FACE_AXES:
            e = (d1[0] + d2[0], d1[1] + d2[1], d1[2] + d2[2])
            offs = ((0, 0, 0), d1, d2, e)
            cj = np.concatenate([nj - o[0] for o in offs])
            ci = np.concatenate([ni - o[1] for o in offs])
            ck = np.concatenate([nk - o[2] for o in offs])
            ok = (cj >= 0) & (ci >= 0) & (ck >= 0) & (cj + e[0] < n_j) & (ci + e[1] < n_i) & (ck + e[2] < n_k)
            cj, ci, ck = cj[ok], ci[ok], ck[ok]
            bad = _is_checker(inside, cj, ci, ck, d1, d2)
            lin = np.unique(np.ravel_multi_index((cj[bad], ci[bad], ck[bad]), shape))
            found.append(np.unravel_index(lin, shape))
    return changed


_CORNERS = np.array([(dj, di, dk) for dj in (0, 1) for di in (0, 1) for dk in (0, 1)], dtype=np.int64)
_EDGES = (
    (0, 1), (2, 3), (4, 5), (6, 7),
    (0, 2), (1, 3), (4, 6), (5, 7),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def _nets_chunk(field, own, ja, ia, ka, j_lo, i_lo, k_lo, n_i_all, n_k_all, stand_owner=-1):
    """Surface nets on one chunk.  Returns (cell ids, vertex positions in
    lattice (j, i, k) coordinates, vertex owners, quads as cell ids, level
    positions).

    The position of a vertex is the middle of the points where the surface
    crosses the edges of its lattice cell.  The "level position" (columns i
    and k only) uses just the crossings on the cell's level edges: it is
    where the vertex belongs when the cell is cut by a level plane - the
    floor or the stand's top - because there the crossings on the upright
    edges say nothing about where the outline runs, and counting them would
    make the line where a wall meets that plane ragged.  Cells without a
    crossing on a level edge get their ordinary position.

    A cell that holds anything of the figure belongs to the figure; only
    cells with nothing but stand inside belong to the stand
    (``stand_owner``, -1 = there is no stand)."""
    n_j, n_i, n_k = field.shape
    inside = field > 0
    empty = (
        np.zeros(0, np.int64),
        np.zeros((0, 3)),
        np.zeros(0, np.uint8),
        np.zeros((0, 4), np.int64),
        np.zeros((0, 2)),
    )
    if not inside.any():
        return empty

    a = inside[:, :, :-1] | inside[:, :, 1:]
    b = inside[:, :, :-1] & inside[:, :, 1:]
    a = a[:, :-1] | a[:, 1:]
    b = b[:, :-1] & b[:, 1:]
    a = a[:-1] | a[1:]
    b = b[:-1] & b[1:]
    cj, ci, ck = np.nonzero(a & ~b)
    del a, b
    if cj.size == 0:
        return empty

    flat = (cj * n_i + ci) * n_k + ck
    offs = (_CORNERS[:, 0] * n_i + _CORNERS[:, 1]) * n_k + _CORNERS[:, 2]
    idx = flat[:, None] + offs[None, :]
    vals = field.reshape(-1)[idx].astype(np.float64)
    pos_in = vals > 0
    acc = np.zeros((cj.size, 3), dtype=np.float64)
    cnt = np.zeros(cj.size, dtype=np.float64)
    acc_level = np.zeros((cj.size, 2), dtype=np.float64)
    cnt_level = np.zeros(cj.size, dtype=np.float64)
    for p, q in _EDGES:
        fa = vals[:, p]
        fb = vals[:, q]
        cross = pos_in[:, p] != pos_in[:, q]
        denom = np.where(cross, fa - fb, 1.0)
        t = np.where(cross, fa / denom, 0.0)
        cp = _CORNERS[p]
        dq = _CORNERS[q] - cp
        is_level = dq[0] == 0
        for axis in range(3):
            if dq[axis]:
                part = np.where(cross, cp[axis] + t * dq[axis], 0.0)
            elif cp[axis]:
                part = cross.astype(np.float64)
            else:
                continue
            acc[:, axis] += part
            if is_level and axis:
                acc_level[:, axis - 1] += part
        cnt += cross
        if is_level:
            cnt_level += cross
    local = acc / cnt[:, None]
    has_level = cnt_level > 0
    level = np.where(has_level[:, None], acc_level / np.where(has_level, cnt_level, 1.0)[:, None], local[:, 1:])

    # owner = owner of the nearest inside corner (the figure before the stand)
    d2 = ((local[:, None, :] - _CORNERS[None, :, :].astype(np.float64)) ** 2).sum(axis=2)
    corner_own = own.reshape(-1)[idx]
    if stand_owner >= 0:
        d2[corner_own == stand_owner] += 100.0
    d2[~pos_in] = np.inf
    near = np.argmin(d2, axis=1)
    vown = corner_own[np.arange(cj.size), near]

    gj = cj + (ja - j_lo)
    gi = ci + (ia - i_lo)
    gk = ck + (ka - k_lo)
    ids = (gj * n_i_all + gi) * n_k_all + gk
    pos = np.stack([cj + ja + local[:, 0], ci + ia + local[:, 1], ck + ka + local[:, 2]], axis=1)
    flat = np.stack([ci + ia + level[:, 0], ck + ka + level[:, 1]], axis=1)

    def lin(j, i, k):
        return ((j + (ja - j_lo)) * n_i_all + (i + (ia - i_lo))) * n_k_all + (k + (ka - k_lo))

    quads = []
    # edges along i (x): rows 0..n_j-2, depth 1..n_k-2
    lo = inside[: n_j - 1, :-1, 1 : n_k - 1]
    hi = inside[: n_j - 1, 1:, 1 : n_k - 1]
    j, i, k = np.nonzero(lo != hi)
    if j.size:
        k = k + 1
        fwd = lo[j, i, k - 1]
        q = np.stack([lin(j - 1, i, k - 1), lin(j, i, k - 1), lin(j, i, k), lin(j - 1, i, k)], axis=1)
        quads.append(np.where(fwd[:, None], q, q[:, ::-1]))
    # edges along j (y): columns 1..n_i-2, depth 1..n_k-2
    lo = inside[:-1, 1 : n_i - 1, 1 : n_k - 1]
    hi = inside[1:, 1 : n_i - 1, 1 : n_k - 1]
    j, i, k = np.nonzero(lo != hi)
    if j.size:
        fwd = lo[j, i, k]
        i = i + 1
        k = k + 1
        q = np.stack([lin(j, i - 1, k - 1), lin(j, i - 1, k), lin(j, i, k), lin(j, i, k - 1)], axis=1)
        quads.append(np.where(fwd[:, None], q, q[:, ::-1]))
    # edges along k (z): rows 0..n_j-2, columns 1..n_i-2
    lo = inside[: n_j - 1, 1 : n_i - 1, :-1]
    hi = inside[: n_j - 1, 1 : n_i - 1, 1:]
    j, i, k = np.nonzero(lo != hi)
    if j.size:
        fwd = lo[j, i, k]
        i = i + 1
        q = np.stack([lin(j - 1, i - 1, k), lin(j - 1, i, k), lin(j, i, k), lin(j, i - 1, k)], axis=1)
        quads.append(np.where(fwd[:, None], q, q[:, ::-1]))
    quad_arr = np.concatenate(quads) if quads else np.zeros((0, 4), np.int64)
    return ids, pos, vown, quad_arr, flat


# --------------------------------------------------------------------------
# Mesh utilities
# --------------------------------------------------------------------------
def quad_edges(quads: np.ndarray, n_vertices: int) -> tuple[np.ndarray, np.ndarray]:
    """Unique undirected edges (a < b) running along the sides of the quads."""
    a = quads.reshape(-1)
    b = np.roll(quads, -1, axis=1).reshape(-1)
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    key = np.unique(lo * np.int64(n_vertices) + hi)
    return np.divmod(key, np.int64(n_vertices))


def drop_unused(surface: Surface) -> Surface:
    """Remove any vertex that no patch uses (nothing else is removed: every
    separate piece of surface, however small, is something that was drawn)."""
    n = surface.pos.shape[0]
    used = np.zeros(n, dtype=bool)
    used[surface.quads.reshape(-1)] = True
    if bool(used.all()):
        return surface
    remap = np.cumsum(used) - 1
    return Surface(
        surface.pos[used], surface.cell[used], surface.owner[used], remap[surface.quads], surface.flat[used]
    )


def taubin(
    pos: np.ndarray,
    edges: tuple[np.ndarray, np.ndarray],
    passes: int,
    fixed: np.ndarray,
    fixed_y: np.ndarray,
) -> np.ndarray:
    """Taubin smoothing (a shrink step followed by a matching swell step, so
    the model keeps its size).  ``fixed`` vertices do not move at all;
    ``fixed_y`` vertices keep their height."""
    if passes <= 0 or pos.shape[0] == 0:
        return pos
    ea, eb = edges
    n = pos.shape[0]
    deg = np.bincount(ea, minlength=n) + np.bincount(eb, minlength=n)
    deg = np.maximum(deg, 1).astype(np.float64)
    move = ~fixed
    out = pos.copy()
    for _ in range(int(passes)):
        for factor in (0.5, -0.53):
            avg = np.empty_like(out)
            for axis in range(3):
                col = out[:, axis]
                avg[:, axis] = (
                    np.bincount(ea, weights=col[eb], minlength=n) + np.bincount(eb, weights=col[ea], minlength=n)
                ) / deg
            step = factor * (avg - out)
            step[fixed_y, 1] = 0.0
            out[move] += step[move]
    return out


def triangulate(quads: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Split every quad into two triangles along its shorter diagonal."""
    a, b, c, d = quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]
    ac = ((pos[a] - pos[c]) ** 2).sum(axis=1)
    bd = ((pos[b] - pos[d]) ** 2).sum(axis=1)
    use_ac = ac <= bd
    t1 = np.where(use_ac[:, None], np.stack([a, b, c], axis=1), np.stack([a, b, d], axis=1))
    t2 = np.where(use_ac[:, None], np.stack([a, c, d], axis=1), np.stack([b, c, d], axis=1))
    faces = np.empty((quads.shape[0] * 2, 3), dtype=np.int64)
    faces[0::2] = t1
    faces[1::2] = t2
    return faces


def normal_z(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Z part of every vertex normal: +1 = the surface faces the viewer
    there, 0 = side-on, -1 = it faces away.

    The normal of a vertex is the sum of the normals of the triangles around
    it, each weighted by the triangle's area, scaled to length 1 (exactly the
    definition in contracts/shape.py).  A vertex whose normals cancel out
    gets 0."""
    return normals(vertices, faces)[:, 2]


def normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The normal of every vertex, (n, 3) float64, as defined in
    contracts/shape.py: the sum of the normals of the triangles around it,
    each weighted by the triangle's area, scaled to length 1.  A vertex whose
    normals cancel out gets (0, 0, 0)."""
    v = vertices.astype(np.float64)
    f = faces.astype(np.int64)
    a = v[f[:, 0]]
    cross = np.cross(v[f[:, 1]] - a, v[f[:, 2]] - a)  # length = twice the triangle's area
    n = v.shape[0]
    total = np.zeros((n, 3), dtype=np.float64)
    for axis in range(3):
        for corner in range(3):
            total[:, axis] += np.bincount(f[:, corner], weights=cross[:, axis], minlength=n)
    length = np.sqrt((total * total).sum(axis=1))
    return np.where((length > 0.0)[:, None], total / np.where(length > 0.0, length, 1.0)[:, None], 0.0)


def signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Enclosed volume from the triangles (positive when they face outward)."""
    v = vertices.astype(np.float64)
    a, b, c = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def edge_use(faces: np.ndarray, n_vertices: int) -> np.ndarray:
    """How many triangles use each distinct edge."""
    f = faces.astype(np.int64)
    a = f.reshape(-1)
    b = np.roll(f, -1, axis=1).reshape(-1)
    key = np.minimum(a, b) * np.int64(n_vertices) + np.maximum(a, b)
    return np.unique(key, return_counts=True)[1]


def count_pieces(faces: np.ndarray, n_vertices: int) -> int:
    """Number of separate connected pieces of surface."""
    f = faces.astype(np.int64)
    label = graph_components(n_vertices, np.concatenate([f[:, 0], f[:, 1]]), np.concatenate([f[:, 1], f[:, 2]]))
    return int(np.unique(label[f[:, 0]]).size)
