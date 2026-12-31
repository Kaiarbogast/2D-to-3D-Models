"""From 2-D fields to a closed triangle surface ("surface nets").

The solid is described by a number at every node of a 3-D lattice: positive
inside, negative outside.  The lattice is never held in memory as a whole -
it is visited a few rows at a time - so even large drawings stay within a
modest amount of memory.

Lattice coordinates used throughout: (j, i, k) = (up, right, toward viewer),
one unit = one lattice step.
"""

from __future__ import annotations

import numpy as np

from ._distance import graph_components
from ._fields import LATHE, Field

_FAR = np.float32(-1.0e4)
_CHUNK_NODES = 3_000_000

DISC = "disc"
SQUARE = "square"


class Scene:
    """Everything the mesher needs, in lattice units.

    owners      list of Field (index = owner number)
    cx          lattice column where X = 0
    floor_y     the solid is cut off below this height
    stand       None, or (DISC | SQUARE, half_width, y_bottom, y_top)
    """

    __slots__ = ("owners", "cx", "floor_y", "stand")

    def __init__(self, owners: list[Field], cx: float, floor_y: float, stand):
        self.owners = owners
        self.cx = float(cx)
        self.floor_y = float(floor_y)
        self.stand = stand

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

    __slots__ = ("pos", "cell", "owner", "quads")

    def __init__(self, pos, cell, owner, quads):
        self.pos = pos  # (n, 3) float64, columns = x (right), y (up), z (viewer)
        self.cell = cell  # (n, 3) int64 lattice cell (j, i, k) of each vertex
        self.owner = owner  # (n,) owner number
        self.quads = quads  # (m, 4) vertex numbers, counter-clockwise from outside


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
        or an int - the number of quads found so far - when the surface would
        exceed ``max_quads`` (the caller then retries with a coarser lattice).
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
    quad_ids: list[np.ndarray] = []
    n_quads = 0

    ja = j_lo
    while ja < j_hi:
        jb = min(j_hi, ja + rows_per)
        built = _fill_chunk(scene, extents, ja, jb)
        if built is not None:
            field, own, ia, ka = built
            ids, pos, vown, quads = _nets_chunk(field, own, ja, ia, ka, j_lo, i_lo, k_lo, n_i, n_k)
            if ids.size:
                cell_ids.append(ids)
                cell_pos.append(pos)
                cell_own.append(vown)
            if quads.size:
                quad_ids.append(quads)
                n_quads += quads.shape[0]
                if n_quads > max_quads:
                    return n_quads
        ja = jb
    if not cell_ids or not quad_ids:
        return None
    ids = np.concatenate(cell_ids)
    pos = np.concatenate(cell_pos)
    own = np.concatenate(cell_own)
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
    return Surface(xyz, cell, own.astype(np.int64), quads.astype(np.int64))


def _fill_chunk(scene: Scene, extents: list[_Extent], ja: int, jb: int):
    """Evaluate the solid on lattice rows ja..jb (inclusive).  Returns
    (values, owner, first column, first depth index) or None when empty."""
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
        if f.kind == LATHE:
            dx = np.arange(f.i0 + ca, f.i0 + cb + 1, dtype=np.float32) - np.float32(f.c0)
            zz = z / np.float32(f.k)
            rad = np.sqrt(dx[:, None] ** 2 + zz[None, :] ** 2)
            val = f.r[rows][:, None, None] - rad[None, :, :]
        else:
            val = f.h[rows, cols][:, :, None] - np.abs(z)[None, None, :]
            np.minimum(val, f.s[rows, cols][:, :, None], out=val)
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

    # nothing of the figure exists below the floor
    # (only rows at or just above the floor can change sign or neighbour one)
    y = np.arange(ja, jb + 1, dtype=np.float32) - np.float32(scene.floor_y)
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
        np.copyto(own[tgt], np.uint8(scene.stand_owner), where=better)
    return field, own, lo_i, lo_k


_CORNERS = np.array([(dj, di, dk) for dj in (0, 1) for di in (0, 1) for dk in (0, 1)], dtype=np.int64)
_EDGES = (
    (0, 1), (2, 3), (4, 5), (6, 7),
    (0, 2), (1, 3), (4, 6), (5, 7),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def _nets_chunk(field, own, ja, ia, ka, j_lo, i_lo, k_lo, n_i_all, n_k_all):
    """Surface nets on one chunk.  Returns (cell ids, vertex positions in
    lattice (j, i, k) coordinates, vertex owners, quads as cell ids)."""
    n_j, n_i, n_k = field.shape
    inside = field > 0
    empty = (np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros(0, np.uint8), np.zeros((0, 4), np.int64))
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
    for p, q in _EDGES:
        fa = vals[:, p]
        fb = vals[:, q]
        cross = pos_in[:, p] != pos_in[:, q]
        denom = np.where(cross, fa - fb, 1.0)
        t = np.where(cross, fa / denom, 0.0)
        cp = _CORNERS[p]
        dq = _CORNERS[q] - cp
        for axis in range(3):
            if dq[axis]:
                acc[:, axis] += np.where(cross, cp[axis] + t * dq[axis], 0.0)
            elif cp[axis]:
                acc[:, axis] += cross
        cnt += cross
    local = acc / cnt[:, None]

    # owner = owner of the nearest inside corner
    d2 = ((local[:, None, :] - _CORNERS[None, :, :].astype(np.float64)) ** 2).sum(axis=2)
    d2[~pos_in] = np.inf
    near = np.argmin(d2, axis=1)
    vown = own.reshape(-1)[idx[np.arange(cj.size), near]]

    gj = cj + (ja - j_lo)
    gi = ci + (ia - i_lo)
    gk = ck + (ka - k_lo)
    ids = (gj * n_i_all + gi) * n_k_all + gk
    pos = np.stack([cj + ja + local[:, 0], ci + ia + local[:, 1], ck + ka + local[:, 2]], axis=1)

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
    return ids, pos, vown, quad_arr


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


def drop_crumbs(surface: Surface, fraction: float) -> tuple[Surface, int, int]:
    """Remove separate pieces of surface that have fewer than ``fraction`` of
    the quads of the biggest piece, and any vertex no quad uses.
    Returns (surface, pieces kept, pieces removed)."""
    n = surface.pos.shape[0]
    ea, eb = quad_edges(surface.quads, n)
    label = graph_components(n, ea, eb)
    quad_label = label[surface.quads[:, 0]]
    roots, counts = np.unique(quad_label, return_counts=True)
    keep_root = roots[counts >= fraction * counts.max()]
    keep_quad = np.isin(quad_label, keep_root)
    quads = surface.quads[keep_quad]
    used = np.zeros(n, dtype=bool)
    used[quads.reshape(-1)] = True
    remap = np.cumsum(used) - 1
    out = Surface(surface.pos[used], surface.cell[used], surface.owner[used], remap[quads])
    return out, int(keep_root.size), int(roots.size - keep_root.size)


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
