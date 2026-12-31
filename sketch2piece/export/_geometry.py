"""Small geometry helpers shared by the file writers, the preview and the viewer.

Private to the export package.  Every function takes plain numpy arrays that
the boundary in ``_api`` has already checked, and never modifies them.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "vertex_normals",
    "srgb_to_linear",
    "to_z_up",
    "used_points",
    "unit_ball",
    "split_at_seams",
]


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """One unit-length normal per vertex, float32, shape (N, 3).

    The normal is the area-weighted sum of the normals of the triangles that
    touch the vertex.  Vertices that no triangle uses, or whose triangles
    cancel out or have no area, get (0, 0, 1) so that the result is always
    unit length (glTF requires that).

    The work is done in float64, which has room for the whole range of
    float32 coordinates, so very large or very small models neither overflow
    nor vanish.
    """
    n = int(vertices.shape[0])
    out = np.zeros((n, 3), dtype=np.float64)
    out[:, 2] = 1.0

    v = vertices.astype(np.float64)
    ia = faces[:, 0].astype(np.intp)
    ib = faces[:, 1].astype(np.intp)
    ic = faces[:, 2].astype(np.intp)
    with np.errstate(all="ignore"):
        a = v[ia]
        cross = np.cross(v[ib] - a, v[ic] - a)  # length = twice the triangle's area
        cross[~np.isfinite(cross).all(axis=1)] = 0.0
        total = np.empty((n, 3), dtype=np.float64)
        for axis in range(3):
            w = cross[:, axis]
            total[:, axis] = (
                np.bincount(ia, weights=w, minlength=n)
                + np.bincount(ib, weights=w, minlength=n)
                + np.bincount(ic, weights=w, minlength=n)
            )
        length = np.sqrt((total * total).sum(axis=1))
        good = np.isfinite(length) & (length > 0.0)
        out[good] = total[good] / length[good][:, None]
        # Guard against a normal that rounded to nothing after the division.
        check = np.sqrt((out * out).sum(axis=1))
        bad = ~np.isfinite(check) | (np.abs(check - 1.0) > 1e-6)
        if bad.any():
            out[bad] = (0.0, 0.0, 1.0)
    return out.astype(np.float32)


def _srgb_table() -> np.ndarray:
    c = np.arange(256, dtype=np.float64) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return linear.astype(np.float32)


_SRGB_TO_LINEAR = _srgb_table()
_SRGB_TO_LINEAR.setflags(write=False)


def srgb_to_linear(colors: np.ndarray) -> np.ndarray:
    """uint8 sRGB colours (N, 3) -> float32 linear-light values in 0..1.

    Uses the standard piecewise sRGB curve (the one glTF refers to).
    """
    return _SRGB_TO_LINEAR[colors]


def to_z_up(vertices: np.ndarray) -> np.ndarray:
    """Mesh axes (Y up, Z toward the viewer) -> printer / Blender axes (Z up).

    file (x, y, z) = mesh (x, -z, y).  This is a rotation, so the winding of
    the triangles is unchanged.  Returns a new float32 array; a mesh z of 0
    becomes +0.0 (never -0.0) so the bytes are tidy.
    """
    out = np.empty(vertices.shape, dtype=np.float32)
    out[:, 0] = vertices[:, 0]
    np.subtract(np.float32(0.0), vertices[:, 2], out=out[:, 1])
    out[:, 2] = vertices[:, 1]
    return out


def used_points(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The vertices as float64 (N, 3), with stray vertices moved out of the way.

    A vertex that no triangle uses is never drawn, but if it sat far away it
    would still stretch every measurement taken over "all points".  Such
    vertices are moved onto a vertex that is used, so sizes measured on the
    result are those of the drawn piece only.  Returns a new array.
    """
    v = vertices.astype(np.float64)
    used = np.zeros(v.shape[0], dtype=bool)
    used[faces.ravel()] = True
    if not used.all():
        v[~used] = v[int(np.argmax(used))]
    return v


def split_at_seams(
    faces: np.ndarray, corner_uvs: np.ndarray, vertex_count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Repeat points where the texture has a seam.

    A mesh stores a texture spot (u, v) per triangle corner, so one vertex
    may use different spots in different triangles (that is a seam).  File
    formats and graphics cards want exactly one spot per point, so every
    vertex is repeated once for each further spot it uses.

    faces int32 (M, 3), corner_uvs float32 (M, 3, 2) and N = vertex_count.
    Returns ``(source, uvs, corners)``:

        source   int64 (P,)     which mesh vertex each point is a copy of
        uvs      float32 (P, 2) the texture spot of each point
        corners  int64 (M, 3)   the triangles, as point numbers

    P >= N.  The first N points are the mesh vertices themselves, in their
    order (``source[:N]`` is 0..N-1); each keeps the spot of its first use in
    the triangle list.  Points for further spots follow from N on, in the
    order in which they first appear in the triangle list.  The triangles and
    their corners keep their order: ``source[corners]`` equals ``faces`` and
    ``uvs[corners]`` equals ``corner_uvs``.  A vertex that no triangle uses
    stays in the list with spot (0, 0).  The result depends only on the
    arguments.
    """
    n = int(vertex_count)
    m = int(faces.shape[0])
    vertex = faces.reshape(-1).astype(np.int64)  # one entry per triangle corner
    spot = np.ascontiguousarray(corner_uvs, dtype=np.float32).reshape(-1, 2)
    bits = spot.view(np.uint32)
    key = (bits[:, 0].astype(np.uint64) << np.uint64(32)) | bits[:, 1].astype(np.uint64)

    # Corners sorted by vertex, then by texture spot: equal neighbours form a
    # group = one point of the result.  The sort is stable, so the first
    # corner of a group is its earliest use in the triangle list.
    order = np.lexsort((key, vertex))
    vertex_sorted = vertex[order]
    key_sorted = key[order]
    opens = np.empty(3 * m, dtype=bool)
    opens[0] = True
    opens[1:] = (vertex_sorted[1:] != vertex_sorted[:-1]) | (key_sorted[1:] != key_sorted[:-1])
    starts = np.flatnonzero(opens)
    group_count = int(starts.size)
    first_use = order[starts]  # earliest corner of each group
    group_vertex = vertex_sorted[starts]

    # Of the groups of one vertex, the one used first keeps the vertex's own
    # number; the others become new points.
    by_vertex = np.lexsort((first_use, group_vertex))
    in_order = group_vertex[by_vertex]
    leads = np.empty(group_count, dtype=bool)
    leads[0] = True
    leads[1:] = in_order[1:] != in_order[:-1]
    keeps_number = np.empty(group_count, dtype=bool)
    keeps_number[by_vertex] = leads
    extra = np.flatnonzero(~keeps_number)
    extra = extra[np.argsort(first_use[extra], kind="stable")]

    number = np.empty(group_count, dtype=np.int64)
    number[keeps_number] = group_vertex[keeps_number]
    number[extra] = n + np.arange(extra.size, dtype=np.int64)

    total = n + int(extra.size)
    source = np.concatenate([np.arange(n, dtype=np.int64), group_vertex[extra]])
    uvs = np.zeros((total, 2), dtype=np.float32)
    uvs[number] = spot[first_use]

    group_of_corner = np.empty(3 * m, dtype=np.int64)
    group_of_corner[order] = np.cumsum(opens) - 1
    corners = number[group_of_corner].reshape(m, 3)
    return source, uvs, corners


def unit_ball(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Move and scale the model into the ball of radius 1 around the origin.

    Returns (points float64 (N, 3), centre float64 (3,), radius).  Only
    vertices that a triangle actually uses count: the centre is the middle of
    their bounding box and the radius the distance of the farthest of them
    from it.  A stray vertex that no triangle uses therefore cannot shrink
    the picture; such vertices are placed at the centre (they are never
    drawn).  A model with no size at all (every vertex in the same place)
    keeps radius 1 so nothing divides by zero.
    """
    used = np.zeros(vertices.shape[0], dtype=bool)
    used[faces.ravel()] = True
    v = used_points(vertices, faces)  # strays parked on a used vertex for the measuring
    centre = (v.min(axis=0) + v.max(axis=0)) * 0.5
    d = v - centre
    d[~used] = 0.0
    with np.errstate(all="ignore"):
        radius = float(np.sqrt((d * d).sum(axis=1).max()))
    if not np.isfinite(radius) or radius <= 0.0:
        radius = 1.0
    return d / radius, centre, radius
