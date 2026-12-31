"""Small geometry helpers shared by the file writers, the preview and the viewer.

Private to the export package.  Every function takes plain numpy arrays that
the boundary in ``_api`` has already checked, and never modifies them.
"""

from __future__ import annotations

import numpy as np

__all__ = ["vertex_normals", "srgb_to_linear", "to_z_up", "unit_ball"]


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
    v = vertices.astype(np.float64)
    used = np.zeros(v.shape[0], dtype=bool)
    used[faces.ravel()] = True
    if not used.all():
        v[~used] = v[int(np.argmax(used))]  # park strays on a used vertex for the measuring
    centre = (v.min(axis=0) + v.max(axis=0)) * 0.5
    d = v - centre
    d[~used] = 0.0
    with np.errstate(all="ignore"):
        radius = float(np.sqrt((d * d).sum(axis=1).max()))
    if not np.isfinite(radius) or radius <= 0.0:
        radius = 1.0
    return d / radius, centre, radius
