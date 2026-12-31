"""Binary STL writer (shape only - the format 3D-printer software reads).

    80 bytes   free text (must not begin with "solid", which marks text STL)
    4 bytes    number of triangles
    50 bytes   per triangle: normal, three corners (12 float32), 2 spare bytes
"""

from __future__ import annotations

import struct

import numpy as np

from ._geometry import to_z_up

__all__ = ["stl_chunks"]

_HEADER_TEXT = b"sketch2piece binary STL - millimetres, Z up"
_TRIANGLE = np.dtype([("normal", "<f4", (3,)), ("corners", "<f4", (3, 3)), ("spare", "<u2")])


def stl_chunks(vertices: np.ndarray, faces: np.ndarray) -> list[bytes]:
    """Return the pieces of a binary .stl file (exactly 84 + 50 * M bytes).

    vertices float32 (N, 3) in mesh axes are turned Z-up first:
    file (x, y, z) = mesh (x, -z, y).  Each triangle's normal is worked out
    from its corners; a triangle with no area gets the normal (0, 0, 0).
    """
    m = int(faces.shape[0])
    points = to_z_up(vertices)
    corners = points[faces]  # (M, 3, 3)

    p = corners.astype(np.float64)
    with np.errstate(all="ignore"):
        normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        length = np.sqrt((normal * normal).sum(axis=1))
        good = np.isfinite(length) & (length > 0.0)
        unit = np.zeros((m, 3), dtype=np.float64)
        unit[good] = normal[good] / length[good][:, None]
        unit[~np.isfinite(unit).all(axis=1)] = 0.0

    records = np.zeros(m, dtype=_TRIANGLE)
    records["normal"] = unit
    records["corners"] = corners

    header = _HEADER_TEXT + b"\x00" * (80 - len(_HEADER_TEXT))
    return [header, struct.pack("<I", m), records.tobytes()]
