"""Binary little-endian PLY writer (shape plus one colour per vertex)."""

from __future__ import annotations

import numpy as np

from ._geometry import to_z_up

__all__ = ["ply_chunks"]

_VERTEX = np.dtype([("position", "<f4", (3,)), ("color", "u1", (3,))])  # 15 bytes
_FACE = np.dtype([("count", "u1"), ("corners", "<i4", (3,))])  # 13 bytes


def ply_chunks(vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray) -> list[bytes]:
    """Return the pieces of a binary .ply file.

    Header, then N vertex records (float x, y, z and uchar red, green, blue),
    then M face records (the count 3 as one byte, then three int indices).
    The header holds only the lines the format needs (no comment lines), so
    even the simplest reader can take it in.
    vertices float32 (N, 3) in mesh axes are turned Z-up first:
    file (x, y, z) = mesh (x, -z, y).  Colours are the sRGB bytes unchanged.
    """
    n = int(vertices.shape[0])
    m = int(faces.shape[0])

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        f"element face {m}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")

    vertex_records = np.empty(n, dtype=_VERTEX)
    vertex_records["position"] = to_z_up(vertices)
    vertex_records["color"] = colors

    face_records = np.empty(m, dtype=_FACE)
    face_records["count"] = 3
    face_records["corners"] = faces

    return [header, vertex_records.tobytes(), face_records.tobytes()]
