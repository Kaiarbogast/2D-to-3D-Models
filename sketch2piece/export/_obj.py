"""Wavefront OBJ writer (text; colours ride along on the vertex lines).

    # comment lines
    v x y z r g b      one per vertex, colour as decimals from 0 to 1
    f a b c            one per triangle, vertex numbers counted from 1

Nothing else is written, so the number of "v " lines is the number of
vertices and the number of "f " lines is the number of triangles.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

__all__ = ["obj_chunks"]

_ROWS = 1 << 15  # lines formatted per step; keeps memory flat for huge models
_VERTEX_LINE = "v %.9g %.9g %.9g %.6f %.6f %.6f\n"
_FACE_LINE = "f %d %d %d\n"


def obj_chunks(vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray) -> Iterator[bytes]:
    """Yield the text of an .obj file as ASCII byte blocks.

    vertices float32 (N, 3) are written unchanged (Y-up) with nine
    significant digits, enough to read back exactly the same float32 values.
    colors uint8 (N, 3) become value / 255 with six decimals.  faces int32
    (M, 3) are written 1-based.  Lines end with a single line-feed on every
    operating system, so the bytes do not depend on where the tool runs.
    """
    n = int(vertices.shape[0])
    m = int(faces.shape[0])

    yield (
        "# sketch2piece model - millimetres, Y up\n"
        "# vertex lines carry the colour: x y z red green blue (colour 0-1)\n"
        f"# {n} vertices, {m} triangles\n"
    ).encode("ascii")

    for start in range(0, n, _ROWS):
        stop = min(n, start + _ROWS)
        block = np.empty((stop - start, 6), dtype=np.float64)
        block[:, :3] = vertices[start:stop]
        block[:, 3:] = colors[start:stop]
        block[:, 3:] /= 255.0
        text = (_VERTEX_LINE * (stop - start)) % tuple(block.ravel().tolist())
        yield text.encode("ascii")

    for start in range(0, m, _ROWS):
        stop = min(m, start + _ROWS)
        block = faces[start:stop].astype(np.int64) + 1
        text = (_FACE_LINE * (stop - start)) % tuple(block.ravel().tolist())
        yield text.encode("ascii")
