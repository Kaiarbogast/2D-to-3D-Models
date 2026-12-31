"""Wavefront OBJ writer (text), with its material file for textured models.

WITHOUT A TEXTURE
    # comment lines
    v x y z r g b      one per vertex, colour as decimals from 0 to 1
    f a b c            one per triangle, vertex numbers counted from 1

WITH A TEXTURE
    # comment lines
    mtllib <name>.mtl  names the material file that sits next to the .obj
    v x y z r g b      one per vertex, exactly as above
    vt u v             one per different texture spot.  OBJ counts v from the
                       BOTTOM of the picture, the mesh from the top, so the
                       file holds 1 - v
    usemtl sketch      the material all triangles use
    f a/ta b/tb c/tc   one per triangle: vertex number / texture-spot number,
                       both counted from 1

    The material file names the texture picture (``map_Kd``); the three files
    (.obj, .mtl and the .png) must stay together.

Nothing else is written, so the number of "v " lines is the number of
vertices and the number of "f " lines is the number of triangles.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

__all__ = ["obj_chunks", "mtl_chunks", "MATERIAL_NAME"]

MATERIAL_NAME = "sketch"

_ROWS = 1 << 15  # lines formatted per step; keeps memory flat for huge models
_VERTEX_LINE = "v %.9g %.9g %.9g %.6f %.6f %.6f\n"
_FACE_LINE = "f %d %d %d\n"
_SPOT_LINE = "vt %.9g %.9g\n"
_TEXTURED_FACE_LINE = "f %d/%d %d/%d %d/%d\n"


def obj_chunks(
    vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    corner_uvs: np.ndarray | None = None,
    material_file: str | None = None,
) -> Iterator[bytes]:
    """Yield the text of an .obj file as ASCII byte blocks.

    vertices float32 (N, 3) are written unchanged (Y-up) with nine
    significant digits, enough to read back exactly the same float32 values.
    colors uint8 (N, 3) become value / 255 with six decimals.  faces int32
    (M, 3) are written 1-based.  Lines end with a single line-feed on every
    operating system, so the bytes do not depend on where the tool runs.

    For a textured model pass ``corner_uvs`` float32 (M, 3, 2) (u right, v
    down from the top, 0..1) and ``material_file``, the name of the .mtl file
    written next to the .obj.  Each different (u, v) pair gets one ``vt``
    line holding u and 1 - v (worked out in float32 and written with nine
    significant digits); equal pairs share a line.  With ``corner_uvs`` None
    the output is the plain form without ``vt``, ``mtllib`` or ``usemtl``.
    """
    n = int(vertices.shape[0])
    m = int(faces.shape[0])
    textured = corner_uvs is not None

    header = (
        "# sketch2piece model - millimetres, Y up\n"
        "# vertex lines carry the colour: x y z red green blue (colour 0-1)\n"
        f"# {n} vertices, {m} triangles\n"
    )
    if textured:
        header += (
            "# the texture picture is named in the material file; keep the files together\n"
            f"mtllib {material_file}\n"
        )
    yield header.encode("ascii")

    for start in range(0, n, _ROWS):
        stop = min(n, start + _ROWS)
        block = np.empty((stop - start, 6), dtype=np.float64)
        block[:, :3] = vertices[start:stop]
        block[:, 3:] = colors[start:stop]
        block[:, 3:] /= 255.0
        text = (_VERTEX_LINE * (stop - start)) % tuple(block.ravel().tolist())
        yield text.encode("ascii")

    if not textured:
        for start in range(0, m, _ROWS):
            stop = min(m, start + _ROWS)
            block = faces[start:stop].astype(np.int64) + 1
            text = (_FACE_LINE * (stop - start)) % tuple(block.ravel().tolist())
            yield text.encode("ascii")
        return

    # every different texture spot once, in ascending order of (u, v)
    spots = np.ascontiguousarray(corner_uvs, dtype=np.float32).reshape(-1, 2)
    bits = spots.view(np.uint32)
    key = (bits[:, 0].astype(np.uint64) << np.uint64(32)) | bits[:, 1].astype(np.uint64)
    unique, which = np.unique(key, return_inverse=True)
    u = (unique >> np.uint64(32)).astype(np.uint32).view(np.float32)
    v = (unique & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.float32)
    table = np.empty((int(unique.size), 2), dtype=np.float64)
    table[:, 0] = u
    table[:, 1] = np.float32(1.0) - v  # OBJ counts v from the bottom
    for start in range(0, int(unique.size), _ROWS):
        stop = min(int(unique.size), start + _ROWS)
        text = (_SPOT_LINE * (stop - start)) % tuple(table[start:stop].ravel().tolist())
        yield text.encode("ascii")

    yield f"usemtl {MATERIAL_NAME}\n".encode("ascii")

    which = which.reshape(m, 3)
    for start in range(0, m, _ROWS):
        stop = min(m, start + _ROWS)
        block = np.empty((stop - start, 6), dtype=np.int64)
        block[:, 0::2] = faces[start:stop]
        block[:, 1::2] = which[start:stop]
        block += 1
        text = (_TEXTURED_FACE_LINE * (stop - start)) % tuple(block.ravel().tolist())
        yield text.encode("ascii")


def mtl_chunks(texture_file: str) -> list[bytes]:
    """Return the text of the .mtl material file that goes with a textured .obj.

    One plain material (``MATERIAL_NAME``): white, not shiny, with
    ``texture_file`` - the name of the PNG written next to it - as its colour
    picture (``map_Kd``).  ASCII, line-feed line ends.
    """
    text = (
        "# sketch2piece material - the colour comes from the picture named below\n"
        f"newmtl {MATERIAL_NAME}\n"
        "Ka 1.000000 1.000000 1.000000\n"
        "Kd 1.000000 1.000000 1.000000\n"
        "Ks 0.000000 0.000000 0.000000\n"
        "d 1.000000\n"
        "illum 1\n"
        f"map_Kd {texture_file}\n"
    )
    return [text.encode("ascii")]
