"""The 3D model as it travels between modules (shared data, no behaviour).

A mesh is a list of corner points, a list of triangles joining them, and one
colour per corner point.  It may also carry a TEXTURE: a picture that is
wrapped onto the surface, plus the "UV" numbers that say which spot of the
picture each triangle corner uses.  A texture is what game engines and most
3D programs expect; the per-point colours are the simpler fallback.

TEXTURE COORDINATES (UV)
    * ``u`` runs left to right across the picture, 0..1
    * ``v`` runs TOP to BOTTOM, 0..1 - (0, 0) is the top-left corner of the
      picture, the same way picture rows are counted (this is also glTF's
      convention; exporters flip ``v`` for formats that count from the bottom)
    * UVs are stored per triangle corner, not per point, so the surface stays
      one welded skin even where the picture has a seam

SPACE AND UNITS (every module uses this, exporters convert as needed)
    * millimetres
    * X points to the viewer's right
    * Y points UP
    * Z points toward the viewer (the drawn front faces +Z)
    * triangles are listed counter-clockwise when seen from outside the piece
"""

from __future__ import annotations

import numpy as np
from pydantic import field_validator, model_validator

from .common import ContractModel, as_array

__all__ = ["MAX_VERTICES", "MAX_FACES", "MIN_TEXTURE", "MAX_TEXTURE", "Mesh"]

MAX_VERTICES = 2_000_000
MAX_FACES = 4_000_000
"""Sanity caps so a broken input cannot exhaust memory downstream."""

MIN_TEXTURE = 16
MAX_TEXTURE = 4096
"""Allowed width/height of a texture picture in pixels."""


class Mesh(ContractModel):
    """A coloured triangle mesh.

    INVARIANTS (checked on construction; an instance is always sane)
        * ``vertices`` float32, shape (N, 3), all finite, 3 <= N <= MAX_VERTICES
        * ``faces``    int32,   shape (M, 3), 1 <= M <= MAX_FACES, every index
          in 0..N-1, and no triangle uses the same corner twice
        * ``colors``   uint8,   shape (N, 3), sRGB, one row per vertex
        * ``texture``  None, or uint8 shape (H, W, 3), sRGB, row 0 = top, with
          MIN_TEXTURE <= H, W <= MAX_TEXTURE
        * ``corner_uvs`` None, or float32 shape (M, 3, 2): for triangle ``i``,
          corner ``j`` (the vertex ``faces[i, j]``), the (u, v) spot of the
          texture; every number within 0..1
        * ``texture`` and ``corner_uvs`` come together: both or neither
        * all arrays are read-only

    Lists of lists are accepted in place of arrays.  Anything that breaks an
    invariant raises pydantic's ValidationError (a ValueError).

    A Mesh makes no promise about being closed or tidy - that promise is made
    by whoever produced it (see contracts/shape.py).
    """

    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray
    corner_uvs: np.ndarray | None = None
    texture: np.ndarray | None = None

    @field_validator("vertices", mode="before")
    @classmethod
    def _coerce_vertices(cls, value: object) -> np.ndarray:
        return as_array(value, dtype=np.float32, shape=(None, 3), name="vertices")

    @field_validator("faces", mode="before")
    @classmethod
    def _coerce_faces(cls, value: object) -> np.ndarray:
        return as_array(value, dtype=np.int32, shape=(None, 3), name="faces")

    @field_validator("colors", mode="before")
    @classmethod
    def _coerce_colors(cls, value: object) -> np.ndarray:
        return as_array(value, dtype=np.uint8, shape=(None, 3), name="colors")

    @field_validator("corner_uvs", mode="before")
    @classmethod
    def _coerce_uvs(cls, value: object) -> np.ndarray | None:
        if value is None:
            return None
        return as_array(value, dtype=np.float32, shape=(None, 3, 2), name="corner_uvs")

    @field_validator("texture", mode="before")
    @classmethod
    def _coerce_texture(cls, value: object) -> np.ndarray | None:
        if value is None:
            return None
        return as_array(value, dtype=np.uint8, shape=(None, None, 3), name="texture")

    @model_validator(mode="after")
    def _check(self) -> "Mesh":
        n = self.vertices.shape[0]
        m = self.faces.shape[0]
        if not 3 <= n <= MAX_VERTICES:
            raise ValueError(f"vertices: need between 3 and {MAX_VERTICES} points, got {n}")
        if not 1 <= m <= MAX_FACES:
            raise ValueError(f"faces: need between 1 and {MAX_FACES} triangles, got {m}")
        if self.colors.shape[0] != n:
            raise ValueError(f"colors: need one colour per vertex ({n}), got {self.colors.shape[0]}")
        if self.faces.min() < 0 or self.faces.max() >= n:
            raise ValueError("faces: a triangle refers to a vertex that does not exist")
        f = self.faces
        if ((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])).any():
            raise ValueError("faces: a triangle uses the same vertex twice")
        if (self.texture is None) != (self.corner_uvs is None):
            raise ValueError("texture and corner_uvs must be given together (both or neither)")
        if self.texture is not None and self.corner_uvs is not None:
            th, tw = self.texture.shape[0], self.texture.shape[1]
            if not (MIN_TEXTURE <= th <= MAX_TEXTURE and MIN_TEXTURE <= tw <= MAX_TEXTURE):
                raise ValueError(
                    f"texture: width and height must be between {MIN_TEXTURE} and {MAX_TEXTURE}, got {tw} x {th}"
                )
            if self.corner_uvs.shape[0] != m:
                raise ValueError(
                    f"corner_uvs: need one row per triangle ({m}), got {self.corner_uvs.shape[0]}"
                )
            if self.corner_uvs.min() < 0.0 or self.corner_uvs.max() > 1.0:
                raise ValueError("corner_uvs: every number must be between 0 and 1")
        return self

    @property
    def has_texture(self) -> bool:
        """True when the mesh carries a texture picture and UVs."""
        return self.texture is not None

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def face_count(self) -> int:
        return int(self.faces.shape[0])

    @property
    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """((min_x, min_y, min_z), (max_x, max_y, max_z)) over all vertices."""
        lo = self.vertices.min(axis=0)
        hi = self.vertices.max(axis=0)
        return (float(lo[0]), float(lo[1]), float(lo[2])), (float(hi[0]), float(hi[1]), float(hi[2]))

    @property
    def size(self) -> tuple[float, float, float]:
        """(width, height, depth) of the bounding box in millimetres."""
        lo, hi = self.bounds
        return hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
