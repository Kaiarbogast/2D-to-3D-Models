"""Contract for the ``export`` module: getting the model out of memory.

WHAT THE MODULE DOES (plain language)
    It writes the finished 3D model to disk in the common file types, draws a
    four-view preview picture, writes a single web page that shows the model
    in 3D, and renders a "sprite sheet": the piece pictured from all round, as
    one image a game can draw without any 3D at all.  All of it is our own
    code: no Blender, no internet, no other program is needed to see a result.

        piece.glb           the model with its colour texture packed inside -
                            ONE file that carries everything.  Opens in
                            Blender, game engines and 3D renderers, the
                            Windows 3D Viewer, PowerPoint, web viewers
        piece.stl           shape only, no colour - what 3D-printer software
                            wants
        piece.ply           the model with a colour per point - Blender,
                            MeshLab
        piece.obj           the model for almost everything; its colours live
          piece.mtl         in two companion files that must stay next to it
          piece_texture.png (the texture picture and a small material file)
        preview.png         front / side / back / three-quarter pictures
        viewer.html         double-click to spin the model in a web browser
        piece_sprites.png   the piece seen from N directions, transparent
        piece_sprites.json  background, plus a small file describing the sheet

WHERE THE IMPLEMENTATION LIVES
    Package ``sketch2piece.export`` must export one function with exactly the
    signature of :meth:`Exporter.export`::

        from sketch2piece.export import export
        result = export(mesh, "out/dragon")

AXES IN THE FILES
    Our meshes are Y-up, Z toward the viewer (contracts/mesh.py).
        GLB, OBJ  written as they are (both formats are Y-up by convention)
        STL, PLY  written Z-up, the convention of printers and of Blender's
                  importers: file (x, y, z) = mesh (x, -z, y).  The piece
                  stands on the plane z = 0 and its front faces -y.
    All files are in millimetres.

COLOUR IN THE FILES
    A mesh always has a colour per point and may also have a texture
    (``mesh.has_texture``).  When it has one, GLB, OBJ, the preview, the
    viewer and the sprites use the texture; without one they fall back to the
    per-point colours.  PLY always carries the per-point colours.
"""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Protocol, Union, runtime_checkable

from pydantic import Field, field_validator

from .common import SAFE_NAME_PATTERN, ContractModel, Sketch2PieceError, is_safe_name
from .mesh import Mesh

__all__ = [
    "ExportFormat",
    "ExportOptions",
    "ExportResult",
    "Exporter",
    "ExportError",
    "ExportInputError",
    "ExportIOError",
    "PREVIEW_KEY",
    "VIEWER_KEY",
    "MTL_KEY",
    "TEXTURE_KEY",
    "SPRITES_KEY",
    "SPRITES_META_KEY",
]

PREVIEW_KEY = "preview"
VIEWER_KEY = "viewer"
MTL_KEY = "mtl"
TEXTURE_KEY = "texture"
SPRITES_KEY = "sprites"
SPRITES_META_KEY = "sprites_meta"
"""Keys used in ``ExportResult.files`` for everything that is not a model
file.  Model files use the format's value ('glb', 'stl', 'ply', 'obj')."""


class ExportError(Sketch2PieceError):
    """Base class for everything the export module raises on purpose."""


class ExportInputError(ExportError):
    """Wrong kind of thing passed in (mesh, folder or options)."""


class ExportIOError(ExportError):
    """The folder could not be created or a file could not be written."""


class ExportFormat(str, Enum):
    GLB = "glb"
    STL = "stl"
    PLY = "ply"
    OBJ = "obj"


class ExportOptions(ContractModel):
    formats: tuple[ExportFormat, ...] = (
        ExportFormat.GLB,
        ExportFormat.STL,
        ExportFormat.PLY,
        ExportFormat.OBJ,
    )
    """Which model files to write.  May be empty.  Repeats are ignored."""
    basename: str = Field("piece", pattern=SAFE_NAME_PATTERN)
    """File name without extension, e.g. 'piece' -> piece.glb.  Letters,
    digits, '-' and '_' only."""
    preview: bool = True
    """Write ``preview.png``."""
    preview_size: int = Field(512, ge=64, le=2048)
    """Side of each of the four views in pixels; the picture is twice that
    wide and twice that high."""
    viewer: bool = True
    """Write ``viewer.html``."""
    title: str = Field("", max_length=120)
    """Shown as the heading of the viewer page.  Treated as plain text."""
    sprite_frames: int = Field(16, ge=0, le=64)
    """How many directions the sprite sheet shows the piece from.  0 = write
    no sprite sheet."""
    sprite_size: int = Field(256, ge=32, le=1024)
    """Width and height of one sprite frame in pixels."""
    sprite_tilt_deg: float = Field(20.0, ge=0.0, le=90.0)
    """How far the sprite camera looks down on the piece: 0 = level with it,
    90 = straight down from above."""

    @field_validator("basename")
    @classmethod
    def _safe(cls, value: str) -> str:
        if not is_safe_name(value):
            raise ValueError("basename may only contain letters, digits, '-' and '_'")
        return value


class ExportResult(ContractModel):
    out_dir: Path
    """The folder everything was written to (absolute)."""
    files: dict[str, Path]
    """What was written: 'glb' / 'stl' / 'ply' / 'obj' / 'mtl' / 'texture' /
    'preview' / 'viewer' / 'sprites' / 'sprites_meta' -> absolute path.  Only
    keys for files that were written are present."""
    warnings: tuple[str, ...] = ()


@runtime_checkable
class Exporter(Protocol):
    """The export module's one public interface."""

    def export(
        self,
        mesh: Mesh,
        out_dir: Union[str, os.PathLike],
        options: ExportOptions | None = None,
    ) -> ExportResult:
        """Write the model, the preview picture, the viewer page and the sprites.

        Inputs
            mesh     the model
            out_dir  folder to write into; created (with parents) if missing
            options  an ExportOptions, or None for the defaults

        Output - an ExportResult; every listed file exists and is not empty.
        With N = mesh.vertex_count and M = mesh.face_count:

            E1  GLB  ``<basename>.glb`` is a valid binary glTF 2.0 file: it
                starts with the bytes ``glTF``, version 2, the total length in
                the header equals the file size, the first chunk is JSON and
                the second BIN.  The JSON describes one mesh with one
                triangle primitive whose index accessor has 3 * M entries.
                WITHOUT a texture: POSITION (N float vec3 with correct
                ``min``/``max``), NORMAL (N) and COLOR_0 (N, stored in linear
                light as glTF requires); positions are the mesh vertices
                unchanged and in the same order.
                WITH a texture: POSITION (P float vec3 with correct
                ``min``/``max``), NORMAL (P) and TEXCOORD_0 (P), where P >= N
                because a point is repeated wherever the texture has a seam;
                there is no COLOR_0 (it would be multiplied into the texture);
                the material's ``baseColorTexture`` points at the texture,
                which is stored INSIDE the file as PNG (an image with a
                ``bufferView`` and ``mimeType`` "image/png" - never a separate
                file or a web address) and decodes to exactly
                ``mesh.texture``.  Triangle ``i`` of the file is triangle
                ``i`` of the mesh: its three positions are the mesh's and its
                three TEXCOORD_0 values are ``mesh.corner_uvs[i]`` (glTF also
                counts ``v`` from the top, so no flip).  Normals are those of
                the welded mesh, so shading is smooth across texture seams.
            E2  STL  ``<basename>.stl`` is a binary STL: exactly
                ``84 + 50 * M`` bytes, triangle count M at byte 80, Z-up as
                described above.  (STL cannot hold colour.)
            E3  PLY  ``<basename>.ply`` is a binary little-endian PLY whose
                header declares ``element vertex N`` with float x, y, z and
                uchar red, green, blue, and ``element face M``.  Z-up.
            E4  OBJ  ``<basename>.obj`` is text with exactly N lines
                ``v x y z r g b`` (colour as 0-1 decimals: the mesh's colour
                numbers divided by 255, no other conversion) and exactly M
                lines starting with ``f `` using 1-based indices.  Y-up.
                WITHOUT a texture the face lines are ``f a b c``.
                WITH a texture: face lines are ``f a/ta b/tb c/tc``; there are
                ``vt u v`` lines (OBJ counts ``v`` from the bottom, so the
                file holds ``1 - v``); a line ``mtllib <basename>.mtl`` and a
                ``usemtl`` line; and two companion files are written next to
                it - ``<basename>.mtl`` (key 'mtl'), whose ``map_Kd`` line
                names ``<basename>_texture.png``, and that PNG (key
                'texture'), which decodes to exactly ``mesh.texture``.
            E5  PREVIEW  ``preview.png`` is a PNG of exactly
                ``2 * preview_size`` by ``2 * preview_size`` pixels on a
                plain light background: front (top-left), right side
                (top-right; the camera stands on the +X side of the piece and
                looks toward -X, so it sees the side that is on the right in
                the front view), back (bottom-left), three-quarter view
                (bottom-right).  The model is visible in every quarter, drawn
                in its own colours (its texture when it has one) with simple
                shading.  Small text labels naming the views are allowed.
            E6  VIEWER  ``viewer.html`` is one self-contained web page: the
                model (and its texture) is embedded in it, it draws with the
                browser's built-in WebGL, the mouse rotates and zooms, and it
                loads NOTHING from the network (no ``http://`` or ``https://``
                address appears anywhere in the file - a title that itself
                contains one is written with its colon as a character code,
                so the reader still sees the title as typed).  ``title`` is
                shown as text; any HTML in it is displayed, never executed.
            E7  Existing files with the same names are overwritten.  Only the
                files listed in the result are created; nothing else in the
                folder is created, changed or removed.
            E8  Same mesh and options give byte-identical files.
            E9  A tiny mesh (one triangle) and a large one (hundreds of
                thousands of triangles) both work.
            E10 SPRITES  With ``sprite_frames`` F > 0, two files are written.
                ``<basename>_sprites.png`` (key 'sprites') is an RGBA PNG with
                a fully transparent background, made of square frames of side
                ``sprite_size`` laid out left to right, top to bottom, in
                ``columns = ceil(sqrt(F))`` columns and
                ``rows = ceil(F / columns)`` rows; unused cells are fully
                transparent.  Frame ``k`` (0-based) shows the piece from a
                camera that has walked ``k * 360 / F`` degrees round the
                piece's vertical axis, starting in front of it (on the +Z
                side) and setting off toward +X: frame 0 is the front view,
                and after a quarter of the way round the camera stands on the
                +X side, seeing the same side as the preview's "right side"
                view.  The camera looks down by ``sprite_tilt_deg``; every
                frame uses the same scale; and the point on the ground under
                the piece's axis (X = 0, Y = 0, Z = 0) is drawn at the same
                pixel of every frame - the ANCHOR - so a game can stand the
                piece on a board square by placing that pixel.  The piece is
                fully inside every frame and visible in every frame.
                ``<basename>_sprites.json`` (key 'sprites_meta') is a JSON
                object with exactly these keys: ``"image"`` (the PNG's file
                name), ``"frames"``, ``"columns"``, ``"rows"``,
                ``"frame_width"``, ``"frame_height"``, ``"step_deg"``
                (360 / F), ``"tilt_deg"``, ``"anchor"`` ([x, y] pixel inside a
                frame, x from its left edge, y from its top edge) and
                ``"mm_per_pixel"``.
                With F = 0 neither file is written and neither key is present.

        Errors
            ExportInputError  mesh is not a Mesh; out_dir is not a str or
                              path-like, or is empty; options is neither None
                              nor an ExportOptions.
            ExportIOError     out_dir exists but is a file, cannot be created,
                              or a file cannot be written.

        Nothing else may escape.  The mesh is never modified.
        """
        ...
