"""Contract for the ``export`` module: getting the model out of memory.

WHAT THE MODULE DOES (plain language)
    It writes the finished 3D model to disk in the common file types, draws a
    four-view preview picture, and writes a single web page that shows the
    model in 3D.  All of it is our own code: no Blender, no internet, no other
    program is needed to see a result.

        piece.glb     the model with colours - opens in Blender, the Windows
                      3D Viewer, PowerPoint, most game engines and web viewers
        piece.stl     shape only, no colour - the format 3D-printer software
                      wants
        piece.ply     the model with colours - Blender, MeshLab
        piece.obj     the model with colours - almost everything
        preview.png   front / side / back / three-quarter pictures
        viewer.html   double-click to spin the model in a web browser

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
]

PREVIEW_KEY = "preview"
VIEWER_KEY = "viewer"
"""Keys used in ``ExportResult.files`` for the picture and the web page.
Model files use the format's value ('glb', 'stl', 'ply', 'obj')."""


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
    preview_size: int = Field(384, ge=64, le=2048)
    """Side of each of the four views in pixels; the picture is twice that
    wide and twice that high."""
    viewer: bool = True
    """Write ``viewer.html``."""
    title: str = Field("", max_length=120)
    """Shown as the heading of the viewer page.  Treated as plain text."""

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
    """What was written: 'glb' / 'stl' / 'ply' / 'obj' / 'preview' / 'viewer'
    -> absolute path.  Only keys that were asked for are present."""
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
        """Write the model, the preview picture and the viewer page.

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
                triangle primitive that has POSITION (N float vec3, with
                correct ``min``/``max``), NORMAL (N), COLOR_0 (N) and an
                index accessor with 3 * M entries.  Positions are the mesh
                vertices unchanged (Y-up).  Colours are stored in linear
                light, as glTF requires, so viewers show the sketch colours.
            E2  STL  ``<basename>.stl`` is a binary STL: exactly
                ``84 + 50 * M`` bytes, triangle count M at byte 80, Z-up as
                described above.  (STL cannot hold colour.)
            E3  PLY  ``<basename>.ply`` is a binary little-endian PLY whose
                header declares ``element vertex N`` with float x, y, z and
                uchar red, green, blue, and ``element face M``.  Z-up.
            E4  OBJ  ``<basename>.obj`` is text with exactly N lines
                ``v x y z r g b`` (colour as 0-1 decimals) and exactly M lines
                starting with ``f `` using 1-based indices.  Y-up.
            E5  PREVIEW  ``preview.png`` is a PNG of exactly
                ``2 * preview_size`` by ``2 * preview_size`` pixels on a
                plain light background: front (top-left), right side
                (top-right), back (bottom-left), three-quarter view
                (bottom-right).  The model is visible in every quarter, drawn
                in its own colours with simple shading.
            E6  VIEWER  ``viewer.html`` is one self-contained web page: the
                model is embedded in it, it draws with the browser's built-in
                WebGL, the mouse rotates and zooms, and it loads NOTHING from
                the network (no ``http://`` or ``https://`` address appears
                anywhere in the file).  ``title`` is shown as text; any HTML
                in it is displayed, never executed.
            E7  Existing files with the same names are overwritten; nothing
                else in the folder is touched.
            E8  Same mesh and options give byte-identical files.
            E9  A tiny mesh (one triangle) and a large one (hundreds of
                thousands of triangles) both work.

        Errors
            ExportInputError  mesh is not a Mesh; out_dir is not a str or
                              path-like, or is empty; options is neither None
                              nor an ExportOptions.
            ExportIOError     out_dir exists but is a file, cannot be created,
                              or a file cannot be written.

        Nothing else may escape.  The mesh is never modified.
        """
        ...
