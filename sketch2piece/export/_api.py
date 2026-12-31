"""The export module's boundary: checks the inputs, then writes the files."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Iterable, Union

import numpy as np
from pydantic import ValidationError

from contracts.export import (
    MTL_KEY,
    PREVIEW_KEY,
    SPRITES_KEY,
    SPRITES_META_KEY,
    TEXTURE_KEY,
    VIEWER_KEY,
    ExportError,
    ExportFormat,
    ExportInputError,
    ExportIOError,
    ExportOptions,
    ExportResult,
)
from contracts.mesh import MAX_FACES, MAX_TEXTURE, MAX_VERTICES, MIN_TEXTURE, Mesh

from ._files import prepare_folder, write_file
from ._geometry import split_at_seams, vertex_normals
from ._glb import glb_chunks
from ._images import png_bytes
from ._obj import mtl_chunks, obj_chunks
from ._ply import ply_chunks
from ._preview import render_preview
from ._render import Paint
from ._sprites import render_sprites, sprite_meta_bytes
from ._stl import stl_chunks
from ._viewer import viewer_chunks

__all__ = ["export"]

_FORMAT_ORDER = (ExportFormat.GLB, ExportFormat.STL, ExportFormat.PLY, ExportFormat.OBJ)
_PREVIEW_NAME = "preview.png"
_VIEWER_NAME = "viewer.html"


def _kind(value: object) -> str:
    return type(value).__name__


def _checked_mesh(
    mesh: object,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return (vertices, faces, colors, texture, corner_uvs) of a Mesh after
    re-checking them; the last two are None for a mesh without a texture.

    A Mesh is checked when it is built, but this boundary does not rely on
    that: a mesh made in a way that skipped the checks is rejected here.
    """
    if not isinstance(mesh, Mesh):
        raise ExportInputError(f"mesh must be a Mesh (see contracts/mesh.py), got {_kind(mesh)}")
    try:
        vertices = mesh.vertices
        faces = mesh.faces
        colors = mesh.colors
        texture = mesh.texture
        uvs = mesh.corner_uvs
        problem = None
        if not all(isinstance(a, np.ndarray) for a in (vertices, faces, colors)):
            problem = "its vertices, faces and colors must be arrays"
        elif vertices.dtype != np.float32 or vertices.ndim != 2 or vertices.shape[1] != 3:
            problem = "vertices must be float32 with shape (N, 3)"
        elif faces.dtype != np.int32 or faces.ndim != 2 or faces.shape[1] != 3:
            problem = "faces must be int32 with shape (M, 3)"
        elif colors.dtype != np.uint8 or colors.ndim != 2 or colors.shape[1] != 3:
            problem = "colors must be uint8 with shape (N, 3)"
        elif not 3 <= vertices.shape[0] <= MAX_VERTICES:
            problem = f"it must have between 3 and {MAX_VERTICES} vertices"
        elif not 1 <= faces.shape[0] <= MAX_FACES:
            problem = f"it must have between 1 and {MAX_FACES} triangles"
        elif colors.shape[0] != vertices.shape[0]:
            problem = "it must have exactly one colour per vertex"
        elif not bool(np.isfinite(vertices).all()):
            problem = "a vertex position is not a finite number"
        elif int(faces.min()) < 0 or int(faces.max()) >= vertices.shape[0]:
            problem = "a triangle refers to a vertex that does not exist"
        elif bool(
            ((faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])).any()
        ):
            problem = "a triangle uses the same vertex twice"
        elif (texture is None) != (uvs is None):
            problem = "texture and corner_uvs must be given together (both or neither)"
        elif texture is not None:
            if not isinstance(texture, np.ndarray) or not isinstance(uvs, np.ndarray):
                problem = "its texture and corner_uvs must be arrays"
            elif texture.dtype != np.uint8 or texture.ndim != 3 or texture.shape[2] != 3:
                problem = "texture must be uint8 with shape (H, W, 3)"
            elif not (
                MIN_TEXTURE <= texture.shape[0] <= MAX_TEXTURE and MIN_TEXTURE <= texture.shape[1] <= MAX_TEXTURE
            ):
                problem = f"the texture's width and height must be between {MIN_TEXTURE} and {MAX_TEXTURE} pixels"
            elif uvs.dtype != np.float32 or uvs.ndim != 3 or uvs.shape[1] != 3 or uvs.shape[2] != 2:
                problem = "corner_uvs must be float32 with shape (M, 3, 2)"
            elif uvs.shape[0] != faces.shape[0]:
                problem = "corner_uvs must have one row per triangle"
            elif not bool(np.isfinite(uvs).all()) or float(uvs.min()) < 0.0 or float(uvs.max()) > 1.0:
                problem = "a texture coordinate is not a number between 0 and 1"
        if problem is None and texture is not None:
            texture = np.ascontiguousarray(texture)
            uvs = np.ascontiguousarray(uvs)
            if bool(np.signbit(uvs).any()):
                uvs = uvs + np.float32(0.0)  # a "minus zero" becomes plain zero
    except ExportError:
        raise
    except Exception as exc:  # a broken stand-in for a mesh
        raise ExportInputError(f"mesh cannot be read: {exc}") from exc
    if problem is not None:
        raise ExportInputError(f"mesh is damaged: {problem}")
    return (
        np.ascontiguousarray(vertices),
        np.ascontiguousarray(faces),
        np.ascontiguousarray(colors),
        texture,
        uvs,
    )


def _checked_folder(out_dir: object) -> str:
    """Return ``out_dir`` as a non-empty text path, or raise ExportInputError."""
    if isinstance(out_dir, str):
        text = out_dir
    elif isinstance(out_dir, os.PathLike):
        try:
            raw = os.fspath(out_dir)
            text = os.fsdecode(raw) if isinstance(raw, bytes) else raw
        except Exception as exc:
            raise ExportInputError(f"out_dir cannot be read as a folder path: {exc}") from exc
        if not isinstance(text, str):
            raise ExportInputError("out_dir cannot be read as a folder path")
    else:
        raise ExportInputError(f"out_dir must be a folder path (text or a path object), got {_kind(out_dir)}")
    if not text.strip():
        raise ExportInputError("out_dir is empty: give the folder to write into")
    if "\x00" in text:
        raise ExportInputError("out_dir contains a character that cannot be part of a folder name")
    return text


def _checked_options(options: object) -> ExportOptions:
    """Return valid options (the defaults for None), or raise ExportInputError.

    The values of an ExportOptions are validated again, so options built in
    a way that skipped validation cannot smuggle in an unsafe file name or an
    impossible picture size.
    """
    if options is None:
        return ExportOptions()
    if not isinstance(options, ExportOptions):
        raise ExportInputError(f"options must be an ExportOptions or None, got {_kind(options)}")
    try:
        return ExportOptions(
            formats=options.formats,
            basename=options.basename,
            preview=options.preview,
            preview_size=options.preview_size,
            viewer=options.viewer,
            title=options.title,
            sprite_frames=options.sprite_frames,
            sprite_size=options.sprite_size,
            sprite_tilt_deg=options.sprite_tilt_deg,
        )
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error.get('loc', ())) or 'options'}: {error.get('msg', 'not valid')}"
            for error in exc.errors()
        )
        raise ExportInputError(f"options are not valid: {details}") from exc
    except Exception as exc:
        raise ExportInputError(f"options are not valid: {exc}") from exc


def _write(folder: str, name: str, make: Callable[[], Iterable[bytes]]) -> Path:
    """Build one file's content and write it; any failure -> ExportIOError."""
    try:
        return Path(write_file(folder, name, make()))
    except ExportError:
        raise
    except OSError as exc:
        raise ExportIOError(
            f"could not write '{name}' in '{folder}': {exc.strerror or exc} "
            "(is the file open in another program, or the disk full or read-only?)"
        ) from exc
    except Exception as exc:  # includes running out of memory on a huge model
        raise ExportIOError(f"could not write '{name}' in '{folder}': {_kind(exc)}: {exc}") from exc


class _Pieces:
    """Things several of the files need, each worked out once, when first asked for."""

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        colors: np.ndarray,
        normals: np.ndarray | None,
        texture: np.ndarray | None,
        uvs: np.ndarray | None,
    ) -> None:
        self.vertices = vertices
        self.faces = faces
        self.colors = colors
        self.normals = normals
        self.texture = texture
        self.uvs = uvs
        self._png: bytes | None = None
        self._split: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._paint: Paint | None = None

    def texture_png(self) -> bytes:
        """The texture as a PNG file (the same bytes wherever it is stored)."""
        if self._png is None:
            self._png = png_bytes(self.texture)
        return self._png

    def split(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(points, normals, texture spots, triangles) with the points
        repeated where the texture has a seam; the normals are those of the
        welded mesh, so the surface still looks smooth across a seam."""
        if self._split is None:
            source, spots, corners = split_at_seams(self.faces, self.uvs, int(self.vertices.shape[0]))
            self._split = (self.vertices[source], self.normals[source], spots, corners)
        return self._split

    def paint(self) -> Paint:
        """What the picture renderer paints the surface with."""
        if self._paint is None:
            self._paint = Paint(self.colors, self.texture, self.uvs)
        return self._paint


def export(
    mesh: Mesh,
    out_dir: Union[str, os.PathLike],
    options: ExportOptions | None = None,
) -> ExportResult:
    """Write the model files, the four-view picture, the 3D viewer page and
    the sprite sheet.

    Inputs
        mesh     a ``contracts.mesh.Mesh`` (millimetres, Y up, Z toward the
                 viewer), with or without a texture.  It is only read, never
                 changed.
        out_dir  the folder to write into, as text or a path object.  It is
                 created, with any missing parent folders, if it is not there.
        options  a ``contracts.export.ExportOptions``, or None for the
                 defaults (all four model formats, ``piece.*``, a preview
                 with 512-pixel views, the viewer, no title, 16 sprite frames
                 of 256 pixels seen from 20 degrees above).

    Output
        An ``ExportResult``: the folder (absolute) and ``files``, a dict from
        'glb' / 'stl' / 'ply' / 'obj' / 'mtl' / 'texture' / 'preview' /
        'viewer' / 'sprites' / 'sprites_meta' to the absolute path of each
        file that was written, in that order.  Every listed file exists and
        is not empty.  With N vertices and M triangles:

        <basename>.glb  binary glTF 2.0, Y-up, with 3 * M indices.
                        Without a texture: the N positions unchanged, unit
                        normals and colours in linear light (COLOR_0).
                        With a texture: positions, normals and TEXCOORD_0
                        for P >= N points - the N mesh vertices in their
                        order, followed by repeats of the vertices that use
                        more than one texture spot (a seam); triangle i of
                        the file is triangle i of the mesh; the normals are
                        those of the welded mesh; the texture is packed
                        inside the file as PNG; no COLOR_0.
        <basename>.stl  binary STL of exactly 84 + 50 * M bytes, turned Z-up:
                        file (x, y, z) = mesh (x, -z, y).  No colour.
        <basename>.ply  binary little-endian PLY, Z-up like the STL, with
                        float x, y, z and uchar red, green, blue per vertex
                        (always the per-vertex colours).
        <basename>.obj  text: N lines "v x y z r g b" (colour 0-1) and M
                        lines "f ..." counted from 1.  Y-up.  Without a
                        texture the face lines are "f a b c".  With one they
                        are "f a/ta b/tb c/tc", there are "vt u v" lines
                        holding u and 1 - v, a "mtllib <basename>.mtl" line
                        and a "usemtl" line, and two more files are written:
        <basename>.mtl          (key 'mtl') the material, whose "map_Kd"
                                line names the texture picture, and
        <basename>_texture.png  (key 'texture') the texture itself, pixel
                                for pixel.
        preview.png     2 * preview_size pixels square on a plain light
                        background: front (top-left), right side (top-right),
                        back (bottom-left), three-quarter view (bottom-right),
                        in the model's texture or, without one, its colours.
        viewer.html     one self-contained page that shows the model (with
                        its texture) using the browser's WebGL; drag to
                        rotate, scroll to zoom.  It loads nothing from the
                        network.  ``title`` is shown as plain text.
        <basename>_sprites.png   (key 'sprites'; only if sprite_frames > 0)
                        an RGBA picture with a transparent background:
                        sprite_frames square frames of sprite_size pixels in
                        ceil(sqrt(frames)) columns, left to right, top to
                        bottom.  Frame k shows the piece from a camera that
                        has walked k * 360 / frames degrees round the
                        vertical axis through the origin, from the front
                        toward +X, looking down by sprite_tilt_deg.  All
                        frames share one scale, the piece fits inside every
                        frame, and the origin (0, 0, 0) is drawn on the same
                        pixel of every frame - the anchor.
        <basename>_sprites.json  (key 'sprites_meta') describes the sheet:
                        "image", "frames", "columns", "rows", "frame_width",
                        "frame_height", "step_deg", "tilt_deg", "anchor"
                        (the pixel [x, y] of a frame, counted from 0 at its
                        left and top edges, on whose centre the origin is
                        drawn) and "mm_per_pixel".

        Model formats are written in the fixed order glb, stl, ply, obj;
        repeats in ``options.formats`` are ignored.  The .mtl and texture
        files are written only together with the .obj of a textured mesh.
        Files with the same names are replaced, nothing else in the folder
        is touched, and the same mesh and options always give byte-identical
        files.  ``warnings`` is normally empty; it carries a plain-language
        note if a picture had to be drawn at reduced detail for an extreme
        model.

        With no formats, no preview, no viewer and no sprites the folder is
        still created and ``files`` is empty.

    Errors
        ExportInputError  ``mesh`` is not a Mesh (None, a dict, arrays, ...)
                          or is a Mesh whose data breaks the Mesh rules;
                          ``out_dir`` is not text or a path object (None, a
                          number, bytes), is empty or blank, or contains a
                          NUL character; ``options`` is neither None nor an
                          ExportOptions, or holds values that are not valid.
                          Nothing is created on disk in these cases.
        ExportIOError     ``out_dir`` exists but is a file, cannot be
                          created, or a file cannot be written (folder
                          read-only, disk full, file locked by another
                          program, not enough memory for a huge model).
                          Files finished before the failure stay; a file is
                          never left half-written under its final name.

        Nothing else is raised, whatever is passed in.
    """
    vertices, faces, colors, texture, uvs = _checked_mesh(mesh)
    folder_text = _checked_folder(out_dir)
    opts = _checked_options(options)

    try:
        folder = prepare_folder(folder_text)
    except OSError as exc:
        raise ExportIOError(
            f"the output folder '{folder_text}' could not be used: {exc.strerror or exc}"
        ) from exc
    except Exception as exc:  # e.g. a path the operating system cannot even parse
        raise ExportIOError(f"the output folder '{folder_text}' could not be used: {exc}") from exc

    wanted = set(opts.formats)
    textured = texture is not None
    needs_normals = ExportFormat.GLB in wanted or opts.preview or opts.viewer or opts.sprite_frames > 0
    try:
        normals = vertex_normals(vertices, faces) if needs_normals else None
    except Exception as exc:
        raise ExportIOError(f"the model could not be prepared for writing: {_kind(exc)}: {exc}") from exc

    pieces = _Pieces(vertices, faces, colors, normals, texture, uvs)
    point_count = int(vertices.shape[0])
    files: dict[str, Path] = {}
    warnings: list[str] = []
    base = opts.basename

    def _glb() -> list[bytes]:
        if not textured:
            return glb_chunks(vertices, normals, faces, base, colors=colors)
        points, point_normals, spots, corners = pieces.split()
        return glb_chunks(
            points, point_normals, corners, base, texcoords=spots, texture_png=pieces.texture_png()
        )

    def _viewer() -> list[bytes]:
        if not textured:
            return viewer_chunks(vertices, faces, normals, opts.title, point_count, colors=colors)
        points, point_normals, spots, corners = pieces.split()
        return viewer_chunks(
            points, corners, point_normals, opts.title, point_count,
            texcoords=spots, texture_png=pieces.texture_png(),
        )

    for fmt in _FORMAT_ORDER:
        if fmt not in wanted:
            continue
        name = f"{base}.{fmt.value}"
        if fmt is ExportFormat.GLB:
            files[fmt.value] = _write(folder, name, _glb)
        elif fmt is ExportFormat.STL:
            files[fmt.value] = _write(folder, name, lambda: stl_chunks(vertices, faces))
        elif fmt is ExportFormat.PLY:
            files[fmt.value] = _write(folder, name, lambda: ply_chunks(vertices, faces, colors))
        elif not textured:
            files[fmt.value] = _write(folder, name, lambda: obj_chunks(vertices, faces, colors))
        else:
            material_name = f"{base}.mtl"
            texture_name = f"{base}_texture.png"
            files[fmt.value] = _write(
                folder, name, lambda: obj_chunks(vertices, faces, colors, uvs, material_name)
            )
            files[MTL_KEY] = _write(folder, material_name, lambda: mtl_chunks(texture_name))
            files[TEXTURE_KEY] = _write(folder, texture_name, lambda: [pieces.texture_png()])

    if opts.preview:

        def _preview() -> list[bytes]:
            png, notes = render_preview(vertices, faces, pieces.paint(), normals, opts.preview_size)
            warnings.extend(notes)
            return [png]

        files[PREVIEW_KEY] = _write(folder, _PREVIEW_NAME, _preview)

    if opts.viewer:
        files[VIEWER_KEY] = _write(folder, _VIEWER_NAME, _viewer)

    if opts.sprite_frames > 0:
        sheet_name = f"{base}_sprites.png"
        described: dict = {}

        def _sprites() -> list[bytes]:
            png, meta, notes = render_sprites(
                vertices, faces, pieces.paint(), normals,
                opts.sprite_frames, opts.sprite_size, opts.sprite_tilt_deg, sheet_name,
            )
            warnings.extend(notes)
            described.update(meta)
            return [png]

        files[SPRITES_KEY] = _write(folder, sheet_name, _sprites)
        files[SPRITES_META_KEY] = _write(folder, f"{base}_sprites.json", lambda: [sprite_meta_bytes(described)])

    try:
        return ExportResult(out_dir=Path(folder), files=files, warnings=tuple(warnings))
    except Exception as exc:
        raise ExportIOError(f"the list of written files could not be put together: {exc}") from exc
