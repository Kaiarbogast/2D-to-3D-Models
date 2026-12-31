"""The sprite sheet: the piece pictured from all round, for games without 3D.

``<basename>_sprites.png`` is one RGBA picture made of square frames on a
fully transparent background; ``<basename>_sprites.json`` describes it.

THE CAMERA
    For frame ``k`` of ``F`` the camera has walked ``k * 360 / F`` degrees
    round the piece's vertical axis (the line X = 0, Z = 0), starting in front
    of the piece (on the +Z side) and setting off toward +X.  Frame 0 is the
    front view; a quarter of the way round the camera stands on the +X side,
    like the "side" view of ``preview.png``.  The camera is raised so that it
    looks down by the tilt angle.  There is no perspective.

ONE SCALE, ONE ANCHOR
    All frames are drawn at the same scale.  Because the camera only turns
    about the vertical axis through the origin, the origin (X = 0, Y = 0,
    Z = 0: the spot on the ground under the piece's axis) lands on the same
    place in every frame.  That place is the ANCHOR.  The scale and the anchor
    are chosen so that the piece, in every one of the frames, and the anchor
    itself fit inside the frame with a small empty margin all round.

    The anchor is a pixel of the frame, given as [x, y] in whole numbers:
    x counts pixels from the frame's left edge and y from its top edge, both
    starting at 0.  The origin is drawn on the CENTRE of that pixel, in every
    frame.  A game stands the piece on a board square by drawing the frame
    with that pixel on the square.

Frames are drawn by the software renderer in ``_render`` with the same
colours (texture or per-point colours), light and darkened outline as the
preview, at twice the size, and shrunk - so edges are smooth and fade into
the transparent background.
"""

from __future__ import annotations

import json
import math

import numpy as np
from PIL import Image

from ._geometry import used_points
from ._images import png_bytes
from ._render import SUPERSAMPLE, Paint, choose_resolution, draw_view, light_levels

__all__ = ["render_sprites", "sheet_layout", "sprite_meta_bytes"]

_SUB_UNITS = 256  # the renderer takes positions in 1/256 of a pixel
_MIN_MARGIN = 3  # empty pixels kept on every side of a frame, at least
_MARGIN_SHARE = 32  # ... or one part in this many of the frame, if that is more
_WORK_SAMPLES = 4  # frames looked at to estimate the drawing work


def sheet_layout(frames: int) -> tuple[int, int]:
    """(columns, rows) of the sheet: ceil(sqrt(F)) columns, ceil(F / columns) rows."""
    columns = math.isqrt(frames - 1) + 1
    rows = -(-frames // columns)
    return columns, rows


def _turn(k: int, frames: int) -> tuple[float, float]:
    """(sine, cosine) of frame k's angle; exact at the quarter turns."""
    quarter, rest = divmod(4 * k, frames)
    if rest == 0:
        return ((0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0))[quarter % 4]
    angle = 2.0 * math.pi * k / frames
    return math.sin(angle), math.cos(angle)


def _camera(k: int, frames: int, sin_tilt: float, cos_tilt: float) -> np.ndarray:
    """Camera frame of sprite k: rows are picture-right, picture-up and
    toward-the-camera, in model axes."""
    s, c = _turn(k, frames)
    return np.array(
        [
            [c, 0.0, -s],
            [-sin_tilt * s, cos_tilt, -sin_tilt * c],
            [cos_tilt * s, sin_tilt, cos_tilt * c],
        ]
    )


def _to_rgba(image: np.ndarray, covered: np.ndarray, size: int) -> np.ndarray:
    """Shrink a drawn view to size x size and give it transparency.

    ``image`` uint8 (res, res, 3), ``covered`` bool (res, res).  The result
    is uint8 (size, size, 4): opacity is the share of each pixel that the
    model covers, colour is the average over the covered part only (so no
    background colour leaks into the edges), and pixels the model does not
    touch are (0, 0, 0, 0).
    """
    res = int(image.shape[0])
    if res % size == 0:
        factor = res // size
        cells = factor * factor
        count = covered.reshape(size, factor, size, factor).sum(axis=(1, 3), dtype=np.int64)
        divisor = np.maximum(count, 1)
        out = np.zeros((size, size, 4), dtype=np.uint8)
        for channel in range(3):
            total = (image[:, :, channel] * covered).reshape(size, factor, size, factor).sum(
                axis=(1, 3), dtype=np.int64
            )
            out[:, :, channel] = (total + divisor // 2) // divisor
        out[:, :, 3] = (count * 255 + cells // 2) // cells
        return out
    # an unusual internal size (only for extreme models): let Pillow resize,
    # which also averages colour by coverage
    rgba = np.zeros((res, res, 4), dtype=np.uint8)
    for channel in range(3):
        rgba[:, :, channel] = image[:, :, channel] * covered
    rgba[:, :, 3] = covered * np.uint8(255)
    method = Image.Resampling.BOX if res > size else Image.Resampling.BILINEAR
    out = np.array(Image.fromarray(rgba).resize((size, size), method))
    out[out[:, :, 3] == 0] = 0
    return out


def render_sprites(
    vertices: np.ndarray,
    faces: np.ndarray,
    paint: Paint,
    normals: np.ndarray,
    frames: int,
    size: int,
    tilt_deg: float,
    image_name: str,
) -> tuple[bytes, dict, list[str]]:
    """Draw the sprite sheet.

    Inputs
        vertices    float32 (N, 3), millimetres, Y up, Z toward the viewer
        faces       int32 (M, 3)
        paint       the model's colours (its texture when it has one)
        normals     float32 (N, 3), unit length
        frames      how many directions, F >= 1
        size        side of one frame in pixels
        tilt_deg    how far the camera looks down, 0..90 degrees
        image_name  file name the sheet will be saved under (goes into the
                    description)

    Returns ``(png, meta, warnings)``: the RGBA sheet as PNG bytes; the
    description, a dict with the keys "image", "frames", "columns", "rows",
    "frame_width", "frame_height", "step_deg", "tilt_deg", "anchor" and
    "mm_per_pixel"; and a list of plain-language warnings (normally empty).

    ``meta["anchor"]`` is the pixel [x, y] of a frame (counted from 0 at the
    frame's left and top edges) on whose centre the origin (0, 0, 0) is drawn
    in every frame; ``meta["mm_per_pixel"]`` is the one scale of all frames.

    Vertices that no triangle uses are ignored.  A piece with no size at all
    is drawn as a dot.  The result depends only on the arguments.
    """
    warnings: list[str] = []
    columns, rows = sheet_layout(frames)
    tilt = math.radians(float(tilt_deg))
    sin_tilt, cos_tilt = (1.0, 0.0) if float(tilt_deg) == 90.0 else (math.sin(tilt), math.cos(tilt))
    cameras = [_camera(k, frames, sin_tilt, cos_tilt) for k in range(frames)]
    points = used_points(vertices, faces)

    # How much room the piece needs, over all frames, around the anchor
    # (which is at 0, 0 on the picture plane of every camera).
    left = right = bottom = top = 0.0
    for camera in cameras:
        x = points @ camera[0]
        y = points @ camera[1]
        left = min(left, float(x.min()))
        right = max(right, float(x.max()))
        bottom = min(bottom, float(y.min()))
        top = max(top, float(y.max()))
    width_mm = right - left
    height_mm = top - bottom
    extent = max(width_mm, height_mm)
    if not (math.isfinite(extent) and extent > 0.0):
        extent = 1.0  # a piece with no size, sitting on the anchor: any scale will do

    def fit(margin: int) -> tuple[float, int, int]:
        """(pixels per millimetre, anchor x, anchor y) for a given margin.

        The room the piece needs is centred in the frame, then moved by at
        most half a pixel so that the origin falls on the centre of a pixel:
        the anchor pixel.
        """
        per_mm = (size - 2 * margin) / extent
        return (
            per_mm,
            int(math.floor((size - width_mm * per_mm) * 0.5 - left * per_mm)),
            int(math.floor((size - height_mm * per_mm) * 0.5 + top * per_mm)),
        )

    margin = max(_MIN_MARGIN, -(-size // _MARGIN_SHARE))
    scale, anchor_x, anchor_y = fit(margin)

    full = size * SUPERSAMPLE
    step = max(1, frames // _WORK_SAMPLES)
    sample = cameras[::step][:_WORK_SAMPLES]
    res, stride = choose_resolution(points, faces, sample, full, scale * SUPERSAMPLE, frames)
    thickness = max(1, int(math.ceil(1.5 * res / size)))
    # The margin must take: the half pixel the anchor may have moved things,
    # the lines of an edge-on view (they are a little wider than the piece)
    # and one clear pixel at the frame's edge.  At the usual internal size
    # that is 3 pixels; only a coarsely drawn (extreme) model needs more.
    needed = int(math.ceil(1.5 + (2 + thickness // 2) * size / res))
    if needed > margin:
        margin = needed
        scale, anchor_x, anchor_y = fit(margin)
    origin_x = anchor_x + 0.5  # where the origin lands, in pixels from the frame's left edge
    origin_y = anchor_y + 0.5  # ... and from its top edge
    drawn_faces = faces if stride == 1 else np.ascontiguousarray(faces[::stride])
    drawn_paint = paint.every(stride)
    if stride > 1:
        warnings.append(
            f"{image_name} shows only part of the model, coarsely: the model is made of a very large "
            "number of big overlapping triangles, more than can be drawn in reasonable time"
        )
    elif res < size:
        warnings.append(
            f"{image_name} was drawn at reduced sharpness: the model is made of a very large number "
            "of big overlapping triangles"
        )

    normal_values = normals.astype(np.float64)
    to_units = (res / size) * _SUB_UNITS

    sheet = np.zeros((rows * size, columns * size, 4), dtype=np.uint8)
    for k, camera in enumerate(cameras):
        x = points @ camera[0]
        y = points @ camera[1]
        z = points @ camera[2]
        sx = np.rint((origin_x + x * scale) * to_units).astype(np.int64)
        sy = np.rint((origin_y - y * scale) * to_units).astype(np.int64)
        near = float(z.max())
        far = float(z.min())
        if near > far:
            depth = (near - z) / (near - far)
            np.clip(depth, 0.0, 1.0, out=depth)
        else:
            depth = np.full(z.shape, 0.5)
        lit_front, lit_back = light_levels(normal_values, camera)
        image, covered = draw_view(
            sx, sy, depth, drawn_faces, drawn_paint, lit_front, lit_back, res, thickness, (0, 0, 0)
        )
        row, column = divmod(k, columns)
        sheet[row * size:(row + 1) * size, column * size:(column + 1) * size] = _to_rgba(image, covered, size)

    meta = {
        "image": image_name,
        "frames": frames,
        "columns": columns,
        "rows": rows,
        "frame_width": size,
        "frame_height": size,
        "step_deg": 360.0 / frames,
        "tilt_deg": float(tilt_deg),
        "anchor": [anchor_x, anchor_y],
        "mm_per_pixel": extent / (size - 2 * margin),
    }
    return png_bytes(sheet), meta, warnings


def sprite_meta_bytes(meta: dict) -> bytes:
    """The sprite description as the text of a small JSON file (ASCII)."""
    return (json.dumps(meta, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")
