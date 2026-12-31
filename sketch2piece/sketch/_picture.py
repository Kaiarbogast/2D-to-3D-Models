"""The player's own picture, lined up with the working raster (private).

Nothing here judges or changes colours: pixels are only moved from the
original picture to their place next to the region map (rule G12).  When the
original is larger than what is kept, neighbouring pixels are averaged; when
it is smaller, pixels are repeated.  See-through pixels let the paper colour
(or whatever lies below, in a stack of drawings) show.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

__all__ = ["shift_scale", "points", "sample", "cut_out", "coverage", "over_paper"]

_BOX = Image.Resampling.BOX


def shift_scale(x_step: float, x_start: float, y_step: float, y_start: float) -> np.ndarray:
    """The 3 x 3 matrix of  x' = x_start + x * x_step,  y' = y_start + y * y_step."""
    return np.array([[x_step, 0.0, x_start], [0.0, y_step, y_start], [0.0, 0.0, 1.0]], dtype=np.float64)


def points(matrix: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Send positions (xs, ys) through a 3 x 3 matrix."""
    return (
        matrix[0, 0] * xs + matrix[0, 1] * ys + matrix[0, 2],
        matrix[1, 0] * xs + matrix[1, 1] * ys + matrix[1, 2],
    )


def sample(
    source: np.ndarray, matrix: np.ndarray, window: tuple[int, int, int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Read ``source`` at the pixel centres of a window of another grid.

    Inputs
        source  (H, W) or (H, W, channels) array
        matrix  3 x 3: takes a position on the other grid to a position on
                ``source`` (both measured in pixels, pixel (i, j) covering
                x from j to j + 1 and y from i to i + 1)
        window  (col_min, row_min, col_end, row_end) on the other grid, the
                ends exclusive

    Output
        (values, valid): for every pixel of the window the source pixel its
        centre falls on (no blending), and a yes/no map saying whether the
        centre fell on the source at all (where it did not, the value is
        that of the nearest source pixel and should be ignored).
    """
    c0, r0, c1, r1 = window
    high, wide = source.shape[0], source.shape[1]
    xs = np.arange(c0, c1, dtype=np.float64) + 0.5
    ys = np.arange(r0, r1, dtype=np.float64) + 0.5
    if matrix[0, 1] == 0.0 and matrix[1, 0] == 0.0:
        col = np.floor(matrix[0, 0] * xs + matrix[0, 2]).astype(np.int64)
        row = np.floor(matrix[1, 1] * ys + matrix[1, 2]).astype(np.int64)
        ok = ((row >= 0) & (row < high))[:, None] & ((col >= 0) & (col < wide))[None, :]
        values = source[np.clip(row, 0, high - 1)][:, np.clip(col, 0, wide - 1)]
        return values, ok
    # turned: a band of rows at a time, so that a large window does not need
    # several position tables of its full size at once
    rows, cols = r1 - r0, c1 - c0
    values = np.empty((rows, cols) + source.shape[2:], dtype=source.dtype)
    ok = np.empty((rows, cols), dtype=bool)
    for first in range(0, rows, 256):
        part = slice(first, min(rows, first + 256))
        px, py = points(matrix, xs[None, :], ys[part, None])
        col = np.floor(px).astype(np.int64)
        row = np.floor(py).astype(np.int64)
        ok[part] = (row >= 0) & (row < high) & (col >= 0) & (col < wide)
        np.clip(row, 0, high - 1, out=row)
        np.clip(col, 0, wide - 1, out=col)
        values[part] = source[row, col]
    return values, ok


def cut_out(
    image: Image.Image,
    rect: tuple[float, float, float, float],
    size: tuple[int, int],
    mirror: bool = False,
) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """Resize a rectangle of a picture to a given number of pixels.

    Inputs
        image   RGB or RGBA picture
        rect    (left, top, right, bottom) in picture pixels, fractions
                allowed; it may reach beyond the picture
        size    (width, height) the rectangle is to become
        mirror  True: ``rect`` is read right-to-left (the result is the
                mirror image of that part of the picture)

    Output
        None when the rectangle misses the picture altogether.  Otherwise
        (window, pixels): ``window`` = (col_min, row_min, col_end, row_end)
        is the part of the result the picture reaches, and ``pixels`` holds
        just that part - (h, w, 3) uint8 for an RGB picture, (h, w, 4) for
        an RGBA one, colours there already multiplied by opacity.

    Each result pixel is the plain average of the picture pixels it covers
    (or, where the picture is being enlarged, a copy of the one it falls
    on).  Nothing else is done to the colours.
    """
    left, top, right, bottom = (float(v) for v in rect)
    wide, high = int(size[0]), int(size[1])
    if not (right > left and bottom > top) or wide <= 0 or high <= 0:
        return None
    kx = wide / (right - left)  # result pixels per picture pixel
    ky = high / (bottom - top)
    width, height = image.size
    c0 = max(0, int(math.floor((0.0 - left) * kx + 1e-9)))
    c1 = min(wide, int(math.ceil((width - left) * kx - 1e-9)))
    r0 = max(0, int(math.floor((0.0 - top) * ky + 1e-9)))
    r1 = min(high, int(math.ceil((height - top) * ky - 1e-9)))
    if c1 <= c0 or r1 <= r0:
        return None
    # the part of the picture those result pixels show
    x0, x1 = left + c0 / kx, left + c1 / kx
    y0, y1 = top + r0 / ky, top + r1 / ky
    bx0, by0 = int(math.floor(x0)), int(math.floor(y0))
    bx1, by1 = int(math.ceil(x1)), int(math.ceil(y1))
    ix0, iy0, ix1, iy1 = max(0, bx0), max(0, by0), min(width, bx1), min(height, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return None
    part = image if (ix0, iy0, ix1, iy1) == (0, 0, width, height) else image.crop((ix0, iy0, ix1, iy1))
    if part.mode == "RGBA":
        part = part.convert("RGBa")  # colours weighted by opacity, so see-through pixels add nothing
    if (ix0, iy0, ix1, iy1) != (bx0, by0, bx1, by1):
        # the result pixels on the rim reach a little beyond the picture:
        # give them see-through (or, for a picture without it, edge) pixels
        if part.mode == "RGBa":
            framed = Image.new("RGBa", (bx1 - bx0, by1 - by0), (0, 0, 0, 0))
            framed.paste(part, (ix0 - bx0, iy0 - by0))
        else:
            data = np.asarray(part)
            pad = ((iy0 - by0, by1 - iy1), (ix0 - bx0, bx1 - ix1), (0, 0))
            framed = Image.fromarray(np.pad(data, pad, mode="edge"))
        part = framed
    box = (
        max(0.0, x0 - bx0),
        max(0.0, y0 - by0),
        min(float(part.size[0]), x1 - bx0),
        min(float(part.size[1]), y1 - by0),
    )
    pixels = np.asarray(part.resize((c1 - c0, r1 - r0), _BOX, box=box))
    if mirror:
        pixels = pixels[:, ::-1]
        c0, c1 = wide - c1, wide - c0
    return (c0, r0, c1, r1), np.ascontiguousarray(pixels)


def coverage(mask: np.ndarray, rect: tuple[float, float, float, float], size: tuple[int, int]) -> np.ndarray:
    """How much of every pixel of a grid a yes/no map covers.

    Inputs
        mask  (H, W) bool
        rect  (left, top, right, bottom) in pixels of ``mask``, fractions
              allowed: the rectangle the grid is laid over; it may reach
              beyond the map (nothing is covered there)
        size  (width, height) of the grid

    Output
        (height, width) uint8: 0 = no part of the pixel is covered, 255 =
        all of it (the plain average over the pixel, rounded).  All 0 when
        the rectangle misses the map or is empty.
    """
    wide, high = int(size[0]), int(size[1])
    out = np.zeros((max(0, high), max(0, wide)), dtype=np.uint8)
    if out.size == 0 or mask.size == 0:
        return out
    data = np.zeros(mask.shape + (4,), dtype=np.uint8)
    data[:, :, 3] = np.where(mask, 255, 0)
    found = cut_out(Image.fromarray(data, "RGBA"), rect, (wide, high))
    if found is not None:
        (c0, r0, c1, r1), pixels = found
        out[r0:r1, c0:c1] = pixels[:, :, 3]
    return out


def over_paper(pixels: np.ndarray, paper: tuple[int, int, int]) -> np.ndarray:
    """Turn the pixels ``cut_out`` returns into plain RGB by letting the
    paper colour show through wherever they are see-through."""
    if pixels.shape[2] == 3:
        return pixels
    rest = 255 - pixels[:, :, 3:4].astype(np.uint16)
    base = np.asarray(paper, dtype=np.uint16)[None, None, :]
    return (pixels[:, :, :3].astype(np.uint16) + (rest * base + 127) // 255).astype(np.uint8)
