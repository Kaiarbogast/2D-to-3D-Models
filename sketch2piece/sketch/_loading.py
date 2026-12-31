"""Turning whatever the caller handed in into a checked picture (private).

Every way a source can be wrong ends in ``SketchInputError`` here; nothing
is ever written to disk and the caller's object is never changed.
"""

from __future__ import annotations

import io
import os
import stat
import warnings
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

from contracts.sketch import SketchInputError

__all__ = [
    "MAX_FILE_BYTES",
    "MAX_PIXELS",
    "ALPHA_CUT",
    "View",
    "load_picture",
    "make_view",
    "scan_ink",
]

MAX_FILE_BYTES = 50_000_000
"""Largest encoded picture accepted (50 MB)."""

MAX_PIXELS = 64_000_000
"""Largest picture accepted, in pixels (64 megapixels)."""

ALPHA_CUT = 128
"""Pixels less opaque than this count as see-through."""

_FORMATS = ("PNG", "JPEG", "BMP", "GIF", "WEBP")
_BOX = Image.Resampling.BOX


def _short(value: object) -> str:
    text = repr(value)
    return text if len(text) <= 120 else text[:117] + "..."


def _check_size(width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise SketchInputError(f"the picture has a side of zero pixels ({width} x {height})")
    if width * height > MAX_PIXELS:
        raise SketchInputError(
            f"the picture is too large ({width} x {height} pixels); "
            f"the limit is {MAX_PIXELS // 1_000_000} megapixels"
        )


def _from_array(array: np.ndarray) -> Image.Image:
    if array.dtype != np.uint8:
        raise SketchInputError(
            f"a picture array must hold whole numbers 0-255 (dtype uint8), got dtype {array.dtype}"
        )
    if not (array.ndim == 2 or (array.ndim == 3 and array.shape[2] in (3, 4))):
        raise SketchInputError(
            "a picture array must be shaped (height, width), (height, width, 3) or "
            f"(height, width, 4); got {tuple(array.shape)}"
        )
    _check_size(int(array.shape[1]), int(array.shape[0]))
    plain = np.ascontiguousarray(np.asarray(array))
    return _normalise(Image.fromarray(plain))


def _read_file(source: object) -> tuple[bytes, str]:
    """Read a picture file.  Returns (its bytes, its name for messages)."""
    try:
        raw = os.fspath(source)  # type: ignore[arg-type]
        if isinstance(raw, bytes):
            raw = os.fsdecode(raw)
    except Exception:
        raise SketchInputError(f"cannot understand {_short(source)} as a file name") from None
    if not isinstance(raw, str) or raw == "":
        raise SketchInputError("the picture file name is empty")
    try:
        info = os.stat(raw)
    except (OSError, ValueError):
        raise SketchInputError(f"there is no picture file at {_short(raw)}") from None
    if stat.S_ISDIR(info.st_mode):
        raise SketchInputError(f"{_short(raw)} is a folder, not a picture file")
    if not stat.S_ISREG(info.st_mode):
        raise SketchInputError(f"{_short(raw)} is not an ordinary file")
    if info.st_size > MAX_FILE_BYTES:
        raise SketchInputError(
            f"{_short(raw)} is too big ({info.st_size} bytes); the limit is 50 MB"
        )
    try:
        with open(raw, "rb") as handle:
            data = handle.read(MAX_FILE_BYTES + 1)
    except (OSError, ValueError):
        raise SketchInputError(f"the file {_short(raw)} could not be read") from None
    return data, f"the file {_short(raw)}"


def _decode(data: bytes, what: str) -> Image.Image:
    if len(data) == 0:
        raise SketchInputError(f"{what} is empty")
    if len(data) > MAX_FILE_BYTES:
        raise SketchInputError(f"{what} is too big ({len(data)} bytes); the limit is 50 MB")
    try:
        image = Image.open(io.BytesIO(data), formats=_FORMATS)
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise SketchInputError(
            f"{what} is too large; the limit is {MAX_PIXELS // 1_000_000} megapixels"
        ) from None
    except Exception:
        raise SketchInputError(
            f"{what} is not a readable picture (PNG, JPEG, BMP, GIF and WebP are accepted)"
        ) from None
    try:
        width, height = image.size
    except Exception:
        raise SketchInputError(f"{what} is not a readable picture") from None
    _check_size(int(width), int(height))
    try:
        image.seek(0)
        image.load()
    except Exception:
        raise SketchInputError(f"{what} is damaged or cut short and could not be read") from None
    try:
        upright = ImageOps.exif_transpose(image)
        if upright is not None:
            upright.load()
            image = upright
    except Exception:
        pass  # a broken orientation note is not worth refusing the picture for
    return _normalise(image)


def _normalise(image: Image.Image) -> Image.Image:
    """Return the picture as mode RGB, or RGBA when it really has see-through
    pixels."""
    try:
        mode = image.mode
        if mode in ("I", "F") or mode.startswith("I;"):
            values = np.nan_to_num(np.asarray(image).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            top = float(values.max()) if values.size else 0.0
            if mode == "F":
                if 0.0 < top <= 1.0:
                    values = values * 255.0
                elif top > 255.0:
                    values = values * (255.0 / top)
            elif top > 255.0:
                values = values / 257.0
            grey = np.clip(np.rint(values), 0, 255).astype(np.uint8)
            return Image.fromarray(grey).convert("RGB")
        if "A" in image.getbands() or mode in ("RGBa", "La") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            if rgba.getchannel("A").getextrema()[0] < 255:
                return rgba
            return rgba.convert("RGB")
        return image if mode == "RGB" else image.convert("RGB")
    except SketchInputError:
        raise
    except Exception:
        raise SketchInputError("the picture uses a colour layout that could not be read") from None


def load_picture(source: object) -> Image.Image:
    """Check ``source`` and return it as a Pillow picture.

    Input
        source  a path (str / os.PathLike), encoded picture bytes
                (bytes / bytearray) or a numpy uint8 array shaped (H, W),
                (H, W, 3) or (H, W, 4)

    Output
        A Pillow image in mode "RGB", or "RGBA" when at least one pixel is
        not fully opaque.  Animated files give their first frame; a camera's
        rotation note (EXIF) has been applied.

    Errors
        SketchInputError for None, any other type, empty text or bytes, a
        missing file, a folder, a file over 50 MB, data that is not a
        readable PNG / JPEG / BMP / GIF / WebP, an array of the wrong shape
        or dtype, a zero-sized picture, or one over 64 megapixels.  Nothing
        else is raised.
    """
    if source is None:
        raise SketchInputError("no picture was given (the source is None)")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            if isinstance(source, np.ndarray):
                return _from_array(source)
            if isinstance(source, (bytes, bytearray)):
                if len(source) == 0:
                    raise SketchInputError("the picture data is empty (zero bytes)")
                if len(source) > MAX_FILE_BYTES:
                    raise SketchInputError(
                        f"the picture data is too big ({len(source)} bytes); the limit is 50 MB"
                    )
                return _decode(bytes(source), "the picture data")
            if isinstance(source, (str, os.PathLike)):
                if isinstance(source, str) and source == "":
                    raise SketchInputError("the picture file name is empty")
                return _decode(*_read_file(source))
        except SketchInputError:
            raise
        except Exception as exc:
            raise SketchInputError(f"the picture could not be read ({type(exc).__name__})") from None
    raise SketchInputError(
        "a picture must be a file path, picture bytes or a numpy uint8 array; "
        f"got {type(source).__name__}"
    )


@dataclass(frozen=True)
class View:
    """A rectangle of the picture, possibly shrunk, as plain arrays."""

    rgb: np.ndarray
    """(h, w, 3) uint8 colours."""
    clear: np.ndarray | None
    """(h, w) bool, True where the picture is see-through; None if nowhere."""
    box: tuple[int, int, int, int]
    """(left, top, right, bottom) of the rectangle in picture pixels,
    right/bottom exclusive."""
    fx: float
    fy: float
    """Picture pixels per view pixel, across and down (1.0 = not shrunk)."""

    @property
    def shrunk(self) -> bool:
        return self.fx > 1.0 or self.fy > 1.0


def make_view(image: Image.Image, box: tuple[int, int, int, int], max_side: int) -> View:
    """Cut ``box`` out of the picture and shrink it (smoothly, by area
    averaging) so that its longer side is at most ``max_side`` pixels."""
    full = (0, 0, image.size[0], image.size[1])
    part = image if tuple(box) == full else image.crop(box)
    width, height = part.size
    fx = fy = 1.0
    if max(width, height) > max_side:
        factor = max(width, height) / float(max_side)
        new_w = max(1, int(round(width / factor)))
        new_h = max(1, int(round(height / factor)))
        if part.mode == "RGBA":
            # average with see-through pixels weighing nothing
            part = part.convert("RGBa").resize((new_w, new_h), _BOX).convert("RGBA")
        else:
            part = part.resize((new_w, new_h), _BOX)
        fx, fy = width / float(new_w), height / float(new_h)
    data = np.array(part)
    if data.ndim == 3 and data.shape[2] == 4:
        clear = data[:, :, 3] < ALPHA_CUT
        rgb = np.ascontiguousarray(data[:, :, :3])
        return View(rgb, clear if clear.any() else None, tuple(box), fx, fy)
    return View(np.ascontiguousarray(data[:, :, :3]), None, tuple(box), fx, fy)


def scan_ink(
    image: Image.Image,
    box: tuple[int, int, int, int],
    is_paper,
) -> tuple[int, tuple[int, int, int, int] | None]:
    """Count the non-paper pixels of ``box`` at full picture resolution.

    ``is_paper(rgb, clear, strip_box)`` must return the yes/no paper map for
    a strip; ``strip_box`` tells it where in the picture the strip lies.
    Works through the picture in strips so that even very large pictures
    need little memory.

    Output
        (count, bounds): ``bounds`` is (left, top, right, bottom) in picture
        pixels (right/bottom exclusive) around everything found, or None.
    """
    left, top, right, bottom = box
    width = right - left
    rows_per_strip = max(1, 2_000_000 // max(1, width))
    count = 0
    x_lo = y_lo = None
    x_hi = y_hi = None
    for y in range(top, bottom, rows_per_strip):
        y_end = min(bottom, y + rows_per_strip)
        data = np.array(image.crop((left, y, right, y_end)))
        clear = data[:, :, 3] < ALPHA_CUT if data.shape[2] == 4 else None
        ink = ~is_paper(data[:, :, :3], clear, (left, y, right, y_end))
        found = int(ink.sum())
        if not found:
            continue
        count += found
        rows = np.flatnonzero(ink.any(axis=1))
        cols = np.flatnonzero(ink.any(axis=0))
        r0, r1 = y + int(rows[0]), y + int(rows[-1]) + 1
        c0, c1 = left + int(cols[0]), left + int(cols[-1]) + 1
        y_lo = r0 if y_lo is None else min(y_lo, r0)
        y_hi = r1 if y_hi is None else max(y_hi, r1)
        x_lo = c0 if x_lo is None else min(x_lo, c0)
        x_hi = c1 if x_hi is None else max(x_hi, c1)
    if count == 0:
        return 0, None
    return count, (x_lo, y_lo, x_hi, y_hi)
