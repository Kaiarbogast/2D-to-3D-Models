"""PNG encoding for the export package (private).

Every picture the package writes - the preview, the sprite sheet and the
texture - goes through this one function, so they are all packed the same
way: plain pixels, no dates, no comments, nothing that could differ between
two runs.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

__all__ = ["png_bytes"]

_COMPRESS_LEVEL = 6  # the usual balance between file size and time


def png_bytes(pixels: np.ndarray) -> bytes:
    """Pack ``pixels`` as a PNG file and return its bytes.

    ``pixels`` is uint8 with shape (H, W, 3) for red-green-blue or (H, W, 4)
    with opacity as the fourth number; row 0 is the top of the picture.  PNG
    is lossless: unpacking the result gives exactly the same numbers back.
    The array is not changed.  The same pixels always give the same bytes.
    """
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(pixels)).save(buffer, format="PNG", compress_level=_COMPRESS_LEVEL)
    return buffer.getvalue()
