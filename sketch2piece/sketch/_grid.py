"""Small array tools used by the sketch module (private).

Everything here is plain numpy written for this project: box-shaped
thickening/thinning of yes/no pictures, block counting, and a connected-area
labeller.  Nothing in this file validates its input - callers inside the
package always pass well-formed arrays.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "window_sum",
    "dilate_box",
    "open_square",
    "uniform_cover",
    "block_sum",
    "bounding_box",
    "label_equal",
]


_FEW = 9
_FEW_NUMBERS = 5
"""Windows up to this long (yes/no maps; arrays of numbers) are added up one
shifted copy at a time, which is quicker than keeping running totals."""


def window_sum(a: np.ndarray, lo: int, hi: int, axis: int) -> np.ndarray:
    """Sum of ``a[i + lo] .. a[i + hi]`` along ``axis`` for every position i.

    ``a`` is a 2-D array; ``axis`` is 0 or 1.  Positions outside the array
    count as zero.  Works for boolean and whole number arrays; the result is
    int32.
    """
    n = a.shape[axis]
    span = hi - lo + 1
    if span <= 0 or n == 0:
        return np.zeros(a.shape, dtype=np.int32)
    yes_no = a.dtype == np.bool_
    if span <= (_FEW if yes_no else _FEW_NUMBERS):
        # counts of a yes/no map fit in a byte, which is the quickest to add
        source = a.view(np.uint8) if yes_no else a
        out = np.zeros(a.shape, dtype=np.uint8 if yes_no else np.int32)
        for k in range(max(lo, 1 - n), min(hi, n - 1) + 1):
            if axis == 0:
                if k >= 0:
                    np.add(out[: n - k], source[k:], out=out[: n - k], casting="unsafe")
                else:
                    np.add(out[-k:], source[: n + k], out=out[-k:], casting="unsafe")
            else:
                if k >= 0:
                    np.add(out[:, : n - k], source[:, k:], out=out[:, : n - k], casting="unsafe")
                else:
                    np.add(out[:, -k:], source[:, : n + k], out=out[:, -k:], casting="unsafe")
        return out.astype(np.int32) if yes_no else out
    if lo <= 0 <= hi:
        # running totals, laid out so that the answer is one subtraction:
        # ``totals[j]`` = sum of everything before position ``j + lo``
        shape = list(a.shape)
        shape[axis] = n + span
        totals = np.zeros(shape, dtype=np.int32)
        if axis == 0:
            np.cumsum(a, axis=0, dtype=np.int32, out=totals[1 - lo : 1 - lo + n])
            totals[1 - lo + n :] = totals[n - lo : n - lo + 1]
            return totals[span:] - totals[:n]
        np.cumsum(a, axis=1, dtype=np.int32, out=totals[:, 1 - lo : 1 - lo + n])
        totals[:, 1 - lo + n :] = totals[:, n - lo : n - lo + 1]
        return totals[:, span:] - totals[:, :n]
    c = np.cumsum(a, axis=axis, dtype=np.int32)
    zero_shape = list(a.shape)
    zero_shape[axis] = 1
    c = np.concatenate([np.zeros(zero_shape, dtype=np.int32), c], axis=axis)
    i = np.arange(n)
    top = np.clip(i + hi + 1, 0, n)
    bottom = np.clip(i + lo, 0, n)
    return np.take(c, top, axis=axis) - np.take(c, bottom, axis=axis)


def dilate_box(mask: np.ndarray, radius: int) -> np.ndarray:
    """Thicken a yes/no picture by ``radius`` pixels in every direction
    (a square brush of side ``2 * radius + 1``).  Returns a new array."""
    if radius <= 0:
        return mask.copy()
    step = window_sum(mask, -radius, radius, 1) > 0
    return window_sum(step, -radius, radius, 0) > 0


def open_square(mask: np.ndarray, size: int) -> np.ndarray:
    """Keep only the parts of ``mask`` that a ``size`` x ``size`` square fits
    into (a morphological opening).  Anything narrower disappears."""
    if size <= 1:
        return mask.copy()
    fits = window_sum(mask, 0, size - 1, 1) == size
    fits = window_sum(fits, 0, size - 1, 0) == size
    back = window_sum(fits, -(size - 1), 0, 1) > 0
    return window_sum(back, -(size - 1), 0, 0) > 0


def uniform_cover(labels: np.ndarray, size: int) -> np.ndarray:
    """True for every pixel that lies inside some ``size`` x ``size`` square
    in which all pixels carry the same label.

    Pixels for which this is False belong to something narrower than
    ``size`` pixels (a thin line, a ragged edge).
    """
    h, w = labels.shape
    if size <= 1:
        return np.ones((h, w), dtype=bool)
    if h < size or w < size:
        return np.zeros((h, w), dtype=bool)
    change_h = np.zeros((h, w), dtype=bool)
    change_h[:, :-1] = labels[:, 1:] != labels[:, :-1]
    change_v = np.zeros((h, w), dtype=bool)
    change_v[:-1, :] = labels[1:, :] != labels[:-1, :]
    hs = window_sum(window_sum(change_h, 0, size - 2, 1), 0, size - 1, 0)
    vs = window_sum(window_sum(change_v, 0, size - 1, 1), 0, size - 2, 0)
    uniform = (hs == 0) & (vs == 0)
    uniform[h - size + 1 :, :] = False
    uniform[:, w - size + 1 :] = False
    back = window_sum(uniform, -(size - 1), 0, 1) > 0
    return window_sum(back, -(size - 1), 0, 0) > 0


def block_sum(a: np.ndarray, size: int) -> np.ndarray:
    """Add up ``a`` over non-overlapping ``size`` x ``size`` blocks.

    ``a`` must have a height and width that are multiples of ``size``.
    """
    h, w = a.shape[0] // size, a.shape[1] // size
    return a.reshape(h, size, w, size).sum(axis=(1, 3), dtype=np.int64)


def bounding_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """(col_min, row_min, col_max, row_max) of the True pixels, inclusive, or
    None when there are none."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])


def _union(count: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Group ``count`` items given pairs (a[i], b[i]) that belong together.

    Returns, for every item, the smallest item number of its group.
    """
    parent = np.arange(count, dtype=np.int64)
    while a.size:
        ra = parent[a]
        rb = parent[b]
        differ = ra != rb
        if not differ.any():
            break
        lo = np.minimum(ra[differ], rb[differ])
        hi = np.maximum(ra[differ], rb[differ])
        np.minimum.at(parent, hi, lo)
        while True:
            hop = parent[parent]
            if np.array_equal(hop, parent):
                break
            parent = hop
        a, b = lo, hi
    return parent


def label_equal(values: np.ndarray, connectivity: int) -> tuple[np.ndarray, int]:
    """Number the connected areas of equal value in a 2-D array.

    Inputs
        values        2-D array (booleans or whole numbers)
        connectivity  4 (pixels joined through their edges) or
                      8 (edges and corners)

    Output
        (labels, count): ``labels`` is an int64 array of the same shape whose
        entries run 0..count-1; areas are numbered in reading order of their
        first (top-most, then left-most) pixel.
    """
    v = np.ascontiguousarray(values)
    h, w = v.shape
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=np.int64), 0
    start = np.ones((h, w), dtype=bool)
    start[:, 1:] = v[:, 1:] != v[:, :-1]
    run = np.cumsum(start.ravel(), dtype=np.int64).reshape(h, w) - 1
    runs = int(run[-1, -1]) + 1
    left: list[np.ndarray] = []
    right: list[np.ndarray] = []
    if h > 1:
        pick = (v[:-1] == v[1:]) & (start[:-1] | start[1:])
        left.append(run[:-1][pick])
        right.append(run[1:][pick])
        if connectivity == 8 and w > 1:
            pick = (v[:-1, :-1] == v[1:, 1:]) & (start[:-1, :-1] | start[1:, 1:])
            left.append(run[:-1, :-1][pick])
            right.append(run[1:, 1:][pick])
            pick = (v[:-1, 1:] == v[1:, :-1]) & (start[:-1, 1:] | start[1:, :-1])
            left.append(run[:-1, 1:][pick])
            right.append(run[1:, :-1][pick])
    if left:
        parent = _union(runs, np.concatenate(left), np.concatenate(right))
    else:
        parent = np.arange(runs, dtype=np.int64)
    roots, compact = np.unique(parent, return_inverse=True)
    return compact.reshape(-1)[run], int(roots.size)
