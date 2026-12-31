"""Telling the drawing from the paper (private).

Three steps: guess the paper colour from the picture's border, mark every
pixel that looks like paper, and then keep as *background* only the paper
that is connected to the outside of the picture.  Paper-coloured areas
enclosed by the drawing (the white of an eye) stay part of the drawing.
"""

from __future__ import annotations

import numpy as np

from ._grid import bounding_box, label_equal, window_sum

__all__ = [
    "WHITE",
    "border_ring",
    "choose_background",
    "fit_lighting",
    "even_out",
    "paper_map",
    "drawing_map",
    "opened_areas",
]

WHITE = (255, 255, 255)

_CLEAR_SHARE = 0.05
"""When at least this share of the border is see-through (and the caller
named no paper colour) only see-through pixels count as paper."""


def border_ring(height: int, width: int) -> np.ndarray:
    """Yes/no map that is True on the outer frame of a picture.  The frame is
    one pixel wide for small pictures and about 1 % of the shorter side for
    large ones."""
    band = max(1, min(height, width) // 100)
    ring = np.ones((height, width), dtype=bool)
    if height > 2 * band and width > 2 * band:
        ring[band:-band, band:-band] = False
    return ring


def choose_background(
    rgb: np.ndarray, clear: np.ndarray | None, wanted: tuple[int, int, int] | None
) -> tuple[tuple[int, int, int], bool]:
    """Decide the paper colour.

    Inputs
        rgb     (h, w, 3) uint8 picture
        clear   (h, w) bool see-through map, or None
        wanted  the caller's paper colour, or None to work it out

    Output
        (colour, clear_only): ``clear_only`` is True when only see-through
        pixels are to be treated as paper (a cut-out picture with no paper
        colour of its own); the colour is then plain white.

    The colour is the most common coarse colour on the border frame - far
    more robust than an average when the drawing touches the border.
    """
    if wanted is not None:
        return (int(wanted[0]), int(wanted[1]), int(wanted[2])), False
    height, width = rgb.shape[:2]
    ring = border_ring(height, width)
    if clear is not None:
        ring_clear = int((clear & ring).sum())
        ring_total = int(ring.sum())
        if ring_clear > 0 and ring_clear >= _CLEAR_SHARE * ring_total:
            return WHITE, True
        ring = ring & ~clear
        if not ring.any():
            return WHITE, True
    pixels = rgb[ring].astype(np.int64)
    best_count = -1
    best_members: np.ndarray | None = None
    for shift in (0, 8):  # two overlapping coarse grids, so no colour is split unluckily
        coarse = (pixels + shift) >> 4
        keys = (coarse[:, 0] * 18 + coarse[:, 1]) * 18 + coarse[:, 2]
        counts = np.bincount(keys, minlength=18 * 18 * 18)
        top = int(counts.argmax())
        if int(counts[top]) > best_count:
            best_count = int(counts[top])
            best_members = pixels[keys == top]
    assert best_members is not None
    ordered = np.sort(best_members, axis=0)
    middle = ordered[(ordered.shape[0] - 1) // 2]
    return (int(middle[0]), int(middle[1]), int(middle[2])), False


def fit_lighting(
    rgb: np.ndarray,
    clear: np.ndarray | None,
    background: tuple[int, int, int],
    tolerance: int,
) -> np.ndarray | None:
    """Measure uneven light on the paper (a photo that is darker on one side).

    Inputs
        rgb         (h, w, 3) uint8 view of the WHOLE picture
        clear       see-through map or None
        background  the paper colour found by :func:`choose_background`
        tolerance   ``background_tolerance``

    Output
        None when the paper is evenly lit or cannot be judged; otherwise a
        (3, 3) array: for each of red, green, blue the numbers (a, b, c) of
        the plane  paper = a + b * x + c * y,  with x and y running 0..1
        across and down the picture.

    Only the border frame is looked at, because that is where bare paper
    is.  The plane is trusted only if at least half of the frame agrees
    with it.
    """
    height, width = rgb.shape[:2]
    if height < 16 or width < 16:
        return None
    band = max(1, min(height, width) // 50)
    ring = np.ones((height, width), dtype=bool)
    ring[band:-band, band:-band] = False
    if clear is not None:
        ring &= ~clear
    total = int(ring.sum())
    if total < 64:
        return None
    ys, xs = np.nonzero(ring)
    pixels = rgb[ys, xs].astype(np.float64)
    base = np.asarray(background, dtype=np.float64)
    design = np.stack(
        [np.ones(ys.size), (xs + 0.5) / width, (ys + 0.5) / height], axis=1
    )
    reach = float(min(2 * tolerance, 110))
    use = np.sqrt(((pixels - base) ** 2).sum(axis=1)) <= reach
    plane = None
    for _ in range(2):
        if int(use.sum()) < max(64, 0.5 * total):
            return None
        plane, *_ = np.linalg.lstsq(design[use], pixels[use], rcond=None)
        miss = np.sqrt(((pixels - design @ plane) ** 2).sum(axis=1))
        use = use & (miss <= max(8.0, tolerance / 2.0))
    if plane is None or int(use.sum()) < max(64, 0.5 * total) or not np.isfinite(plane).all():
        return None
    corners = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]]) @ plane
    if float(np.abs(corners - base).max()) < 3.0:
        return None  # evenly lit: keep the exact, simple path
    return plane.T.copy()


def even_out(
    rgb: np.ndarray,
    plane: np.ndarray,
    background: tuple[int, int, int],
    box: tuple[int, int, int, int],
    picture_size: tuple[int, int],
) -> np.ndarray:
    """Undo uneven light: return ``rgb`` re-lit so that bare paper has the
    colour ``background`` everywhere.

    ``box`` says which rectangle of the picture (left, top, right, bottom in
    picture pixels) this ``rgb`` shows; ``picture_size`` is (width, height).
    """
    height, width = rgb.shape[:2]
    left, top, right, bottom = box
    x = (left + (np.arange(width) + 0.5) * (right - left) / float(width)) / float(picture_size[0])
    y = (top + (np.arange(height) + 0.5) * (bottom - top) / float(height)) / float(picture_size[1])
    base = np.asarray(background, dtype=np.float32)
    out = np.empty(rgb.shape, dtype=np.uint8)
    bright_paper = min(background) >= 64
    for ch in range(3):
        a, b, c = (float(v) for v in plane[ch])
        local = (a + b * x[None, :] + c * y[:, None]).astype(np.float32)
        values = rgb[:, :, ch].astype(np.float32)
        if bright_paper:  # light works by multiplication
            gain = np.clip(base[ch] / np.maximum(local, 1.0), 0.5, 2.0)
            values = values * gain
        else:
            values = values - local + base[ch]
        out[:, :, ch] = np.clip(np.rint(values), 0, 255).astype(np.uint8)
    return out


def paper_map(
    rgb: np.ndarray,
    clear: np.ndarray | None,
    background: tuple[int, int, int],
    tolerance: int,
    clear_only: bool,
) -> np.ndarray:
    """Yes/no map of the pixels that look like paper.

    A pixel looks like paper when it is see-through, or when its plain
    red/green/blue distance to ``background`` is at most ``tolerance``
    (the second rule is switched off by ``clear_only``).
    """
    if clear_only and clear is not None:
        return clear.copy()
    diff = rgb.astype(np.int32) - np.asarray(background, dtype=np.int32)
    paper = (diff * diff).sum(axis=2) <= int(tolerance) * int(tolerance)
    if clear is not None:
        paper |= clear
    return paper


def _spread(mask: np.ndarray, back: int, forward: int) -> np.ndarray:
    """True wherever ``mask`` is True somewhere between ``back`` pixels
    before and ``forward`` pixels after the position, along both axes."""
    step = window_sum(mask, -back, forward, 1) > 0
    return window_sum(step, -back, forward, 0) > 0


def drawing_map(paper: np.ndarray, reach: int) -> np.ndarray | None:
    """Mark the drawing: everything that is not background.

    Inputs
        paper  (h, w) bool, True where a pixel looks like paper
        reach  the widest gap in an outline (in pixels of this map) that is
               bridged; 0 = no bridging

    Output
        (h, w) bool map of the drawing, or None when no pixel differs from
        paper.  The drawing is every non-paper pixel plus every paper-like
        area the non-paper pixels close off from the outside.  With
        ``reach`` > 0, an area that is only *nearly* closed off counts too,
        provided it is roomier than the gap that leads into it; a narrow
        channel between two strokes stays background.
    """
    ink = ~paper
    box = bounding_box(ink)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    # thicken by ``reach`` pixels in all: ``lo`` towards one side and ``hi``
    # towards the other, so that odd reaches work as exactly as even ones
    lo = reach // 2
    hi = reach - lo
    pad = hi + 1
    inner = ink[y0 : y1 + 1, x0 : x1 + 1]
    work = np.zeros((inner.shape[0] + 2 * pad, inner.shape[1] + 2 * pad), dtype=bool)
    work[pad:-pad, pad:-pad] = inner
    thick = _spread(work, lo, hi) if reach > 0 else work
    free = ~thick
    areas, _ = label_equal(free, 4)
    outside = areas == areas[0, 0]
    background = _spread(outside, hi, lo) if reach > 0 else outside
    rest = ~work & ~background
    if reach > 0 and rest.any():
        pockets, count = label_equal(rest, 4)
        near = np.zeros_like(background)
        near[1:, :] |= background[:-1, :]
        near[:-1, :] |= background[1:, :]
        near[:, 1:] |= background[:, :-1]
        near[:, :-1] |= background[:, 1:]
        leaks = np.bincount(pockets[rest & near], minlength=count) > 0
        roomy = np.bincount(pockets[rest & free], minlength=count) > 0
        channel = leaks & ~roomy
        background = background | (rest & channel[pockets])
    drawing = np.zeros(paper.shape, dtype=bool)
    drawing[y0 : y1 + 1, x0 : x1 + 1] = ~background[pad:-pad, pad:-pad]
    return drawing


def opened_areas(paper: np.ndarray, drawing: np.ndarray, least: float) -> int:
    """How many areas of paper count as drawing although what was drawn does
    not close them off completely - areas that are in the drawing only
    because an opening was treated as closed.

    Inputs
        paper    (h, w) bool, True where a pixel looks like paper
        drawing  (h, w) bool, the drawing as it is going to be used (from
                 ``drawing_map``, possibly with more areas added)
        least    areas of fewer pixels than this are not counted: they are
                 specks that never become a region

    Output
        The number of separate areas (joined through pixel edges); 0 when
        every area of paper in the drawing is closed off pixel-tight.
    """
    strict = drawing_map(paper, 0)
    if strict is None:
        return 0
    extra = drawing & ~strict
    if not extra.any():
        return 0
    lumps, _ = label_equal(extra, 4)
    sizes = np.bincount(lumps[extra])
    return int(np.count_nonzero(sizes >= least))
