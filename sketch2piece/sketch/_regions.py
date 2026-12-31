"""From coloured working pixels to numbered regions (private).

Connected areas of one colour become regions; specks are merged into the
neighbour they share the longest border with (or, if they touch nothing but
background, removed); the survivors are numbered largest first and each
gets a kind (fill / outline / detail).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from contracts.sketch import MAX_REGIONS, RegionKind, derive_regions

from ._grid import bounding_box, label_equal, window_sum
from ._fit import stretch_indices

__all__ = ["Segmentation", "smooth_cells", "segment", "rescue", "classify"]

_DARK_LUMA = 64.0
"""A colour is dark when its brightness (0-255) is below this ..."""

_DARK_CHANNEL = 160
"""... and none of its red / green / blue values reaches this."""

_STROKE_RATIO = 3
"""A stroke is at least this many times longer than it is thick."""

_DETAIL_SHARE = 0.15
"""A detail covers less than this share of the drawing."""


@dataclass(frozen=True)
class Segmentation:
    labels: np.ndarray
    """(rows, cols) int64: 0 = background, 1..N = regions, largest first."""
    palette_index: tuple[int, ...]
    """For region id i + 1: which palette colour it carries."""


def smooth_cells(cells: np.ndarray, colors: int) -> np.ndarray:
    """One pass of a careful 3x3 majority filter.

    A working pixel takes the commonest colour around it only when it stands
    (almost) alone: at most one of its eight neighbours shares its colour
    and at least five agree on another.  Lines, however thin, are untouched.
    """
    if colors <= 1:
        return cells
    counts = np.empty((colors,) + cells.shape, dtype=np.int32)
    for c in range(colors):
        same = cells == c
        counts[c] = window_sum(window_sum(same, -1, 1, 1), -1, 1, 0) - same
    inside = cells >= 0
    safe = np.where(inside, cells, 0)
    own = np.take_along_axis(counts, safe[None, :, :], axis=0)[0]
    best = counts.argmax(axis=0)
    best_count = counts.max(axis=0)
    change = inside & (own <= 1) & (best_count >= 5) & (best != cells)
    return np.where(change, best, cells)


def _merge(
    comp: np.ndarray, count: int, fraction: float
) -> tuple[np.ndarray, list[int]]:
    """Merge / drop undersized areas of a numbered map.

    Inputs
        comp      int64 map, 0 = background, 1..count = areas, each one
                  8-connected
        fraction  ``min_region_fraction``

    Output
        (map, origin): the new map with ids 1..N ordered largest first (ties:
        top-most, then left-most), and for each new id the old id whose
        identity it kept (the area that absorbed the others).

    Rules: the smallest area goes first.  While it is smaller than
    ``max(4, fraction * drawn pixels)`` - or while there are more than
    MAX_REGIONS areas - it is merged into the neighbour it shares the
    longest border with; an area with no neighbour but background is
    removed.  The last remaining area is never removed.
    """
    h, w = comp.shape
    area = np.bincount(comp.ravel(), minlength=count + 1).astype(np.int64).tolist()
    area[0] = 0
    big = 4 * h * w + 1
    adjacency: list[dict[int, int] | None] = [dict() for _ in range(count + 1)]

    def collect(a: np.ndarray, b: np.ndarray, value: int) -> None:
        pick = (a != b) & (a > 0) & (b > 0)
        if not pick.any():
            return
        lo = np.minimum(a[pick], b[pick])
        hi = np.maximum(a[pick], b[pick])
        codes, times = np.unique(lo * (count + 1) + hi, return_counts=True)
        for code, n in zip(codes.tolist(), times.tolist()):
            p, q = divmod(code, count + 1)
            ap, aq = adjacency[p], adjacency[q]
            ap[q] = ap.get(q, 0) + n * value  # type: ignore[union-attr]
            aq[p] = aq.get(p, 0) + n * value  # type: ignore[union-attr]

    collect(comp[:, :-1], comp[:, 1:], big)
    collect(comp[:-1, :], comp[1:, :], big)
    collect(comp[:-1, :-1], comp[1:, 1:], 1)
    collect(comp[:-1, 1:], comp[1:, :-1], 1)

    total = sum(area)
    alive = count
    parent = list(range(count + 1))
    gone = bytearray(count + 1)
    heap = [(area[i], i) for i in range(1, count + 1)]
    heapq.heapify(heap)
    while heap:
        size, i = heap[0]
        if gone[i] or size != area[i]:
            heapq.heappop(heap)
            continue
        if alive <= 1:
            break
        if not (size < max(4.0, fraction * total)) and alive <= MAX_REGIONS:
            break
        heapq.heappop(heap)
        near = adjacency[i]
        assert near is not None
        gone[i] = 1
        alive -= 1
        if not near:
            parent[i] = 0
            total -= size
            adjacency[i] = None
            continue
        j = max(near, key=lambda q: (near[q], area[q], -q))
        parent[i] = j
        area[j] += size
        target = adjacency[j]
        assert target is not None
        del target[i]
        for q, shared in near.items():
            if q == j:
                continue
            other = adjacency[q]
            assert other is not None
            del other[i]
            other[j] = other.get(j, 0) + shared
            target[q] = target.get(q, 0) + shared
        adjacency[i] = None
        heapq.heappush(heap, (area[j], j))

    # where did every original area end up?  (0 = removed)
    root = [0] * (count + 1)
    for i in range(1, count + 1):
        path = []
        j = i
        while j != 0 and gone[j]:
            path.append(j)
            j = parent[j]
        for p in path:
            parent[p] = j  # shortcut for later look-ups
        root[i] = j
    merged = np.asarray(root, dtype=np.int64)[comp]

    survivors = sorted({r for r in root if r != 0})
    keys = []
    for r in survivors:
        rows, cols = np.nonzero(merged == r)
        keys.append((-int(rows.size), int(rows.min()), int(cols.min()), r))
    keys.sort()
    renumber = np.zeros(count + 1, dtype=np.int64)
    origin = []
    for new_id, (_, _, _, r) in enumerate(keys, start=1):
        renumber[r] = new_id
        origin.append(r)
    return renumber[merged], origin


def segment(cells: np.ndarray, colors: int, fraction: float) -> Segmentation:
    """Turn the working grid of colour numbers into ordered regions.

    Inputs
        cells     (rows, cols) int64, colour number per pixel, -1 = background
                  (at least one pixel must not be background)
        colors    number of palette colours
        fraction  ``min_region_fraction``

    Output
        A Segmentation in which every region is one 8-connected area, none
        (unless it is the only one) is smaller than
        ``max(4, fraction * drawn pixels)``, and there are at most
        MAX_REGIONS of them.
    """
    cells = smooth_cells(cells, colors)
    areas, _ = label_equal(cells, 8)
    inside = cells >= 0
    ids, compact = np.unique(areas[inside], return_inverse=True)
    comp = np.zeros(cells.shape, dtype=np.int64)
    comp[inside] = compact.reshape(-1) + 1
    count = int(ids.size)
    color_of = np.zeros(count + 1, dtype=np.int64)
    color_of[comp[inside]] = cells[inside]
    labels, origin = _merge(comp, count, fraction)
    return Segmentation(labels, tuple(int(color_of[o]) for o in origin))


def rescue(seg: Segmentation, side: int, fraction: float) -> Segmentation:
    """Last resort when the drawing does not fill the grid.

    Keeps the largest connected lump of the drawing, enlarges it (plain
    pixel repetition, which cannot break a region apart) until its longer
    side is ``side`` pixels, and re-applies the size rules.
    """
    drawn = seg.labels > 0
    lumps, _ = label_equal(drawn, 8)
    sizes = np.bincount(lumps[drawn])
    keep = lumps == int(np.argmax(sizes))
    labels = np.where(keep & drawn, seg.labels, 0)
    box = bounding_box(labels > 0)
    assert box is not None
    x0, y0, x1, y1 = box
    h, w = y1 - y0 + 1, x1 - x0 + 1
    longest = max(h, w)
    rows = side if h >= w else max(h, int(round(h * side / float(longest))))
    cols = side if w >= h else max(w, int(round(w * side / float(longest))))
    crop = labels[y0 : y1 + 1, x0 : x1 + 1]
    big = crop[stretch_indices(h, rows)][:, stretch_indices(w, cols)]
    old_ids, compact = np.unique(big[big > 0], return_inverse=True)
    comp = np.zeros(big.shape, dtype=np.int64)
    comp[big > 0] = compact.reshape(-1) + 1
    merged, origin = _merge(comp, int(old_ids.size), fraction)
    return Segmentation(merged, tuple(seg.palette_index[int(old_ids[o - 1]) - 1] for o in origin))


def _is_dark(color: tuple[int, int, int]) -> bool:
    """True for ink-like colours: black, dark grey, navy, dark brown-black.

    Both conditions must hold: the colour's brightness is below a quarter of
    white, and none of its three channels is bright (which keeps a strong
    pure blue or violet - dim to a light meter, vivid to the eye - out).
    """
    red, green, blue = color
    luma = 0.299 * red + 0.587 * green + 0.114 * blue
    return luma < _DARK_LUMA and max(red, green, blue) < _DARK_CHANNEL


def _holds_square(mask: np.ndarray, size: int) -> bool:
    """True if ``mask`` has a ``size`` x ``size`` block of True somewhere."""
    h, w = mask.shape
    if size > h or size > w:
        return False
    total = np.zeros((h + 1, w + 1), dtype=np.int64)
    total[1:, 1:] = mask.cumsum(axis=0, dtype=np.int64).cumsum(axis=1)
    inside = total[size:, size:] - total[:-size, size:] - total[size:, :-size] + total[:-size, :-size]
    return bool((inside == size * size).any())


def _stroke_like(labels: np.ndarray, region_id: int, bbox: tuple[int, int, int, int]) -> bool:
    """True if the region is at least three times longer than it is thick.

    Long   the longer side of the box around it.
    Thick  its thickest part: the side of the largest upright square that
           fits completely inside it.
    Both are measured in working pixels, so the answer is the same shape
    question at every working size.
    """
    x0, y0, x1, y1 = bbox
    longest = max(x1 - x0 + 1, y1 - y0 + 1)
    mask = labels[y0 : y1 + 1, x0 : x1 + 1] == region_id
    # the smallest square that would make it too thick: side > longest / 3
    return not _holds_square(mask, longest // _STROKE_RATIO + 1)


def classify(labels: np.ndarray, colors: list[tuple[int, int, int]]) -> list[RegionKind]:
    """Guess the kind of every region of the finished map (rule G7).

    Decided in this order, none of it depending on the working size:

    OUTLINE  dark (see ``_is_dark``) and stroke-like: at least three times
             longer - along the box around it - than its thickest part.  The
             line round a whole figure and the small ring round an eye both
             qualify; a round pupil or a dark body does not.
    DETAIL   not an outline, the contract's ``inside`` is set for it (it lies
             within one other region when outline strokes are looked
             through) and it covers less than 15 % of the drawing.
    FILL     everything else.

    A result needs at least one FILL.  That can only fail when every region
    is an outline (a drawing of bare pen strokes); the largest stroke is
    then labelled FILL instead.

    Inputs: the label map (0 = background, 1..N) and N colours.  Output: N
    kinds, ``kinds[i]`` for region id ``i + 1``.
    """
    facts = derive_regions(labels, colors)
    outline = [
        _is_dark(region.color) and _stroke_like(labels, region.id, region.bbox) for region in facts
    ]
    if all(outline):
        outline[0] = False  # regions come largest first
    kinds = [RegionKind.OUTLINE if line else RegionKind.FILL for line in outline]
    # "inside" depends on which regions are outlines, so it is asked for only now
    drawn = int(np.count_nonzero(labels))
    for region in derive_regions(labels, colors, kinds):
        if (
            region.kind is not RegionKind.OUTLINE
            and region.inside is not None
            and region.area_px < _DETAIL_SHARE * drawn
        ):
            kinds[region.id - 1] = RegionKind.DETAIL
    return kinds
