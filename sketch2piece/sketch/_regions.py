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

from ._grid import bounding_box, dilate_box, label_equal, open_square, window_sum
from ._fit import stretch_indices

__all__ = ["Segmentation", "smooth_cells", "segment", "rescue", "classify"]

_DARK_LUMA = 64.0
"""A colour is dark when its brightness (0-255) is below this ..."""

_DARK_CHANNEL = 160
"""... and none of its red / green / blue values reaches this."""

_STROKE_RATIO = 3
"""A stroke is at least this many times longer than it is thick; a coloured
stroke is line art when at least one part in this many of its edge lies
against solid shapes."""

_WIDER_INK = 1.25
"""Next to a coloured stroke, another stroke counts as a solid shape when it
is at least this many times as wide ..."""

_WIDER_PAPER = 0.5
"""... or, if it is paper showing through, this many times as wide."""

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
    inside = cells >= 0
    present = np.unique(cells[inside])
    if colors <= 1 or present.size <= 1:
        return cells
    slot = np.zeros(int(present[-1]) + 1, dtype=np.int64)
    slot[present] = np.arange(present.size)
    compact = np.where(inside, slot[np.where(inside, cells, 0)], -1)
    counts = np.empty((present.size,) + cells.shape, dtype=np.int8)  # never above 8
    for c in range(present.size):
        same = compact == c
        counts[c] = window_sum(window_sum(same, -1, 1, 1), -1, 1, 0) - same
    safe = np.where(inside, compact, 0)
    own = np.take_along_axis(counts, safe[None, :, :], axis=0)[0]
    best = counts.argmax(axis=0)
    best_count = counts.max(axis=0)
    change = inside & (own <= 1) & (best_count >= 5) & (best != compact)
    return np.where(change, present[best], cells)


def _merge(
    comp: np.ndarray, count: int, fraction: float, group: list[int] | None = None
) -> tuple[np.ndarray, list[int]]:
    """Merge / drop undersized areas of a numbered map.

    Inputs
        comp      int64 map, 0 = background, 1..count = areas, each one
                  8-connected
        fraction  ``min_region_fraction``
        group     for area id i, ``group[i]`` says which picture it comes
                  from (entry 0 is not used); None = all from one picture

    Output
        (map, origin): the new map with ids 1..N ordered largest first (ties:
        top-most, then left-most), and for each new id the old id whose
        identity it kept (the area that absorbed the others).

    Rules: the smallest area goes first.  While it is smaller than
    ``max(4, fraction * drawn pixels)`` - or while there are more than
    MAX_REGIONS areas - it is merged into the neighbour it shares the
    longest border with; an area with no neighbour but background is
    removed.  The last remaining area is never removed.

    With ``group``, an area is merged only into a neighbour from its own
    picture.  If it has none, it is removed when it lies on the rim of the
    drawing (it touches background); in the middle of the drawing, where
    removing it would leave a hole, it goes to the neighbour with the
    longest border whatever picture that is from.  (A hole that removing
    areas leaves all the same is given back in the same way, see ``_plug``.
    Paper that was there before - paper the pictures of a stack surround
    only together, or a rubbed-out spot - is background and stays so.)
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

    on_rim = bytearray(count + 1)
    if group is not None:
        framed = np.zeros((h + 2, w + 2), dtype=comp.dtype)
        framed[1:-1, 1:-1] = comp
        empty = framed == 0
        beside = empty[:-2, 1:-1] | empty[2:, 1:-1] | empty[1:-1, :-2] | empty[1:-1, 2:]
        for i in np.unique(comp[beside & (comp > 0)]).tolist():
            on_rim[i] = 1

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
        choice = near
        if group is not None and near:
            own = {q: n for q, n in near.items() if group[q] == group[i]}
            if own:
                choice = own
            elif on_rim[i]:
                choice = {}
        if not choice:
            parent[i] = 0
            total -= size
            for q, shared in near.items():
                other = adjacency[q]
                assert other is not None
                del other[i]
                if shared >= big:  # they share a pixel side, not just a corner
                    on_rim[q] = 1
            adjacency[i] = None
            continue
        j = max(choice, key=lambda q: (choice[q], area[q], -q))
        parent[i] = j
        area[j] += size
        if on_rim[i]:
            on_rim[j] = 1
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
    if group is not None:
        _plug(merged, comp == 0)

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


def _plug(merged: np.ndarray, paper: np.ndarray) -> None:
    """Give back the holes that removing areas has left inside the drawing.

    ``merged`` is a numbered map (0 = background) and is changed in place;
    ``paper`` says where the map was background before anything was removed.

    Removing an area must not make a hole.  An area removed at the rim of
    the drawing normally leaves none - but one made of parts that touch only
    at corners can leave a part behind that is cut off from the rest of the
    background.  Each such hole goes to the area it shares the longest
    border with (the lowest number wins a tie), as an area in the middle of
    the drawing would have.  A hole that holds paper which was there before
    is not of this kind and is left alone.
    """
    h, w = merged.shape
    empty = np.ones((h + 2, w + 2), dtype=bool)
    empty[1:-1, 1:-1] = merged == 0
    areas, _ = label_equal(empty, 4)
    holes = empty & (areas != areas[0, 0])
    if not holes.any():
        return
    old = np.zeros((h + 2, w + 2), dtype=bool)
    old[1:-1, 1:-1] = paper
    if (holes & old).any():
        holes &= ~np.isin(areas, np.unique(areas[holes & old]))
        if not holes.any():
            return
    padded = np.zeros((h + 2, w + 2), dtype=np.int64)
    padded[1:-1, 1:-1] = merged
    ids = np.unique(areas[holes])
    slot = np.zeros(int(areas.max()) + 1, dtype=np.int64)
    slot[ids] = np.arange(ids.size)
    width = int(padded.max()) + 1
    votes = np.zeros(ids.size * width, dtype=np.int64)
    inner = holes[1:-1, 1:-1]  # a hole never reaches the added frame
    for beside in (padded[1:-1, 2:], padded[1:-1, :-2], padded[2:, 1:-1], padded[:-2, 1:-1]):
        pick = inner & (beside > 0)
        votes += np.bincount(slot[areas[1:-1, 1:-1][pick]] * width + beside[pick], minlength=votes.size)
    winner = votes.reshape(ids.size, width).argmax(axis=1)
    merged[inner] = winner[slot[areas[1:-1, 1:-1][inner]]]


def segment(
    cells: np.ndarray, colors: int, fraction: float, groups: list[int] | None = None,
    smooth: bool = True,
) -> Segmentation:
    """Turn the working grid of colour numbers into ordered regions.

    Inputs
        cells     (rows, cols) int64, colour number per pixel, -1 = background
                  (at least one pixel must not be background)
        colors    number of palette colours
        fraction  ``min_region_fraction``
        groups    for every colour number, which picture it belongs to, when
                  several pictures are stacked (see ``_merge``); None for a
                  single picture
        smooth    False when ``smooth_cells`` has been applied already

    Output
        A Segmentation in which every region is one 8-connected area, none
        (unless it is the only one) is smaller than
        ``max(4, fraction * drawn pixels)``, and there are at most
        MAX_REGIONS of them.
    """
    if smooth:
        cells = smooth_cells(cells, colors)
    areas, _ = label_equal(cells, 8)
    inside = cells >= 0
    ids, compact = np.unique(areas[inside], return_inverse=True)
    comp = np.zeros(cells.shape, dtype=np.int64)
    comp[inside] = compact.reshape(-1) + 1
    count = int(ids.size)
    color_of = np.zeros(count + 1, dtype=np.int64)
    color_of[comp[inside]] = cells[inside]
    group = None
    if groups is not None and len(set(groups)) > 1:
        group = [0] + [int(groups[int(c)]) for c in color_of[1:].tolist()]
    labels, origin = _merge(comp, count, fraction, group)
    return Segmentation(labels, tuple(int(color_of[o]) for o in origin))


def rescue(
    seg: Segmentation, side: int, fraction: float
) -> tuple[Segmentation, tuple[int, int, float, float]]:
    """Last resort when the drawing does not fill the grid.

    Keeps the largest connected lump of the drawing, enlarges it (plain
    pixel repetition, which cannot break a region apart) until its longer
    side is ``side`` pixels, and re-applies the size rules.

    Returns the new Segmentation and where it came from: (col, row, across,
    down) - new column c shows old column ``col + c * across``, new row r
    shows old row ``row + r * down``.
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
    kept = Segmentation(merged, tuple(seg.palette_index[int(old_ids[o - 1]) - 1] for o in origin))
    return kept, (x0, y0, w / float(cols), h / float(rows))


def _is_dark(color: tuple[int, int, int]) -> bool:
    """True for ink-like colours: black, dark grey, navy, dark brown-black.

    Both conditions must hold: the colour's brightness is below a quarter of
    white, and none of its three channels is bright (which keeps a strong
    pure blue or violet - dim to a light meter, vivid to the eye - out).
    """
    red, green, blue = color
    luma = 0.299 * red + 0.587 * green + 0.114 * blue
    return luma < _DARK_LUMA and max(red, green, blue) < _DARK_CHANNEL


def _square_sums(mask: np.ndarray) -> np.ndarray:
    """Running totals of ``mask`` (an "integral image") for ``_fits``."""
    total = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.int64)
    total[1:, 1:] = mask.cumsum(axis=0, dtype=np.int64).cumsum(axis=1)
    return total


def _fits(total: np.ndarray, size: int) -> bool:
    """True if the mask behind ``total`` has a ``size`` x ``size`` block of
    True somewhere."""
    if size <= 0:
        return True
    if size > total.shape[0] - 1 or size > total.shape[1] - 1:
        return False
    inside = total[size:, size:] - total[:-size, size:] - total[size:, :-size] + total[:-size, :-size]
    return bool((inside == size * size).any())


def _thickest(total: np.ndarray, below: int) -> int:
    """Side of the largest square of True in the mask behind ``total``,
    looking only at sizes smaller than ``below``."""
    lo, hi = 0, below - 1  # a square of side lo fits; one of side hi + 1 is not asked about
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _fits(total, mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def _stroke_like(labels: np.ndarray, region_id: int, bbox: tuple[int, int, int, int], pen: float) -> bool:
    """True if the region is at least three times longer than it is thick.

    Long   the longer side of the box around it.
    Thick  the thickest part of the shape AS PAINTED: the side of the largest
           upright square that fits inside it, after two things that are not
           part of its outline have been looked past -
           * slits and notches narrower than the pen that drew it (``pen``,
             the region's typical stroke width): a patch coloured in with
             back-and-forth scribbling is one thick patch, not a bundle of
             thin lines;
           * small things lying wholly inside it (an eye, a button) - small
             meaning that the shape is thicker than they are.  The big empty
             inside of a drawn ring or outline is NOT looked past, so a ring
             stays thin.
    Everything is measured in working pixels, so the answer is the same
    shape question at every working size.
    """
    x0, y0, x1, y1 = bbox
    longest = max(x1 - x0 + 1, y1 - y0 + 1)
    need = longest // _STROKE_RATIO + 1  # the smallest square that makes it too thick
    reach = max(1, int(round(pen / 2.0)))
    pad = reach + 1
    mask = np.zeros((y1 - y0 + 1 + 2 * pad, x1 - x0 + 1 + 2 * pad), dtype=bool)
    mask[pad:-pad, pad:-pad] = labels[y0 : y1 + 1, x0 : x1 + 1] == region_id
    if _fits(_square_sums(mask), need):
        return False
    body = ~dilate_box(~dilate_box(mask, reach), reach)  # slits narrower than the pen closed
    sums = _square_sums(body)
    if _fits(sums, need):
        return False
    areas, _ = label_equal(body, 4)
    holes = ~body & (areas != areas[0, 0])
    if holes.any():
        roomy = open_square(holes, _thickest(sums, need) + 1)
        big = np.zeros(int(areas.max()) + 1, dtype=bool)
        big[areas[roomy]] = True
        body |= holes & ~big[areas]
        if _fits(_square_sums(body), need):
            return False
    return True


def _borders(labels: np.ndarray, count: int) -> np.ndarray:
    """How many pixel sides every pair of regions shares.

    Returns a (count + 1, count + 1) table; row / column 0 is the paper
    (which includes everything beyond the edge of the map).
    """
    h, w = labels.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.int64)
    padded[1:-1, 1:-1] = labels
    first = np.concatenate([padded[:, :-1].ravel(), padded[:-1, :].ravel()])
    second = np.concatenate([padded[:, 1:].ravel(), padded[1:, :].ravel()])
    differ = first != second
    table = np.bincount(
        first[differ] * (count + 1) + second[differ], minlength=(count + 1) ** 2
    ).reshape(count + 1, count + 1)
    return table + table.T


def classify(
    labels: np.ndarray,
    colors: list[tuple[int, int, int]],
    papery: list[bool] | None = None,
) -> list[RegionKind]:
    """Guess the kind of every region of the finished map (rule G7).

    Decided in this order, none of it depending on the working size:

    OUTLINE  a stroke - at least three times longer, along the box around
             it, than it is thick (see ``_stroke_like``) - that is line art:
             * every DARK stroke (see ``_is_dark``);
             * a stroke of any other colour when it is drawn round or across
               something: at least a third of its edge (counted in pixel
               sides) lies against solid shapes.  A neighbour counts as a
               solid shape when it is not a dark outline stroke and is more
               substantial than the stroke itself - not stroke-like at all,
               or a stroke clearly wider than it.  Paper showing inside a
               drawn ring counts when it is at least half as wide as the
               ring line, so a ring is an outline however narrow the thing
               it goes round, while the hair-thin slits that scribbling
               leaves in a coloured-in patch do not turn the patch into an
               outline.
               So a brown line round a green tree top is an outline, and so
               is the line of a fish drawn in orange with nothing coloured
               in; a green snake drawn as one stroke, a staff with its own
               black outline, or one stripe of a flag is a solid shape.
               An area that merely shows the paper (``papery``) was not
               drawn at all and is never an outline of this second sort.
    DETAIL   not an outline, the contract's ``inside`` is set for it (it lies
             within one other region when outline strokes are looked
             through) and it covers less than 15 % of the drawing.
    FILL     everything else.

    A result needs at least one FILL.  That can only fail when every region
    is an outline (a drawing of bare pen strokes); the largest stroke is
    then labelled FILL instead.

    Inputs: the label map (0 = background, 1..N), N colours and, optionally,
    N yes/no answers to "does this region just show the paper?" (None = no
    region does).  Output: N kinds, ``kinds[i]`` for region id ``i + 1``.
    """
    facts = derive_regions(labels, colors)
    count = len(facts)
    if papery is None:
        papery = [False] * count
    borders = _borders(labels, count)
    edge = [max(1, int(borders[i + 1].sum())) for i in range(count)]
    pens = [2.0 * facts[i].area_px / edge[i] for i in range(count)]
    strokes = [_stroke_like(labels, facts[i].id, facts[i].bbox, pens[i]) for i in range(count)]
    dark = [strokes[i] and _is_dark(facts[i].color) for i in range(count)]
    outline = list(dark)
    for i in range(count):
        if not strokes[i] or dark[i] or papery[i]:
            continue
        solid = 0
        for j in range(count):
            if j == i or dark[j]:
                continue
            if strokes[j] and pens[j] < (_WIDER_PAPER if papery[j] else _WIDER_INK) * pens[i]:
                continue
            solid += int(borders[i + 1, j + 1])
        if solid > 0 and _STROKE_RATIO * solid >= edge[i]:
            outline[i] = True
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
