"""Reading a base drawing with extra drawings stacked on it:
``analyze_layers`` (private file).

Order of work
    1. check everything that was handed in; read the base on its own exactly
       as ``analyze`` does
    2. read every extra drawing on its own (its own paper, its own colours)
    3. work out where each extra lands on the base's canvas and lay all the
       drawings onto one common grid of pixels, lowest first
    4. read that stack as one drawing: closed-off paper, working grid,
       regions, kinds - regions never mix two drawings
    5. bookkeeping: which drawing each region came from, where each drawing
       lies, what became of the base's own regions; and the picture of the
       stack as the player would see it

Nothing is tidied, recoloured or filled in here either.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from contracts.sketch import (
    MAX_LAYERS,
    SketchAnalysis,
    SketchEmptyError,
    SketchInputError,
    SketchLayer,
    SketchOptions,
    SketchSource,
)

from ._analyze import (
    NOTE_CLOSED,
    NOTE_MERGED,
    NOTE_NO_BACKGROUND,
    Alone,
    checked_options,
    enlarged_note,
    guarded,
    papery,
    read_picture,
)
from ._grid import bounding_box, label_equal
from ._loading import load_picture
from ._palette import NONE
from ._paper import drawing_map, opened_areas
from ._picture import cut_out, points, sample, shift_scale
from ._pockets import enclose
from ._raster import Raster, Sheet, paper_slot, picture_scale, to_raster
from ._reading import ANALYSIS_SIDE, Located, Reader
from ._regions import classify

__all__ = ["analyze_layers"]

_ROOM = 1.25
"""The common grid may be this much larger than ANALYSIS_SIDE before the
base drawing is read again more coarsely."""

_FINER = 4
"""At most this many grid pixels per pixel of the base, when an extra
drawing is shown much smaller than it was drawn."""

_LEFT_OVER = 0.08
"""A region of the base counts as gone when less than this share of it can
still be seen."""

_BOX = Image.Resampling.BOX

NOTE_BLANK = "extra {n} has nothing to show: its picture is blank (nothing is drawn on it)"
NOTE_COVERED = "extra {n} has nothing to show: it is completely covered by the drawings above it (or rubbed out)"
NOTE_TINY = "extra {n} has nothing to show: at this size it is too small to leave a mark"
NOTE_NO_RUB = "extra {n} has nothing to show: it is a rubber, and nothing lies under it to rub out"
NOTE_EXTRA_FULL = (
    "extra {n}: no background could be found, the whole picture was used as the drawing "
    "(no pixel on its border has the paper colour)"
)


def analyze_layers(
    base: SketchSource,
    extras: "list[SketchLayer] | tuple[SketchLayer, ...]" = (),
    options: SketchOptions | None = None,
) -> SketchAnalysis:
    """Read a base drawing with extra drawings (items) stacked on it.

    Inputs
        base     the piece's own drawing - a path, the bytes of a picture
                 file, or a numpy uint8 array, exactly as for ``analyze``
        extras   a list or tuple of at most 12 ``SketchLayer`` objects (see
                 ``contracts/sketch.py``): each holds one more picture and
                 says where it goes - mirrored (``flip``), resized so its
                 frame is ``scale`` times the base picture's height, turned
                 ``rotate_deg`` clockwise, centre put at (``x``, ``y``) of
                 the base picture - whether it lies ``under`` the base, and
                 whether it is a rubber (``erase``).  Empty is allowed.
        options  a ``SketchOptions``, or None for the defaults; the same
                 options are used for reading every picture

    Output
        One ``SketchAnalysis`` of the whole stack, obeying everything
        ``analyze`` promises (with "the drawing" meaning the whole stack).

        Every picture is first read on its own, so each knows its own paper
        and its own colours.  The stack is, from the bottom: the ``under``
        extras in the order given, the base, the other extras in the order
        given.  Where an upper drawing has drawing it covers what is below;
        a rubber removes what is below and shows nothing.  A really
        see-through hole in a picture shows what lies below it.

        * Each region comes from one drawing only: ``region.layer`` is 0
          for the base and k for ``extras[k - 1]``.  Areas of the same
          colour from different drawings stay different regions.  Paper
          closed off by the stack (rule G10) belongs to the drawing that
          surrounds most of it and has the base's paper colour.
        * ``layer_boxes`` has one entry for the base and one per extra: the
          box, in working pixels, of everything that drawing put on the
          raster (before covering and rubbing out), or None.
        * ``base_ids`` has one entry per region of ``analyze(base,
          options)``: the id here of the base region that holds most of
          what can still be seen of it, or None when (almost) nothing can.
        * ``picture`` shows the stack: each drawing's own pixels where it
          is on top, the base's paper colour everywhere else.  Its size
          follows the same rule as for a single picture, counted in the
          base picture's own pixels: if one working pixel covers k of
          them, it has the smallest whole number of pixels per working
          pixel that is at least k (1 to 4).
          ``background_color`` is the base's paper colour.
        * With no extras the result is that of ``analyze(base, options)``
          plus ``layer_boxes`` (one entry) and ``base_ids`` (every region
          as itself).
        * An extra is kept WHEREVER its placement puts it - on the base
          picture, partly on it, or wholly beside, above or below it (a
          sword held out beside the piece).  Nothing is cut off: the raster
          covers everything that was drawn.  The whole stack still has to
          fit the working size, so the further out an item sits, the
          smaller - and the more coarsely read - the base drawing becomes;
          parts of it that shrink below the smallest allowed region size
          are tidied away like any other speck.
        * An extra with nothing to show - a blank picture, one completely
          covered or rubbed out, one too small at this size to leave a
          mark, or a rubber with nothing under it - is not an error: a
          warning names its position in ``extras``, counting from 1.
        * The same inputs always give the same result.

    Errors
        SketchInputError  everything ``analyze`` refuses for ``base`` and
                          ``options``; ``extras`` is not a list or tuple
                          (None included), has more than 12 entries, holds
                          something that is not a SketchLayer or a
                          SketchLayer with values out of range; an extra's
                          ``source`` is not a usable picture (the message
                          says which extra, counting from 1).  Any internal
                          failure is reported this way too.
        SketchEmptyError  the base picture is blank (as in ``analyze``), or
                          nothing is left of the stack after rubbing out.

    Nothing else is raised, whatever is passed in.  No source is modified
    and nothing is written to disk.
    """
    return guarded(lambda: _run(base, extras, options))


# --------------------------------------------------------------------------
# checking what was handed in
# --------------------------------------------------------------------------
def _checked_extras(extras: object) -> list[SketchLayer]:
    if not isinstance(extras, (list, tuple)):
        raise SketchInputError(
            f"extras must be a list or tuple of SketchLayer objects, got {type(extras).__name__}"
        )
    if len(extras) > MAX_LAYERS:
        raise SketchInputError(
            f"at most {MAX_LAYERS} extra drawings can be stacked on a base, got {len(extras)}"
        )
    out = []
    for number, item in enumerate(extras, start=1):
        if not isinstance(item, SketchLayer):
            raise SketchInputError(
                f"extra {number} is not a SketchLayer (got {type(item).__name__})"
            )
        try:
            fields = {name: getattr(item, name) for name in SketchLayer.model_fields}
            out.append(SketchLayer.model_validate(fields))
        except Exception as exc:
            detail = " ".join(str(exc).split())[:200]
            raise SketchInputError(f"extra {number} holds values that are not allowed ({detail})") from None
    return out


# --------------------------------------------------------------------------
# one drawing of the stack
# --------------------------------------------------------------------------
class _Drawing:
    """The base (number 0) or one extra (number k), on its way into the stack."""

    def __init__(self, number: int, image: Image.Image, to_canvas: np.ndarray, step: float,
                 under: bool = False, erase: bool = False) -> None:
        self.number = number
        self.image = image
        self.to_canvas = to_canvas
        """3 x 3: a position in this picture's pixels -> its position on the canvas."""
        self.step = step
        """Canvas pixels per pixel of this picture."""
        self.under = under
        self.erase = erase
        self.located: Located | None = None
        self.reader: Reader | None = None
        self.labels: np.ndarray | None = None
        self.colors: tuple[tuple[int, int, int], ...] = ()
        self.merged = False
        self.extent: tuple[float, float, float, float] | None = None
        """Box around its drawing on the canvas (left, top, right, bottom)."""
        self.mask: np.ndarray | None = None
        """Its drawing on the common grid."""
        self.note: str | None = None
        """Set when it has nothing to show: the warning that says why."""

    def own(self) -> np.ndarray:
        """Yes/no map over its view: the pixels that are its drawing.  Really
        see-through pixels never are - what lies below shows through them."""
        assert self.located is not None
        view = self.located.view
        if view.clear is None:
            return self.located.drawing
        return self.located.drawing & ~view.clear

    def view_to_canvas(self) -> np.ndarray:
        assert self.located is not None
        view = self.located.view
        return self.to_canvas @ shift_scale(view.fx, view.box[0], view.fy, view.box[1])

    def pitch(self) -> float:
        """Canvas pixels per pixel of its view (the finer of the two ways)."""
        assert self.located is not None
        return self.step * min(self.located.view.fx, self.located.view.fy)

    def measure(self) -> bool:
        """Work out ``extent``.  Returns False when there is no drawing at
        all (``extent`` is then None).  Where the drawing lands - on the
        canvas, partly on it or wholly beside it - makes no difference: it
        is kept wherever it was placed."""
        matrix = self.view_to_canvas()
        rows, cols = np.nonzero(self.own())
        if rows.size == 0:
            self.extent = None
            return False
        xs, ys = points(matrix, cols + 0.5, rows + 0.5)
        half_x = (abs(matrix[0, 0]) + abs(matrix[0, 1])) / 2.0
        half_y = (abs(matrix[1, 0]) + abs(matrix[1, 1])) / 2.0
        self.extent = (
            float(xs.min()) - half_x,
            float(ys.min()) - half_y,
            float(xs.max()) + half_x,
            float(ys.max()) + half_y,
        )
        return True


def _placing(layer: SketchLayer, size: tuple[int, int], canvas: tuple[int, int]) -> tuple[np.ndarray, float]:
    """The matrix that takes a pixel position of an extra picture to its
    place on the canvas (flip, resize, turn, put down - in that order), and
    the number of canvas pixels per picture pixel."""
    wide, high = size
    step = float(layer.scale) * canvas[1] / float(high)
    flip = np.eye(3)
    if layer.flip:
        flip = np.array([[-1.0, 0.0, float(wide)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    grow = np.diag([step, step, 1.0])
    centre = shift_scale(1.0, -step * wide / 2.0, 1.0, -step * high / 2.0)
    quarter = (float(layer.rotate_deg) % 360.0) / 90.0
    if quarter == int(quarter):
        cos, sin = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[int(quarter) % 4]
    else:
        angle = math.radians(float(layer.rotate_deg))
        cos, sin = math.cos(angle), math.sin(angle)
    # clockwise on a picture whose rows run downwards
    turn = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    put = shift_scale(1.0, float(layer.x) * canvas[0], 1.0, float(layer.y) * canvas[1])
    return put @ turn @ centre @ grow @ flip, step


def _window(extent: tuple[float, float, float, float], to_grid: np.ndarray, shape: tuple[int, int]
            ) -> tuple[int, int, int, int] | None:
    """The part of a grid (col_min, row_min, col_end, row_end) that a box
    given in other coordinates covers, or None when it misses the grid."""
    xs, ys = points(to_grid, np.array([extent[0], extent[2]]), np.array([extent[1], extent[3]]))
    c0 = max(0, int(math.floor(float(xs.min()) + 1e-9)))
    c1 = min(shape[1], int(math.ceil(float(xs.max()) - 1e-9)))
    r0 = max(0, int(math.floor(float(ys.min()) + 1e-9)))
    r1 = min(shape[0], int(math.ceil(float(ys.max()) - 1e-9)))
    if c1 <= c0 or r1 <= r0:
        return None
    return c0, r0, c1, r1


# --------------------------------------------------------------------------
# the work
# --------------------------------------------------------------------------
def _run(base: object, extras: object, options: object) -> SketchAnalysis:
    opts = checked_options(options)
    wanted = _checked_extras(extras)
    image = load_picture(base)
    pictures = []
    for number, layer in enumerate(wanted, start=1):
        try:
            pictures.append(load_picture(layer.source))
        except SketchInputError as exc:
            raise SketchInputError(f"extra {number} is not a usable picture: {exc}") from None

    alone = read_picture(Reader(image, opts))
    count = len(alone.colors)
    silhouette = bounding_box(alone.raster.labels > 0)
    assert silhouette is not None
    if not wanted:
        return _wrap(alone, alone.notes, (silhouette,), tuple(range(1, count + 1)))

    canvas = image.size
    background = alone.reader.background
    side = alone.reader.side

    # ---- every extra on its own ----------------------------------------
    bottom = _Drawing(0, image, np.eye(3), 1.0)
    bottom.reader, bottom.located = alone.reader, alone.located
    bottom.measure()
    items = []
    for number, (layer, picture) in enumerate(zip(wanted, pictures), start=1):
        matrix, step = _placing(layer, picture.size, canvas)
        item = _Drawing(number, picture, matrix, step, bool(layer.under), bool(layer.erase))
        items.append(item)
        try:
            item.reader = Reader(picture, opts)
            item.located = item.reader.locate()
        except SketchEmptyError:
            item.note = NOTE_BLANK.format(n=number)
            continue
        if not item.measure():
            item.note = NOTE_BLANK.format(n=number)

    # ---- one grid of pixels for all of them ------------------------------
    assert bottom.extent is not None
    shown = [bottom.extent] + [d.extent for d in items if d.note is None and not d.erase]
    reach = (
        min(e[0] for e in shown),
        min(e[1] for e in shown),
        max(e[2] for e in shown),
        max(e[3] for e in shown),
    )
    longest = max(reach[2] - reach[0], reach[3] - reach[1])
    first = alone.located.view
    if longest / min(first.fx, first.fy) > _ROOM * ANALYSIS_SIDE:
        # the stack is much larger than the base alone: read the base again
        # no more finely than the stack can be examined
        try:
            coarse = Reader(image, opts, longest / float(ANALYSIS_SIDE))
            bottom.reader, bottom.located = coarse, coarse.locate()
        except SketchEmptyError:
            bottom.reader, bottom.located = alone.reader, alone.located
        bottom.measure()
    assert bottom.located is not None and bottom.reader is not None
    view = bottom.located.view
    pitch_x, pitch_y = view.fx, view.fy  # canvas pixels per grid pixel, before any refining
    if longest / min(pitch_x, pitch_y) > _ROOM * ANALYSIS_SIDE:
        # the base could not be read that coarsely (too little of it would be
        # left to see): it keeps its finer reading, but the grid must not
        # grow with the distance of an item - it is made as coarse as the
        # stack needs
        grow = longest / (min(pitch_x, pitch_y) * ANALYSIS_SIDE)
        pitch_x, pitch_y = pitch_x * grow, pitch_y * grow
    finer = 1
    placed = [d for d in items if d.note is None]
    if placed:
        finest = min(d.pitch() for d in placed)
        coarse_pitch = min(pitch_x, pitch_y)
        if finest < coarse_pitch:
            room = int(math.floor(ANALYSIS_SIDE / (longest / coarse_pitch)))
            finer = max(1, min(int(math.ceil(coarse_pitch / finest - 1e-6)), _FINER, room))
    step_x, step_y = pitch_x / finer, pitch_y / finer  # canvas pixels per grid pixel
    start_x = view.box[0] + (math.floor((reach[0] - view.box[0]) / pitch_x) - 1) * pitch_x
    start_y = view.box[1] + (math.floor((reach[1] - view.box[1]) / pitch_y) - 1) * pitch_y
    grid_w = int(math.ceil((reach[2] - start_x) / step_x)) + 1
    grid_h = int(math.ceil((reach[3] - start_y) / step_y)) + 1
    to_grid = shift_scale(1.0 / step_x, -start_x / step_x, 1.0 / step_y, -start_y / step_y)

    # an extra shown smaller than it was read is read again, no more finely
    # than the grid - so that its thin lines are averaged, not skipped
    for item in placed:
        if item.pitch() < 0.999 * min(step_x, step_y):
            try:
                again = Reader(item.image, opts, max(step_x, step_y) / item.step)
                item.reader, item.located = again, again.locate()
            except SketchEmptyError:
                item.note = NOTE_TINY.format(n=item.number)
                continue
            if not item.measure():
                item.note = NOTE_TINY.format(n=item.number)
    placed = [d for d in placed if d.note is None]

    # ---- colours, and every drawing laid on the grid ---------------------
    if bottom.reader is alone.reader:
        bottom.labels = alone.first.labels
        bottom.colors = alone.first.shades[: alone.first.count]
        bottom.merged = bool(alone.first.token[1])
    else:
        palette = bottom.reader.colours(view, bottom.located.drawing)
        bottom.labels, bottom.colors, bottom.merged = palette.labels, palette.colors, palette.merged
    for item in placed:
        assert item.reader is not None and item.located is not None
        if not item.erase:
            palette = item.reader.colours(item.located.view, item.located.drawing)
            item.labels, item.colors, item.merged = palette.labels, palette.colors, palette.merged

    shape = (grid_h, grid_w)
    order = [d for d in placed if d.under] + [bottom] + [d for d in placed if not d.under]
    offsets: dict[int, int] = {}
    entries: list[tuple[int, int]] = []  # (drawing number, its colour number)
    owner = np.full(shape, -1, dtype=np.int8)
    code = np.full(shape, NONE, dtype=np.uint8)
    disturbed = np.zeros(shape, dtype=bool)  # where something lies above the base
    above = False
    for drawing in order:
        drawing.mask = np.zeros(shape, dtype=bool)
        assert drawing.extent is not None
        window = _window(drawing.extent, to_grid, shape)
        if window is not None:
            c0, r0, c1, r1 = window
            from_grid = np.linalg.inv(to_grid @ drawing.view_to_canvas())
            values, ok = sample(drawing.own(), from_grid, window)
            part = values & ok
            drawing.mask[r0:r1, c0:c1] = part
            if drawing.erase:
                if not owner[r0:r1, c0:c1][part].size or not (owner[r0:r1, c0:c1][part] >= 0).any():
                    drawing.note = NOTE_NO_RUB.format(n=drawing.number)
                owner[r0:r1, c0:c1][part] = -1
            else:
                assert drawing.labels is not None
                offsets[drawing.number] = len(entries)
                entries.extend((drawing.number, i) for i in range(len(drawing.colors)))
                numbers, _ = sample(drawing.labels, from_grid, window)
                owner[r0:r1, c0:c1][part] = drawing.number
                code[r0:r1, c0:c1][part] = (numbers[part].astype(np.int64) + offsets[drawing.number]).astype(np.uint8)
        elif drawing.erase:
            drawing.note = NOTE_NO_RUB.format(n=drawing.number)
        if above:
            disturbed |= drawing.mask
        if drawing is bottom:
            above = True

    ink = owner >= 0
    if not ink.any():
        raise SketchEmptyError("nothing is left of the drawing: the whole stack was rubbed out")
    for item in placed:
        if not item.erase and item.note is None and not (owner == item.number).any():
            item.note = NOTE_COVERED.format(n=item.number)

    extra_notes = []
    for item in items:
        if item.note is not None:
            extra_notes.append(item.note)
        elif item.located is not None and item.located.no_background and not item.erase:
            extra_notes.append(NOTE_EXTRA_FULL.format(n=item.number))

    assert bottom.mask is not None
    if not (owner > 0).any() and np.array_equal(owner == 0, bottom.mask) and bottom.reader is alone.reader:
        # no extra changes anything that can be seen: the stack IS the base
        boxes: list[tuple[int, int, int, int] | None] = [silhouette]
        for item in items:
            boxes.append(None if item.mask is None else _box_on(item.mask, alone.raster, start_x, step_x, start_y, step_y))
        return _wrap(alone, alone.notes + tuple(extra_notes), tuple(boxes), tuple(range(1, count + 1)))

    # ---- the stack as one drawing ----------------------------------------
    box = bounding_box(ink)
    assert box is not None
    span = max(box[2] - box[0] + 1, box[3] - box[1] + 1)
    bridge = int(math.ceil(2.0 * opts.close_gaps_px * span / float(side) - 1e-9))
    drawing_all = drawing_map(~ink, max(0, bridge))
    assert drawing_all is not None
    closed = 0
    if opts.gap_ratio > 0.0:
        # counted as for a single picture (see ``Reader.find``)
        drawing_all, _ = enclose(drawing_all, float(opts.gap_ratio), side)
        least = max(4.0 * (span / float(side)) ** 2, opts.min_region_fraction * float(drawing_all.sum()))
        closed = opened_areas(~ink, drawing_all, least)

    # only the colours that can still be seen keep a number
    seen = np.unique(code[ink]).astype(np.int64)
    renumber = np.full(256, NONE, dtype=np.uint8)
    renumber[seen] = np.arange(seen.size, dtype=np.uint8)
    labels = renumber[code]
    groups = [entries[int(c)][0] for c in seen]
    by_number = {0: bottom, **{d.number: d for d in placed}}
    shades = [by_number[entries[int(c)][0]].colors[entries[int(c)][1]] for c in seen]

    # paper the stack closes off: it goes to the drawing that surrounds most
    # of it, and shows the base's paper colour
    pocket_of: dict[int, int] = {}

    def pocket_number(number: int) -> int:
        if number not in pocket_of:
            slot, colors = paper_slot(by_number[number].colors, background, opts)
            pocket_of[number] = len(shades)
            shades.append(colors[slot])
            groups.append(number)
        return pocket_of[number]

    pockets = drawing_all & ~ink
    if pockets.any():
        areas, _ = label_equal(pockets, 4)
        ids = np.unique(areas[pockets])
        index = np.zeros(int(areas.max()) + 1, dtype=np.int64)
        index[ids] = np.arange(ids.size)
        width = len(items) + 2
        votes = np.zeros(ids.size * width, dtype=np.int64)
        for here, there in (
            ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
            ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
            ((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
            ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
        ):
            touching = pockets[here] & ink[there]
            keys = index[areas[here][touching]] * width + owner[there][touching].astype(np.int64)
            votes += np.bincount(keys, minlength=votes.size)
        winner = votes.reshape(ids.size, width).argmax(axis=1)
        numbers = np.array([pocket_number(int(n)) for n in winner], dtype=np.uint8)
        labels[pockets] = numbers[index[areas[pockets]]]
    spare = pocket_number(0)

    sheet = Sheet(
        drawing=drawing_all,
        labels=labels,
        count=len(shades),
        shades=tuple(shades),
        paper=spare,
        groups=tuple(groups),
        left=start_x,
        top=start_y,
        fx=step_x,
        fy=step_y,
    )
    raster = to_raster(sheet, side, opts.min_region_fraction)
    colors = [sheet.shades[i] for i in raster.numbers]
    layers = [sheet.groups[i] for i in raster.numbers]  # type: ignore[index]
    kinds = classify(raster.labels, colors, papery(colors, background, opts))

    present = set(layers)
    for item in placed:
        if not item.erase and item.note is None and item.number not in present:
            item.note = NOTE_TINY.format(n=item.number)
            extra_notes.append(item.note)
    extra_notes.sort(key=lambda text: int(text.split()[1].rstrip(":")))

    notes: list[str] = []
    if alone.located.no_background:
        notes.append(NOTE_NO_BACKGROUND)
    small = enlarged_note(raster, side)
    if small:
        notes.append(small)
    if bottom.merged or any(d.merged for d in placed):
        notes.append(NOTE_MERGED.format(limit=opts.max_colors))
    if closed or bottom.located.closed or any(d.located.closed for d in placed if d.located is not None):
        notes.append(NOTE_CLOSED)
    notes.extend(extra_notes)

    # ---- bookkeeping -------------------------------------------------------
    high, wide = raster.labels.shape
    region_boxes: dict[int, list[int]] = {}
    for region_id, number in enumerate(layers, start=1):
        found = bounding_box(raster.labels == region_id)
        assert found is not None
        have = region_boxes.setdefault(number, list(found))
        have[0], have[1] = min(have[0], found[0]), min(have[1], found[1])
        have[2], have[3] = max(have[2], found[2]), max(have[3], found[3])

    def whole_box(number: int, drawn: tuple[int, int, int, int] | None) -> tuple[int, int, int, int] | None:
        regions = region_boxes.get(number)
        if regions is None:
            return drawn
        if drawn is None:
            return tuple(regions)  # type: ignore[return-value]
        return (
            min(drawn[0], regions[0]),
            min(drawn[1], regions[1]),
            max(drawn[2], regions[2]),
            max(drawn[3], regions[3]),
        )

    # the base: what its own reading kept of it, wherever that now lies
    kept = alone.raster
    base_drawn = _box_of(
        (
            kept.ox + silhouette[0] * kept.sx,
            kept.oy + silhouette[1] * kept.sy,
            kept.ox + (silhouette[2] + 1) * kept.sx,
            kept.oy + (silhouette[3] + 1) * kept.sy,
        ),
        raster,
    )
    boxes = [whole_box(0, base_drawn)]
    for item in items:
        drawn = None if item.mask is None else _box_on(item.mask, raster, start_x, step_x, start_y, step_y)
        boxes.append(whole_box(item.number, drawn))

    # what became of the base's own regions
    everything = (0, 0, wide, high)
    to_kept = shift_scale(raster.sx / kept.sx, (raster.ox - kept.ox) / kept.sx,
                          raster.sy / kept.sy, (raster.oy - kept.oy) / kept.sy)
    was, was_ok = sample(kept.labels, to_kept, everything)
    raster_to_grid = to_grid @ shift_scale(raster.sx, raster.ox, raster.sy, raster.oy)
    touched, touched_ok = sample(disturbed, raster_to_grid, everything)
    of_base = np.array([False] + [number == 0 for number in layers])
    visible = of_base[raster.labels] & was_ok & (was > 0) & ~(touched & touched_ok)
    regions_now = len(layers)
    table = np.bincount(
        was[visible].astype(np.int64) * (regions_now + 1) + raster.labels[visible],
        minlength=(count + 1) * (regions_now + 1),
    ).reshape(count + 1, regions_now + 1)
    before = np.bincount(kept.labels.ravel(), minlength=count + 1).astype(np.float64)
    before *= (kept.sx * kept.sy) / (raster.sx * raster.sy)  # in working pixels of this raster
    base_ids: list[int | None] = []
    for region_id in range(1, count + 1):
        row = table[region_id]
        left_over = int(row.sum())
        if left_over < max(2.0, _LEFT_OVER * before[region_id]):
            base_ids.append(None)
        else:
            base_ids.append(int(row.argmax()))

    picture = None
    if opts.keep_picture:
        # rule G12 for a stack: the pixels that count are the canvas's (the
        # base picture's own), and what one working pixel covers of them is
        # exactly how the raster was laid out
        picture = _stack_picture(order, raster, to_grid, background, picture_scale(raster.shown / raster.span))

    return SketchAnalysis.from_labels(
        raster.labels,
        colors,
        kinds,
        background,
        notes,
        layers=layers,
        picture=picture,
        layer_boxes=boxes,
        base_ids=base_ids,
    )


def _wrap(alone: Alone, notes, boxes, base_ids) -> SketchAnalysis:
    """The base read on its own, with the stack's bookkeeping added."""
    return SketchAnalysis.from_labels(
        alone.raster.labels,
        alone.colors,
        alone.kinds,
        alone.reader.background,
        notes,
        picture=alone.picture,
        layer_boxes=boxes,
        base_ids=base_ids,
    )


def _box_of(extent: tuple[float, float, float, float], raster: Raster) -> tuple[int, int, int, int] | None:
    """A box given on the canvas, in working pixels and cut to the raster
    (col_min, row_min, col_max, row_max); None when it misses the raster."""
    high, wide = raster.labels.shape
    c0 = int(math.floor((extent[0] - raster.ox) / raster.sx + 1e-6))
    c1 = int(math.ceil((extent[2] - raster.ox) / raster.sx - 1e-6)) - 1
    r0 = int(math.floor((extent[1] - raster.oy) / raster.sy + 1e-6))
    r1 = int(math.ceil((extent[3] - raster.oy) / raster.sy - 1e-6)) - 1
    c0, r0, c1, r1 = max(0, c0), max(0, r0), min(wide - 1, c1), min(high - 1, r1)
    if c1 < c0 or r1 < r0:
        return None
    return c0, r0, c1, r1


def _box_on(mask: np.ndarray, raster: Raster, start_x: float, step_x: float, start_y: float, step_y: float
            ) -> tuple[int, int, int, int] | None:
    """The box of a drawing laid on the common grid, in working pixels and
    cut to the raster; None when none of it lies on the raster."""
    found = bounding_box(mask)
    if found is None:
        return None
    return _box_of(
        (
            start_x + found[0] * step_x,
            start_y + found[1] * step_y,
            start_x + (found[2] + 1) * step_x,
            start_y + (found[3] + 1) * step_y,
        ),
        raster,
    )


def _stack_picture(order: list[_Drawing], raster: Raster, to_grid: np.ndarray,
                   background: tuple[int, int, int], scale: int) -> np.ndarray:
    """The stack as the player would see it, lined up with the raster.

    Painted from the bottom up: each drawing's own pixels wherever it has
    drawing, the base's paper colour wherever a rubber has drawing, and the
    base's paper colour wherever nothing is drawn at all.
    """
    high, wide = raster.labels.shape
    out = np.empty((high * scale, wide * scale, 3), dtype=np.uint8)
    out[:, :] = background
    to_canvas = shift_scale(raster.sx / scale, raster.ox, raster.sy / scale, raster.oy)
    everything = (0, 0, wide * scale, high * scale)
    for drawing in order:
        if drawing.mask is None:
            continue
        values, ok = sample(drawing.mask, to_grid @ to_canvas, everything)
        there = values & ok
        found = bounding_box(there)
        if found is None:
            continue
        c0, r0, c1, r1 = found[0], found[1], found[2] + 1, found[3] + 1
        there = there[r0:r1, c0:c1]
        target = out[r0:r1, c0:c1]
        if drawing.erase:
            target[there] = background
            continue
        pixels, have = _own_pixels(drawing, np.linalg.inv(drawing.to_canvas) @ to_canvas, (c0, r0, c1, r1))
        there &= have
        if pixels.shape[2] == 4:
            # colours already weighted by opacity: let what is below show
            # through by the rest
            rest = 255 - pixels[:, :, 3:4].astype(np.uint16)
            mixed = pixels[:, :, :3].astype(np.uint16) + (rest * target.astype(np.uint16) + 127) // 255
            target[there] = mixed.astype(np.uint8)[there]
        else:
            target[there] = pixels[there]
    return out


def _own_pixels(drawing: _Drawing, to_picture: np.ndarray, window: tuple[int, int, int, int]
                ) -> tuple[np.ndarray, np.ndarray]:
    """A drawing's own picture, brought to a window of the kept picture.

    Inputs
        to_picture  3 x 3: a position in the kept picture -> the position in
                    the drawing's own picture
        window      (col_min, row_min, col_end, row_end) of the kept picture

    Output
        (pixels, have): (h, w, 3) uint8, or (h, w, 4) with colours weighted
        by opacity for a picture with see-through pixels; and a yes/no map
        of where the drawing's picture reaches.
    """
    c0, r0, c1, r1 = window
    image = drawing.image
    channels = 4 if image.mode == "RGBA" else 3
    upright = to_picture[0, 1] == 0.0 and to_picture[1, 0] == 0.0 and to_picture[1, 1] > 0.0
    if upright:
        xs, ys = points(to_picture, np.array([c0, c1], dtype=np.float64), np.array([r0, r1], dtype=np.float64))
        rect = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        pixels = np.zeros((r1 - r0, c1 - c0, channels), dtype=np.uint8)
        have = np.zeros((r1 - r0, c1 - c0), dtype=bool)
        found = cut_out(image, rect, (c1 - c0, r1 - r0), mirror=to_picture[0, 0] < 0.0)
        if found is not None:
            (a0, b0, a1, b1), part = found
            pixels[b0:b1, a0:a1] = part
            have[b0:b1, a0:a1] = True
        return pixels, have
    # turned: bring the picture to about the size it is shown at (averaging,
    # if that is smaller), then pick for every kept pixel the one it falls on
    shrink = math.sqrt(abs(to_picture[0, 0] * to_picture[1, 1] - to_picture[0, 1] * to_picture[1, 0]))
    width, height = image.size
    source = image.convert("RGBa") if channels == 4 else image
    to_source = to_picture
    if shrink > 1.0:
        new_w = max(1, int(round(width / shrink)))
        new_h = max(1, int(round(height / shrink)))
        source = source.resize((new_w, new_h), _BOX)
        to_source = shift_scale(new_w / float(width), 0.0, new_h / float(height), 0.0) @ to_picture
    return sample(np.asarray(source), to_source, window)
