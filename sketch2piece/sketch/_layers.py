"""Reading a base drawing with extra drawings stacked on it:
``analyze_layers`` (private file).

Order of work
    1. check everything that was handed in; read the base on its own exactly
       as ``analyze`` does
    2. read every extra drawing on its own (its own paper, its own colours).
       That reading settles, picture by picture, what is drawing and what is
       paper - strokes, fills and the paper a picture closes off itself
       (rule A9)
    3. work out where each extra lands on the base's canvas, and choose the
       working grid of the stack: the base keeps the working pixels of its
       own reading and the grid grows to hold what sticks out (rule A8);
       only a stack too large for the largest raster is scaled down
    4. lay all the drawings onto one common grid of pixels (several to a
       working pixel), lowest first, and number the regions of that stack as
       one drawing: working pixels, regions, kinds - regions never mix two
       drawings, and wherever the base is what shows, its working pixels and
       regions are the ones its own reading gave it.  A region of the base
       that no extra covers or rubs stays exactly what it is there, kind
       included; the base's regions are measured against the base alone and
       take over nothing of an extra - where a part of an extra is too small
       to stay, the base shows again as far as it has drawing there
       (rule A10).  Nothing is bridged or closed off on the stack as a
       whole: paper that the pictures surround only together stays paper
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
    MAX_RASTER,
    MAX_REGIONS,
    MIN_RASTER,
    STACK_GROW,
    RegionKind,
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
from ._grid import block_sum, bounding_box, dilate_box
from ._loading import load_picture
from ._palette import NONE
from ._picture import coverage, cut_out, points, sample, shift_scale
from ._raster import Raster, Sheet, paper_slot, picture_scale, to_frame
from ._reading import MARGIN, Located, Reader
from ._regions import classify

__all__ = ["analyze_layers"]

_GRID = 1280
"""The grid all the drawings are laid on is at most about this many pixels
on its longer side."""

_FINER = 6
"""At most this many grid pixels per working pixel along each side."""

_LEFT_OVER = 0.08
"""A region of the base counts as gone when less than this share of it can
still be seen."""

_BOX = Image.Resampling.BOX

NOTE_BLANK = "extra {n} has nothing to show: its picture is blank (nothing is drawn on it)"
NOTE_COVERED = "extra {n} has nothing to show: it is completely covered by the drawings above it (or rubbed out)"
NOTE_TINY = "extra {n} has nothing to show: at this size it is too small to leave a mark"
NOTE_NO_RUB = "extra {n} has nothing to show: it is a rubber, and nothing lies under it to rub out"
NOTE_CROWDED = (
    "extra {n} has nothing to show: the piece itself already has so many regions that there was no room "
    "for it (an analysis holds at most {limit} regions, and the piece keeps its own)"
)
NOTE_COARSER = (
    "the piece is read coarser than on its own: an item lies far outside it or is very large, "
    "so the whole stack was scaled down to fit the largest raster allowed ({limit} pixels a side)"
)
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
        ``analyze`` promises (with "the drawing" meaning the whole stack) -
        except for the size of the raster, which follows its own rule, and
        for closed-off paper, which is settled picture by picture (see
        PAPER BETWEEN PICTURES below):

        * THE PIECE KEEPS ITS DETAIL.  The base drawing is read at the same
          resolution as on its own, and the raster grows to hold whatever
          the extras draw beyond it - up to 2 x ``work_size`` pixels on a
          side, and never more than 512.  The base's box
          (``layer_boxes[0]``) is then as large as the drawing is in
          ``analyze(base, options)``, and where no extra shows, the base's
          regions are the ones it has on its own.  Only when the stack does
          not fit that limit is all of it scaled down together, just enough
          for its longer side to fill the limit; a warning then says that
          the piece is read coarser.  There is always a margin of
          background round the raster; the drawing need not fill it.

        Every picture is first read on its own, so each knows its own paper
        and its own colours.  The stack is, from the bottom: the ``under``
        extras in the order given, the base, the other extras in the order
        given.  Where an upper drawing has drawing it covers what is below;
        a rubber removes what is below and shows nothing.  A rubber is read
        like any other picture: it rubs wherever its picture has drawing,
        and that includes the paper its own outline closes off - on white
        paper and on a see-through sheet alike.

        * THE PIECE KEEPS ITS REGIONS.  While the base keeps its own
          resolution (see above), every region of ``analyze(base,
          options)`` of which no pixel is covered or rubbed out by an extra
          is in the stack with exactly the same pixels (moved by the
          raster's offset), the same colour and the same kind - whatever
          lies behind or beside it.  The regions of the base are measured
          against the base alone: none is smaller than the smallest size
          the base's own reading allows, and each keeps the kind it has
          there (what is left of a region that an extra partly covers keeps
          the kind of that region).  Regions of extras are measured against
          the whole stack, and a region of the base takes over nothing of
          an extra: a part of an extra that is too small to stay goes to a
          neighbouring region of the same extra (failing that, in the
          middle of the drawing, of another extra) or is left out - the
          base then shows again there as far as it has drawing and nothing
          was rubbed out, and the rest is background.  Ids and their order
          are those of the stack; ``base_ids`` says which is which.  When
          there would be more than 32 regions, regions of extras are given
          up before regions of the base: an extra's region is merged into a
          neighbouring region of the same extra, a part of an extra that
          touches nothing else is left out, and an extra that cannot be
          kept otherwise is left out altogether - a warning names it, and
          the stack is built as if it were not there.  (So a piece that
          fills all 32 regions by itself cannot show an item.)  In a stack
          that had to be scaled down,
          regions are measured against the whole stack and only
          ``base_ids`` is promised.
        * PAPER BETWEEN PICTURES STAYS PAPER.  A spot of the stack is
          drawing only where one of the pictures, read on its own, has
          drawing - its strokes and fills, and the paper that picture
          closes off (or nearly closes off) itself - and no rubber has
          removed it.  Nothing is closed off or bridged on the stack as a
          whole: the paper between a piece and the sword held beside it,
          or inside a ring that two pictures make only together, stays
          background however narrow its way out, also when there is none.
          So the stack never has more drawn pixels than its pictures have
          on their own; a spot rubbed out of the middle of a piece is a
          hole; and the warning about an opening treated as closed appears
          only when one of the pictures gives it when read on its own.
          No warning sentence is repeated.
          (Paper that the BASE closes off itself is the base's own area in
          the paper colour also when it is really see-through: an extra
          lying under the base does not show through it.  Paper that an
          EXTRA closes off itself and that is really see-through shows
          what lies below it; where nothing does, it is a region of that
          extra in the base's paper colour.)
        * Each region comes from one drawing only: ``region.layer`` is 0
          for the base and k for ``extras[k - 1]``.  Areas of the same
          colour from different drawings stay different regions.
        * ``layer_boxes`` has one entry for the base and one per extra: the
          box, in working pixels, of everything that drawing put on the
          raster (before covering and rubbing out), or None.  Every region
          lies inside the box of its own drawing.
        * ``base_ids`` has one entry per region of ``analyze(base,
          options)``: the id here of the base region that holds most of
          what can still be seen of it, or None when (almost) nothing can.
        * ``picture`` shows the stack: each drawing's own pixels where it
          is on top, the base's paper colour everywhere else.  Its size
          follows the same rule as for a single picture, counted in the
          base picture's own pixels: if one working pixel covers k of
          them, it has the smallest whole number of pixels per working
          pixel that is at least k (1 to 4) - so, unless the stack was
          scaled down, the same number as the base's own picture.
          ``background_color`` is the base's paper colour.
        * With no extras the result is that of ``analyze(base, options)``
          plus ``layer_boxes`` (one entry) and ``base_ids`` (every region
          as itself).
        * An extra is kept WHEREVER its placement puts it - on the base
          picture, partly on it, or wholly beside, above or below it (a
          sword held out beside the piece).  Nothing is cut off: the raster
          covers everything that was drawn.  (An item very far out, or a
          very large one, is what makes the stack too large for the limit
          above; in a stack scaled down for it, parts of the base that
          shrink below the smallest allowed region size are tidied away
          like any other speck.)
        * An extra with nothing to show - a blank picture, one completely
          covered or rubbed out, one too small at this size to leave a
          mark, a rubber with nothing under it, or one for which a piece
          with very many regions has no room - is not an error: a warning
          names its position in ``extras``, counting from 1, and the rest
          is built as if it were not there (it takes no room on the raster
          either).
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
        self.first: tuple[Reader, Located] | None = None
        """The picture as it was read on its own.  That reading settles what
        is drawing and what is paper (rule A9), also when the picture is
        looked at again more coarsely.  (Let go of once that has happened.)"""
        self.closed = 0
        """How many openings that reading treated as closed (rule G13)."""
        self.labels: np.ndarray | None = None
        self.colors: tuple[tuple[int, int, int], ...] = ()
        self.merged = False
        self.extent: tuple[float, float, float, float] | None = None
        """Box around its drawing on the canvas (left, top, right, bottom)."""
        self.mask: np.ndarray | None = None
        """Its drawing on the common grid (strokes, fills and the paper it
        closes off - all but the see-through part of that; for a rubber,
        that part too)."""
        self.hole: np.ndarray | None = None
        """For the base only, on the common grid: paper it closes off
        itself that is really see-through (None when it has none).  It is
        the base's own area all the same."""
        self.note: str | None = None
        """Set when it has nothing to show: the warning that says why."""

    def own(self) -> np.ndarray:
        """Yes/no map over its view: the pixels that are its strokes and
        fills - and the paper it closes off itself, unless that paper is
        really see-through (that part is kept apart, see ``hole`` and the
        stacking).  A rubber is the exception: it rubs wherever its picture
        has drawing, closed-off paper included, on white paper and on a
        see-through sheet alike."""
        assert self.located is not None
        view = self.located.view
        if view.clear is None or self.erase:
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


def _coarser(drawing: _Drawing, opts: SketchOptions, finest: float, kept: Raster | None = None) -> bool:
    """Look at a drawing again, no more closely than ``finest`` picture
    pixels per pixel.  This is for a drawing that is shown smaller than it
    was read: its thin lines are then averaged, not skipped.

    What is drawing and what is paper stays as the picture's own reading
    settled it (rule A9): the coarser look takes over the paper that reading
    closed off, closes nothing off itself, and has drawing only where that
    reading has.  ``kept`` (for the base) is the raster of that reading:
    with it, "where that reading has drawing" means what is left on the
    raster after tidying.

    Returns False - and leaves the drawing as it was - when nothing of it
    can be seen at that size.
    """
    assert drawing.first is not None
    reader0, first = drawing.first
    try:
        reader = Reader(drawing.image, opts, finest, reader0)
        found = reader.locate()
    except SketchEmptyError:
        return False
    view, old = found.view, first.view
    high, wide = found.drawing.shape
    paper = reader.paper(view)

    def seen_from_here(mask: np.ndarray, left: float, top: float, step_x: float, step_y: float) -> np.ndarray:
        # a yes/no map whose pixel (x, y) shows picture position
        # (left + x * step_x, top + y * step_y): how much of every pixel of
        # this view it covers
        rect = (
            (view.box[0] - left) / step_x,
            (view.box[1] - top) / step_y,
            (view.box[2] - left) / step_x,
            (view.box[3] - top) / step_y,
        )
        return coverage(mask, rect, (wide, high))

    closed_off = first.drawing & reader0.paper(old)
    drawn = ~paper
    if closed_off.any():
        drawn |= seen_from_here(closed_off, old.box[0], old.box[1], old.fx, old.fy) >= 128
    if kept is None:
        known = seen_from_here(first.drawing, old.box[0], old.box[1], old.fx, old.fy) > 0
    else:
        known = seen_from_here(kept.labels > 0, kept.ox, kept.oy, kept.sx, kept.sy) > 0
    drawn &= dilate_box(known, 1)
    before = (drawing.reader, drawing.located)
    drawing.reader = reader
    drawing.located = Located(view, drawn, first.closed, first.no_background)
    if not drawn.any() or not drawing.measure():
        drawing.reader, drawing.located = before
        drawing.measure()
        return False
    drawing.first = None  # the closer view is not needed any more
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
    if not wanted:
        silhouette = bounding_box(alone.raster.labels > 0)
        assert silhouette is not None
        return _wrap(alone, alone.notes, (silhouette,), tuple(range(1, len(alone.colors) + 1)))

    # An extra that turns out to leave no mark must not stretch the raster,
    # let alone make the piece be read coarser: the rest is built as if it
    # were not there (rule A6).  Whether it leaves a mark is known only once
    # the stack has been laid out - so such an extra is then set aside and
    # the stack is laid out again without it.
    set_aside: dict[int, str] = {}
    used: frozenset[int] = frozenset()  # rubbers that had something to rub out
    while True:
        result = _stack(alone, image, wanted, pictures, opts, set_aside, used)
        if isinstance(result, SketchAnalysis):
            return result
        set_aside, used = result


def _stack(
    alone: Alone,
    image: Image.Image,
    wanted: list[SketchLayer],
    pictures: list[Image.Image],
    opts: SketchOptions,
    set_aside: dict[int, str],
    used: frozenset[int],
) -> "SketchAnalysis | tuple[dict[int, str], frozenset[int]]":
    """Read the stack, given the base read on its own.

    Inputs
        alone      the base picture read on its own
        image      the base picture
        wanted     the checked extras (at least one), ``pictures`` their
                   loaded pictures
        opts       the checked options
        set_aside  extras (by position, counting from 1) already known to
                   leave no mark, with the warning that says so: they are
                   not looked at again and take no room on the raster
        used       rubbers (by position) already known to have had
                   something under them - possibly an extra that has been
                   set aside since

    Output
        The finished SketchAnalysis - or the pair (``set_aside`` with more
        extras added, ``used`` as known now), and the caller then asks
        again.  That happens when extras turned out to leave no mark
        although room had been made for them on the raster, and - while the
        base keeps its own resolution - whenever an extra that was laid on
        the grid is not shown after all (too small, or no room for it
        beside the piece's own regions): the base must then come out as if
        that extra were not there (rule A10).

    Errors
        SketchEmptyError when nothing is left of the stack.
    """
    count = len(alone.colors)
    silhouette = bounding_box(alone.raster.labels > 0)
    assert silhouette is not None
    canvas = image.size
    background = alone.reader.background
    side = alone.reader.side
    kept = alone.raster
    final = kept.sheet  # the base as its own reading finally used it
    whole = (  # the box on the canvas of what that reading kept of the base
        kept.ox + silhouette[0] * kept.sx,
        kept.oy + silhouette[1] * kept.sy,
        kept.ox + (silhouette[2] + 1) * kept.sx,
        kept.oy + (silhouette[3] + 1) * kept.sy,
    )
    limit = min(MAX_RASTER, STACK_GROW * opts.work_size)

    # ---- every extra on its own ----------------------------------------
    bottom = _Drawing(0, image, np.eye(3), 1.0)
    bottom.reader = alone.reader
    bottom.located = Located(final.token[0], final.drawing, int(final.token[2]), alone.located.no_background)
    bottom.first = (bottom.reader, bottom.located)
    bottom.measure()
    items = []
    for number, (layer, picture) in enumerate(zip(wanted, pictures), start=1):
        matrix, step = _placing(layer, picture.size, canvas)
        item = _Drawing(number, picture, matrix, step, bool(layer.under), bool(layer.erase))
        items.append(item)
        if number in set_aside:
            item.note = set_aside[number]
            continue
        try:
            item.reader = Reader(picture, opts)
            item.located = item.reader.locate()
        except SketchEmptyError:
            item.note = NOTE_BLANK.format(n=number)
            continue
        item.first = (item.reader, item.located)
        item.closed = int(item.located.closed)
        if not item.measure():
            item.note = NOTE_BLANK.format(n=number)

    # ---- the working grid of the stack (rule A8) --------------------------
    # The base keeps the working pixels of its own reading; the grid grows by
    # whole pixels to hold whatever the extras draw beyond it.
    assert bottom.extent is not None
    high0, wide0 = kept.labels.shape

    def lay_out(beyond: list[tuple[float, float, float, float]]):
        """Choose the working grid for the base and these boxes on the
        canvas.  Returns (frame, shrink, pitch_x, pitch_y, wide, high,
        start_x, start_y): ``frame`` = (c0, r0, c1, r1) in working pixels of
        the base's own raster when everything fits at the base's own
        resolution, else None and ``shrink`` says how much smaller the
        stack is made; pitch = canvas pixels per working pixel; the grid is
        ``wide`` x ``high`` and begins at canvas position (start_x, start_y)."""
        # first choice: the base's own raster, made larger where needed; if
        # that is a little too large, the same with the narrowest margin
        # there may be
        for c0, r0, c1, r1, margin in (
            (0, 0, wide0, high0, MARGIN),
            (silhouette[0] - 1, silhouette[1] - 1, silhouette[2] + 2, silhouette[3] + 2, 1),
        ):
            for e in beyond:
                c0 = min(c0, int(math.floor((e[0] - kept.ox) / kept.sx + 1e-6)) - margin)
                r0 = min(r0, int(math.floor((e[1] - kept.oy) / kept.sy + 1e-6)) - margin)
                c1 = max(c1, int(math.ceil((e[2] - kept.ox) / kept.sx - 1e-6)) + margin)
                r1 = max(r1, int(math.ceil((e[3] - kept.oy) / kept.sy - 1e-6)) + margin)
            c1, r1 = max(c1, c0 + MIN_RASTER), max(r1, r0 + MIN_RASTER)
            if c1 - c0 <= limit and r1 - r0 <= limit:
                return ((c0, r0, c1, r1), 1.0, kept.sx, kept.sy, c1 - c0, r1 - r0,
                        kept.ox + c0 * kept.sx, kept.oy + r0 * kept.sy)
        # it does not fit: the whole stack is made smaller together, just
        # enough for its longer side to fill the largest raster allowed
        reach = (
            min([whole[0]] + [e[0] for e in beyond]),
            min([whole[1]] + [e[1] for e in beyond]),
            max([whole[2]] + [e[2] for e in beyond]),
            max([whole[3]] + [e[3] for e in beyond]),
        )
        room = limit - 2 * MARGIN
        shrink = max(
            1.0,
            (reach[2] - reach[0]) / (kept.sx * room),
            (reach[3] - reach[1]) / (kept.sy * room),
        )
        pitch_x, pitch_y = kept.sx * shrink, kept.sy * shrink
        cols = max(1, min(room, int(math.ceil((reach[2] - reach[0]) / pitch_x - 1e-6))))
        rows = max(1, min(room, int(math.ceil((reach[3] - reach[1]) / pitch_y - 1e-6))))
        wide, high = max(cols + 2 * MARGIN, MIN_RASTER), max(rows + 2 * MARGIN, MIN_RASTER)
        return (None, shrink, pitch_x, pitch_y, wide, high,
                (reach[0] + reach[2]) / 2.0 - wide * pitch_x / 2.0,
                (reach[1] + reach[3]) / 2.0 - high * pitch_y / 2.0)

    layout = lay_out([d.extent for d in items if d.note is None and not d.erase])
    frame, shrink, pitch_x, pitch_y, wide, high, start_x, start_y = layout
    if frame is not None:
        c0, r0, c1, r1 = frame

    def made_room_in_vain() -> tuple[dict[int, str], frozenset[int]] | None:
        """Room was made on the grid for an extra that leaves no mark after
        all: returns what ``_stack`` is to be asked again with - every such
        extra added to ``set_aside`` - or None when there is none."""
        lost = [d for d in items if d.note is not None and d.extent is not None and not d.erase]
        if not lost:
            return None
        rest = [d.extent for d in items if d.note is None and not d.erase and d.extent is not None]
        without = lay_out(rest)
        if without == layout:
            return None
        more = {d.number: d.note for d in lost if lay_out(rest + [d.extent]) != without}
        if not more:
            return None
        rubbers = {d.number for d in items if d.erase and d.mask is not None and d.note is None}
        return {**set_aside, **more}, used | rubbers

    # every working pixel is examined as sub x sub grid pixels: as many as
    # the finest drawing can use, within what is quick to work on
    placed = [d for d in items if d.note is None]
    finest = min([bottom.pitch()] + [d.pitch() for d in placed])
    sub = int(math.ceil(min(pitch_x, pitch_y) / finest - 1e-6))
    sub = max(1, min(sub, _FINER, int(_GRID // max(wide, high))))
    step_x, step_y = pitch_x / sub, pitch_y / sub  # canvas pixels per grid pixel
    grid_w, grid_h = wide * sub, high * sub
    to_grid = shift_scale(1.0 / step_x, -start_x / step_x, 1.0 / step_y, -start_y / step_y)

    # a drawing shown smaller than it was read is looked at again, no more
    # finely than the grid - so that its thin lines are averaged, not
    # skipped.  (Not the base while it keeps its own resolution: its own
    # reading stands.)
    if frame is None and bottom.pitch() < 0.999 * min(step_x, step_y):
        _coarser(bottom, opts, max(step_x, step_y), kept)
    for item in placed:
        if item.pitch() < 0.999 * min(step_x, step_y):
            if not _coarser(item, opts, max(step_x, step_y) / item.step):
                item.note = NOTE_TINY.format(n=item.number)
    again = made_room_in_vain()
    if again is not None:
        return again
    placed = [d for d in placed if d.note is None]
    assert bottom.located is not None and bottom.reader is not None

    # ---- colours, and every drawing laid on the grid ---------------------
    if bottom.reader is alone.reader:
        bottom.labels = final.labels
        bottom.colors = final.shades[: final.count]
        bottom.merged = bool(final.token[1])
    else:
        palette = bottom.reader.colours(bottom.located.view, bottom.located.drawing)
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
    owner = np.full(shape, -1, dtype=np.int8)  # whose strokes and fills show
    code = np.full(shape, NONE, dtype=np.uint8)
    hollow = np.full(shape, -1, dtype=np.int8)  # whose own closed-off, see-through paper lies here
    disturbed = np.zeros(shape, dtype=bool)  # where something lies above the base
    rubbed = None  # where a rubber has drawing
    # working pixels that ONE drawing on its own covers at least half of
    half_alone = np.zeros((high, wide), dtype=bool) if sub > 1 else None
    above = False
    for drawing in order:
        drawing.mask = np.zeros(shape, dtype=bool)
        drawing.hole = None
        assert drawing.extent is not None and drawing.located is not None
        window = _window(drawing.extent, to_grid, shape)
        if window is not None:
            g0, h0, g1, h1 = window
            from_grid = np.linalg.inv(to_grid @ drawing.view_to_canvas())
            values, ok = sample(drawing.own(), from_grid, window)
            part = values & ok
            drawing.mask[h0:h1, g0:g1] = part
            if drawing.erase:
                if drawing.number not in used and not (
                    (owner[h0:h1, g0:g1][part] >= 0).any() or (hollow[h0:h1, g0:g1][part] >= 0).any()
                ):
                    drawing.note = NOTE_NO_RUB.format(n=drawing.number)
                owner[h0:h1, g0:g1][part] = -1
                hollow[h0:h1, g0:g1][part] = -1
                rubbed = drawing.mask if rubbed is None else rubbed | drawing.mask
            else:
                assert drawing.labels is not None
                offsets[drawing.number] = len(entries)
                entries.extend((drawing.number, i) for i in range(len(drawing.colors)))
                numbers, _ = sample(drawing.labels, from_grid, window)
                owner[h0:h1, g0:g1][part] = drawing.number
                code[h0:h1, g0:g1][part] = (numbers[part].astype(np.int64) + offsets[drawing.number]).astype(np.uint8)
                gap = None
                clear = drawing.located.view.clear
                if clear is not None:
                    # paper this drawing closes off itself, but really
                    # see-through
                    values, ok = sample(drawing.located.drawing & clear, from_grid, window)
                    gap = values & ok
                    if not gap.any():
                        gap = None
                    elif drawing is bottom:
                        # the base's: it is the base's own area, as when the
                        # base is read on its own - an extra lying under the
                        # base does not show through it (rule A10)
                        owner[h0:h1, g0:g1][gap] = -1
                        code[h0:h1, g0:g1][gap] = NONE
                        hollow[h0:h1, g0:g1][gap] = 0
                        drawing.hole = np.zeros(shape, dtype=bool)
                        drawing.hole[h0:h1, g0:g1] = gap
                    else:
                        # an extra's: what lies below shows there - strokes,
                        # fills, or paper a lower drawing closes off itself -
                        # and where nothing does it is this drawing's own
                        free = hollow[h0:h1, g0:g1] < 0
                        hollow[h0:h1, g0:g1][gap & free] = drawing.number
                if half_alone is not None:
                    # (looked at over the whole working pixels the window touches)
                    a0, b0 = (g0 // sub) * sub, (h0 // sub) * sub
                    a1, b1 = -(-g1 // sub) * sub, -(-h1 // sub) * sub
                    everything = drawing.mask[b0:b1, a0:a1]
                    if gap is not None:
                        everything = everything.copy()
                        everything[h0 - b0 : h1 - b0, g0 - a0 : g1 - a0] |= gap
                    half_alone[b0 // sub : b1 // sub, a0 // sub : a1 // sub] |= block_sum(everything, sub) * 2 >= sub * sub
        elif drawing.erase and drawing.number not in used:
            drawing.note = NOTE_NO_RUB.format(n=drawing.number)
        if above:
            disturbed |= drawing.mask
        if drawing is bottom:
            above = True

    # Rule A9: a spot of the stack is drawing only where one of the pictures
    # has drawing of its own - its strokes and fills, or paper it closes off
    # itself - and no rubber has removed it.
    ink = owner >= 0
    pocket = ~ink & (hollow >= 0)
    shown = np.where(pocket, hollow, owner)  # whose drawing each grid pixel shows; -1 = paper
    del hollow
    if not (shown >= 0).any():
        raise SketchEmptyError("nothing is left of the drawing: the whole stack was rubbed out")
    for item in placed:
        if not item.erase and item.note is None and not (shown == item.number).any():
            item.note = NOTE_COVERED.format(n=item.number)

    extra_notes = []
    for item in items:
        if item.note is not None:
            extra_notes.append(item.note)
        elif item.located is not None and item.located.no_background and not item.erase:
            extra_notes.append(NOTE_EXTRA_FULL.format(n=item.number))

    assert bottom.mask is not None
    base_own = bottom.mask if bottom.hole is None else bottom.mask | bottom.hole
    changed = shown != np.where(base_own, 0, -1)  # where the stack differs from the base by itself
    if not changed.any():
        # no extra changes anything that can be seen: the stack IS the base
        boxes: list[tuple[int, int, int, int] | None] = [silhouette]
        for item in items:
            boxes.append(None if item.mask is None else _box_on(item.mask, alone.raster, start_x, step_x, start_y, step_y))
        return _wrap(alone, alone.notes + tuple(extra_notes), tuple(boxes), tuple(range(1, count + 1)))

    # ---- the stack as one drawing ----------------------------------------
    # What is drawing and what is paper is settled by now, picture by
    # picture.  Nothing is bridged or closed off on the stack as a whole:
    # paper that the pictures surround only together stays paper.
    # Only the colours that can still be seen keep a number.
    seen = np.unique(code[ink]).astype(np.int64)
    renumber = np.full(256, NONE, dtype=np.uint8)
    renumber[seen] = np.arange(seen.size, dtype=np.uint8)
    labels = renumber[code]
    by_number = {0: bottom, **{d.number: d for d in placed}}
    groups = [entries[int(c)][0] for c in seen]
    shades = [by_number[entries[int(c)][0]].colors[entries[int(c)][1]] for c in seen]
    slot_of: dict[tuple[int, int], int] = {entries[int(c)]: i for i, c in enumerate(seen)}

    def number_of(number: int, colour: int) -> int:
        """The stack's colour number for colour ``colour`` of drawing ``number``."""
        key = (number, colour)
        if key not in slot_of:
            slot_of[key] = len(shades)
            shades.append(by_number[number].colors[colour])
            groups.append(number)
        return slot_of[key]

    def pocket_number(number: int) -> int:
        """The stack's colour number for paper that drawing ``number``
        closes off itself: as when it is read on its own, a paper-like
        colour it already has, or else the paper colour."""
        own_colors = by_number[number].colors
        slot, with_paper = paper_slot(own_colors, background, opts)
        if slot < len(own_colors):
            return number_of(number, slot)
        key = (number, -1)
        if key not in slot_of:
            slot_of[key] = len(shades)
            shades.append(with_paper[slot])
            groups.append(number)
        return slot_of[key]

    if pocket.any():
        for number in np.unique(shown[pocket]).tolist():
            labels[pocket & (shown == number)] = pocket_number(int(number))
    spare = pocket_number(0)
    # paper that scaling shuts within ONE drawing goes to that drawing, as
    # it does when the drawing is read on its own - never where a rubber was
    papers = {0: spare}
    for item in placed:
        if not item.erase and item.note is None:
            papers[item.number] = pocket_number(item.number)

    def blocks(flags: np.ndarray) -> np.ndarray:
        """Per working pixel: is any of its grid pixels flagged?"""
        return flags.reshape(high, sub, wide, sub).any(axis=(1, 3))

    barred = None if rubbed is None else blocks(rubbed)

    settle = None
    base_cells = None  # the base's own reading on the stack's working grid (rule A10)
    kind_of: dict[int, RegionKind] = {}  # ... and colour number -> kind
    least = None
    if frame is not None:
        # The base at its own resolution: wherever the base is what shows, a
        # working pixel is what the base's own reading made of it - and the
        # base has drawing nowhere else.
        # Every region of that reading gets a number of its own, so that it
        # stays the region it was: two areas of one colour that touch
        # without being one region there are not run together here.  And a
        # region of which every pixel is still the base's stays exactly as
        # it is, with the kind it has there (rule A10).
        lookup = np.full(count + 1, -1, dtype=np.int64)
        sizes = np.bincount(kept.labels.ravel(), minlength=count + 1)
        for region_id, colour in enumerate(alone.colors, start=1):
            lookup[region_id] = len(shades)
            kind_of[len(shades)] = alone.kinds[region_id - 1]
            shades.append(colour)
            groups.append(0)
        # the smallest size of a region of the base: counted against the
        # base alone, as when it is read on its own
        least = max(4.0, opts.min_region_fraction * float(sizes[1:].sum()))
        own = np.full((high, wide), -1, dtype=np.int64)
        a0, b0, a1, b1 = max(0, c0), max(0, r0), min(wide0, c1), min(high0, r1)  # its raster, inside the frame
        own[b0 - r0 : b1 - r0, a0 - c0 : a1 - c0] = lookup[kept.labels[b0:b1, a0:a1]]
        base_cells = own

        untouched = ~blocks(changed)
        covered = blocks(disturbed)
        of_base = np.array([number == 0 for number in groups])

        def settle(cells: np.ndarray) -> np.ndarray:
            # untouched: nothing of any extra in this working pixel - it is
            # the base's own, paper included.  Otherwise the base's own
            # reading still stands wherever nothing lies above the base, and
            # wherever the base is what the vote found on top.  Where that
            # reading has no drawing, the base has none here either.
            from_base = (cells >= 0) & of_base[np.maximum(cells, 0)]
            use = (own >= 0) & (~covered | from_base)
            use |= untouched
            return np.where(use, own, np.where(from_base, -1, cells))

    sheet = Sheet(
        drawing=shown >= 0,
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
    raster = to_frame(sheet, sub, opts.min_region_fraction, settle, half_alone, papers, barred, base_cells, least)
    if raster is None:
        raise SketchEmptyError("nothing is left of the drawing: what remains after rubbing out is too little to show")
    colors = [sheet.shades[i] for i in raster.numbers]
    layers = [sheet.groups[i] for i in raster.numbers]  # type: ignore[index]

    present = set(layers)
    # extras that lost a part because the stack had too many regions - and
    # whether such a part touched anything else (rule A10)
    crowded = dict(raster.crowded)
    dropped: dict[int, str] = {}  # extras that were laid on the grid and are not shown after all
    for item in placed:
        if item.erase or item.note is not None:
            continue
        if crowded.get(item.number, False) or (item.number in crowded and item.number not in present):
            # no room for it: a part of it that lay on or against something
            # else had to go, or all of it
            item.note = NOTE_CROWDED.format(n=item.number, limit=MAX_REGIONS)
        elif item.number not in present:
            item.note = NOTE_TINY.format(n=item.number)
        else:
            continue
        extra_notes.append(item.note)
        dropped[item.number] = item.note

    again = made_room_in_vain()
    if frame is not None and dropped:
        # While the base keeps its own regions (rule A10), an extra that is
        # not shown after all must not have changed anything: the stack is
        # built again without it.
        if again is None:
            again = (dict(set_aside), used | {d.number for d in items if d.erase and d.mask is not None and d.note is None})
        return {**again[0], **dropped}, again[1]
    if again is not None:
        return again
    extra_notes.sort(key=lambda text: int(text.split()[1].rstrip(":")))

    # the kinds: a region of the base keeps the kind it has when the base is
    # read on its own (rule A10); everything else is judged on the stack
    given = [kind_of.get(number) for number in raster.numbers] if kind_of else None
    kinds = classify(raster.labels, colors, papery(colors, background, opts), given)

    notes: list[str] = []
    if alone.located.no_background:
        notes.append(NOTE_NO_BACKGROUND)
    small = enlarged_note(kept, max(1, int(round(side / shrink))))
    if small:
        notes.append(small)
    if bottom.merged or any(d.merged for d in placed):
        notes.append(NOTE_MERGED.format(limit=opts.max_colors))
    # an opening treated as closed: only when one of the pictures, read on
    # its own, reports it (rule A9) - the stack closes none of its own
    closed = NOTE_CLOSED in alone.notes
    if not closed:
        quiet = opts.model_copy(update={"keep_picture": False})
        for item in placed:
            if item.closed:
                if NOTE_CLOSED in read_picture(Reader(item.image, quiet)).notes:
                    closed = True
                    break
    if closed:
        notes.append(NOTE_CLOSED)
    if frame is None:
        notes.append(NOTE_COARSER.format(limit=limit))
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
        # base picture's own).  While the base keeps its own resolution the
        # picture keeps the scale of the base's own picture.
        if frame is not None and alone.picture is not None:
            scale = alone.picture.shape[0] // kept.labels.shape[0]
        else:
            scale = picture_scale(max(pitch_x, pitch_y))
        picture = _stack_picture(order, raster, to_grid, background, scale)

    return SketchAnalysis.from_labels(
        raster.labels,
        colors,
        kinds,
        background,
        _once(notes),
        layers=layers,
        picture=picture,
        layer_boxes=boxes,
        base_ids=base_ids,
    )


def _once(notes) -> tuple[str, ...]:
    """The warnings in their order, every sentence once (rule A9: a stack
    does not repeat a warning that several of its pictures give)."""
    return tuple(dict.fromkeys(notes))


def _wrap(alone: Alone, notes, boxes, base_ids) -> SketchAnalysis:
    """The base read on its own, with the stack's bookkeeping added."""
    return SketchAnalysis.from_labels(
        alone.raster.labels,
        alone.colors,
        alone.kinds,
        alone.reader.background,
        _once(notes),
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
    base's paper colour wherever nothing is drawn at all.  Paper that the
    base closes off itself is the base's own area also when it is really
    see-through: it shows the paper colour, not an extra lying under the
    base.
    """
    high, wide = raster.labels.shape
    out = np.empty((high * scale, wide * scale, 3), dtype=np.uint8)
    out[:, :] = background
    to_canvas = shift_scale(raster.sx / scale, raster.ox, raster.sy / scale, raster.oy)
    to_picture = np.linalg.inv(to_grid @ to_canvas)  # a grid position -> its place in the kept picture

    def seen(mask: np.ndarray | None) -> tuple[int, int, int, int, np.ndarray] | None:
        """Where a map on the common grid lands in the kept picture: the
        window (col_min, row_min, col_end, row_end) and the yes/no map over
        it - or None when it lands nowhere."""
        spot = None if mask is None else bounding_box(mask)
        if spot is None:
            return None
        # only the part of the picture this map can reach is looked at
        xs, ys = points(to_picture, np.array([spot[0], spot[2] + 1.0]), np.array([spot[1], spot[3] + 1.0]))
        w0, w1 = max(0, int(math.floor(float(xs.min()))) - 1), min(wide * scale, int(math.ceil(float(xs.max()))) + 1)
        h0, h1 = max(0, int(math.floor(float(ys.min()))) - 1), min(high * scale, int(math.ceil(float(ys.max()))) + 1)
        if w1 <= w0 or h1 <= h0:
            return None
        values, ok = sample(mask, to_grid @ to_canvas, (w0, h0, w1, h1))
        there = values & ok
        found = bounding_box(there)
        if found is None:
            return None
        return (
            w0 + found[0],
            h0 + found[1],
            w0 + found[2] + 1,
            h0 + found[3] + 1,
            there[found[1] : found[3] + 1, found[0] : found[2] + 1],
        )

    for drawing in order:
        closed_off = seen(drawing.hole)
        if closed_off is not None:
            c0, r0, c1, r1, there = closed_off
            out[r0:r1, c0:c1][there] = background
        place = seen(drawing.mask)
        if place is None:
            continue
        c0, r0, c1, r1, there = place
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
