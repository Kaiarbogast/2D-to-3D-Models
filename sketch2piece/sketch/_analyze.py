"""The sketch module's reading of ONE picture: ``analyze`` (private file).

Order of work
    1. read and check the picture                         (_loading)
    2. find the paper colour and separate drawing/paper   (_reading, _paper,
       _pockets)
    3. reduce the drawing to a few flat colours           (_palette)
    4. crop and scale it onto the working grid, number    (_raster, _fit,
       the colour areas, tidy specks away                  _regions)
    5. give every region its kind                         (_regions)
    6. cut the player's own picture to match              (_picture)

Step 4 is repeated when tidying removed something at the rim of the
drawing, so that what is left always fills the grid.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np

from contracts.sketch import (
    RegionKind,
    SketchAnalysis,
    SketchEmptyError,
    SketchInputError,
    SketchOptions,
    SketchSource,
)

from ._loading import load_picture
from ._picture import cut_out, over_paper
from ._raster import Raster, Sheet, paper_slot, picture_scale, to_raster
from ._reading import Located, Reader
from ._regions import classify

__all__ = ["analyze"]

NOTE_NO_BACKGROUND = (
    "no background could be found, the whole picture was used as the drawing "
    "(no pixel on the picture's border has the paper colour)"
)
NOTE_ENLARGED = (
    "the picture was very small and has been enlarged "
    "(the drawing is only about {size} pixels across, so its edges will look blocky)"
)
NOTE_MERGED = (
    "several colours were merged because of max_colors "
    "(the drawing has more than {limit} clearly different colours)"
)
NOTE_CLOSED = (
    "an opening in an outline was treated as closed "
    "(the outline does not quite join up; the area inside it was taken as part of the "
    "drawing, and nothing was drawn in to shut the opening)"
)


def analyze(source: SketchSource, options: SketchOptions | None = None) -> SketchAnalysis:
    """Turn a picture of a rough colour sketch into numbered colour regions.

    The picture is only READ.  Nothing is tidied, recoloured or filled in.

    Inputs
        source   the picture, as one of
                 * a path (``str`` or ``os.PathLike``) to a PNG, JPEG, BMP,
                   GIF or WebP file
                 * the bytes of such a file (``bytes`` / ``bytearray``)
                 * a numpy ``uint8`` array shaped (H, W) grey, (H, W, 3) RGB
                   or (H, W, 4) RGBA
        options  a ``SketchOptions``, or None for the defaults

    Output
        A ``SketchAnalysis`` (see ``contracts/sketch.py``): the drawing
        cropped to what was drawn, scaled so its longer side fills
        ``options.work_size`` (two background pixels are kept on every
        side), and split into at most 32 regions numbered largest first.
        Region colours come from at most ``options.max_colors`` flat
        colours; regions that had the same flat colour carry exactly the
        same colour.  ``background_color`` is the paper colour that was
        used (plain white for a see-through picture when no colour was
        given).  The same input always gives the same output.

        Paper the drawing closes off is part of the drawing (a region of the
        paper's colour).  So is paper the drawing ALMOST closes off - an
        outline that does not quite join up - when the opening is small for
        the area behind it (``options.gap_ratio``; 0 switches this off) or
        is a hairline break of a few working pixels
        (``options.close_gaps_px``).  Nothing is drawn in to shut such an
        opening; a warning reports it whenever an area big enough to become
        a region was taken in this way.  (With ``gap_ratio`` 0 hairline
        breaks are still bridged, without the warning - as they were before
        that option existed.)

        Every region carries a kind, decided the same way at every working
        size.  OUTLINE is line art: a stroke (at least three times longer
        than it is thick) that is dark, or - in any other colour - is drawn
        round or across something, with at least a third of its edge
        against solid shapes.  DETAIL is a small mark (under 15 % of the
        drawing) lying within one other region when outline strokes are
        looked through.  FILL is everything else; at least one region is
        FILL.  What each region lies ``inside`` is worked out by the
        contract from the region map and the outlines.

        ``picture`` holds the player's own picture for the same crop: the
        original pixels, resized to a whole number (1 to 4) of picture
        pixels per working pixel, with the paper colour wherever the
        original is see-through or ends.  The number is chosen so that the
        drawing is never made smaller than it was drawn, as far as 4
        allows: if one working pixel covers k pixels of the original, it is
        the smallest whole number that is at least k (1 for a drawing that
        was not reduced, 4 for one reduced 3.3 times; a k within a hair of
        a whole number counts as that number).  Its colours are not
        reduced, cleaned or changed.  With ``options.keep_picture`` False
        it is None and everything else is the same.

        Unusual things are reported in ``warnings`` (never raised): no
        background found, a very small picture that had to be enlarged,
        colours merged because of ``max_colors``, an opening in an outline
        treated as closed.

    Errors
        SketchInputError  ``source`` is None, an unsupported type, empty
                          text or bytes, a path that does not exist or is a
                          folder, a file that is not a readable picture or
                          is over 50 MB, an array of the wrong shape or
                          dtype, a picture with a zero side or more than
                          64 megapixels; ``options`` is neither None nor a
                          SketchOptions.  Any internal failure (for example
                          running out of memory) is reported this way too.
        SketchEmptyError  the picture is one flat colour or completely
                          see-through, or fewer than 16 pixels of the
                          original picture were drawn on.

    Nothing else is raised, whatever is passed in.  The source is never
    modified and nothing is written to disk.
    """
    return guarded(lambda: finish(read_alone(source, options)))


def guarded(work: Callable[[], SketchAnalysis]) -> SketchAnalysis:
    """Run ``work`` so that only the module's two errors can come out of it:
    anything unexpected (for example running out of memory) is reported as a
    SketchInputError."""
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            return work()
    except (SketchInputError, SketchEmptyError):
        raise
    except Exception as exc:
        detail = str(exc).strip().splitlines()[0][:200] if str(exc).strip() else ""
        raise SketchInputError(
            f"the picture could not be analysed ({type(exc).__name__}{': ' + detail if detail else ''})"
        ) from exc


def checked_options(options: object) -> SketchOptions:
    """Return the options to work with (the defaults for None).

    Raises SketchInputError when ``options`` is neither None nor a
    SketchOptions, or holds values the contract does not allow.
    """
    if options is None:
        return SketchOptions()
    if not isinstance(options, SketchOptions):
        raise SketchInputError(
            f"options must be a SketchOptions or None, got {type(options).__name__}"
        )
    try:
        return SketchOptions.model_validate(options.model_dump())
    except Exception as exc:
        detail = " ".join(str(exc).split())[:200]
        raise SketchInputError(f"options holds values that are not allowed ({detail})") from None


@dataclass(frozen=True)
class Alone:
    """One picture read on its own - everything a SketchAnalysis is made of."""

    reader: Reader
    located: Located
    """The drawing as first found (before any tidying)."""
    first: Sheet
    """Its colours as first found, over the same view as ``located``."""
    raster: Raster
    colors: tuple[tuple[int, int, int], ...]
    kinds: tuple[RegionKind, ...]
    notes: tuple[str, ...]
    picture: np.ndarray | None


def read_alone(source: object, options: object) -> Alone:
    """Check the options and the picture and read the picture on its own."""
    opts = checked_options(options)
    return read_picture(Reader(load_picture(source), opts))


def read_picture(reader: Reader) -> Alone:
    """Steps 2-6 of the order of work, for the picture a Reader holds."""
    opts = reader.opts
    background = reader.background
    located = reader.locate()

    def sheet_of(view, drawing, closed) -> Sheet:
        palette = reader.colours(view, drawing)
        slot, shades = paper_slot(palette.colors, background, opts)
        return Sheet(
            drawing=drawing,
            labels=palette.labels,
            count=len(palette.colors),
            shades=shades,
            paper=slot,
            groups=None,
            left=float(view.box[0]),
            top=float(view.box[1]),
            fx=view.fx,
            fy=view.fy,
            token=(view, palette.merged, closed),
        )

    def closer_look(sheet: Sheet, kept: np.ndarray) -> Sheet | None:
        # tidying removed something at the rim: if the picture allows, look
        # more closely at what is left
        box = reader.zoom(sheet.token[0], kept)
        if box is None:
            return None
        view = reader.look(box)
        drawing, _, closed = reader.find(view)
        if drawing is None:
            return None
        return sheet_of(view, drawing, closed)

    first = sheet_of(located.view, located.drawing, located.closed)
    raster = to_raster(first, reader.side, opts.min_region_fraction, closer_look)
    colors = tuple(raster.sheet.shades[i] for i in raster.numbers)
    kinds = classify(raster.labels, list(colors), papery(colors, background, opts))

    notes: list[str] = []
    if located.no_background:
        notes.append(NOTE_NO_BACKGROUND)
    small = enlarged_note(raster, reader.side)
    if small:
        notes.append(small)
    _, merged, closed = raster.sheet.token
    if merged:
        notes.append(NOTE_MERGED.format(limit=opts.max_colors))
    if closed:
        notes.append(NOTE_CLOSED)

    picture = None
    if opts.keep_picture:
        scale = kept_scale(reader, raster, raster.sheet.token[0].fx, raster.sheet.token[0].fy)
        high, wide = raster.labels.shape
        picture = np.empty((high * scale, wide * scale, 3), dtype=np.uint8)
        picture[:, :] = background
        rect = (raster.ox, raster.oy, raster.ox + wide * raster.sx, raster.oy + high * raster.sy)
        found = cut_out(reader.image, rect, (wide * scale, high * scale))
        if found is not None:
            (c0, r0, c1, r1), pixels = found
            picture[r0:r1, c0:c1] = over_paper(pixels, background)
    return Alone(reader, located, first, raster, colors, tuple(kinds), tuple(notes), picture)


def kept_scale(reader: Reader, raster: Raster, fx: float, fy: float) -> int:
    """Picture pixels to keep per working pixel (rule G12) for a picture
    read on its own.

    The rule goes by how many pixels of the original one working pixel
    covers: the size of the drawing in the original picture divided by the
    working pixels it was scaled onto.  A large picture was examined shrunk,
    which leaves that size uncertain (too large, if anything) by a pixel or
    two of the shrunk view (``fx``, ``fy`` = picture pixels per view pixel);
    if that makes a difference to the answer, the drawing is measured again
    on the picture at full size.
    """
    span = float(raster.span)
    shown = raster.shown
    slack = 2.0 * max(fx, fy) if max(fx, fy) > 1.0 else 0.0
    if slack and picture_scale((shown - slack) / span) != picture_scale(shown / span):
        exact = reader.measure(raster.shown_box)
        if exact is not None:
            shown = min(shown, exact)
    return picture_scale(shown / span)


def papery(colors, background, opts: SketchOptions) -> list[bool]:
    """For every region colour: is it (within the tolerance) the paper's?"""
    limit = opts.background_tolerance**2
    return [sum((c[i] - background[i]) ** 2 for i in range(3)) <= limit for c in colors]


def enlarged_note(raster: Raster, side: int) -> str | None:
    """The "very small picture" warning, if it applies."""
    across = raster.across
    if across < side and (across < 32 or across * 4 <= side):
        return NOTE_ENLARGED.format(size=max(1, int(round(across))))
    return None


def finish(alone: Alone) -> SketchAnalysis:
    """Wrap a picture read on its own as the contract's SketchAnalysis."""
    return SketchAnalysis.from_labels(
        alone.raster.labels,
        alone.colors,
        alone.kinds,
        alone.reader.background,
        alone.notes,
        picture=alone.picture,
    )
