"""The sketch module's one public function, ``analyze`` (private file).

Order of work
    1. read and check the picture                         (_loading)
    2. find the paper colour and separate drawing/paper   (_paper)
    3. reduce the drawing to a few flat colours           (_palette)
    4. crop and scale it onto the working grid            (_fit)
    5. number the colour areas, tidy specks, give kinds   (_regions)

Steps 4-5 are repeated when tidying removed something at the rim of the
drawing, so that what is left always fills the grid.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from PIL import Image

from contracts.sketch import (
    MIN_RASTER,
    SketchAnalysis,
    SketchEmptyError,
    SketchInputError,
    SketchOptions,
    SketchSource,
)

from ._fit import fill_pockets, fit_to_grid
from ._grid import bounding_box
from ._loading import ALPHA_CUT, View, load_picture, make_view, scan_ink
from ._palette import Palette, build_palette
from ._paper import choose_background, drawing_map, even_out, fit_lighting, paper_map
from ._regions import Segmentation, classify, rescue, segment

__all__ = ["analyze"]

_ANALYSIS_SIDE = 1024
"""Pictures (or the part holding the drawing) are shrunk to at most this
many pixels on the longer side before they are examined."""

_MIN_DRAWN = 16
"""Fewer drawn pixels than this (in the original picture) = nothing drawn."""

_MARGIN = 2
"""Background pixels kept around the drawing on the working grid."""

_ROUNDS = 6

_NOTE_NO_BACKGROUND = (
    "no background could be found, the whole picture was used as the drawing "
    "(no pixel on the picture's border has the paper colour)"
)
_NOTE_ENLARGED = (
    "the picture was very small and has been enlarged "
    "(the drawing is only about {size} pixels across, so its edges will look blocky)"
)
_NOTE_MERGED = (
    "several colours were merged because of max_colors "
    "(the drawing has more than {limit} clearly different colours)"
)


def analyze(source: SketchSource, options: SketchOptions | None = None) -> SketchAnalysis:
    """Turn a picture of a rough colour sketch into numbered colour regions.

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

        Every region carries a kind, decided the same way at every working
        size: OUTLINE for dark line art (a dark region at least three times
        longer than its thickest part), DETAIL for a small mark (under 15 %
        of the drawing) lying within one other region when outline strokes
        are looked through, FILL for everything else.  At least one region
        is FILL.  What each region lies ``inside`` is worked out by the
        contract from the region map and the outlines.

        Unusual things are reported in ``warnings`` (never raised): no
        background found, a very small picture that had to be enlarged,
        colours merged because of ``max_colors``.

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
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            return _run(source, options)
    except (SketchInputError, SketchEmptyError):
        raise
    except Exception as exc:
        detail = str(exc).strip().splitlines()[0][:200] if str(exc).strip() else ""
        raise SketchInputError(
            f"the picture could not be analysed ({type(exc).__name__}{': ' + detail if detail else ''})"
        ) from exc


def _checked_options(options: object) -> SketchOptions:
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


def _zoom(
    image: Image.Image, view: View, drawing: np.ndarray, side: int
) -> tuple[int, int, int, int] | None:
    """The rectangle of the picture (left, top, right, bottom) worth looking
    at more closely: just the drawing, if the current view was shrunk and a
    closer look would really show more detail.  Otherwise None."""
    if not view.shrunk:
        return None
    box = bounding_box(drawing)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    if max(x1 - x0 + 1, y1 - y0 + 1) >= 4 * side:
        return None  # already four picture samples per working pixel
    pad = int(math.ceil(2 * max(view.fx, view.fy))) + 2
    width, height = image.size
    left = max(0, view.box[0] + int(math.floor(x0 * view.fx)) - pad)
    top = max(0, view.box[1] + int(math.floor(y0 * view.fy)) - pad)
    right = min(width, view.box[0] + int(math.ceil((x1 + 1) * view.fx)) + pad)
    bottom = min(height, view.box[1] + int(math.ceil((y1 + 1) * view.fy)) + pad)
    if right <= left or bottom <= top:
        return None
    new_factor = max(1.0, max(right - left, bottom - top) / float(_ANALYSIS_SIDE))
    if new_factor > 0.75 * max(view.fx, view.fy):
        return None
    return left, top, right, bottom


def _run(source: object, options: object) -> SketchAnalysis:
    opts = _checked_options(options)
    image = load_picture(source)
    width, height = image.size

    extrema = image.getextrema()
    if isinstance(extrema[0], (int, float)):  # single-band picture
        extrema = (extrema,)
    if image.mode == "RGBA" and extrema[3][1] < ALPHA_CUT:
        raise SketchEmptyError("the picture is completely see-through: nothing is drawn on it")
    if all(lo == hi for lo, hi in extrema):
        raise SketchEmptyError("the picture is one flat colour: nothing is drawn on it")

    side = opts.work_size - 2 * _MARGIN
    notes: list[str] = []

    view = make_view(image, (0, 0, width, height), _ANALYSIS_SIDE)
    background, clear_only = choose_background(view.rgb, view.clear, opts.background)
    light = None
    if opts.background is None and not clear_only:
        # a photo lit unevenly: measure it on the border and undo it
        light = fit_lighting(view.rgb, view.clear, background, opts.background_tolerance)

    def look(box: tuple[int, int, int, int]) -> View:
        v = make_view(image, box, _ANALYSIS_SIDE)
        if light is None:
            return v
        return View(even_out(v.rgb, light, background, v.box, (width, height)), v.clear, v.box, v.fx, v.fy)

    if light is not None:
        view = View(
            even_out(view.rgb, light, background, view.box, (width, height)),
            view.clear, view.box, view.fx, view.fy,
        )

    def is_paper(rgb: np.ndarray, clear: np.ndarray | None) -> np.ndarray:
        return paper_map(rgb, clear, background, opts.background_tolerance, clear_only)

    def strip_is_paper(rgb: np.ndarray, clear: np.ndarray | None, box: tuple[int, int, int, int]) -> np.ndarray:
        if light is not None:
            rgb = even_out(rgb, light, background, box, (width, height))
        return is_paper(rgb, clear)

    def find(v: View) -> tuple[np.ndarray | None, np.ndarray]:
        paper = is_paper(v.rgb, v.clear)
        box = bounding_box(~paper)
        if box is None:
            return None, paper
        longest = max(box[2] - box[0] + 1, box[3] - box[1] + 1)
        # gaps up to twice close_gaps_px working pixels wide are bridged;
        # measured in pixels of this view that is (rounded up, so that a
        # small drawing that gets enlarged still has its gaps closed):
        reach = int(math.ceil(2.0 * opts.close_gaps_px * longest / float(side) - 1e-9))
        return drawing_map(paper, max(0, reach)), paper

    def colours_of(v: View, drawn: np.ndarray) -> Palette:
        rgb = v.rgb
        if v.clear is not None:
            rgb = rgb.copy()
            rgb[v.clear] = background
        box = bounding_box(drawn)
        assert box is not None
        per_cell = (max(box[2] - box[0] + 1, box[3] - box[1] + 1) / float(side)) ** 2
        floor_px = max(4.0 * per_cell, opts.min_region_fraction * float(drawn.sum()))
        return build_palette(rgb, drawn, background, opts.max_colors, max(1.0, 0.12 * floor_px))

    drawing, paper = find(view)
    if not (paper[0].any() or paper[-1].any() or paper[:, 0].any() or paper[:, -1].any()):
        notes.append(_NOTE_NO_BACKGROUND)

    if drawing is None and view.shrunk:
        # nothing survived the shrinking: look for faint or tiny marks at full size
        _, bounds = scan_ink(image, (0, 0, width, height), strip_is_paper)
        if bounds is not None:
            near = (
                max(0, bounds[0] - 2),
                max(0, bounds[1] - 2),
                min(width, bounds[2] + 2),
                min(height, bounds[3] + 2),
            )
            view = look(near)
            drawing, paper = find(view)
    if drawing is None:
        raise SketchEmptyError("nothing is drawn on the picture: every pixel has the paper colour")

    for _ in range(4):
        closer = _zoom(image, view, drawing, side)
        if closer is None:
            break
        sharper_view = look(closer)
        sharper, _ = find(sharper_view)
        if sharper is None:
            break
        view, drawing = sharper_view, sharper

    drawn_px = float(drawing.sum()) * view.fx * view.fy
    if view.shrunk and drawn_px < 16 * _MIN_DRAWN:
        drawn_px, _ = scan_ink(image, view.box, strip_is_paper)
    if drawn_px < _MIN_DRAWN:
        raise SketchEmptyError(
            "what was drawn covers fewer than 16 pixels of the picture: too little to work with"
        )

    palette = colours_of(view, drawing)
    paper_slot, shades = _paper_slot(palette.colors, background, opts)
    current = drawing
    seg: Segmentation | None = None
    filled = False
    stretch = 1.0
    for _ in range(_ROUNDS):
        fit = fit_to_grid(current, palette.labels, len(palette.colors), side)
        cells = fill_pockets(fit.cells, paper_slot)
        seg = segment(cells, len(shades), opts.min_region_fraction)
        if _span(seg.labels) >= side - 2:
            filled = True
            break
        kept = current & fit.back_project(seg.labels > 0, current.shape)
        left_over = int(kept.sum())
        if left_over == 0 or left_over >= int(current.sum()):
            break
        current = kept
        closer = _zoom(image, view, current, side)
        if closer is not None:
            sharper_view = look(closer)
            sharper, _ = find(sharper_view)
            if sharper is not None:
                view, current = sharper_view, sharper
                palette = colours_of(view, current)
                paper_slot, shades = _paper_slot(palette.colors, background, opts)
    assert seg is not None
    if not filled:
        stretch = _span(seg.labels) / float(side)
        seg = rescue(seg, side, opts.min_region_fraction)

    rows, cols = seg.labels.shape
    out_h = max(rows + 2 * _MARGIN, MIN_RASTER)
    out_w = max(cols + 2 * _MARGIN, MIN_RASTER)
    top, left = (out_h - rows) // 2, (out_w - cols) // 2
    raster = np.zeros((out_h, out_w), dtype=np.uint8)
    raster[top : top + rows, left : left + cols] = seg.labels
    colors = [shades[i] for i in seg.palette_index]
    kinds = classify(raster, colors)

    box = bounding_box(current)
    assert box is not None
    across = max((box[2] - box[0] + 1) * view.fx, (box[3] - box[1] + 1) * view.fy) * stretch
    if across < side and (across < 32 or across * 4 <= side):
        notes.append(_NOTE_ENLARGED.format(size=max(1, int(round(across)))))
    if palette.merged:
        notes.append(_NOTE_MERGED.format(limit=opts.max_colors))

    return SketchAnalysis.from_labels(raster, colors, kinds, background, notes)


def _paper_slot(
    colors: tuple[tuple[int, int, int], ...],
    background: tuple[int, int, int],
    opts: SketchOptions,
) -> tuple[int, list[tuple[int, int, int]]]:
    """Which colour number a closed-off pocket of paper should get.

    Returns (number, colour list).  An existing paper-like colour is reused;
    otherwise the paper colour is added to the list if ``max_colors`` leaves
    room, and failing that the nearest existing colour is used.
    """
    shades = list(colors)
    gaps = [sum((c[i] - background[i]) ** 2 for i in range(3)) for c in shades]
    nearest = min(range(len(shades)), key=lambda i: (gaps[i], i))
    if gaps[nearest] <= opts.background_tolerance**2 or len(shades) >= opts.max_colors:
        return nearest, shades
    return len(shades), shades + [background]


def _span(labels: np.ndarray) -> int:
    """Longer side of the box around everything drawn (0 if nothing is)."""
    box = bounding_box(labels > 0)
    if box is None:
        return 0
    return max(box[2] - box[0] + 1, box[3] - box[1] + 1)
