"""Reading one picture on its own: which pixels are paper, which are drawing,
and which few flat colours the drawing is made of (private).

A ``Reader`` belongs to one picture.  It decides the paper colour once and
can then be asked to look at any rectangle of the picture.  Both public
functions use it: ``analyze`` for its one picture, ``analyze_layers`` for the
base drawing and for every extra drawing.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from contracts.sketch import SketchEmptyError, SketchOptions

from ._grid import bounding_box
from ._loading import ALPHA_CUT, View, make_view, scan_ink
from ._palette import Palette, build_palette
from ._paper import choose_background, drawing_map, even_out, fit_lighting, opened_areas, paper_map
from ._pockets import enclose

__all__ = ["ANALYSIS_SIDE", "MARGIN", "Located", "Reader"]

ANALYSIS_SIDE = 1024
"""Pictures (or the part holding the drawing) are shrunk to at most this
many pixels on the longer side before they are examined."""

MARGIN = 2
"""Background pixels kept around the drawing on the working grid."""

_MIN_DRAWN = 16
"""Fewer drawn pixels than this (in the original picture) = nothing drawn."""


class Located:
    """Where the drawing is, as seen in one view of the picture."""

    __slots__ = ("view", "drawing", "closed", "no_background")

    def __init__(self, view: View, drawing: np.ndarray, closed: int, no_background: bool) -> None:
        self.view = view
        """The rectangle of the picture that was looked at."""
        self.drawing = drawing
        """Yes/no map over the view: the drawing, including the paper it
        closes off (rules G10 and G13)."""
        self.closed = closed
        """How many openings in outlines were treated as closed (rule G13)."""
        self.no_background = no_background
        """True when no pixel on the picture's border looks like paper."""


class Reader:
    """One picture and the paper colour decided for it.

    Inputs
        image   the picture, as ``load_picture`` returns it (RGB or RGBA)
        opts    the checked options
        finest  the picture is never looked at more closely than this many
                picture pixels per view pixel (1.0 = as closely as it allows).
                ``analyze_layers`` uses it for a drawing that is going to be
                shown smaller than it was drawn.
        like    optional: a Reader of the SAME picture made earlier.  The
                paper colour (and the uneven light) it decided on are taken
                over instead of being worked out again, so that a second,
                coarser look at a picture agrees with the first about what
                paper is.

    Errors
        SketchEmptyError when the picture is one flat colour or completely
        see-through (nothing else is raised here).
    """

    def __init__(self, image: Image.Image, opts: SketchOptions, finest: float = 1.0,
                 like: "Reader | None" = None) -> None:
        self.image = image
        self.opts = opts
        self.finest = max(1.0, float(finest))
        self.width, self.height = image.size
        self.side = opts.work_size - 2 * MARGIN

        extrema = image.getextrema()
        if isinstance(extrema[0], (int, float)):  # single-band picture
            extrema = (extrema,)
        if image.mode == "RGBA" and extrema[3][1] < ALPHA_CUT:
            raise SketchEmptyError("the picture is completely see-through: nothing is drawn on it")
        if all(lo == hi for lo, hi in extrema):
            raise SketchEmptyError("the picture is one flat colour: nothing is drawn on it")

        whole = self._plain_view((0, 0, self.width, self.height))
        if like is not None:
            self.background, self.clear_only, self.light = like.background, like.clear_only, like.light
        else:
            self.background, self.clear_only = choose_background(whole.rgb, whole.clear, opts.background)
            self.light = None
            if opts.background is None and not self.clear_only:
                # a photo lit unevenly: measure it on the border and undo it
                self.light = fit_lighting(whole.rgb, whole.clear, self.background, opts.background_tolerance)
        self._whole = self._relit(whole)

    # ---- looking --------------------------------------------------------
    def _plain_view(self, box: tuple[int, int, int, int]) -> View:
        cap = ANALYSIS_SIDE
        if self.finest > 1.0:
            longest = max(box[2] - box[0], box[3] - box[1])
            cap = max(1, min(ANALYSIS_SIDE, int(math.floor(longest / self.finest + 1e-9))))
        return make_view(self.image, box, cap)

    def _relit(self, view: View) -> View:
        if self.light is None:
            return view
        rgb = even_out(view.rgb, self.light, self.background, view.box, (self.width, self.height))
        return View(rgb, view.clear, view.box, view.fx, view.fy)

    def look(self, box: tuple[int, int, int, int]) -> View:
        """The rectangle ``box`` (left, top, right, bottom in picture pixels)
        as arrays, shrunk if it is large, with uneven light undone."""
        return self._relit(self._plain_view(box))

    def _is_paper(self, rgb: np.ndarray, clear: np.ndarray | None) -> np.ndarray:
        return paper_map(rgb, clear, self.background, self.opts.background_tolerance, self.clear_only)

    def paper(self, view: View) -> np.ndarray:
        """Yes/no map over a view (as ``look`` returns it): the pixels that
        look like paper - see-through, or of the paper colour."""
        return self._is_paper(view.rgb, view.clear)

    def _strip_is_paper(
        self, rgb: np.ndarray, clear: np.ndarray | None, box: tuple[int, int, int, int]
    ) -> np.ndarray:
        if self.light is not None:
            rgb = even_out(rgb, self.light, self.background, box, (self.width, self.height))
        return self._is_paper(rgb, clear)

    def find(self, view: View) -> tuple[np.ndarray | None, np.ndarray, int]:
        """Separate drawing and paper in a view.

        Returns (drawing, paper, closed): the yes/no map of the drawing (None
        when the view shows nothing but paper), the yes/no map of everything
        that looks like paper, and the number of openings in outlines that
        were treated as closed (rule G13).

        With ``gap_ratio`` above 0 that number counts every area of paper
        that is part of the drawing without being closed off pixel-tight -
        whether the opening was small for the area behind it (G13) or a
        hairline break bridged because of ``close_gaps_px`` - unless the
        area is too small ever to become a region.  With ``gap_ratio`` 0
        rule G13 is switched off and the number is 0: hairline breaks are
        then bridged without a word, as they always were.
        """
        paper = self._is_paper(view.rgb, view.clear)
        box = bounding_box(~paper)
        if box is None:
            return None, paper, 0
        longest = max(box[2] - box[0] + 1, box[3] - box[1] + 1)
        # gaps up to twice close_gaps_px working pixels wide are bridged;
        # measured in pixels of this view that is (rounded up, so that a
        # small drawing that gets enlarged still has its gaps closed):
        reach = int(math.ceil(2.0 * self.opts.close_gaps_px * longest / float(self.side) - 1e-9))
        drawing = drawing_map(paper, max(0, reach))
        closed = 0
        if drawing is not None and self.opts.gap_ratio > 0.0:
            drawing, _ = enclose(drawing, float(self.opts.gap_ratio), self.side)
            per_cell = (longest / float(self.side)) ** 2  # view pixels per working pixel
            least = max(4.0 * per_cell, self.opts.min_region_fraction * float(drawing.sum()))
            closed = opened_areas(paper, drawing, least)
        return drawing, paper, closed

    def colours(self, view: View, drawn: np.ndarray) -> Palette:
        """Reduce the drawing in a view to at most ``max_colors`` colours."""
        rgb = view.rgb
        if view.clear is not None:
            rgb = rgb.copy()
            rgb[view.clear] = self.background
        box = bounding_box(drawn)
        assert box is not None
        per_cell = (max(box[2] - box[0] + 1, box[3] - box[1] + 1) / float(self.side)) ** 2
        floor_px = max(4.0 * per_cell, self.opts.min_region_fraction * float(drawn.sum()))
        return build_palette(rgb, drawn, self.background, self.opts.max_colors, max(1.0, 0.12 * floor_px))

    def zoom(self, view: View, drawing: np.ndarray) -> tuple[int, int, int, int] | None:
        """The rectangle of the picture (left, top, right, bottom) worth
        looking at more closely: just the drawing, if the current view was
        shrunk and a closer look would really show more detail.  Otherwise
        None."""
        if not view.shrunk:
            return None
        box = bounding_box(drawing)
        if box is None:
            return None
        x0, y0, x1, y1 = box
        if max(x1 - x0 + 1, y1 - y0 + 1) >= 4 * self.side:
            return None  # already four picture samples per working pixel
        pad = int(math.ceil(2 * max(view.fx, view.fy))) + 2
        left = max(0, view.box[0] + int(math.floor(x0 * view.fx)) - pad)
        top = max(0, view.box[1] + int(math.floor(y0 * view.fy)) - pad)
        right = min(self.width, view.box[0] + int(math.ceil((x1 + 1) * view.fx)) + pad)
        bottom = min(self.height, view.box[1] + int(math.ceil((y1 + 1) * view.fy)) + pad)
        if right <= left or bottom <= top:
            return None
        new_factor = max(self.finest, max(right - left, bottom - top) / float(ANALYSIS_SIDE))
        if new_factor > 0.75 * max(view.fx, view.fy):
            return None
        return left, top, right, bottom

    def measure(self, box: tuple[float, float, float, float]) -> float | None:
        """Longer side, in picture pixels, of the box around everything in
        ``box`` (left, top, right, bottom) that is not paper - measured on
        the picture at its full size.  None when all of it is paper."""
        left = max(0, int(math.floor(box[0])))
        top = max(0, int(math.floor(box[1])))
        right = min(self.width, int(math.ceil(box[2])))
        bottom = min(self.height, int(math.ceil(box[3])))
        if right <= left or bottom <= top:
            return None
        _, bounds = scan_ink(self.image, (left, top, right, bottom), self._strip_is_paper)
        if bounds is None:
            return None
        return float(max(bounds[2] - bounds[0], bounds[3] - bounds[1]))

    # ---- the whole first step --------------------------------------------
    def locate(self) -> Located:
        """Find the drawing on the picture.

        Looks at the whole picture, then - if the picture is large and the
        drawing small - more closely at just the drawing.

        Errors
            SketchEmptyError when every pixel has the paper colour, or when
            fewer than 16 pixels of the original picture were drawn on.
        """
        view = self._whole
        full = (0, 0, self.width, self.height)
        drawing, paper, closed = self.find(view)
        no_background = not (paper[0].any() or paper[-1].any() or paper[:, 0].any() or paper[:, -1].any())

        if drawing is None and view.shrunk:
            # nothing survived the shrinking: look for faint or tiny marks at full size
            _, bounds = scan_ink(self.image, full, self._strip_is_paper)
            if bounds is not None:
                near = (
                    max(0, bounds[0] - 2),
                    max(0, bounds[1] - 2),
                    min(self.width, bounds[2] + 2),
                    min(self.height, bounds[3] + 2),
                )
                view = self.look(near)
                drawing, paper, closed = self.find(view)
        if drawing is None:
            raise SketchEmptyError("nothing is drawn on the picture: every pixel has the paper colour")

        for _ in range(4):
            closer = self.zoom(view, drawing)
            if closer is None:
                break
            sharper_view = self.look(closer)
            sharper, _, sharper_closed = self.find(sharper_view)
            if sharper is None:
                break
            view, drawing, closed = sharper_view, sharper, sharper_closed

        drawn_px = float(drawing.sum()) * view.fx * view.fy
        if view.shrunk and drawn_px < 16 * _MIN_DRAWN:
            drawn_px, _ = scan_ink(self.image, view.box, self._strip_is_paper)
        if drawn_px < _MIN_DRAWN:
            raise SketchEmptyError(
                "what was drawn covers fewer than 16 pixels of the picture: too little to work with"
            )
        return Located(view, drawing, closed, no_background)
