"""Contract for the ``sketch`` module: reading the drawing.

WHAT THE MODULE DOES (plain language)
    It looks at the rough colour sketch, separates the drawing from the paper,
    and splits the drawing into flat colour areas ("regions"): the red blob,
    the two green blobs, the thin black outline, the small yellow dot inside
    the red blob, and so on.  Everything later in the tool works from this
    region map instead of from the raw picture.

WHERE THE IMPLEMENTATION LIVES
    Package ``sketch2piece.sketch`` must export one function with exactly the
    signature of :meth:`SketchAnalyzer.analyze`::

        from sketch2piece.sketch import analyze
        analysis = analyze("dragon.png")

    The module only READS the drawing.  It never tidies it up, recolours it
    or fills anything in: the piece should look like what the player drew.
    That is also why the player's own picture is carried along next to the
    region map (``SketchAnalysis.picture``), so the model can be coloured with
    the real strokes instead of flattened colours.

MORE THAN ONE DRAWING
    A piece can pick up items during a game - armour, a weapon, a hat.  Each
    item is one more drawing.  ``analyze_layers`` stacks such extra drawings
    on the base drawing and reads the stack as one drawing, remembering for
    every region which drawing it came from (``Region.layer``).

WHERE THE IMPLEMENTATION LIVES (both functions)
    ``from sketch2piece.sketch import analyze, analyze_layers`` - with exactly
    the signatures of the two :class:`SketchAnalyzer` methods.

PICTURE COORDINATES
    Column 0 is the left edge, row 0 is the TOP edge (normal image layout).
    ``labels[row, col]`` holds the region id of that pixel; 0 means background.
"""

from __future__ import annotations

import os
from enum import Enum
from typing import Any, Iterable, Protocol, Sequence, Union, runtime_checkable

import numpy as np
from pydantic import Field, field_serializer, field_validator, model_validator

from .common import RGB, ContractModel, Sketch2PieceError, as_array

__all__ = [
    "MAX_REGIONS",
    "MIN_RASTER",
    "MAX_RASTER",
    "STACK_GROW",
    "MAX_PICTURE_SCALE",
    "MAX_LAYERS",
    "RegionKind",
    "Region",
    "SketchAnalysis",
    "SketchOptions",
    "SketchLayer",
    "SketchSource",
    "SketchAnalyzer",
    "SketchError",
    "SketchInputError",
    "SketchEmptyError",
    "derive_regions",
]

MAX_REGIONS = 32
"""Most regions an analysis may hold.  Smaller specks are merged away."""

MIN_RASTER = 8
MAX_RASTER = 512

STACK_GROW = 2
"""How many times larger than ``work_size`` the raster of a stack of drawings
may become, so that a piece keeps its own detail while it wears items that
stick out (rule A8 of ``analyze_layers``)."""
"""Allowed width/height (in pixels) of the working region map."""

MAX_PICTURE_SCALE = 4
"""Most picture pixels kept per working pixel (see ``SketchAnalysis.picture``)."""

MAX_LAYERS = 12
"""Most extra drawings (items) that can be stacked on a base drawing."""


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------
class SketchError(Sketch2PieceError):
    """Base class for everything the sketch module raises on purpose."""


class SketchInputError(SketchError):
    """The thing handed in is not a usable picture (or the options are wrong)."""


class SketchEmptyError(SketchError):
    """The picture could be read but there is no drawing on it (blank page)."""


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
class RegionKind(str, Enum):
    """The sketch module's guess at what a colour area is."""

    FILL = "fill"
    """A solid area of colour - the body of something."""
    OUTLINE = "outline"
    """Thin strokes drawn around or across the fills (line art), dark or
    coloured."""
    DETAIL = "detail"
    """A small mark sitting completely inside one other region (eye, button)."""


class Region(ContractModel):
    """One colour area of the drawing.

    Everything except ``color``, ``kind`` and ``layer`` is *derived* from the
    label map (and, for ``inside``, from which regions are outlines) by
    :func:`derive_regions`; a SketchAnalysis refuses to exist if the numbers
    here disagree with its label map.
    """

    id: int = Field(ge=1, le=MAX_REGIONS)
    """1..N with no gaps.  This is the number written in the label map."""
    color: RGB
    """Representative colour of the area."""
    kind: RegionKind
    area_px: int = Field(ge=1)
    """Number of pixels carrying this id."""
    bbox: tuple[int, int, int, int]
    """(col_min, row_min, col_max, row_max), all inclusive."""
    centroid: tuple[float, float]
    """(col, row) average of the region's pixel positions."""
    neighbors: tuple[int, ...]
    """Ids of other regions sharing a pixel edge with this one, ascending."""
    touches_background: bool
    """True if some pixel has a background pixel (or the picture border)
    directly above, below, left or right of it."""
    enclosed_by: int | None = None
    """Set when the region does not touch background and has exactly one
    neighbour: that neighbour's id.  Otherwise None.  NOTE: for anything drawn
    with an outline this is the outline stroke around it - use ``inside`` to
    ask "what is this region part of"."""
    inside: int | None = None
    """Looking THROUGH outline strokes: the one solid (non-OUTLINE) region this
    region lies completely within.  An eye drawn with a black ring on a face
    has ``inside`` = the face.  None when the region reaches the paper (directly
    or through the strokes around it), when it borders more than one solid
    region, and always for OUTLINE regions themselves.

    Precisely: start from the region's direct neighbours; whenever a neighbour
    is an OUTLINE region, also take the neighbours of the whole connected group
    of OUTLINE regions it belongs to.  If the paper is touched by the region or
    by any such group -> None.  Otherwise, if exactly one non-OUTLINE region
    other than itself was collected -> that region's id; else None."""
    layer: int = Field(0, ge=0, le=MAX_LAYERS)
    """Which drawing the area came from: 0 = the base drawing, k = the k-th
    extra drawing given to ``analyze_layers`` (an item).  Like ``color`` and
    ``kind`` it is not worked out from the label map.  Always 0 for a single
    drawing."""


def derive_regions(
    labels: object,
    colors: Sequence[RGB],
    kinds: Sequence[RegionKind] | None = None,
    layers: Sequence[int] | None = None,
) -> tuple[Region, ...]:
    """Compute the canonical Region records for a label map.

    This is the single definition of the derived numbers (area, bbox,
    centroid, neighbours, touches_background, enclosed_by, inside).

    Inputs
        labels  2-D array of region ids, 0 = background, ids 1..N with no gaps
        colors  N colours, ``colors[i]`` belongs to region id ``i + 1``
        kinds   N kinds, or None meaning "all FILL"
        layers  N whole numbers 0..MAX_LAYERS saying which drawing each region
                came from, or None meaning "all 0" (a single drawing)

    Output
        N Region records ordered by id.

    Errors (``ValueError``)
        * labels is not a 2-D array of whole numbers 0..255
        * labels is all background (N == 0), or N > MAX_REGIONS
        * an id between 1 and N never appears (gap)
        * ``colors`` / ``kinds`` do not have exactly N entries
        * an entry of ``kinds`` is not a RegionKind (or its text value)
        * ``layers`` does not have exactly N entries, or an entry is not a
          whole number 0..MAX_LAYERS
    """
    lab = as_array(labels, dtype=np.uint8, shape=(None, None), name="labels")
    n = int(lab.max()) if lab.size else 0
    if n == 0:
        raise ValueError("labels: the drawing is empty (every pixel is background)")
    if n > MAX_REGIONS:
        raise ValueError(f"labels: {n} regions found, at most {MAX_REGIONS} are allowed")
    color_list = list(colors)
    if len(color_list) != n:
        raise ValueError(f"colors: expected {n} entries (one per region), got {len(color_list)}")
    try:
        kind_list = [RegionKind.FILL] * n if kinds is None else [RegionKind(k) for k in kinds]
    except (ValueError, TypeError):
        raise ValueError("kinds: every entry must be 'fill', 'outline' or 'detail'") from None
    if len(kind_list) != n:
        raise ValueError(f"kinds: expected {n} entries (one per region), got {len(kind_list)}")
    if layers is None:
        layer_list = [0] * n
    else:
        try:
            raw_layers = list(layers)
        except TypeError:
            raise ValueError("layers: expected a list of whole numbers, one per region") from None
        if len(raw_layers) != n:
            raise ValueError(f"layers: expected {n} entries (one per region), got {len(raw_layers)}")
        for value in raw_layers:
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 0 <= int(value) <= MAX_LAYERS:
                raise ValueError(f"layers: every entry must be a whole number 0..{MAX_LAYERS}")
        layer_list = [int(value) for value in raw_layers]
    counts = np.bincount(lab.ravel(), minlength=n + 1)
    if (counts[1:] == 0).any():
        missing = [i for i in range(1, n + 1) if counts[i] == 0]
        raise ValueError(f"labels: region ids must run 1..{n} with no gaps; missing {missing}")

    h, w = lab.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = lab
    a = np.concatenate([padded[:, :-1].ravel(), padded[:-1, :].ravel()])
    b = np.concatenate([padded[:, 1:].ravel(), padded[1:, :].ravel()])
    differ = a != b
    lo = np.minimum(a[differ], b[differ]).astype(np.int64)
    hi = np.maximum(a[differ], b[differ]).astype(np.int64)
    pair_codes = np.unique(lo * 256 + hi)
    neighbors: dict[int, set[int]] = {i: set() for i in range(1, n + 1)}
    touches = {i: False for i in range(1, n + 1)}
    for code in pair_codes.tolist():
        p, q = divmod(code, 256)
        if p == 0:
            touches[q] = True
        else:
            neighbors[p].add(q)
            neighbors[q].add(p)

    # "inside": what a region lies within when outline strokes are looked through
    is_outline = {i: kind_list[i - 1] is RegionKind.OUTLINE for i in range(1, n + 1)}
    group = {i: i for i in range(1, n + 1) if is_outline[i]}

    def _find(i: int) -> int:
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    for i in sorted(group):
        for j in sorted(neighbors[i]):
            if is_outline[j]:
                a_root, b_root = _find(i), _find(j)
                if a_root != b_root:
                    group[max(a_root, b_root)] = min(a_root, b_root)
    group_touches: dict[int, bool] = {}
    group_solids: dict[int, set[int]] = {}
    for i in sorted(group):
        g = _find(i)
        group_touches[g] = group_touches.get(g, False) or touches[i]
        group_solids.setdefault(g, set()).update(j for j in neighbors[i] if not is_outline[j])
    inside: dict[int, int | None] = {}
    for i in range(1, n + 1):
        if is_outline[i]:
            inside[i] = None
            continue
        reaches_paper = touches[i]
        solids = {j for j in neighbors[i] if not is_outline[j]}
        for j in neighbors[i]:
            if is_outline[j]:
                g = _find(j)
                reaches_paper = reaches_paper or group_touches[g]
                solids |= group_solids[g]
        solids.discard(i)
        inside[i] = next(iter(solids)) if (not reaches_paper and len(solids) == 1) else None

    out = []
    for i in range(1, n + 1):
        rows, cols = np.nonzero(lab == i)
        nb = tuple(sorted(neighbors[i]))
        enclosed = nb[0] if (not touches[i] and len(nb) == 1) else None
        out.append(
            Region(
                id=i,
                color=color_list[i - 1],
                kind=kind_list[i - 1],
                area_px=int(rows.size),
                bbox=(int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())),
                centroid=(float(cols.mean()), float(rows.mean())),
                neighbors=nb,
                touches_background=touches[i],
                enclosed_by=enclosed,
                inside=inside[i],
                layer=layer_list[i - 1],
            )
        )
    return tuple(out)


class SketchAnalysis(ContractModel):
    """The drawing, reduced to a map of numbered colour regions.

    INVARIANTS (checked every time one is built - an instance is always sane)
        * ``labels`` is uint8 with shape (height, width); 0 = background
        * region ids are exactly 1..len(regions), in order, and every id
          appears in ``labels``
        * each Region's derived numbers equal ``derive_regions(labels, ...)``
        * at least one region has kind FILL
        * ``picture`` is None, or uint8 with shape (height * s, width * s, 3)
          for one whole number s from 1 to MAX_PICTURE_SCALE
        * ``layer_boxes`` is empty or every region's ``layer`` is one of its
          positions; every box lies inside the raster
        * ``base_ids`` names only regions that exist and have ``layer`` 0

    Build one from scratch with :meth:`from_labels` - it fills in all derived
    numbers for you.

    JSON: ``picture`` is left out when the analysis is written as JSON or as
    a dict (it is large, and it is the player's drawing); reading such JSON
    back gives an analysis whose ``picture`` is None.
    """

    width: int = Field(ge=MIN_RASTER, le=MAX_RASTER)
    height: int = Field(ge=MIN_RASTER, le=MAX_RASTER)
    labels: np.ndarray
    regions: tuple[Region, ...] = Field(min_length=1, max_length=MAX_REGIONS)
    background_color: RGB = (255, 255, 255)
    warnings: tuple[str, ...] = ()
    """Plain-language notes about anything unusual in the picture."""
    picture: np.ndarray | None = Field(None, exclude=True, repr=False)
    """THE PLAYER'S OWN PICTURE, lined up with the region map: RGB, uint8,
    shape (height * s, width * s, 3).  The block of s x s picture pixels
    starting at ``picture[row * s, col * s]`` is what the player drew at
    ``labels[row, col]``.  The shape builder colours the front of the model
    with it, so the piece shows the real strokes.  None when it was not kept
    (``SketchOptions.keep_picture`` False) or the analysis was made by hand
    without one."""
    layer_boxes: tuple[tuple[int, int, int, int] | None, ...] = Field((), max_length=MAX_LAYERS + 1)
    """Only from ``analyze_layers``: for the base drawing (position 0) and each
    extra drawing (position k), the box (col_min, row_min, col_max, row_max)
    of everything that drawing put on the raster - or None if it put nothing
    there.  Empty for a single drawing."""
    base_ids: tuple[int | None, ...] = Field((), max_length=MAX_REGIONS)
    """Only from ``analyze_layers``: how the regions of the base drawing READ
    ON ITS OWN are numbered here.  Entry ``i`` belongs to region id ``i + 1``
    of ``analyze(base, options)``: the id of the region of this analysis that
    carries on that region, or None when nothing of it is left (covered or
    rubbed out).  With this a recipe written for the base drawing can be
    carried over to the piece with its items on.  Empty for a single
    drawing."""

    @field_validator("labels", mode="before")
    @classmethod
    def _coerce_labels(cls, value: object) -> np.ndarray:
        return as_array(value, dtype=np.uint8, shape=(None, None), name="labels")

    @field_validator("picture", mode="before")
    @classmethod
    def _coerce_picture(cls, value: object) -> np.ndarray | None:
        if value is None:
            return None
        return as_array(value, dtype=np.uint8, shape=(None, None, 3), name="picture")

    @field_serializer("labels", when_used="json")
    def _labels_to_json(self, value: np.ndarray) -> list[list[int]]:
        return value.tolist()

    @model_validator(mode="after")
    def _check_consistency(self) -> "SketchAnalysis":
        if self.labels.shape != (self.height, self.width):
            raise ValueError(
                f"labels has shape {self.labels.shape}, expected (height, width) = ({self.height}, {self.width})"
            )
        expected = derive_regions(
            self.labels,
            [r.color for r in self.regions],
            [r.kind for r in self.regions],
            [r.layer for r in self.regions],
        )
        for got, want in zip(self.regions, expected):
            same = (
                got.id == want.id
                and got.area_px == want.area_px
                and got.bbox == want.bbox
                and got.neighbors == want.neighbors
                and got.touches_background == want.touches_background
                and got.enclosed_by == want.enclosed_by
                and got.inside == want.inside
                and abs(got.centroid[0] - want.centroid[0]) <= 1e-6
                and abs(got.centroid[1] - want.centroid[1]) <= 1e-6
            )
            if not same:
                raise ValueError(
                    f"region {want.id}: stored numbers do not match the label map "
                    f"(use SketchAnalysis.from_labels to compute them)"
                )
        if not any(r.kind is RegionKind.FILL for r in self.regions):
            raise ValueError("at least one region must have kind 'fill'")
        if self.picture is not None:
            ph, pw = self.picture.shape[0], self.picture.shape[1]
            scale = ph // self.height if self.height else 0
            if not (1 <= scale <= MAX_PICTURE_SCALE and ph == self.height * scale and pw == self.width * scale):
                raise ValueError(
                    f"picture has shape {self.picture.shape}; it must be (height * s, width * s, 3) "
                    f"for a whole number s from 1 to {MAX_PICTURE_SCALE} (height {self.height}, width {self.width})"
                )
        if self.layer_boxes:
            for r in self.regions:
                if r.layer >= len(self.layer_boxes):
                    raise ValueError(
                        f"region {r.id} has layer {r.layer} but layer_boxes has only {len(self.layer_boxes)} entries"
                    )
            for position, box in enumerate(self.layer_boxes):
                if box is None:
                    continue
                c0, r0, c1, r1 = box
                if not (0 <= c0 <= c1 < self.width and 0 <= r0 <= r1 < self.height):
                    raise ValueError(f"layer_boxes[{position}] = {box} does not lie inside the raster")
        for position, rid in enumerate(self.base_ids):
            if rid is None:
                continue
            if not 1 <= rid <= len(self.regions):
                raise ValueError(f"base_ids[{position}] = {rid} is not a region of this analysis")
            if self.regions[rid - 1].layer != 0:
                raise ValueError(f"base_ids[{position}] = {rid} is a region of an extra drawing, not of the base")
        return self

    # ---- convenience -----------------------------------------------------
    @classmethod
    def from_labels(
        cls,
        labels: object,
        colors: Sequence[RGB],
        kinds: Sequence[RegionKind] | None = None,
        background_color: RGB = (255, 255, 255),
        warnings: Iterable[str] = (),
        layers: Sequence[int] | None = None,
        picture: object = None,
        layer_boxes: Sequence[tuple[int, int, int, int] | None] = (),
        base_ids: Sequence[int | None] = (),
    ) -> "SketchAnalysis":
        """Build an analysis from a label map, computing every derived number.

        ``layers``, ``picture``, ``layer_boxes`` and ``base_ids`` are optional
        and mean what the fields of the same names mean (``layers`` gives each
        region's ``layer``).

        Raises ``ValueError`` (pydantic's ValidationError is a ValueError) for
        any input that would break the invariants above.
        """
        lab = as_array(labels, dtype=np.uint8, shape=(None, None), name="labels")
        regions = derive_regions(lab, colors, kinds, layers)
        return cls(
            width=lab.shape[1],
            height=lab.shape[0],
            labels=lab,
            regions=regions,
            background_color=background_color,
            warnings=tuple(warnings),
            picture=picture,
            layer_boxes=tuple(layer_boxes),
            base_ids=tuple(base_ids),
        )

    def region(self, region_id: int) -> Region:
        """Return the region with this id.  Raises ``KeyError`` if there is none."""
        if isinstance(region_id, bool) or not isinstance(region_id, int) or not 1 <= region_id <= len(self.regions):
            raise KeyError(region_id)
        return self.regions[region_id - 1]

    @property
    def silhouette_area_px(self) -> int:
        """Number of non-background pixels."""
        return int(np.count_nonzero(self.labels))

    @property
    def silhouette_bbox(self) -> tuple[int, int, int, int]:
        """(col_min, row_min, col_max, row_max) of everything drawn, inclusive."""
        rows, cols = np.nonzero(self.labels)
        return int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())

    @property
    def symmetry(self) -> float:
        """Left/right mirror symmetry of the silhouette, 0..1.

        The silhouette is cropped to its bounding box and compared with its
        own mirror image: (pixels in both) / (pixels in either).  1.0 means
        perfectly symmetric.
        """
        c0, r0, c1, r1 = self.silhouette_bbox
        crop = self.labels[r0 : r1 + 1, c0 : c1 + 1] > 0
        mirrored = crop[:, ::-1]
        union = int(np.logical_or(crop, mirrored).sum())
        return float(np.logical_and(crop, mirrored).sum() / union) if union else 0.0

    @property
    def row_solidity(self) -> float:
        """How solid the silhouette is from side to side, 0..1.

        Of the rows of the silhouette's bounding box, the share in which the
        drawing is ONE unbroken run of pixels (no paper between its leftmost
        and rightmost drawn pixel).  A filled bottle scores 1.0; a figure
        with arms held away from the body, or a ring, scores low.
        """
        c0, r0, c1, r1 = self.silhouette_bbox
        crop = self.labels[r0 : r1 + 1, c0 : c1 + 1] > 0
        count = crop.sum(axis=1)
        first = crop.argmax(axis=1)
        last = crop.shape[1] - 1 - crop[:, ::-1].argmax(axis=1)
        solid = (count > 0) & (count == last - first + 1)
        return float(solid.mean()) if solid.size else 0.0

    @property
    def picture_scale(self) -> int | None:
        """Picture pixels per working pixel (1..MAX_PICTURE_SCALE); None when
        there is no picture."""
        return None if self.picture is None else int(self.picture.shape[0] // self.height)

    @property
    def base_box(self) -> tuple[int, int, int, int]:
        """(col_min, row_min, col_max, row_max) of the BASE drawing: the piece
        itself, without its items.  For a single drawing this is simply
        ``silhouette_bbox``; after ``analyze_layers`` it is ``layer_boxes[0]``
        (or ``silhouette_bbox`` if the base put nothing on the raster)."""
        if self.layer_boxes and self.layer_boxes[0] is not None:
            return self.layer_boxes[0]
        return self.silhouette_bbox


class SketchOptions(ContractModel):
    """Knobs for reading the drawing.  The defaults suit a small rough sketch."""

    work_size: int = Field(256, ge=16, le=MAX_RASTER)
    """Longest side, in pixels, of the working region map.  The drawing is
    cropped to what was actually drawn and scaled (up or down) to fill it.
    Bigger = crisper colour edges and finer shapes, but slower and bigger
    files.  256 suits a small sketch (about one working pixel per drawn
    pixel); 128 is a quick draft."""
    max_colors: int = Field(8, ge=1, le=16)
    """Most distinct colours the drawing is reduced to."""
    background: RGB | None = None
    """Paper colour.  None = work it out from the picture's border."""
    background_tolerance: int = Field(48, ge=1, le=255)
    """How different (0-441 colour distance) a pixel must be from the paper
    colour to count as drawing.  Raise it for photos with shadows."""
    min_region_fraction: float = Field(0.003, ge=0.0, le=0.2)
    """Colour specks smaller than this share of the drawing are merged into a
    neighbouring region."""
    close_gaps_px: int = Field(2, ge=0, le=8)
    """Gaps in an outline up to about twice this many working pixels are
    bridged, so a not-quite-closed outline still counts as a closed shape."""
    gap_ratio: float = Field(0.25, ge=0.0, le=0.5)
    """How wide an opening in an outline may be and still count as closed,
    as a share of the size of the area it would close off (rule G13).  Quick
    finger drawings rarely close their outlines; without this an unclosed
    head is built as a wire loop instead of a solid head.  0 = never close an
    opening this way."""
    keep_picture: bool = True
    """Carry the player's own picture along with the region map (rule G12),
    so the model can be coloured with the drawing itself.  False = region
    colours only."""


class SketchLayer(ContractModel):
    """One extra drawing to stack on the base drawing (an item), and where it
    goes.  Used by ``analyze_layers``.

    THE CANVAS is the base picture's own pixel frame, W wide and H high.  An
    extra drawing is
      1. mirrored left-to-right if ``flip``;
      2. resized so that its picture frame is ``scale * H`` high, keeping its
         proportions;
      3. turned by ``rotate_deg`` degrees clockwise about the centre of its
         frame;
      4. put down with the centre of its frame at ``(x * W, y * H)``.
    With the defaults, a drawing made on a canvas of the same shape as the
    base lands exactly where it was drawn.  An extra is kept WHEREVER its
    placement puts it - partly or wholly outside the canvas too (a sword
    held out beside the piece, a hat above it): nothing is cut off and the
    raster simply covers everything that was drawn.  The limits of ``x``,
    ``y`` and ``scale`` below are the only limits on how far out that can
    be.  The piece itself keeps its detail while it wears items (rule A8);
    only an item very far outside, or a very large one, makes everything be
    read coarser, and a warning then says so.
    """

    source: Any
    """The picture - anything :data:`SketchSource` allows.  It is checked by
    ``analyze_layers``, not here."""
    under: bool = False
    """True = stacked BELOW the base drawing (a cape, wings on the back): only
    what sticks out from behind the base is seen.  False = on top of it."""
    erase: bool = False
    """True = this drawing is a rubber, not ink: wherever it has drawing,
    whatever lies below it in the stack is removed (a bite out of the piece, a
    lost arm).  It adds nothing of its own."""
    x: float = Field(0.5, ge=-1.0, le=2.0)
    """Where the centre of the drawing's frame goes, left to right: 0 = the
    canvas's left edge, 1 = its right edge."""
    y: float = Field(0.5, ge=-1.0, le=2.0)
    """The same top to bottom: 0 = the canvas's top edge, 1 = its bottom."""
    scale: float = Field(1.0, ge=0.05, le=4.0)
    """Height of the drawing's frame as a share of the canvas height."""
    rotate_deg: float = Field(0.0, ge=-360.0, le=360.0)
    """Clockwise turn in degrees."""
    flip: bool = False
    """Mirror the drawing left-to-right first."""


SketchSource = Union[str, os.PathLike, bytes, bytearray, np.ndarray]
"""What ``analyze`` accepts as a picture:

* a path (``str`` or ``os.PathLike``) to a PNG, JPEG, BMP, GIF or WebP file
* the encoded bytes of such a file (``bytes`` / ``bytearray``)
* a numpy uint8 array shaped (H, W, 3) RGB or (H, W, 4) RGBA or (H, W) grey
"""


@runtime_checkable
class SketchAnalyzer(Protocol):
    """The sketch module's one public interface."""

    def analyze(self, source: SketchSource, options: SketchOptions | None = None) -> SketchAnalysis:
        """Turn a picture into a SketchAnalysis.

        Inputs
            source   see :data:`SketchSource`
            options  a SketchOptions, or None for the defaults

        Output - a SketchAnalysis for which, beyond its built-in invariants:
            G1  ``max(width, height) <= options.work_size``.
            G2  The drawing fills the raster: the longer side of
                ``silhouette_bbox`` spans at least ``work_size - 6`` pixels,
                and no drawn pixel lies on the outermost row/column of the
                raster (there is always a background margin).
            G3  Regions are ordered by size: ``regions[0]`` (id 1) is the
                largest, areas never increase with id.
            G4  Each region is one connected blob (pixels linked through any of
                their 8 neighbours).  Two separate red blobs are two regions.
            G5  Unless it is the only region, no region is smaller than
                ``max(4, min_region_fraction * silhouette_area_px)`` pixels.
            G6  There are at most MAX_REGIONS regions and at least one is FILL.
            G7  ``kind`` follows these rules, applied in this order:
                OUTLINE = thin, stroke-like line art.  A stroke is at least
                three times longer (along its bounding box) than it is thick,
                at any size, so the small ring around an eye is an outline
                too, while a round pupil is not.  A DARK stroke is always an
                outline.  A stroke of any OTHER colour is an outline when it
                is drawn around or across something - when at least a third
                of its edge lies against solid shapes rather than against
                paper (count the pixel sides where the region meets something
                else; the share of them that meet the body of another
                region.  Edge that lies against a dark line, against another
                stroke or against a hair-thin sliver left by scribbling does
                not count as lying against a shape) - so a
                brown line drawn round a green tree top is an outline, while
                a coloured line standing on its own (a snake drawn as one
                green stroke, a sword blade) is a solid shape;
                DETAIL = not an outline, ``inside`` is set (it lies within one
                other region, looking through outline strokes) and it covers
                less than 15 % of the drawing;
                everything else FILL.
                So an outlined wing that sticks out of a body is FILL (its
                outline touches the paper), and an outlined eye or belly patch
                is DETAIL.
            G8  Same input and options always give the identical result.
            G9  A transparent picture (alpha channel) treats transparent
                pixels as background.
            G10 Background is only what connects to the picture border: a
                white eye inside a face is a region, not a hole - *unless* the
                drawing has real see-through holes larger than
                ``close_gaps_px`` allows to be bridged.
            G11 ``background_color`` is the paper colour that was used.
            G12 THE PLAYER'S OWN PICTURE.  With ``options.keep_picture`` (the
                default) ``picture`` holds the drawing itself: the same crop
                that became the region map, resized to exactly ``s`` picture
                pixels per working pixel.  ``s`` is chosen so that the
                player's drawing is never made smaller than it was drawn, as
                far as the cap allows.  With k = how many pixels of the
                original one working pixel covers (the factor by which the
                crop was reduced to make the region map; 1 or less when it
                was not reduced), ``s`` is the smallest whole number from 1
                to MAX_PICTURE_SCALE that is at least k, and
                MAX_PICTURE_SCALE when k is larger than that.  (A k up to
                0.05 above a whole number may be treated as that whole
                number.)  So an original that was not reduced gets 1, one
                reduced 3.3 times gets 4, and one reduced 4 times or more
                gets MAX_PICTURE_SCALE.  Nothing else is done to it - colours are not reduced, cleaned,
                smoothed or changed - so wherever the original shows one flat
                colour the picture shows that same colour (each channel
                within 3) at every spot at least two working pixels away from
                the edge of that colour.  Transparent parts show the paper
                colour.  With ``keep_picture`` False, ``picture`` is None and
                everything else is exactly the same.
            G13 NEARLY CLOSED OUTLINES ENCLOSE.  Players rarely close their
                outlines exactly.  An area of paper that the drawing ALMOST
                surrounds counts as enclosed, just as if the outline had been
                closed: it becomes a region of the paper's colour and the
                drawing is solid there.  "Almost" is judged against the area
                itself.  With D = the diameter of the largest circle that
                fits inside the area, and g = the width of the opening
                through which it reaches the rest of the paper: the area is
                enclosed when ``g <= 0.8 * gap_ratio * D`` and stays open
                (background) when ``g >= 3 * gap_ratio * D``; in between
                either may happen.  (Promised for areas with D of at least 12
                working pixels.)  NO INK IS ADDED: the opening is not drawn
                shut - no region of the strokes grows across it, the
                enclosed region simply ends there - and ``picture`` (G12)
                stays as the player drew it.  A warning says that an opening
                in an outline was treated as closed - also when it was only a
                hairline break bridged by ``close_gaps_px``, so that every
                closed opening is reported.  ``gap_ratio`` 0 switches all of
                this off: ``close_gaps_px`` then bridges hairline breaks of a
                few pixels exactly as before, without a warning.

        Warnings (in ``SketchAnalysis.warnings``, never raised)
            * no background could be found, the whole picture was used
            * the picture was very small and has been enlarged
            * several colours were merged because of ``max_colors``
            * an opening in an outline was treated as closed (G13)

        Errors
            SketchInputError  source is None, an unsupported type, an empty
                              str/bytes, a path that does not exist or is a
                              folder, a file that is not a readable image, an
                              array with the wrong shape or dtype, a picture
                              with a zero side, larger than 64 megapixels, or
                              a file over 50 MB; ``options`` is not None and
                              not a SketchOptions.
            SketchEmptyError  the picture is one flat colour (nothing drawn),
                              or what was drawn covers fewer than 16 pixels of
                              the original picture.

        Nothing else may escape.  The source is never modified and nothing is
        written to disk.
        """
        ...

    def analyze_layers(
        self,
        base: SketchSource,
        extras: Sequence[SketchLayer] = (),
        options: SketchOptions | None = None,
    ) -> SketchAnalysis:
        """Read a base drawing with extra drawings (items) stacked on it.

        Inputs
            base     the piece's own drawing (see :data:`SketchSource`)
            extras   SketchLayer objects, at most MAX_LAYERS; a list or a
                     tuple; empty is allowed
            options  a SketchOptions, or None for the defaults

        What happens
            Every picture is first read on its own, the way ``analyze`` reads
            one: its own paper is found (G9, G10, G11, G13), so each picture
            knows which of its pixels are drawing.  The extras are placed on
            the base's canvas (see :class:`SketchLayer`) and the pictures are
            stacked: first the extras marked ``under``, in the order given,
            then the base, then the other extras in the order given - a later
            one lies on top.  Where an upper picture has drawing it covers
            what is below.  An ``erase`` extra instead removes whatever lies
            below it wherever it has drawing (that spot becomes paper) and
            shows nothing itself.  The stack is then analysed as ONE drawing -
            its regions, colours and kinds - but what is drawing and what is
            paper has been settled picture by picture and is not judged again
            (rule A9).

        Output - a SketchAnalysis that keeps G3-G13 (reading "the drawing" as
        the whole stack; for G12 the reduction k is counted in the base
        picture's pixels; G13 within each picture only, see A9), G1 and G2 in
        the form rule A8 gives them, and also:
            A1  NO EXTRAS, NO DIFFERENCE.  With ``extras`` empty the result is
                that of ``analyze(base, options)`` - the same label map,
                regions, colours, picture and warnings - with the two
                bookkeeping fields filled in: ``layer_boxes`` has its one
                entry (A3) and ``base_ids`` lists every region as itself.
            A2  ONE DRAWING PER REGION.  No region mixes pixels of different
                pictures.  ``region.layer`` is 0 for the base and k for
                ``extras[k - 1]``; touching areas of the same colour that
                come from different pictures are different regions.  An
                ``erase`` extra has no regions.
            A3  ``layer_boxes`` has ``1 + len(extras)`` entries: for the base
                and for each extra, the box in working pixels of everything
                that picture drew - before covering and rubbing out, cut to
                the raster - or None when it drew nothing there.
            A4  ``base_ids`` has one entry per region of
                ``analyze(base, options)``, in id order: the id, in THIS
                analysis, of the layer-0 region that holds most of what is
                still visible of that region - or None when (almost) nothing
                of it is left.  Promised: a region that no extra touches or
                comes near keeps a successor of the same colour and (within a
                few per cent) the same share of the base drawing; a region
                that is completely covered or rubbed out gets None.
            A5  ``picture`` (with ``keep_picture``) shows the stack as the
                player would see it: each picture's own pixels where it is on
                top, the base's paper colour everywhere else.
                ``background_color`` is the base's paper colour.
            A6  AN EXTRA WITH NOTHING TO SHOW is not an error.  A blank
                picture, or one completely covered or rubbed out, gives a
                warning that names its position in ``extras`` (counting from
                1), and the rest is built normally.  Being outside the canvas
                is NOT such a case: an extra placed wholly beside, above or
                below the base picture is kept and shown there (see
                :class:`SketchLayer`).
            A7  Same inputs give the identical result.
            A8  THE PIECE KEEPS ITS DETAIL.  Putting an item on a piece must
                not make the piece itself coarser.  So the base drawing is
                read at the same resolution as on its own, and the raster
                GROWS to hold whatever sticks out - up to
                ``min(MAX_RASTER, STACK_GROW * work_size)`` on a side, which
                is the limit that replaces G1 for a stack:
                  * when everything drawn, at the base's own resolution,
                    fits that limit, the base's box ``layer_boxes[0]`` is as
                    wide and as high - each within 2 working pixels - as
                    ``silhouette_bbox`` of ``analyze(base, options)``;
                  * only when it does not fit is the whole stack scaled down
                    together, just enough to fit (the longer side of the
                    raster is then within 6 pixels of the limit), and a
                    warning says that the piece is read coarser because an
                    item lies far outside it or is very large.
                As in G2 there is always a background margin: no drawn pixel
                lies on the outermost row or column of the raster.  (G2's
                "fills the raster" speaks of a single drawing; for a stack
                this rule takes its place.)
            A9  PAPER BETWEEN PICTURES STAYS PAPER.  A spot of the stack is
                drawing only where one of the pictures, read on its own, has
                drawing (its strokes and fills, and the paper that picture
                itself encloses - G13 included) and no rubber has removed it.
                Paper that only the pictures TOGETHER surround or nearly
                surround - the gap between a piece and the sword held beside
                it, the space between two items - is never enclosed and never
                becomes part of the model, however narrow its way out.  So:
                  * every region lies inside what its own picture drew:
                    ``layer_boxes[k]`` contains every pixel of every region
                    with ``layer`` k, and it is the box of that picture's own
                    drawing, not of paper next to it;
                  * the number of drawn pixels of the stack is never more
                    than the sum of what each picture draws on its own there
                    (it is less only through covering and rubbing out);
                  * the warning about an opening treated as closed appears
                    only when one of the pictures on its own gives it, and no
                    warning sentence is repeated: a stack whose pictures give
                    the same warning carries it once.
                A rubber is read like any other picture: it rubs wherever its
                picture has drawing, and that includes the paper its own
                outline encloses - on white paper and on a see-through sheet
                alike.  A spot rubbed out of the middle of a piece is a hole
                (background), not a patch of paper colour.
            A10 THE PIECE KEEPS ITS REGIONS.  An item must not change how the
                piece itself is read: a cape behind a piece must not make the
                piece's eyes disappear or turn a solid shape into an outline.
                When the base keeps its own resolution (A8, first case):
                  * every region of ``analyze(base, options)`` of which no
                    pixel is covered or rubbed out by an extra is in the stack
                    with exactly the same pixels (moved by the raster's
                    offset), the same colour and the same ``kind``;
                  * so for the base's regions the smallest size of G5 is
                    counted against the base alone, and their kind (G7) is
                    judged within the base alone - a region of another
                    picture lying next to them changes neither.  Regions of
                    extras are measured against the whole stack as before;
                  * ids and their order (G3) are those of the stack, so they
                    may differ from the base's own - ``base_ids`` (A4) says
                    which is which;
                  * when G6's limit of MAX_REGIONS would be passed, regions
                    of extras are given up before regions of the base.
                (When the stack had to be scaled down - A8, second case -
                only A4 is promised.)

        Errors
            SketchInputError  everything ``analyze`` refuses, for ``base`` and
                              ``options``; ``extras`` is not a list or tuple,
                              has more than MAX_LAYERS entries, or holds
                              something that is not a SketchLayer; an extra's
                              ``source`` is not a usable picture (the message
                              says which extra, counting from 1).
            SketchEmptyError  the base picture is blank (as in ``analyze``),
                              or nothing is left of the whole stack after
                              rubbing out.

        Nothing else may escape.  No source is modified and nothing is
        written to disk.
        """
        ...
