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

PICTURE COORDINATES
    Column 0 is the left edge, row 0 is the TOP edge (normal image layout).
    ``labels[row, col]`` holds the region id of that pixel; 0 means background.
"""

from __future__ import annotations

import os
from enum import Enum
from typing import Iterable, Protocol, Sequence, Union, runtime_checkable

import numpy as np
from pydantic import Field, field_serializer, field_validator, model_validator

from .common import RGB, ContractModel, Sketch2PieceError, as_array

__all__ = [
    "MAX_REGIONS",
    "MIN_RASTER",
    "MAX_RASTER",
    "RegionKind",
    "Region",
    "SketchAnalysis",
    "SketchOptions",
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
"""Allowed width/height (in pixels) of the working region map."""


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
    """Thin dark strokes drawn around or across the fills (line art)."""
    DETAIL = "detail"
    """A small mark sitting completely inside one other region (eye, button)."""


class Region(ContractModel):
    """One colour area of the drawing.

    Everything except ``color`` and ``kind`` is *derived* from the label map
    (and, for ``inside``, from which regions are outlines) by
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


def derive_regions(
    labels: object,
    colors: Sequence[RGB],
    kinds: Sequence[RegionKind] | None = None,
) -> tuple[Region, ...]:
    """Compute the canonical Region records for a label map.

    This is the single definition of the derived numbers (area, bbox,
    centroid, neighbours, touches_background, enclosed_by, inside).

    Inputs
        labels  2-D array of region ids, 0 = background, ids 1..N with no gaps
        colors  N colours, ``colors[i]`` belongs to region id ``i + 1``
        kinds   N kinds, or None meaning "all FILL"

    Output
        N Region records ordered by id.

    Errors (``ValueError``)
        * labels is not a 2-D array of whole numbers 0..255
        * labels is all background (N == 0), or N > MAX_REGIONS
        * an id between 1 and N never appears (gap)
        * ``colors`` / ``kinds`` do not have exactly N entries
        * an entry of ``kinds`` is not a RegionKind (or its text value)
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

    Build one from scratch with :meth:`from_labels` - it fills in all derived
    numbers for you.
    """

    width: int = Field(ge=MIN_RASTER, le=MAX_RASTER)
    height: int = Field(ge=MIN_RASTER, le=MAX_RASTER)
    labels: np.ndarray
    regions: tuple[Region, ...] = Field(min_length=1, max_length=MAX_REGIONS)
    background_color: RGB = (255, 255, 255)
    warnings: tuple[str, ...] = ()
    """Plain-language notes about anything unusual in the picture."""

    @field_validator("labels", mode="before")
    @classmethod
    def _coerce_labels(cls, value: object) -> np.ndarray:
        return as_array(value, dtype=np.uint8, shape=(None, None), name="labels")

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
            self.labels, [r.color for r in self.regions], [r.kind for r in self.regions]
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
    ) -> "SketchAnalysis":
        """Build an analysis from a label map, computing every derived number.

        Raises ``ValueError`` (pydantic's ValidationError is a ValueError) for
        any input that would break the invariants above.
        """
        lab = as_array(labels, dtype=np.uint8, shape=(None, None), name="labels")
        regions = derive_regions(lab, colors, kinds)
        return cls(
            width=lab.shape[1],
            height=lab.shape[0],
            labels=lab,
            regions=regions,
            background_color=background_color,
            warnings=tuple(warnings),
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
                OUTLINE = dark, thin, stroke-like line art - a stroke is at
                least three times longer (along its bounding box) than it is
                thick, at any size, so the small ring around an eye is an
                outline too, while a round pupil is not;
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

        Warnings (in ``SketchAnalysis.warnings``, never raised)
            * no background could be found, the whole picture was used
            * the picture was very small and has been enlarged
            * several colours were merged because of ``max_colors``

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
