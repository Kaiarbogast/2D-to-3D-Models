"""Plain-word facts about a sketch and its regions (private).

Turns the numbers of a SketchAnalysis into what the rest of the package
works with: for every region a colour name, where it sits, how big it is and
what kind of area it is; for the drawing as a whole whether it can be spun,
which region is its main body, and a few words about its shape and colours.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from contracts.interpret import SPIN_MIN_SOLIDITY, SPIN_MIN_SYMMETRY, InterpretInputError
from contracts.sketch import MAX_LAYERS, MAX_REGIONS, Region, RegionKind, SketchAnalysis

__all__ = ["Drawing", "RegionFacts", "name_color", "read_drawing"]


@dataclass(frozen=True)
class RegionFacts:
    """One region, described in words."""

    id: int
    kind: RegionKind
    area_px: int
    color_name: str
    """What the prompt calls the colour, e.g. 'dark green'."""
    color_family: str
    """The colour without 'light' / 'dark', e.g. 'green' (used to match
    colour words in the description)."""
    position: str
    size: str
    kind_words: str
    inside: int | None = None
    """Id of the one solid region this region lies completely within (looking
    through outline strokes), or None.  Taken as is from ``Region.inside``."""
    layer: int = 0
    """Which drawing the region came from: 0 = the piece's own drawing, above
    0 = an item stacked on it.  Taken as is from ``Region.layer``."""

    @property
    def line(self) -> str:
        """The region's line in the prompt's table."""
        return f"{self.id}: {self.color_name}, {self.position}, {self.size} of drawing, {self.kind_words}"


@dataclass(frozen=True)
class Drawing:
    """The sketch as a whole, plus its regions in words."""

    regions: tuple[RegionFacts, ...]
    """One entry per region, in id order (``regions[i]`` has id ``i + 1``)."""
    symmetric: bool
    """The left and right halves match closely enough for spinning."""
    solid: bool
    """Solid from side to side closely enough for spinning."""
    main_body: int | None
    """Id of the main body: the lowest id whose kind is FILL and whose layer
    is 0.  None when the piece's own drawing has no FILL region at all (which
    only a hand-made analysis can do)."""
    shape_words: str
    """'taller than wide', 'wider than tall' or 'about as tall as wide'."""
    main_colors: tuple[str, ...]
    """The colour names that cover most of the drawing, biggest first (one to
    three of them)."""

    @property
    def can_spin(self) -> bool:
        """Rule B9: spinning the drawing round its centre line keeps its look
        only when it is close to mirror symmetric AND solid from side to side."""
        return self.symmetric and self.solid


def name_color(rgb: tuple[int, int, int]) -> tuple[str, str]:
    """Name an sRGB colour in everyday words.

    Returns ``(name, family)``, e.g. ``("dark green", "green")``.  Works on
    hue, saturation and brightness: very dark is black, colourless is white or
    grey, everything else is named by its hue.
    """
    r, g, b = (min(255, max(0, int(c))) / 255.0 for c in rgb)
    value = max(r, g, b)
    delta = value - min(r, g, b)
    saturation = 0.0 if value <= 0.0 else delta / value

    if value < 0.2:
        return "black", "black"
    if saturation < 0.15:
        if value >= 0.9:
            return "white", "white"
        if value >= 0.65:
            return "light grey", "grey"
        if value >= 0.35:
            return "grey", "grey"
        return "dark grey", "grey"

    if value == r:
        hue = ((g - b) / delta) % 6.0
    elif value == g:
        hue = (b - r) / delta + 2.0
    else:
        hue = (r - g) / delta + 4.0
    hue *= 60.0

    light = saturation < 0.4 and value >= 0.8
    dark = value < 0.45

    def shaded(family: str) -> tuple[str, str]:
        if dark:
            return "dark " + family, family
        if light:
            return "light " + family, family
        return family, family

    if hue < 15.0 or hue >= 345.0:
        if light:
            return "pink", "pink"
        return ("dark red", "red") if dark else ("red", "red")
    if hue < 45.0:
        if saturation < 0.5 and value >= 0.85:
            return "beige", "beige"
        if value < 0.35:
            return "dark brown", "brown"
        if value < 0.75 or saturation < 0.5:
            return "brown", "brown"
        return "orange", "orange"
    if hue < 70.0:
        if value < 0.6:
            return "olive", "olive"
        return ("light yellow", "yellow") if light else ("yellow", "yellow")
    if hue < 165.0:
        return shaded("green")
    if hue < 195.0:
        if light:
            return "light blue", "blue"
        return ("teal", "teal") if value < 0.8 else ("cyan", "teal")
    if hue < 255.0:
        return shaded("blue")
    if hue < 290.0:
        return shaded("purple")
    if value < 0.6:
        return "purple", "purple"
    return "pink", "pink"


_ROWS = ("top", "middle", "bottom")
_COLS = ("left", "center", "right")


def _position(region: Region, bbox: tuple[int, int, int, int]) -> str:
    """Where a region sits, from a 3x3 grid laid over the whole drawing."""
    c0, r0, c1, r1 = bbox
    width = max(1, c1 - c0 + 1)
    height = max(1, r1 - r0 + 1)
    rc0, rr0, rc1, rr1 = region.bbox
    if (rc1 - rc0 + 1) >= 0.75 * width and (rr1 - rr0 + 1) >= 0.75 * height:
        return "all over"
    col = min(2, max(0, int(3.0 * (region.centroid[0] + 0.5 - c0) / width)))
    row = min(2, max(0, int(3.0 * (region.centroid[1] + 0.5 - r0) / height)))
    if row == 1 and col == 1:
        return "center"
    return f"{_ROWS[row]} {_COLS[col]}"


def _size(area_px: int, total_px: int) -> str:
    percent = int(100.0 * area_px / max(1, total_px) + 0.5)
    if percent < 1:
        return "<1%"
    return f"{min(100, percent)}%"


def _inside_id(region: Region, n_regions: int) -> int | None:
    """``region.inside``, checked: None, or the id of another existing region.

    Raises ValueError for anything else (only possible in an analysis that
    was built while skipping its own checks).
    """
    inside = region.inside
    if inside is None:
        return None
    usable = (
        isinstance(inside, int)
        and not isinstance(inside, bool)
        and 1 <= inside <= n_regions
        and inside != region.id
    )
    if not usable:
        raise ValueError("inconsistent analysis")
    return int(inside)


_KIND_WORDS = {
    RegionKind.FILL: "fill",
    RegionKind.OUTLINE: "outline strokes",
    RegionKind.DETAIL: "small detail",
}


def _kind_words(kind: RegionKind, inside: int | None) -> str:
    """What kind of area a region is, in plain words.

    A region is said to sit inside another one exactly when its ``inside`` is
    set, and then with exactly that id.  (``Region.enclosed_by`` is not used:
    for anything drawn with an outline it is only the stroke around it.)
    """
    words = _KIND_WORDS[kind]
    if inside is not None:
        words += f" inside region {inside}"
    return words


def _layer_of(region: Region) -> int:
    """``region.layer``, checked: a whole number 0..MAX_LAYERS.

    Raises ValueError for anything else (only possible in an analysis that
    was built while skipping its own checks).
    """
    layer = region.layer
    if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer <= MAX_LAYERS:
        raise ValueError("inconsistent analysis")
    return int(layer)


TALL_RATIO = 1.25
"""A drawing at least this many times taller than wide is called 'taller than
wide' (and the other way round for 'wider than tall')."""
MAX_MAIN_COLORS = 3
MIN_COLOR_SHARE = 0.05
"""A colour is one of the 'main colours' when it covers at least this share
of the solid areas (the biggest colour always counts)."""


def _shape_words(bbox: tuple[int, int, int, int]) -> str:
    width = max(1, bbox[2] - bbox[0] + 1)
    height = max(1, bbox[3] - bbox[1] + 1)
    if height >= TALL_RATIO * width:
        return "taller than wide"
    if width >= TALL_RATIO * height:
        return "wider than tall"
    return "about as tall as wide"


def _main_colors(facts: list[RegionFacts]) -> tuple[str, ...]:
    """The colour names covering most of the drawing, biggest first.  Outline
    strokes are left out unless the drawing has nothing else."""
    solid = [fact for fact in facts if fact.kind is not RegionKind.OUTLINE] or facts
    area: dict[str, int] = {}
    for fact in solid:
        area[fact.color_name] = area.get(fact.color_name, 0) + fact.area_px
    total = max(1, sum(area.values()))
    ranked = sorted(area, key=lambda name: (-area[name], name))
    keep = [name for name in ranked if area[name] >= MIN_COLOR_SHARE * total] or ranked[:1]
    return tuple(keep[:MAX_MAIN_COLORS])


def read_drawing(analysis: object) -> Drawing:
    """Check ``analysis`` and describe it and each of its regions in words.

    Raises InterpretInputError when ``analysis`` is not a SketchAnalysis, or
    is one whose contents are damaged (which can only happen when it was built
    while skipping its own checks).  Never raises anything else.
    """
    if not isinstance(analysis, SketchAnalysis):
        raise InterpretInputError(
            f"analysis must be a SketchAnalysis (the result of reading a sketch), got {type(analysis).__name__}"
        )
    try:
        regions = analysis.regions
        labels = analysis.labels
        sane = (
            isinstance(regions, tuple)
            and 1 <= len(regions) <= MAX_REGIONS
            and all(isinstance(r, Region) and r.id == i for i, r in enumerate(regions, 1))
            and isinstance(labels, np.ndarray)
            and labels.ndim == 2
            and labels.dtype == np.uint8
            and labels.shape == (analysis.height, analysis.width)
            and labels.size > 0
        )
        if not sane:
            raise ValueError("inconsistent analysis")
        bbox = (
            min(r.bbox[0] for r in regions),
            min(r.bbox[1] for r in regions),
            max(r.bbox[2] for r in regions),
            max(r.bbox[3] for r in regions),
        )
        total = sum(int(r.area_px) for r in regions)
        facts = []
        for region in regions:
            name, family = name_color(region.color)
            kind = RegionKind(region.kind)
            inside = _inside_id(region, len(regions))
            facts.append(
                RegionFacts(
                    id=region.id,
                    kind=kind,
                    area_px=int(region.area_px),
                    color_name=name,
                    color_family=family,
                    position=_position(region, bbox),
                    size=_size(int(region.area_px), total),
                    kind_words=_kind_words(kind, inside),
                    inside=inside,
                    layer=_layer_of(region),
                )
            )
        # the two measures of rule B9 are the analysis's own (one definition)
        symmetry = float(analysis.symmetry)
        solidity = float(analysis.row_solidity)
        main_body = next(
            (fact.id for fact in facts if fact.kind is RegionKind.FILL and fact.layer == 0), None
        )
        return Drawing(
            regions=tuple(facts),
            symmetric=symmetry >= SPIN_MIN_SYMMETRY,
            solid=solidity >= SPIN_MIN_SOLIDITY,
            main_body=main_body,
            shape_words=_shape_words(bbox),
            main_colors=_main_colors(facts),
        )
    except Exception:
        raise InterpretInputError(
            "analysis is damaged: its regions and its region map do not fit together"
        ) from None
