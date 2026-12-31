"""Plain-word facts about the regions of a sketch (private).

Turns the numbers of a SketchAnalysis into words a text-only model (and the
keyword rules) can use: a colour name, where the region sits, how big it is
and what kind of area it is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from contracts.interpret import InterpretInputError
from contracts.sketch import MAX_REGIONS, Region, RegionKind, SketchAnalysis

__all__ = ["RegionFacts", "name_color", "region_facts"]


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

    @property
    def line(self) -> str:
        """The region's line in the prompt's table."""
        return f"{self.id}: {self.color_name}, {self.position}, {self.size} of drawing, {self.kind_words}"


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


def region_facts(analysis: object) -> tuple[RegionFacts, ...]:
    """Check ``analysis`` and describe each of its regions in words.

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
                )
            )
        return tuple(facts)
    except Exception:
        raise InterpretInputError(
            "analysis is damaged: its regions and its region map do not fit together"
        ) from None
