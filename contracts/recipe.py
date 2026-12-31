"""The recipe: the small, editable description of how to build a piece.

WHY IT EXISTS
    The recipe is the hand-off between "understanding" and "building".
    The AI model (or the no-AI fallback rules, or a person with a text editor)
    fills it in; the shape builder follows it.  It is deliberately tiny and
    made of fixed word choices so that even a very small local model can fill
    it in reliably, and so a person can read and tweak it.

    It is saved next to every piece as ``recipe.json``.  Change a word, rebuild,
    and the piece changes - no AI needed for the second run.

HOW A PIECE IS BUILT FROM IT (the meaning of every field)
    1. Every region of the sketch starts out as *paint*: just colour on the
       surface of one single body made from the whole outline of the drawing.
       ``style`` says how that body is made and ``thickness`` how deep it is.
    2. ``parts`` lists the exceptions: regions that should be their own piece
       of geometry (thin wings behind the body, a flat shield in front, a round
       hat), or left out altogether.
    3. ``base`` adds the stand the piece sits on.
    4. ``back`` says what the side you did not draw looks like.

    An empty recipe (all defaults) therefore always builds something sensible:
    one puffed-up body, coloured like the drawing, on a disc.

FILE FORMAT
    JSON.  ``Recipe.model_validate_json(text)`` reads it (raising pydantic's
    ValidationError, which is a ValueError, on anything wrong - including
    unknown or misspelled fields) and ``recipe.model_dump_json(indent=2)``
    writes it.  A plain ``dict`` works the same way via ``model_validate``.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import Field, field_validator, model_validator

from .common import RGB, ContractModel
from .sketch import MAX_REGIONS

__all__ = [
    "Style",
    "Thickness",
    "Build",
    "Layer",
    "BaseShape",
    "BackMode",
    "THICKNESS_FACTOR",
    "STYLE_BUILD",
    "DEFAULT_BASE_COLOR",
    "Part",
    "Tuning",
    "Recipe",
]


class Style(str, Enum):
    """How the main body is made from the drawing's outline."""

    FIGURE = "figure"
    """Puffed up like a balloon or a gingerbread figure: wide areas get fat,
    narrow areas stay slim.  Right for characters, animals and most objects."""
    PAWN = "pawn"
    """Spun around its vertical centre line like something turned on a lathe:
    every horizontal slice is a circle.  Right for chess-style pawns, towers,
    bottles."""
    TOKEN = "token"
    """A flat slab cut to the outline, like a thick cardboard standee or coin."""


class Thickness(str, Enum):
    """Front-to-back depth, as a share of the natural 'fully round' depth."""

    FLAT = "flat"
    THIN = "thin"
    NORMAL = "normal"
    ROUND = "round"


THICKNESS_FACTOR: dict[Thickness, float] = {
    Thickness.FLAT: 0.25,
    Thickness.THIN: 0.5,
    Thickness.NORMAL: 0.75,
    Thickness.ROUND: 1.0,
}
"""Depth multiplier for each word.  1.0 = as deep as it is wide at that spot
(a circular cross-section); 0.25 = a quarter of that."""


class Build(str, Enum):
    """How one listed part is made."""

    INFLATE = "inflate"
    """Its own puffed-up blob (see Style.FIGURE)."""
    LATHE = "lathe"
    """Its own spun shape (see Style.PAWN)."""
    SLAB = "slab"
    """Its own flat slab (see Style.TOKEN)."""
    PAINT = "paint"
    """No geometry of its own: just colour on the body.  This is what every
    unlisted region is anyway; listing it only documents what the region is."""
    SKIP = "skip"
    """Left out completely: not built, not coloured (e.g. a ground shadow)."""


class Layer(str, Enum):
    """Where a separately built part sits, front to back."""

    FRONT = "front"
    """On top of the body, toward the viewer.  The body carries on underneath
    it (a shield held in front of the chest, a nose)."""
    MIDDLE = "middle"
    """In the same plane as the body, joined at its edge (an arm held out)."""
    BACK = "back"
    """Behind the body (wings, tail, cape)."""


class BaseShape(str, Enum):
    DISC = "disc"
    SQUARE = "square"
    NONE = "none"
    """No stand; the bottom of the piece is cut flat so it can still sit."""


class BackMode(str, Enum):
    """What the undrawn back of the piece looks like."""

    MIRROR = "mirror"
    """Exactly the front again, every colour detail included."""
    PLAIN = "plain"
    """Large colour areas carry round to the back, but small details and
    outline strokes (eyes, mouth, buttons) are left off."""


STYLE_BUILD: dict[Style, Build] = {
    Style.FIGURE: Build.INFLATE,
    Style.PAWN: Build.LATHE,
    Style.TOKEN: Build.SLAB,
}
"""The building method each style uses for the main body."""

DEFAULT_BASE_COLOR: RGB = (58, 58, 64)
"""Stand colour used when ``Recipe.base_color`` is None (a dark neutral grey)."""


class Part(ContractModel):
    """One exception to 'everything is paint on the main body'."""

    name: str = Field("part", min_length=1, max_length=40)
    """A label for humans ('wings', 'shield').  Not used for building."""
    regions: tuple[int, ...] = Field(min_length=1, max_length=MAX_REGIONS)
    """Which sketch regions (by id) make up this part.  No repeats."""
    build: Build
    thickness: Thickness | None = None
    """Depth of this part.  None = the natural choice for its build
    (INFLATE -> NORMAL, LATHE -> ROUND, SLAB -> FLAT)."""
    thickness_scale: float = Field(1.0, ge=0.1, le=3.0)
    """Fine adjustment on top of ``thickness``: 1.2 = 20 % deeper."""
    layer: Layer = Layer.MIDDLE

    @field_validator("regions")
    @classmethod
    def _regions_valid(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        for rid in value:
            if not 1 <= rid <= MAX_REGIONS:
                raise ValueError(f"region id {rid} is out of range 1..{MAX_REGIONS}")
        if len(set(value)) != len(value):
            raise ValueError("a region id is listed twice in the same part")
        return value


class Tuning(ContractModel):
    """Numbers a person may want to nudge.  The AI never fills these in."""

    height_mm: float = Field(40.0, ge=5.0, le=500.0)
    """Total height of the finished piece, stand included, in millimetres."""
    base_height_mm: float | None = Field(None, ge=0.5, le=100.0)
    """Thickness of the stand.  None = 8 % of ``height_mm``."""
    base_scale: float = Field(0.85, ge=0.5, le=3.0)
    """Stand width compared with the drawing's width (1.0 = same width)."""
    thickness_scale: float = Field(1.0, ge=0.1, le=3.0)
    """Makes the whole piece deeper (>1) or shallower (<1)."""
    smooth: int = Field(2, ge=0, le=10)
    """Surface smoothing passes.  0 keeps every wobble of the sketch."""
    paint_outlines: bool = True
    """False = outline strokes are not painted on; the neighbouring fill
    colour is used instead."""
    flat_colors: bool = False
    """False (the default) = the front of the model shows the player's own
    picture, stroke for stroke (contracts/shape.py, G14).  True = colour the
    model with the flattened region colours only, as earlier versions did."""
    mesh_step: int = Field(2, ge=1, le=8)
    """How coarse the surface may be: the spacing of the building grid in
    working pixels of the drawing.  1 = finest surface and by far the most
    triangles; each step up cuts the triangle count roughly by the square
    (2 -> a quarter, 4 -> a sixteenth), which is what games want.  Small
    drawings are built finer than asked so they never come out blocky (see
    contracts/shape.py, G15).  Colour is not affected: the texture is always
    painted at full detail."""
    texture_size: int = Field(2048, ge=256, le=4096)
    """Side, in pixels, of the square colour texture that travels with the
    model."""

    @model_validator(mode="after")
    def _base_fits(self) -> "Tuning":
        if self.base_height_mm is not None and self.base_height_mm > 0.5 * self.height_mm:
            raise ValueError("base_height_mm may be at most half of height_mm")
        return self


class Recipe(ContractModel):
    """Everything needed to turn an analysed sketch into a piece."""

    version: Literal[1] = 1
    subject: str = Field("", max_length=80)
    """What the piece is, in a few words ('green dragon').  For humans only."""
    style: Style = Style.FIGURE
    thickness: Thickness = Thickness.NORMAL
    """Depth of the main body."""
    base: BaseShape = BaseShape.DISC
    base_color: RGB | None = None
    """Stand colour; None = DEFAULT_BASE_COLOR."""
    back: BackMode = BackMode.PLAIN
    parts: tuple[Part, ...] = Field((), max_length=MAX_REGIONS)
    tuning: Tuning = Tuning()
