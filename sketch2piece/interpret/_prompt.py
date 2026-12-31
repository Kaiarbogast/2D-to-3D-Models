"""Writing the question for the model (private).

Four pieces: the standing instructions (system prompt), this piece's data
(user message), the JSON schema of the expected reply, and a simple picture
of the numbered regions for models that can see images.

The question comes in two sizes.  The FULL one asks for everything, region
by region.  The BASIC one, for very small or slow models, asks for three
words only - style, thickness and base - and describes the drawing in one
sentence instead of a table of regions.

Every word list in the instructions and in the schema is generated from the
recipe's own enums, so the prompt can never drift away from what the recipe
accepts.  One recipe word is deliberately NOT offered: the build "skip".  A
model is never given the choice of leaving out something the player drew, so
that word appears neither in the instructions nor in the reply schema.
"""

from __future__ import annotations

import io
import json
from enum import Enum
from functools import lru_cache
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from contracts.recipe import BackMode, BaseShape, Build, Layer, Style, Thickness
from contracts.sketch import SketchAnalysis

from ._regions import Drawing, RegionFacts
from ._reply import MODEL_BUILDS

__all__ = [
    "SYSTEM_PROMPT",
    "BASIC_SYSTEM_PROMPT",
    "reply_schema",
    "basic_schema",
    "user_text",
    "basic_user_text",
    "region_map_png",
]

MAX_IMAGE_SIDE = 512
"""Longer side of the region-map picture never exceeds this many pixels."""


# --------------------------------------------------------------------------
# Standing instructions
# --------------------------------------------------------------------------
def _choices(members: Iterable[Enum], notes: dict[Any, str] | None = None) -> str:
    """'"a" (note), "b" or "c"' for the given enum values (a whole enum, or
    some of its members), in their own order."""
    notes = notes or {}
    items = []
    for member in members:
        note = notes.get(member)
        items.append(f'"{member.value}" ({note})' if note else f'"{member.value}"')
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " or " + items[-1]


_STYLE_NOTES = {
    Style.FIGURE: "puffed-up character, animal or object",
    Style.PAWN: "round, turned like a chess pawn or a tower",
    Style.TOKEN: "flat cut-out",
}
_BACK_NOTES = {
    BackMode.MIRROR: "back looks like the front",
    BackMode.PLAIN: "no face details on the back",
}
_BUILD_NOTES = {
    Build.INFLATE: "own puffy shape",
    Build.LATHE: "own round turned shape",
    Build.SLAB: "own flat plate",
    Build.PAINT: "colour only",
}
_LAYER_NOTES = {
    Layer.FRONT: "on top of the body",
    Layer.MIDDLE: "beside it",
    Layer.BACK: "behind it",
}

# The worked example.  It is deliberately an unusual piece, so that a small
# model copying it too closely is easy to spot, and so that it does not
# collide with what people typically type as a description.
#
# Its region lines are worded exactly like the real ones (_regions.py) and
# show the three cases that matter: wings that stick out of the body (plain
# "fill" -> a part behind it), a named thing held in front of the body
# ("inside region 1" -> a part on top of it) and a marking nobody mentioned
# ("inside region 1" -> left as colour).
_EXAMPLE_DESCRIPTION = "a brown owl holding a blue book, grey wings"
_EXAMPLE_REGIONS = (
    "1: brown, center, 55% of drawing, fill",
    "2: grey, middle left, 12% of drawing, fill",
    "3: grey, middle right, 12% of drawing, fill",
    "4: blue, bottom center, 9% of drawing, small detail inside region 1",
    "5: yellow, top center, 2% of drawing, small detail inside region 1",
    "6: black, all over, 10% of drawing, outline strokes",
)
_EXAMPLE_REPLY = {
    "subject": "brown owl with a book",
    "style": Style.FIGURE.value,
    "thickness": Thickness.NORMAL.value,
    "base": BaseShape.DISC.value,
    "back": BackMode.PLAIN.value,
    "parts": [
        {
            "name": "wings",
            "regions": [2, 3],
            "build": Build.INFLATE.value,
            "thickness": Thickness.THIN.value,
            "layer": Layer.BACK.value,
        },
        {
            "name": "book",
            "regions": [4],
            "build": Build.SLAB.value,
            "thickness": Thickness.FLAT.value,
            "layer": Layer.FRONT.value,
        },
    ],
}


def _system_prompt() -> str:
    lines = [
        "You turn a rough sketch of a board game piece into build instructions.",
        "You get a short description and a numbered list of the colour regions found in the sketch. "
        "If a picture is attached, it shows the same regions with their numbers.",
        "Reply with ONE JSON object and nothing else.",
        "",
        "Fields:",
        '"subject": a few words naming the piece.',
        f'"style": {_choices(Style, _STYLE_NOTES)}.',
        f'"thickness": {_choices(Thickness)} - how deep the main body is.',
        f'"base": {_choices(BaseShape)} - the stand under the piece.',
        f'"back": {_choices(BackMode, _BACK_NOTES)}.',
        '"parts": ONLY the regions that need their own shape instead of being colour on the main body '
        "(wings, a shield, a hat). Each part has",
        '  "name": what it is,',
        '  "regions": [region numbers],',
        f'  "build": {_choices(MODEL_BUILDS, _BUILD_NOTES)},',
        f'  "thickness": {_choices(Thickness)},',
        f'  "layer": {_choices(Layer, _LAYER_NOTES)}.',
        "The biggest region is usually the main body: do not list it.",
        "Every region stays on the piece: one you do not list is simply part of the main body.",
        '"inside region N" means the region lies completely within region N, like an eye on a face.',
        "Eyes, mouths, stripes, outlines and other markings are colour only: "
        f'do not list them, or use "{Build.PAINT.value}".',
        f'Wings, capes and tails stick out of the body and are usually "{Thickness.THIN.value}" '
        f'and "{Layer.BACK.value}". '
        f'Things held in front (shield, book) are "{Layer.FRONT.value}", '
        "also when they lie inside the body.",
        'Use only region numbers from the list. If nothing needs its own shape, use "parts": [].',
        "",
        "Example",
        f"Description: {_EXAMPLE_DESCRIPTION}",
        "Regions:",
        *_EXAMPLE_REGIONS,
        "Reply:",
        json.dumps(_EXAMPLE_REPLY),
    ]
    return "\n".join(lines)


SYSTEM_PROMPT = _system_prompt()
"""The standing instructions.  The same for every piece: nothing the user
typed ever goes in here."""


# --------------------------------------------------------------------------
# This piece's data
# --------------------------------------------------------------------------
def user_text(description: str, facts: Sequence[RegionFacts]) -> str:
    """The user message: the (already cleaned) description and the region table."""
    lines = [
        "Description: " + (description if description else "(none given)"),
        "Regions:",
        *(fact.line for fact in facts),
        "Reply with ONE JSON object for this piece and nothing else.",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Reply schema
# --------------------------------------------------------------------------
def _word(members: Iterable[Enum]) -> dict[str, Any]:
    """A word from a fixed list: a whole enum, or some of its members."""
    return {"type": "string", "enum": [member.value for member in members]}


def reply_schema() -> dict[str, Any]:
    """JSON Schema of the reply, built from the recipe enums.

    Kept to the plain subset (type / properties / enum / items / required)
    that the constrained-output engines of local model servers understand.
    A part's ``build`` may be any recipe build except "skip" (see the top of
    this file).  A new dict is returned on every call.
    """
    part = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "regions": {"type": "array", "items": {"type": "integer"}},
            "build": _word(MODEL_BUILDS),
            "thickness": _word(Thickness),
            "layer": _word(Layer),
        },
        "required": ["name", "regions", "build"],
    }
    return {
        "type": "object",
        "properties": {
            "subject": {"type": "string"},
            "style": _word(Style),
            "thickness": _word(Thickness),
            "base": _word(BaseShape),
            "back": _word(BackMode),
            "parts": {"type": "array", "items": part},
        },
        "required": ["subject", "style", "thickness", "parts"],
    }


# --------------------------------------------------------------------------
# The short question (Questions.BASIC)
# --------------------------------------------------------------------------
BASIC_FIELDS: tuple[tuple[str, type[Enum]], ...] = (
    ("style", Style),
    ("thickness", Thickness),
    ("base", BaseShape),
)
"""The three things the short question asks, each a choice from one enum."""

# The wording of the one sentence about the drawing.  "match" and "one solid
# shape" together are exactly "this drawing can be spun" (rule B9), which is
# what the instructions tie the "pawn" answer to.
_SIDES_MATCH = "left and right sides match"
_SIDES_DIFFER = "left and right sides differ"
_ONE_SOLID_SHAPE = "one solid shape"
_HAS_GAPS = "with gaps between its parts"

_BASIC_STYLE_NOTES = {
    Style.FIGURE: "puffed up like a balloon. Right for people, animals and most things. Use it when unsure.",
    Style.PAWN: (
        "spun round like a chess pawn, a bottle or a tower. "
        f"Only when the drawing's {_SIDES_MATCH} and it is {_ONE_SOLID_SHAPE}."
    ),
    Style.TOKEN: "a flat cut-out, like a coin or a cardboard figure.",
}

# The one tiny example.  Its answer is the everyday one on purpose: a very
# small model that simply copies the example then does no harm.
_BASIC_EXAMPLE_DESCRIPTION = "a brown owl"
_BASIC_EXAMPLE_REPLY = {
    "style": Style.FIGURE.value,
    "thickness": Thickness.NORMAL.value,
    "base": BaseShape.DISC.value,
}


def _drawing_line(shape_words: str, symmetric: bool, solid: bool, colors: Sequence[str]) -> str:
    """The drawing as a whole in one sentence: tall or wide, symmetric or
    not, solid or not, and its main colours."""
    return (
        f"Drawing: {shape_words}, {_SIDES_MATCH if symmetric else _SIDES_DIFFER}, "
        f"{_ONE_SOLID_SHAPE if solid else _HAS_GAPS}. Main colours: {', '.join(colors)}."
    )


def _basic_system_prompt() -> str:
    lines = [
        "You help turn a player's drawing into a board game piece.",
        "You get a short description of the piece and a few words about the drawing. "
        "If a picture is attached, it shows the drawing; ignore the numbers on it.",
        "Choose three words. Reply with ONE JSON object and nothing else.",
        "",
        '"style" - how the piece is made:',
        *(
            f'  "{member.value}": {_BASIC_STYLE_NOTES[member]}' if member in _BASIC_STYLE_NOTES else f'  "{member.value}"'
            for member in Style
        ),
        f'"thickness" - how deep the piece is: {_choices(Thickness)}. '
        f'Use "{Thickness.NORMAL.value}" when unsure, "{Thickness.ROUND.value}" for fat things, '
        f'"{Thickness.THIN.value}" for slim things.',
        f'"base" - the stand under the piece: {_choices(BaseShape)}. '
        f'Use "{BaseShape.DISC.value}" unless the description asks for something else.',
        "",
        "Example",
        f"Description: {_BASIC_EXAMPLE_DESCRIPTION}",
        _drawing_line("taller than wide", True, True, ("brown", "yellow")),
        "Reply:",
        json.dumps(_BASIC_EXAMPLE_REPLY),
    ]
    return "\n".join(lines)


BASIC_SYSTEM_PROMPT = _basic_system_prompt()
"""The standing instructions of the short question.  The same for every
piece: nothing the user typed ever goes in here."""


def basic_user_text(description: str, drawing: Drawing) -> str:
    """The user message of the short question: the (already cleaned)
    description and one sentence about the drawing as a whole.  No table of
    regions - no line starts with a region number."""
    asked = [f'"{name}"' for name, _ in BASIC_FIELDS]
    lines = [
        "Description: " + (description if description else "(none given)"),
        _drawing_line(drawing.shape_words, drawing.symmetric, drawing.solid, drawing.main_colors),
        f"Reply with ONE JSON object holding {', '.join(asked[:-1])} and {asked[-1]}, and nothing else.",
    ]
    return "\n".join(lines)


def basic_schema() -> dict[str, Any]:
    """JSON Schema of the short reply: exactly style, thickness and base, all
    three required, their word lists the recipe's own.  A new dict is
    returned on every call."""
    return {
        "type": "object",
        "properties": {name: _word(enum_cls) for name, enum_cls in BASIC_FIELDS},
        "required": [name for name, _ in BASIC_FIELDS],
    }


# --------------------------------------------------------------------------
# Region-map picture
# --------------------------------------------------------------------------
def _depth_map(labels: np.ndarray) -> np.ndarray:
    """For every drawn pixel, how many pixels it is away from the edge of its
    own region (1 = on the edge).  Background is 0."""
    height, width = labels.shape
    padded = np.zeros((height + 2, width + 2), dtype=labels.dtype)
    padded[1:-1, 1:-1] = labels
    drawn = labels > 0
    alive = (
        drawn
        & (labels == padded[:-2, 1:-1])
        & (labels == padded[2:, 1:-1])
        & (labels == padded[1:-1, :-2])
        & (labels == padded[1:-1, 2:])
    )
    depth = drawn.astype(np.int32)
    frame = np.zeros((height + 2, width + 2), dtype=bool)
    while alive.any():
        depth += alive
        frame[1:-1, 1:-1] = alive
        alive = alive & frame[:-2, 1:-1] & frame[2:, 1:-1] & frame[1:-1, :-2] & frame[1:-1, 2:]
    return depth


@lru_cache(maxsize=32)
def _font(size: int) -> Any:
    try:
        return ImageFont.load_default(size=size)
    except Exception:  # a Pillow built without scalable fonts
        return ImageFont.load_default()


def _draw_number(draw: ImageDraw.ImageDraw, image_size: tuple[int, int], x: float, y: float, text: str, size: int) -> None:
    """Write a region number centred on (x, y): white with a dark edge, which
    stays readable on any colour."""
    font = _font(size)
    stroke = max(2, size // 8)
    try:
        left, top, right, bottom = draw.textbbox((x, y), text, font=font, anchor="mm", stroke_width=stroke)
        # keep the whole number inside the picture
        x += max(0.0, -left) - max(0.0, right - image_size[0])
        y += max(0.0, -top) - max(0.0, bottom - image_size[1])
        draw.text(
            (x, y), text, font=font, fill=(255, 255, 255), anchor="mm",
            stroke_width=stroke, stroke_fill=(0, 0, 0),
        )
    except Exception:
        # plain bitmap font: no centring and no edge, so use a dark box instead
        font = ImageFont.load_default()
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        w, h = right - left, bottom - top
        x0 = min(max(0.0, x - w / 2.0), max(0.0, image_size[0] - w))
        y0 = min(max(0.0, y - h / 2.0), max(0.0, image_size[1] - h))
        draw.rectangle((x0 - 1, y0 - 1, x0 + w + 1, y0 + h + 1), fill=(0, 0, 0))
        draw.text((x0 - left, y0 - top), text, font=font, fill=(255, 255, 255))


def region_map_png(analysis: SketchAnalysis) -> bytes:
    """Draw the region map as a PNG with each region's id written on it.

    Each region is painted in its flat colour on the paper colour, the map is
    enlarged with hard pixel edges so the longer side is at most
    MAX_IMAGE_SIDE, and every id is written at the spot of its region that is
    farthest from the region's edge.  The same analysis always gives the
    same bytes.
    """
    labels = np.asarray(analysis.labels)
    height, width = labels.shape

    palette = np.empty((256, 3), dtype=np.uint8)
    palette[:] = np.asarray(analysis.background_color, dtype=np.uint8)
    for region in analysis.regions:
        palette[region.id] = np.asarray(region.color, dtype=np.uint8)

    scale = max(1, MAX_IMAGE_SIDE // max(height, width))
    pixels = palette[labels]
    if scale > 1:
        pixels = np.repeat(np.repeat(pixels, scale, axis=0), scale, axis=1)
    image = Image.fromarray(np.ascontiguousarray(pixels))

    try:
        depth = _depth_map(labels)
        draw = ImageDraw.Draw(image)
        # big regions first, so the numbers of small ones end up on top
        for region in sorted(analysis.regions, key=lambda r: (-r.area_px, r.id)):
            inside = np.where(labels == region.id, depth, 0)
            deepest = int(inside.max())
            if deepest < 1:
                continue
            rows, cols = np.nonzero(inside == deepest)
            # several equally deep spots: aim for the middle of them ...
            row, col = float(rows.mean()), float(cols.mean())
            around = inside[int(row) : int(np.ceil(row)) + 1, int(col) : int(np.ceil(col)) + 1]
            if not (around == deepest).all():
                # ... unless the middle is not one of them (a ring, an L shape):
                # then take the deep spot nearest to the middle
                pick = int(np.argmin((rows - row) ** 2 + (cols - col) ** 2))
                row, col = float(rows[pick]), float(cols[pick])
            size = int(min(30, max(12, 1.5 * deepest * scale)))
            _draw_number(draw, image.size, (col + 0.5) * scale, (row + 0.5) * scale, str(region.id), size)
    except Exception:
        # the numbers are a help, not a must: a picture without (all of) them
        # is still a valid region map
        pass

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
