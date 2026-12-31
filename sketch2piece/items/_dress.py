"""``dress``: extend a piece's own recipe so that it builds the piece with its
items on.

Private to ``sketch2piece.items``; ``dress`` is exported by the package.
Rules W5-W8 of ``contracts/items.py``.
"""

from __future__ import annotations

import math

from contracts.items import DressResult, Item, ItemsInputError, Outfit, Placement
from contracts.recipe import BaseShape, Build, Layer, Part, Recipe, Thickness, Tuning
from contracts.sketch import MAX_REGIONS, SketchAnalysis

from ._checks import limits, quote, require_model, require_outfit

_PART_LAYER = {
    Placement.FRONT: Layer.FRONT,
    Placement.BESIDE: Layer.MIDDLE,
    Placement.BEHIND: Layer.BACK,
}
"""Where the part of an item sits, for the three placements that are built as
a shape of their own.  PAINTED and ERASE items get no part."""

_STAND_SHARE = 0.08
"""Thickness of the stand as a share of the piece's height when the recipe
does not give one (contracts/recipe.py, ``Tuning.base_height_mm``)."""

_STAND_MOST = 0.5
"""The stand may be at most this share of the piece's height (the rule
``Tuning`` checks)."""


def dress(recipe: Recipe, outfit: Outfit, analysis: SketchAnalysis) -> DressResult:
    """Extend the piece's recipe so that it builds the piece with its items on.

    Inputs
        recipe    the BASE recipe: how the piece is built on its own.  Its
                  region numbers are those of the piece's drawing read on its
                  own.
        outfit    what the piece wears - an ``Outfit``; it may be empty
        analysis  the stacked drawing, read as one: the result of
                  ``analyze_layers(base, item_layers(outfit, pictures))``

    Output - a ``DressResult``: a recipe that is always a valid ``Recipe``,
    and plain-language warnings (about the piece's parts first, then about
    the items, then about the size).
        W5  The piece is carried over.  Every part of the base recipe keeps
            its name, build, thickness, thickness_scale and layer; its region
            numbers are translated through ``analysis.base_ids`` (old number
            ``i`` becomes ``base_ids[i - 1]``), in the order the part listed
            them.  A number is left out, with one warning each, when it
            translates to None (that region is covered or rubbed out), when
            it lies beyond the list, or when its new number is already taken
            - by an earlier part, or earlier in the same part (two regions
            of the piece's drawing that have become one).  A part left
            without any number is left out, with one more warning.  When
            ``analysis.base_ids`` is empty the parts are kept exactly as they
            are.
        W6  One part per item.  After those, in outfit order, each shown
            item worn FRONT, BESIDE or BEHIND gets a part: named after the
            item, listing every region of the analysis that came from the
            item's drawing (ascending), build INFLATE, the item's thickness
            (THIN when it has none), layer FRONT / MIDDLE / BACK.  PAINTED
            and ERASE items get no part.  An item with no regions in the
            analysis gets no part, and - unless it is an ERASE item - a
            warning that nothing of it is visible.  A recipe holds at most
            MAX_REGIONS parts: item parts beyond that are left off, each
            with a warning.
        W7  The piece keeps its size.  When items were stacked and the
            stack is taller or shorter (in rows) than the piece's own
            drawing, ``tuning.height_mm`` becomes
            ``b + (H0 - b) * D1 / D0`` and, when there is a stand,
            ``tuning.base_height_mm`` is set to the stand's thickness b so
            that it stays as it was.  Both are kept inside what ``Tuning``
            allows; a warning says so whenever a limit made a difference.
            Otherwise the tuning is the base recipe's, unchanged.
        W8  Everything else - subject, style, thickness, base, base_color,
            back and every other tuning value - is the base recipe's.
        Nothing handed in is changed.  Same inputs, same result.

    Errors
        ItemsInputError  ``recipe`` is not a Recipe, ``outfit`` is not an
                         Outfit or ``analysis`` is not a SketchAnalysis (None,
                         a dict, text, a damaged instance, ...); or the
                         analysis does not belong to this outfit: the outfit
                         shows items but ``analysis.layer_boxes`` does not
                         have exactly one entry more than there are shown
                         items, or it shows no items but ``layer_boxes`` has
                         more than one entry.  (An outfit that is empty or
                         all hidden goes with an analysis whose
                         ``layer_boxes`` is empty or has one entry; the
                         result is then the piece on its own.)
    """
    recipe = require_model(recipe, Recipe, "recipe", "a Recipe (how the piece is built on its own)")
    outfit = require_outfit(outfit)
    analysis = require_model(
        analysis,
        SketchAnalysis,
        "analysis",
        "a SketchAnalysis (the piece's drawing and its item drawings, read as one)",
    )
    shown = outfit.shown
    _require_same_stack(len(shown), len(analysis.layer_boxes))

    notes: list[str] = []
    parts = _carry_parts(recipe.parts, analysis.base_ids, notes)
    _add_item_parts(parts, shown, analysis, notes)
    tuning = _keep_size(recipe, analysis, notes)

    fields = {name: getattr(recipe, name) for name in Recipe.model_fields}
    fields["parts"] = tuple(parts)
    fields["tuning"] = tuning
    return DressResult(recipe=Recipe.model_validate(fields), warnings=tuple(notes))


# --------------------------------------------------------------------------
# Does the analysis belong to the outfit?
# --------------------------------------------------------------------------
def _require_same_stack(shown: int, boxes: int) -> None:
    """``shown`` = how many items the outfit shows; ``boxes`` = how many
    drawings the analysis was made from (``len(analysis.layer_boxes)``;
    0 = a single drawing read on its own)."""
    if boxes == shown + 1 or (shown == 0 and boxes == 0):
        return
    if boxes == 0:
        made_from = "the piece's drawing alone (its layer_boxes is empty)"
    else:
        made_from = (
            f"the piece's drawing and {_count(boxes - 1, 'item drawing')} "
            f"(its layer_boxes has {_count(boxes, 'entry', 'entries')})"
        )
    if shown == 0:
        expected = "the outfit shows no items, so layer_boxes should be empty or have 1 entry"
    else:
        expected = f"the outfit shows {_count(shown, 'item')}, so layer_boxes should have {shown + 1} entries"
    raise ItemsInputError(
        f"analysis: this reading of the drawings does not belong to this outfit. It was made from {made_from}, "
        f"but {expected}. Read the drawings again with this outfit."
    )


def _count(number: int, one: str, many: str | None = None) -> str:
    return f"{number} {one if number == 1 else (many or one + 's')}"


# --------------------------------------------------------------------------
# W5 - carry the piece's own parts over
# --------------------------------------------------------------------------
def _carry_parts(base_parts: tuple[Part, ...], base_ids: tuple[int | None, ...], notes: list[str]) -> list[Part]:
    if not base_ids:  # nothing was stacked: the numbers still mean what they meant
        return list(base_parts)
    taken: dict[int, int] = {}  # new region number -> position of the part that has it
    carried: list[Part] = []
    for position, part in enumerate(base_parts, start=1):
        label = f"Part {position} of the piece ({quote(part.name)})"
        kept: list[int] = []
        for old in part.regions:
            if old > len(base_ids):
                notes.append(
                    f"{label}: its recipe names region {old}, but the piece's own drawing has only "
                    f"{_count(len(base_ids), 'region')}; that number was left out."
                )
                continue
            new = base_ids[old - 1]
            if new is None:
                notes.append(
                    f"{label}: region {old} of the piece's drawing can no longer be seen - an item covers it "
                    "or has rubbed it out - so it was left out of the part."
                )
            elif taken.get(new) == position:
                notes.append(
                    f"{label}: region {old} of the piece's drawing is now the same region as another one of "
                    "this part, so it is listed only once."
                )
            elif new in taken:
                owner = base_parts[taken[new] - 1]
                notes.append(
                    f"{label}: region {old} of the piece's drawing is already used by part {taken[new]} "
                    f"({quote(owner.name)}), so it was left out here."
                )
            else:
                taken[new] = position
                kept.append(new)
        if not kept:
            notes.append(f"{label} is not built: nothing is left of the regions it was made of.")
            continue
        if tuple(kept) == part.regions:
            carried.append(part)
        else:
            fields = {name: getattr(part, name) for name in Part.model_fields}
            fields["regions"] = tuple(kept)
            carried.append(Part.model_validate(fields))
    return carried


# --------------------------------------------------------------------------
# W6 - one part per item that is built as a shape of its own
# --------------------------------------------------------------------------
def _add_item_parts(parts: list[Part], shown: tuple[Item, ...], analysis: SketchAnalysis, notes: list[str]) -> None:
    """Appends to ``parts`` (and to ``notes``)."""
    by_drawing: dict[int, list[int]] = {}  # layer number -> region ids
    for region in analysis.regions:
        by_drawing.setdefault(region.layer, []).append(region.id)
    for number, item in enumerate(shown, start=1):  # the k-th shown item is layer k (W4)
        regions = tuple(sorted(by_drawing.get(number, ())))
        if not regions:
            if item.placement is not Placement.ERASE:
                notes.append(
                    f"Nothing of the item {quote(item.id)} is visible - its drawing is blank, lies off the "
                    "piece's canvas or is completely covered - so it adds nothing to the piece."
                )
            continue
        layer = _PART_LAYER.get(item.placement)
        if layer is None:  # painted on, or an eraser: no shape of its own
            continue
        if len(parts) >= MAX_REGIONS:
            notes.append(
                f"The item {quote(item.id)} is not built as a shape of its own: the recipe already has "
                f"{MAX_REGIONS} parts, the most there can be. It is shown as part of the piece's body instead."
            )
            continue
        parts.append(
            Part(
                name=item.id,
                regions=regions,
                build=Build.INFLATE,
                thickness=item.thickness if item.thickness is not None else Thickness.THIN,
                layer=layer,
            )
        )


# --------------------------------------------------------------------------
# W7 - the piece keeps its size
# --------------------------------------------------------------------------
def _rows(box: tuple[int, int, int, int]) -> int:
    """Height in rows of a box (col_min, row_min, col_max, row_max)."""
    return box[3] - box[1] + 1


def _allowed(field: str) -> tuple[float, float]:
    """The smallest and largest value ``Tuning`` allows for a field."""
    low, high = limits(Tuning, field)
    return (-math.inf if low is None else low, math.inf if high is None else high)


def _mm(value: float) -> str:
    return f"{value:.4g} mm"


def _keep_size(recipe: Recipe, analysis: SketchAnalysis, notes: list[str]) -> Tuning:
    tuning = recipe.tuning
    if not analysis.layer_boxes:
        return tuning
    own_rows = _rows(analysis.base_box)  # D0: the piece's own drawing
    all_rows = _rows(analysis.silhouette_bbox)  # D1: the piece with its items
    if all_rows == own_rows:
        return tuning

    old_height = tuning.height_mm  # H0
    has_stand = recipe.base is not BaseShape.NONE
    if not has_stand:
        stand = 0.0
    elif tuning.base_height_mm is not None:
        stand = tuning.base_height_mm
    else:
        stand = _STAND_SHARE * old_height
    wanted = stand + (old_height - stand) * all_rows / own_rows

    least, most = _allowed("height_mm")
    height = min(max(wanted, least), most)
    if height != wanted:
        notes.append(
            f"To keep the piece itself the size it was, the piece with its items would have to be {_mm(wanted)} "
            f"tall, but a piece can only be from {_mm(least)} to {_mm(most)} tall. It is built {_mm(height)} "
            f"tall, so the piece itself comes out {'smaller' if wanted > height else 'larger'} than before."
        )

    stand_least, stand_most = _allowed("base_height_mm")
    stand_most = min(stand_most, _STAND_MOST * height)
    stand_height = tuning.base_height_mm
    if has_stand:
        stand_height = min(max(stand, stand_least), stand_most)
        if stand_height != stand:
            notes.append(
                f"The stand was {_mm(stand)} thick, but for a piece {_mm(height)} tall a stand has to be from "
                f"{_mm(stand_least)} to {_mm(stand_most)} thick. It is built {_mm(stand_height)} thick."
            )
    elif stand_height is not None and stand_height > stand_most:
        # No stand is built, but the recipe still carries a stand thickness
        # that no longer fits the new height - and a recipe must stay valid.
        stand_height = stand_most
        notes.append(
            f"The recipe's stand thickness of {_mm(tuning.base_height_mm)} (not used: this piece has no stand) "
            f"was lowered to {_mm(stand_height)}, the most a piece {_mm(height)} tall allows."
        )

    fields = {name: getattr(tuning, name) for name in Tuning.model_fields}
    fields["height_mm"] = height
    fields["base_height_mm"] = stand_height
    return Tuning.model_validate(fields)
