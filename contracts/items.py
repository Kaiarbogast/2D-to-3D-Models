"""Contract for the ``items`` module: what a piece is wearing.

WHAT THE MODULE DOES (plain language)
    During a game a piece picks things up and loses them again: armour, a
    weapon, a hat, a scar.  Each such thing is an ITEM - one more small
    drawing, plus a few words saying where it goes and how it is worn.  The
    list of items a piece is wearing right now is its OUTFIT.

    This module is the three things a game does with an outfit:

        add_item      put a new item on
        remove_item   take one off again
        modify_item   move it, turn it, resize it, change how it is worn,
                      hide it or show it again

    and the two helpers the tool needs to turn "piece + outfit" into a model:
    ``item_layers`` (how the item drawings are stacked on the piece's own
    drawing) and ``dress`` (how the piece's recipe is extended so that every
    item is built in the right place).

    Nothing here touches pictures, files or the network - it is bookkeeping.

    A piece with items is always REBUILT FROM ITS DRAWINGS (the piece's own
    drawing plus the item drawings), never by cutting up an old model.  So
    taking an item off gives back exactly the piece as it was, and whatever
    the player drew - on the piece or on an item - is what shows.

HOW AN ITEM IS WORN (``Placement``)
    front    built as its own shallow shape lying on the front of the piece:
             a shield, a chest plate, a mask
    beside   in the plane of the piece, joined on at its edge: a sword held
             out to the side, a hat on top
    behind   behind the piece; only what sticks out from behind it is seen:
             a cape, wings, a backpack
    painted  flat colour on the surface of the piece, no shape of its own: a
             scar, a tattoo, war paint (whatever sticks out past the piece
             simply becomes part of the piece)
    erase    a rubber instead of ink: whatever the drawing covers is REMOVED
             from the piece (a bite out of it, a lost arm)

WHERE AN ITEM GOES
    ``x``, ``y``, ``scale``, ``rotate_deg`` and ``flip`` place the item's
    drawing on the canvas of the piece's own drawing - exactly as described
    for ``SketchLayer`` in contracts/sketch.py.  With the defaults, an item
    drawn on a canvas of the same shape as the piece's lands exactly where it
    was drawn (the easy way: let the player draw the item on top of a faint
    copy of the piece).

WHERE THE IMPLEMENTATION LIVES
    Package ``sketch2piece.items`` must export five functions with exactly
    the signatures of the :class:`Wardrobe` methods::

        from sketch2piece.items import (
            add_item, remove_item, modify_item, item_layers, dress)

FILE FORMAT
    An outfit is saved as JSON (``outfit.json`` next to the piece):
    ``Outfit.model_validate_json(text)`` reads it, raising pydantic's
    ValidationError (a ValueError) on anything wrong, unknown fields included;
    ``outfit.model_dump_json(indent=2)`` writes it.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Mapping, Protocol, runtime_checkable

from pydantic import Field, field_validator, model_validator

from .common import SAFE_NAME_PATTERN, ContractModel, Sketch2PieceError, is_safe_name
from .recipe import Recipe, Thickness
from .sketch import MAX_LAYERS, SketchAnalysis, SketchLayer

__all__ = [
    "MAX_ITEMS",
    "MAX_ITEM_ID_CHARS",
    "OUTFIT_FILE",
    "ITEM_FIELDS",
    "Placement",
    "Item",
    "Outfit",
    "DressResult",
    "Wardrobe",
    "ItemsError",
    "ItemsInputError",
    "ItemExistsError",
    "ItemNotFoundError",
    "TooManyItemsError",
]

MAX_ITEMS = MAX_LAYERS
"""Most items one piece can wear (hidden ones included)."""

MAX_ITEM_ID_CHARS = 40

OUTFIT_FILE = "outfit.json"

ITEM_FIELDS = ("placement", "x", "y", "scale", "rotate_deg", "flip", "thickness", "hidden")
"""The fields of an item that ``modify_item`` can change (everything except
its id)."""


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------
class ItemsError(Sketch2PieceError):
    """Base class for everything the items module raises on purpose."""


class ItemsInputError(ItemsError):
    """Something handed in has the wrong type or an unusable value; the
    message names the field."""


class ItemExistsError(ItemsError):
    """``add_item``: the outfit already has an item with this id."""


class ItemNotFoundError(ItemsError):
    """``remove_item`` / ``modify_item``: the outfit has no item with this id."""


class TooManyItemsError(ItemsError):
    """``add_item``: the outfit already holds MAX_ITEMS items."""


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
class Placement(str, Enum):
    """How an item is worn (see the top of this file)."""

    FRONT = "front"
    BESIDE = "beside"
    BEHIND = "behind"
    PAINTED = "painted"
    ERASE = "erase"


class Item(ContractModel):
    """One thing a piece wears.  The drawing itself is not in here: whoever
    keeps the piece keeps one picture per item id."""

    id: str = Field(pattern=SAFE_NAME_PATTERN, max_length=MAX_ITEM_ID_CHARS)
    """The item's name within its piece ('sword', 'helmet2'): letters, digits,
    '-' and '_' only.  No two items of a piece share an id."""
    placement: Placement = Placement.FRONT
    x: float = Field(0.5, ge=-1.0, le=2.0)
    y: float = Field(0.5, ge=-1.0, le=2.0)
    scale: float = Field(1.0, ge=0.05, le=4.0)
    rotate_deg: float = Field(0.0, ge=-360.0, le=360.0)
    flip: bool = False
    thickness: Thickness | None = None
    """How deep the item is built (FRONT, BESIDE and BEHIND only).  None =
    THIN, which suits armour and weapons."""
    hidden: bool = False
    """True = the piece keeps the item but is built without it (put away, not
    thrown away)."""

    @field_validator("id")
    @classmethod
    def _safe(cls, value: str) -> str:
        if not is_safe_name(value):
            raise ValueError("an item id may only contain letters, digits, '-' and '_'")
        return value


class Outfit(ContractModel):
    """Everything a piece is wearing, in the order it was put on (a later
    item lies on top of an earlier one)."""

    version: Literal[1] = 1
    revision: int = Field(0, ge=0)
    """Counts the changes made: every add, remove or modify adds one."""
    items: tuple[Item, ...] = Field((), max_length=MAX_ITEMS)

    @model_validator(mode="after")
    def _unique_ids(self) -> "Outfit":
        seen: set[str] = set()
        for item in self.items:
            if item.id in seen:
                raise ValueError(f"two items share the id '{item.id}'")
            seen.add(item.id)
        return self

    def item(self, item_id: str) -> Item:
        """The item with this id.  Raises ``KeyError`` if there is none."""
        for item in self.items:
            if item.id == item_id:
                return item
        raise KeyError(item_id)

    @property
    def shown(self) -> tuple[Item, ...]:
        """The items that are not hidden, in order.  The k-th of them
        (counting from 1) is layer k of the stacked drawing."""
        return tuple(item for item in self.items if not item.hidden)


class DressResult(ContractModel):
    recipe: Recipe
    """The recipe to build the piece-with-items from."""
    warnings: tuple[str, ...] = ()
    """Plain-language notes: an item of which nothing is visible, a part of
    the piece that an item has covered completely, ..."""


# --------------------------------------------------------------------------
# The interface
# --------------------------------------------------------------------------
@runtime_checkable
class Wardrobe(Protocol):
    """The items module's one public interface (five functions).

    None of them changes what it is given (outfits and recipes cannot be
    changed anyway); each returns something new.  Same inputs, same result.
    """

    def add_item(self, outfit: Outfit, item: Item) -> Outfit:
        """Put a new item on.

        Output
            W1  A new outfit: the same items in the same order with ``item``
                added at the END (on top of the earlier ones), and
                ``revision`` one higher.

        Errors
            ItemsInputError    outfit is not an Outfit, or item is not an Item
            ItemExistsError    the outfit already has an item with that id
            TooManyItemsError  the outfit already holds MAX_ITEMS items
        """
        ...

    def remove_item(self, outfit: Outfit, item_id: str) -> Outfit:
        """Take an item off.

        Output
            W2  A new outfit without that item; the others keep their order;
                ``revision`` one higher.

        Errors
            ItemsInputError    outfit is not an Outfit, or item_id is not a str
            ItemNotFoundError  the outfit has no item with that id
        """
        ...

    def modify_item(self, outfit: Outfit, item_id: str, changes: Mapping[str, Any]) -> Outfit:
        """Change how an item is worn.

        Inputs
            changes  field name -> new value, for one or more of ITEM_FIELDS.
                     Enum values may be given as the enum member or as its
                     text ("behind", "thin").

        Output
            W3  A new outfit in which that item has the new values and every
                other field as before; it stays at its place in the order;
                ``revision`` one higher (also when the new values equal the
                old ones).

        Errors
            ItemsInputError    outfit is not an Outfit; item_id is not a str;
                               changes is not a mapping, is empty, names a
                               field that is not in ITEM_FIELDS (so the id
                               cannot be changed), or holds a value the
                               field does not allow - the message names the
                               field
            ItemNotFoundError  the outfit has no item with that id
        """
        ...

    def item_layers(self, outfit: Outfit, pictures: Mapping[str, Any]) -> tuple[SketchLayer, ...]:
        """How the item drawings are stacked on the piece's drawing.

        Inputs
            pictures  item id -> that item's drawing (anything
                      contracts/sketch.py accepts as a picture)

        Output
            W4  One SketchLayer per item that is NOT hidden, in outfit order:
                ``source`` is ``pictures[item.id]`` unchanged; ``under`` is
                True exactly for placement BEHIND; ``erase`` is True exactly
                for placement ERASE; ``x``, ``y``, ``scale``, ``rotate_deg``
                and ``flip`` are the item's.  So layer k of the stacked
                drawing (``Region.layer``) is the k-th item of
                ``outfit.shown``.  Hidden items need no picture; entries of
                ``pictures`` for other ids are ignored.

        Errors
            ItemsInputError  outfit is not an Outfit; pictures is not a
                             mapping; an item that is not hidden has no entry
                             in ``pictures`` (the message names the item)
        """
        ...

    def dress(self, recipe: Recipe, outfit: Outfit, analysis: SketchAnalysis) -> DressResult:
        """Extend the piece's recipe so that it builds the piece with its
        items on.

        Inputs
            recipe    the BASE recipe: how the piece is built on its own.  Its
                      region numbers are those of the piece's drawing read on
                      its own (``analyze(base)``).
            outfit    what the piece wears
            analysis  the stacked drawing: the result of
                      ``analyze_layers(base, item_layers(outfit, pictures))``

        Output - a DressResult whose recipe is valid and
            W5  CARRIES THE PIECE OVER.  Every part of the base recipe keeps
                its name, build, thickness, thickness_scale and layer; its
                region numbers are translated through ``analysis.base_ids``
                (old id ``i`` becomes ``base_ids[i - 1]``).  A number that
                translates to None, or lies beyond the list, is dropped; so is
                one already used by an earlier part; a part left without
                regions is dropped.  Each drop adds a warning.  When
                ``analysis.base_ids`` is empty (nothing was stacked) the
                numbers are kept as they are.
            W6  ADDS ONE PART PER ITEM.  After those, in outfit order, each
                shown item whose placement is FRONT, BESIDE or BEHIND gets a
                part: ``name`` = the item's id; ``regions`` = the ids of all
                regions of the analysis whose ``layer`` is that item's layer
                number (W4), ascending; ``build`` INFLATE; ``thickness`` = the
                item's, or THIN when it is None; ``layer`` FRONT for FRONT,
                MIDDLE for BESIDE, BACK for BEHIND.  PAINTED and ERASE items
                get no part (a painted item's regions are colour on the
                piece, like every region no part lists).  An item with no
                regions in the analysis gets no part; unless it is an ERASE
                item, a warning says that nothing of it is visible.  If the
                recipe would end up with more than MAX_REGIONS parts, the
                surplus item parts are left off, each with a warning.
            W7  KEEPS THE PIECE THE SAME SIZE.  A piece must not shrink
                because it carries something tall.  With D0 = the height in
                rows of ``analysis.base_box``, D1 = the height in rows of
                ``analysis.silhouette_bbox``, H0 = ``recipe.tuning.height_mm``
                and b = the height of the stand (0 when ``recipe.base`` is
                NONE, otherwise ``tuning.base_height_mm``, or ``0.08 * H0``
                when that is None): if ``analysis.layer_boxes`` is empty or
                D1 equals D0, the tuning is unchanged.  Otherwise
                ``height_mm`` becomes ``b + (H0 - b) * D1 / D0`` (kept within
                what Tuning allows), and - when there is a stand -
                ``base_height_mm`` is set to b (kept within what Tuning
                allows for the new height), so the stand keeps its
                thickness.
            W8  LEAVES THE REST ALONE.  subject, style, thickness, base,
                base_color, back and every other tuning value are the base
                recipe's.

        Errors
            ItemsInputError  recipe is not a Recipe, outfit is not an Outfit,
                             analysis is not a SketchAnalysis; or the analysis
                             does not belong to this outfit: the outfit shows
                             items but ``analysis.layer_boxes`` does not have
                             exactly one entry more than there are shown
                             items.  (An outfit that shows no items accepts an
                             analysis with empty ``layer_boxes`` or with one
                             entry.)
        """
        ...
