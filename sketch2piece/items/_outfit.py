"""The outfit bookkeeping: put an item on, take one off, change one, and say
how the item drawings are stacked on the piece's drawing.

Private to ``sketch2piece.items``; the four functions here are exported by
the package.  Rules W1-W4 of ``contracts/items.py``.
"""

from __future__ import annotations

from typing import Any, Mapping

from pydantic import ValidationError

from contracts.items import (
    ITEM_FIELDS,
    MAX_ITEMS,
    Item,
    ItemExistsError,
    ItemNotFoundError,
    ItemsInputError,
    Outfit,
    Placement,
    TooManyItemsError,
)
from contracts.sketch import SketchLayer

from ._checks import (
    clean_value,
    describe,
    listing,
    plain_text,
    quote,
    require_mapping,
    require_model,
    require_outfit,
    require_text,
)


# --------------------------------------------------------------------------
# The four public functions
# --------------------------------------------------------------------------
def add_item(outfit: Outfit, item: Item) -> Outfit:
    """Put a new item on a piece (rule W1).

    Inputs
        outfit  what the piece wears now - an ``Outfit``; an empty one is fine
        item    the new ``Item``

    Output
        A NEW outfit: the same items in the same order with ``item`` added at
        the end (it lies on top of the earlier ones), and ``revision`` one
        higher.  Neither input is changed.  Same inputs, same result.

    Errors
        ItemsInputError    ``outfit`` is not an Outfit or ``item`` is not an
                           Item - this includes None, a dict that merely
                           looks like one, text, and an instance that was
                           built around the contract's checks and holds
                           something the contract forbids
        ItemExistsError    the outfit already has an item with that id
                           (checked before the next one, so a full outfit
                           that already has the id reports this)
        TooManyItemsError  the outfit already holds MAX_ITEMS items, hidden
                           ones included
    """
    outfit = require_outfit(outfit)
    item = require_model(item, Item, "item", "an Item (one thing a piece wears)")
    if any(worn.id == item.id for worn in outfit.items):
        raise ItemExistsError(
            f"The piece already has an item called {quote(item.id)}. "
            "Give the new item another name, or change the one that is there."
        )
    if len(outfit.items) >= MAX_ITEMS:
        raise TooManyItemsError(
            f"The piece already has {len(outfit.items)} items, and {MAX_ITEMS} is the most a piece can "
            "have (hidden items count too). Take one off before adding another."
        )
    return _changed(outfit, outfit.items + (item,))


def remove_item(outfit: Outfit, item_id: str) -> Outfit:
    """Take an item off a piece (rule W2).

    Inputs
        outfit   what the piece wears now - an ``Outfit``
        item_id  the id of the item to take off - text

    Output
        A NEW outfit without that item; the others keep their order;
        ``revision`` one higher.  The outfit handed in is not changed.  Same
        inputs, same result.

    Errors
        ItemsInputError    ``outfit`` is not an Outfit (None, a dict, a
                           damaged instance, ...), or ``item_id`` is not text
                           (None, a number, bytes, ...)
        ItemNotFoundError  the outfit has no item with that id.  That is also
                           the answer for an empty outfit, for empty text and
                           for text that could never be an item id.
    """
    outfit = require_outfit(outfit)
    item_id = _require_item_id(item_id)
    position = _position(outfit, item_id)
    return _changed(outfit, outfit.items[:position] + outfit.items[position + 1 :])


def modify_item(outfit: Outfit, item_id: str, changes: Mapping[str, Any]) -> Outfit:
    """Change how an item is worn: move, turn, resize, re-place, hide or show
    it (rule W3).

    Inputs
        outfit   what the piece wears now - an ``Outfit``
        item_id  the id of the item to change - text
        changes  field name -> new value, for one or more of ITEM_FIELDS
                 (placement, x, y, scale, rotate_deg, flip, thickness,
                 hidden).  ``placement`` and ``thickness`` take the enum
                 member or its exact text ("behind", "thin"); ``thickness``
                 also takes None (= unset, built THIN).  Number fields take a
                 whole or decimal number inside the contract's limits;
                 ``flip`` and ``hidden`` take True or False.

    Output
        A NEW outfit in which that item has the new values and every other
        field as before; the item stays at its place in the order;
        ``revision`` one higher - also when the new values equal the old
        ones.  Neither the outfit nor ``changes`` is changed.  Same inputs,
        same result.

    Errors
        ItemsInputError    ``outfit`` is not an Outfit; ``item_id`` is not
                           text; ``changes`` is not a mapping (None, a list,
                           text, ...), is empty, names something that is not
                           in ITEM_FIELDS (so the id cannot be changed), or
                           holds a value its field does not allow: a yes/no
                           value or text where a number is expected, NaN or
                           infinity, a number outside the limits, a number or
                           text where True / False is expected, a word that
                           is not one of the choices, None where a value is
                           needed.  The message names the field.
        ItemNotFoundError  the outfit has no item with that id.  Everything
                           above is checked first, so unusable ``changes``
                           for an unknown item report ItemsInputError.
    """
    outfit = require_outfit(outfit)
    item_id = _require_item_id(item_id)
    new_values = _read_changes(changes)
    position = _position(outfit, item_id)
    fields = {name: getattr(outfit.items[position], name) for name in Item.model_fields}
    fields.update(new_values)
    try:
        changed = Item.model_validate(fields)
    except ValidationError:
        # Cannot happen with the fields an item has today (each value was
        # checked above); kept so that pydantic's wording can never leak.
        raise ItemsInputError(
            f"changes: the new values for {', '.join(sorted(new_values))} are not allowed for an item."
        ) from None
    return _changed(outfit, outfit.items[:position] + (changed,) + outfit.items[position + 1 :])


def item_layers(outfit: Outfit, pictures: Mapping[str, Any]) -> tuple[SketchLayer, ...]:
    """How the item drawings are stacked on the piece's drawing (rule W4).

    Inputs
        outfit    what the piece wears - an ``Outfit``
        pictures  item id -> that item's drawing (a file path, picture bytes
                  or a pixel array - whatever contracts/sketch.py accepts).
                  The drawings are not opened or checked here; that is the
                  sketch module's job.

    Output
        One ``SketchLayer`` per item that is NOT hidden, in outfit order:
        ``source`` is ``pictures[item.id]``, the very same object; ``under``
        is True exactly for placement BEHIND; ``erase`` is True exactly for
        placement ERASE; ``x``, ``y``, ``scale``, ``rotate_deg`` and ``flip``
        are the item's.  So layer k of the stacked drawing is the k-th item
        of ``outfit.shown``.  An outfit that is empty, or all hidden, gives
        an empty tuple.  Hidden items need no picture; entries of
        ``pictures`` for other ids are ignored.  Nothing handed in is
        changed.  Same inputs, same result.

    Errors
        ItemsInputError  ``outfit`` is not an Outfit; ``pictures`` is not a
                         mapping (None, a list, ...); an item that is not
                         hidden has no entry in ``pictures`` (the message
                         names every such item).  An entry that is present
                         is passed on as it is, whatever it holds.
    """
    outfit = require_outfit(outfit)
    pictures = require_mapping(
        pictures, "pictures", "a table that gives the drawing for each item id (a dict such as {'sword': picture})"
    )
    shown = outfit.shown
    sources: list[Any] = []
    missing: list[str] = []
    for item in shown:
        try:
            present = item.id in pictures
            sources.append(pictures[item.id] if present else None)
        except Exception:
            raise ItemsInputError(
                f"pictures: the drawing for the item {quote(item.id)} could not be looked up - "
                "pictures has to work like an ordinary dict of item id -> drawing."
            ) from None
        if not present:
            missing.append(item.id)
    if missing:
        which = f"the item {quote(missing[0])}" if len(missing) == 1 else f"the items {listing(missing)}"
        raise ItemsInputError(
            f"pictures: there is no drawing for {which}. Every item that is not hidden needs one."
        )
    return tuple(
        SketchLayer(
            source=source,
            under=item.placement is Placement.BEHIND,
            erase=item.placement is Placement.ERASE,
            x=item.x,
            y=item.y,
            scale=item.scale,
            rotate_deg=item.rotate_deg,
            flip=item.flip,
        )
        for item, source in zip(shown, sources)
    )


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _changed(outfit: Outfit, items: tuple[Item, ...]) -> Outfit:
    """The outfit after one change: these items, the revision one higher."""
    return Outfit(version=outfit.version, revision=outfit.revision + 1, items=items)


def _require_item_id(item_id: Any) -> str:
    return require_text(item_id, "item_id", "the item's id as text (for example 'sword')")


def _position(outfit: Outfit, item_id: str) -> int:
    """Where in the outfit the item with this id is.  ItemNotFoundError if
    there is none."""
    for position, item in enumerate(outfit.items):
        if item.id == item_id:
            return position
    if outfit.items:
        wears = "It has: " + listing(item.id for item in outfit.items) + "."
    else:
        wears = "It has no items at all."
    raise ItemNotFoundError(f"The piece has no item called {quote(item_id)}. {wears}")


def _read_changes(changes: Any) -> dict[str, Any]:
    """Check the ``changes`` of ``modify_item`` and return them as
    field name -> value in the form an Item stores.  ItemsInputError for
    anything unusable (see ``modify_item``)."""
    allowed = ", ".join(ITEM_FIELDS)
    changes = require_mapping(
        changes,
        "changes",
        "a table of what to change (a dict of field name -> new value, such as {'x': 0.4, 'hidden': True})",
    )
    try:
        pairs = [(name, changes[name]) for name in changes]
    except Exception:
        raise ItemsInputError(
            "changes: could not be read - it has to work like an ordinary dict of field name -> new value."
        ) from None
    if not pairs:
        raise ItemsInputError(f"changes: nothing to change - give a new value for at least one of: {allowed}.")
    for name, _ in pairs:
        if not isinstance(name, str):
            raise ItemsInputError(
                f"changes: a field name must be text, but got {describe(name)}. What can be changed: {allowed}."
            )
    unknown = [name for name, _ in pairs if name not in ITEM_FIELDS]
    if "id" in unknown:
        raise ItemsInputError(
            "changes: 'id' cannot be changed - an item keeps its id. To rename an item, take it off "
            f"and add it again under the new name. What can be changed: {allowed}."
        )
    if unknown:
        verb = "is not a field" if len(unknown) == 1 else "are not fields"
        raise ItemsInputError(f"changes: {listing(unknown)} {verb} of an item. What can be changed: {allowed}.")
    new_values: dict[str, Any] = {}
    for name, value in pairs:
        field = plain_text(name)
        new_values[field] = clean_value(Item, field, value, "changes")
    return new_values
