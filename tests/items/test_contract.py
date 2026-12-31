"""Contract tests for the ``items`` module: what a piece is wearing.

Black-box: written from ``contracts/items.py`` only.  One test (or more) for
every rule W1 - W8 and every error case of the five functions, and for the
data models ``Item`` and ``Outfit`` that travel in and out.
"""

from __future__ import annotations

import collections
import json
import types

import numpy as np
import pytest
from pydantic import ValidationError

from contracts.common import RESERVED_NAMES, Sketch2PieceError
from contracts.items import (
    ITEM_FIELDS,
    MAX_ITEM_ID_CHARS,
    MAX_ITEMS,
    OUTFIT_FILE,
    DressResult,
    Item,
    ItemExistsError,
    ItemNotFoundError,
    ItemsError,
    ItemsInputError,
    Outfit,
    Placement,
    TooManyItemsError,
    Wardrobe,
)
from contracts.recipe import BackMode, BaseShape, Build, Layer, Part, Recipe, Style, Thickness, Tuning
from contracts.sketch import MAX_LAYERS, MAX_REGIONS, RegionKind, SketchAnalysis, SketchLayer
from sketch2piece import items as items_module
from sketch2piece.items import add_item, dress, item_layers, modify_item, remove_item

NOT_AN_OUTFIT = [None, {}, {"items": []}, "outfit", 7, [], ("sword",), Item(id="sword")]
NOT_TEXT = [None, 3, 2.5, b"sword", ["sword"], ("sword",), {"id": "sword"}, Item(id="sword"), True]
SWORD = Item(id="sword", placement=Placement.BESIDE, x=0.85, y=0.45, scale=0.5, rotate_deg=30.0)
CAPE = Item(id="cape", placement=Placement.BEHIND, thickness=Thickness.FLAT)
SCAR = Item(id="scar", placement=Placement.PAINTED, x=0.4, y=0.3, scale=0.2)
HELMET = Item(id="helmet", hidden=True)


def three() -> Outfit:
    return Outfit(revision=4, items=(SWORD, CAPE, SCAR))


# --------------------------------------------------------------------------
# the module and its constants
# --------------------------------------------------------------------------
class TestModule:
    def test_the_five_functions_are_exported(self):
        for name in ("add_item", "remove_item", "modify_item", "item_layers", "dress"):
            assert callable(getattr(items_module, name)), name
        assert isinstance(items_module, Wardrobe)

    def test_constants(self):
        assert MAX_ITEMS == MAX_LAYERS == 12
        assert MAX_ITEM_ID_CHARS == 40
        assert OUTFIT_FILE == "outfit.json"
        assert ITEM_FIELDS == ("placement", "x", "y", "scale", "rotate_deg", "flip", "thickness", "hidden")
        assert set(ITEM_FIELDS) == set(Item.model_fields) - {"id"}
        assert [p.value for p in Placement] == ["front", "beside", "behind", "painted", "erase"]

    def test_errors_form_one_family(self):
        for error in (ItemsInputError, ItemExistsError, ItemNotFoundError, TooManyItemsError):
            assert issubclass(error, ItemsError)
        assert issubclass(ItemsError, Sketch2PieceError)


# --------------------------------------------------------------------------
# the data models
# --------------------------------------------------------------------------
class TestItem:
    def test_defaults(self):
        item = Item(id="shield")
        assert item.placement is Placement.FRONT
        assert (item.x, item.y, item.scale, item.rotate_deg) == (0.5, 0.5, 1.0, 0.0)
        assert item.flip is False and item.hidden is False and item.thickness is None

    def test_id_is_required(self):
        with pytest.raises(ValidationError):
            Item()

    @pytest.mark.parametrize("item_id", ["a", "sword", "helmet2", "Shield-of_Doom", "9lives", "x" * MAX_ITEM_ID_CHARS])
    def test_usable_ids(self, item_id):
        assert Item(id=item_id).id == item_id

    @pytest.mark.parametrize(
        "item_id",
        ["", " ", "my sword", "sword.png", "../sword", "a/b", "a\\b", "-sword", "_sword", "sw\u00f6rd", "sword\n",
         "x" * (MAX_ITEM_ID_CHARS + 1), "CON", "nul", "Com1", "lpt9", None, 5, ["sword"]],
    )
    def test_unusable_ids_are_refused(self, item_id):
        with pytest.raises(ValidationError):
            Item(id=item_id)

    def test_no_device_name_is_an_id(self):
        for name in RESERVED_NAMES:
            for spelling in (name, name.lower(), name.capitalize()):
                with pytest.raises(ValidationError):
                    Item(id=spelling)

    @pytest.mark.parametrize("field, low, high", [("x", -1.0, 2.0), ("y", -1.0, 2.0), ("scale", 0.05, 4.0),
                                                  ("rotate_deg", -360.0, 360.0)])
    def test_number_limits(self, field, low, high):
        assert getattr(Item(id="a", **{field: low}), field) == low
        assert getattr(Item(id="a", **{field: high}), field) == high
        for outside in (low - 0.01, high + 0.01, float("nan"), float("inf"), float("-inf"), None, "far"):
            with pytest.raises(ValidationError):
                Item(id="a", **{field: outside})

    def test_words_may_be_given_as_text(self):
        item = Item(id="cape", placement="behind", thickness="flat")
        assert item.placement is Placement.BEHIND and item.thickness is Thickness.FLAT
        for placement in Placement:
            assert Item(id="a", placement=placement.value).placement is placement
        for word in ("sideways", "FRONT", "", None, 3):
            with pytest.raises(ValidationError):
                Item(id="a", placement=word)
        for word in ("huge", "THIN", "", 2):
            with pytest.raises(ValidationError):
                Item(id="a", thickness=word)

    def test_unknown_fields_are_refused_and_items_cannot_be_changed(self):
        with pytest.raises(ValidationError):
            Item(id="a", colour="red")
        with pytest.raises(ValidationError):
            Item(id="a", picture="sword.png")
        with pytest.raises((ValidationError, TypeError, AttributeError)):
            SWORD.x = 0.1


class TestOutfit:
    def test_defaults(self):
        outfit = Outfit()
        assert (outfit.version, outfit.revision, outfit.items) == (1, 0, ())
        assert outfit.shown == ()

    def test_ids_must_be_unique(self):
        with pytest.raises(ValidationError) as caught:
            Outfit(items=(SWORD, CAPE, Item(id="sword", placement=Placement.FRONT)))
        assert "sword" in str(caught.value)
        # letter case counts: 'Sword' and 'sword' are two ids
        assert len(Outfit(items=(SWORD, Item(id="Sword"))).items) == 2

    def test_at_most_twelve_items_hidden_ones_included(self):
        twelve = tuple(Item(id=f"item{index}", hidden=index % 2 == 0) for index in range(MAX_ITEMS))
        assert len(Outfit(items=twelve).items) == 12
        with pytest.raises(ValidationError):
            Outfit(items=twelve + (Item(id="one-too-many"),))

    def test_version_and_revision_limits(self):
        assert Outfit(revision=10**6).revision == 10**6
        for bad in ({"revision": -1}, {"revision": 1.5}, {"revision": None}, {"version": 2}, {"version": 0}):
            with pytest.raises(ValidationError):
                Outfit(**bad)

    def test_item_looks_one_up_by_id(self):
        outfit = three()
        assert outfit.item("cape") is CAPE or outfit.item("cape") == CAPE
        for missing in ("helmet", "Cape", "", "cape "):
            with pytest.raises(KeyError):
                outfit.item(missing)

    def test_shown_is_the_items_that_are_not_hidden_in_order(self):
        outfit = Outfit(items=(HELMET, SWORD, Item(id="ring", hidden=True), CAPE))
        assert outfit.shown == (SWORD, CAPE)
        assert Outfit(items=(HELMET,)).shown == ()
        assert three().shown == three().items

    def test_json_round_trip(self):
        outfit = Outfit(revision=9, items=(SWORD, CAPE, SCAR, HELMET))
        text = outfit.model_dump_json(indent=2)
        assert Outfit.model_validate_json(text) == outfit
        assert Outfit.model_validate(json.loads(text)) == outfit
        assert Outfit.model_validate(outfit.model_dump()) == outfit
        data = json.loads(text)
        assert data["version"] == 1 and data["revision"] == 9
        assert [entry["id"] for entry in data["items"]] == ["sword", "cape", "scar", "helmet"]
        assert data["items"][0]["placement"] == "beside" and data["items"][1]["thickness"] == "flat"
        assert Outfit.model_validate_json(Outfit().model_dump_json()) == Outfit()

    @pytest.mark.parametrize(
        "text",
        ["", "null", "[]", "{", '{"items": [{"id": "a"}, {"id": "a"}]}', '{"itemz": []}', '{"version": 2}',
         '{"items": [{"id": "a", "colour": "red"}]}', '{"items": [{"placement": "front"}]}',
         '{"items": [{"id": "a b"}]}', '{"items": "sword"}', '{"revision": -3}',
         '{"items": [{"id": "a", "placement": "sideways"}]}', '{"items": [{"id": "a", "x": 7}]}'],
    )
    def test_reading_a_bad_file_raises_a_value_error(self, text):
        with pytest.raises(ValueError):
            Outfit.model_validate_json(text)


# --------------------------------------------------------------------------
# W1  add_item
# --------------------------------------------------------------------------
class TestAddItem:
    def test_W1_adds_at_the_end_and_counts_the_change(self):
        before = three()
        after = add_item(before, HELMET)
        assert isinstance(after, Outfit)
        assert after.items == (SWORD, CAPE, SCAR, HELMET)
        assert after.revision == 5
        assert after.version == 1

    def test_W1_the_first_item(self):
        after = add_item(Outfit(), SWORD)
        assert after.items == (SWORD,) and after.revision == 1

    def test_W1_the_outfit_handed_in_is_not_changed(self):
        before = three()
        add_item(before, HELMET)
        assert before == three()
        assert before.items == (SWORD, CAPE, SCAR) and before.revision == 4

    def test_W1_same_inputs_same_result(self):
        assert add_item(three(), HELMET) == add_item(three(), HELMET)

    def test_W1_every_kind_of_item_is_kept_exactly_as_given(self):
        outfit = Outfit()
        added = []
        for index, placement in enumerate(Placement):
            item = Item(id=f"thing{index}", placement=placement, x=-1.0, y=2.0, scale=4.0, rotate_deg=-360.0,
                        flip=True, thickness=list(Thickness)[index % 4], hidden=index % 2 == 1)
            outfit = add_item(outfit, item)
            added.append(item)
        assert outfit.items == tuple(added)
        assert outfit.revision == len(added)

    def test_twelve_fit_and_the_thirteenth_does_not(self):
        outfit = Outfit()
        for index in range(MAX_ITEMS):
            outfit = add_item(outfit, Item(id=f"item{index}", hidden=index % 3 == 0))
        assert len(outfit.items) == 12 and outfit.revision == 12
        with pytest.raises(TooManyItemsError):
            add_item(outfit, Item(id="straw"))
        # hidden ones count too
        full_of_hidden = Outfit(items=tuple(Item(id=f"h{index}", hidden=True) for index in range(MAX_ITEMS)))
        with pytest.raises(TooManyItemsError):
            add_item(full_of_hidden, Item(id="straw"))
        # ... and after taking one off there is room again
        assert len(add_item(remove_item(outfit, "item5"), Item(id="straw")).items) == 12

    def test_an_id_that_is_already_worn_is_refused(self):
        for twin in (SWORD, Item(id="sword"), Item(id="sword", placement=Placement.PAINTED, hidden=True)):
            with pytest.raises(ItemExistsError):
                add_item(three(), twin)
        hidden = Outfit(items=(HELMET,))
        with pytest.raises(ItemExistsError):
            add_item(hidden, Item(id="helmet"))

    def test_ids_are_compared_letter_for_letter(self):
        after = add_item(three(), Item(id="Sword"))
        assert [item.id for item in after.items] == ["sword", "cape", "scar", "Sword"]

    def test_full_and_already_worn_is_one_of_the_two_documented_errors(self):
        full = Outfit(items=tuple(Item(id=f"item{index}") for index in range(MAX_ITEMS)))
        with pytest.raises((ItemExistsError, TooManyItemsError)):
            add_item(full, Item(id="item3"))

    @pytest.mark.parametrize("outfit", NOT_AN_OUTFIT, ids=repr)
    def test_error_outfit_is_not_an_outfit(self, outfit):
        with pytest.raises(ItemsInputError):
            add_item(outfit, SWORD)

    @pytest.mark.parametrize("item", [None, "sword", {"id": "sword"}, 3, ["sword"], Outfit(), SWORD.model_dump()], ids=repr)
    def test_error_item_is_not_an_item(self, item):
        with pytest.raises(ItemsInputError):
            add_item(three(), item)
        with pytest.raises(ItemsInputError):
            add_item(Outfit(), item)


# --------------------------------------------------------------------------
# W2  remove_item
# --------------------------------------------------------------------------
class TestRemoveItem:
    @pytest.mark.parametrize("item_id, left", [("sword", (CAPE, SCAR)), ("cape", (SWORD, SCAR)), ("scar", (SWORD, CAPE))])
    def test_W2_takes_that_item_off_and_keeps_the_order_of_the_others(self, item_id, left):
        after = remove_item(three(), item_id)
        assert isinstance(after, Outfit)
        assert after.items == left
        assert after.revision == 5

    def test_W2_the_last_item_leaves_an_empty_outfit(self):
        after = remove_item(Outfit(revision=2, items=(SWORD,)), "sword")
        assert after.items == () and after.revision == 3

    def test_W2_a_hidden_item_can_be_taken_off(self):
        after = remove_item(Outfit(items=(SWORD, HELMET, CAPE)), "helmet")
        assert after.items == (SWORD, CAPE) and after.revision == 1

    def test_W2_the_outfit_handed_in_is_not_changed_and_the_result_repeats(self):
        before = three()
        first = remove_item(before, "cape")
        assert before == three()
        assert remove_item(before, "cape") == first

    def test_taking_off_gives_back_exactly_the_outfit_as_it_was_but_for_the_count(self):
        after = remove_item(add_item(three(), HELMET), "helmet")
        assert after.items == three().items
        assert after.revision == three().revision + 2

    @pytest.mark.parametrize("item_id", ["helmet", "Sword", "sword ", "", "swor", "sword2", "x" * 500, "sw\u00f6rd", "a b/c"])
    def test_error_no_item_with_that_id(self, item_id):
        with pytest.raises(ItemNotFoundError):
            remove_item(three(), item_id)
        with pytest.raises(ItemNotFoundError):
            remove_item(Outfit(), item_id)

    def test_error_taking_the_same_item_off_twice(self):
        once = remove_item(three(), "sword")
        with pytest.raises(ItemNotFoundError):
            remove_item(once, "sword")

    @pytest.mark.parametrize("outfit", NOT_AN_OUTFIT, ids=repr)
    def test_error_outfit_is_not_an_outfit(self, outfit):
        with pytest.raises(ItemsInputError):
            remove_item(outfit, "sword")

    @pytest.mark.parametrize("item_id", NOT_TEXT, ids=repr)
    def test_error_item_id_is_not_text(self, item_id):
        with pytest.raises(ItemsInputError):
            remove_item(three(), item_id)


# --------------------------------------------------------------------------
# W3  modify_item
# --------------------------------------------------------------------------
GOOD_CHANGES = [
    ("placement", Placement.BEHIND, Placement.BEHIND),
    ("placement", "painted", Placement.PAINTED),
    ("placement", "erase", Placement.ERASE),
    ("placement", "front", Placement.FRONT),
    ("x", 0.1, 0.1),
    ("x", -1.0, -1.0),
    ("x", 2, 2.0),
    ("y", 2.0, 2.0),
    ("y", 0, 0.0),
    ("scale", 0.05, 0.05),
    ("scale", 4.0, 4.0),
    ("rotate_deg", -360.0, -360.0),
    ("rotate_deg", 360, 360.0),
    ("rotate_deg", 12.5, 12.5),
    ("flip", True, True),
    ("flip", False, False),
    ("thickness", Thickness.ROUND, Thickness.ROUND),
    ("thickness", "thin", Thickness.THIN),
    ("thickness", "flat", Thickness.FLAT),
    ("thickness", None, None),
    ("hidden", True, True),
    ("hidden", False, False),
]
BAD_CHANGES = [
    ("placement", "sideways"), ("placement", "FRONT"), ("placement", ""), ("placement", None), ("placement", 2),
    ("placement", Thickness.THIN), ("placement", ["front"]),
    ("x", -1.01), ("x", 2.01), ("x", float("nan")), ("x", float("inf")), ("x", "left"), ("x", None), ("x", [0.5]),
    ("y", -5), ("y", 3.0), ("y", "top"), ("y", None), ("y", {}),
    ("scale", 0.0), ("scale", 0.049), ("scale", 4.01), ("scale", -1.0), ("scale", "big"), ("scale", None),
    ("rotate_deg", 360.5), ("rotate_deg", -361), ("rotate_deg", "upside down"), ("rotate_deg", None),
    ("rotate_deg", float("nan")),
    ("flip", "maybe"), ("flip", None), ("flip", [True]), ("flip", 7),
    ("hidden", "perhaps"), ("hidden", None), ("hidden", {}), ("hidden", 2.5),
    ("thickness", "huge"), ("thickness", "THIN"), ("thickness", 3), ("thickness", Placement.FRONT), ("thickness", ""),
]


class TestModifyItem:
    @pytest.mark.parametrize("field, value, stored", GOOD_CHANGES, ids=lambda v: repr(v)[:24])
    def test_W3_one_field_gets_the_new_value_and_everything_else_stays(self, field, value, stored):
        before = Outfit(revision=7, items=(CAPE, SWORD, SCAR))
        after = modify_item(before, "sword", {field: value})
        assert isinstance(after, Outfit)
        assert after.revision == 8
        assert [item.id for item in after.items] == ["cape", "sword", "scar"], "the item stays at its place in the order"
        assert after.items[0] == CAPE and after.items[2] == SCAR, "the other items are untouched"
        changed = after.items[1]
        got = getattr(changed, field)
        assert got == stored and type(got) is type(stored)
        for other in ("id", *ITEM_FIELDS):
            if other != field:
                assert getattr(changed, other) == getattr(SWORD, other), f"{other} changed as well"

    def test_W3_several_fields_at_once(self):
        after = modify_item(three(), "cape", {"placement": "front", "x": 0.25, "y": 0.75, "scale": 2.0,
                                              "rotate_deg": -90.0, "flip": True, "thickness": "round", "hidden": True})
        assert after.items[1] == Item(id="cape", placement=Placement.FRONT, x=0.25, y=0.75, scale=2.0, rotate_deg=-90.0,
                                      flip=True, thickness=Thickness.ROUND, hidden=True)
        assert after.items[0] == SWORD and after.items[2] == SCAR
        assert after.revision == 5

    def test_W3_the_change_counts_even_when_nothing_is_different(self):
        before = three()
        after = modify_item(before, "sword", {"placement": Placement.BESIDE, "x": 0.85})
        assert after.items == before.items
        assert after.revision == before.revision + 1
        again = modify_item(after, "sword", {"hidden": False})
        assert again.items == before.items and again.revision == before.revision + 2

    def test_W3_hide_and_show_again(self):
        hidden = modify_item(three(), "cape", {"hidden": True})
        assert hidden.shown == (SWORD, SCAR)
        shown = modify_item(hidden, "cape", {"hidden": False})
        assert shown.items == three().items and shown.shown == three().items
        assert shown.revision == three().revision + 2

    def test_W3_the_first_and_the_last_item_stay_where_they_are(self):
        first = modify_item(three(), "sword", {"x": 0.0})
        assert [item.id for item in first.items] == ["sword", "cape", "scar"]
        last = modify_item(three(), "scar", {"x": 0.0})
        assert [item.id for item in last.items] == ["sword", "cape", "scar"]

    @pytest.mark.parametrize(
        "wrap",
        [dict, collections.OrderedDict, types.MappingProxyType, lambda d: collections.ChainMap(d),
         lambda d: collections.UserDict(d)],
        ids=["dict", "OrderedDict", "mappingproxy", "ChainMap", "UserDict"],
    )
    def test_W3_any_kind_of_mapping_is_accepted_and_left_as_it_was(self, wrap):
        plain = {"placement": "behind", "scale": 1.5}
        changes = wrap(dict(plain))
        after = modify_item(three(), "scar", changes)
        assert after.items[2] == SCAR.model_copy(update={"placement": Placement.BEHIND, "scale": 1.5})
        assert dict(changes) == plain, "the changes handed in must not be altered"

    def test_W3_the_outfit_handed_in_is_not_changed_and_the_result_repeats(self):
        before = three()
        first = modify_item(before, "sword", {"rotate_deg": 45})
        assert before == three()
        assert modify_item(before, "sword", {"rotate_deg": 45}) == first

    @pytest.mark.parametrize("field, value", BAD_CHANGES, ids=lambda v: repr(v)[:24])
    def test_error_a_value_the_field_does_not_allow_names_the_field(self, field, value):
        with pytest.raises(ItemsInputError) as caught:
            modify_item(three(), "sword", {field: value})
        assert field in str(caught.value), f"the message does not name '{field}': {caught.value}"

    def test_error_one_bad_value_among_good_ones_changes_nothing(self):
        before = three()
        with pytest.raises(ItemsInputError) as caught:
            modify_item(before, "sword", {"x": 0.2, "scale": 99.0, "flip": True})
        assert "scale" in str(caught.value)
        assert before == three()

    @pytest.mark.parametrize(
        "changes",
        [{"id": "blade"}, {"id": "sword"}, {"x": 0.2, "id": "blade"}, {"colour": "red"}, {"X": 0.2}, {"rotate": 30},
         {"placement ": "front"}, {"revision": 3}, {"items": []}, {"picture": "sword.png"}, {"": 1}, {1: 2},
         {None: 0.5}, {("x",): 0.5}, {"x": 0.5, "depth": 2}],
        ids=repr,
    )
    def test_error_a_field_that_cannot_be_changed(self, changes):
        """Only the fields in ITEM_FIELDS can be changed - so not the id."""
        before = three()
        with pytest.raises(ItemsInputError):
            modify_item(before, "sword", changes)
        assert before == three()

    def test_error_the_message_names_the_field_that_cannot_be_changed(self):
        with pytest.raises(ItemsInputError) as caught:
            modify_item(three(), "sword", {"colour": "red"})
        assert "colour" in str(caught.value)

    @pytest.mark.parametrize("changes", [{}, collections.OrderedDict(), types.MappingProxyType({})], ids=repr)
    def test_error_no_changes_at_all(self, changes):
        with pytest.raises(ItemsInputError):
            modify_item(three(), "sword", changes)

    @pytest.mark.parametrize(
        "changes",
        [None, [("x", 0.5)], (("x", 0.5),), "x=0.5", b"x", {"x"}, 0.5, Item(id="sword", x=0.1), ["x"], 0, True],
        ids=repr,
    )
    def test_error_changes_is_not_a_mapping(self, changes):
        with pytest.raises(ItemsInputError):
            modify_item(three(), "sword", changes)

    @pytest.mark.parametrize("item_id", ["helmet", "Sword", "", "sword ", "x" * 300])
    def test_error_no_item_with_that_id(self, item_id):
        with pytest.raises(ItemNotFoundError):
            modify_item(three(), item_id, {"x": 0.1})
        with pytest.raises(ItemNotFoundError):
            modify_item(Outfit(), item_id, {"hidden": True})

    def test_unknown_item_and_unusable_changes_is_one_of_the_two_documented_errors(self):
        for changes in ({}, {"id": "x"}, {"x": 99}):
            with pytest.raises((ItemNotFoundError, ItemsInputError)):
                modify_item(three(), "helmet", changes)

    @pytest.mark.parametrize("outfit", NOT_AN_OUTFIT, ids=repr)
    def test_error_outfit_is_not_an_outfit(self, outfit):
        with pytest.raises(ItemsInputError):
            modify_item(outfit, "sword", {"x": 0.1})

    @pytest.mark.parametrize("item_id", NOT_TEXT, ids=repr)
    def test_error_item_id_is_not_text(self, item_id):
        with pytest.raises(ItemsInputError):
            modify_item(three(), item_id, {"x": 0.1})


# --------------------------------------------------------------------------
# W4  item_layers
# --------------------------------------------------------------------------
class TestItemLayers:
    def test_W4_one_layer_per_shown_item_in_outfit_order(self):
        pictures = {"sword": "sword.png", "cape": "cape.png", "scar": "scar.png"}
        layers = item_layers(three(), pictures)
        assert isinstance(layers, tuple) and len(layers) == 3
        assert all(isinstance(layer, SketchLayer) for layer in layers)
        assert [layer.source for layer in layers] == ["sword.png", "cape.png", "scar.png"]

    def test_W4_place_size_turn_and_flip_are_the_items(self):
        item = Item(id="axe", placement=Placement.BESIDE, x=-0.25, y=1.75, scale=0.35, rotate_deg=-135.5, flip=True)
        (layer,) = item_layers(Outfit(items=(item,)), {"axe": "axe.png"})
        assert (layer.x, layer.y, layer.scale, layer.rotate_deg, layer.flip) == (-0.25, 1.75, 0.35, -135.5, True)
        (plain,) = item_layers(Outfit(items=(Item(id="axe"),)), {"axe": "axe.png"})
        assert (plain.x, plain.y, plain.scale, plain.rotate_deg, plain.flip) == (0.5, 0.5, 1.0, 0.0, False)

    @pytest.mark.parametrize("placement", list(Placement), ids=lambda p: p.value)
    def test_W4_under_only_for_behind_and_erase_only_for_erase(self, placement):
        (layer,) = item_layers(Outfit(items=(Item(id="thing", placement=placement),)), {"thing": b"picture"})
        assert layer.under is (placement is Placement.BEHIND)
        assert layer.erase is (placement is Placement.ERASE)

    def test_W4_the_thickness_makes_no_difference_to_the_layer(self):
        thin = item_layers(Outfit(items=(Item(id="a", thickness=Thickness.FLAT),)), {"a": "a.png"})
        fat = item_layers(Outfit(items=(Item(id="a", thickness=Thickness.ROUND),)), {"a": "a.png"})
        assert thin == fat

    def test_W4_hidden_items_are_skipped_and_need_no_picture(self):
        outfit = Outfit(items=(HELMET, SWORD, Item(id="ring", hidden=True), CAPE))
        layers = item_layers(outfit, {"sword": "s.png", "cape": "c.png"})
        assert [layer.source for layer in layers] == ["s.png", "c.png"]
        assert [layer.under for layer in layers] == [False, True]
        # a picture for a hidden item does no harm either
        again = item_layers(outfit, {"sword": "s.png", "cape": "c.png", "helmet": "h.png", "ring": "r.png"})
        assert again == layers

    def test_W4_layer_k_is_the_kth_shown_item(self):
        items = tuple(Item(id=f"item{index}", hidden=index in (0, 3, 4, 9), x=index / 10) for index in range(12))
        outfit = Outfit(items=items)
        layers = item_layers(outfit, {item.id: f"{item.id}.png" for item in items})
        assert len(layers) == len(outfit.shown) == 8
        for layer, item in zip(layers, outfit.shown):
            assert layer.source == f"{item.id}.png" and layer.x == item.x

    def test_W4_pictures_for_other_ids_are_ignored(self):
        layers = item_layers(Outfit(items=(SWORD,)), {"sword": "s.png", "banana": "b.png", "": None, 7: "seven"})
        assert len(layers) == 1 and layers[0].source == "s.png"

    def test_W4_nothing_shown_gives_no_layers(self):
        assert item_layers(Outfit(), {}) == ()
        assert item_layers(Outfit(), {"sword": "s.png"}) == ()
        assert item_layers(Outfit(items=(HELMET,)), {}) == ()

    def test_W4_the_picture_is_passed_on_unchanged_whatever_it_is(self, tmp_path):
        array = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
        keep = array.copy()
        encoded = b"\x89PNG\r\n\x1a\n not really a picture"
        mutable = bytearray(b"GIF89a")
        path = tmp_path / "shield.png"
        pictures = {"a": array, "b": encoded, "c": path, "d": str(path), "e": mutable}
        outfit = Outfit(items=tuple(Item(id=name) for name in "abcde"))
        layers = item_layers(outfit, pictures)
        assert layers[0].source is array or np.array_equal(layers[0].source, keep)
        assert isinstance(layers[0].source, np.ndarray) and layers[0].source.dtype == np.uint8
        assert layers[1].source == encoded and isinstance(layers[1].source, bytes)
        assert layers[2].source == path and layers[3].source == str(path) and isinstance(layers[3].source, str)
        assert layers[4].source == mutable
        assert np.array_equal(array, keep), "the picture handed in must not be altered"
        assert not path.exists(), "nothing here touches files"

    @pytest.mark.parametrize("wrap", [dict, types.MappingProxyType, collections.OrderedDict, collections.UserDict],
                             ids=["dict", "mappingproxy", "OrderedDict", "UserDict"])
    def test_W4_any_kind_of_mapping_is_accepted_and_left_as_it_was(self, wrap):
        plain = {"sword": "s.png", "cape": "c.png", "scar": "x.png", "spare": "y.png"}
        pictures = wrap(dict(plain))
        layers = item_layers(three(), pictures)
        assert [layer.source for layer in layers] == ["s.png", "c.png", "x.png"]
        assert dict(pictures) == plain

    def test_W4_same_inputs_same_result(self):
        pictures = {"sword": "s.png", "cape": "c.png", "scar": "x.png"}
        assert item_layers(three(), pictures) == item_layers(three(), pictures)

    @pytest.mark.parametrize("missing", ["sword", "cape", "scar"])
    def test_error_a_shown_item_without_a_picture_is_named(self, missing):
        pictures = {"sword": "s.png", "cape": "c.png", "scar": "x.png", "helmet": "h.png"}
        del pictures[missing]
        with pytest.raises(ItemsInputError) as caught:
            item_layers(add_item(three(), HELMET), pictures)
        assert missing in str(caught.value), f"the message does not name the item: {caught.value}"

    def test_error_no_pictures_at_all_for_an_outfit_that_shows_something(self):
        with pytest.raises(ItemsInputError):
            item_layers(three(), {})
        with pytest.raises(ItemsInputError):
            item_layers(three(), {"Sword": "s.png", "CAPE": "c.png", "scar ": "x.png"})

    @pytest.mark.parametrize("pictures", [None, [], ["s.png"], [("sword", "s.png")], "sword.png", b"png", 3, {"sword"},
                                          ("sword", "s.png")], ids=repr)
    def test_error_pictures_is_not_a_mapping(self, pictures):
        with pytest.raises(ItemsInputError):
            item_layers(three(), pictures)
        with pytest.raises(ItemsInputError):
            item_layers(Outfit(), pictures)

    @pytest.mark.parametrize("outfit", NOT_AN_OUTFIT, ids=repr)
    def test_error_outfit_is_not_an_outfit(self, outfit):
        with pytest.raises(ItemsInputError):
            item_layers(outfit, {"sword": "s.png"})


# --------------------------------------------------------------------------
# W5 - W8  dress
# --------------------------------------------------------------------------
def knight(kit, sword_rows=(4, 15), base_ids=(1, 2, 3)):
    """A piece of three regions (body 1, head 2, belt 3) carrying a sword
    (region 4, the first shown item) and a cape (region 5, the second)."""
    canvas = kit.Canvas(40, 48)
    canvas.block(12, 20, 27, 39)             # 1 body
    canvas.block(15, 10, 24, 19)             # 2 head
    canvas.block(12, 28, 27, 30)             # 3 belt
    canvas.block(30, sword_rows[0], 33, sword_rows[1], layer=1)   # 4 sword
    canvas.block(6, 22, 11, 36, layer=2)     # 5 cape
    return canvas.analysis(drawings=3, base_ids=base_ids)


WINGS = Part(name="wings", regions=(2,), build=Build.SLAB, thickness=Thickness.FLAT, thickness_scale=1.4, layer=Layer.BACK)
BELT = Part(name="belt", regions=(3,), build=Build.PAINT)
NOSE = Part(name="nose", regions=(1, 2), build=Build.LATHE, thickness=Thickness.ROUND, thickness_scale=0.6, layer=Layer.FRONT)
SHADOW = Part(name="shadow", regions=(3,), build=Build.SKIP)


class TestDressCarriesThePieceOver:
    def test_W5_numbers_are_translated_and_everything_else_of_a_part_is_kept(self, kit):
        recipe = Recipe(parts=(WINGS, BELT))
        analysis = knight(kit, base_ids=(3, 1, 2))   # the piece's regions were renumbered: 1->3, 2->1, 3->2
        result = dress(recipe, kit.outfit_of("sword", "cape"), analysis)
        wings, belt = result.recipe.parts[:2]
        assert wings == WINGS.model_copy(update={"regions": (1,)})
        assert belt == BELT.model_copy(update={"regions": (2,)})
        kit.check_dress(result, recipe, kit.outfit_of("sword", "cape"), analysis)

    def test_W5_every_number_of_a_part_is_translated(self, kit):
        recipe = Recipe(parts=(NOSE,))
        analysis = knight(kit, base_ids=(2, 3, 1))
        result = dress(recipe, kit.outfit_of("sword", "cape"), analysis)
        assert sorted(result.recipe.parts[0].regions) == [2, 3]
        assert result.recipe.parts[0].model_copy(update={"regions": NOSE.regions}) == NOSE

    def test_W5_every_build_is_carried_also_paint_and_skip(self, kit):
        parts = tuple(Part(name=build.value, regions=(index + 1,), build=build) for index, build in enumerate(Build))
        canvas = kit.Canvas(40, 48)
        for index in range(5):
            canvas.block(4 + 6 * index, 10, 8 + 6 * index, 30)
        canvas.block(4, 34, 30, 38, layer=1)
        analysis = canvas.analysis(drawings=2, base_ids=(1, 2, 3, 4, 5))
        result = dress(Recipe(parts=parts), kit.outfit_of("belt"), analysis)
        assert result.recipe.parts[:5] == parts
        assert [part.build for part in result.recipe.parts[:5]] == list(Build)

    def test_W5_a_number_that_is_gone_is_dropped_with_a_warning(self, kit):
        recipe = Recipe(parts=(NOSE,))                       # regions 1 and 2
        analysis = knight(kit, base_ids=(1, None, 3))        # the head is covered completely
        result = dress(recipe, kit.outfit_of("sword", "cape"), analysis)
        assert result.recipe.parts[0].regions == (1,)
        assert result.recipe.parts[0].name == "nose"
        assert len(result.warnings) >= 1
        kit.check_dress(result, recipe, kit.outfit_of("sword", "cape"), analysis)

    def test_W5_a_number_beyond_the_list_is_dropped_with_a_warning(self, kit):
        recipe = Recipe(parts=(Part(name="tail", regions=(1, 7, 32), build=Build.INFLATE),))
        analysis = knight(kit, base_ids=(2, 1))
        result = dress(recipe, kit.outfit_of("sword", "cape"), analysis)
        assert result.recipe.parts[0].regions == (2,)
        assert len(result.warnings) >= 1

    def test_W5_a_part_left_without_regions_is_dropped_with_a_warning(self, kit):
        recipe = Recipe(parts=(WINGS, BELT, SHADOW))          # 2, 3, 3
        analysis = knight(kit, base_ids=(1, None, 3))
        outfit = kit.outfit_of("sword", "cape")
        result = dress(recipe, outfit, analysis)
        names = [part.name for part in result.recipe.parts]
        assert "wings" not in names, "its only region is gone, so the part goes"
        assert names[0] == "belt"
        assert len(result.warnings) >= 1
        kit.check_dress(result, recipe, outfit, analysis)

    def test_W5_a_region_goes_to_the_first_part_that_claims_it(self, kit):
        # two regions of the piece on its own became one: both old numbers lead to region 1
        recipe = Recipe(parts=(Part(name="first", regions=(2,), build=Build.SLAB),
                               Part(name="second", regions=(3,), build=Build.INFLATE),
                               Part(name="third", regions=(3, 1), build=Build.INFLATE)))
        analysis = knight(kit, base_ids=(2, 1, 1))
        outfit = kit.outfit_of("sword", "cape")
        result = dress(recipe, outfit, analysis)
        base_parts = [part for part in result.recipe.parts if part.name in ("first", "second", "third")]
        assert [(part.name, part.regions) for part in base_parts] == [("first", (1,)), ("third", (2,))]
        assert len(result.warnings) >= 2, "one for the part that lost everything, one for the part that lost a number"
        kit.check_dress(result, recipe, outfit, analysis)

    def test_W5_two_numbers_of_one_part_that_became_one_region_are_listed_once(self, kit):
        recipe = Recipe(parts=(NOSE,))                        # regions 1 and 2
        analysis = knight(kit, base_ids=(3, 3, 1))
        result = dress(recipe, kit.outfit_of("sword", "cape"), analysis)
        assert result.recipe.parts[0].regions == (3,)

    def test_W5_everything_gone_leaves_only_the_item_parts(self, kit):
        recipe = Recipe(parts=(WINGS, BELT, NOSE))
        analysis = knight(kit, base_ids=(None, None, None))
        outfit = kit.outfit_of("sword", "cape")
        result = dress(recipe, outfit, analysis)
        assert [part.name for part in result.recipe.parts] == ["sword", "cape"]
        assert len(result.warnings) >= 3
        kit.check_dress(result, recipe, outfit, analysis)

    def test_W5_empty_base_ids_keep_the_numbers_as_they_are(self, kit):
        canvas = kit.Canvas(40, 48)
        canvas.block(12, 20, 27, 39)
        canvas.block(15, 10, 24, 19)
        parts = (Part(name="far", regions=(31, 2, 17), build=Build.SLAB, layer=Layer.BACK), WINGS, BELT, SHADOW)
        recipe = Recipe(parts=parts)
        for analysis in (canvas.analysis(), canvas.analysis(drawings=1)):
            for outfit in (Outfit(), Outfit(items=(HELMET,))):
                result = dress(recipe, outfit, analysis)
                assert result.recipe.parts == parts, "nothing was stacked: the parts are the base recipe's"
                assert result.recipe == recipe
                kit.check_dress(result, recipe, outfit, analysis)

    def test_W5_a_recipe_without_parts_gets_only_the_item_parts(self, kit):
        analysis = knight(kit)
        result = dress(Recipe(), kit.outfit_of("sword", "cape"), analysis)
        assert [part.name for part in result.recipe.parts] == ["sword", "cape"]


class TestDressAddsOnePartPerItem:
    def test_W6_the_part_of_an_item(self, kit):
        analysis = knight(kit)
        outfit = Outfit(items=(SWORD, CAPE))
        result = dress(Recipe(parts=(BELT,)), outfit, analysis)
        assert isinstance(result, DressResult)
        belt, sword, cape = result.recipe.parts
        assert belt == BELT
        assert sword == Part(name="sword", regions=(4,), build=Build.INFLATE, thickness=Thickness.THIN, layer=Layer.MIDDLE)
        assert cape == Part(name="cape", regions=(5,), build=Build.INFLATE, thickness=Thickness.FLAT, layer=Layer.BACK)
        assert sword.thickness_scale == 1.0

    @pytest.mark.parametrize("placement, layer", [(Placement.FRONT, Layer.FRONT), (Placement.BESIDE, Layer.MIDDLE),
                                                  (Placement.BEHIND, Layer.BACK)], ids=["front", "beside", "behind"])
    @pytest.mark.parametrize("thickness", [None, *Thickness], ids=lambda t: "none" if t is None else t.value)
    def test_W6_layer_follows_the_placement_and_thickness_the_item(self, kit, placement, layer, thickness):
        analysis = knight(kit)
        outfit = Outfit(items=(Item(id="thing", placement=placement, thickness=thickness), CAPE))
        part = dress(Recipe(), outfit, analysis).recipe.parts[0]
        assert part.name == "thing" and part.regions == (4,)
        assert part.build is Build.INFLATE
        assert part.layer is layer
        assert part.thickness is (thickness or Thickness.THIN)

    def test_W6_all_regions_of_the_items_drawing_in_ascending_order(self, kit):
        canvas = kit.Canvas(40, 48)
        canvas.block(10, 30, 14, 34, layer=1)   # 1 sword pommel
        canvas.block(16, 10, 26, 40)            # 2 body
        canvas.block(30, 30, 34, 34, layer=2)   # 3 shield boss
        canvas.block(10, 6, 14, 28, layer=1, kind=RegionKind.OUTLINE)   # 4 sword blade
        canvas.block(18, 12, 20, 14, kind=RegionKind.DETAIL)           # 5 eye
        canvas.block(28, 20, 36, 28, layer=2)   # 6 shield
        canvas.block(10, 36, 14, 38, layer=1, kind=RegionKind.DETAIL)   # 7 sword tassel
        analysis = canvas.analysis(drawings=3, base_ids=(2, 5))
        outfit = Outfit(items=(Item(id="sword", placement=Placement.BESIDE), Item(id="shield")))
        result = dress(Recipe(), outfit, analysis)
        assert [(part.name, part.regions) for part in result.recipe.parts] == [("sword", (1, 4, 7)), ("shield", (3, 6))]
        kit.check_dress(result, Recipe(), outfit, analysis)

    def test_W6_item_parts_come_after_the_pieces_parts_in_outfit_order(self, kit):
        analysis = knight(kit)
        result = dress(Recipe(parts=(WINGS, BELT)), Outfit(items=(CAPE, SWORD)), analysis)
        assert [part.name for part in result.recipe.parts] == ["wings", "belt", "cape", "sword"]
        # the first shown item owns layer 1 (region 4), the second layer 2 (region 5)
        assert result.recipe.parts[2].regions == (4,) and result.recipe.parts[3].regions == (5,)

    @pytest.mark.parametrize("placement", [Placement.PAINTED, Placement.ERASE], ids=["painted", "erase"])
    def test_W6_painted_and_erase_items_get_no_part(self, kit, placement):
        analysis = knight(kit)
        outfit = Outfit(items=(Item(id="scar", placement=placement), CAPE))
        result = dress(Recipe(parts=(BELT,)), outfit, analysis)
        assert [part.name for part in result.recipe.parts] == ["belt", "cape"]
        assert result.recipe.parts[1].regions == (5,), "the cape is still the SECOND shown item"
        for part in result.recipe.parts:
            assert 4 not in part.regions, "a painted item's regions are colour on the piece: no part lists them"

    def test_W6_hidden_items_get_no_part_and_do_not_count_as_a_layer(self, kit):
        analysis = knight(kit)
        outfit = Outfit(items=(HELMET, SWORD, Item(id="ring", hidden=True), CAPE, Item(id="boots", hidden=True)))
        result = dress(Recipe(), outfit, analysis)
        assert [(part.name, part.regions) for part in result.recipe.parts] == [("sword", (4,)), ("cape", (5,))]
        kit.check_dress(result, Recipe(), outfit, analysis)

    def test_W6_an_item_of_which_nothing_is_visible_gets_no_part_but_a_warning(self, kit):
        canvas = kit.Canvas(40, 48)
        canvas.block(12, 10, 27, 39)
        canvas.block(30, 10, 34, 30, layer=2)
        analysis = canvas.analysis(drawings=4, base_ids=(1,))     # nothing of items 1 and 3 is on the raster
        seen = dress(Recipe(), kit.outfit_of("ghost", "sword", "mist"), analysis)
        assert [(part.name, part.regions) for part in seen.recipe.parts] == [("sword", (2,))]
        assert len(seen.warnings) >= 2, f"two items are invisible, got {seen.warnings!r}"
        # the same goes for a painted item, which would not get a part anyway
        painted = Outfit(items=(Item(id="ghost", placement=Placement.PAINTED), Item(id="sword"), Item(id="mist")))
        assert len(dress(Recipe(), painted, analysis).warnings) >= 2

    def test_W6_an_erase_item_never_has_regions_and_that_is_no_reason_for_a_part(self, kit):
        canvas = kit.Canvas(40, 48)
        canvas.block(12, 10, 27, 39)
        canvas.block(30, 10, 34, 30, layer=2)
        analysis = canvas.analysis(drawings=3, layer_boxes=[(12, 10, 27, 39), (20, 4, 30, 14), (30, 10, 34, 30)],
                                   base_ids=(1,))
        outfit = Outfit(items=(Item(id="bite", placement=Placement.ERASE), Item(id="sword")))
        result = dress(Recipe(), outfit, analysis)
        assert [(part.name, part.regions) for part in result.recipe.parts] == [("sword", (2,))]
        kit.check_dress(result, Recipe(), outfit, analysis)

    def test_W6_all_twelve_items(self, kit):
        canvas = kit.Canvas(64, 48)
        canvas.block(2, 30, 60, 44)
        for index in range(12):
            canvas.block(2 + 5 * index, 4 + index, 5 + 5 * index, 20, layer=index + 1)
        analysis = canvas.analysis(drawings=13, base_ids=(1,))
        placements = [Placement.FRONT, Placement.BESIDE, Placement.BEHIND]
        outfit = Outfit(items=tuple(Item(id=f"item{index}", placement=placements[index % 3]) for index in range(12)))
        result = dress(Recipe(), outfit, analysis)
        assert [(part.name, part.regions) for part in result.recipe.parts] == [(f"item{i}", (i + 2,)) for i in range(12)]
        kit.check_dress(result, Recipe(), outfit, analysis)

    def test_W6_never_more_than_32_parts_the_surplus_item_parts_are_left_off_with_a_warning_each(self, kit):
        """The piece's own recipe already has 30 parts; three items would make 33."""
        canvas = kit.Canvas(40, 48)
        canvas.block(8, 20, 30, 40)              # 1 the piece
        canvas.block(8, 6, 12, 18, layer=1)      # 2
        canvas.block(16, 6, 20, 18, layer=2)     # 3
        canvas.block(24, 6, 28, 18, layer=3)     # 4
        boxes = [canvas.box_of(layer) for layer in range(4)]
        analysis = canvas.analysis(layer_boxes=boxes, base_ids=())     # numbers are kept as they are
        own = tuple(Part(name=f"own{index}", regions=(1,), build=Build.PAINT) for index in range(30))
        recipe = Recipe(parts=own)
        outfit = kit.outfit_of("first", "second", "third")
        result = dress(recipe, outfit, analysis)
        assert len(result.recipe.parts) == MAX_REGIONS == 32
        assert result.recipe.parts[:30] == own
        assert [part.name for part in result.recipe.parts[30:]] == ["first", "second"]
        assert len(result.warnings) >= 1
        fuller = Recipe(parts=own + (Part(name="own30", regions=(1,), build=Build.PAINT),
                                     Part(name="own31", regions=(1,), build=Build.PAINT)))
        full = dress(fuller, outfit, analysis)
        assert full.recipe.parts == fuller.parts, "no room for any item part"
        assert len(full.warnings) >= 3, "one warning for each item part that was left off"


class TestDressKeepsThePieceTheSameSize:
    """W7.  The knight's own drawing is 30 rows tall (rows 10 - 39)."""

    def test_W7_a_tall_item_makes_the_whole_taller_so_the_piece_keeps_its_size(self, kit):
        analysis = knight(kit, sword_rows=(0, 20))        # the sword reaches 10 rows above the head: 40 rows in all
        assert kit.rows_of(analysis.base_box) == 30 and kit.rows_of(analysis.silhouette_bbox) == 40
        outfit = kit.outfit_of("sword", "cape")
        with_stand = dress(Recipe(), outfit, analysis).recipe.tuning      # H0 40, stand 8 % = 3.2
        assert with_stand.height_mm == pytest.approx(3.2 + 36.8 * 40 / 30)
        assert with_stand.base_height_mm == pytest.approx(3.2), "the stand keeps its thickness"
        no_stand = dress(Recipe(base=BaseShape.NONE), outfit, analysis).recipe.tuning
        assert no_stand.height_mm == pytest.approx(40.0 * 40 / 30)
        assert no_stand.base_height_mm is None

    @pytest.mark.parametrize("base", [BaseShape.DISC, BaseShape.SQUARE], ids=["disc", "square"])
    def test_W7_a_stand_thickness_given_in_the_recipe_is_used(self, kit, base):
        analysis = knight(kit, sword_rows=(4, 15))        # 6 rows above the head: 36 rows
        recipe = Recipe(base=base, tuning=Tuning(height_mm=60.0, base_height_mm=6.0))
        tuning = dress(recipe, kit.outfit_of("sword", "cape"), analysis).recipe.tuning
        assert tuning.height_mm == pytest.approx(6.0 + 54.0 * 36 / 30)
        assert tuning.base_height_mm == pytest.approx(6.0)

    def test_W7_without_a_stand_the_stand_thickness_is_not_counted(self, kit):
        analysis = knight(kit, sword_rows=(4, 15))
        recipe = Recipe(base=BaseShape.NONE, tuning=Tuning(height_mm=60.0, base_height_mm=6.0))
        tuning = dress(recipe, kit.outfit_of("sword", "cape"), analysis).recipe.tuning
        assert tuning.height_mm == pytest.approx(60.0 * 36 / 30)
        assert tuning.base_height_mm == pytest.approx(6.0)

    def test_W7_an_item_below_the_piece_counts_as_well(self, kit):
        canvas = kit.Canvas(40, 48)
        canvas.block(12, 6, 27, 25)                  # the piece: 20 rows
        canvas.block(10, 26, 29, 35, layer=1)        # boots: 10 more rows below
        analysis = canvas.analysis(drawings=2, base_ids=(1,))
        tuning = dress(Recipe(base=BaseShape.NONE), kit.outfit_of("boots"), analysis).recipe.tuning
        assert tuning.height_mm == pytest.approx(40.0 * 30 / 20)

    def test_W7_items_that_do_not_make_the_drawing_taller_change_nothing(self, kit):
        analysis = knight(kit, sword_rows=(12, 36))       # wider, not taller
        recipe = Recipe(tuning=Tuning(height_mm=77.0, base_height_mm=7.0, base_scale=1.3, smooth=5))
        result = dress(recipe, kit.outfit_of("sword", "cape"), analysis)
        assert result.recipe.tuning == recipe.tuning

    def test_W7_a_single_drawing_changes_nothing(self, kit):
        canvas = kit.Canvas(40, 48)
        canvas.block(12, 10, 27, 39)
        recipe = Recipe(tuning=Tuning(height_mm=33.0))
        for analysis in (canvas.analysis(), canvas.analysis(drawings=1)):
            assert dress(recipe, Outfit(), analysis).recipe.tuning == recipe.tuning

    def test_W7_what_counts_is_the_box_of_the_pieces_own_drawing_before_anything_was_covered(self, kit):
        """The piece drew rows 10 - 39 (30 rows); an eraser took its top 10 rows
        away, so 20 rows are left to see: the whole becomes LOWER, the piece
        itself keeps its scale."""
        canvas = kit.Canvas(40, 48)
        canvas.block(12, 20, 27, 39)
        analysis = canvas.analysis(layer_boxes=[(12, 10, 27, 39), (10, 8, 29, 19)], base_ids=(1,))
        outfit = Outfit(items=(Item(id="bite", placement=Placement.ERASE),))
        tuning = dress(Recipe(base=BaseShape.NONE), outfit, analysis).recipe.tuning
        assert tuning.height_mm == pytest.approx(40.0 * 20 / 30)
        with_stand = dress(Recipe(), outfit, analysis).recipe.tuning
        assert with_stand.height_mm == pytest.approx(3.2 + 36.8 * 20 / 30)
        assert with_stand.base_height_mm == pytest.approx(3.2)

    def test_W7_a_piece_that_put_nothing_on_the_raster_is_measured_by_what_is_there(self, kit):
        canvas = kit.Canvas(40, 48)
        canvas.block(12, 10, 27, 39, layer=1)
        analysis = canvas.analysis(layer_boxes=[None, (12, 10, 27, 39)], base_ids=(None,))
        recipe = Recipe(tuning=Tuning(height_mm=50.0))
        assert dress(recipe, kit.outfit_of("armour"), analysis).recipe.tuning == recipe.tuning

    def test_W7_the_height_stays_within_what_a_recipe_allows(self, kit):
        tall = knight(kit, sword_rows=(0, 20))            # 40 rows against 30
        outfit = kit.outfit_of("sword", "cape")
        top = dress(Recipe(tuning=Tuning(height_mm=480.0)), outfit, tall).recipe.tuning      # would be 620.8
        assert top.height_mm == pytest.approx(500.0)
        assert top.base_height_mm == pytest.approx(38.4)
        top_bare = dress(Recipe(base=BaseShape.NONE, tuning=Tuning(height_mm=500.0)), outfit, tall).recipe.tuning
        assert top_bare.height_mm == pytest.approx(500.0)

        canvas = kit.Canvas(40, 48)
        canvas.block(12, 30, 27, 39)                       # 10 rows are left of a piece that drew 40
        short = canvas.analysis(layer_boxes=[(12, 0, 27, 39), (10, 0, 29, 29)], base_ids=(1,))
        eraser = Outfit(items=(Item(id="bite", placement=Placement.ERASE),))
        low = dress(Recipe(base=BaseShape.NONE, tuning=Tuning(height_mm=12.0)), eraser, short).recipe.tuning
        assert low.height_mm == pytest.approx(5.0), "3 mm would be less than a recipe allows"

    def test_W7_the_stand_stays_within_what_a_recipe_allows_for_the_new_height(self, kit):
        canvas = kit.Canvas(40, 48)
        canvas.block(12, 30, 27, 39)                       # 10 of 40 rows are left
        short = canvas.analysis(layer_boxes=[(12, 0, 27, 39), (10, 0, 29, 29)], base_ids=(1,))
        eraser = Outfit(items=(Item(id="bite", placement=Placement.ERASE),))
        # stand 100 mm of 200: the whole becomes 100 + 100 / 4 = 125, and a stand may be half of that at most
        thick = dress(Recipe(tuning=Tuning(height_mm=200.0, base_height_mm=100.0)), eraser, short).recipe.tuning
        assert thick.height_mm == pytest.approx(125.0)
        assert thick.base_height_mm == pytest.approx(62.5)
        # stand 8 % of 6 mm = 0.48: the whole would be 1.86 -> 5; a stand is 0.5 mm at least
        thin = dress(Recipe(tuning=Tuning(height_mm=6.0)), eraser, short).recipe.tuning
        assert thin.height_mm == pytest.approx(5.0)
        assert thin.base_height_mm == pytest.approx(0.5)


class TestDressLeavesTheRestAlone:
    def test_W8_everything_else_is_the_base_recipes(self, kit):
        recipe = Recipe(
            subject="a knight in green", style=Style.TOKEN, thickness=Thickness.ROUND, base=BaseShape.SQUARE,
            base_color=(12, 200, 99), back=BackMode.MIRROR, parts=(WINGS,),
            tuning=Tuning(height_mm=55.0, base_height_mm=4.0, base_scale=1.7, thickness_scale=0.4, smooth=7,
                          paint_outlines=False, flat_colors=True, mesh_step=5, texture_size=512),
        )
        analysis = knight(kit, sword_rows=(0, 20))
        outfit = kit.outfit_of("sword", "cape")
        got = dress(recipe, outfit, analysis).recipe
        assert (got.version, got.subject, got.style, got.thickness) == (1, "a knight in green", Style.TOKEN, Thickness.ROUND)
        assert (got.base, got.base_color, got.back) == (BaseShape.SQUARE, (12, 200, 99), BackMode.MIRROR)
        tuning = got.tuning
        assert (tuning.base_scale, tuning.thickness_scale, tuning.smooth) == (1.7, 0.4, 7)
        assert (tuning.paint_outlines, tuning.flat_colors, tuning.mesh_step, tuning.texture_size) == (False, True, 5, 512)
        kit.check_dress(dress(recipe, outfit, analysis), recipe, outfit, analysis)

    def test_an_outfit_that_shows_nothing_gives_the_base_recipe_back(self, kit):
        recipe = Recipe(subject="plain", parts=(WINGS, BELT), tuning=Tuning(height_mm=31.0))
        canvas = kit.Canvas(40, 48)
        canvas.block(12, 20, 27, 39)
        canvas.block(15, 10, 24, 19)
        canvas.block(12, 28, 27, 30)
        for analysis in (canvas.analysis(), canvas.analysis(drawings=1, base_ids=(1, 2, 3))):
            for outfit in (Outfit(), Outfit(revision=3, items=(HELMET,))):
                result = dress(recipe, outfit, analysis)
                assert result.recipe == recipe

    def test_inputs_are_never_changed_and_the_result_repeats(self, kit):
        recipe = Recipe(parts=(WINGS, BELT, NOSE), tuning=Tuning(height_mm=44.0))
        recipe_before = recipe.model_dump_json()
        outfit = Outfit(revision=2, items=(SWORD, HELMET, CAPE))
        outfit_before = outfit.model_dump_json()
        analysis = knight(kit, sword_rows=(0, 20), base_ids=(1, None, 3))
        labels_before = analysis.labels.copy()
        regions_before, boxes_before, ids_before = analysis.regions, analysis.layer_boxes, analysis.base_ids
        first = dress(recipe, outfit, analysis)
        second = dress(recipe, outfit, analysis)
        assert first == second
        assert recipe.model_dump_json() == recipe_before and outfit.model_dump_json() == outfit_before
        assert np.array_equal(analysis.labels, labels_before)
        assert (analysis.regions, analysis.layer_boxes, analysis.base_ids) == (regions_before, boxes_before, ids_before)


class TestDressErrors:
    @pytest.mark.parametrize("recipe", [None, {}, {"style": "figure"}, "recipe.json", 3, Outfit(), Tuning()], ids=repr)
    def test_error_recipe_is_not_a_recipe(self, kit, recipe):
        with pytest.raises(ItemsInputError):
            dress(recipe, kit.outfit_of("sword", "cape"), knight(kit))

    @pytest.mark.parametrize("outfit", NOT_AN_OUTFIT, ids=repr)
    def test_error_outfit_is_not_an_outfit(self, kit, outfit):
        with pytest.raises(ItemsInputError):
            dress(Recipe(), outfit, knight(kit))

    def test_error_analysis_is_not_an_analysis(self, kit):
        analysis = knight(kit)
        for wrong in (None, analysis.labels, analysis.model_dump(), "analysis", 5, [analysis], Recipe()):
            with pytest.raises(ItemsInputError):
                dress(Recipe(), kit.outfit_of("sword", "cape"), wrong)

    @pytest.mark.parametrize("shown", [1, 3, 4, 12])
    def test_error_the_analysis_does_not_belong_to_this_outfit(self, kit, shown):
        """The knight's analysis stacks the piece and TWO items."""
        outfit = Outfit(items=tuple(Item(id=f"item{index}") for index in range(shown)))
        with pytest.raises(ItemsInputError):
            dress(Recipe(), outfit, knight(kit))

    def test_error_items_shown_but_the_analysis_is_of_a_single_drawing(self, kit):
        canvas = kit.Canvas(40, 48)
        canvas.block(12, 10, 27, 39)
        for analysis in (canvas.analysis(), canvas.analysis(drawings=1, base_ids=(1,))):
            with pytest.raises(ItemsInputError):
                dress(Recipe(), kit.outfit_of("sword"), analysis)

    def test_hidden_items_do_not_count_when_matching_the_analysis(self, kit):
        analysis = knight(kit)
        fits = Outfit(items=(HELMET, SWORD, CAPE, Item(id="ring", hidden=True)))
        assert [part.name for part in dress(Recipe(), fits, analysis).recipe.parts] == ["sword", "cape"]
        too_many = modify_item(fits, "helmet", {"hidden": False})
        with pytest.raises(ItemsInputError):
            dress(Recipe(), too_many, analysis)

    def test_only_documented_errors_for_every_wrong_argument_at_once(self):
        with pytest.raises(ItemsInputError):
            dress(None, None, None)
        with pytest.raises(ItemsInputError):
            dress("a", "b", "c")
