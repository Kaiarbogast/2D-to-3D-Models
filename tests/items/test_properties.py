"""Property-based tests for the ``items`` module (Hypothesis).

Black-box, from ``contracts/items.py`` only.  The boundary is hammered with
generated, malformed and boundary inputs: whatever goes in, the functions
either return what rules W1 - W8 describe or raise one of the documented
errors - nothing else ever escapes, and nothing handed in is changed.
"""

from __future__ import annotations

import collections
import math
import random
import string
import types

import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from contracts.common import is_safe_name
from contracts.items import (
    ITEM_FIELDS,
    MAX_ITEM_ID_CHARS,
    MAX_ITEMS,
    Item,
    ItemExistsError,
    ItemNotFoundError,
    ItemsError,
    ItemsInputError,
    Outfit,
    Placement,
    TooManyItemsError,
)
from contracts.recipe import Recipe, Thickness
from contracts.sketch import SketchAnalysis, SketchLayer
from sketch2piece.items import add_item, dress, item_layers, modify_item, remove_item

_QUIET = [HealthCheck.function_scoped_fixture, HealthCheck.too_slow, HealthCheck.filter_too_much,
          HealthCheck.data_too_large]
MANY = settings(max_examples=200, deadline=None, database=None, suppress_health_check=_QUIET)
SOME = settings(max_examples=80, deadline=None, database=None, suppress_health_check=_QUIET)

_first = string.ascii_letters + string.digits
item_ids = (
    st.builds(lambda head, tail: head + tail, st.sampled_from(_first), st.text(_first + "-_", max_size=MAX_ITEM_ID_CHARS - 1))
    .filter(is_safe_name)
)
finite = dict(allow_nan=False, allow_infinity=False)
items = st.builds(
    Item,
    id=item_ids,
    placement=st.sampled_from(Placement),
    x=st.floats(-1.0, 2.0, **finite),
    y=st.floats(-1.0, 2.0, **finite),
    scale=st.floats(0.05, 4.0, **finite),
    rotate_deg=st.floats(-360.0, 360.0, **finite),
    flip=st.booleans(),
    thickness=st.one_of(st.none(), st.sampled_from(Thickness)),
    hidden=st.booleans(),
)
outfits = st.builds(
    lambda revision, some: Outfit(revision=revision, items=tuple(some)),
    st.integers(0, 10_000),
    st.lists(items, max_size=MAX_ITEMS, unique_by=lambda item: item.id),
)
junk = st.one_of(
    st.none(), st.booleans(), st.integers(), st.floats(), st.text(max_size=20), st.binary(max_size=20),
    st.lists(st.integers(), max_size=3), st.tuples(st.text(max_size=5), st.integers()),
    st.dictionaries(st.text(max_size=8), st.one_of(st.none(), st.integers(), st.text(max_size=8)), max_size=3),
    st.sampled_from([Item(id="stray"), Recipe(), Placement.FRONT, object(), float("nan"), {"x"}, b"", "", [], {}]),
)

# values every field allows / never allows, whatever the item
GOOD_VALUES = {
    "placement": st.one_of(st.sampled_from(Placement), st.sampled_from([p.value for p in Placement])),
    "x": st.floats(-1.0, 2.0, **finite),
    "y": st.floats(-1.0, 2.0, **finite),
    "scale": st.floats(0.05, 4.0, **finite),
    "rotate_deg": st.floats(-360.0, 360.0, **finite),
    "flip": st.booleans(),
    "thickness": st.one_of(st.none(), st.sampled_from(Thickness), st.sampled_from([t.value for t in Thickness])),
    "hidden": st.booleans(),
}
_not_a_number = st.one_of(st.none(), st.sampled_from(["left", "", "a lot", float("nan"), float("inf"), float("-inf")]),
                          st.lists(st.integers(), max_size=2), st.dictionaries(st.text(max_size=3), st.integers(), max_size=1))
_not_a_word = st.one_of(
    st.integers(2, 99), st.lists(st.text(max_size=4), max_size=2),
    st.text(max_size=12).filter(lambda s: s not in {p.value for p in Placement} | {t.value for t in Thickness}),
)
_not_yes_or_no = st.one_of(st.none(), st.sampled_from(["maybe", "perhaps", "", "2", "sometimes"]), st.integers(2, 99),
                           st.floats(1.5, 99.0), st.lists(st.booleans(), max_size=2))
BAD_VALUES = {
    "placement": st.one_of(st.none(), _not_a_word),
    "x": st.one_of(_not_a_number, st.floats(2.001, 1e9), st.floats(-1e9, -1.001)),
    "y": st.one_of(_not_a_number, st.floats(2.001, 1e9), st.floats(-1e9, -1.001)),
    "scale": st.one_of(_not_a_number, st.floats(4.001, 1e9), st.floats(-1e9, 0.0499)),
    "rotate_deg": st.one_of(_not_a_number, st.floats(360.001, 1e9), st.floats(-1e9, -360.001)),
    "flip": _not_yes_or_no,
    "thickness": _not_a_word,
    "hidden": _not_yes_or_no,
}
good_changes = st.dictionaries(st.sampled_from(ITEM_FIELDS), st.none(), min_size=1).flatmap(
    lambda chosen: st.fixed_dictionaries({field: GOOD_VALUES[field] for field in chosen})
)


def as_stored(field: str, value):
    """What a field holds after a value was given as text."""
    if field == "placement":
        return Placement(value)
    if field == "thickness" and value is not None:
        return Thickness(value)
    return value


# --------------------------------------------------------------------------
# the data models
# --------------------------------------------------------------------------
@MANY
@given(outfit=outfits)
def test_property_any_outfit_survives_the_outfit_file(outfit):
    text = outfit.model_dump_json(indent=2)
    assert Outfit.model_validate_json(text) == outfit
    assert Outfit.model_validate_json(outfit.model_dump_json()) == outfit
    assert Outfit.model_validate(outfit.model_dump()) == outfit
    assert outfit.shown == tuple(item for item in outfit.items if not item.hidden)
    for item in outfit.items:
        assert outfit.item(item.id) == item


@MANY
@given(name=st.one_of(st.text(max_size=60), item_ids))
@example(name="con")
@example(name="sword\n")
@example(name="x" * 41)
@example(name="x" * 40)
def test_property_an_item_id_is_a_safe_name_of_at_most_40_characters(name):
    usable = is_safe_name(name) and len(name) <= MAX_ITEM_ID_CHARS
    try:
        item = Item(id=name)
    except ValueError:
        assert not usable, f"{name!r} is a safe name of at most 40 characters but was refused"
    else:
        assert usable, f"{name!r} was accepted as an item id"
        assert item.id == name


# --------------------------------------------------------------------------
# W1 - W3: any game session, compared with a plain list kept on the side
# --------------------------------------------------------------------------
_step = st.one_of(
    st.tuples(st.just("add"), items),
    st.tuples(st.just("add-known"), st.integers(0, 30), items),
    st.tuples(st.just("remove"), st.integers(0, 30)),
    st.tuples(st.just("remove-unknown"), item_ids),
    st.tuples(st.just("modify"), st.integers(0, 30), good_changes),
    st.tuples(st.just("modify-unknown"), item_ids, good_changes),
)


@MANY
@given(start=outfits, steps=st.lists(_step, max_size=25))
def test_property_a_session_of_changes_follows_W1_W2_W3(start, steps):
    outfit = start
    worn = list(start.items)          # the plain list kept on the side
    changes_made = 0
    for step in steps:
        before = outfit
        kind = step[0]
        if kind in ("add", "add-known"):
            item = step[-1]
            if kind == "add-known" and worn:
                item = item.model_copy(update={"id": worn[step[1] % len(worn)].id})
            known = any(other.id == item.id for other in worn)
            full = len(worn) >= MAX_ITEMS
            if known or full:
                expected = (ItemExistsError, TooManyItemsError) if known and full else (
                    ItemExistsError if known else TooManyItemsError)
                with pytest.raises(expected):
                    add_item(outfit, item)
            else:
                outfit = add_item(outfit, item)
                worn.append(item)
                changes_made += 1
        elif kind == "remove" and worn:
            victim = worn.pop(step[1] % len(worn))
            outfit = remove_item(outfit, victim.id)
            changes_made += 1
        elif kind in ("remove", "remove-unknown"):
            name = step[1] if kind == "remove-unknown" else "nothing-here"
            if not any(other.id == name for other in worn):
                with pytest.raises(ItemNotFoundError):
                    remove_item(outfit, name)
        elif kind == "modify" and worn:
            position = step[1] % len(worn)
            new_values = {field: as_stored(field, value) for field, value in step[2].items()}
            outfit = modify_item(outfit, worn[position].id, step[2])
            worn[position] = worn[position].model_copy(update=new_values)
            changes_made += 1
        elif kind == "modify-unknown" and not any(other.id == step[1] for other in worn):
            with pytest.raises(ItemNotFoundError):
                modify_item(outfit, step[1], step[2])
        assert isinstance(outfit, Outfit)
        assert outfit.items == tuple(worn), f"after {step!r}"
        assert outfit.revision == start.revision + changes_made, "every add, remove or modify adds one"
        assert before.items == before.items and before is not None
    assert Outfit.model_validate(outfit.model_dump()) == outfit
    assert start.revision == outfit.revision - changes_made


@MANY
@given(outfit=outfits, item=items)
def test_property_add_then_remove_gives_the_items_back(outfit, item):
    if any(other.id == item.id for other in outfit.items) or len(outfit.items) >= MAX_ITEMS:
        with pytest.raises((ItemExistsError, TooManyItemsError)):
            add_item(outfit, item)
        return
    added = add_item(outfit, item)
    assert added.items == outfit.items + (item,)
    back = remove_item(added, item.id)
    assert back.items == outfit.items and back.revision == outfit.revision + 2


@MANY
@given(outfit=outfits.filter(lambda o: len(o.items) > 0), pick=st.integers(0, 30), field=st.sampled_from(ITEM_FIELDS),
       data=st.data())
def test_property_modify_an_unusable_value_is_an_input_error_naming_the_field(outfit, pick, field, data):
    target = outfit.items[pick % len(outfit.items)]
    value = data.draw(BAD_VALUES[field], label="value")
    companions = data.draw(st.one_of(st.just({}), good_changes), label="other changes")
    changes = {**{k: v for k, v in companions.items() if k != field}, field: value}
    with pytest.raises(ItemsInputError) as caught:
        modify_item(outfit, target.id, changes)
    assert field in str(caught.value), f"the message does not name '{field}': {caught.value}"


@MANY
@given(outfit=outfits.filter(lambda o: len(o.items) > 0), pick=st.integers(0, 30),
       name=st.text(max_size=12).filter(lambda s: s not in ITEM_FIELDS), value=junk, companions=st.one_of(st.just({}), good_changes))
@example(outfit=Outfit(items=(Item(id="a"),)), pick=0, name="id", value="b", companions={})
@example(outfit=Outfit(items=(Item(id="a"),)), pick=0, name="id", value="a", companions={"x": 0.1})
def test_property_modify_a_field_that_is_not_changeable_is_an_input_error(outfit, pick, name, value, companions):
    target = outfit.items[pick % len(outfit.items)]
    with pytest.raises(ItemsInputError):
        modify_item(outfit, target.id, {**companions, name: value})


# --------------------------------------------------------------------------
# W4
# --------------------------------------------------------------------------
_pictures = st.one_of(
    st.text(min_size=1, max_size=20), st.binary(min_size=1, max_size=20),
    st.builds(lambda seed: np.full((3, 4, 3), seed % 256, dtype=np.uint8), st.integers(0, 999)),
)


@MANY
@given(outfit=outfits, data=st.data(), spare=st.dictionaries(st.text(max_size=6), _pictures, max_size=3),
       wrap=st.sampled_from([dict, types.MappingProxyType, collections.OrderedDict]))
def test_property_item_layers_follows_W4(outfit, data, spare, wrap):
    drawn = {item.id: data.draw(_pictures, label=f"picture of {item.id}") for item in outfit.items
             if not item.hidden or data.draw(st.booleans(), label=f"hidden {item.id} has a picture")}
    pictures = {**{k: v for k, v in spare.items() if k not in {item.id for item in outfit.items}}, **drawn}
    layers = item_layers(outfit, wrap(pictures))
    assert isinstance(layers, tuple) and len(layers) == len(outfit.shown)
    for layer, item in zip(layers, outfit.shown):
        assert isinstance(layer, SketchLayer)
        picture = drawn[item.id]
        if isinstance(picture, np.ndarray):
            assert layer.source is picture or np.array_equal(layer.source, picture)
        else:
            assert layer.source == picture and type(layer.source) is type(picture)
        assert layer.under is (item.placement is Placement.BEHIND)
        assert layer.erase is (item.placement is Placement.ERASE)
        assert (layer.x, layer.y, layer.scale, layer.rotate_deg, layer.flip) == (
            item.x, item.y, item.scale, item.rotate_deg, item.flip)
    if outfit.shown:
        missing = data.draw(st.sampled_from([item.id for item in outfit.shown]), label="picture taken away")
        fewer = {k: v for k, v in pictures.items() if k != missing}
        with pytest.raises(ItemsInputError) as caught:
            item_layers(outfit, wrap(fewer))
        assert missing in str(caught.value)


# --------------------------------------------------------------------------
# W5 - W8
# --------------------------------------------------------------------------
@settings(max_examples=250, deadline=None, database=None, suppress_health_check=_QUIET)
@given(seed=st.integers(0, 10**9))
def test_property_dress_follows_W5_to_W8_for_any_piece_outfit_and_stacked_drawing(kit, seed):
    recipe, outfit, analysis = kit.random_case(seed)
    recipe_before, outfit_before = recipe.model_dump_json(), outfit.model_dump_json()
    labels_before = analysis.labels.copy()
    result = dress(recipe, outfit, analysis)
    kit.check_dress(result, recipe, outfit, analysis)
    assert dress(recipe, outfit, analysis) == result, "same inputs, same result"
    assert recipe.model_dump_json() == recipe_before and outfit.model_dump_json() == outfit_before
    assert np.array_equal(analysis.labels, labels_before)


@SOME
@given(seed=st.integers(0, 10**9), wrong=st.integers(0, 12))
def test_property_dress_refuses_an_analysis_that_belongs_to_another_outfit(kit, seed, wrong):
    """An outfit that shows items needs a stacked drawing of exactly one
    drawing more than it shows."""
    rng = random.Random(seed)
    outfit = kit.random_outfit(rng)
    shown = len(outfit.shown)
    if shown == 0 or wrong == shown:
        return
    analysis = kit.random_stack(rng, wrong, stacked=wrong > 0 or rng.random() < 0.5)
    assert len(analysis.layer_boxes) != shown + 1
    with pytest.raises(ItemsInputError):
        dress(kit.random_recipe(rng, 3), outfit, analysis)


@SOME
@given(seed=st.integers(0, 10**9), factor=st.floats(0.05, 12.0, **finite), stand=st.booleans(),
       height=st.floats(5.0, 500.0, **finite), stand_share=st.one_of(st.none(), st.floats(0.01, 0.5)))
def test_property_dress_W7_the_piece_keeps_its_scale(kit, seed, factor, stand, height, stand_share):
    """However tall the items make the drawing: millimetres per row of the
    piece's own drawing stay what they were (until a limit of Tuning is hit),
    and so does the stand."""
    from contracts.recipe import BaseShape, Tuning

    base_rows = 20
    all_rows = max(1, min(200, round(base_rows * factor)))
    canvas = kit.Canvas(24, 220)
    if all_rows >= base_rows:
        canvas.block(6, 8 + all_rows - base_rows, 15, 8 + all_rows - 1)
        if all_rows > base_rows:
            canvas.block(8, 8, 12, 8 + all_rows - base_rows - 1, layer=1)
        boxes = [canvas.box_of(0), canvas.box_of(1)]
    else:
        canvas.block(6, 8, 15, 8 + all_rows - 1)
        boxes = [(6, 8, 15, 8 + base_rows - 1), (6, 8 + all_rows, 15, 8 + base_rows - 1)]
    analysis = canvas.analysis(layer_boxes=boxes, base_ids=(1,))
    base_height = None if stand_share is None else max(0.5, min(100.0, stand_share * height))
    if base_height is not None and base_height > 0.5 * height:
        base_height = None
    recipe = Recipe(base=BaseShape.DISC if stand else BaseShape.NONE, tuning=Tuning(height_mm=height, base_height_mm=base_height))
    outfit = Outfit(items=(Item(id="thing", placement=Placement.BESIDE if all_rows >= base_rows else Placement.ERASE),))
    result = dress(recipe, outfit, analysis)
    kit.check_dress(result, recipe, outfit, analysis)
    tuning = result.recipe.tuning
    assert 5.0 <= tuning.height_mm <= 500.0
    b = 0.0 if not stand else (base_height if base_height is not None else 0.08 * height)
    exact = b + (height - b) * all_rows / base_rows
    if all_rows != base_rows and 5.0 < exact < 500.0:
        assert math.isclose(tuning.height_mm, exact, rel_tol=1e-9)
        new_b = 0.0 if not stand else tuning.base_height_mm
        if not stand or (0.5 <= b <= 0.5 * exact):
            assert math.isclose((tuning.height_mm - new_b) / all_rows, (height - b) / base_rows, rel_tol=1e-9), (
                "millimetres per row of the drawing changed"
            )


# --------------------------------------------------------------------------
# nothing but the documented errors, whatever is handed in
# --------------------------------------------------------------------------
@MANY
@given(outfit=st.one_of(outfits, junk), item=st.one_of(items, junk))
def test_property_add_item_anything_gives_an_outfit_or_a_documented_error(outfit, item):
    try:
        result = add_item(outfit, item)
    except (ItemsInputError, ItemExistsError, TooManyItemsError):
        return
    assert isinstance(outfit, Outfit) and isinstance(item, Item), "a result for something that is not an outfit / item"
    assert result.items == outfit.items + (item,) and result.revision == outfit.revision + 1


@MANY
@given(outfit=st.one_of(outfits, junk), item_id=st.one_of(item_ids, junk), pick=st.integers(0, 30))
def test_property_remove_item_anything_gives_an_outfit_or_a_documented_error(outfit, item_id, pick):
    if isinstance(outfit, Outfit) and outfit.items and pick % 2:
        item_id = outfit.items[pick % len(outfit.items)].id
    try:
        result = remove_item(outfit, item_id)
    except (ItemsInputError, ItemNotFoundError):
        return
    assert isinstance(outfit, Outfit) and isinstance(item_id, str)
    assert result.items == tuple(item for item in outfit.items if item.id != item_id)
    assert len(result.items) == len(outfit.items) - 1 and result.revision == outfit.revision + 1


@MANY
@given(outfit=st.one_of(outfits, junk), item_id=st.one_of(item_ids, junk), pick=st.integers(0, 30),
       changes=st.one_of(good_changes, junk, st.dictionaries(st.one_of(st.sampled_from(ITEM_FIELDS + ("id",)), st.text(max_size=5)), junk, max_size=4)))
def test_property_modify_item_anything_gives_an_outfit_or_a_documented_error(outfit, item_id, pick, changes):
    if isinstance(outfit, Outfit) and outfit.items and pick % 2:
        item_id = outfit.items[pick % len(outfit.items)].id
    try:
        result = modify_item(outfit, item_id, changes)
    except (ItemsInputError, ItemNotFoundError):
        return
    assert isinstance(outfit, Outfit) and isinstance(item_id, str) and isinstance(changes, collections.abc.Mapping)
    assert changes and set(changes) <= set(ITEM_FIELDS)
    assert [item.id for item in result.items] == [item.id for item in outfit.items]
    assert result.revision == outfit.revision + 1
    for old, new in zip(outfit.items, result.items):
        if old.id != item_id:
            assert new == old
        else:
            for field in ITEM_FIELDS:
                if field not in changes:
                    assert getattr(new, field) == getattr(old, field)


@MANY
@given(outfit=st.one_of(outfits, junk), pictures=st.one_of(junk, st.dictionaries(st.one_of(item_ids, st.text(max_size=5)), junk, max_size=6)))
def test_property_item_layers_anything_gives_layers_or_a_documented_error(outfit, pictures):
    try:
        result = item_layers(outfit, pictures)
    except ItemsInputError:
        return
    assert isinstance(outfit, Outfit) and isinstance(pictures, collections.abc.Mapping)
    assert isinstance(result, tuple) and len(result) == len(outfit.shown)
    assert all(isinstance(layer, SketchLayer) for layer in result)


@settings(max_examples=150, deadline=None, database=None, suppress_health_check=_QUIET)
@given(seed=st.integers(0, 10**9), which=st.integers(0, 7), stray=junk, other_seed=st.integers(0, 10**9))
def test_property_dress_anything_gives_a_result_or_a_documented_error(kit, seed, which, stray, other_seed):
    """One, two or all three arguments are replaced by junk, or by a piece of
    another case that does not belong."""
    recipe, outfit, analysis = kit.random_case(seed)
    _, other_outfit, other_analysis = kit.random_case(other_seed)
    if which & 1:
        recipe = stray
    if which & 2:
        outfit = stray if which & 1 else other_outfit
    if which & 4:
        analysis = stray if which & 2 else other_analysis
    try:
        result = dress(recipe, outfit, analysis)
    except ItemsInputError:
        return
    except ItemsError as exc:  # the family's other members are not documented for dress
        raise AssertionError(f"dress raised {type(exc).__name__}, only ItemsInputError is documented") from exc
    assert isinstance(recipe, Recipe) and isinstance(outfit, Outfit) and isinstance(analysis, SketchAnalysis)
    shown = len(outfit.shown)
    if shown:
        assert len(analysis.layer_boxes) == shown + 1, "a result for an analysis that does not belong to the outfit"
    if shown or len(analysis.layer_boxes) <= 1:
        kit.check_dress(result, recipe, outfit, analysis)
