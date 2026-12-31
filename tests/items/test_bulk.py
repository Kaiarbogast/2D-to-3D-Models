"""Bulk tests for the ``items`` module with Faker-generated data.

Black-box, from ``contracts/items.py`` only.  Realistic volumes - whole game
sessions of a table full of pieces - in every form the module accepts:
outfits read from JSON text, from plain dicts and built directly; changes as
dicts and read-only mappings, words as enum members and as text; pictures as
file names, paths, encoded bytes and pixel arrays.
"""

from __future__ import annotations

import collections
import json
import random
import re
import types
from pathlib import Path

import numpy as np
import pytest
from faker import Faker

from contracts.common import is_safe_name
from contracts.items import (
    ITEM_FIELDS,
    MAX_ITEM_ID_CHARS,
    MAX_ITEMS,
    Item,
    ItemExistsError,
    ItemNotFoundError,
    ItemsInputError,
    Outfit,
    Placement,
    TooManyItemsError,
)
from contracts.recipe import Thickness
from sketch2piece.items import add_item, dress, item_layers, modify_item, remove_item

SEED = 20261231
LOCALES = ["en_US", "de_DE", "fr_FR", "ja_JP", "ru_RU"]


@pytest.fixture(scope="module")
def fake() -> Faker:
    generator = Faker(LOCALES)
    Faker.seed(SEED)
    return generator


def item_name(fake: Faker, index: int, taken: set[str]) -> str:
    """An item id as a game would make one from what the player typed: the
    words, with everything that is not a letter, digit, '-' or '_' replaced."""
    words = fake[LOCALES[index % len(LOCALES)]].words(2)
    name = re.sub(r"[^A-Za-z0-9_-]", "_", "-".join(words))[: MAX_ITEM_ID_CHARS - 6]
    if not name or not name[0].isalnum() or not is_safe_name(name):
        name = "item" + name.lstrip("_-")
    name = f"{name}{index}"[:MAX_ITEM_ID_CHARS]
    while name in taken or not is_safe_name(name):
        name = f"x{name}"[:MAX_ITEM_ID_CHARS - 1] + "z"
    taken.add(name)
    return name


def changes_for(rng: random.Random, as_text: bool) -> dict:
    fields = rng.sample(ITEM_FIELDS, rng.randint(1, len(ITEM_FIELDS)))
    values = {
        "placement": rng.choice(list(Placement)),
        "x": round(rng.uniform(-1.0, 2.0), 3),
        "y": round(rng.uniform(-1.0, 2.0), 3),
        "scale": round(rng.uniform(0.05, 4.0), 3),
        "rotate_deg": round(rng.uniform(-360.0, 360.0), 1),
        "flip": rng.random() < 0.5,
        "thickness": rng.choice([None, *Thickness]),
        "hidden": rng.random() < 0.3,
    }
    chosen = {field: values[field] for field in fields}
    if as_text:
        for field in ("placement", "thickness"):
            if chosen.get(field) is not None:
                chosen[field] = chosen[field].value
    return chosen


def stored(changes: dict) -> dict:
    out = dict(changes)
    if "placement" in out:
        out["placement"] = Placement(out["placement"])
    if out.get("thickness") is not None:
        out["thickness"] = Thickness(out["thickness"])
    return out


def test_bulk_a_long_evening_of_play_at_a_full_table(kit, fake):
    """60 pieces, 40 changes each: things are picked up, moved, hidden, shown
    and lost again.  Every outfit is compared with a plain list kept on the
    side, and travels through its file form now and then."""
    rng = random.Random(SEED)
    wrappers = [dict, types.MappingProxyType, collections.OrderedDict]
    counts = collections.Counter()
    for piece in range(60):
        outfit = Outfit()
        worn: list[Item] = []
        taken: set[str] = set()
        for turn in range(40):
            action = rng.choice(["add", "add", "add", "modify", "modify", "remove", "again", "ghost"])
            if action == "add":
                item = kit.random_item(rng, item_name(fake, piece * 100 + turn, taken), as_text=turn % 2 == 0)
                if len(worn) >= MAX_ITEMS:
                    with pytest.raises(TooManyItemsError):
                        add_item(outfit, item)
                    counts["full"] += 1
                    continue
                outfit = add_item(outfit, item)
                worn.append(item)
            elif action == "modify" and worn:
                position = rng.randrange(len(worn))
                changes = changes_for(rng, as_text=turn % 2 == 1)
                outfit = modify_item(outfit, worn[position].id, wrappers[turn % 3](changes))
                worn[position] = worn[position].model_copy(update=stored(changes))
            elif action == "remove" and worn:
                outfit = remove_item(outfit, worn.pop(rng.randrange(len(worn))).id)
            elif action == "again" and worn:
                with pytest.raises(ItemExistsError):
                    add_item(outfit, Item(id=rng.choice(worn).id))
                counts["twice"] += 1
                continue
            elif action == "ghost":
                with pytest.raises(ItemNotFoundError):
                    remove_item(outfit, "never-worn")
                with pytest.raises(ItemNotFoundError):
                    modify_item(outfit, "never-worn", {"hidden": True})
                counts["ghost"] += 1
                continue
            else:
                continue
            counts[action] += 1
            assert outfit.items == tuple(worn), f"piece {piece}, turn {turn}"
            assert outfit.revision == sum(counts[k] for k in ("add", "modify", "remove")) - counts["before this piece"]
            if turn % 10 == 0:
                # in every form an outfit is kept in: JSON text, bytes, a plain dict
                text = outfit.model_dump_json(indent=2)
                assert Outfit.model_validate_json(text) == outfit
                assert Outfit.model_validate_json(text.encode("utf-8")) == outfit
                assert Outfit.model_validate(json.loads(text)) == outfit
                outfit = Outfit.model_validate_json(text)
        counts["before this piece"] = sum(counts[k] for k in ("add", "modify", "remove"))
    # the seeded evening really went through every kind of change
    for kind in ("add", "modify", "remove", "full", "twice", "ghost"):
        assert counts[kind] >= 20, counts


def test_bulk_layers_for_many_outfits_and_every_kind_of_picture(kit, fake, tmp_path):
    rng = random.Random(SEED + 1)
    total = 0
    for index in range(300):
        taken: set[str] = set()
        outfit = Outfit(items=tuple(
            kit.random_item(rng, item_name(fake, index * 20 + k, taken)) for k in range(rng.randint(0, MAX_ITEMS))
        ))
        pictures = {}
        for position, item in enumerate(outfit.items):
            name = fake[LOCALES[(index + position) % len(LOCALES)]].file_name(extension="png")
            kind = (index + position) % 4
            if kind == 0:
                pictures[item.id] = str(tmp_path / name)                    # a file name as text
            elif kind == 1:
                pictures[item.id] = Path(tmp_path) / name                   # a path
            elif kind == 2:
                pictures[item.id] = fake.binary(length=24)                  # the bytes of a picture file
            else:
                pictures[item.id] = rng_array(rng)                          # pixels
        layers = item_layers(outfit, pictures if index % 2 else types.MappingProxyType(pictures))
        assert len(layers) == len(outfit.shown), f"outfit {index}"
        for layer, item in zip(layers, outfit.shown):
            picture = pictures[item.id]
            if isinstance(picture, np.ndarray):
                assert layer.source is picture or np.array_equal(layer.source, picture)
            else:
                assert layer.source == picture and type(layer.source) is type(picture)
            assert (layer.under, layer.erase) == (item.placement is Placement.BEHIND, item.placement is Placement.ERASE)
            assert (layer.x, layer.y, layer.scale, layer.rotate_deg, layer.flip) == (
                item.x, item.y, item.scale, item.rotate_deg, item.flip)
        total += len(layers)
        if outfit.shown:
            gone = rng.choice(outfit.shown).id
            with pytest.raises(ItemsInputError) as caught:
                item_layers(outfit, {k: v for k, v in pictures.items() if k != gone})
            assert gone in str(caught.value)
    assert total >= 1000


def rng_array(rng: random.Random) -> np.ndarray:
    shape = rng.choice([(6, 5, 3), (4, 7, 4), (5, 5)])
    return np.full(shape, rng.randrange(256), dtype=np.uint8)


def test_bulk_dressing_five_hundred_pieces(kit):
    """Five hundred pieces with outfits and hand-made stacked drawings, each
    checked against rules W5 - W8, recipes read from their file form."""
    from contracts.recipe import Recipe

    outcomes = collections.Counter()
    for seed in range(SEED, SEED + 500):
        recipe, outfit, analysis = kit.random_case(seed)
        if seed % 3 == 0:
            recipe = Recipe.model_validate_json(recipe.model_dump_json(indent=2))
            outfit = Outfit.model_validate_json(outfit.model_dump_json(indent=2))
        elif seed % 3 == 1:
            recipe = Recipe.model_validate(json.loads(recipe.model_dump_json()))
            outfit = Outfit.model_validate(json.loads(outfit.model_dump_json()))
        result = dress(recipe, outfit, analysis)
        kit.check_dress(result, recipe, outfit, analysis)
        carried, added, least = kit.expected_parts(recipe, outfit, analysis)
        outcomes["item parts"] += len(added)
        outcomes["warnings due"] += least
        outcomes["resized"] += int(result.recipe.tuning.height_mm != recipe.tuning.height_mm)
        outcomes["parts lost"] += len(recipe.parts) - len(carried)
        outcomes["dressed"] += 1
        # and what comes out can be saved and read back as a recipe file
        assert Recipe.model_validate_json(result.recipe.model_dump_json(indent=2)) == result.recipe
    assert outcomes["dressed"] == 500
    for kind in ("item parts", "warnings due", "resized", "parts lost"):
        assert outcomes[kind] >= 50, outcomes


def test_bulk_wrong_outfit_files_are_refused(fake):
    """Outfit files damaged the way hand-edited files get damaged."""
    rng = random.Random(SEED + 3)
    good = Outfit(revision=3, items=(Item(id="sword", placement="beside"), Item(id="cape", placement="behind")))
    for index in range(200):
        data = json.loads(good.model_dump_json())
        kind = index % 8
        if kind == 0:
            data["items"][rng.randrange(2)][fake.word() + "_extra"] = fake.word()
        elif kind == 1:
            data["items"][1]["id"] = "sword"
        elif kind == 2:
            data["items"][rng.randrange(2)]["placement"] = fake.word() + "ish"
        elif kind == 3:
            data["items"][rng.randrange(2)]["id"] = fake.sentence()
        elif kind == 4:
            data["items"][rng.randrange(2)][rng.choice(["x", "y"])] = rng.choice([2.5, -1.5, "far", None])
        elif kind == 5:
            data["items"] = [dict(data["items"][0], id=f"item{k}") for k in range(MAX_ITEMS + 1 + index % 3)]
        elif kind == 6:
            data["version"] = rng.choice([0, 2, "one", None])
        else:
            data[fake.word() + "_note"] = fake.sentence()
        with pytest.raises(ValueError):
            Outfit.model_validate_json(json.dumps(data))
        with pytest.raises(ValueError):
            Outfit.model_validate(data)
