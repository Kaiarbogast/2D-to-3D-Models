"""Bulk fake-data tests for the ``shape`` module (black box, Faker, seeded).

A few dozen made-up but realistic drawings - a body, a head, limbs or wings,
eyes, sometimes a belt, an outline and a ground shadow - are pushed through
``build`` with assorted recipes, in every form the contracts say the inputs
may arrive in:

* the label map as a numpy array (several number types), nested lists or
  tuples, always through ``SketchAnalysis.from_labels``
* the recipe as a Recipe object, as JSON text (``Recipe.model_validate_json``,
  the ``recipe.json`` file format), as a plain dict (``Recipe.model_validate``)
  and as None

Every drawing has a round body of radius 6 pixels or more that is never
skipped, so by G12 every one of them must build.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from faker import Faker

from contracts.recipe import DEFAULT_BASE_COLOR, Recipe
from contracts.shape import ShapeEmptyError
from contracts.sketch import RegionKind, SketchAnalysis

SEED = 20261231
N_DRAWINGS = 36
N_TINY = 45


_FAKER: list = []


def _faker(index: int) -> Faker:
    """The one Faker of this file, re-seeded for ``index``: the same index
    always gives the same made-up data, in any test order."""
    if not _FAKER:
        _FAKER.append(Faker("en_US"))
    _FAKER[0].seed_instance(SEED + index)
    return _FAKER[0]


def _colour(fake: Faker, taken: set, dark: bool = False) -> tuple[int, int, int]:
    while True:
        text = fake.hex_color()
        rgb = tuple(int(text[i : i + 2], 16) for i in (1, 3, 5))
        if dark:
            rgb = tuple(c // 6 for c in rgb)
        if rgb not in taken and rgb != tuple(DEFAULT_BASE_COLOR):
            taken.add(rgb)
            return rgb


def _ellipse(h: int, w: int, cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    return ((xx - cx) / (rx + 0.5)) ** 2 + ((yy - cy) / (ry + 0.5)) ** 2 <= 1.0


def _grow(mask: np.ndarray) -> np.ndarray:
    """The mask made one pixel fatter in the four straight directions."""
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def fake_drawing(index: int):
    """One made-up character.  Returns (labels, colours, kinds, roles) where
    ``roles`` maps a role name ('body', 'head', 'wings', 'eyes', ...) to the
    region ids that play it."""
    fake = _faker(index)
    rnd = fake.random
    w, h = rnd.randint(28, 36), rnd.randint(32, 38)
    cx = (w - 1) / 2 + rnd.uniform(-1.5, 1.5)
    layers: list[tuple[str, RegionKind, np.ndarray, bool]] = []  # role, kind, mask, dark

    body_rx, body_ry = rnd.uniform(6.5, 8.5), rnd.uniform(6.5, 9.0)
    body_cy = h - 6 - body_ry
    head_r = rnd.uniform(4.0, 5.5)
    head_cy = body_cy - body_ry - head_r * 0.6

    if rnd.random() < 0.4:
        layers.append(("shadow", RegionKind.FILL, _ellipse(h, w, cx, h - 4, rnd.uniform(9, 12), 1.5), False))
    if rnd.random() < 0.6:
        reach, tall = rnd.uniform(4, 6), rnd.uniform(3.5, 6)
        for side in (-1, 1):
            layers.append(("wings", RegionKind.FILL, _ellipse(h, w, cx + side * (body_rx + reach * 0.6), body_cy - 2, reach, tall), False))
    if rnd.random() < 0.5:
        for side in (-1, 1):
            leg = np.zeros((h, w), dtype=bool)
            x0 = int(round(cx + side * body_rx * 0.5)) - 1
            leg[int(body_cy) : h - 3, max(1, x0) : min(w - 1, x0 + 3)] = True
            layers.append(("legs", RegionKind.FILL, leg, False))
    layers.append(("body", RegionKind.FILL, _ellipse(h, w, cx, body_cy, body_rx, body_ry), False))
    layers.append(("head", RegionKind.FILL, _ellipse(h, w, cx, head_cy, head_r, head_r), False))
    for side in (-1, 1)[: rnd.randint(1, 2)]:
        eye = np.zeros((h, w), dtype=bool)
        ex, ey = int(round(cx + side * head_r * 0.45)), int(round(head_cy - 1))
        eye[ey : ey + 2, ex : ex + 2] = True
        layers.append(("eyes", RegionKind.DETAIL, eye, False))
    if rnd.random() < 0.5:
        belt = _ellipse(h, w, cx, body_cy, body_rx, body_ry)
        row = int(body_cy + rnd.randint(-1, 2))
        belt[:row] = False
        belt[row + rnd.randint(1, 2) :] = False
        layers.append(("belt", RegionKind.OUTLINE, belt, True))

    lab = np.zeros((h, w), dtype=np.int64)
    for number, (_, _, mask, _) in enumerate(layers, start=1):
        lab[mask] = number
    if rnd.random() < 0.4:  # a thin dark line round the whole figure
        figure = lab > 0
        ring = _grow(figure) & ~figure
        layers.append(("outline", RegionKind.OUTLINE, ring, True))
        lab[ring] = len(layers)
    lab[[0, -1], :] = 0  # a sketch analysis always leaves a background margin
    lab[:, [0, -1]] = 0

    taken: set = set()
    colours, kinds, roles = [], [], {}
    out = np.zeros((h, w), dtype=np.uint8)
    role_colour: dict[str, tuple[int, int, int]] = {}
    new_id = 0
    for number, (role, kind, _, dark) in enumerate(layers, start=1):
        if not (lab == number).any():
            continue  # completely painted over
        new_id += 1
        out[lab == number] = new_id
        if role not in role_colour:
            role_colour[role] = _colour(fake, taken, dark)
        colours.append(role_colour[role])
        kinds.append(kind)
        roles.setdefault(role, []).append(new_id)
    return out, colours, kinds, roles


def fake_recipe_dict(index: int, roles: dict, n_regions: int) -> dict:
    """A made-up recipe as it would sit in recipe.json (plain JSON types).
    The body and the head are never skipped."""
    fake = _faker(1000 + index)
    rnd = fake.random
    recipe: dict = {
        "subject": fake.sentence(nb_words=3)[:80],
        "style": rnd.choice(["figure", "figure", "pawn", "token"]),
        "thickness": rnd.choice(["flat", "thin", "normal", "round"]),
        "base": rnd.choice(["disc", "disc", "square", "none"]),
        "back": rnd.choice(["plain", "mirror"]),
    }
    if rnd.random() < 0.3:
        recipe["base_color"] = [rnd.randint(0, 255) for _ in range(3)]
    parts = []
    if "wings" in roles and rnd.random() < 0.8:
        parts.append({
            "name": fake.word()[:40],
            "regions": roles["wings"],
            "build": rnd.choice(["slab", "inflate", "lathe", "paint"]),
            "layer": rnd.choice(["back", "middle", "front"]),
            "thickness_scale": round(rnd.uniform(0.4, 2.0), 2),
        })
    if "shadow" in roles and rnd.random() < 0.8:
        parts.append({"name": "shadow", "regions": roles["shadow"], "build": "skip"})
    if "legs" in roles and rnd.random() < 0.5:
        parts.append({
            "name": " ".join(fake.words(nb=2))[:40],
            "regions": roles["legs"],
            "build": rnd.choice(["inflate", "slab", "skip"]),
            "thickness": rnd.choice(["flat", "thin", "normal", "round"]),
            "layer": rnd.choice(["back", "middle", "front"]),
        })
    if "eyes" in roles and rnd.random() < 0.4:
        parts.append({"name": fake.word()[:40], "regions": roles["eyes"], "build": rnd.choice(["paint", "inflate", "skip"]), "layer": "front"})
    if rnd.random() < 0.25:  # a model's slip: ids the drawing does not have, or a region listed twice
        parts.append({"name": fake.word()[:40], "regions": [n_regions + 1, roles["head"][0]], "build": "paint"})
    if parts:
        recipe["parts"] = parts
    # a small texture keeps the run quick; the grid is the finest or the contract's default
    tuning: dict = {"texture_size": 256, "mesh_step": rnd.choice([1, 2])}
    if rnd.random() < 0.6:
        height = round(rnd.uniform(20.0, 120.0), 1)
        tuning["height_mm"] = height
        if rnd.random() < 0.5:
            tuning["base_height_mm"] = round(rnd.uniform(1.0, 0.2 * height), 2)
        if rnd.random() < 0.5:
            tuning["base_scale"] = round(rnd.uniform(0.6, 2.5), 2)
        if rnd.random() < 0.5:
            tuning["thickness_scale"] = round(rnd.uniform(0.3, 2.5), 2)
        if rnd.random() < 0.5:
            tuning["smooth"] = rnd.randint(0, 6)
        if rnd.random() < 0.3:
            tuning["paint_outlines"] = False
    recipe["tuning"] = tuning
    return recipe


def fake_recipe(kit, an: SketchAnalysis, index: int, roles: dict, route: int) -> tuple[dict, Recipe]:
    """The made-up recipe for drawing ``index`` as (dict, Recipe).  G12 only
    promises a model when the non-skipped regions contain a filled circle of
    radius 3 STEPS, so where a skipped eye or belt leaves no circle of 6
    pixels the recipe falls back to the finest grid (3 pixels are enough)."""
    as_dict = fake_recipe_dict(index, roles, len(an.regions))
    recipe = recipe_by_route(route, as_dict)
    if not kit.contains_filled_circle(an, recipe, 3 * recipe.tuning.mesh_step):
        as_dict["tuning"]["mesh_step"] = 1
        recipe = recipe_by_route(route, as_dict)
    assert kit.contains_filled_circle(an, recipe, 3 * recipe.tuning.mesh_step), "the generator must draw a round body"
    return as_dict, recipe


def recipe_by_route(route: int, as_dict: dict) -> Recipe | None:
    """The three ways the recipe contract says a recipe can be made."""
    if route == 0:
        return Recipe.model_validate(as_dict)
    if route == 1:
        return Recipe.model_validate_json(json.dumps(as_dict))
    return Recipe(**as_dict)


def labels_in_format(labels: np.ndarray, which: int):
    """The same label map in the forms ``from_labels`` accepts."""
    if which == 0:
        return labels.astype(np.uint8)
    if which == 1:
        return labels.astype(np.int64)
    if which == 2:
        return labels.tolist()
    if which == 3:
        return tuple(tuple(int(v) for v in row) for row in labels)
    return labels.astype(np.float64)


# --------------------------------------------------------------------------
# The generator itself is repeatable
# --------------------------------------------------------------------------
def test_bulk_generator_is_seeded_and_repeatable():
    first, second = fake_drawing(7), fake_drawing(7)
    assert np.array_equal(first[0], second[0]) and first[1:] == second[1:]
    assert fake_recipe_dict(7, first[3], len(first[1])) == fake_recipe_dict(7, second[3], len(second[1]))
    assert len({fake_drawing(i)[0].tobytes() for i in range(8)}) == 8, "different indexes give different drawings"


def test_bulk_generated_drawings_are_valid_analyses_with_a_round_body():
    for index in range(N_DRAWINGS):
        labels, colours, kinds, roles = fake_drawing(index)
        an = SketchAnalysis.from_labels(labels, colours, kinds)
        assert "body" in roles and "head" in roles
        assert an.region(roles["body"][0]).area_px >= 60
        assert len(an.regions) == len(colours) >= 3


# --------------------------------------------------------------------------
# The bulk run
# --------------------------------------------------------------------------
@pytest.mark.parametrize("index", range(N_DRAWINGS))
def test_bulk_realistic_drawings_build_and_keep_every_guarantee(build, kit, index):
    labels, colours, kinds, roles = fake_drawing(index)
    an = SketchAnalysis.from_labels(labels_in_format(labels, index % 5), colours, kinds)
    _, recipe = fake_recipe(kit, an, index, roles, index % 3)
    result = build(an, recipe)  # G12: the body holds a filled circle of radius >= 3 steps and is never skipped
    kit.check_all(result, an, recipe)
    body_colour = tuple(an.region(roles["body"][0]).color)
    used = kit.colour_set(result.mesh)
    assert body_colour in used, "the body's colour must be on the model"
    gone = kit.skipped_ids(an, recipe)
    kept_colours = {tuple(r.color) for r in an.regions if r.id not in gone}
    for rid in gone:  # G10: a skipped region gives no colour (every role has its own colour)
        colour = tuple(an.region(rid).color)
        if colour not in kept_colours and colour != kit.stand_colour(recipe):
            assert colour not in used, f"G10: region {rid} is skipped but its colour {colour} is on the model"


@pytest.mark.parametrize("index", range(0, N_DRAWINGS, 6))
def test_bulk_recipe_from_object_dict_and_json_text_give_the_same_piece(build, kit, index):
    labels, colours, kinds, roles = fake_drawing(index)
    an = SketchAnalysis.from_labels(labels, colours, kinds)
    as_dict, _ = fake_recipe(kit, an, index, roles, 0)  # a grid on which G12 promises a model
    made = [recipe_by_route(route, as_dict) for route in range(3)]
    assert made[0] == made[1] == made[2]
    results = [build(an, recipe) for recipe in made]
    assert kit.mesh_bytes(results[0].mesh) == kit.mesh_bytes(results[1].mesh) == kit.mesh_bytes(results[2].mesh)
    assert results[0].stats == results[1].stats == results[2].stats


@pytest.mark.parametrize("index", range(3, N_DRAWINGS, 6))
def test_bulk_recipe_json_file_round_trip_rebuilds_the_same_piece(build, kit, index, tmp_path):
    """recipe.py: recipe.json is written with model_dump_json(indent=2) and
    read back with model_validate_json - "change a word, rebuild"."""
    labels, colours, kinds, roles = fake_drawing(index)
    an = SketchAnalysis.from_labels(labels, colours, kinds)
    _, recipe = fake_recipe(kit, an, index, roles, 0)  # a grid on which G12 promises a model
    path = tmp_path / "recipe.json"
    path.write_text(recipe.model_dump_json(indent=2), encoding="utf-8")
    reread = Recipe.model_validate_json(path.read_text(encoding="utf-8"))
    assert reread == recipe
    assert kit.mesh_bytes(build(an, recipe).mesh) == kit.mesh_bytes(build(an, reread).mesh)


@pytest.mark.parametrize("index", range(1, N_DRAWINGS, 9))
def test_bulk_label_map_in_every_accepted_form_gives_the_same_piece(build, kit, index):
    labels, colours, kinds, _ = fake_drawing(index)
    meshes = []
    for which in range(5):
        an = SketchAnalysis.from_labels(labels_in_format(labels, which), colours, kinds)
        meshes.append(kit.mesh_bytes(build(an, kit.small_recipe()).mesh))
    assert all(m == meshes[0] for m in meshes[1:])


def test_bulk_many_tiny_drawings_with_default_and_made_up_recipes(build, kit):
    """Volume: N_TINY very small drawings (12 to 16 pixels).  Each has a filled
    circle of radius 3 to 5, so each must build."""
    fake = _faker(5000)
    rnd = fake.random
    built = 0
    for index in range(N_TINY):
        h, w = rnd.randint(12, 16), rnd.randint(12, 16)
        r = rnd.randint(3, 5)
        cx, cy = rnd.randint(r, w - 1 - r), rnd.randint(r, h - 1 - r)
        yy, xx = np.mgrid[0:h, 0:w]
        lab = np.zeros((h, w), dtype=np.uint8)
        lab[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r + r] = 1
        colours, kinds = [_colour(fake, set())], [RegionKind.FILL]
        if rnd.random() < 0.5:  # a dot of another colour inside
            lab[cy, cx] = 2
            colours.append(_colour(fake, {colours[0]}))
            kinds.append(RegionKind.DETAIL)
        an = SketchAnalysis.from_labels(lab, colours, kinds)
        as_dict = {
            "subject": fake.word(),
            "style": rnd.choice(["figure", "pawn", "token"]),
            "thickness": rnd.choice(["flat", "thin", "normal", "round"]),
            "base": rnd.choice(["disc", "square", "none"]),
            "back": rnd.choice(["plain", "mirror"]),
            "tuning": {"mesh_step": 1, "texture_size": 256},  # radius 3 pixels = 3 steps on the finest grid
        }
        recipe = kit.small_recipe() if index % 4 == 3 else recipe_by_route(index % 3, as_dict)
        try:
            result = build(an, recipe)
        except ShapeEmptyError:
            pytest.fail(f"tiny drawing {index} (circle of radius {r}) raised ShapeEmptyError, G12 says it must build")
        kit.check_all(result, an, recipe)
        built += 1
    assert built == N_TINY
