"""Bulk fake-data tests for the ``shape`` module (black box, Faker, seeded).

A few dozen made-up but realistic drawings - a body, a head, limbs or wings,
eyes, sometimes a belt, an outline and a ground shadow - are pushed through
``build`` with assorted recipes, in every form the contracts say the inputs
may arrive in:

* the label map as a numpy array (several number types), nested lists or
  tuples, always through ``SketchAnalysis.from_labels``
* the player's own picture (revision 3) as a numpy array, nested lists or
  nested tuples, at 1, 2 or 4 picture pixels per working pixel - or no
  picture at all.  The picture never repeats the region colours: every area
  is drawn in a shade of its own, with a few pen strokes that are no regions
* with and without an item stacked on the piece (a sword in the hand, a hat
  on the head): regions of drawing 1, with ``layer_boxes``
* the recipe as a Recipe object, as JSON text (``Recipe.model_validate_json``,
  the ``recipe.json`` file format), as a plain dict (``Recipe.model_validate``)
  and as None

Every drawing has a body and a head that are never skipped, so every one of
them must build: ShapeEmptyError is only for "every region is skipped".
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from faker import Faker

from contracts.recipe import DEFAULT_BASE_COLOR, Build, Recipe
from contracts.shape import ShapeEmptyError
from contracts.sketch import RegionKind, SketchAnalysis

SEED = 20261231
N_DRAWINGS = 36
N_TINY = 45
PAPER = (255, 255, 255)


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


def fake_item(index: int, drawing):
    """The character of ``fake_drawing`` after picking up an item: a sword
    held out to the right (the raster grows to the right) or a hat on its
    head (the raster grows at the top).  The item is a region of drawing 1,
    painted over the character.  Returns (labels, colours, kinds, roles,
    layers, layer_boxes); ``layer_boxes`` holds the box of the character as it
    was drawn and the box of the item."""
    labels, colours, kinds, roles = drawing
    fake = _faker(2000 + index)
    rnd = fake.random
    h, w = labels.shape
    rows, cols = np.nonzero(labels)
    base_box = (int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max()))
    if rnd.random() < 0.65:
        extra = rnd.randint(6, 14)
        lab = np.zeros((h, w + extra), dtype=np.int64)
        lab[:, :w] = labels
        body_rows, body_cols = np.nonzero(labels == roles["body"][0])
        row = int(np.median(body_rows)) + rnd.randint(-2, 2)
        item = np.zeros(lab.shape, dtype=bool)
        item[row : row + rnd.randint(2, 4), int(np.median(body_cols)) : w + extra - 1] = True
    else:
        extra = rnd.randint(4, 8)
        lab = np.zeros((h + extra, w), dtype=np.int64)
        lab[extra:, :] = labels
        base_box = (base_box[0], base_box[1] + extra, base_box[2], base_box[3] + extra)
        head_rows, head_cols = np.nonzero(lab == roles["head"][0])
        top, middle, half = int(head_rows.min()), int(np.median(head_cols)), rnd.randint(3, 5)
        item = np.zeros(lab.shape, dtype=bool)
        item[max(1, top - extra + 1) : top + 1, max(1, middle - half) : min(w - 1, middle + half + 1)] = True  # the crown
        item[top : top + 2, max(1, middle - half - 2) : min(w - 1, middle + half + 3)] = True  # the brim
    item_rows, item_cols = np.nonzero(item)
    item_box = (int(item_cols.min()), int(item_rows.min()), int(item_cols.max()), int(item_rows.max()))
    lab[item] = len(colours) + 1
    taken = set(colours)
    old_colours = list(colours) + [_colour(fake, taken)]
    old_kinds = list(kinds) + [RegionKind.FILL]
    role_of = {rid: role for role, ids in roles.items() for rid in ids}
    role_of[len(old_colours)] = "item"
    out = np.zeros(lab.shape, dtype=np.uint8)
    new_colours, new_kinds, new_roles, layers = [], [], {}, []
    for old in range(1, len(old_colours) + 1):
        if not (lab == old).any():
            continue  # completely covered by the item
        new_colours.append(old_colours[old - 1])
        new_kinds.append(old_kinds[old - 1])
        out[lab == old] = len(new_colours)
        new_roles.setdefault(role_of[old], []).append(len(new_colours))
        layers.append(1 if role_of[old] == "item" else 0)
    return out, new_colours, new_kinds, new_roles, layers, (base_box, item_box)


def fake_picture(index: int, labels: np.ndarray, colours, bands: bool = False) -> np.ndarray:
    """The player's own picture for a drawing, uint8 (h * s, w * s, 3) with
    s = 1, 2 or 4: white paper, every region in a shade that is NOT its region
    colour, and one or two pen strokes across the figure that are no regions
    at all (finer than a working pixel when s > 1).  With ``bands`` the whole
    figure wears three broad bands of colour instead, whatever its regions."""
    fake = _faker(3000 + index)
    rnd = fake.random
    scale = (1, 2, 4)[(index // 2) % 3]
    labels = np.asarray(labels)
    h, w = labels.shape
    if bands:
        rows = np.nonzero((labels > 0).any(axis=1))[0]
        cuts = np.linspace(rows.min(), rows.max() + 1, 4)[1:3]
        table = np.array([PAPER] + [_colour(fake, set(colours) | {PAPER}) for _ in range(3)], dtype=np.uint8)
        index_map = np.where(labels > 0, 1 + (np.arange(h)[:, None] >= cuts[0]) + (np.arange(h)[:, None] >= cuts[1]), 0)
        small = table[index_map]
    else:
        table = [PAPER]
        for colour in colours:
            table.append(tuple(min(255, max(0, c + rnd.choice([-45, -30, 30, 45]))) for c in colour))
        small = np.array(table, dtype=np.uint8)[labels]
    picture = np.repeat(np.repeat(small, scale, axis=0), scale, axis=1)
    figure = np.repeat(np.repeat(labels > 0, scale, axis=0), scale, axis=1)
    if not bands:
        for _ in range(rnd.randint(0, 2)):
            pen = np.array([rnd.randint(0, 255) for _ in range(3)], dtype=np.uint8)
            if rnd.random() < 0.5:
                row = rnd.randint(0, h * scale - 2)
                stroke = np.zeros_like(figure)
                stroke[row : row + max(1, scale // 2)] = True
            else:
                col = rnd.randint(0, w * scale - 2)
                stroke = np.zeros_like(figure)
                stroke[:, col : col + max(1, scale // 2)] = True
            picture[stroke & figure] = pen
    return picture


def picture_in_format(picture: np.ndarray, which: int):
    """The same picture in the forms ``from_labels`` accepts."""
    if which == 0:
        return picture
    if which == 1:
        return picture.tolist()
    return tuple(tuple(tuple(int(c) for c in pixel) for pixel in row) for row in picture.tolist())


def fake_case(index: int):
    """Drawing number ``index`` as it reaches the builder: (labels, colours,
    kinds, roles, more) where ``more`` holds ``picture``, ``layers`` and
    ``layer_boxes`` for ``from_labels``.  Every third character holds an
    item; three in four come with the player's picture."""
    labels, colours, kinds, roles = fake_drawing(index)
    layers, boxes = None, ()
    if index % 3 == 1:
        labels, colours, kinds, roles, layers, boxes = fake_item(index, (labels, colours, kinds, roles))
    picture = None if index % 4 == 3 else fake_picture(index, labels, colours)
    return labels, colours, kinds, roles, dict(picture=picture, layers=layers, layer_boxes=boxes)


def fake_analysis(index: int, label_form: int = 0, picture_form: int = 0):
    """(analysis, roles) for drawing ``index``."""
    labels, colours, kinds, roles, more = fake_case(index)
    if more["picture"] is not None:
        more["picture"] = picture_in_format(more["picture"], picture_form)
    return SketchAnalysis.from_labels(labels_in_format(labels, label_form), colours, kinds, **more), roles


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
    if "item" in roles and rnd.random() < 0.7:  # the sword or the hat as a flat part in front - or left at home
        parts.append({
            "name": fake.word()[:40],
            "regions": roles["item"],
            "build": rnd.choice(["slab", "slab", "inflate", "paint", "skip"]),
            "thickness": "flat",
            "layer": "front",
        })
    if rnd.random() < 0.25:  # a model's slip: ids the drawing does not have, or a region listed twice
        parts.append({"name": fake.word()[:40], "regions": [n_regions + 1, roles["head"][0]], "build": "paint"})
    if parts:
        recipe["parts"] = parts
    # a small texture keeps the run quick; the grid is the finest, the contract's default or a coarse one
    tuning: dict = {"texture_size": 256, "mesh_step": rnd.choice([1, 2, 2, 4])}
    if rnd.random() < 0.2:
        tuning["flat_colors"] = True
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


def fake_recipe(an: SketchAnalysis, index: int, roles: dict, route: int) -> tuple[dict, Recipe]:
    """The made-up recipe for drawing ``index`` as (dict, Recipe)."""
    as_dict = fake_recipe_dict(index, roles, len(an.regions))
    return as_dict, recipe_by_route(route, as_dict)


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
    for index in (4, 7, 10):  # with an item and a picture
        one, two = fake_case(index), fake_case(index)
        assert np.array_equal(one[0], two[0]) and one[1:4] == two[1:4]
        assert one[4]["layers"] == two[4]["layers"] and one[4]["layer_boxes"] == two[4]["layer_boxes"]
        assert (one[4]["picture"] is None) == (two[4]["picture"] is None)
        if one[4]["picture"] is not None:
            assert np.array_equal(one[4]["picture"], two[4]["picture"])


def test_bulk_generated_drawings_are_valid_analyses_with_a_body_and_a_head():
    scales, with_items, with_pictures = set(), 0, 0
    for index in range(N_DRAWINGS):
        an, roles = fake_analysis(index)
        assert "body" in roles and "head" in roles
        assert an.region(roles["body"][0]).area_px >= 60
        assert len(an.regions) >= 3
        if an.picture is not None:
            with_pictures += 1
            scales.add(an.picture_scale)
            lab = np.asarray(an.labels)
            shown = an.picture[:: an.picture_scale, :: an.picture_scale]
            flattened = np.array([PAPER] + [tuple(r.color) for r in an.regions], dtype=np.uint8)[lab]
            differs = (shown != flattened).any(axis=2)[lab > 0].mean()
            assert differs >= 0.9, "the made-up picture must not simply repeat the region colours"
        if an.layer_boxes:
            with_items += 1
            assert "item" in roles and an.region(roles["item"][0]).layer == 1
            assert an.base_box == an.layer_boxes[0] != an.silhouette_bbox, "the item reaches outside the piece's own box"
            assert all(r.layer == 0 for r in an.regions if r.id not in roles["item"])
    assert scales == {1, 2, 4} and with_items == N_DRAWINGS // 3 and with_pictures == N_DRAWINGS - N_DRAWINGS // 4


# --------------------------------------------------------------------------
# The bulk run
# --------------------------------------------------------------------------
@pytest.mark.parametrize("index", range(N_DRAWINGS))
def test_bulk_realistic_drawings_build_and_keep_every_guarantee(build, kit, index):
    an, roles = fake_analysis(index, label_form=index % 5, picture_form=(index // 3) % 3)
    _, recipe = fake_recipe(an, index, roles, index % 3)
    try:
        result = build(an, recipe)
    except ShapeEmptyError as error:
        pytest.fail(f"drawing {index}: ShapeEmptyError although the body and the head are never skipped: {error}")
    kit.check_all(result, an, recipe)  # G1-G4, G8, G9, G11, G13, G14 (flat colours or the picture), G15, G17
    body_colour = tuple(an.region(roles["body"][0]).color)
    used = kit.colour_set(result.mesh)
    assert body_colour in used, "the body's colour must be on the model"
    gone = kit.skipped_ids(an, recipe)
    kept_colours = {tuple(r.color) for r in an.regions if r.id not in gone}
    for rid in gone:  # G10: a skipped region gives no colour (every role has its own colour)
        colour = tuple(an.region(rid).color)
        if colour not in kept_colours and colour != kit.stand_colour(recipe):
            assert colour not in used, f"G10: region {rid} is skipped but its colour {colour} is on the model"


@pytest.mark.parametrize("index", range(1, N_DRAWINGS, 3))
def test_bulk_a_character_holding_an_item_keeps_its_place_and_its_stand(build, kit, index):
    """Every third character holds a sword or wears a hat.  With a stand, the
    stand is sized from the character's own box (G8), not from the box of the
    character with its item; and the item is on the model unless the recipe
    leaves it out."""
    an, roles = fake_analysis(index)
    assert an.layer_boxes and an.base_box != an.silhouette_bbox
    as_dict = fake_recipe_dict(index, roles, len(an.regions))
    as_dict["base"] = "disc" if index % 2 else "square"
    as_dict["tuning"].pop("base_scale", None)
    recipe = Recipe.model_validate(as_dict)
    result = build(an, recipe)
    kit.check_all(result, an, recipe)
    item = roles["item"][0]
    owner = kit.region_owners(an, recipe).get(item)
    if owner is None or owner.build is not Build.SKIP:
        assert tuple(an.region(item).color) in kit.colour_set(result.mesh), "the item was drawn and not skipped: its colour must be on the model"
    grid, pixel = result.stats.voxel_mm, result.stats.pixel_mm
    own = 0.5 * 0.85 * (an.base_box[2] - an.base_box[0] + 1) * pixel
    r = max(own, 0.18 * recipe.tuning.height_mm)
    assert kit.stand_half_width(result, an, recipe) == pytest.approx(r)
    low = result.mesh.vertices[:, 1] < kit.stand_height(recipe) - 2.0 * grid
    if low.any():
        reach = float(np.abs(result.mesh.vertices[low, 0]).max())
        assert reach <= (r + grid) * 1.0001, f"G8: the stand reaches |X| = {reach:.2f} mm, R from the character's own box is {r:.2f}"


@pytest.mark.parametrize("index", range(2, N_DRAWINGS, 5))
def test_bulk_the_front_shows_the_player_s_picture_not_the_flattened_colours(build, kit, index):
    """G14 (b) on made-up characters twice the usual size, wearing three
    broad bands of colour that have nothing to do with their regions: most
    triangle corners that face the viewer well inside a band show that band."""
    labels, colours, kinds, roles = fake_drawing(index)
    labels = np.kron(labels, np.ones((2, 2), dtype=labels.dtype))
    picture = fake_picture(index, labels, colours, bands=True)
    an = SketchAnalysis.from_labels(labels, colours, kinds, picture=picture_in_format(picture, index % 3))
    as_dict = fake_recipe_dict(index, roles, len(colours))
    as_dict["tuning"].update({"mesh_step": 2, "texture_size": 512, "flat_colors": False, "paint_outlines": True})
    as_dict["back"] = "mirror" if index % 2 else "plain"
    recipe = Recipe.model_validate(as_dict)
    assert kit.texture_case(an, recipe) == "picture"
    result = build(an, recipe)
    sure, at_most, wrong = kit.picture_score(result, an, recipe)
    assert sure >= 20, f"only {sure} front-facing corners lie well inside a band - the middle of the body faces the viewer"
    assert wrong <= 0.10 * at_most, f"G14 (b): {wrong} of about {at_most} front-facing corners do not show the picture's colour"
    bands = {tuple(int(c) for c in colour) for colour in np.unique(picture.reshape(-1, 3), axis=0)} - {PAPER}
    assert not (kit.colour_set(result.mesh) & (bands - {tuple(c) for c in colours})), "G14: picture colours never become vertex colours"
    kit.check_all(result, an, recipe)


@pytest.mark.parametrize("index", range(0, N_DRAWINGS, 6))
def test_bulk_recipe_from_object_dict_and_json_text_give_the_same_piece(build, kit, index):
    an, roles = fake_analysis(index)
    as_dict, _ = fake_recipe(an, index, roles, 0)
    made = [recipe_by_route(route, as_dict) for route in range(3)]
    assert made[0] == made[1] == made[2]
    results = [build(an, recipe) for recipe in made]
    assert kit.mesh_bytes(results[0].mesh) == kit.mesh_bytes(results[1].mesh) == kit.mesh_bytes(results[2].mesh)
    assert results[0].stats == results[1].stats == results[2].stats


@pytest.mark.parametrize("index", range(3, N_DRAWINGS, 6))
def test_bulk_recipe_json_file_round_trip_rebuilds_the_same_piece(build, kit, index, tmp_path):
    """recipe.py: recipe.json is written with model_dump_json(indent=2) and
    read back with model_validate_json - "change a word, rebuild"."""
    an, roles = fake_analysis(index + 1)  # a character with an item and a picture
    _, recipe = fake_recipe(an, index, roles, 0)
    path = tmp_path / "recipe.json"
    path.write_text(recipe.model_dump_json(indent=2), encoding="utf-8")
    reread = Recipe.model_validate_json(path.read_text(encoding="utf-8"))
    assert reread == recipe
    assert kit.mesh_bytes(build(an, recipe).mesh) == kit.mesh_bytes(build(an, reread).mesh)


@pytest.mark.parametrize("index", [1, 10, 22, 28])  # characters with an item and a picture
def test_bulk_label_map_and_picture_in_every_accepted_form_give_the_same_piece(build, kit, index):
    labels, colours, kinds, _, more = fake_case(index)
    assert more["picture"] is not None and more["layer_boxes"]
    meshes = []
    for which in range(5):
        given = dict(more, picture=picture_in_format(more["picture"], which % 3))
        an = SketchAnalysis.from_labels(labels_in_format(labels, which), colours, kinds, **given)
        meshes.append(kit.mesh_bytes(build(an, kit.small_recipe()).mesh))
    assert all(m == meshes[0] for m in meshes[1:])


@pytest.mark.parametrize("index", [0, 9, 18, 30])  # characters with a picture
def test_bulk_flat_colors_makes_the_picture_irrelevant(build, kit, index):
    """G14 (a): "flat_colors True with a picture gives the same arrays as the
    same analysis without one"."""
    labels, colours, kinds, roles, more = fake_case(index)
    assert more["picture"] is not None
    with_it = SketchAnalysis.from_labels(labels, colours, kinds, **more)
    without = SketchAnalysis.from_labels(labels, colours, kinds, **dict(more, picture=None))
    as_dict = fake_recipe_dict(index, roles, len(colours))
    as_dict["tuning"]["flat_colors"] = True
    recipe = Recipe.model_validate(as_dict)
    assert kit.mesh_bytes(build(with_it, recipe).mesh) == kit.mesh_bytes(build(without, recipe).mesh)


def test_bulk_many_tiny_drawings_with_default_and_made_up_recipes(build, kit):
    """Volume: N_TINY very small drawings (12 to 16 pixels): a filled circle
    of radius 3 to 5, or - one in three - just a pen line or a dot.  Each of
    them must build (G17), at any mesh step."""
    fake = _faker(5000)
    rnd = fake.random
    built = 0
    for index in range(N_TINY):
        h, w = rnd.randint(12, 16), rnd.randint(12, 16)
        r = rnd.randint(3, 5)
        cx, cy = rnd.randint(r, w - 1 - r), rnd.randint(r, h - 1 - r)
        yy, xx = np.mgrid[0:h, 0:w]
        lab = np.zeros((h, w), dtype=np.uint8)
        colours, kinds = [_colour(fake, set())], [RegionKind.FILL]
        if index % 3 == 2:  # a line or a dot, one pixel thick
            if rnd.random() < 0.5:
                lab[cy, cx - r : cx + rnd.randint(-r + 1, r)] = 1
            else:
                lab[cy - r : cy + rnd.randint(-r + 1, r), cx] = 1
        else:
            lab[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r + r] = 1
            if rnd.random() < 0.5:  # a dot of another colour inside
                lab[cy, cx] = 2
                colours.append(_colour(fake, {colours[0]}))
                kinds.append(RegionKind.DETAIL)
        picture = None
        if index % 2:
            picture = np.repeat(np.repeat(np.array([PAPER, (30, 90, 160), (240, 200, 20)], dtype=np.uint8)[lab], 2, axis=0), 2, axis=1)
        an = SketchAnalysis.from_labels(lab, colours, kinds, picture=picture)
        as_dict = {
            "subject": fake.word(),
            "style": rnd.choice(["figure", "pawn", "token"]),
            "thickness": rnd.choice(["flat", "thin", "normal", "round"]),
            "base": rnd.choice(["disc", "square", "none"]),
            "back": rnd.choice(["plain", "mirror"]),
            "tuning": {"mesh_step": rnd.choice([1, 1, 2, 4]), "texture_size": 256},
        }
        recipe = kit.small_recipe() if index % 4 == 3 else recipe_by_route(index % 3, as_dict)
        try:
            result = build(an, recipe)
        except ShapeEmptyError:
            pytest.fail(f"tiny drawing {index} raised ShapeEmptyError although nothing is skipped (G17)")
        kit.check_all(result, an, recipe)
        built += 1
    assert built == N_TINY
