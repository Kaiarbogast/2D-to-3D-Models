"""Helpers for the black-box tests of the ``items`` module.

Everything here is written from ``contracts/items.py`` (and the data models
it uses from ``contracts/sketch.py`` and ``contracts/recipe.py``) only.  The
module under test is pure bookkeeping - no pictures, no files, no network -
so the helpers are small:

* ``Canvas``        paints a region map by hand, block by block, and turns it
                    into a ``SketchAnalysis`` the way ``analyze_layers`` would
                    hand one over (which drawing each block came from, the box
                    of every drawing, how the piece's own regions were
                    renumbered);
* ``check_dress``   works out, straight from the wording of rules W5 - W8,
                    what ``dress`` must return for ANY recipe / outfit /
                    analysis, and compares;
* ``random_case``   a seeded generator of such triples, shared by the
                    property tests and the bulk tests.

Test files cannot import each other (pytest runs with importlib import
mode), so everything is handed out through the session fixture ``kit``.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import pytest

from contracts.items import DressResult, Item, Outfit, Placement
from contracts.recipe import BackMode, BaseShape, Build, Layer, Part, Recipe, Style, Thickness, Tuning
from contracts.sketch import MAX_REGIONS, RegionKind, SketchAnalysis

SHAPED = (Placement.FRONT, Placement.BESIDE, Placement.BEHIND)
PART_LAYER = {Placement.FRONT: Layer.FRONT, Placement.BESIDE: Layer.MIDDLE, Placement.BEHIND: Layer.BACK}
PALETTE = [(200, 40, 40), (40, 160, 60), (40, 80, 200), (230, 200, 40), (120, 60, 160), (30, 30, 30),
           (240, 140, 30), (90, 200, 210)]


class Canvas:
    """A region map painted by hand.  Every block is one region; blocks must
    not hide an earlier block completely (region numbers may have no gaps)."""

    def __init__(self, width: int = 40, height: int = 48) -> None:
        self.labels = np.zeros((height, width), dtype=np.uint8)
        self.colors: list[tuple[int, int, int]] = []
        self.kinds: list[RegionKind] = []
        self.layers: list[int] = []

    def block(self, c0: int, r0: int, c1: int, r1: int, layer: int = 0, kind: RegionKind = RegionKind.FILL) -> int:
        """Paint columns c0..c1, rows r0..r1 (inclusive) as a new region that
        came from drawing ``layer`` (0 = the piece, k = the k-th shown item).
        Returns the region's id."""
        region_id = len(self.colors) + 1
        self.labels[r0 : r1 + 1, c0 : c1 + 1] = region_id
        self.colors.append(PALETTE[(region_id - 1) % len(PALETTE)])
        self.kinds.append(kind)
        self.layers.append(layer)
        return region_id

    def box_of(self, layer: int):
        """The box of everything drawing ``layer`` shows, or None."""
        ids = [index + 1 for index, value in enumerate(self.layers) if value == layer]
        rows, cols = np.nonzero(np.isin(self.labels, ids))
        if rows.size == 0:
            return None
        return int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())

    def analysis(self, drawings: int | None = None, layer_boxes=None, base_ids=()) -> SketchAnalysis:
        """The analysis.  ``drawings`` = how many drawings were stacked (the
        piece plus the shown items): ``layer_boxes`` then gets that many
        entries, worked out from the blocks.  None = a single drawing (no
        boxes).  ``layer_boxes`` overrides the boxes outright."""
        if layer_boxes is None:
            layer_boxes = () if drawings is None else tuple(self.box_of(layer) for layer in range(drawings))
        return SketchAnalysis.from_labels(
            self.labels.copy(), list(self.colors), list(self.kinds), layers=list(self.layers),
            layer_boxes=tuple(layer_boxes), base_ids=tuple(base_ids),
        )


def rows_of(box) -> int:
    return box[3] - box[1] + 1


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def expected_tuning(recipe: Recipe, analysis: SketchAnalysis):
    """Rule W7, word for word.  Returns (tuning, base_height_is_judged)."""
    tuning = recipe.tuning
    if not analysis.layer_boxes:
        return tuning, True
    d0, d1 = rows_of(analysis.base_box), rows_of(analysis.silhouette_bbox)
    if d1 == d0:
        return tuning, True
    h0 = tuning.height_mm
    stand = recipe.base is not BaseShape.NONE
    b = 0.0 if not stand else (tuning.base_height_mm if tuning.base_height_mm is not None else 0.08 * h0)
    height = clamp(b + (h0 - b) * d1 / d0, 5.0, 500.0)
    if stand:
        return tuning.model_copy(update={"height_mm": height, "base_height_mm": clamp(b, 0.5, min(100.0, 0.5 * height))}), True
    # No stand: the contract only speaks of the height.  A stand thickness
    # left in the recipe is expected untouched - unless it no longer fits
    # under the new height, which the contract does not cover (not judged).
    fits = tuning.base_height_mm is None or tuning.base_height_mm <= 0.5 * height
    return tuning.model_copy(update={"height_mm": height}), fits


def expected_parts(recipe: Recipe, outfit: Outfit, analysis: SketchAnalysis):
    """Rules W5 and W6, word for word.  Returns (carried, added, least_warnings):
    ``carried`` = [(base part, its new region numbers)], ``added`` = the item
    parts, ``least_warnings`` = how many warnings the rules demand at least
    (one per part that lost something, per invisible item, per part left off)."""
    least = 0
    carried = []
    if not analysis.base_ids:
        carried = [(part, tuple(part.regions)) for part in recipe.parts]
    else:
        used: set[int] = set()
        for part in recipe.parts:
            new: list[int] = []
            lost = False
            for old in part.regions:
                target = analysis.base_ids[old - 1] if old <= len(analysis.base_ids) else None
                if target is None or target in used:
                    lost = True
                elif target not in new:
                    new.append(target)
            least += int(lost)
            if new:
                used.update(new)
                carried.append((part, tuple(new)))
    added = []
    for number, item in enumerate(outfit.shown, start=1):
        regions = tuple(sorted(region.id for region in analysis.regions if region.layer == number))
        if not regions:
            least += int(item.placement is not Placement.ERASE)
            continue
        if item.placement in SHAPED:
            added.append(Part(name=item.id, regions=regions, build=Build.INFLATE,
                              thickness=item.thickness or Thickness.THIN, layer=PART_LAYER[item.placement]))
    room = max(MAX_REGIONS - len(carried), 0)
    least += max(len(added) - room, 0)
    return carried, added[:room], least


def check_dress(result, recipe: Recipe, outfit: Outfit, analysis: SketchAnalysis) -> None:
    """Everything rules W5 - W8 say about ``dress(recipe, outfit, analysis)``."""
    assert isinstance(result, DressResult), f"dress returned a {type(result).__name__}"
    got = result.recipe
    assert isinstance(got, Recipe)
    assert Recipe.model_validate(got.model_dump()) == got, "the dressed recipe must be a valid recipe"
    # W8 - the rest is left alone
    for field in ("version", "subject", "style", "thickness", "base", "base_color", "back"):
        assert getattr(got, field) == getattr(recipe, field), f"W8: {field} changed"
    # W5 + W6 - the parts
    carried, added, least = expected_parts(recipe, outfit, analysis)
    assert len(got.parts) == len(carried) + len(added), (
        f"expected {len(carried)} parts of the piece and {len(added)} item parts, got "
        f"{[(part.name, part.regions) for part in got.parts]}"
    )
    for part, (old, regions) in zip(got.parts, carried):
        for field in ("name", "build", "thickness", "thickness_scale", "layer"):
            assert getattr(part, field) == getattr(old, field), f"W5: {field} of part '{old.name}' changed"
        if analysis.base_ids:
            assert sorted(part.regions) == sorted(regions), f"W5: regions of part '{old.name}'"
        else:
            assert part.regions == regions, f"W5: with empty base_ids the numbers of part '{old.name}' are kept as they are"
    for part, wanted in zip(got.parts[len(carried):], added):
        assert part == wanted, f"W6: item part {part!r}, expected {wanted!r}"
    # W7 - the size
    wanted_tuning, base_judged = expected_tuning(recipe, analysis)
    assert got.tuning.height_mm == pytest.approx(wanted_tuning.height_mm, rel=1e-9, abs=1e-9), "W7: height_mm"
    if base_judged:
        if wanted_tuning.base_height_mm is None:
            assert got.tuning.base_height_mm is None, "W7: base_height_mm"
        else:
            assert got.tuning.base_height_mm == pytest.approx(wanted_tuning.base_height_mm, rel=1e-9, abs=1e-9), (
                "W7: base_height_mm"
            )
    for field in Tuning.model_fields:
        if field not in ("height_mm", "base_height_mm"):
            assert getattr(got.tuning, field) == getattr(recipe.tuning, field), f"W8: tuning.{field} changed"
    # warnings
    assert isinstance(result.warnings, tuple)
    assert all(isinstance(text, str) and text.strip() for text in result.warnings)
    assert len(result.warnings) >= least, f"at least {least} warnings are due, got {result.warnings!r}"


# --------------------------------------------------------------------------
# seeded random cases (property tests and bulk tests)
# --------------------------------------------------------------------------
def random_item(rng: random.Random, item_id: str, as_text: bool = False) -> Item:
    placement = rng.choice(list(Placement))
    thickness = rng.choice([None, None, *Thickness])
    return Item(
        id=item_id,
        placement=placement.value if as_text else placement,
        x=round(rng.uniform(-1.0, 2.0), 3),
        y=round(rng.uniform(-1.0, 2.0), 3),
        scale=round(rng.uniform(0.05, 4.0), 3),
        rotate_deg=round(rng.uniform(-360.0, 360.0), 1),
        flip=rng.random() < 0.3,
        thickness=thickness.value if (as_text and thickness is not None) else thickness,
        hidden=rng.random() < 0.25,
    )


def random_outfit(rng: random.Random, most: int = 12, ids=None) -> Outfit:
    count = rng.randint(0, most)
    names = list(ids) if ids is not None else [f"item{index}" for index in range(count)]
    return Outfit(revision=rng.randint(0, 50), items=tuple(random_item(rng, name) for name in names[:count]))


def random_recipe(rng: random.Random, known_ids: int) -> Recipe:
    """A valid recipe whose parts name region numbers 1 .. known_ids + 3 (so
    some lie beyond the list of the piece's regions)."""
    parts = []
    for index in range(rng.randint(0, 5)):
        numbers = rng.sample(range(1, known_ids + 4), rng.randint(1, min(3, known_ids + 3)))
        parts.append(Part(
            name=f"part{index}", regions=tuple(numbers), build=rng.choice(list(Build)),
            thickness=rng.choice([None, *Thickness]), thickness_scale=round(rng.uniform(0.1, 3.0), 2),
            layer=rng.choice(list(Layer)),
        ))
    height = round(rng.choice([rng.uniform(5.0, 500.0), rng.uniform(5.0, 12.0), rng.uniform(400.0, 500.0)]), 2)
    base_height = rng.choice([None, None, round(rng.uniform(0.5, min(100.0, 0.5 * height)), 2)])
    return Recipe(
        subject=rng.choice(["", "green dragon", "a knight"]),
        style=rng.choice(list(Style)), thickness=rng.choice(list(Thickness)), base=rng.choice(list(BaseShape)),
        base_color=rng.choice([None, (10, 20, 30)]), back=rng.choice(list(BackMode)), parts=tuple(parts),
        tuning=Tuning(height_mm=height, base_height_mm=base_height, base_scale=round(rng.uniform(0.5, 3.0), 2),
                      thickness_scale=round(rng.uniform(0.1, 3.0), 2), smooth=rng.randint(0, 10),
                      paint_outlines=rng.random() < 0.5, flat_colors=rng.random() < 0.5,
                      mesh_step=rng.randint(1, 8), texture_size=rng.choice([256, 1024, 2048, 4096])),
    )


def random_stack(rng: random.Random, shown: int, stacked: bool = True) -> SketchAnalysis:
    """A hand-made stacked drawing for an outfit that shows ``shown`` items:
    a grid of blocks, each one region, handed out to the piece (layer 0) and
    to some of the items (others stay invisible)."""
    cell_w, cell_h = rng.randint(3, 6), rng.randint(3, 6)
    grid_cols, grid_rows = rng.randint(3, 6), rng.randint(3, 6)
    margin_top, margin_left = rng.randint(1, 4), rng.randint(1, 4)
    width = max(8, margin_left + grid_cols * cell_w + rng.randint(1, 4))
    height = max(8, margin_top + grid_rows * cell_h + rng.randint(1, 4))
    canvas = Canvas(width, height)
    cells = [(col, row) for row in range(grid_rows) for col in range(grid_cols)]
    rng.shuffle(cells)
    cells = cells[: rng.randint(2, min(len(cells), MAX_REGIONS))]
    base_count = rng.randint(1, max(1, len(cells) - 1)) if stacked and shown else len(cells)
    for index, (col, row) in enumerate(cells):
        layer = 0 if index < base_count else rng.randint(1, shown)
        kind = RegionKind.FILL if index == 0 else rng.choice([RegionKind.FILL, RegionKind.FILL, RegionKind.OUTLINE, RegionKind.DETAIL])
        c0, r0 = margin_left + col * cell_w, margin_top + row * cell_h
        canvas.block(c0, r0, c0 + cell_w - 1, r0 + cell_h - 1, layer=layer, kind=kind)
    if not stacked:
        return canvas.analysis()
    boxes = [canvas.box_of(layer) for layer in range(shown + 1)]
    if rng.random() < 0.4:
        # what the piece drew before it was covered or rubbed out can reach further
        c0, r0, c1, r1 = boxes[0]
        boxes[0] = (max(0, c0 - rng.randint(0, 3)), max(0, r0 - rng.randint(0, 3)),
                    min(width - 1, c1 + rng.randint(0, 3)), min(height - 1, r1 + rng.randint(0, 3)))
    base_regions = [index + 1 for index in range(base_count)]
    base_ids = [rng.choice([None, *base_regions, *base_regions]) for _ in range(rng.randint(0, 8))]
    return canvas.analysis(layer_boxes=boxes, base_ids=base_ids)


def random_case(seed: int):
    """(recipe, outfit, analysis) that belong together, from one number."""
    rng = random.Random(seed)
    outfit = random_outfit(rng)
    shown = len(outfit.shown)
    analysis = random_stack(rng, shown, stacked=shown > 0 or rng.random() < 0.5)
    return random_recipe(rng, len(analysis.base_ids)), outfit, analysis


def outfit_of(*ids: str, **settings) -> Outfit:
    """An outfit of items with these ids (all defaults, or ``settings``)."""
    return Outfit(items=tuple(Item(id=item_id, **settings) for item_id in ids))


@pytest.fixture(scope="session")
def kit() -> SimpleNamespace:
    return SimpleNamespace(
        Canvas=Canvas, check_dress=check_dress, expected_parts=expected_parts, expected_tuning=expected_tuning,
        random_item=random_item, random_outfit=random_outfit, random_recipe=random_recipe, random_stack=random_stack,
        random_case=random_case, outfit_of=outfit_of, rows_of=rows_of, SHAPED=SHAPED, PART_LAYER=PART_LAYER,
    )
