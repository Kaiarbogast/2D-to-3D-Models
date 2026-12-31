"""Who owns what: turning the recipe's part list into a per-pixel owner map.

Nothing here builds geometry.  It answers three questions:

1. Which recipe parts are usable, which regions are skipped, and what has to
   be reported as a warning (:func:`read_recipe`).
2. What every remaining region is, and what it sits inside, once the skipped
   regions are gone (:func:`region_facts`).
3. For every drawn pixel, which piece of geometry it belongs to - the main
   body or one of the separately built parts (:func:`assign_owners`).
"""

from __future__ import annotations

import numpy as np

from contracts.recipe import THICKNESS_FACTOR, Build, Layer, Recipe, Thickness
from contracts.sketch import MAX_REGIONS, RegionKind, SketchAnalysis, derive_regions

from ._distance import spread_nearest
from ._fields import INFLATE, LATHE, SLAB

_BUILD_KIND = {Build.INFLATE: INFLATE, Build.LATHE: LATHE, Build.SLAB: SLAB}
_NATURAL = {Build.INFLATE: Thickness.NORMAL, Build.LATHE: Thickness.ROUND, Build.SLAB: Thickness.FLAT}


class PartPlan:
    """One separately built part, after the recipe has been checked."""

    __slots__ = ("index", "name", "kind", "k", "layer", "regions")

    def __init__(self, index: int, name: str, kind: str, k: float, layer: Layer, regions: tuple[int, ...]):
        self.index = index
        self.name = name
        self.kind = kind
        self.k = k
        self.layer = layer
        self.regions = regions


def read_recipe(analysis: SketchAnalysis, recipe: Recipe) -> tuple[set[int], list[PartPlan], list[str]]:
    """Walk ``recipe.parts`` in order and sort every region into a role.

    Output
        (skipped region ids, separately built parts in recipe order, warnings)

    Forgiving rules (each produces a warning, never an error): unknown region
    ids are ignored, a region claimed twice stays with the first part, and a
    part left without regions is ignored.
    """
    n_regions = len(analysis.regions)
    claimed: set[int] = set()
    skipped: set[int] = set()
    parts: list[PartPlan] = []
    notes: list[str] = []
    for index, part in enumerate(recipe.parts):
        label = f"part {index + 1} ('{part.name}')"
        keep: list[int] = []
        for rid in part.regions:
            if not 1 <= rid <= n_regions:
                notes.append(f"{label} names region {rid}, which this drawing does not have; it was ignored.")
            elif rid in claimed:
                notes.append(f"{label} names region {rid}, which an earlier part already uses; the earlier part keeps it.")
            else:
                keep.append(rid)
                claimed.add(rid)
        if not keep:
            notes.append(f"{label} was left with no regions and was ignored.")
            continue
        if part.build is Build.SKIP:
            skipped.update(keep)
        elif part.build is Build.PAINT:
            continue
        else:
            word = part.thickness if part.thickness is not None else _NATURAL[part.build]
            k = THICKNESS_FACTOR[word] * part.thickness_scale * recipe.tuning.thickness_scale
            parts.append(PartPlan(index, part.name, _BUILD_KIND[part.build], float(k), part.layer, tuple(keep)))
    return skipped, parts, notes


def region_facts(analysis: SketchAnalysis, skipped: set[int]) -> tuple[list, dict[int, int]]:
    """What the remaining regions are and what each one sits inside.

    Inputs
        analysis  the validated region map
        skipped   ids of the regions the recipe leaves out

    Output
        (kinds, inside) where ``kinds[rid]`` is the RegionKind of region
        ``rid`` (index 0 is unused) and ``inside[rid]`` is the id of the one
        solid region that ``rid`` lies within, looking through outline
        strokes (regions that lie within nothing are not in the dict).

    Without skipped regions this is simply what the analysis says
    (``Region.inside``).  With skipped regions the same question is asked
    again of the drawing with those regions rubbed out - using the contract's
    own ``derive_regions`` - so that the piece is built exactly as if they
    had never been drawn.
    """
    regions = analysis.regions
    kinds: list = [None] + [r.kind for r in regions]
    if not skipped:
        return kinds, {r.id: int(r.inside) for r in regions if r.inside is not None}
    kept = [r.id for r in regions if r.id not in skipped]
    if not kept:
        return kinds, {}
    renumber = np.zeros(256, dtype=np.uint8)
    for new, old in enumerate(kept, start=1):
        renumber[old] = new
    derived = derive_regions(
        renumber[analysis.labels],
        [regions[old - 1].color for old in kept],
        [kinds[old] for old in kept],
    )
    return kinds, {kept[r.id - 1]: kept[r.inside - 1] for r in derived if r.inside is not None}


def assign_owners(lab: np.ndarray, kinds: list, inside: dict[int, int], parts: list[PartPlan]) -> np.ndarray:
    """Per-pixel owner: -1 = nothing drawn, 0 = main body, n = ``parts[n-1]``.

    * a region listed in a part belongs to that part
    * an unlisted region that lies inside a part's region (``inside``, followed
      upward through other unlisted regions) travels with that part: the
      emblem on a shield stays on the shield
    * unlisted outline strokes are shared out pixel by pixel: each pixel goes
      to the owner of the nearest pixel that is not such a stroke
    * everything else belongs to the body

    ``lab`` is the region number per pixel (0 = nothing drawn), ``kinds[rid]``
    the RegionKind of region ``rid``.
    """
    direct = np.zeros(MAX_REGIONS + 1, dtype=np.int64)
    for number, part in enumerate(parts, start=1):
        for rid in part.regions:
            direct[rid] = number
    lut = np.zeros(256, dtype=np.int16)
    lut[0] = -1
    present = np.flatnonzero(np.bincount(lab.ravel(), minlength=MAX_REGIONS + 1))
    split = False
    for rid in present.tolist():
        if rid == 0 or rid > MAX_REGIONS:
            continue
        if direct[rid]:
            lut[rid] = direct[rid]
            continue
        target = 0
        seen = {rid}
        cur = inside.get(rid)
        while cur is not None and cur not in seen:
            seen.add(cur)
            if direct[cur]:
                target = int(direct[cur])
                break
            cur = inside.get(cur)
        if target:
            lut[rid] = target
        elif kinds[rid] is RegionKind.OUTLINE:
            lut[rid] = -2
            split = True
        else:
            lut[rid] = 0
    own = lut[lab]
    if split:
        stroke = own == -2
        seed = own >= 0
        if seed.any():
            own = np.where(stroke, spread_nearest(own, seed), own)
        else:
            own = np.where(stroke, np.int16(0), own)
    return own.astype(np.int16)
