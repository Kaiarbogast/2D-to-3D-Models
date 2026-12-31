"""Who owns what: turning the recipe's part list into a per-pixel owner map.

Nothing here builds geometry.  It answers two questions:

1. Which recipe parts are usable, which regions are skipped, and what has to
   be reported as a warning (:func:`read_recipe`).
2. For every drawn pixel, which piece of geometry it belongs to - the main
   body or one of the separately built parts (:func:`assign_owners`).
"""

from __future__ import annotations

import numpy as np

from contracts.recipe import THICKNESS_FACTOR, Build, Layer, Recipe, Thickness
from contracts.sketch import MAX_REGIONS, RegionKind, SketchAnalysis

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


def enclosure(lab: np.ndarray) -> dict[int, int]:
    """For a region map (0 = nothing drawn) return {region: the one region that
    completely surrounds it}.  A region is surrounded when it touches neither
    empty space nor the picture border and has exactly one neighbour."""
    padded = np.pad(lab, 1, mode="constant")
    a = np.concatenate([padded[:, :-1].ravel(), padded[:-1, :].ravel()])
    b = np.concatenate([padded[:, 1:].ravel(), padded[1:, :].ravel()])
    differ = a != b
    lo = np.minimum(a[differ], b[differ]).astype(np.int64)
    hi = np.maximum(a[differ], b[differ]).astype(np.int64)
    neighbours: dict[int, set[int]] = {}
    open_air: set[int] = set()
    for code in np.unique(lo * 256 + hi).tolist():
        p, q = divmod(code, 256)
        if p == 0:
            open_air.add(q)
        else:
            neighbours.setdefault(p, set()).add(q)
            neighbours.setdefault(q, set()).add(p)
    out: dict[int, int] = {}
    for rid in sorted(neighbours):
        if rid not in open_air and len(neighbours[rid]) == 1:
            out[rid] = next(iter(neighbours[rid]))
    return out


def assign_owners(lab: np.ndarray, kinds: list, parts: list[PartPlan]) -> np.ndarray:
    """Per-pixel owner: -1 = nothing drawn, 0 = main body, n = ``parts[n-1]``.

    * a region listed in a part belongs to that part
    * an unlisted region completely surrounded (directly or through other
      unlisted regions) by a part's region travels with that part
    * unlisted outline strokes are shared out pixel by pixel: each pixel goes
      to the owner of the nearest pixel that is not such a stroke
    * everything else belongs to the body

    ``kinds[rid]`` is the RegionKind of region ``rid``.
    """
    direct = np.zeros(MAX_REGIONS + 1, dtype=np.int64)
    for number, part in enumerate(parts, start=1):
        for rid in part.regions:
            direct[rid] = number
    inside_of = enclosure(lab)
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
        cur = inside_of.get(rid)
        while cur is not None and cur not in seen:
            seen.add(cur)
            if direct[cur]:
                target = int(direct[cur])
                break
            cur = inside_of.get(cur)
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
