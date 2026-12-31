"""Shared helpers for the black-box tests of the ``shape`` module.

Everything here is written from the contracts only (contracts/shape.py,
contracts/sketch.py, contracts/recipe.py, contracts/mesh.py).  Nothing looks at
the implementation: the module is reached through its one public entry point,
``from sketch2piece.shape import build``.

pytest runs with ``--import-mode=importlib``, so test files cannot import each
other.  The helpers are therefore handed out through the session fixture
``kit`` (a namespace of plain functions) and the builder through ``build`` /
``built`` (a cache, so the same model is not built twice).

How the helpers read the contract where it leaves room (see the test-writer's
report for the list of ambiguities):

* "edge" in G1 is counted between corner POINTS: vertices at exactly the same
  position count as one point.  A mesh that is closed when counted by vertex
  index is always closed by this count too, so this is the more forgiving
  reading.
* ``stats.watertight`` and ``stats.components`` are accepted when they match
  the mesh under either reading (by index or by position; pieces joined
  through a shared point or through a shared edge).

Revision 3 of the contract added rules that are checked against the drawing
itself ("THE SPOT IN FRONT OF A POINT": spots are measured DOWN from the top,
the top edge of the box of the non-skipped regions lies at Y = height_mm).
The helpers for those rules are in the section "The spot in front of a point";
each of them is tried on hand-built pieces in test_contract.py (the
``test_selfcheck_*`` tests) before it is trusted.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

from contracts.mesh import MAX_FACES, MAX_VERTICES, Mesh
from contracts.recipe import DEFAULT_BASE_COLOR, STYLE_BUILD, BackMode, BaseShape, Build, Recipe, Tuning
from contracts.shape import ShapeResult, ShapeStats
from contracts.sketch import RegionKind, SketchAnalysis

# --------------------------------------------------------------------------
# Colours used in the drawings (all different from DEFAULT_BASE_COLOR)
# --------------------------------------------------------------------------
RED = (200, 40, 40)
GREEN = (40, 160, 60)
BLUE = (40, 60, 200)
YELLOW = (230, 200, 40)
BLACK = (20, 20, 20)
WHITE = (250, 250, 250)
ORANGE = (240, 130, 20)
PURPLE = (130, 50, 170)
GREY = (150, 150, 150)

# Colours used only in PICTURES (the player's own picture, rule G14): none of
# them is a region colour above or the stand colour, in any channel-by-channel
# comparison "within 6".
TEAL = (0, 150, 150)
PINK = (245, 120, 200)
LIME = (150, 235, 60)
NAVY = (10, 20, 110)
BROWN = (120, 70, 20)
SKY = (120, 190, 250)
PICTURE_COLOURS = (TEAL, PINK, LIME, NAVY, BROWN, SKY)

GEOMETRY_BUILDS = (Build.INFLATE, Build.LATHE, Build.SLAB)

SPOT_SLACK = 3.0
"""contracts/shape.py, "THE SPOT IN FRONT OF A POINT": the mapping between a
point of the model and its spot of the drawing "is accurate to about three
working pixels".  Where a rule draws a line on the drawing (G13's NEAR and ON
ITS OWN) the checks stay this far on the safe side of the line."""


# --------------------------------------------------------------------------
# Measuring a mesh (independent of the implementation)
# --------------------------------------------------------------------------
def edge_use_counts(faces) -> np.ndarray:
    """How many triangles use each undirected edge (one number per edge).

    Edges whose two ends are the same index are ignored (they can only appear
    after welding coincident points)."""
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.sort(e, axis=1)
    e = e[e[:, 0] != e[:, 1]]
    if e.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    key = e[:, 0] * (int(e.max()) + 1) + e[:, 1]
    _, counts = np.unique(key, return_counts=True)
    return counts


def weld(vertices, faces) -> np.ndarray:
    """The faces re-numbered so that points at exactly the same position share
    one number."""
    v = np.ascontiguousarray(np.asarray(vertices, dtype=np.float32) + np.float32(0.0))  # -0.0 -> 0.0
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if v.shape[0] == 0:
        return f
    bits = v.view(np.uint32).reshape(-1, 3)  # same position <=> same bits (no NaN, no -0.0)
    order = np.lexsort((bits[:, 2], bits[:, 1], bits[:, 0]))
    ranked = bits[order]
    first = np.ones(ranked.shape[0], dtype=bool)
    first[1:] = (ranked[1:] != ranked[:-1]).any(axis=1)
    number = np.empty(ranked.shape[0], dtype=np.int64)
    number[order] = np.cumsum(first) - 1
    return number[f]


def signed_volume(vertices, faces) -> float:
    """Sum over the triangles of v0 . (v1 x v2) / 6 (positive = right way out)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _group_count(n_nodes: int, pairs: np.ndarray, used: np.ndarray) -> int:
    """Number of connected groups among ``used`` nodes linked by ``pairs``."""
    parent = np.arange(n_nodes, dtype=np.int64)
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    while True:
        a = parent[pairs[:, 0]]
        b = parent[pairs[:, 1]]
        differ = a != b
        if not differ.any():
            break
        lo = np.minimum(a[differ], b[differ])
        hi = np.maximum(a[differ], b[differ])
        np.minimum.at(parent, hi, lo)
        while True:  # flatten the chains
            grand = parent[parent]
            if np.array_equal(grand, parent):
                break
            parent = grand
    return int(np.unique(parent[used]).size)


def components_by_point(faces) -> int:
    """Pieces of surface, where triangles sharing a corner belong together."""
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    pairs = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
    return _group_count(int(f.max()) + 1, pairs, np.unique(f))


def components_by_edge(faces) -> int:
    """Pieces of surface, where only triangles sharing an edge belong together."""
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    m = f.shape[0]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.sort(e, axis=1)
    owner = np.tile(np.arange(m, dtype=np.int64), 3)
    key = e[:, 0] * (int(f.max()) + 1) + e[:, 1]
    order = np.argsort(key, kind="stable")
    key, owner = key[order], owner[order]
    same = key[1:] == key[:-1]
    pairs = np.stack([owner[:-1][same], owner[1:][same]], axis=1)
    return _group_count(m, pairs, np.arange(m, dtype=np.int64))


def _component_readings(mesh: Mesh):
    """The defensible ways of counting "separate pieces", cheapest first: by
    shared corner or by shared edge, with points told apart by number or by
    position.  Each entry is a function giving one count (or None when that
    reading does not apply)."""
    def welded_faces():
        welded = _measured(mesh, "welded", lambda: weld(mesh.vertices, mesh.faces))
        keep = (
            (welded[:, 0] != welded[:, 1])
            & (welded[:, 1] != welded[:, 2])
            & (welded[:, 0] != welded[:, 2])
        )
        return welded[keep] if keep.any() else None

    def on_welded(count):
        faces = welded_faces()
        return None if faces is None else count(faces)

    return (
        lambda: _measured(mesh, "pieces/point/index", lambda: components_by_point(mesh.faces)),
        lambda: _measured(mesh, "pieces/point/position", lambda: on_welded(components_by_point)),
        lambda: _measured(mesh, "pieces/edge/index", lambda: components_by_edge(mesh.faces)),
        lambda: _measured(mesh, "pieces/edge/position", lambda: on_welded(components_by_edge)),
    )


def component_candidates(mesh: Mesh) -> set[int]:
    """Every defensible value of "number of separate pieces" for this mesh."""
    return {n for n in (reading() for reading in _component_readings(mesh)) if n is not None}


def components_agree(mesh: Mesh, stated: int) -> bool:
    """True when ``stated`` is one of :func:`component_candidates` (the same
    question, but it stops counting at the first reading that agrees)."""
    return any(reading() == stated for reading in _component_readings(mesh))


# Measurements of the mesh most recently looked at, so that the checks of one
# result do not repeat the same counting (a Mesh is frozen and its arrays are
# read-only, so a measurement cannot go stale).
_MEASURED: list = []


def _measured(mesh: Mesh, what: str, compute):
    for known, values in _MEASURED:
        if known is mesh:
            break
    else:
        values = {}
        _MEASURED.append((mesh, values))
        del _MEASURED[:-4]
    if what not in values:
        values[what] = compute()
    return values[what]


def colour_set(mesh: Mesh) -> set[tuple[int, int, int]]:
    """The distinct vertex colours as plain tuples."""
    return _colours_of(mesh.colors)


def _colours_of(colors) -> set[tuple[int, int, int]]:
    c = np.asarray(colors).reshape(-1, 3).astype(np.int64)
    packed = np.unique((c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2])
    return {(int(k) >> 16, (int(k) >> 8) & 255, int(k) & 255) for k in packed}


def has_colour(mesh: Mesh, colour) -> np.ndarray:
    """Boolean mask over the vertices: carries exactly this colour."""
    return (mesh.colors == np.asarray(colour, dtype=np.uint8)).all(axis=1)


def mesh_bytes(mesh: Mesh) -> tuple:
    """Every array of the mesh as bytes (G5: vertices, faces, colours, UVs and
    texture)."""
    return (
        mesh.vertices.tobytes(),
        mesh.faces.tobytes(),
        mesh.colors.tobytes(),
        None if mesh.corner_uvs is None else mesh.corner_uvs.tobytes(),
        None if mesh.texture is None else (mesh.texture.shape, mesh.texture.tobytes()),
    )


# --------------------------------------------------------------------------
# What the recipe says about the regions
# --------------------------------------------------------------------------
def region_owners(analysis: SketchAnalysis, recipe: Recipe) -> dict:
    """region id -> the FIRST part that lists it (ids the drawing does not have
    are ignored), as the contract's "forgiving the recipe" rules say."""
    n = len(analysis.regions)
    owner: dict = {}
    for part in recipe.parts:
        for rid in part.regions:
            if 1 <= rid <= n and rid not in owner:
                owner[rid] = part
    return owner


def skipped_ids(analysis: SketchAnalysis, recipe: Recipe) -> set[int]:
    return {rid for rid, part in region_owners(analysis, recipe).items() if part.build is Build.SKIP}


def stand_colour(recipe: Recipe) -> tuple[int, int, int]:
    return tuple(recipe.base_color) if recipe.base_color is not None else tuple(DEFAULT_BASE_COLOR)


def allowed_colours(analysis: SketchAnalysis, recipe: Recipe) -> set:
    """G4: colours of the non-skipped regions, plus the stand colour when there
    is a stand."""
    gone = skipped_ids(analysis, recipe)
    allowed = {tuple(r.color) for r in analysis.regions if r.id not in gone}
    if recipe.base is not BaseShape.NONE:
        allowed.add(stand_colour(recipe))
    return allowed


def live_regions(analysis: SketchAnalysis, recipe: Recipe) -> list:
    """The regions that are not in a SKIP part."""
    gone = skipped_ids(analysis, recipe)
    return [r for r in analysis.regions if r.id not in gone]


def live_mask(analysis: SketchAnalysis, recipe: Recipe) -> np.ndarray:
    """Boolean map of the raster: True on the pixels of non-skipped regions."""
    lab = np.asarray(analysis.labels)
    mask = lab > 0
    for rid in skipped_ids(analysis, recipe):
        mask &= lab != rid
    return mask


def live_box(analysis: SketchAnalysis, recipe: Recipe) -> tuple[int, int, int, int]:
    """(col_min, row_min, col_max, row_max), inclusive, of the non-skipped
    regions - "the box of the non-skipped regions"."""
    live = live_regions(analysis, recipe)
    return (
        min(r.bbox[0] for r in live),
        min(r.bbox[1] for r in live),
        max(r.bbox[2] for r in live),
        max(r.bbox[3] for r in live),
    )


def live_bbox_px(analysis: SketchAnalysis, recipe: Recipe) -> tuple[int, int]:
    """(width, height) in working pixels of the bounding box of the
    non-skipped regions - the W of G8 and the D of G15, before scaling; the
    larger of the two is the L of G15."""
    c0, r0, c1, r1 = live_box(analysis, recipe)
    return c1 - c0 + 1, r1 - r0 + 1


def x0_box(analysis: SketchAnalysis, recipe: Recipe) -> tuple[int, int, int, int]:
    """The box whose middle is X = 0: the box of the non-skipped regions (G10:
    skipped regions count as never drawn) - or, when items were stacked on the
    piece (``layer_boxes`` is not empty), the piece's own ``base_box``."""
    if analysis.layer_boxes:
        return tuple(int(v) for v in analysis.base_box)
    return live_box(analysis, recipe)


def stand_height(recipe: Recipe) -> float:
    """G8: ``tuning.base_height_mm`` or 0.08 * H; 0 with base NONE."""
    if recipe.base is BaseShape.NONE:
        return 0.0
    t = recipe.tuning
    return float(t.base_height_mm) if t.base_height_mm is not None else 0.08 * t.height_mm


def stand_half_width(result, analysis: SketchAnalysis, recipe: Recipe) -> float:
    """G8: R = max(0.5 * base_scale * W, 0.18 * H), W = bounding-box width of
    the non-skipped regions in working pixels times ``stats.pixel_mm`` - or,
    when items were stacked on the piece, the width of ``base_box``."""
    if analysis.layer_boxes:
        c0, _, c1, _ = analysis.base_box
        width_px = c1 - c0 + 1
    else:
        width_px, _ = live_bbox_px(analysis, recipe)
    t = recipe.tuning
    return max(0.5 * t.base_scale * width_px * result.stats.pixel_mm, 0.18 * t.height_mm)


def step_mm(result, recipe: Recipe) -> float:
    """One STEP: ``tuning.mesh_step`` working pixels, in millimetres."""
    return recipe.tuning.mesh_step * result.stats.pixel_mm


def has_separate_parts(analysis: SketchAnalysis, recipe: Recipe) -> bool:
    """True when an INFLATE / LATHE / SLAB part keeps at least one region of
    the drawing (so "no separately built parts" does not hold)."""
    return any(part.build in GEOMETRY_BUILDS for part in region_owners(analysis, recipe).values())


def has_live_fill(analysis: SketchAnalysis, recipe: Recipe) -> bool:
    return any(r.kind is RegionKind.FILL for r in live_regions(analysis, recipe))


def colours_only_of(analysis: SketchAnalysis, recipe: Recipe, kinds) -> set:
    """Colours that belong ONLY to non-skipped regions of the given kinds.
    (The forgiving reading: a colour also worn by a region of another kind
    anywhere in the drawing does not count, and neither does the stand colour
    when there is a stand.)"""
    mine = {tuple(r.color) for r in live_regions(analysis, recipe) if r.kind in kinds}
    mine -= {tuple(r.color) for r in analysis.regions if r.kind not in kinds}
    if recipe.base is not BaseShape.NONE:
        mine.discard(stand_colour(recipe))
    return mine


def contains_filled_circle(analysis: SketchAnalysis, recipe: Recipe, radius_px: float) -> bool:
    """True when the non-skipped regions certainly contain a filled circle of
    this radius (in working pixels): around some pixel every pixel within the
    radius, and a bit, is drawn.  False means "not certain", never "no"."""
    gone = skipped_ids(analysis, recipe)
    lab = np.asarray(analysis.labels)
    mask = lab > 0
    for rid in gone:
        mask &= lab != rid
    h, w = mask.shape
    reach = int(np.floor(np.sqrt(radius_px * radius_px + radius_px)))
    if 2 * reach + 1 > min(h, w):
        return False
    whole = np.ones((h - 2 * reach, w - 2 * reach), dtype=bool)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            if dx * dx + dy * dy <= radius_px * radius_px + radius_px:
                whole &= mask[reach + dy : h - reach + dy, reach + dx : w - reach + dx]
        if not whole.any():
            return False
    return bool(whole.any())


def vertex_normals(vertices, faces) -> tuple[np.ndarray, np.ndarray]:
    """Vertex normals exactly as contracts/shape.py defines them: the sum of
    the normals of the triangles around a vertex, each weighted by the
    triangle's area, scaled to length 1.  Returns (normals, defined) where
    ``defined`` is False for a vertex whose sum has no length."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    weighted = 0.5 * np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])  # unit normal * area
    total = np.zeros_like(v)
    for corner in range(3):
        np.add.at(total, f[:, corner], weighted)
    length = np.linalg.norm(total, axis=1)
    defined = length > 1e-12 * max(float(length.max()), 1e-300)
    normals = np.zeros_like(v)
    normals[defined] = total[defined] / length[defined, None]
    return normals, defined


def corner_facing(mesh: Mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How much the surface faces the viewer at every triangle corner, in the
    order of ``faces.reshape(-1)``, measured both ways the words "n_z of a
    triangle corner" (G14) can be read: (n_z of the corner's vertex - the
    contract's vertex normal, n_z of the corner's own triangle, known) where
    ``known`` is False when either of the two has no direction.

    The texture checks only speak about a corner when BOTH readings put it on
    the same side (facing the viewer, side-on, facing away), so they hold
    whichever reading the builder took."""
    normals, defined = _measured(mesh, "normals", lambda: vertex_normals(mesh.vertices, mesh.faces))

    def of_triangles():
        v = np.asarray(mesh.vertices, dtype=np.float64)
        f = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
        cross = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        length = np.linalg.norm(cross, axis=1)
        solid = length > 1e-12 * max(float(length.max()), 1e-300)
        nz = np.zeros(len(f))
        nz[solid] = cross[solid, 2] / length[solid]
        return np.repeat(nz, 3), np.repeat(solid, 3)

    face_nz, solid = _measured(mesh, "triangle normals", of_triangles)
    corner = np.asarray(mesh.faces).reshape(-1)
    return normals[corner, 2], face_nz, defined[corner] & solid


def texture_at_corners(mesh: Mesh) -> np.ndarray:
    """The texture colour at every triangle corner's UV, shape (M * 3, 3), in
    the order of ``faces.reshape(-1)``.  Nearest pixel: (0, 0) is the top-left
    corner of the picture, u runs right, v runs down, so the pixel in column
    ``floor(u * width)``, row ``floor(v * height)`` (the last one for 1.0)."""
    tex = np.asarray(mesh.texture)
    h, w = tex.shape[0], tex.shape[1]
    uv = np.asarray(mesh.corner_uvs, dtype=np.float64).reshape(-1, 2)
    col = np.minimum((uv[:, 0] * w).astype(np.int64), w - 1)
    row = np.minimum((uv[:, 1] * h).astype(np.int64), h - 1)
    return tex[row, col]


# --------------------------------------------------------------------------
# The spot in front of a point, and measuring on the drawing
# --------------------------------------------------------------------------
def spot_frame(result, analysis: SketchAnalysis, recipe: Recipe) -> tuple[float, float, float, float]:
    """(cx, r_top, pixel_mm, Y_top) of "THE SPOT IN FRONT OF A POINT":
    cx = the column of X = 0, (c0 + c1 + 1) / 2 for a box with columns c0..c1;
    r_top = the top row of the box of the non-skipped regions; Y_top = H."""
    c0, _, c1, _ = x0_box(analysis, recipe)
    _, r_top, _, _ = live_box(analysis, recipe)
    return (c0 + c1 + 1) / 2.0, float(r_top), float(result.stats.pixel_mm), float(recipe.tuning.height_mm)


def spots_of(result, analysis: SketchAnalysis, recipe: Recipe, points) -> tuple[np.ndarray, np.ndarray]:
    """The spots of model points, exactly as the contract writes them:
    ``col = cx + X / pixel_mm``, ``row = r_top + (Y_top - Y) / pixel_mm``.
    Pixel (row r, column c) of the drawing covers r <= row < r + 1 and
    c <= col < c + 1."""
    cx, r_top, pixel, top = spot_frame(result, analysis, recipe)
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return cx + p[:, 0] / pixel, r_top + (top - p[:, 1]) / pixel


def distance_to(mask) -> np.ndarray:
    """For every cell of a boolean map, the distance (centre to centre) to the
    nearest True cell; a huge number everywhere when there is none."""
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    far = float(4 * (h + w) + 4)
    up = np.empty((h, w), dtype=np.float64)
    run = np.full(w, far)
    for r in range(h):
        run = np.where(mask[r], 0.0, run + 1.0)
        up[r] = run
    run = np.full(w, far)
    for r in range(h - 1, -1, -1):
        run = np.where(mask[r], 0.0, run + 1.0)
        up[r] = np.minimum(up[r], run)
    cols = np.arange(w, dtype=np.float64)
    across = (cols[:, None] - cols[None, :]) ** 2
    out = np.empty((h, w), dtype=np.float64)
    square = up * up
    for r in range(h):
        out[r] = np.sqrt((across + square[r][None, :]).min(axis=1))
    return out


def dilate_disc(mask, radius: float) -> np.ndarray:
    """True on every cell that has a True cell of ``mask`` within ``radius``
    (centre to centre)."""
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    out = np.zeros((h, w), dtype=bool)
    total = np.zeros((h, w + 1), dtype=np.int64)
    total[:, 1:] = np.cumsum(mask, axis=1)
    cols = np.arange(w)
    reach = int(np.floor(radius))
    for dy in range(-reach, reach + 1):
        if abs(dy) >= h:
            continue
        half = int(np.floor(np.sqrt(radius * radius - dy * dy)))
        in_row = (total[:, np.minimum(cols + half + 1, w)] - total[:, np.maximum(cols - half, 0)]) > 0
        if dy >= 0:
            out[dy:] |= in_row[: h - dy]
        else:
            out[: h + dy] |= in_row[-dy:]
    return out


def distance_to_points(col, row, targets) -> np.ndarray:
    """Exact distance from each point (col, row) to the nearest of ``targets``
    (K x 2: col, row); infinite when there are no targets."""
    points = np.stack([np.asarray(col, dtype=np.float64), np.asarray(row, dtype=np.float64)], axis=1)
    targets = np.asarray(targets, dtype=np.float64).reshape(-1, 2)
    out = np.full(points.shape[0], np.inf)
    if targets.shape[0] == 0 or points.shape[0] == 0:
        return out
    chunk = max(1, 1_000_000 // targets.shape[0])
    for start in range(0, points.shape[0], chunk):
        part = points[start : start + chunk]
        d2 = (part[:, None, 0] - targets[None, :, 0]) ** 2 + (part[:, None, 1] - targets[None, :, 1]) ** 2
        out[start : start + chunk] = np.sqrt(d2.min(axis=1))
    return out


def _pixel_centres(mask) -> np.ndarray:
    rows, cols = np.nonzero(mask)
    return np.stack([cols + 0.5, rows + 0.5], axis=1)


def near_radius(analysis: SketchAnalysis, recipe: Recipe) -> float:
    """The N of G13: ``max(8, 0.05 * D)`` working pixels, D = the height of
    the box of the non-skipped regions."""
    return max(8.0, 0.05 * live_bbox_px(analysis, recipe)[1])


def fill_mask(analysis: SketchAnalysis, recipe: Recipe) -> np.ndarray:
    """True on the pixels of non-skipped FILL regions."""
    ids = [r.id for r in live_regions(analysis, recipe) if r.kind is RegionKind.FILL]
    return np.isin(np.asarray(analysis.labels), ids)


def _lattice(k: int) -> np.ndarray:
    """The points of a triangle cut into k * k small ones, as weights of its
    three corners: ((k + 1)(k + 2) / 2, 3)."""
    i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
    keep = i + j <= k
    i, j = i[keep], j[keep]
    return np.stack([i, j, k - i - j], axis=1) / float(k)


SAMPLE_SPACING = 0.4
"""Triangles are sampled so that no point of the surface is further than a
quarter of a working pixel from a sample."""


def surface_cells(result, analysis: SketchAnalysis, recipe: Recipe, box: tuple[int, int, int, int]) -> np.ndarray:
    """Seen from the front: which working pixels have model surface in front
    of or behind them.  ``box`` = (col_min, row_min, col_max, row_max) may
    reach outside the raster; the answer has one cell per pixel of the box.
    Every triangle is sampled densely (corners, edges and inside), each sample
    is turned into its spot, and the pixel holding that spot is marked."""
    m = result.mesh
    col, row = spots_of(result, analysis, recipe, m.vertices)
    corners = np.stack([col, row], axis=1)[m.faces]  # (M, 3, 2)
    c0, r0, c1, r1 = box
    cover = np.zeros((r1 - r0 + 1, c1 - c0 + 1), dtype=bool)
    lo, hi = corners.min(axis=1), corners.max(axis=1)
    touching = (hi[:, 0] >= c0) & (lo[:, 0] <= c1 + 1) & (hi[:, 1] >= r0) & (lo[:, 1] <= r1 + 1)
    corners = corners[touching]
    if corners.shape[0] == 0:
        return cover
    edges = np.stack([corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 1], corners[:, 0] - corners[:, 2]], axis=1)
    longest = np.sqrt((edges**2).sum(axis=2)).max(axis=1)
    cuts = np.clip(np.ceil(longest / SAMPLE_SPACING), 1, 4096).astype(np.int64)
    coarse = cuts > 16
    cuts[coarse] = 2 ** np.ceil(np.log2(cuts[coarse])).astype(np.int64)  # few distinct sizes
    for k in np.unique(cuts).tolist():
        weights = _lattice(int(k))
        group = corners[cuts == k]
        chunk = max(1, 300_000 // weights.shape[0])
        for start in range(0, group.shape[0], chunk):
            points = np.einsum("pk,nkd->npd", weights, group[start : start + chunk]).reshape(-1, 2)
            ci = np.floor(points[:, 0]).astype(np.int64) - c0
            ri = np.floor(points[:, 1]).astype(np.int64) - r0
            inside = (ci >= 0) & (ci < cover.shape[1]) & (ri >= 0) & (ri < cover.shape[0])
            cover[ri[inside], ci[inside]] = True
    return cover


def promise_masks(result, analysis: SketchAnalysis, recipe: Recipe) -> tuple[np.ndarray, np.ndarray]:
    """G17 makes two promises: per PIXEL for what is puffed up or cut as a slab
    (INFLATE, SLAB), per ROW for what is spun (LATHE).  Returns two boolean
    maps of the raster: (pixels with the per-pixel promise, pixels with only
    the per-row promise).  Where it cannot be told from outside how a region
    was built (a part that may have been dropped and painted on the body, a
    paint region that may travel with a part) the weaker, per-row promise is
    taken as soon as LATHE is one of the possibilities."""
    owners = region_owners(analysis, recipe)
    body = STYLE_BUILD[recipe.style]
    names = [part.name for part in recipe.parts if part.build in GEOMETRY_BUILDS]
    built_names = tuple(result.stats.parts_built)
    lab = np.asarray(analysis.labels)
    by_pixel = np.zeros(lab.shape, dtype=bool)
    by_row = np.zeros(lab.shape, dtype=bool)
    for region in live_regions(analysis, recipe):
        part = owners.get(region.id)
        separately = part is not None and part.build in GEOMETRY_BUILDS
        if separately and names.count(part.name) == 1 and part.name in built_names:
            ways = {part.build}
        else:
            ways = {body}
            if separately and names.count(part.name) > 1:
                ways.add(part.build)
            seen, inner = {region.id}, region
            while inner.inside is not None and inner.inside not in seen:
                inner = analysis.region(inner.inside)
                seen.add(inner.id)
                carrier = owners.get(inner.id)
                if carrier is not None and carrier.build in GEOMETRY_BUILDS:
                    ways.add(carrier.build)
        (by_row if Build.LATHE in ways else by_pixel)[lab == region.id] = True
    return by_pixel, by_row


def texture_case(analysis: SketchAnalysis, recipe: Recipe) -> str:
    """G14: "flat" (case a: no picture, or ``flat_colors`` True, or
    ``paint_outlines`` False) or "picture" (case b: every other case)."""
    t = recipe.tuning
    if analysis.picture is None or t.flat_colors or not t.paint_outlines:
        return "flat"
    return "picture"


def picture_keys(analysis: SketchAnalysis) -> np.ndarray:
    """One number per working pixel: its colour (packed) when the s * s
    picture pixels in front of it are all the same colour, -1 otherwise."""
    pic = np.asarray(analysis.picture).astype(np.int64)
    s = int(analysis.picture_scale)
    h, w = np.asarray(analysis.labels).shape
    blocks = pic.reshape(h, s, w, s, 3)
    first = blocks[:, 0, :, 0, :]
    uniform = (blocks == first[:, None, :, None, :]).all(axis=(1, 3, 4))
    return np.where(uniform, (first[..., 0] << 16) | (first[..., 1] << 8) | first[..., 2], -1)


def flat_depth(keys: np.ndarray, d2_max: int, outside_same: bool) -> np.ndarray:
    """True on the working pixels that lie well inside an area of one flat
    picture colour: every pixel whose centre is within ``sqrt(d2_max)`` has
    the same colour.  ``outside_same`` says whether the world outside the
    raster counts as "the same colour" (generous) or "another" (strict)."""
    h, w = keys.shape
    ok = keys >= 0
    reach = int(np.floor(np.sqrt(d2_max)))
    padded = np.full((h + 2 * reach, w + 2 * reach), -2, dtype=np.int64)
    padded[reach : reach + h, reach : reach + w] = keys
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            if (dy or dx) and dy * dy + dx * dx <= d2_max:
                other = padded[reach + dy : reach + dy + h, reach + dx : reach + dx + w]
                same = other == keys
                if outside_same:
                    same |= other == -2
                ok &= same
    return ok


def picture_score(result, analysis: SketchAnalysis, recipe: Recipe, facing: int = 1) -> tuple[int, int, int]:
    """G14 (b), the "Checked as" sentence, as three counts of triangle corners.

    The sentence: of the corners that lie above the stand, have
    ``n_z >= 0.5`` (``facing`` 1; ``n_z <= -0.5`` for ``facing`` -1), and whose
    spot lies in a non-skipped region and more than 5 working pixels inside an
    area of one flat picture colour, at least 90 % show that colour (each
    channel within 6) at their UV.

    "More than 5 working pixels inside" can be measured in more than one way
    (from the point or from its pixel, to the next pixel's centre or its
    edge), and so can "n_z of a corner" (of its vertex, or of its triangle -
    see :func:`corner_facing`).  So two sets are counted: ``sure`` - corners
    that qualify however it is measured - and ``at_most`` - corners that
    qualify under the most generous measure.  Returns (sure, at_most, wrong)
    where ``wrong`` counts the ``sure`` corners that do NOT show the picture
    colour.  The rule is broken for certain when ``wrong > 0.10 * at_most``."""
    m = result.mesh
    vertex_nz, triangle_nz, known = corner_facing(m)
    corner = m.faces.reshape(-1)
    nz_least = np.minimum(facing * vertex_nz, facing * triangle_nz)
    nz_most = np.maximum(facing * vertex_nz, facing * triangle_nz)
    xyz = m.vertices[corner]
    tiny = 1e-6
    floor_mm = stand_height(recipe)
    col, row = spots_of(result, analysis, recipe, xyz)
    h, w = np.asarray(analysis.labels).shape
    ci, ri = np.floor(col).astype(np.int64), np.floor(row).astype(np.int64)
    on_raster = (ci >= 0) & (ci < w) & (ri >= 0) & (ri < h)
    ci, ri = np.clip(ci, 0, w - 1), np.clip(ri, 0, h - 1)
    on_drawing = on_raster & live_mask(analysis, recipe)[ri, ci]
    keys = picture_keys(analysis)
    sure = on_drawing & known & (nz_least >= 0.5 + tiny) & (xyz[:, 1] > floor_mm + tiny) & flat_depth(keys, 41, False)[ri, ci]
    at_most = on_drawing & (nz_most >= 0.5 - tiny) & (xyz[:, 1] >= floor_mm - tiny) & flat_depth(keys, 18, True)[ri, ci]
    s = int(analysis.picture_scale)
    want = np.asarray(analysis.picture)[ri * s, ci * s].astype(np.int64)
    seen = texture_at_corners(m).astype(np.int64)
    shows = (np.abs(seen - want) <= 6).all(axis=1)
    return int(sure.sum()), int(at_most.sum()), int((sure & ~shows).sum())


def depth_over(result, analysis: SketchAnalysis, recipe: Recipe, cols: tuple[float, float], rows: tuple[float, float]) -> tuple[int, float]:
    """The model's depth over a stretch of the drawing (G16): (number of
    surface points found, their Z extent in millimetres) among the points of
    the surface whose spot lies in the stretch - ``cols`` and ``rows`` are
    (from, to) in working pixels.  Every triangle that reaches into the
    stretch is sampled densely (corners, edges and inside), so a surface made
    of a few big triangles is measured as well as a fine one."""
    m = result.mesh
    col, row = spots_of(result, analysis, recipe, m.vertices)
    points = np.stack([col, row, m.vertices[:, 2].astype(np.float64)], axis=1)[m.faces]  # (M, 3, 3)
    lo, hi = points.min(axis=1), points.max(axis=1)
    touching = (hi[:, 0] >= cols[0]) & (lo[:, 0] <= cols[1]) & (hi[:, 1] >= rows[0]) & (lo[:, 1] <= rows[1])
    points = points[touching]
    if points.shape[0] == 0:
        return 0, 0.0
    flat = points[:, :, :2]
    edges = np.stack([flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 1], flat[:, 0] - flat[:, 2]], axis=1)
    longest = np.sqrt((edges**2).sum(axis=2)).max(axis=1)
    cuts = np.clip(np.ceil(longest / SAMPLE_SPACING), 1, 4096).astype(np.int64)
    coarse = cuts > 16
    cuts[coarse] = 2 ** np.ceil(np.log2(cuts[coarse])).astype(np.int64)  # few distinct sizes
    count, z_lo, z_hi = 0, np.inf, -np.inf
    for k in np.unique(cuts).tolist():
        weights = _lattice(int(k))
        group = points[cuts == k]
        chunk = max(1, 300_000 // weights.shape[0])
        for start in range(0, group.shape[0], chunk):
            samples = np.einsum("pk,nkd->npd", weights, group[start : start + chunk]).reshape(-1, 3)
            there = (samples[:, 0] >= cols[0]) & (samples[:, 0] <= cols[1]) & (samples[:, 1] >= rows[0]) & (samples[:, 1] <= rows[1])
            if there.any():
                count += int(there.sum())
                z_lo, z_hi = min(z_lo, float(samples[there, 2].min())), max(z_hi, float(samples[there, 2].max()))
    return (count, z_hi - z_lo) if count else (0, 0.0)


# --------------------------------------------------------------------------
# The contract's guarantees as assertions
# --------------------------------------------------------------------------
def check_types(result) -> None:
    assert isinstance(result, ShapeResult), f"build must return a ShapeResult, got {type(result).__name__}"
    assert isinstance(result.mesh, Mesh)
    assert isinstance(result.stats, ShapeStats)
    assert isinstance(result.warnings, tuple)
    assert all(isinstance(w, str) for w in result.warnings)
    m = result.mesh
    assert m.vertices.dtype == np.float32 and m.vertices.ndim == 2 and m.vertices.shape[1] == 3
    assert m.faces.dtype == np.int32 and m.faces.ndim == 2 and m.faces.shape[1] == 3
    assert m.colors.dtype == np.uint8 and m.colors.shape == m.vertices.shape
    assert np.isfinite(m.vertices).all()
    for array in (m.vertices, m.faces, m.colors, m.corner_uvs, m.texture):
        assert array is None or not array.flags.writeable


def check_G1(result) -> None:
    """G1 CLOSED AND WATERTIGHT: every edge (a pair of vertex NUMBERS) is
    shared by exactly two triangles, and stats.watertight is True."""
    m = result.mesh
    counts = _measured(m, "edges/index", lambda: edge_use_counts(m.faces))
    assert counts.size > 0, "G1: the mesh has no surface at all"
    wrong = int((counts != 2).sum())
    assert wrong == 0, (
        f"G1: {wrong} of {counts.size} edges are not shared by exactly two triangles "
        f"(an edge is used by {sorted(set(counts[counts != 2].tolist()))[:6]} triangles)"
    )
    assert result.stats.watertight is True, "G1: stats.watertight must be True"


def check_G2(result) -> None:
    """G2 RIGHT WAY OUT."""
    m = result.mesh
    volume = signed_volume(m.vertices, m.faces)
    stated = result.stats.volume_mm3
    assert volume > 0, f"G2: signed volume is {volume}, the surface is inside out or flat"
    assert stated > 0, f"G2: stats.volume_mm3 must be positive, got {stated}"
    assert abs(volume - stated) <= 0.01 * max(volume, stated), (
        f"G2: stats.volume_mm3 = {stated} but the triangles enclose {volume}"
    )


def has_main_body(analysis: SketchAnalysis, recipe: Recipe) -> bool:
    """True when the recipe certainly leaves a region for the main body: a
    non-skipped region that no INFLATE / LATHE / SLAB part claims and that does
    not travel with such a part either (``Region.inside``)."""
    owners = region_owners(analysis, recipe)

    def goes_with_a_part(region, seen=()) -> bool:
        part = owners.get(region.id)
        if part is not None and part.build in GEOMETRY_BUILDS:
            return True
        if part is not None and part.build is Build.SKIP:
            return False
        if region.inside is None or region.inside in seen:
            return False
        return goes_with_a_part(analysis.region(region.inside), seen + (region.id,))

    for region in analysis.regions:
        part = owners.get(region.id)
        if part is not None and part.build is Build.SKIP:
            continue
        if not goes_with_a_part(region):
            return True
    return False


def base_drawing_straddles_x0(analysis: SketchAnalysis, recipe: Recipe) -> bool:
    """For a piece with items stacked on it: True when non-skipped regions of
    the BASE drawing (``layer`` 0) lie clearly on both sides of the middle of
    ``base_box`` - "something of the base drawing is left", read so that a
    hand-made analysis whose base box lies somewhere else promises nothing."""
    c0, _, c1, _ = analysis.base_box
    middle = (c0 + c1 + 1) / 2.0
    gone = skipped_ids(analysis, recipe)
    ids = [r.id for r in analysis.regions if r.layer == 0 and r.id not in gone]
    if not ids:
        return False
    cols = np.nonzero(np.isin(np.asarray(analysis.labels), ids).any(axis=0))[0]
    return bool(cols.min() + 1 <= middle - 2 and cols.max() >= middle + 2)


def top_is_thin(analysis: SketchAnalysis, recipe: Recipe, grid_px: float) -> bool:
    """True when the very top of the drawing (of its non-skipped regions) is a
    feature too thin for a building grid of ``grid_px`` working pixels: no
    part of the drawing that is more than two grid spacings thick reaches up
    to within one grid spacing of the top row.  When in doubt the answer is
    True (the contract then allows a little more)."""
    live = live_mask(analysis, recipe)
    reach = max(1.0, float(grid_px))
    h, w = live.shape
    padded = np.zeros((h + 2, w + 2), dtype=bool)
    padded[1:-1, 1:-1] = live
    core = live & (distance_to(~padded)[1:-1, 1:-1] > reach)  # pixels more than a grid spacing inside the drawing
    if not core.any():
        return True
    thick_rows = np.nonzero(dilate_disc(core, reach).any(axis=1))[0]
    return bool(thick_rows.min() > live_box(analysis, recipe)[1] + reach)


def check_G3(result, recipe: Recipe, analysis: SketchAnalysis | None = None) -> None:
    """G3 PLACED AND SIZED.  The Z-span is promised "whenever it has a main
    body or a stand"; without ``analysis`` the caller vouches for that.  The
    X-span of a piece with items stacked on it is promised "only while
    something of the base drawing is left" (a stand spans X = 0 by G8).

    The height is H within 1 %.  One allowance, from the contract's words on
    the spot in front of a point: "A thin feature at the very top is thickened
    by G17 and may reach a fraction of a grid spacing above H" - so when the
    top of the drawing is thin (:func:`top_is_thin`) the piece may be up to
    one grid spacing taller."""
    h = recipe.tuning.height_mm
    (x0, y0, z0), (x1, y1, z1) = result.mesh.bounds
    assert abs(y0) <= 0.01 * h, f"G3: lowest point is at Y = {y0}, expected 0 (H = {h})"
    tall = float(y1 - y0)
    assert tall >= 0.99 * h, f"G3: height is {tall}, expected {h}"
    if tall > 1.01 * h:
        grid = float(result.stats.voxel_mm)
        thin = analysis is not None and top_is_thin(analysis, recipe, grid / float(result.stats.pixel_mm))
        assert thin and tall <= 1.01 * h + grid, (
            f"G3: height is {tall}, expected {h} within 1 %"
            + (f" (plus at most one grid spacing, {grid:.3f} mm, for the thin feature at the top)" if thin else "")
        )
    if (
        analysis is None
        or not analysis.layer_boxes
        or recipe.base is not BaseShape.NONE
        or base_drawing_straddles_x0(analysis, recipe)
    ):
        assert x0 < 0 < x1, f"G3: the model must span X = 0, got X from {x0} to {x1}"
    if analysis is None or recipe.base is not BaseShape.NONE or has_main_body(analysis, recipe):
        assert z0 < 0 < z1, f"G3: the model must span Z = 0, got Z from {z0} to {z1}"


def check_G4(result, analysis: SketchAnalysis, recipe: Recipe) -> None:
    """G4 COLOURS COME FROM THE DRAWING."""
    used = colour_set(result.mesh)
    stray = used - allowed_colours(analysis, recipe)
    assert not stray, f"G4: vertex colours {sorted(stray)} are neither a non-skipped region colour nor the stand colour"
    if not recipe.tuning.paint_outlines and has_live_fill(analysis, recipe):
        hit = used & colours_only_of(analysis, recipe, {RegionKind.OUTLINE})
        assert not hit, f"G4: paint_outlines is False but outline-only colours {sorted(hit)} were used"


def check_G8(result, analysis: SketchAnalysis, recipe: Recipe) -> None:
    """G8 THE STAND, the parts that hold for every result with a stand: the
    model is at least 1.9 * R wide and deep, and no vertex lying more than two
    grid spacings below the stand's top is further out than R plus one grid
    spacing."""
    if recipe.base is BaseShape.NONE:
        return
    m = result.mesh
    r = stand_half_width(result, analysis, recipe)
    width, _, depth = m.size
    assert width >= 1.9 * r * (1.0 - 1e-4), f"G8: X size {width:.4f} mm, need at least 1.9 * R = {1.9 * r:.4f}"
    assert depth >= 1.9 * r * (1.0 - 1e-4), f"G8: Z size {depth:.4f} mm, need at least 1.9 * R = {1.9 * r:.4f}"
    grid = result.stats.voxel_mm
    low = m.vertices[:, 1] < stand_height(recipe) - 2.0 * grid
    if low.any():
        limit = (r + grid) * (1.0 + 1e-4)
        reach_x = float(np.abs(m.vertices[low, 0]).max())
        reach_z = float(np.abs(m.vertices[low, 2]).max())
        assert reach_x <= limit, f"G8: the stand reaches |X| = {reach_x:.4f} mm, at most R + one grid spacing = {limit:.4f}"
        assert reach_z <= limit, f"G8: the stand reaches |Z| = {reach_z:.4f} mm, at most R + one grid spacing = {limit:.4f}"


def banned_near_a_fill(result, analysis: SketchAnalysis, recipe: Recipe, chosen) -> tuple[int, set]:
    """Of the ``chosen`` vertices (a boolean mask), those that carry a colour
    belonging only to DETAIL / OUTLINE regions although a FILL region is NEAR
    their spot: a pixel of a non-skipped FILL region within N working pixels
    (G13), less the three pixels the spot mapping may be off by.  Returns
    (how many, their colours)."""
    banned = colours_only_of(analysis, recipe, {RegionKind.DETAIL, RegionKind.OUTLINE})
    chosen = np.asarray(chosen, dtype=bool)
    if not banned or not chosen.any():
        return 0, set()
    m = result.mesh
    carries = np.zeros(m.vertex_count, dtype=bool)
    for colour in banned:
        carries |= has_colour(m, colour)
    suspects = np.nonzero(chosen & carries)[0]
    if suspects.size == 0:
        return 0, set()
    col, row = spots_of(result, analysis, recipe, m.vertices[suspects])
    distance = distance_to_points(col, row, _pixel_centres(fill_mask(analysis, recipe)))
    bad = suspects[distance <= near_radius(analysis, recipe) - SPOT_SLACK]
    return int(bad.size), (_colours_of(m.colors[bad]) if bad.size else set())


def check_G9_plain(result, analysis: SketchAnalysis, recipe: Recipe) -> None:
    """G9, PLAIN back with no separately built parts: vertices more than two
    steps behind Z = 0 never carry a detail/outline-only colour when a FILL
    region is near."""
    if recipe.back is not BackMode.PLAIN or has_separate_parts(analysis, recipe):
        return
    if not has_live_fill(analysis, recipe):
        return  # the contract's exemption: nothing to substitute
    m = result.mesh
    behind = m.vertices[:, 2] < -2.0 * step_mm(result, recipe)
    count, colours = banned_near_a_fill(result, analysis, recipe, behind)
    assert count == 0, (
        f"G9: back is PLAIN but {count} vertices more than two steps behind Z = 0, with a FILL region near, "
        f"carry detail/outline-only colours {sorted(colours)}"
    )


def check_G11(result) -> None:
    """G11 STATS ARE TRUE (volume is covered by G2).  Pieces are counted by
    vertex NUMBER: triangles sharing a vertex number belong together."""
    m, s = result.mesh, result.stats
    assert s.vertex_count == m.vertex_count, f"G11: stats.vertex_count {s.vertex_count} != {m.vertex_count}"
    assert s.face_count == m.face_count, f"G11: stats.face_count {s.face_count} != {m.face_count}"
    for axis, got, want in zip("XYZ", s.size_mm, m.size):
        assert abs(got - want) <= 1e-3 * max(1.0, abs(want)), f"G11: stats.size_mm {axis} = {got}, mesh says {want}"
    pieces = _measured(m, "pieces/point/index", lambda: components_by_point(m.faces))
    assert s.components == pieces, f"G11: stats.components = {s.components}, the mesh has {pieces}"
    two_everywhere = bool((_measured(m, "edges/index", lambda: edge_use_counts(m.faces)) == 2).all())
    assert s.watertight == two_everywhere, f"G11: stats.watertight = {s.watertight}, the mesh says {two_everywhere}"
    assert s.voxel_mm > 0 and s.pixel_mm > 0


def on_its_own(result, analysis: SketchAnalysis, recipe: Recipe) -> np.ndarray:
    """Boolean mask over the vertices: those above the stand whose spot is,
    for certain, more than 2 * N working pixels from every pixel of a
    non-skipped FILL region (G13: a stroke standing ON ITS OWN)."""
    m = result.mesh
    limit = 2.0 * near_radius(analysis, recipe) + SPOT_SLACK + 1.5  # 1.5: a spot is looked up by its pixel
    fill = fill_mask(analysis, recipe)
    h, w = fill.shape
    pad = int(np.ceil(limit)) + 2
    padded = np.zeros((h + 2 * pad, w + 2 * pad), dtype=bool)
    padded[pad : pad + h, pad : pad + w] = fill
    field = distance_to(padded)
    col, row = spots_of(result, analysis, recipe, m.vertices)
    ci = np.clip(np.floor(col).astype(np.int64) + pad, 0, w + 2 * pad - 1)
    ri = np.clip(np.floor(row).astype(np.int64) + pad, 0, h + 2 * pad - 1)
    alone = field[ri, ci] > limit
    if recipe.base is not BaseShape.NONE:
        clear = stand_height(recipe) + 2.0 * result.stats.voxel_mm + SPOT_SLACK * result.stats.pixel_mm
        alone &= m.vertices[:, 1] > clear
    return alone


def check_G13_alone(result, analysis: SketchAnalysis, recipe: Recipe) -> None:
    """G13, second half: "a vertex whose spot is more than 2 * N from every
    pixel of a non-skipped FILL region carries the colour of the non-skipped
    region nearest to its spot" - on the front, the rim and the back, PLAIN
    included.  (Because the spot is only accurate to about three pixels, the
    colour of any region about as near as the nearest one is accepted; and
    with ``paint_outlines`` False an outline-only colour gives way to a FILL
    colour, as G4 says.)"""
    live = live_regions(analysis, recipe)
    if all(r.kind is RegionKind.FILL for r in live) or not has_live_fill(analysis, recipe):
        return
    who = np.nonzero(on_its_own(result, analysis, recipe))[0]
    if who.size == 0:
        return
    m = result.mesh
    lab = np.asarray(analysis.labels)
    budget = 40_000_000 // max(1, int(np.count_nonzero(lab)))
    if who.size > budget:  # keep the check quick on huge models: every k-th vertex
        who = who[:: int(np.ceil(who.size / budget))]
    col, row = spots_of(result, analysis, recipe, m.vertices[who])
    per_region = {r.id: distance_to_points(col, row, _pixel_centres(lab == r.id)) for r in live}
    nearest = np.minimum.reduce(list(per_region.values()))
    replaced = set() if recipe.tuning.paint_outlines else colours_only_of(analysis, recipe, {RegionKind.OUTLINE})
    fill_colours = [tuple(r.color) for r in live if r.kind is RegionKind.FILL]
    mine = m.colors[who]
    fine = np.zeros(who.size, dtype=bool)
    for r in live:
        about_as_near = per_region[r.id] <= nearest + 2.0 * SPOT_SLACK + 1.0
        wanted = fill_colours if tuple(r.color) in replaced else [tuple(r.color)]
        for colour in wanted:
            fine |= about_as_near & (mine == np.asarray(colour, dtype=np.uint8)).all(axis=1)
    wrong = who[~fine]
    assert wrong.size == 0, (
        f"G13: {wrong.size} vertices whose spot is more than 2 * N from every FILL pixel do not carry the colour of "
        f"the region nearest to their spot - a stroke on its own must keep its drawn colour all the way round "
        f"(they carry {sorted(_colours_of(m.colors[wrong]))[:4]})"
    )


def check_G13(result, analysis: SketchAnalysis, recipe: Recipe) -> None:
    """G13 NO DARK RIM - BUT A STROKE ON ITS OWN KEEPS ITS COLOUR.  With no
    separately built parts: a side-on vertex (|n_z| < 0.25) never carries a
    colour that belongs only to OUTLINE or DETAIL regions when a FILL region
    is NEAR its spot; and a vertex far from every FILL pixel keeps the drawn
    colour.  Between N and 2 * N nothing is asserted."""
    if has_separate_parts(analysis, recipe) or not has_live_fill(analysis, recipe):
        return
    m = result.mesh
    normals, defined = _measured(m, "normals", lambda: vertex_normals(m.vertices, m.faces))
    side_on = defined & (np.abs(normals[:, 2]) < 0.25 - 1e-6)
    count, colours = banned_near_a_fill(result, analysis, recipe, side_on)
    assert count == 0, (
        f"G13: {count} side-on vertices (|n_z| < 0.25) with a FILL region near carry outline/detail-only colours "
        f"{sorted(colours)}"
    )
    check_G13_alone(result, analysis, recipe)


def check_G14(result, analysis: SketchAnalysis, recipe: Recipe) -> None:
    """G14 THE TEXTURE SHOWS THE PLAYER'S OWN DRAWING: case (a) flat colours
    or case (b) the picture, whichever applies."""
    m = result.mesh
    side = recipe.tuning.texture_size
    assert m.has_texture and m.texture is not None and m.corner_uvs is not None, "G14: the mesh must carry a texture and UVs"
    assert m.texture.shape == (side, side, 3), f"G14: texture is {m.texture.shape}, expected ({side}, {side}, 3)"
    assert m.texture.dtype == np.uint8
    assert m.corner_uvs.shape == (m.face_count, 3, 2) and m.corner_uvs.dtype == np.float32
    if texture_case(analysis, recipe) == "flat":
        check_G14_flat(result, analysis, recipe)
    else:
        check_G14_picture(result, analysis, recipe)


def check_G14_flat(result, analysis: SketchAnalysis, recipe: Recipe) -> None:
    """G14 (a) FLAT COLOURS: every triangle corner shows a colour G4 allows,
    and (for drawings with a filled circle of radius 6 steps) at least 70 % of
    the corners show their vertex colour."""
    m = result.mesh
    seen = texture_at_corners(m)
    used = _colours_of(seen)
    stray = used - allowed_colours(analysis, recipe)
    assert not stray, f"G14: the texture shows colours {sorted(stray)[:6]} at triangle corners that G4 does not allow"
    if not recipe.tuning.paint_outlines and has_live_fill(analysis, recipe):
        hit = used & colours_only_of(analysis, recipe, {RegionKind.OUTLINE})
        assert not hit, f"G14: paint_outlines is False but the texture uses outline-only colours {sorted(hit)}"
    if contains_filled_circle(analysis, recipe, 6.0 * recipe.tuning.mesh_step):
        same = (seen == m.colors[m.faces.reshape(-1)]).all(axis=1)
        share = float(same.mean())
        assert share >= 0.70, f"G14: only {share:.0%} of the triangle corners have their vertex colour in the texture (need 70 %)"


def check_G14_picture(result, analysis: SketchAnalysis, recipe: Recipe) -> None:
    """G14 (b) THE PICTURE.  The "Checked as" sentence (see
    :func:`picture_score`) for the front, and for the back under MIRROR; every
    side-on corner shows a colour G4 allows; and, from the rule's own text,
    the back under PLAIN and the stand keep the flat colours."""
    m = result.mesh
    seen = texture_at_corners(m)
    allowed = allowed_colours(analysis, recipe)
    vertex_nz, triangle_nz, known = corner_facing(m)  # a corner counts when both readings of "its n_z" agree

    def stray(chosen) -> set:
        return (_colours_of(seen[chosen]) - allowed) if chosen.any() else set()

    odd = stray(known & (np.abs(vertex_nz) < 0.25 - 1e-6) & (np.abs(triangle_nz) < 0.25 - 1e-6))
    assert not odd, f"G14 (b): side-on corners (|n_z| < 0.25) show colours G4 does not allow: {sorted(odd)[:6]}"
    if recipe.back is BackMode.PLAIN:
        odd = stray(known & (vertex_nz <= -0.5 - 1e-6) & (triangle_nz <= -0.5 - 1e-6))
        assert not odd, f"G14 (b): the back is PLAIN but corners facing away (n_z <= -0.5) show {sorted(odd)[:6]}, not flat colours"
    if recipe.base is not BaseShape.NONE:
        low = m.vertices[:, 1] < stand_height(recipe) - 2.0 * result.stats.voxel_mm
        odd = stray(np.repeat(low[m.faces].all(axis=1), 3))
        assert not odd, f"G14 (b): the stand shows {sorted(odd)[:6]}, not flat colours"
    for facing in (1, -1) if recipe.back is BackMode.MIRROR else (1,):
        sure, at_most, wrong = picture_score(result, analysis, recipe, facing)
        side_name = "front (n_z >= 0.5)" if facing > 0 else "MIRROR back (n_z <= -0.5)"
        assert wrong <= 0.10 * at_most, (
            f"G14 (b): on the {side_name}, {wrong} of about {at_most} triangle corners whose spot lies well inside an "
            f"area of one flat picture colour do not show that colour - at least 90 % must"
        )


def check_G15_pixel_size(result, analysis: SketchAnalysis, recipe: Recipe) -> None:
    """G15, first point: ``stats.pixel_mm * D`` equals H minus the height of
    the stand within 5 %, D = height in working pixels of the bounding box of
    the non-skipped regions."""
    s, t = result.stats, recipe.tuning
    _, rows = live_bbox_px(analysis, recipe)
    drawing_mm = t.height_mm - stand_height(recipe)
    assert abs(s.pixel_mm * rows - drawing_mm) <= 0.05 * drawing_mm, (
        f"G15: pixel_mm * D = {s.pixel_mm:.4f} * {rows} = {s.pixel_mm * rows:.4f} mm, "
        f"expected H minus the stand = {drawing_mm:.4f} within 5 %"
    )


def check_G15_grid(result, analysis: SketchAnalysis, recipe: Recipe) -> None:
    """G15, the grid spacing, with L = the LONGER side of the box of the
    non-skipped regions: never above one step; exactly one step when L is at
    least 32 * mesh_step; for smaller drawings at most ``pixel_mm * L / 32``
    (within 5 %) and at least half of that."""
    s, t = result.stats, recipe.tuning
    longer = max(live_bbox_px(analysis, recipe))
    step = t.mesh_step * s.pixel_mm
    asked = step if longer >= 32 * t.mesh_step else s.pixel_mm * longer / 32.0
    slack = 1.01 if longer >= 32 * t.mesh_step else 1.05
    if s.voxel_mm > slack * asked:
        # the one exception: "if the model would exceed the size limits of contracts/mesh.py the grid is made
        # coarser until it fits, and a warning says so" - so there is a warning and the model is a big one
        big = result.mesh.face_count >= MAX_FACES // 64 or result.mesh.vertex_count >= MAX_VERTICES // 64
        assert result.warnings and big, (
            f"G15: voxel_mm = {s.voxel_mm:.5f} mm is coarser than the grid this drawing must get ({asked:.5f} mm: "
            f"longer side {longer} pixels, mesh_step {t.mesh_step}, pixel_mm {s.pixel_mm:.5f}) and the model is "
            f"nowhere near the size limits ({result.mesh.face_count} triangles, warnings {list(result.warnings)[:2]})"
        )
        return
    if longer >= 32 * t.mesh_step:
        assert abs(s.voxel_mm - step) <= 0.01 * step, (
            f"G15: the drawing's longer side is {longer} pixels (>= 32 * mesh_step), so voxel_mm must be one step "
            f"({step}), got {s.voxel_mm}"
        )
    else:
        assert s.voxel_mm >= 0.5 * 0.95 * asked, (
            f"G15: the drawing's longer side is {longer} pixels (< 32 * mesh_step), so voxel_mm must be at least half "
            f"of pixel_mm * L / 32 = {asked:.5f} mm, got {s.voxel_mm:.5f}"
        )


def check_G15(result, analysis: SketchAnalysis, recipe: Recipe) -> None:
    """G15 THE GRID."""
    check_G15_pixel_size(result, analysis, recipe)
    check_G15_grid(result, analysis, recipe)


def check_G17(result, analysis: SketchAnalysis, recipe: Recipe) -> None:
    """G17 NOTHING DRAWN IS LOST, the "Checked as" sentence: seen from the
    front, every pixel of a non-skipped region has model surface within 2
    steps of its spot (some point of some triangle whose spot is that near);
    for what is spun (LATHE) every ROW that holds one of its pixels has model
    surface within 2 steps of that row's height.

    A pixel is reported only when no point of the surface comes within
    ``2 * mesh_step + 1.45`` working pixels of it: the 1.45 covers the two
    ways of reading "spot" (the exact place, or the pixel holding it) and the
    quarter pixel between the samples taken on each triangle."""
    step = int(recipe.tuning.mesh_step)
    reach = 2.0 * step + 1.45
    pad = int(np.ceil(reach)) + 1
    lab = np.asarray(analysis.labels)
    h, w = lab.shape
    cover = surface_cells(result, analysis, recipe, (-pad, -pad, w - 1 + pad, h - 1 + pad))
    by_pixel, by_row = promise_masks(result, analysis, recipe)
    if by_pixel.any():
        near = dilate_disc(cover, reach)[pad : pad + h, pad : pad + w]
        lost = by_pixel & ~near
        if lost.any():
            rows, cols = np.nonzero(lost)
            assert False, (
                f"G17: {int(lost.sum())} drawn pixels of non-skipped regions have no model surface within 2 steps of "
                f"their spot, for example row {int(rows[0])}, column {int(cols[0])} (region {int(lab[rows[0], cols[0]])}); "
                f"regions affected: {sorted(set(lab[lost].tolist()))[:8]}"
            )
    if by_row.any():
        rows_with_surface = np.nonzero(cover.any(axis=1))[0] - pad
        wanted = np.nonzero(by_row.any(axis=1))[0]
        if rows_with_surface.size == 0:
            gap = np.full(wanted.size, np.inf)
        else:
            gap = np.abs(wanted[:, None] - rows_with_surface[None, :]).min(axis=1)
        lost_rows = wanted[gap > 2 * step + 1]
        assert lost_rows.size == 0, (
            f"G17: {lost_rows.size} rows of the drawing that hold pixels of a spun (LATHE) body or part have no model "
            f"surface within 2 steps of their height, for example row {int(lost_rows[0]) if lost_rows.size else '-'}"
        )


def check_all_but_pixel_size(result, analysis: SketchAnalysis, recipe: Recipe | None = None) -> None:
    """Every guarantee of ``check_all`` except G15's first point (the size of
    a working pixel), so that a slip in that one number cannot hide another
    rule."""
    recipe = Recipe() if recipe is None else recipe
    check_types(result)
    check_G1(result)
    check_G2(result)
    check_G3(result, recipe, analysis)
    check_G4(result, analysis, recipe)
    check_G8(result, analysis, recipe)
    check_G9_plain(result, analysis, recipe)
    check_G11(result)
    check_G13(result, analysis, recipe)
    check_G14(result, analysis, recipe)
    check_G15_grid(result, analysis, recipe)
    check_parts_built(result, recipe)
    check_G17(result, analysis, recipe)


def check_parts_built(result, recipe: Recipe) -> None:
    """stats.parts_built: names of separately built parts, in recipe order."""
    names = [p.name for p in recipe.parts if p.build in GEOMETRY_BUILDS]
    position = 0
    for name in result.stats.parts_built:
        assert name in names[position:], (
            f"stats.parts_built = {result.stats.parts_built} is not the recipe's separately built parts "
            f"{names} in recipe order"
        )
        position = names.index(name, position) + 1


def check_all(result, analysis: SketchAnalysis, recipe: Recipe | None = None) -> None:
    """Everything the contract promises for EVERY result."""
    recipe = Recipe() if recipe is None else recipe
    check_types(result)
    check_G1(result)
    check_G2(result)
    check_G3(result, recipe, analysis)
    check_G4(result, analysis, recipe)
    check_G8(result, analysis, recipe)
    check_G9_plain(result, analysis, recipe)
    check_G11(result)
    check_G13(result, analysis, recipe)
    check_G14(result, analysis, recipe)
    check_G15_grid(result, analysis, recipe)
    check_parts_built(result, recipe)
    check_G17(result, analysis, recipe)
    check_G15_pixel_size(result, analysis, recipe)  # last, so that it never hides another rule


def small_tuning(**changes) -> Tuning:
    """The tuning most tests use: the finest grid (``mesh_step`` 1, so one
    STEP is one working pixel) and the smallest texture (256), unless told
    otherwise.  The contract's own defaults are tested with ``recipe=None``."""
    return Tuning(**{"mesh_step": 1, "texture_size": 256, **changes})


def small_recipe(**changes) -> Recipe:
    """A Recipe whose tuning defaults to :func:`small_tuning`."""
    changes.setdefault("tuning", small_tuning())
    return Recipe(**changes)


# --------------------------------------------------------------------------
# Drawing label maps
# --------------------------------------------------------------------------
def disc_mask(height: int, width: int, cx: float, cy: float, r: float) -> np.ndarray:
    """A filled circle: every pixel within r (and a bit) of the centre, so it
    certainly contains "a filled circle of radius r"."""
    yy, xx = np.mgrid[0:height, 0:width]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r + r


def ellipse_mask(height: int, width: int, cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    return ((xx - cx) / (rx + 0.5)) ** 2 + ((yy - cy) / (ry + 0.5)) ** 2 <= 1.0


def compact(labels: np.ndarray) -> np.ndarray:
    """Re-number the ids so they run 1..N with no gaps (0 stays background)."""
    lab = np.asarray(labels)
    values = np.unique(lab)
    values = values[values != 0]
    out = np.zeros(lab.shape, dtype=np.uint8)
    for new, old in enumerate(values.tolist(), start=1):
        out[lab == old] = new
    return out


def make(labels, colors, kinds=None, **more) -> SketchAnalysis:
    """``SketchAnalysis.from_labels``; ``more`` may give ``picture``,
    ``layers``, ``layer_boxes`` and ``base_ids``."""
    return SketchAnalysis.from_labels(labels, colors, kinds, **more)


def remake(analysis: SketchAnalysis, **changes) -> SketchAnalysis:
    """The same drawing made afresh through ``from_labels`` with something
    changed: ``picture=``, ``layers=``, ``layer_boxes=``, ``colors=``, ..."""
    given = dict(
        labels=analysis.labels,
        colors=[tuple(r.color) for r in analysis.regions],
        kinds=[r.kind for r in analysis.regions],
        background_color=analysis.background_color,
        warnings=analysis.warnings,
        layers=[r.layer for r in analysis.regions],
        picture=analysis.picture,
        layer_boxes=analysis.layer_boxes,
        base_ids=analysis.base_ids,
    )
    given.update(changes)
    return SketchAnalysis.from_labels(given.pop("labels"), given.pop("colors"), given.pop("kinds"), **given)


def paint_picture(
    height: int,
    width: int,
    pattern: str,
    scale: int = 1,
    colours=PICTURE_COLOURS,
    at: tuple[float, float] | None = None,
    block: int = 16,
) -> np.ndarray:
    """A "player's own picture" for a ``height`` x ``width`` raster, made of
    big areas of one flat colour each: uint8, (height * scale, width * scale,
    3).  ``pattern``:

    * ``"one"``        one colour everywhere
    * ``"left-right"`` two halves, split at column ``at[0]``
    * ``"top-bottom"`` two halves, split at row ``at[1]``
    * ``"quarters"``   four quarters meeting at ``at`` = (column, row)
    * ``"blocks"``     squares of ``block`` working pixels in four colours

    ``at`` is in working pixels (the middle of the raster when left out) and
    may fall inside a working pixel when ``scale`` is above 1."""
    yy, xx = np.mgrid[0 : height * scale, 0 : width * scale]
    x, y = (xx + 0.5) / scale, (yy + 0.5) / scale  # centres of the picture pixels, in working pixels
    split_x, split_y = (width / 2.0, height / 2.0) if at is None else at
    if pattern == "one":
        index = np.zeros_like(xx)
    elif pattern == "left-right":
        index = (x >= split_x).astype(np.int64)
    elif pattern == "top-bottom":
        index = (y >= split_y).astype(np.int64)
    elif pattern == "quarters":
        index = (x >= split_x).astype(np.int64) + 2 * (y >= split_y).astype(np.int64)
    elif pattern == "blocks":
        index = (x // block).astype(np.int64) % 2 + 2 * ((y // block).astype(np.int64) % 2)
    else:
        raise ValueError(pattern)
    return np.asarray(colours, dtype=np.uint8)[index]


def with_picture(analysis: SketchAnalysis, pattern: str = "quarters", scale: int = 1, **more) -> SketchAnalysis:
    """The same drawing carrying a picture whose colours deliberately differ
    from the region colours (see :func:`paint_picture`)."""
    h, w = np.asarray(analysis.labels).shape
    return remake(analysis, picture=paint_picture(h, w, pattern, scale, **more))


def a_disc(r: int = 8, margin: int = 2, color=RED, dx: int = 0, dy: int = 0, size=None) -> SketchAnalysis:
    """One filled circle of radius r (diameter 2r + 1 pixels)."""
    side = 2 * r + 1 + 2 * margin
    h, w = (side, side) if size is None else size
    cx, cy = (w - 1) / 2 + dx, (h - 1) / 2 + dy
    lab = np.zeros((h, w), dtype=np.uint8)
    lab[disc_mask(h, w, cx, cy, r)] = 1
    return make(lab, [color])


def a_rect(w: int = 14, h: int = 20, margin: int = 2, color=BLUE) -> SketchAnalysis:
    lab = np.zeros((h + 2 * margin, w + 2 * margin), dtype=np.uint8)
    lab[margin : margin + h, margin : margin + w] = 1
    return make(lab, [color])


def a_tall_bar() -> SketchAnalysis:
    """8 pixels wide, 32 tall: so narrow that the stand's 0.18 * H rule decides."""
    return a_rect(w=8, h=32, margin=2, color=GREEN)


def a_wide_ellipse() -> SketchAnalysis:
    """31 pixels wide, 13 tall: the stand's width follows the drawing's width."""
    h, w = 17, 35
    lab = np.zeros((h, w), dtype=np.uint8)
    lab[ellipse_mask(h, w, 17, 8, 15, 6)] = 1
    return make(lab, [ORANGE])


def a_gingerbread() -> SketchAnalysis:
    """Head, round belly, arms and two legs - one colour."""
    h, w = 40, 34
    lab = np.zeros((h, w), dtype=np.uint8)
    lab[disc_mask(h, w, 16.5, 8, 6)] = 1
    lab[ellipse_mask(h, w, 16.5, 22, 8, 9)] = 1
    lab[16:20, 3:31] = 1
    lab[28:38, 9:14] = 1
    lab[28:38, 20:25] = 1
    return make(lab, [ORANGE])


def a_pawn() -> SketchAnalysis:
    """A chess-pawn outline, the same left and right of its centre column."""
    h, w = 36, 27
    lab = np.zeros((h, w), dtype=np.uint8)
    centre = 13
    lab[disc_mask(h, w, centre, 7, 5)] = 1
    for row in range(12, 17):
        lab[row, centre - 2 : centre + 3] = 1
    for row in range(17, 31):
        half = 3 + (row - 17) * 5 // 13
        lab[row, centre - half : centre + half + 1] = 1
    lab[31:34, centre - 10 : centre + 11] = 1
    return make(lab, [WHITE])


def a_winged() -> SketchAnalysis:
    """Green round body (1) with a red block on each side (2 left, 3 right)."""
    h, w = 26, 46
    lab = np.zeros((h, w), dtype=np.uint8)
    lab[6:21, 2:16] = 2
    lab[6:21, 30:44] = 3
    lab[disc_mask(h, w, 22.5, 13, 9)] = 1
    return make(lab, [GREEN, RED, RED])


def a_face() -> SketchAnalysis:
    """Yellow face (1, FILL), blue eye (2, DETAIL), black ring round it (3, OUTLINE)."""
    h = w = 31
    yy, xx = np.mgrid[0:h, 0:w]
    d2 = (xx - 15) ** 2 + (yy - 15) ** 2
    lab = np.zeros((h, w), dtype=np.uint8)
    lab[d2 <= 13 * 13 + 13] = 3
    lab[d2 <= 10.5 * 10.5] = 1
    lab[9:14, 9:14] = 2
    return make(lab, [YELLOW, BLUE, BLACK], [RegionKind.FILL, RegionKind.DETAIL, RegionKind.OUTLINE])


def a_two_blobs() -> SketchAnalysis:
    """Two separate circles side by side, not touching."""
    h, w = 15, 30
    lab = np.zeros((h, w), dtype=np.uint8)
    lab[disc_mask(h, w, 7, 7, 5)] = 1
    lab[disc_mask(h, w, 22, 7, 5)] = 2
    return make(lab, [RED, BLUE])


def a_shadowed() -> SketchAnalysis:
    """Red ball (1) standing on a wide grey ground shadow (2), purple hat (3)."""
    h, w = 30, 34
    lab = np.zeros((h, w), dtype=np.uint8)
    lab[ellipse_mask(h, w, 16.5, 25, 14, 2)] = 2
    lab[disc_mask(h, w, 16.5, 15, 8)] = 1
    lab[3:7, 12:22] = 3
    return make(lab, [RED, GREY, PURPLE])


def a_grid32() -> SketchAnalysis:
    """A filled 16 x 32 block cut into the maximum of 32 regions."""
    h, w = 20, 36
    lab = np.zeros((h, w), dtype=np.uint8)
    for i in range(32):
        row, col = divmod(i, 8)
        lab[2 + 4 * row : 6 + 4 * row, 2 + 4 * col : 6 + 4 * col] = i + 1
    colors = [(10 + 7 * i, 250 - 6 * i, (i * 37) % 256) for i in range(32)]
    return make(lab, colors)


def a_full(side: int = 16) -> SketchAnalysis:
    """Every pixel of the raster is drawing."""
    return make(np.ones((side, side), dtype=np.uint8), [PURPLE])


def a_marker() -> SketchAnalysis:
    """Green body (1), red block at picture-left (2), blue block at
    picture-right (3), white hat on top (4)."""
    h, w = 30, 40
    lab = np.zeros((h, w), dtype=np.uint8)
    lab[8:28, 12:28] = 1
    lab[12:22, 2:12] = 2
    lab[12:22, 28:38] = 3
    lab[2:8, 14:26] = 4
    return make(lab, [GREEN, RED, BLUE, WHITE])


def an_lshape() -> SketchAnalysis:
    """Clearly lopsided: a tall block on the left with a thick arm to the right."""
    h, w = 28, 40
    lab = np.zeros((h, w), dtype=np.uint8)
    lab[2:26, 2:14] = 1
    lab[16:26, 14:38] = 1
    return make(lab, [BLUE])


def a_figure(side: int = 128) -> SketchAnalysis:
    """A multi-region character filling a ``side`` x ``side`` raster with a
    margin: body, head, two wings, two eyes, a belt (the realistic-size case)."""
    s = side / 128.0
    h = w = side
    lab = np.zeros((h, w), dtype=np.uint8)
    lab[ellipse_mask(h, w, 24 * s, 62 * s, 20 * s, 26 * s)] = 3
    lab[ellipse_mask(h, w, 103 * s, 62 * s, 20 * s, 26 * s)] = 4
    lab[ellipse_mask(h, w, 63.5 * s, 78 * s, 30 * s, 42 * s)] = 1
    lab[disc_mask(h, w, 63.5 * s, 28 * s, 22 * s)] = 2
    lab[disc_mask(h, w, 55 * s, 24 * s, 3 * s)] = 5
    lab[disc_mask(h, w, 72 * s, 24 * s, 3 * s)] = 6
    belt = ellipse_mask(h, w, 63.5 * s, 78 * s, 30 * s, 42 * s)
    belt[: int(80 * s)] = False
    belt[int(86 * s) :] = False
    lab[belt] = 7
    lab = compact(lab)
    kinds = [RegionKind.FILL] * 4 + [RegionKind.DETAIL, RegionKind.DETAIL, RegionKind.OUTLINE]
    return make(lab, [GREEN, YELLOW, RED, RED, BLUE, BLUE, BLACK], kinds)


def without_region(analysis: SketchAnalysis, rid: int) -> SketchAnalysis:
    """The same drawing with one region never drawn (ids above it move down)."""
    lab = np.array(analysis.labels, dtype=np.uint8)
    lab[lab == rid] = 0
    lab[lab > rid] -= 1
    keep = [r for r in analysis.regions if r.id != rid]
    return make(lab, [r.color for r in keep], [r.kind for r in keep])


_FACTORIES = {
    "disc3": lambda: a_disc(3),
    "disc4": lambda: a_disc(4),
    "disc6": lambda: a_disc(6),
    "disc8": lambda: a_disc(8),
    "disc10": lambda: a_disc(10),
    "rect": a_rect,
    "tall_bar": a_tall_bar,
    "wide_ellipse": a_wide_ellipse,
    "gingerbread": a_gingerbread,
    "pawn": a_pawn,
    "winged": a_winged,
    "face": a_face,
    "two_blobs": a_two_blobs,
    "shadowed": a_shadowed,
    "grid32": a_grid32,
    "full16": lambda: a_full(16),
    "full8": lambda: a_full(8),
    "marker": a_marker,
    "lshape": an_lshape,
    "figure128": lambda: a_figure(128),
}
_ANALYSES: dict[str, SketchAnalysis] = {}


def analysis(name: str) -> SketchAnalysis:
    """A named drawing from the list above (made once, then shared)."""
    if name not in _ANALYSES:
        _ANALYSES[name] = _FACTORIES[name]()
    return _ANALYSES[name]


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------
@pytest.fixture(scope="session")
def build():
    """The module under test: its one public entry point."""
    from sketch2piece.shape import build as entry_point

    return entry_point


@pytest.fixture(scope="session")
def built(build):
    """``built(analysis, recipe)`` - like ``build`` but remembers results, so
    tests that look at the same model do not pay for it twice."""
    cache: dict = {}

    def cached(an: SketchAnalysis, recipe: Recipe | None = None):
        key = (
            an.labels.shape,
            an.labels.tobytes(),
            tuple((tuple(r.color), r.kind.value, r.layer) for r in an.regions),
            None if an.picture is None else (an.picture.shape, an.picture.tobytes()),
            an.layer_boxes,
            None if recipe is None else recipe.model_dump_json(),
        )
        if key not in cache:
            cache[key] = build(an, recipe)
        return cache[key]

    return cached


@pytest.fixture(scope="session")
def kit():
    """The helper functions of this file, as one namespace."""
    return types.SimpleNamespace(
        RED=RED, GREEN=GREEN, BLUE=BLUE, YELLOW=YELLOW, BLACK=BLACK, WHITE=WHITE,
        ORANGE=ORANGE, PURPLE=PURPLE, GREY=GREY,
        TEAL=TEAL, PINK=PINK, LIME=LIME, NAVY=NAVY, BROWN=BROWN, SKY=SKY,
        PICTURE_COLOURS=PICTURE_COLOURS,
        SPOT_SLACK=SPOT_SLACK,
        GEOMETRY_BUILDS=GEOMETRY_BUILDS,
        live_mask=live_mask,
        live_box=live_box,
        x0_box=x0_box,
        spot_frame=spot_frame,
        spots_of=spots_of,
        distance_to=distance_to,
        dilate_disc=dilate_disc,
        distance_to_points=distance_to_points,
        near_radius=near_radius,
        fill_mask=fill_mask,
        surface_cells=surface_cells,
        promise_masks=promise_masks,
        texture_case=texture_case,
        picture_keys=picture_keys,
        flat_depth=flat_depth,
        picture_score=picture_score,
        depth_over=depth_over,
        banned_near_a_fill=banned_near_a_fill,
        on_its_own=on_its_own,
        check_G13_alone=check_G13_alone,
        check_G14_flat=check_G14_flat,
        check_G14_picture=check_G14_picture,
        check_G17=check_G17,
        base_drawing_straddles_x0=base_drawing_straddles_x0,
        remake=remake,
        paint_picture=paint_picture,
        with_picture=with_picture,
        edge_use_counts=edge_use_counts,
        weld=weld,
        signed_volume=signed_volume,
        components_by_point=components_by_point,
        components_by_edge=components_by_edge,
        component_candidates=component_candidates,
        colour_set=colour_set,
        has_colour=has_colour,
        mesh_bytes=mesh_bytes,
        region_owners=region_owners,
        skipped_ids=skipped_ids,
        stand_colour=stand_colour,
        allowed_colours=allowed_colours,
        check_types=check_types,
        check_G1=check_G1,
        check_G2=check_G2,
        check_G3=check_G3,
        top_is_thin=top_is_thin,
        check_G4=check_G4,
        check_G8=check_G8,
        has_main_body=has_main_body,
        check_G9_plain=check_G9_plain,
        check_G11=check_G11,
        check_G13=check_G13,
        check_G14=check_G14,
        check_G15=check_G15,
        check_G15_pixel_size=check_G15_pixel_size,
        check_G15_grid=check_G15_grid,
        check_all_but_pixel_size=check_all_but_pixel_size,
        live_regions=live_regions,
        live_bbox_px=live_bbox_px,
        stand_height=stand_height,
        stand_half_width=stand_half_width,
        step_mm=step_mm,
        has_separate_parts=has_separate_parts,
        colours_only_of=colours_only_of,
        contains_filled_circle=contains_filled_circle,
        vertex_normals=vertex_normals,
        corner_facing=corner_facing,
        texture_at_corners=texture_at_corners,
        small_tuning=small_tuning,
        small_recipe=small_recipe,
        check_parts_built=check_parts_built,
        check_all=check_all,
        disc_mask=disc_mask,
        ellipse_mask=ellipse_mask,
        compact=compact,
        make=make,
        a_disc=a_disc,
        a_rect=a_rect,
        a_figure=a_figure,
        without_region=without_region,
        analysis=analysis,
    )
