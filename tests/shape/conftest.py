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
"""

from __future__ import annotations

import types

import numpy as np
import pytest

from contracts.mesh import Mesh
from contracts.recipe import DEFAULT_BASE_COLOR, BackMode, BaseShape, Build, Recipe, Tuning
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

GEOMETRY_BUILDS = (Build.INFLATE, Build.LATHE, Build.SLAB)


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


def live_bbox_px(analysis: SketchAnalysis, recipe: Recipe) -> tuple[int, int]:
    """(width, height) in working pixels of the bounding box of the
    non-skipped regions - the W of G8 and the D of G15, before scaling."""
    live = live_regions(analysis, recipe)
    c0, r0 = min(r.bbox[0] for r in live), min(r.bbox[1] for r in live)
    c1, r1 = max(r.bbox[2] for r in live), max(r.bbox[3] for r in live)
    return c1 - c0 + 1, r1 - r0 + 1


def stand_height(recipe: Recipe) -> float:
    """G8: ``tuning.base_height_mm`` or 0.08 * H; 0 with base NONE."""
    if recipe.base is BaseShape.NONE:
        return 0.0
    t = recipe.tuning
    return float(t.base_height_mm) if t.base_height_mm is not None else 0.08 * t.height_mm


def stand_half_width(result, analysis: SketchAnalysis, recipe: Recipe) -> float:
    """G8: R = max(0.5 * base_scale * W, 0.18 * H), W = bounding-box width of
    the non-skipped regions in working pixels times ``stats.pixel_mm``."""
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


def check_G3(result, recipe: Recipe, analysis: SketchAnalysis | None = None) -> None:
    """G3 PLACED AND SIZED.  The Z-span is promised "whenever it has a main
    body or a stand"; without ``analysis`` the caller vouches for that."""
    h = recipe.tuning.height_mm
    (x0, y0, z0), (x1, y1, z1) = result.mesh.bounds
    assert abs(y0) <= 0.01 * h, f"G3: lowest point is at Y = {y0}, expected 0 (H = {h})"
    assert abs((y1 - y0) - h) <= 0.01 * h, f"G3: height is {y1 - y0}, expected {h}"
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


def check_G9_plain(result, analysis: SketchAnalysis, recipe: Recipe) -> None:
    """G9, PLAIN back with no separately built parts: detail/outline-only
    colours never appear more than two steps behind Z = 0."""
    if recipe.back is not BackMode.PLAIN or has_separate_parts(analysis, recipe):
        return
    if not has_live_fill(analysis, recipe):
        return  # the contract's exemption: nothing to substitute
    banned = colours_only_of(analysis, recipe, {RegionKind.DETAIL, RegionKind.OUTLINE})
    if not banned:
        return
    m = result.mesh
    behind = m.vertices[:, 2] < -2.0 * step_mm(result, recipe)
    hit = (_colours_of(m.colors[behind]) if behind.any() else set()) & banned
    assert not hit, f"G9: back is PLAIN but detail/outline-only colours {sorted(hit)} appear behind the body"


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


def check_G13(result, analysis: SketchAnalysis, recipe: Recipe) -> None:
    """G13 NO DARK RIM: with no separately built parts, a side-on vertex
    (|n_z| < 0.25) never carries a colour that belongs only to OUTLINE or
    DETAIL regions."""
    if has_separate_parts(analysis, recipe) or not has_live_fill(analysis, recipe):
        return
    banned = colours_only_of(analysis, recipe, {RegionKind.DETAIL, RegionKind.OUTLINE})
    if not banned:
        return
    m = result.mesh
    normals, defined = _measured(m, "normals", lambda: vertex_normals(m.vertices, m.faces))
    side_on = defined & (np.abs(normals[:, 2]) < 0.25 - 1e-6)
    hit = (_colours_of(m.colors[side_on]) if side_on.any() else set()) & banned
    assert not hit, f"G13: side-on vertices (|n_z| < 0.25) carry outline/detail-only colours {sorted(hit)}"


def check_G14(result, analysis: SketchAnalysis, recipe: Recipe) -> None:
    """G14 THE TEXTURE."""
    m = result.mesh
    side = recipe.tuning.texture_size
    assert m.has_texture and m.texture is not None and m.corner_uvs is not None, "G14: the mesh must carry a texture and UVs"
    assert m.texture.shape == (side, side, 3), f"G14: texture is {m.texture.shape}, expected ({side}, {side}, 3)"
    assert m.texture.dtype == np.uint8
    assert m.corner_uvs.shape == (m.face_count, 3, 2) and m.corner_uvs.dtype == np.float32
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
    """G15, the grid spacing: never above one step; exactly one step for a
    drawing at least 32 * mesh_step pixels tall."""
    s, t = result.stats, recipe.tuning
    _, rows = live_bbox_px(analysis, recipe)
    step = t.mesh_step * s.pixel_mm
    if s.voxel_mm > 1.01 * step:
        # the one exception: made coarser to fit the size limits, "and a warning says so"
        assert result.warnings, f"G15: voxel_mm = {s.voxel_mm} is above one step ({step}) and no warning explains it"
        return
    if rows >= 32 * t.mesh_step:
        assert abs(s.voxel_mm - step) <= 0.01 * step, (
            f"G15: the drawing is {rows} pixels tall (>= 32 * mesh_step), so voxel_mm must be one step "
            f"({step}), got {s.voxel_mm}"
        )


def check_G15(result, analysis: SketchAnalysis, recipe: Recipe) -> None:
    """G15 THE GRID."""
    check_G15_pixel_size(result, analysis, recipe)
    check_G15_grid(result, analysis, recipe)


def check_all_but_pixel_size(result, analysis: SketchAnalysis, recipe: Recipe | None = None) -> None:
    """Every guarantee of ``check_all`` except G15's first point (the size of
    a working pixel) - for the tests that look at the OTHER rules on drawings
    whose top or bottom is too thin to survive."""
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


def make(labels, colors, kinds=None) -> SketchAnalysis:
    return SketchAnalysis.from_labels(labels, colors, kinds)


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
            tuple((tuple(r.color), r.kind.value) for r in an.regions),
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
        GEOMETRY_BUILDS=GEOMETRY_BUILDS,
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
