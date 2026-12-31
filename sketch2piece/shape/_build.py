"""The shape builder: region map + recipe -> coloured, closed 3-D model.

Outline of one build (see contracts/shape.py for what is promised):

 1. read the recipe: which regions are skipped, which are separate parts
 2. crop to what is left of the drawing; tiny drawings are worked on at a
    finer step so that they still come out smooth
 3. decide which pixel belongs to which piece (body or part)
 4. per piece: how far inside the outline (s) and how deep (h) every pixel is
 5. place parts in front of / behind the body, add the stand or the flat cut
 6. walk a 3-D lattice and wrap a closed surface around everything
 7. smooth, colour from the drawing, scale to millimetres, measure
"""

from __future__ import annotations

import numpy as np

from contracts.mesh import Mesh
from contracts.recipe import (
    DEFAULT_BASE_COLOR,
    STYLE_BUILD,
    THICKNESS_FACTOR,
    BackMode,
    BaseShape,
    Build,
    Layer,
    Recipe,
)
from contracts.shape import ShapeEmptyError, ShapeError, ShapeInputError, ShapeResult, ShapeStats
from contracts.sketch import SketchAnalysis

from ._color import make_lookup
from ._distance import grow_within
from ._fields import INFLATE, LATHE, SLAB, Field, inscribed_radius, make_field, to_lattice
from ._layout import plan_layout
from ._plan import PartPlan, assign_owners, read_recipe
from ._surface import (
    DISC,
    SQUARE,
    count_pieces,
    drop_crumbs,
    edge_use,
    extract,
    frame_bounds,
    quad_edges,
    signed_volume,
    taubin,
    triangulate,
)

_TARGET_STEPS = 64
"""Drawings shorter than this many pixels are built at a finer step."""
_MAX_SUPER = 8
_SUPER_NODES = 4.0e6
"""Finer building of small drawings stops at about this many lattice nodes."""
_SUPER_QUADS = 1.5e5
"""... and at about this many surface patches on the top and bottom faces."""
_NODE_BUDGET = 2.5e8
"""More lattice nodes than this -> build at a coarser step instead."""
_MAX_QUADS = 1_500_000
"""Keeps the result under the Mesh caps (4 million triangles)."""
_CRUMB_FRACTION = 0.01

_BODY_KIND = {Build.INFLATE: INFLATE, Build.LATHE: LATHE, Build.SLAB: SLAB}


def build(analysis: SketchAnalysis, recipe: Recipe | None = None) -> ShapeResult:
    """Build the 3-D model of a piece from its region map and recipe.

    Inputs
        analysis  a SketchAnalysis (the numbered colour regions of the drawing)
        recipe    a Recipe, or None for ``Recipe()`` (all defaults: one
                  puffed-up body, coloured like the drawing, on a disc)

    Output
        A ShapeResult: the coloured mesh (millimetres, X right, Y up, Z toward
        the viewer, lowest point at Y = 0), true statistics about it, and
        plain-language warnings (ignored recipe entries, parts that were too
        thin, specks that were left out, a coarser building step, ...).
        The mesh satisfies guarantees G1-G12 of ``contracts/shape.py``.
        The same inputs always give byte-identical arrays.

    Errors
        ShapeInputError  ``analysis`` is not a SketchAnalysis (None, a dict, a
                         path, anything else), ``recipe`` is neither None nor a
                         Recipe, or either object fails its own validity check
                         (for example one assembled without validation).
        ShapeEmptyError  nothing is left to build: every region is skipped, or
                         everything drawn is too thin to survive.
        ShapeError       (the common base class) only if the builder itself
                         fails unexpectedly, e.g. the computer runs out of
                         memory; the original cause is attached.

    Empty / None / malformed input never crashes: it raises ShapeInputError.
    Inputs are not modified and nothing is written to disk.
    """
    if not isinstance(analysis, SketchAnalysis):
        raise ShapeInputError(f"analysis must be a SketchAnalysis, got {type(analysis).__name__}")
    if recipe is None:
        recipe = Recipe()
    elif not isinstance(recipe, Recipe):
        raise ShapeInputError(f"recipe must be a Recipe or None, got {type(recipe).__name__}")
    try:
        analysis = SketchAnalysis.model_validate(analysis.model_dump(warnings=False))
        recipe = Recipe.model_validate(recipe.model_dump(warnings=False))
    except Exception as exc:
        raise ShapeInputError(f"the analysis or recipe handed in is not valid: {exc}") from None
    try:
        return _build(analysis, recipe)
    except ShapeError:
        raise
    except Exception as exc:
        raise ShapeError(f"the shape builder failed unexpectedly ({type(exc).__name__}: {exc})") from exc


def _supersample(hs: int, ws: int, depth_factor: float, base_scale: float | None) -> int:
    """How many building steps one drawing pixel is split into.  Small
    drawings are built finer so they come out smooth - but never so fine
    that the work becomes slow (the estimate below is the size of the box the
    piece will occupy, in drawing pixels)."""
    finer = int(np.ceil(_TARGET_STEPS / hs))
    half = 0.0 if base_scale is None else max(0.5 * base_scale * ws, 0.2 * hs)
    wide = max(ws, 2.0 * half)
    deep = max(depth_factor * min(ws, hs), 2.0 * half, 1.0)
    afford = int(np.floor((_SUPER_NODES / max(wide * deep * 1.1 * hs, 1.0)) ** (1.0 / 3.0)))
    skin = int(np.floor((_SUPER_QUADS / (2.0 * wide * deep)) ** 0.5))
    return int(max(1, min(_MAX_SUPER, finer, afford, skin)))


def _join_steps(mask: np.ndarray, u: int, height: int) -> tuple[int, int]:
    """How many pixels a part grows into the body, and the body into the
    part, so that they join solidly instead of touching along a hairline.
    The part grows about 40 % of its own inscribed radius (at least two
    drawing pixels, at most 8 % of the drawing's height); the body grows no
    further than half the part's inscribed radius, so it never swallows a
    slim part."""
    radius = inscribed_radius(mask)
    least = 2.0 * u
    part_steps = int(np.rint(min(max(0.4 * radius, least), max(0.08 * height, least))))
    body_steps = int(min(part_steps, max(1.0 * u, np.floor(0.5 * radius))))
    return part_steps, body_steps


def _build(analysis: SketchAnalysis, recipe: Recipe) -> ShapeResult:
    tuning = recipe.tuning
    height_mm = float(tuning.height_mm)
    skipped, parts, notes = read_recipe(analysis, recipe)

    # ---- 2. what is left of the drawing -----------------------------------
    labels = analysis.labels
    n_regions = len(analysis.regions)
    keep = np.zeros(256, dtype=bool)
    keep[1 : n_regions + 1] = True
    for rid in skipped:
        keep[rid] = False
    drawn = keep[labels]
    if not drawn.any():
        raise ShapeEmptyError("Every region of the drawing is skipped, so there is nothing to build.")
    rows = np.flatnonzero(drawn.any(axis=1))
    cols = np.flatnonzero(drawn.any(axis=0))
    r0, r1, c0, c1 = int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])
    hs, ws = r1 - r0 + 1, c1 - c0 + 1
    deepest = max([float(THICKNESS_FACTOR[recipe.thickness] * tuning.thickness_scale)] + [p.k for p in parts])
    u = _supersample(hs, ws, deepest, None if recipe.base is BaseShape.NONE else float(tuning.base_scale))
    crop = np.where(drawn, labels, 0)[r0 : r1 + 1, c0 : c1 + 1][::-1]  # row 0 = bottom
    if u > 1:
        crop = np.repeat(np.repeat(crop, u, axis=0), u, axis=1)
    pad = 4
    lab = np.pad(crop, pad, mode="constant").astype(np.uint8)
    cx = pad + 0.5 * (ws * u - 1)
    kinds = [None] + [r.kind for r in analysis.regions]
    palette = np.zeros((n_regions + 1, 3), dtype=np.uint8)
    for r in analysis.regions:
        palette[r.id] = r.color

    # ---- 3 + 4. owners and their fields; parts too thin fall back to paint --
    active: list[PartPlan] = list(parts)
    while True:
        own = assign_owners(lab, kinds, active)
        body_px = own == 0
        fields: list[Field | None] = []
        steps_of: list[int] = []
        body_steps_of: list[int] = []
        dead: list[PartPlan] = []
        for number, part in enumerate(active, start=1):
            mine = own == number
            f = None
            steps = 0
            body_steps = 0
            if mine.any():
                mask = mine
                if part.layer is not Layer.FRONT:
                    steps, body_steps = _join_steps(mine, u, hs * u)
                    mask = grow_within(mine, body_px, steps)
                axis = None
                if part.kind == LATHE:
                    pc = np.flatnonzero(mine.any(axis=0))
                    centre = 0.5 * (float(pc[0]) + float(pc[-1]))
                    axis = cx if abs(centre - cx) <= 0.10 * ws * u else centre
                f = make_field(mask, part.kind, part.k, u, axis)
            if f is None or not f.alive:
                dead.append(part)
            fields.append(f)
            steps_of.append(steps)
            body_steps_of.append(body_steps)
        if not dead:
            break
        for part in dead:
            notes.append(
                f"part {part.index + 1} ('{part.name}') is too small or thin to build on its own; "
                "its regions are painted on the body instead."
            )
        active = [p for p in active if not any(p is d for d in dead)]

    body_mask = body_px.copy()
    for number, part in enumerate(active, start=1):
        if part.layer is Layer.FRONT:
            body_mask |= own == number
    body_core = body_mask.copy()
    for number, part in enumerate(active, start=1):
        if part.layer is not Layer.FRONT and body_steps_of[number - 1] > 0:
            body_mask |= grow_within(body_core, own == number, body_steps_of[number - 1])
    body_kind = _BODY_KIND[STYLE_BUILD[recipe.style]]
    body_k = float(THICKNESS_FACTOR[recipe.thickness] * tuning.thickness_scale)
    body = make_field(body_mask, body_kind, body_k, u, cx) if body_mask.any() else None
    if body is not None and not body.alive:
        body = None
        if active:
            notes.append("The main body is too thin to build; only the separate parts were built.")
    if body is None and not active:
        raise ShapeEmptyError("Everything drawn is too thin to build at this working size.")

    # ---- 5. front / back placement ----------------------------------------
    if body is not None:
        hb = body.paste(lab.shape, "h")
        t_body = body.h_max
        for number, part in enumerate(active, start=1):
            f = fields[number - 1]
            hp = f.paste(lab.shape, "h")
            z = 0.0
            if part.layer is Layer.FRONT:
                under = (own == number) & (hp > 0)
                if not under.any():
                    under = hp > 0
                b = hb[under].astype(np.float64)
                p = hp[under].astype(np.float64)
                med = float(np.median(b))
                z = max(float(np.percentile(b - 0.3 * p, 90)), 0.7 * med)
                if med <= 0.0:
                    z = max(z, 0.5 * t_body)
            elif part.layer is Layer.BACK:
                both = (hp > 0) & (hb > 0)
                z = 0.5 * t_body
                if both.any():
                    reach = (hb[both].astype(np.float64) + 0.5 * hp[both].astype(np.float64))
                    z = min(z, float(np.percentile(reach, 75)))
                z = -z
            f.z0 = float(np.rint(z))

    work = ([body] if body is not None else []) + [f for f in fields]
    first_part = 1 if body is not None else 0

    # ---- 6. lattice, layout, surface --------------------------------------
    base = None if recipe.base is BaseShape.NONE else (DISC if recipe.base is BaseShape.DISC else SQUARE)
    base_h = float(tuning.base_height_mm) if tuning.base_height_mm is not None else 0.08 * height_mm
    step = 1.0
    surface = None
    layout = None
    for attempt in range(16):
        lattice = [to_lattice(f, step) for f in work]
        layout = plan_layout(lattice, cx / step, base, height_mm, base_h, float(tuning.base_scale), ws * u / step)
        if layout is None:
            raise ShapeEmptyError("Everything drawn is too thin to build at this working size.")
        bounds = frame_bounds(layout.scene)
        if bounds is None:
            raise ShapeEmptyError("Everything drawn is too thin to build at this working size.")
        nodes = float(bounds[1] - bounds[0] + 1) * (bounds[3] - bounds[2] + 1) * (bounds[5] - bounds[4] + 1)
        if nodes > _NODE_BUDGET and attempt < 15:
            step *= max(1.05, (nodes / _NODE_BUDGET) ** (1.0 / 3.0) * 1.02)
            continue
        got = extract(layout.scene, _MAX_QUADS)
        if got is None:
            raise ShapeEmptyError("Everything drawn is too thin to build at this working size.")
        if isinstance(got, int):
            step *= 1.35
            continue
        surface = got
        break
    if surface is None or layout is None:
        raise ShapeEmptyError("The piece could not be built within the size limits.")
    if step != 1.0:
        notes.append(
            f"The piece is very large, so it was built at a coarser step ({step:.2f} working pixels) to stay within size limits."
        )
    if layout.specks:
        notes.append(f"{layout.specks} tiny separate speck(s) of the drawing were left out.")
    scene = layout.scene
    built_names = []
    for number, part in enumerate(active):
        if layout.fields[first_part + number].alive:
            built_names.append(part.name)
        else:
            notes.append(f"part {part.index + 1} ('{part.name}') was too small to survive and was left out.")

    surface, _, removed = drop_crumbs(surface, _CRUMB_FRACTION)
    if removed:
        notes.append(f"{removed} tiny loose crumb(s) of surface were removed.")

    # ---- 7. tidy, smooth, colour, scale -------------------------------------
    pos = surface.pos
    cell = surface.cell
    floor_y = scene.floor_y
    on_floor = (cell[:, 0] <= floor_y) & (floor_y <= cell[:, 0] + 1)
    pos[on_floor, 1] = floor_y
    is_stand = np.zeros(pos.shape[0], dtype=bool)
    if scene.stand is not None:
        is_stand = surface.owner == scene.stand_owner
        _snap_stand(pos, cell, is_stand, scene)
    edges = quad_edges(surface.quads, pos.shape[0])
    smooth = taubin(pos, edges, int(tuning.smooth), is_stand, on_floor)
    np.maximum(smooth[:, 1], floor_y, out=smooth[:, 1])

    # colours
    colors = np.zeros((pos.shape[0], 3), dtype=np.uint8)
    stand_color = np.array(recipe.base_color if recipe.base_color is not None else DEFAULT_BASE_COLOR, dtype=np.uint8)
    built_lut = np.zeros(n_regions + 1, dtype=bool)
    for part in active:
        for rid in part.regions:
            built_lut[rid] = True
    px_col = np.rint((smooth[:, 0] + scene.cx) * step).astype(np.int64)
    px_row = np.rint(smooth[:, 1] * step).astype(np.int64)
    depth = smooth[:, 2] * step
    mirror = recipe.back is BackMode.MIRROR
    for o in np.unique(surface.owner).tolist():
        sel = surface.owner == o
        if scene.stand is not None and o == scene.stand_owner:
            colors[sel] = stand_color
            continue
        is_body = body is not None and o == 0
        if is_body:
            mine = own == 0
            margin = 0
        else:
            number = o - first_part + 1
            mine = own == number
            margin = steps_of[number - 1] + 4 * u + 4
        lookup = make_lookup(lab, mine, kinds, built_lut, bool(tuning.paint_outlines), margin, is_body)
        front = np.ones(int(sel.sum()), dtype=bool) if mirror else depth[sel] >= work[o].z0 - float(u)
        colors[sel] = palette[lookup.at(px_row[sel], px_col[sel], front)]

    voxel_mm = layout.mm_per_step * u / step
    result = _finish(smooth, surface.quads, colors, layout.mm_per_step, height_mm, notes)
    if result is None and int(tuning.smooth) > 0:
        result = _finish(pos, surface.quads, colors, layout.mm_per_step, height_mm, notes)
    if result is None:
        raise ShapeEmptyError("Everything drawn is too thin to build at this working size.")
    vertices, faces, volume = result
    mesh = Mesh(vertices=vertices, faces=faces, colors=colors)
    use = edge_use(mesh.faces, mesh.vertex_count)
    size = mesh.size
    stats = ShapeStats(
        vertex_count=mesh.vertex_count,
        face_count=mesh.face_count,
        size_mm=(float(size[0]), float(size[1]), float(size[2])),
        volume_mm3=float(volume),
        components=count_pieces(mesh.faces, mesh.vertex_count),
        watertight=bool((use == 2).all()),
        voxel_mm=float(voxel_mm),
        parts_built=tuple(built_names),
    )
    return ShapeResult(mesh=mesh, stats=stats, warnings=tuple(notes))


def _snap_stand(pos: np.ndarray, cell: np.ndarray, is_stand: np.ndarray, scene) -> None:
    """Put the stand's vertices exactly on the stand's true faces (flat top,
    exact radius / width), so that the stand has the promised size however
    coarse the lattice is.  ``pos`` is changed in place."""
    shape, half, _, y_top = scene.stand
    cj = cell[:, 0]
    top = is_stand & (cj <= y_top) & (y_top <= cj + 1)
    pos[top, 1] = y_top
    x_lo = cell[:, 1] - scene.cx
    x_hi = x_lo + 1.0
    z_lo = cell[:, 2].astype(np.float64)
    z_hi = z_lo + 1.0
    if shape == DISC:
        near_x = np.clip(0.0, x_lo, x_hi)
        near_z = np.clip(0.0, z_lo, z_hi)
        far_x = np.maximum(np.abs(x_lo), np.abs(x_hi))
        far_z = np.maximum(np.abs(z_lo), np.abs(z_hi))
        r_min = np.hypot(near_x, near_z)
        r_max = np.hypot(far_x, far_z)
        rad = np.hypot(pos[:, 0], pos[:, 2])
        side = is_stand & (r_min <= half) & (half <= r_max) & (rad > 1e-9)
        scale = half / rad[side]
        pos[side, 0] *= scale
        pos[side, 2] *= scale
    else:
        for axis, lo, hi in ((0, x_lo, x_hi), (2, z_lo, z_hi)):
            for wall in (half, -half):
                hit = is_stand & (lo <= wall) & (wall <= hi)
                pos[hit, axis] = wall


def _finish(pos, quads, colors, mm_per_step, height_mm, notes):
    """Scale to millimetres, put the lowest point at Y = 0 and the height at
    exactly ``height_mm``, and make triangles.  Returns (vertices float32,
    faces int32, volume) or None when the result has no positive volume."""
    y_min = float(pos[:, 1].min())
    y_max = float(pos[:, 1].max())
    if not y_max - y_min > 1e-9:
        return None
    v = np.empty_like(pos)
    v[:, 0] = pos[:, 0] * mm_per_step
    v[:, 2] = pos[:, 2] * mm_per_step
    v[:, 1] = (pos[:, 1] - y_min) * (height_mm / (y_max - y_min))
    for axis, name in ((0, "left-right"), (2, "front-back")):
        lo = float(v[:, axis].min())
        hi = float(v[:, axis].max())
        if not lo < 0.0 < hi:
            v[:, axis] -= 0.5 * (lo + hi)
            note = f"What survived of the drawing sits off-centre; the piece was re-centred {name}."
            if note not in notes:
                notes.append(note)
    v32 = v.astype(np.float32)
    faces = triangulate(quads, v).astype(np.int32)
    if not np.isfinite(v32).all() or faces.shape[0] < 1 or v32.shape[0] < 3:
        return None
    for axis in (0, 2):
        if not float(v32[:, axis].min()) < 0.0 < float(v32[:, axis].max()):
            return None
    volume = signed_volume(v32, faces)
    if not volume > 0.0:
        return None
    return v32, faces, volume
