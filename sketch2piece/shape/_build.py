"""The shape builder: region map + recipe -> coloured, closed 3-D model.

Outline of one build (see contracts/shape.py for what is promised):

 1. read the recipe: which regions are skipped, which are separate parts
 2. crop to what is left of the drawing and choose the building grid
    (``tuning.mesh_step`` working pixels per grid spacing; finer for small
    drawings, coarser only when the model would get too big)
 3. decide which pixel belongs to which piece (body or part)
 4. per piece: how far inside the outline (s) and how deep (h) every pixel is
 5. place parts in front of / behind the body, add the stand or the flat cut
 6. walk the 3-D grid and wrap a closed, watertight surface around everything
 7. smooth, scale to millimetres, measure
 8. colour: every point of the surface is looked up in the drawing at full
    detail; the lookups become the texture picture, and the colour of each
    corner point is read from that same picture
"""

from __future__ import annotations

import numpy as np

from contracts.mesh import MAX_FACES, MAX_VERTICES, Mesh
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
from contracts.sketch import RegionKind, SketchAnalysis

from ._color import make_lookup
from ._distance import grow_within
from ._fields import INFLATE, LATHE, SLAB, Field, inscribed_radius, make_field, to_lattice
from ._layout import plan_layout
from ._plan import PartPlan, assign_owners, read_recipe, region_facts
from ._surface import (
    DISC,
    SQUARE,
    count_pieces,
    drop_unused,
    edge_use,
    extract,
    frame_bounds,
    normal_z,
    quad_edges,
    signed_volume,
    taubin,
    triangulate,
)
from ._texture import cut_patch, paint

_GRID_AS_ASKED = 32
"""Drawings at least this many steps tall are built on exactly the grid asked for."""
_SMALL_TALL = 34
"""Smaller drawings are built on a grid that makes them this many spacings
tall (a little over 32, so that 32 are left after the foot is cut flat)."""
_MAX_SUPER = 4
"""Most working pixels a drawing pixel is split into for the 2-D work."""
_NODE_BUDGET = 4.0e8
"""More grid points than this -> build on a coarser grid instead."""
_MAX_QUADS = 1_500_000
"""Keeps the result inside the Mesh limits (4 million triangles, 2 million
points - a surface full of tiny lumps has up to a third more points than
patches)."""
_HOLD = 0.75
"""Nothing is built with a radius smaller than this many grid spacings: a
disc that big always has a grid point inside it, wherever it lies, so the
grid cannot miss it."""
_HOLD_EXTRA = 0.3
"""...plus this many (split) pixels, which covers the small error made when
the pixel pictures are read off at grid points that lie between pixels."""
_SINK_STEPS = 1.0
"""At most this many steps of the drawing's foot sink into the stand (or are
cut off to make the piece stand), so the lowest row stays in view."""
_AXIS_SNAP = 0.02
"""A spun part whose middle lies within this share of the drawing's width of
the drawing's own centre line (or within a pixel) is spun around that line."""
_FACING = 0.26
"""The surface counts as facing the viewer (or facing away) when the Z part
of its normal is at least this.  The contract's line is 0.25; the little
extra absorbs rounding differences."""
_PAD = 2
"""Empty pixels kept round the cropped drawing."""

_BODY_KIND = {Build.INFLATE: INFLATE, Build.LATHE: LATHE, Build.SLAB: SLAB}


def build(analysis: SketchAnalysis, recipe: Recipe | None = None) -> ShapeResult:
    """Build the 3-D model of a piece from its region map and recipe.

    Inputs
        analysis  a SketchAnalysis (the numbered colour regions of the drawing)
        recipe    a Recipe, or None for ``Recipe()`` (all defaults: one
                  puffed-up body, coloured like the drawing, on a disc)

    Output
        A ShapeResult: the mesh (millimetres, X right, Y up, Z toward the
        viewer, lowest point at Y = 0) with a colour per point, a texture
        picture of side ``tuning.texture_size`` and the UV numbers that wrap
        it onto the model; true statistics about it; and plain-language
        warnings (ignored recipe entries, parts that were too thin to
        build on their own, a coarser grid, ...).
        The mesh satisfies guarantees G1-G15 of ``contracts/shape.py``; in
        particular it is always watertight.  The same inputs always give
        byte-identical arrays.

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


def _grid(height_px: int, mesh_step: int) -> tuple[float, int]:
    """The building grid for a drawing ``height_px`` working pixels tall.

    Returns (spacing, split): the grid spacing in working pixels, and how
    many pieces each working pixel is split into for the 2-D work (so that a
    tiny drawing is still worked on at a sensible resolution).

    A drawing at least 32 steps tall gets exactly the spacing asked for.  A
    smaller one gets a finer grid that makes it about 34 spacings tall.
    """
    asked = float(mesh_step)
    spacing = asked if height_px >= _GRID_AS_ASKED * mesh_step else min(asked, height_px / float(_SMALL_TALL))
    split = 1 if spacing >= 1.0 else min(_MAX_SUPER, int(np.ceil(1.0 / spacing - 1e-9)))
    return spacing, split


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
    mesh_step = int(tuning.mesh_step)
    skipped, parts, notes = read_recipe(analysis, recipe)

    # ---- 2. what is left of the drawing, and the grid -----------------------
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
    kinds, inside_of = region_facts(analysis, skipped)
    has_fill = any(kinds[r.id] is RegionKind.FILL for r in analysis.regions if r.id not in skipped)
    spacing, u = _grid(hs, mesh_step)
    # the drawing as it is worked on: cropped, row 0 = bottom, a small margin
    lab = np.pad(np.where(drawn, labels, 0)[r0 : r1 + 1, c0 : c1 + 1][::-1], _PAD, mode="constant").astype(np.uint8)
    palette = np.zeros((n_regions + 1, 3), dtype=np.uint8)
    for r in analysis.regions:
        palette[r.id] = r.color

    def fine(a: np.ndarray) -> np.ndarray:
        """A picture of the drawing, split into ``u`` x ``u`` working pixels."""
        return a if u == 1 else np.repeat(np.repeat(a, u, axis=0), u, axis=1)

    shape_u = (lab.shape[0] * u, lab.shape[1] * u)
    cx = (_PAD + 0.5 * (ws - 1) + 0.5) * u - 0.5  # column of X = 0 in split pixels

    # ---- 3 + 4. owners and their fields (remembered per set of parts) -------
    remembered: dict[tuple, tuple] = {}

    def pieces(active: list[PartPlan], reach: int, thin: float) -> tuple:
        """Owners and fields for one choice of parts.  ``reach`` is how far
        beyond each piece (in split pixels) its fields must stay accurate,
        ``thin`` the smallest radius anything is built at."""
        key = (tuple(p.index for p in active), reach, thin)
        if key in remembered:
            return remembered[key]
        own0 = assign_owners(lab, kinds, inside_of, active)
        own = fine(own0)
        body_px = own == 0
        fields: list[Field | None] = []
        steps_of: list[int] = []
        body_steps_of: list[int] = []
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
                    axis = cx if abs(centre - cx) <= max(1.0, _AXIS_SNAP * ws) * u else centre
                f = make_field(mask, part.kind, part.k, u, axis, reach, thin)
            fields.append(f)
            steps_of.append(steps)
            body_steps_of.append(body_steps)
        body_mask = body_px.copy()
        for number, part in enumerate(active, start=1):
            if part.layer is Layer.FRONT:
                body_mask |= own == number
        body_core = body_mask.copy()
        for number, part in enumerate(active, start=1):
            if part.layer is not Layer.FRONT and body_steps_of[number - 1] > 0:
                body_mask |= grow_within(body_core, own == number, body_steps_of[number - 1])
        body = None
        if body_mask.any():
            body = make_field(
                body_mask,
                _BODY_KIND[STYLE_BUILD[recipe.style]],
                float(THICKNESS_FACTOR[recipe.thickness] * tuning.thickness_scale),
                u,
                cx,
                reach,
                thin,
            )
            if body is not None and not body.alive:
                body = None
        remembered[key] = (own0, own, fields, steps_of, body)
        return remembered[key]

    def place(active: list[PartPlan], own: np.ndarray, fields: list[Field], body: Field | None) -> None:
        """Front / back position of every part relative to the body."""
        for f in fields:
            f.z0 = 0.0
        if body is None:
            return
        hb = body.paste(shape_u, "h")
        t_body = body.h_max
        for number, part in enumerate(active, start=1):
            f = fields[number - 1]
            hp = f.paste(shape_u, "h")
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
                    reach = hb[both].astype(np.float64) + 0.5 * hp[both].astype(np.float64)
                    z = min(z, float(np.percentile(reach, 75)))
                z = -z
            f.z0 = float(np.rint(z))

    # ---- 5 + 6. placement, grid, layout, surface ----------------------------
    base = None if recipe.base is BaseShape.NONE else (DISC if recipe.base is BaseShape.DISC else SQUARE)
    base_h = float(tuning.base_height_mm) if tuning.base_height_mm is not None else 0.08 * height_mm
    nothing = "Everything drawn is too thin to build at this working size."
    coarser = 1.0
    surface = None
    layout = None
    gone: set[int] = set()  # parts that could not be built: painted on the body instead
    gone_notes: list[str] = []
    painted = "its regions are painted on the body instead."
    for _ in range(60 + len(parts)):
        step = spacing * u * coarser  # split pixels per grid spacing
        reach = int(np.ceil(2.0 * step)) + 2
        thin = round(_HOLD * step + _HOLD_EXTRA, 6)
        attempt_notes: list[str] = []
        active: list[PartPlan] = [p for p in parts if p.index not in gone]
        while True:
            own0, own, fields, steps_of, body = pieces(active, reach, thin)
            dead = [
                part
                for part, f in zip(active, fields)
                if f is None or not f.alive or not to_lattice(f, step).alive
            ]
            if not dead:
                break
            for part in dead:
                attempt_notes.append(
                    f"part {part.index + 1} ('{part.name}') is too small or thin to build on its own; " + painted
                )
            active = [p for p in active if not any(p is d for d in dead)]
        if body is not None and not to_lattice(body, step).alive:
            body = None
        if body is None and not active:
            raise ShapeEmptyError(nothing)
        if body is None and bool(((own0 == 0) & (lab > 0)).any()):
            attempt_notes.append("The main body is too thin to build; only the separate parts were built.")
        place(active, own, fields, body)
        work = ([body] if body is not None else []) + list(fields)
        layout = plan_layout(
            [to_lattice(f, step) for f in work],
            cx / step,
            base,
            height_mm,
            base_h,
            float(tuning.base_scale),
            ws * u / step,
            hs * u / step,
            _SINK_STEPS * mesh_step * u / step,
            (_PAD * u - 0.5) / step,
        )
        if layout is None:
            raise ShapeEmptyError(nothing)
        if layout.quads_floor > _MAX_QUADS:
            coarser *= max(1.03, 1.01 * (layout.quads_floor / _MAX_QUADS) ** 0.5)
            continue
        bounds = frame_bounds(layout.scene)
        if bounds is None:
            raise ShapeEmptyError(nothing)
        nodes = float(bounds[1] - bounds[0] + 1) * (bounds[3] - bounds[2] + 1) * (bounds[5] - bounds[4] + 1)
        if nodes > _NODE_BUDGET:
            coarser *= max(1.05, 1.02 * (nodes / _NODE_BUDGET) ** (1.0 / 3.0))
            continue
        got = extract(layout.scene, _MAX_QUADS)
        if got is None:
            raise ShapeEmptyError(nothing)
        if isinstance(got, int):
            coarser *= min(2.0, max(1.2, 1.05 * (got / _MAX_QUADS) ** 0.5))
            continue
        # a part that does not own one whole patch of the surface would not
        # show: it is not built after all, and the build starts again with
        # its regions as ordinary paint on the body
        first_part = 1 if body is not None else 0
        missing = []
        if active:
            patch_owner = got.owner[got.quads]
            whole = (patch_owner == patch_owner[:, :1]).all(axis=1)
            there = set(np.unique(patch_owner[whole, 0]).tolist())
            missing = [part for number, part in enumerate(active) if first_part + number not in there]
        if missing:
            for part in missing:
                gone.add(part.index)
                gone_notes.append(
                    f"part {part.index + 1} ('{part.name}') would not show on its own "
                    f"(it is too small, or hidden inside the rest of the piece); " + painted
                )
            continue
        surface = got
        break
    if surface is None or layout is None:
        raise ShapeEmptyError("The piece could not be built within the size limits.")
    notes.extend(gone_notes)
    notes.extend(attempt_notes)
    scene = layout.scene
    stand_owner = scene.stand_owner if scene.stand is not None else -1
    if coarser != 1.0:
        notes.append(
            f"The model would be too large for the size limits, so it was built on a coarser grid "
            f"({spacing * coarser:.2f} working pixels per grid spacing instead of {spacing:.2f})."
        )

    surface = drop_unused(surface)
    owner = surface.owner
    present = set(np.unique(owner).tolist())
    built_names = [part.name for part in active]

    # ---- 7. tidy, smooth, scale ---------------------------------------------
    pos = surface.pos
    cell = surface.cell
    floor_y = scene.floor_y
    level = (cell[:, 0] <= floor_y) & (floor_y <= cell[:, 0] + 1)
    pos[level, 1] = floor_y
    is_stand = np.zeros(pos.shape[0], dtype=bool)
    on_top = is_stand
    y_top = None
    if scene.stand is not None:
        y_top = float(scene.stand[3])
        # the stand's flat top, and the flat underside of whatever overhangs it
        on_top = (cell[:, 0] <= y_top) & (y_top <= cell[:, 0] + 1)
        pos[on_top, 1] = y_top
        level = level | on_top
        is_stand = owner == stand_owner
    # where a wall meets the floor or the stand's top, the corner points lie
    # on the outline itself, so that the line they make is not ragged
    pos[level, 0] = surface.flat[level, 0]
    pos[level, 2] = surface.flat[level, 1]
    if scene.stand is not None:
        # (the stand's top edge also runs underneath a figure that is wider
        # than the stand, through cells that hold some of the figure: the
        # points there are the stand's all the same)
        is_stand = is_stand | (on_top & _snap_stand(pos, cell, is_stand | on_top, scene))
        owner = np.where(is_stand, stand_owner, owner)
    edges = quad_edges(surface.quads, pos.shape[0])
    # (those points, like the stand's, are already where they belong: the
    # smoothing leaves them alone)
    smooth = taubin(pos, edges, int(tuning.smooth), is_stand | level, level)
    np.maximum(smooth[:, 1], floor_y, out=smooth[:, 1])

    result = _finish(smooth, surface.quads, layout.mm_per_step, height_mm, base_h, y_top, is_stand, notes)
    if result is None and int(tuning.smooth) > 0:
        smooth = pos
        result = _finish(smooth, surface.quads, layout.mm_per_step, height_mm, base_h, y_top, is_stand, notes)
    if result is None:
        raise ShapeEmptyError(nothing)
    vertices, faces, volume = result
    if vertices.shape[0] > MAX_VERTICES or faces.shape[0] > MAX_FACES:
        raise ShapeError("the model came out larger than the size limits allow")
    use = edge_use(faces, vertices.shape[0])
    if not bool((use == 2).all()):
        raise ShapeError("the surface did not come out watertight (an internal fault of the shape builder)")

    # ---- 8. colour: lookups -> texture -> colour per point --------------------
    n_vertices = vertices.shape[0]
    nz = normal_z(vertices, faces)
    to_px = step / u  # working pixels per grid spacing
    col_px = ((smooth[:, 0] + scene.cx) * step + 0.5) / u - 0.5  # position in ``lab`` (pixel centres whole)
    row_px = (smooth[:, 1] * step + 0.5) / u - 0.5
    facing = nz >= _FACING
    if recipe.back is BackMode.MIRROR:
        as_drawn = facing | (nz <= -_FACING)
        as_drawn_body = as_drawn
    else:
        as_drawn = facing
        # belt and braces for the main body: nothing more than a step behind
        # its mid-plane is ever painted with details
        as_drawn_body = facing & (smooth[:, 2] * to_px >= -float(mesh_step))

    built_lut = np.zeros(n_regions + 1, dtype=bool)
    for part in active:
        for rid in part.regions:
            built_lut[rid] = True
    lookups = {}
    key = np.full(n_vertices, -1, dtype=np.int64)  # which colour map a point uses; -1 = stand
    for o in sorted(present):
        if o == stand_owner:
            continue
        sel = owner == o
        is_body = body is not None and o == 0
        if is_body:
            lookups[o] = make_lookup(lab, own0 == 0, kinds, built_lut, bool(tuning.paint_outlines), has_fill, 0, True)
            drawn_here = as_drawn_body[sel]
        else:
            number = o - first_part + 1
            margin = int(np.ceil(steps_of[number - 1] / u)) + 5
            lookups[o] = make_lookup(
                lab, own0 == number, kinds, built_lut, bool(tuning.paint_outlines), has_fill, margin, False
            )
            drawn_here = as_drawn[sel]
        key[sel] = 2 * o if lookups[o].same else np.where(drawn_here, 2 * o, 2 * o + 1)

    # a triangle takes the map most of its corners use, so that its three
    # corners always lie in one map of the texture
    k0, k1, k2 = key[faces[:, 0]], key[faces[:, 1]], key[faces[:, 2]]
    face_key = np.where((k0 == k1) | (k0 == k2), k0, np.where(k1 == k2, k1, k0))
    if y_top is not None:
        # Which triangles are the stand's is read off the shape, not off the
        # corners (along the line where the figure meets the stand the corner
        # points belong to one or the other in turn, which would give that
        # line teeth): the stand is everything at or below its top, except
        # the flat underside of a bit of the figure that hangs over its edge.
        ys = smooth[:, 1]
        low = (ys <= y_top + 1e-9)[faces].all(axis=1)
        flat = low & (ys >= y_top - 1e-9)[faces].all(axis=1)
        a = vertices[faces[:, 0]].astype(np.float64)
        b = vertices[faces[:, 1]].astype(np.float64) - a
        c = vertices[faces[:, 2]].astype(np.float64) - a
        faces_down = b[:, 2] * c[:, 0] - b[:, 0] * c[:, 2] < 0.0
        of_stand = low & ~(flat & faces_down)
        of_figure = np.where(face_key >= 0, face_key, np.maximum(np.maximum(k0, k1), k2))
        if bool(((of_figure < 0) & ~of_stand).any()):
            some = key[key >= 0]
            of_figure = np.where(of_figure < 0, int(some.min()) if some.size else -1, of_figure)
        face_key = np.where(of_stand, -1, of_figure)

    patches = {}
    for k in np.unique(np.concatenate([key, face_key])).tolist():
        if k < 0:
            continue
        o, plain = divmod(k, 2)
        look = lookups[o]
        used = key == k
        used[faces[face_key == k].reshape(-1)] = True
        rr = row_px[used]
        cc = col_px[used]
        patches[k] = cut_patch(
            look.plain if plain else look.front,
            look.j0,
            look.i0,
            float(rr.min()),
            float(rr.max()),
            float(cc.min()),
            float(cc.max()),
        )
    order = sorted(patches)
    side = int(tuning.texture_size)
    stand_color = None
    if scene.stand is not None:
        stand_color = np.array(recipe.base_color if recipe.base_color is not None else DEFAULT_BASE_COLOR, dtype=np.uint8)
    texture, stand_spot = paint([patches[k] for k in order], palette, side, stand_color)

    colors = np.zeros((n_vertices, 3), dtype=np.uint8)
    spot_x = np.zeros((faces.shape[0], 3), dtype=np.int64)
    spot_y = np.zeros((faces.shape[0], 3), dtype=np.int64)
    for k in order:
        patch = patches[k]
        mine = key == k
        if mine.any():
            tx, ty = patch.texel(row_px[mine], col_px[mine])
            colors[mine] = texture[ty, tx]
        tri = face_key == k
        if tri.any():
            corner = faces[tri]
            tx, ty = patch.texel(row_px[corner], col_px[corner])
            spot_x[tri] = tx
            spot_y[tri] = ty
    if stand_spot is not None:
        colors[key < 0] = stand_color
        spot_x[face_key < 0] = stand_spot[0]
        spot_y[face_key < 0] = stand_spot[1]
    # every corner points at the centre of a texture pixel
    uvs = np.empty((faces.shape[0], 3, 2), dtype=np.float32)
    uvs[:, :, 0] = (spot_x + 0.5) / side
    uvs[:, :, 1] = (spot_y + 0.5) / side

    mesh = Mesh(vertices=vertices, faces=faces, colors=colors, corner_uvs=uvs, texture=texture)
    size = mesh.size
    stats = ShapeStats(
        vertex_count=mesh.vertex_count,
        face_count=mesh.face_count,
        size_mm=(float(size[0]), float(size[1]), float(size[2])),
        volume_mm3=float(volume),
        components=count_pieces(mesh.faces, mesh.vertex_count),
        watertight=True,
        pixel_mm=float(layout.mm_per_step / to_px),
        voxel_mm=float(layout.mm_per_step),
        parts_built=tuple(built_names),
    )
    return ShapeResult(mesh=mesh, stats=stats, warnings=tuple(notes))


def _snap_stand(pos: np.ndarray, cell: np.ndarray, is_stand: np.ndarray, scene) -> np.ndarray:
    """Put the stand's side vertices exactly on the stand's true faces (exact
    radius / width), so that the stand has the promised size however coarse
    the grid is.  ``is_stand`` marks the vertices that may be moved (only
    those whose cell the stand's side really passes through are).  ``pos``
    is changed in place; the vertices that lie on the stand's side are
    returned (a true / false list)."""
    shape, half, _, _ = scene.stand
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
        return side
    side = np.zeros(pos.shape[0], dtype=bool)
    for axis, lo, hi, o_lo, o_hi in ((0, x_lo, x_hi, z_lo, z_hi), (2, z_lo, z_hi, x_lo, x_hi)):
        beside = (o_lo <= half) & (o_hi >= -half)
        for wall in (half, -half):
            hit = is_stand & beside & (lo <= wall) & (wall <= hi)
            pos[hit, axis] = wall
            side |= hit
    return side


def _finish(pos, quads, mm_per_step, height_mm, base_height_mm, y_top, is_stand, notes):
    """Scale to millimetres, put the lowest point at Y = 0 and the height at
    exactly ``height_mm``, and make triangles.

    X and Z use the planned scale.  Y is fitted to what was actually built:
    with a stand, its top lands exactly on ``base_height_mm`` and everything
    above it is fitted between there and ``height_mm``; without one the whole
    piece is fitted between 0 and ``height_mm``.

    Returns (vertices float32, faces int32, volume) or None when the result
    has no positive volume."""
    y = pos[:, 1]
    y_min = float(y.min())
    y_max = float(y.max())
    if not y_max - y_min > 1e-9:
        return None
    v = np.empty_like(pos)
    v[:, 0] = pos[:, 0] * mm_per_step
    v[:, 2] = pos[:, 2] * mm_per_step
    if y_top is not None and bool(is_stand.any()) and y_min < y_top - 1e-9 and y_max > y_top + 1e-9:
        v[:, 1] = np.where(
            y <= y_top,
            (y - y_min) * (base_height_mm / (y_top - y_min)),
            base_height_mm + (y - y_top) * ((height_mm - base_height_mm) / (y_max - y_top)),
        )
    else:
        v[:, 1] = (y - y_min) * (height_mm / (y_max - y_min))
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
