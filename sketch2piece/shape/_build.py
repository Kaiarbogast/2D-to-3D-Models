"""The shape builder: region map + recipe -> coloured, closed 3-D model.

Outline of one build (see contracts/shape.py for what is promised):

 1. read the recipe: which regions are skipped, which are separate parts
 2. crop to what is left of the drawing and choose the building grid
    (``tuning.mesh_step`` working pixels per grid spacing; finer for
    drawings that are small along their longer side, coarser only when the
    model would get too big)
 3. decide which pixel belongs to which piece (body or part); the body
    carries on underneath a FRONT part only where the body itself surrounds
    it (rule G16)
 4. per piece: how far inside the outline (s) and how deep (h) every pixel is
 5. place parts in front of / behind the body, add the stand or the flat cut
 6. walk the 3-D grid and wrap a closed, watertight surface around everything
 7. smooth, scale to millimetres, measure
 8. colour: every point of the surface is looked up in the drawing at full
    detail; the lookups become the texture picture, and the colour of each
    corner point is read from that same picture
 9. when the analysis carries the player's own picture (and the recipe does
    not ask for flat colours), the texture is painted once more: the same
    maps, but wherever the surface faces the viewer they show the picture
    itself instead of the flat region colours (rule G14 b).  The colours per
    corner point stay the flat ones.

THE BUILDER WORKS OUT DEPTH AND NOTHING ELSE
    Nothing here tidies, recolours, straightens or fills in the drawing.
    Seen from the front, a point of the model at (X, Y) shows the working
    pixel that was drawn there; the only liberties taken are the ones the
    contract names (a thin thing is built as thick as the grid can hold, the
    foot sinks a little into the stand, the outline loses its pixel
    staircase).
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

from ._color import far_from_fill, make_lookup
from ._distance import grow_within, nearest_seed, pixel_components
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
    normals,
    quad_edges,
    signed_volume,
    taubin,
    triangulate,
)
from ._texture import Drawing, cut_patch, lay_out, paint, regions_at

_GRID_AS_ASKED = 32
"""Drawings at least this many steps along their longer side are built on
exactly the grid asked for."""
_SMALL_TALL = 34
"""Smaller drawings are built on a grid that makes their longer side this
many spacings long (a little over the 32 that rule G15 asks for)."""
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
_SHOW = 0.49
"""Where the Z part of the normal is at least this, the texture must show
the player's picture (the contract's line is 0.5)."""
_SPOT_REACH = 3.0
"""The surface lies in front of its spot of the drawing only to within a
pixel or two (the contract says "about three working pixels"), so the
player's picture is carried this many working pixels out onto the paper:
a point of the surface that ends up just beside a stroke still shows that
stroke's own colours."""
_DOT_TRIES = 4
"""A side-on corner whose texture pixel is needed for the picture is moved
outward by up to this many texture pixels to find one of its own."""
_SLOT = 0.75
"""Rule G16: the body is closed up underneath a FRONT part across gaps of up
to twice this many times the part's own width (so the slot a belt or a blade
cuts right across the body is filled, and nothing further than three
quarters of the part's width from the body's own pixels ever is)."""
_PAD = 2
"""Empty pixels kept round the cropped drawing."""
_LOOK_MOST = 1040
"""Most pixels the colour lookup pictures are widened by on one side when
the figure reaches beyond the drawing's own box (twice the largest drawing;
a point even further out takes the colour found at the picture's edge)."""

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
        The mesh satisfies guarantees G1-G17 of ``contracts/shape.py``; in
        particular it is always watertight, and nothing that was drawn is
        left out.  The same inputs always give byte-identical arrays.

        When ``analysis.picture`` is there - and ``tuning.flat_colors`` is
        False and ``tuning.paint_outlines`` True - the texture shows the
        player's own picture wherever the surface faces the viewer (and
        faces away, with ``back`` MIRROR); everywhere else, and in every
        other case, it shows the flat region colours.  The colours per
        vertex are the flat region colours either way.

    Errors
        ShapeInputError  ``analysis`` is not a SketchAnalysis (None, a dict, a
                         path, anything else), ``recipe`` is neither None nor a
                         Recipe, or either object fails its own validity check
                         (for example one assembled without validation).
        ShapeEmptyError  nothing is left to build: every region is skipped.
                         (A drawing is never "too thin": thin things are
                         built as thick as the grid can hold.)
        ShapeError       (the common base class) only if the builder itself
                         fails unexpectedly, e.g. the computer runs out of
                         memory; the original cause is attached.

    Empty / None / malformed input never crashes: it raises ShapeInputError
    (that includes a picture of the wrong size or kind on an analysis that
    was assembled without validation).
    Inputs are not modified and nothing is written to disk.
    """
    if not isinstance(analysis, SketchAnalysis):
        raise ShapeInputError(f"analysis must be a SketchAnalysis, got {type(analysis).__name__}")
    if recipe is None:
        recipe = Recipe()
    elif not isinstance(recipe, Recipe):
        raise ShapeInputError(f"recipe must be a Recipe or None, got {type(recipe).__name__}")
    try:
        # (the picture is deliberately left out when an analysis is written
        # out as a dict, so it is handed over by itself and checked with the rest)
        facts = analysis.model_dump(warnings=False)
        facts["picture"] = analysis.picture
        analysis = SketchAnalysis.model_validate(facts)
        recipe = Recipe.model_validate(recipe.model_dump(warnings=False))
    except Exception as exc:
        raise ShapeInputError(f"the analysis or recipe handed in is not valid: {exc}") from None
    try:
        return _build(analysis, recipe)
    except ShapeError:
        raise
    except Exception as exc:
        raise ShapeError(f"the shape builder failed unexpectedly ({type(exc).__name__}: {exc})") from exc


def _grid(long_px: int, mesh_step: int) -> tuple[float, int]:
    """The building grid for a drawing whose longer side (the larger of its
    height and its width) is ``long_px`` working pixels.

    Returns (spacing, split): the grid spacing in working pixels, and how
    many pieces each working pixel is split into for the 2-D work (so that a
    tiny drawing is still worked on at a sensible resolution).

    A drawing at least 32 steps along its longer side gets exactly the
    spacing asked for.  A smaller one gets a finer grid that makes its longer
    side about 34 spacings long.  Going by the longer side, a drawing and the
    same drawing turned on its side get the same grid, and a single drawn
    line - very wide, a pixel or two tall - stays a small model.
    """
    asked = float(mesh_step)
    spacing = asked if long_px >= _GRID_AS_ASKED * mesh_step else min(asked, long_px / float(_SMALL_TALL))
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


def _body_under(own: np.ndarray, front: list[int]) -> np.ndarray:
    """Rule G16: the pixels of FRONT parts that the body carries on
    underneath.

    Inputs
        own    owner per pixel of the drawing (-1 nothing, 0 body, n part n)
        front  the owner numbers of the FRONT parts

    Output
        a bool picture: True on the pixels of FRONT parts that lie in a hole
        the parts leave in the body's own outline -

        * pixels that cannot be reached from outside the drawing without
          crossing the body (an emblem in the middle of a chest), and
        * pixels in a gap right across the body, or a notch in its edge, that
          is no wider than about one and a half times the part itself (the
          slot left by a belt, or by a blade held across the body).

        Where a part sticks out past the body nothing is marked, so only the
        part itself is built there.  With no body, or no FRONT part, nothing
        is marked.
    """
    body = own == 0
    under = np.zeros(own.shape, dtype=bool)
    ahead = np.isin(own, front)
    if not ahead.any() or not body.any():
        return under
    free = ~body
    blob = pixel_components(free, corners=False)
    under |= free & (blob != blob[0, 0]) & ahead  # (the picture has an empty margin: its corner is outside)
    for number in front:
        mine = own == number
        if not mine.any():
            continue
        # close the body up with a disc as wide as the gap this part can cut
        reach = _SLOT * 2.0 * inscribed_radius(mine) + 0.5
        pad = int(np.ceil(reach)) + 2
        limit = np.float32(reach * reach)
        near = nearest_seed(np.pad(body, pad), cap=reach + 1.0, want_index=False)[0] <= limit
        closed = nearest_seed(~near, cap=reach + 1.0, want_index=False)[0] > limit
        under |= closed[pad:-pad, pad:-pad] & mine
    return under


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
    long_side = max(hs, ws)
    spacing, u = _grid(long_side, mesh_step)
    # the drawing as it is worked on: cropped, row 0 = bottom, a small margin
    lab = np.pad(np.where(drawn, labels, 0)[r0 : r1 + 1, c0 : c1 + 1][::-1], _PAD, mode="constant").astype(np.uint8)
    palette = np.zeros((n_regions + 1, 3), dtype=np.uint8)
    for r in analysis.regions:
        palette[r.id] = r.color

    def fine(a: np.ndarray) -> np.ndarray:
        """A picture of the drawing, split into ``u`` x ``u`` working pixels."""
        return a if u == 1 else np.repeat(np.repeat(a, u, axis=0), u, axis=1)

    shape_u = (lab.shape[0] * u, lab.shape[1] * u)
    # X = 0 is the middle of the drawing - or, when items were stacked on the
    # piece, the middle of the piece's own drawing, which also sizes the stand
    layered = bool(analysis.layer_boxes)
    if layered:
        box = analysis.base_box
        middle = 0.5 * (box[0] + box[2] + 1) - c0  # in columns from the left edge of what is built
        stand_px = box[2] - box[0] + 1
    else:
        middle = 0.5 * ws
        stand_px = ws
    cx = (_PAD + middle) * u - 0.5  # column of X = 0 in split pixels
    # (a piece that has lost its whole base drawing is left where its items are)
    keep_centred = not layered or any(r.layer == 0 and r.id not in skipped for r in analysis.regions)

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
        ahead = [number for number, part in enumerate(active, start=1) if part.layer is Layer.FRONT]
        under = fine(_body_under(own0, ahead)) if ahead else None  # where the body carries on under FRONT parts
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
                steps, body_steps = _join_steps(mine, u, long_side * u)
                if part.layer is Layer.FRONT:
                    # a FRONT part lies on the body where the body carries on
                    # under it; only one that hardly does (it is held out
                    # beside the body) has to grow into the body to hold on
                    body_steps = 0
                    lies_on = int(np.count_nonzero(mine & under))
                    if lies_on >= min(np.pi * steps * steps, 0.5 * int(np.count_nonzero(mine))):
                        steps = 0
                if steps > 0:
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
        if under is not None:
            body_mask |= under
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
                # in front of the body where it lies on the body (or, if it
                # only holds on to the body's edge, where it holds on)
                both = (hp > 0) & (hb > 0)
                under = both & (own == number)
                if not under.any():
                    under = both
                z = 0.5 * t_body
                if under.any():
                    b = hb[under].astype(np.float64)
                    p = hp[under].astype(np.float64)
                    z = max(float(np.percentile(b - 0.3 * p, 90)), 0.7 * float(np.median(b)))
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
    # (rule G17: thin things are built as thick as the grid can hold, so
    # there is always something to build; if there is not, that is a fault
    # of this module and not something wrong with the drawing)
    nothing = "nothing of the drawing reached the building grid (an internal fault of the shape builder)"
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
            raise ShapeError(nothing)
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
            stand_px * u / step,
            hs * u / step,
            _SINK_STEPS * mesh_step * u / step,
            (_PAD * u - 0.5) / step,
        )
        if layout is None:
            raise ShapeError(nothing)
        if layout.quads_floor > _MAX_QUADS:
            coarser *= max(1.03, 1.01 * (layout.quads_floor / _MAX_QUADS) ** 0.5)
            continue
        bounds = frame_bounds(layout.scene)
        if bounds is None:
            raise ShapeError(nothing)
        nodes = float(bounds[1] - bounds[0] + 1) * (bounds[3] - bounds[2] + 1) * (bounds[5] - bounds[4] + 1)
        if nodes > _NODE_BUDGET:
            coarser *= max(1.05, 1.02 * (nodes / _NODE_BUDGET) ** (1.0 / 3.0))
            continue
        got = extract(layout.scene, _MAX_QUADS)
        if got is None:
            raise ShapeError(nothing)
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
        raise ShapeError("the piece could not be built within the size limits")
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

    result = _finish(smooth, surface.quads, layout.mm_per_step, height_mm, base_h, y_top, is_stand, notes, keep_centred)
    if result is None and int(tuning.smooth) > 0:
        smooth = pos
        result = _finish(smooth, surface.quads, layout.mm_per_step, height_mm, base_h, y_top, is_stand, notes, keep_centred)
    if result is None:
        raise ShapeError("the piece came out without any volume (an internal fault of the shape builder)")
    vertices, faces, volume = result
    if vertices.shape[0] > MAX_VERTICES or faces.shape[0] > MAX_FACES:
        raise ShapeError("the model came out larger than the size limits allow")
    use = edge_use(faces, vertices.shape[0])
    if not bool((use == 2).all()):
        raise ShapeError("the surface did not come out watertight (an internal fault of the shape builder)")

    # ---- 8. colour: lookups -> texture -> colour per point --------------------
    n_vertices = vertices.shape[0]
    normal = normals(vertices, faces)
    nz = normal[:, 2]
    to_px = step / u  # working pixels per grid spacing
    col_px = ((smooth[:, 0] + scene.cx) * step + 0.5) / u - 0.5  # position in ``lab`` (pixel centres whole)
    row_px = (smooth[:, 1] * step + 0.5) / u - 0.5
    mirror = recipe.back is BackMode.MIRROR
    facing = nz >= _FACING
    if mirror:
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
    # The lookup pictures must reach as far as the figure does.  Usually it
    # stays inside the drawing's own box; but a body spun round a line that
    # is not the middle of the drawing (a piece with items stacked on it)
    # sweeps out well beyond that box, and a thin thing built on a coarse
    # grid a little beyond it.  The pictures are then made that much larger,
    # so that every point finds the colour that belongs nearest to it.
    lab_c, own_c, down, left = lab, own0, 0, 0
    figure = owner != stand_owner
    if bool(figure.any()):
        rows_f, cols_f = row_px[figure], col_px[figure]
        down = _beyond(-0.5 - float(rows_f.min()))
        up = _beyond(float(rows_f.max()) - (lab.shape[0] - 0.5))
        left = _beyond(-0.5 - float(cols_f.min()))
        right = _beyond(float(cols_f.max()) - (lab.shape[1] - 0.5))
        if down or up or left or right:
            lab_c = np.pad(lab, ((down, up), (left, right)), mode="constant")
            own_c = np.pad(own0, ((down, up), (left, right)), mode="constant", constant_values=-1)
    alone = far_from_fill(lab_c, kinds, hs) if has_fill else None  # where a stroke stands on its own (G13)
    lookups = {}
    key = np.full(n_vertices, -1, dtype=np.int64)  # which colour map a point uses; -1 = stand
    way = np.full(n_vertices, -1, dtype=np.int64)  # the same, never sharing one map between front and rim
    for o in sorted(present):
        if o == stand_owner:
            continue
        sel = owner == o
        is_body = body is not None and o == 0
        if is_body:
            lookups[o] = make_lookup(
                lab_c, own_c == 0, kinds, built_lut, bool(tuning.paint_outlines), has_fill, 0, True, alone
            )
            drawn_here = as_drawn_body[sel]
        else:
            number = o - first_part + 1
            margin = int(np.ceil(steps_of[number - 1] / u)) + 5
            lookups[o] = make_lookup(
                lab_c, own_c == number, kinds, built_lut, bool(tuning.paint_outlines), has_fill, margin, False, alone
            )
            drawn_here = as_drawn[sel]
        # (positions are counted from the drawing's own first pixel)
        lookups[o].j0 -= down
        lookups[o].i0 -= left
        way[sel] = np.where(drawn_here, 2 * o, 2 * o + 1)
        key[sel] = 2 * o if lookups[o].same else way[sel]

    of_stand = None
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

    def cut(corner_key: np.ndarray, point_key: np.ndarray | None) -> dict:
        """The colour maps for one way of sharing out the triangles: for
        every map number, the piece of its lookup picture that the triangles
        (and, with ``point_key``, the corner points) given to it reach."""
        numbers = corner_key if point_key is None else np.concatenate([point_key, corner_key])
        maps = {}
        for k in np.unique(numbers).tolist():
            if k < 0:
                continue
            o, plain = divmod(k, 2)
            look = lookups[o]
            used = np.zeros(n_vertices, dtype=bool) if point_key is None else point_key == k
            used[faces[corner_key == k].reshape(-1)] = True
            rr = row_px[used]
            cc = col_px[used]
            maps[k] = cut_patch(
                look.plain if plain else look.front,
                look.j0,
                look.i0,
                float(rr.min()),
                float(rr.max()),
                float(cc.min()),
                float(cc.max()),
            )
        return maps

    face_key = _face_keys(key, faces, of_stand)
    patches = cut(face_key, key)
    order = sorted(patches)
    side = int(tuning.texture_size)
    stand_color = None
    if scene.stand is not None:
        stand_color = np.array(recipe.base_color if recipe.base_color is not None else DEFAULT_BASE_COLOR, dtype=np.uint8)
    colors = np.zeros((n_vertices, 3), dtype=np.uint8)
    show_picture = analysis.picture is not None and not tuning.flat_colors and bool(tuning.paint_outlines)
    shown = None
    if not show_picture:
        # (a) flat colours: the texture is the flat maps, and the colour of
        # a corner point is read from it
        texture, stand_spot, _ = paint([patches[k] for k in order], palette, side, stand_color)
        for k in order:
            mine = key == k
            if mine.any():
                tx, ty = patches[k].texel(row_px[mine], col_px[mine])
                colors[mine] = texture[ty, tx]
    else:
        # (b) the player's picture.  The colours per corner point are worked
        # out exactly as in (a) - from the flat maps laid out as (a) lays
        # them out - but those maps are not painted ...
        lay_out([patches[k] for k in order], side, stand_color is not None)
        for k in order:
            mine = key == k
            if mine.any():
                tx, ty = patches[k].texel(row_px[mine], col_px[mine])
                colors[mine] = palette[regions_at(patches[k], tx, ty)]
        # ... the texture is painted from maps of its own: a triangle with a
        # corner that faces the viewer (or faces away, when the back mirrors
        # the front) uses the front map of its piece, which shows the picture
        shows = (nz >= _SHOW) | (nz <= -_SHOW) if mirror else nz >= _SHOW
        face_key = _face_keys(way, faces, of_stand)
        to_front = shows[faces].any(axis=1) & (face_key >= 0) & (face_key % 2 == 1)
        face_key = np.where(to_front, face_key - 1, face_key)
        patches = cut(face_key, None)
        order = sorted(patches)
        drawing = Drawing(analysis.picture, int(analysis.picture_scale), drawn, r1 + _PAD, c0 - _PAD, _SPOT_REACH)
        texture, stand_spot, shown = paint(
            [patches[k] for k in order], palette, side, stand_color, drawing, [k % 2 == 0 for k in order]
        )

    spot_x = np.zeros((faces.shape[0], 3), dtype=np.int64)
    spot_y = np.zeros((faces.shape[0], 3), dtype=np.int64)
    for k in order:
        tri = face_key == k
        if tri.any():
            corner = faces[tri]
            tx, ty = patches[k].texel(row_px[corner], col_px[corner])
            spot_x[tri] = tx
            spot_y[tri] = ty
    if stand_spot is not None:
        colors[key < 0] = stand_color
        spot_x[face_key < 0] = stand_spot[0]
        spot_y[face_key < 0] = stand_spot[1]
    if shown is not None:
        _flat_dots(texture, shown, spot_x, spot_y, faces, face_key, patches, normal, shows, ~as_drawn, colors)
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


def _beyond(overshoot: float) -> int:
    """Whole pixels to add to a lookup picture on a side where the figure
    reaches ``overshoot`` pixels past it (nothing when it does not; never
    more than ``_LOOK_MOST``)."""
    if not overshoot > 0.0:
        return 0
    return int(min(_LOOK_MOST, np.ceil(overshoot)))


def _face_keys(key: np.ndarray, faces: np.ndarray, of_stand: np.ndarray | None) -> np.ndarray:
    """Which colour map every triangle uses.

    A triangle takes the map most of its corners use (``key`` per corner
    point; -1 = the stand), so that its three corners always lie in one map
    of the texture.  With a stand, ``of_stand`` says which triangles are the
    stand's (read off the shape); those get -1 and all others a map of the
    figure."""
    k0, k1, k2 = key[faces[:, 0]], key[faces[:, 1]], key[faces[:, 2]]
    face_key = np.where((k0 == k1) | (k0 == k2), k0, np.where(k1 == k2, k1, k0))
    if of_stand is None:
        return face_key
    of_figure = np.where(face_key >= 0, face_key, np.maximum(np.maximum(k0, k1), k2))
    if bool(((of_figure < 0) & ~of_stand).any()):
        some = key[key >= 0]
        of_figure = np.where(of_figure < 0, int(some.min()) if some.size else -1, of_figure)
    return np.where(of_stand, -1, of_figure)


def _flat_dots(texture, shown, spot_x, spot_y, faces, face_key, patches, normal, shows, plain, colors) -> None:
    """Rule G14 (b): a corner where the surface is side-on (or, with a plain
    back, faces away) must show a flat colour, even when its triangle uses a
    map that shows the player's picture.

    Every such corner gets a texture pixel of its own, painted in the flat
    colour of its corner point: the pixel at its spot - or, when a corner
    that faces the viewer needs that very pixel for the picture, the next
    free one outward (along the surface normal, at most ``_DOT_TRIES``
    pixels away, inside its own map).  ``texture``, ``spot_x`` and
    ``spot_y`` are changed in place.

    ``shows`` marks the corner points where the picture must be seen,
    ``plain`` the ones that must be flat (the rest may be either).
    """
    side = texture.shape[0]
    tri = np.flatnonzero((face_key >= 0) & (face_key % 2 == 0))
    if tri.size == 0:
        return
    corner = faces[tri]
    tx = spot_x[tri]
    ty = spot_y[tri]
    on_picture = shown[ty, tx]
    flat = plain[corner] & on_picture
    if not flat.any():
        return
    wanted = np.zeros((side, side), dtype=bool)  # pixels where a corner must show the picture
    keep = shows[corner] & on_picture
    wanted[ty[keep], tx[keep]] = True
    # the map each triangle lies in (dots stay inside it)
    x_lo = np.zeros(tri.size, dtype=np.int64)
    x_hi = np.zeros(tri.size, dtype=np.int64)
    y_lo = np.zeros(tri.size, dtype=np.int64)
    y_hi = np.zeros(tri.size, dtype=np.int64)
    numbers = face_key[tri]
    for k, patch in patches.items():
        sel = numbers == k
        x_lo[sel], x_hi[sel] = patch.x0, patch.x0 + patch.wide - 1
        y_lo[sel], y_hi[sel] = patch.y0, patch.y0 + patch.high - 1
    row, col = np.nonzero(flat)
    point = corner[row, col]
    px = tx[row, col]
    py = ty[row, col]
    # outward, seen in the texture: +X is to the right, +Y is up (rows run
    # down); a point that faces straight away has no outward: it goes right
    dx = normal[point, 0]
    dy = -normal[point, 1]
    length = np.hypot(dx, dy)
    sure = length > 0.05
    dx = np.where(sure, dx / np.maximum(length, 0.05), 1.0)
    dy = np.where(sure, dy / np.maximum(length, 0.05), 0.0)
    best_x = px.copy()
    best_y = py.copy()
    found = ~wanted[py, px]
    for n in range(1, _DOT_TRIES + 1):
        if bool(found.all()):
            break
        qx = np.clip(px + np.rint(n * dx).astype(np.int64), x_lo[row], x_hi[row])
        qy = np.clip(py + np.rint(n * dy).astype(np.int64), y_lo[row], y_hi[row])
        ok = ~found & ~wanted[qy, qx]
        best_x[ok] = qx[ok]
        best_y[ok] = qy[ok]
        found |= ok
    texture[best_y, best_x] = colors[point]
    tx[row, col] = best_x
    ty[row, col] = best_y
    spot_x[tri] = tx
    spot_y[tri] = ty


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


def _finish(pos, quads, mm_per_step, height_mm, base_height_mm, y_top, is_stand, notes, keep_centred=True):
    """Scale to millimetres, put the lowest point at Y = 0 and the height at
    exactly ``height_mm``, and make triangles.

    X and Z use the planned scale.  Y is fitted to what was actually built:
    with a stand, its top lands exactly on ``base_height_mm`` and everything
    above it is fitted between there and ``height_mm``; without one the whole
    piece is fitted between 0 and ``height_mm``.

    A piece that does not reach across X = 0 (or Z = 0) is moved so that it
    does, with a note - except left-right when ``keep_centred`` is False (a
    piece with stacked items whose own drawing is gone stays where its items
    were drawn).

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
    spans = (0, 2) if keep_centred else (2,)
    for axis, name in ((0, "left-right"), (2, "front-back")):
        lo = float(v[:, axis].min())
        hi = float(v[:, axis].max())
        if axis in spans and not lo < 0.0 < hi:
            v[:, axis] -= 0.5 * (lo + hi)
            note = f"What survived of the drawing sits off-centre; the piece was re-centred {name}."
            if note not in notes:
                notes.append(note)
    v32 = v.astype(np.float32)
    faces = triangulate(quads, v).astype(np.int32)
    if not np.isfinite(v32).all() or faces.shape[0] < 1 or v32.shape[0] < 3:
        return None
    for axis in spans:
        if not float(v32[:, axis].min()) < 0.0 < float(v32[:, axis].max()):
            return None
    volume = signed_volume(v32, faces)
    if not volume > 0.0:
        return None
    return v32, faces, volume
