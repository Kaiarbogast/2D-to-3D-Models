"""Contract for the ``shape`` module: our own shape-building algorithm.

WHAT THE MODULE DOES (plain language)
    It takes the region map of the drawing and the recipe and produces the
    actual 3D model.  No AI is involved here: this is geometry.  The outline
    of the drawing is puffed up, spun or cut into a slab as the recipe says,
    separately listed parts are added in front or behind, a stand is put
    underneath, and the surface is coloured from the drawing - both as a
    colour per point and as a texture picture wrapped onto the model, which is
    what games and 3D programs want.

    The piece must look like what the player drew.  The builder works out
    DEPTH and nothing else: on the front of the model the texture shows the
    player's own picture, stroke for stroke (rule G14).  It is never tidied
    up, recoloured or filled in.

    A front view has no depth information, so depth is always an educated
    guess: wide areas become deep, narrow areas stay slim, and the recipe's
    thickness words scale that guess.

WHERE THE IMPLEMENTATION LIVES
    Package ``sketch2piece.shape`` must export one function with exactly the
    signature of :meth:`ShapeBuilder.build`::

        from sketch2piece.shape import build
        result = build(analysis, recipe)

HOW THE DRAWING MAPS INTO SPACE (see contracts/mesh.py for the axes)
    * picture left/right  -> X.   X = 0 is the middle of the drawing's
      bounding box - and when items were stacked on the piece
      (``analysis.layer_boxes`` is not empty), the middle of the piece's own
      drawing, ``analysis.base_box``, so that a piece does not jump sideways
      when it picks up a sword.  A spun body (style PAWN) turns about the
      vertical line X = 0; a spun part (build LATHE) turns about the vertical
      centre line of its own regions.
    * picture up/down     -> Y.   The lowest point of the finished piece
      (underside of the stand, or the flat-cut bottom) is at Y = 0.
    * toward the viewer   -> +Z.  Z = 0 is the mid-plane of the main body.
    * The whole piece is scaled so its total height is ``tuning.height_mm``.
    * ``stats.pixel_mm`` reports how many millimetres one working pixel of
      the drawing became.

THE SPOT IN FRONT OF A POINT (used by G9, G13 and G14)
    Every point (X, Y, Z) of the model lies in front of, or behind, one spot
    of the drawing - the working pixel

        col = cx + X / pixel_mm          row = r_top + (Y_top - Y) / pixel_mm

    where cx is the column of X = 0 (for a box with columns c0..c1 that is
    (c0 + c1 + 1) / 2), r_top is the top row of the box of the non-skipped
    regions and Y_top is ``tuning.height_mm``: spots are measured DOWN from
    the top, so the top edge of that box lies at Y = H.  (A thin feature at
    the very top is thickened by G17 and may reach a fraction of a grid
    spacing above H.)  Smoothing moves the surface a little, so this is
    accurate to about three working pixels.

THE BUILDING GRID (rule G15)
    The surface is built on a 3D grid.  ``tuning.mesh_step`` says how coarse
    that grid may be, in working pixels of the drawing: 1 = finest surface and
    most triangles, larger = coarser surface, fewer triangles, smaller files.
    In this file a STEP means ``tuning.mesh_step`` working pixels, that is
    ``tuning.mesh_step * stats.pixel_mm`` millimetres.  Small drawings are
    built on a finer grid than asked for, so that a piece never comes out
    blocky.  ``stats.voxel_mm`` reports the grid spacing actually used.
    Colour does not use this grid: it is always taken from the drawing at
    full detail.

COUNTING EDGES AND PIECES (used by G1 and G11)
    Vertices are told apart by their NUMBER (their row in ``vertices``), not
    by their position.  An edge is a pair of vertex numbers used by a
    triangle; two triangles are connected when they share a vertex number;
    ``components`` counts the groups of connected triangles.

VERTEX NORMALS (used by rule G13)
    The normal of a vertex is the sum of the normals of the triangles around
    it, each weighted by the triangle's area, scaled to length 1.  Its Z part,
    ``n_z``, says how much the surface faces the viewer there: +1 straight at
    the viewer, 0 side-on (the rim of the piece), -1 straight away.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import Field

from .common import ContractModel, Sketch2PieceError
from .mesh import Mesh
from .recipe import Recipe
from .sketch import SketchAnalysis

__all__ = [
    "ShapeStats",
    "ShapeResult",
    "ShapeBuilder",
    "ShapeError",
    "ShapeInputError",
    "ShapeEmptyError",
]


class ShapeError(Sketch2PieceError):
    """Base class for everything the shape module raises on purpose."""


class ShapeInputError(ShapeError):
    """``analysis`` is not a SketchAnalysis, or ``recipe`` is not a Recipe/None."""


class ShapeEmptyError(ShapeError):
    """Nothing could be built: every region was skipped."""


class ShapeStats(ContractModel):
    """Facts about the finished model, for reports and troubleshooting."""

    vertex_count: int = Field(ge=3)
    face_count: int = Field(ge=1)
    size_mm: tuple[float, float, float]
    """(width X, height Y, depth Z) of the bounding box."""
    volume_mm3: float
    """Enclosed volume (positive)."""
    components: int = Field(ge=1)
    """Number of separate connected pieces of surface.  1 = one solid lump."""
    watertight: bool
    """True when every edge is shared by exactly two triangles.  The builder
    guarantees this (G1), so it is always True; it is reported so that a
    person reading report.json can see it."""
    pixel_mm: float = Field(gt=0)
    """Size, in millimetres, that one working pixel of the drawing became."""
    voxel_mm: float = Field(gt=0)
    """Spacing, in millimetres, of the building grid that was actually used
    (see G15)."""
    parts_built: tuple[str, ...]
    """Names of the separately built parts (build INFLATE, LATHE or SLAB) that
    made it into the model, in recipe order.  PAINT and SKIP parts are never
    listed, and neither is the main body (it is always attempted)."""


class ShapeResult(ContractModel):
    mesh: Mesh
    stats: ShapeStats
    warnings: tuple[str, ...] = ()
    """Plain-language notes: ignored recipe entries, parts that vanished, ..."""


@runtime_checkable
class ShapeBuilder(Protocol):
    """The shape module's one public interface."""

    def build(self, analysis: SketchAnalysis, recipe: Recipe | None = None) -> ShapeResult:
        """Build the 3D model.

        Inputs
            analysis  the region map from the sketch module
            recipe    how to build it; None means ``Recipe()`` (all defaults)

        Output - a ShapeResult whose mesh satisfies ALL of the following.
        A "step" means ``tuning.mesh_step`` working pixels of the drawing
        (``tuning.mesh_step * stats.pixel_mm`` millimetres); H means
        ``recipe.tuning.height_mm``.

            G1  CLOSED AND WATERTIGHT.  The surface has no holes or loose
                edges: every edge is shared by exactly two triangles, and
                ``stats.watertight`` is True.  (Where two bits of the drawing
                touch at a single point the builder nudges the shape by a
                fraction of a voxel so that they either join properly or stay
                apart - 3D printers and game engines want this.)
            G2  RIGHT WAY OUT.  The signed volume computed from the triangles
                is positive and matches ``stats.volume_mm3`` within 1 %.
            G3  PLACED AND SIZED.  min Y is 0 (within 0.01 * H); the bounding
                box height is H within 1 % - also when a part was dropped or
                skipped; the model spans X = 0 (min < 0 < max; when items
                were stacked on the piece, promised only while something of
                the base drawing is left), and it spans
                Z = 0 whenever it has a main body or a stand (a piece made
                only of FRONT or BACK parts with no stand may sit entirely on
                one side).
            G4  COLOURS COME FROM THE DRAWING.  Every vertex colour is exactly
                one of: a colour of a non-skipped region of the analysis, or
                the stand colour (``recipe.base_color`` or DEFAULT_BASE_COLOR).
                The stand colour appears only when ``recipe.base`` is not NONE.
                With ``tuning.paint_outlines`` False, a colour that belongs
                only to OUTLINE regions is never used - not even on a
                separately built part made of outline regions, which takes
                the nearest FILL colour instead.  (The one exception: a
                drawing with no non-skipped FILL region has nothing to
                substitute and keeps its drawn colours.)
            G5  REPEATABLE.  The same inputs give byte-identical arrays
                (vertices, faces, colours, UVs and texture).
            G6  THICKNESS WORDS ARE ORDERED.  For the same analysis, with
                ``base`` NONE and no parts, the bounding-box depth (Z) strictly
                grows through FLAT < THIN < NORMAL < ROUND, for every style
                (promised for drawings that contain a filled circle of radius
                6 steps or more; tinier drawings may tie).
                Likewise a larger ``tuning.thickness_scale`` never gives a
                shallower model.
            G7  PAWNS ARE ROUND.  With style PAWN, thickness ROUND, base NONE
                and no parts, depth (Z) equals width (X) within 10 %.
            G8  THE STAND.  With base DISC or SQUARE the stand occupies
                Y from 0 up to ``base_height`` (``tuning.base_height_mm`` or
                0.08 * H), is centred on X = 0, Z = 0, and its half-width R is
                ``max(0.5 * tuning.base_scale * W, 0.18 * H)`` where W is the
                width in millimetres of the bounding box of the non-skipped
                regions (its width in working pixels times the size of a
                working pixel, ``stats.pixel_mm``).  When items were stacked
                on the piece (``analysis.layer_boxes`` is not empty) W is the
                width of ``analysis.base_box`` instead, so the stand stays
                the size of the piece itself.  So both the X and the Z
                size of the model are at least 1.9 * R; and the stand is not
                wider than that either: every vertex lying more than two grid
                spacings (``stats.voxel_mm``) below the stand's top has
                ``|X|`` and ``|Z|`` of at most R plus one grid spacing.
                With base NONE the bottom is cut flat instead (a flat face at
                Y = 0) and no stand colour is used.
            G9  THE BACK.  With ``back`` MIRROR, colours on the back (Z < 0)
                repeat the front: a detail colour seen on the front is also
                found on the back.  With PLAIN and no separately built parts,
                vertices more than two steps behind Z = 0 never carry a
                colour that belongs only to DETAIL or OUTLINE regions when a
                FILL region is near; the nearest FILL colour is used there
                instead.  A stroke standing on its own keeps its colour on
                the back too (G13 says what "near" and "on its own" mean).
                (A separately
                built part keeps its own colours all the way round, subject
                to G4.
                If the drawing has no non-skipped FILL region at all there is
                nothing to substitute, and the drawn colours are kept.)
            G10 SKIP MEANS GONE.  Regions in a SKIP part contribute neither
                shape nor colour; the remaining regions are built as if the
                skipped ones had never been drawn.
            G11 STATS ARE TRUE.  ``stats`` describes the returned mesh
                (counts, size, volume, components, watertight).
            G12 IT ALWAYS WORKS ON REAL DRAWINGS.  If the non-skipped regions
                contain a filled circle of radius 3 steps or more, ``build``
                returns a result (it does not raise).
            G13 NO DARK RIM - BUT A STROKE ON ITS OWN KEEPS ITS COLOUR.
                Outline strokes and details are painted only where the
                surface faces the viewer (the front, and the back under
                MIRROR).  With no separately built parts, a vertex whose
                normal is side-on (``|n_z| < 0.25``, normals as defined at the
                top of this file) never carries a colour that belongs only to
                OUTLINE or DETAIL regions when a FILL region is NEAR its spot
                of the drawing - so there is no dark band around the edge of
                a filled shape; the nearest FILL colour is used there
                instead.  NEAR means: a pixel of a non-skipped FILL region
                lies within N working pixels of the spot, where
                N = max(8, 0.05 * D) and D is as in G15.
                A stroke standing ON ITS OWN - no such pixel within 2 * N of
                the spot - keeps its drawn colour all the way round, on the
                rim and on the back, under PLAIN too: the arms and legs of a
                stick figure stay the colour the player drew them.  Checked
                as: a vertex whose spot is more than 2 * N from every pixel
                of a non-skipped FILL region carries the colour of the
                non-skipped region nearest to its spot.  Between N and 2 * N
                either may happen.  (As in G9: nothing is promised for a
                drawing with no non-skipped FILL region.)
            G14 THE TEXTURE SHOWS THE PLAYER'S OWN DRAWING.  ``mesh.texture``
                is a square picture of side ``tuning.texture_size`` and
                ``mesh.corner_uvs`` wraps it onto the model.  Around every
                used area the texture repeats the edge colour for a few
                pixels, so smooth sampling in a game does not pull in stray
                colours.
                (a) FLAT COLOURS - when the analysis has no ``picture``, or
                ``tuning.flat_colors`` is True, or ``tuning.paint_outlines``
                is False.  The texture follows the same colouring rules as
                the vertex colours (G4, G9, G10, G13) but at the full detail
                of the region map, so colour edges stay crisp however coarse
                the surface is.  Checked as: the texture colour found at any
                triangle corner's UV (nearest pixel) is one of the colours G4
                allows; and for at least 70 % of all triangle corners it
                equals that corner's vertex colour (promised for drawings
                that contain a filled circle of radius 6 steps or more).
                (b) THE PICTURE - in every other case.  Wherever the surface
                faces the viewer (``n_z >= 0.5``) the texture shows the
                picture itself at the spot of the drawing in front of that
                point: the player's own strokes and colours, not the
                flattened region colour.  Under ``back`` MIRROR the same
                holds where the surface faces away (``n_z <= -0.5``): the
                back shows the drawing straight through, so what is at a
                spot on the front is at the same spot on the back.
                Everywhere else the flat colours of (a) are used: where the
                surface is side-on (``|n_z| < 0.25``), on the back under
                PLAIN, on the stand, and where the spot in front is paper or
                a skipped region.  Between 0.25 and 0.5 either, or a blend
                of the two, may appear.  Checked as: take a picture that is
                one flat colour over large areas.  Of the triangle corners
                that lie above the stand, have ``n_z >= 0.5``, and whose
                spot lies in a non-skipped region and more than 5 working
                pixels inside such a flat area, at least 90 % show that
                picture colour (each channel within 6) at their UV (nearest
                texture pixel); under MIRROR the same holds for
                ``n_z <= -0.5``; and every corner with ``|n_z| < 0.25`` shows
                a colour G4 allows.
                The picture never changes the vertex colours: they stay the
                flat region colours of G4 - a simplified copy for programs
                that cannot show a texture.
            G15 THE GRID.  With D = the height and L = the larger of the
                height and the width, both in working pixels, of the bounding
                box of the non-skipped regions:
                  * ``stats.pixel_mm * D`` equals H minus the height of the
                    stand (0 with base NONE) within 5 %;
                  * ``stats.voxel_mm`` is never larger than one step
                    (``mesh_step * pixel_mm``, within 1 %);
                  * when L is at least ``32 * mesh_step`` the grid is exactly
                    as asked: ``voxel_mm`` equals one step within 1 %.  So for
                    such a drawing a larger ``mesh_step`` gives fewer
                    triangles;
                  * smaller drawings (L below ``32 * mesh_step``) are built
                    finer, on a grid that makes the piece roughly 32 or more
                    grid spacings along its LONGER side: ``voxel_mm`` is at
                    most ``pixel_mm * L / 32`` (within 5 %) and at least half
                    of that.
                Going by the longer side means a drawing and the same drawing
                turned on its side are built on the same grid, and a single
                drawn line (very wide, a few pixels tall) stays a small, quick
                model instead of one with millions of triangles.
                The one exception: if the model would exceed the size limits
                of contracts/mesh.py the grid is made coarser until it fits,
                and a warning says so.
            G16 A FRONT PART DOES NOT FATTEN THE BODY.  The body continues
                under a FRONT part only where the body's own regions surround
                it: holes that FRONT parts leave in the body's outline are
                filled in, and so is a narrow slot right across the body (a
                belt, a strap - up to about one and a half times the part's
                own width) so that the piece stays in one piece; nothing
                more.  Where a FRONT part sticks out
                past the body, only the part itself is built - so a flat
                sword held in front of a figure stays a flat sword.  Checked
                as: a FLAT FRONT part sticks out sideways from a NORMAL body
                as a bar of even width w (w of 8 steps or more); over the
                stretch of the bar that is more than w away from the body,
                the model's depth (its Z extent there) is at most 0.5 * w.
            G17 NOTHING DRAWN IS LOST.  A feature too thin for the grid is
                built at the thinnest size the grid can hold instead of being
                left out: a one-pixel hair becomes a thin ridge, not nothing.
                So the top and bottom of the drawing are always in the model
                (which is what lets G3 and G15 hold together).  Checked as:
                seen from the front, every pixel of a non-skipped region has
                model surface within 2 steps of its spot - some point of some
                triangle whose spot ("THE SPOT IN FRONT OF A POINT") is that
                near.  For a spun body or part (LATHE) the promise is per
                row: every row of the drawing that holds one of its pixels
                has model surface within 2 steps of that row's height.  A
                separately built part that has to be dropped ("Forgiving the
                recipe" below) is painted on the body, where the same promise
                holds.

        Forgiving the recipe (a note in ``warnings``, never an error)
            * a part names a region id the analysis does not have -> that id
              is ignored; a part left with no regions is ignored
            * a region appears in more than one part -> the first part keeps it
            * a separately built part is too small/thin to survive -> it is
              dropped and its regions are painted on the body instead

        Meaning of the recipe - see contracts/recipe.py; in short
            * main body = all non-skipped regions not claimed by an INFLATE /
              LATHE / SLAB part, built by ``STYLE_BUILD[recipe.style]`` at
              ``recipe.thickness`` (FRONT parts do not cut a hole in the body:
              the body continues underneath them - G16 says how far)
            * a paint region that lies inside a separately built region
              (``Region.inside``) travels with that part: the emblem on a
              shield stays on the shield
            * depth = THICKNESS_FACTOR[word] * part.thickness_scale *
              tuning.thickness_scale * (the natural round depth at that spot)
            * FRONT parts sit toward +Z, BACK parts toward -Z, MIDDLE parts in
              the plane of the body

        Errors
            ShapeInputError  ``analysis`` is not a SketchAnalysis instance, or
                             ``recipe`` is neither None nor a Recipe instance
            ShapeEmptyError  nothing is left to build: every region is
                             skipped (G17 means "too thin" is no longer a
                             reason)
            ShapeError       (the base class itself) only if the builder fails
                             internally, for example by running out of
                             memory; the message says what happened

        Nothing else may escape, whatever the label map looks like (noise,
        single-pixel lines, a completely filled raster, 32 regions, ...).
        Inputs are never modified; nothing is written to disk.

        Cost: time and memory grow steeply with (raster size /
        ``mesh_step``), and triangle count with its square.  A 256-pixel
        analysis at ``mesh_step`` 2 should build in a few seconds on a laptop
        and give roughly a hundred thousand triangles; ``mesh_step`` 8 gives
        a model of roughly ten thousand, light enough for a simple game.
        """
        ...
