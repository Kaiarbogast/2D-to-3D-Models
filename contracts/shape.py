"""Contract for the ``shape`` module: our own shape-building algorithm.

WHAT THE MODULE DOES (plain language)
    It takes the region map of the drawing and the recipe and produces the
    actual 3D model.  No AI is involved here: this is geometry.  The outline
    of the drawing is puffed up, spun or cut into a slab as the recipe says,
    separately listed parts are added in front or behind, a stand is put
    underneath, and the surface is coloured from the drawing.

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
      bounding box.
    * picture up/down     -> Y.   The lowest point of the finished piece
      (underside of the stand, or the flat-cut bottom) is at Y = 0.
    * toward the viewer   -> +Z.  Z = 0 is the mid-plane of the main body.
    * The whole piece is scaled so its total height is ``tuning.height_mm``.
    * One working pixel of the drawing becomes one "voxel" of building
      resolution; ``stats.voxel_mm`` reports its size in millimetres.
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
    """Nothing could be built: every region was skipped, or everything drawn
    is too thin to survive at the working resolution."""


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
    """True when every edge is shared by exactly two triangles."""
    voxel_mm: float = Field(gt=0)
    """Size of one building step in millimetres."""
    parts_built: tuple[str, ...]
    """Names of the separately built parts that made it into the model, in
    recipe order ('body' is not listed; it is always attempted)."""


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
        "voxel" means ``stats.voxel_mm``; H means ``recipe.tuning.height_mm``.

            G1  CLOSED.  The surface has no holes or loose edges: every edge
                is shared by an even number of triangles (two, except at rare
                pinch points).  ``stats.watertight`` is True exactly when it
                is two everywhere.
            G2  RIGHT WAY OUT.  The signed volume computed from the triangles
                is positive and matches ``stats.volume_mm3`` within 1 %.
            G3  PLACED AND SIZED.  min Y is 0 (within 0.01 * H); the bounding
                box height is H within 1 %; the model spans X = 0 and Z = 0
                (min < 0 < max on both axes).
            G4  COLOURS COME FROM THE DRAWING.  Every vertex colour is exactly
                one of: a colour of a non-skipped region of the analysis, or
                the stand colour (``recipe.base_color`` or DEFAULT_BASE_COLOR).
                The stand colour appears only when ``recipe.base`` is not NONE.
                With ``tuning.paint_outlines`` False, a colour that belongs
                only to OUTLINE regions is never used.
            G5  REPEATABLE.  The same inputs give byte-identical arrays.
            G6  THICKNESS WORDS ARE ORDERED.  For the same analysis, with
                ``base`` NONE and no parts, the bounding-box depth (Z) strictly
                grows through FLAT < THIN < NORMAL < ROUND, for every style
                (promised for drawings that contain a filled circle of radius
                6 working pixels or more; tinier drawings may tie).
                Likewise a larger ``tuning.thickness_scale`` never gives a
                shallower model.
            G7  PAWNS ARE ROUND.  With style PAWN, thickness ROUND, base NONE
                and no parts, depth (Z) equals width (X) within 10 %.
            G8  THE STAND.  With base DISC or SQUARE the stand occupies
                Y from 0 up to ``base_height`` (``tuning.base_height_mm`` or
                0.08 * H), is centred on X = 0, Z = 0, and its half-width R is
                ``max(0.5 * tuning.base_scale * W, 0.18 * H)`` where W is the
                width in millimetres of the drawing's bounding box.  So both
                the X and the Z size of the model are at least 1.9 * R.
                With base NONE the bottom is cut flat instead (a flat face at
                Y = 0) and no stand colour is used.
            G9  THE BACK.  With ``back`` MIRROR, colours on the back (Z < 0)
                repeat the front: a detail colour seen on the front is also
                found on the back.  With PLAIN and no separately built parts,
                vertices more than two voxels behind Z = 0 never carry a
                colour that belongs only to DETAIL or OUTLINE regions; the
                nearest FILL colour is used there instead.  (A separately
                built part always keeps its own colour all the way round.)
            G10 SKIP MEANS GONE.  Regions in a SKIP part contribute neither
                shape nor colour; the remaining regions are built as if the
                skipped ones had never been drawn.
            G11 STATS ARE TRUE.  ``stats`` describes the returned mesh
                (counts, size, volume, components, watertight).
            G12 IT ALWAYS WORKS ON REAL DRAWINGS.  If the non-skipped regions
                contain a filled circle of radius 3 working pixels or more,
                ``build`` returns a result (it does not raise).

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
              the body continues underneath them)
            * depth = THICKNESS_FACTOR[word] * part.thickness_scale *
              tuning.thickness_scale * (the natural round depth at that spot)
            * FRONT parts sit toward +Z, BACK parts toward -Z, MIDDLE parts in
              the plane of the body

        Errors
            ShapeInputError  ``analysis`` is not a SketchAnalysis instance, or
                             ``recipe`` is neither None nor a Recipe instance
            ShapeEmptyError  nothing is left to build (all regions skipped, or
                             everything too thin to survive)

        Nothing else may escape, whatever the label map looks like (noise,
        single-pixel lines, a completely filled raster, 32 regions, ...).
        Inputs are never modified; nothing is written to disk.

        Cost: time and memory grow with the cube of the raster size.  A
        128-pixel analysis should build in well under a minute on a laptop.
        """
        ...
