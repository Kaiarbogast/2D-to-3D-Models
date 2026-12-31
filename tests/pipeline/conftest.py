"""Shared fixtures for the black-box tests of the ``pipeline`` module.

Two kinds of helpers live here:

* ``world`` - stand-ins for the seven functions in ``contracts.pipeline.Deps``.
  They record every call (name and arguments) and hand back valid contract
  objects, so ``build_piece`` / ``write_prompt`` can be checked rule by rule
  (L1-L8) without any real image, AI or geometry work.
* helpers for driving the real command line (``main``): tiny sketches drawn
  with Pillow, a stand-in Blender program, a stand-in model server that
  listens on this computer only, and ``run_cli`` which calls ``main`` and
  captures what it prints - and anything it wrongly raises.

Test files cannot import each other (pytest runs with
``--import-mode=importlib``), so everything shared is handed out as fixtures.
"""

from __future__ import annotations

import codecs
import contextlib
import http.server
import io
import itertools
import json
import locale
import math
import os
import socket
import stat
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from contracts.blender import BLENDER_ENV_VAR, BlenderOptions, BlenderResult
from contracts.export import ExportFormat, ExportOptions, ExportResult
from contracts.interpret import InterpretResult, PromptBundle, Questions, RecipeSource
from contracts.items import OUTFIT_FILE, DressResult, Item, Outfit, Placement
from contracts.mesh import Mesh
from contracts.pipeline import (
    BASE_RECIPE_FILE,
    PROMPT_FILE,
    RECIPE_FILE,
    REGIONS_FILE,
    REPORT_FILE,
    RESPONSE_FILE,
    SCHEMA_FILE,
    BlenderMode,
    BuildReport,
    BuildRequest,
    Deps,
    PromptReport,
    RecipeOrigin,
)
from contracts.recipe import BackMode, BaseShape, Build, Layer, Part, Recipe, Style, Thickness, Tuning
from contracts.shape import ShapeResult, ShapeStats
from contracts.sketch import RegionKind, SketchAnalysis, SketchLayer

STAGES = ("sketch", "interpret", "items", "shape", "export", "blender")
"""The words a warning may start with, in the order BuildReport lists them."""

SYSTEM_TEXT = (
    "SYSTEM-TEXT You turn a drawing into a recipe.\n"
    "Answer with JSON only.\n"
    "Allowed styles: figure, pawn, token."
)


# --------------------------------------------------------------------------
# small general helpers
# --------------------------------------------------------------------------
def same_path(a, b) -> bool:
    """True when two paths name the same place (case and 8.3 names ignored)."""
    return os.path.normcase(os.path.realpath(os.fspath(a))) == os.path.normcase(os.path.realpath(os.fspath(b)))


def inside(path, folder) -> bool:
    """True when ``path`` lies somewhere inside ``folder``."""
    path = os.path.normcase(os.path.realpath(os.fspath(path)))
    folder = os.path.normcase(os.path.realpath(os.fspath(folder)))
    return os.path.commonpath([path, folder]) == folder and path != folder


def read_text(path) -> str:
    """A text file's content, whatever sensible encoding it was written in."""
    raw = Path(path).read_bytes()
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode(locale.getpreferredencoding(False), errors="replace")


def _no_cr(text: str) -> str:
    return text.replace("\r", "")


def contains_text(path, needle: str) -> bool:
    """``needle`` appears in the file word for word (line-ending style aside)."""
    return _no_cr(needle) in _no_cr(read_text(path))


def same_text(got: str, want: str) -> bool:
    """Equal apart from line-ending style and a final line break."""
    return _no_cr(got).rstrip("\n") == _no_cr(want).rstrip("\n")


def tree(root: Path, skip: Path | None = None) -> dict[str, int]:
    """Every file and folder below ``root`` (with file sizes), leaving out
    ``skip`` and what is inside it.  Used to prove nothing else was touched."""
    found: dict[str, int] = {}
    for path in Path(root).rglob("*"):
        if skip is not None and (path == skip or skip in path.parents):
            continue
        found[str(path.relative_to(root))] = path.stat().st_size if path.is_file() else -1
    return found


def tiny_png(color=(200, 60, 20), size=(8, 6)) -> bytes:
    buffer = io.BytesIO()
    image = Image.new("RGB", size, color)
    image.putpixel((1, 1), (0, 0, 0))
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def closed_port() -> int:
    """A port on this computer that nothing is listening on."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


# --------------------------------------------------------------------------
# stand-in contract objects
# --------------------------------------------------------------------------
def make_analysis(warnings=("SKETCH-WARN-1 the paper is grey", "SKETCH-WARN-2 very small picture")) -> SketchAnalysis:
    labels = np.zeros((16, 16), dtype=np.uint8)
    labels[2:14, 3:13] = 1
    labels[5:8, 6:9] = 2
    return SketchAnalysis.from_labels(
        labels, [(200, 30, 30), (20, 20, 20)], [RegionKind.FILL, RegionKind.DETAIL], warnings=warnings
    )


def make_stacked_analysis(
    warnings=("STACK-WARN-1 item 2 has nothing to show", "STACK-WARN-2 the sword is very small"),
) -> SketchAnalysis:
    """What the stand-in ``analyze_layers`` answers: the piece of
    ``make_analysis`` on a wider raster with two item drawings next to it.  It
    differs from ``make_analysis()`` in every respect that matters, so a
    pipeline that hands the wrong one of the two to a later step is noticed."""
    labels = np.zeros((20, 24), dtype=np.uint8)
    labels[4:16, 3:13] = 1
    labels[7:10, 6:9] = 2
    labels[2:18, 15:18] = 3
    labels[10:14, 19:22] = 4
    return SketchAnalysis.from_labels(
        labels,
        [(200, 30, 30), (20, 20, 20), (150, 150, 160), (240, 200, 40)],
        [RegionKind.FILL, RegionKind.DETAIL, RegionKind.FILL, RegionKind.FILL],
        warnings=warnings,
        layers=[0, 0, 1, 2],
        layer_boxes=[(3, 4, 12, 15), (15, 2, 17, 17), (19, 10, 21, 13)],
        base_ids=[1, 2],
    )


def standin_layers() -> tuple[SketchLayer, ...]:
    """What the stand-in ``item_layers`` answers.  Deliberately NOT what the
    real function would make of any outfit: whoever hands something else on to
    ``analyze_layers`` is noticed."""
    return (
        SketchLayer(source="STANDIN-LAYER-A.png", x=0.25, y=0.75, scale=0.7, rotate_deg=15.0),
        SketchLayer(source=b"STANDIN-LAYER-B", under=True, flip=True),
        SketchLayer(source="STANDIN-LAYER-C.png", erase=True, scale=0.3),
    )


def standin_dressed(recipe: Recipe) -> Recipe:
    """What the stand-in ``dress`` makes of the recipe it is given: one more
    part and a taller piece (everything else kept), so the dressed recipe is
    never equal to the base recipe and still follows from it."""
    data = recipe.model_dump()
    data["parts"] = list(data["parts"])[:31] + [
        {"name": "standin_sword", "regions": [3], "build": "inflate", "thickness": "thin", "layer": "middle"}
    ]
    data["tuning"]["height_mm"] = min(500.0, recipe.tuning.height_mm * 1.5)
    return Recipe.model_validate(data)


def make_outfit(*ids: str, **settings) -> Outfit:
    """``make_outfit('sword', 'cape')`` -> an outfit of those items (all with
    the same extra settings, if any)."""
    return Outfit(revision=len(ids), items=tuple(Item(id=item_id, **settings) for item_id in ids))


def standin_outfit() -> Outfit:
    """Three items worn in three different ways, one of them put away."""
    return Outfit(
        revision=7,
        items=(
            Item(id="sword", placement=Placement.BESIDE, x=0.85, y=0.45, scale=0.5, rotate_deg=30.0),
            Item(id="old-hat", placement=Placement.FRONT, hidden=True),
            Item(id="cape_2", placement=Placement.BEHIND, flip=True, thickness=Thickness.FLAT),
        ),
    )


def draw_item(path: Path, kind: str = "sword", size: int = 96) -> Path:
    """A small item drawing on a see-through canvas (a PNG).

    sword   a grey blade with a brown grip, upright, right of the middle
    hat     a wide yellow hat at the top
    cape    a big purple cloth, wider than the figure of ``draw_sketch``
    pole    a very tall thin green pole reaching from top to bottom
    blank   nothing at all
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    pen = ImageDraw.Draw(image)
    s = size / 96.0
    if kind == "sword":
        pen.rectangle([76 * s, 20 * s, 82 * s, 62 * s], fill=(150, 150, 160, 255))
        pen.rectangle([72 * s, 62 * s, 86 * s, 70 * s], fill=(120, 70, 20, 255))
    elif kind == "hat":
        pen.rectangle([20 * s, 4 * s, 76 * s, 14 * s], fill=(240, 200, 40, 255))
    elif kind == "cape":
        pen.rectangle([14 * s, 40 * s, 82 * s, 84 * s], fill=(120, 40, 160, 255))
    elif kind == "pole":
        pen.rectangle([84 * s, 2 * s, 90 * s, 93 * s], fill=(30, 140, 60, 255))
    elif kind != "blank":
        raise ValueError(kind)
    image.save(path)
    return path


def plain_mesh() -> Mesh:
    """A four-cornered solid with a colour per point and NO texture."""
    return Mesh(
        vertices=[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        faces=[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        colors=[[200, 30, 30], [200, 30, 30], [20, 20, 20], [58, 58, 64]],
    )


def tetra_mesh() -> Mesh:
    """The same solid carrying a texture picture, as every piece the real
    shape builder makes does."""
    plain = plain_mesh()
    rows, cols = np.mgrid[0:16, 0:16]
    texture = np.stack([rows * 15, cols * 15, (rows + cols) * 7], axis=2).astype(np.uint8)
    corner_uvs = [
        [[0.0, 0.0], [1.0, 0.25], [0.5, 1.0]],
        [[0.125, 0.5], [0.75, 0.0], [0.25, 0.875]],
        [[1.0, 1.0], [0.0, 0.75], [0.625, 0.125]],
        [[0.375, 0.375], [0.875, 0.5], [0.5, 0.0625]],
    ]
    return Mesh(vertices=plain.vertices, faces=plain.faces, colors=plain.colors, corner_uvs=corner_uvs, texture=texture)


def honest_stats(mesh: Mesh) -> ShapeStats:
    v = mesh.vertices.astype(np.float64)
    f = mesh.faces
    volume = float(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6.0)
    return ShapeStats(
        vertex_count=mesh.vertex_count,
        face_count=mesh.face_count,
        size_mm=mesh.size,
        volume_mm3=abs(volume),
        components=1,
        watertight=True,
        pixel_mm=0.4375,
        voxel_mm=1.3125,
        parts_built=("wings",),
    )


def standin_recipe() -> Recipe:
    """A recipe that differs from the defaults in every field, so that a
    pipeline which loses or resets a setting is noticed."""
    return Recipe(
        subject="stand-in dragon",
        style=Style.PAWN,
        thickness=Thickness.THIN,
        base=BaseShape.SQUARE,
        base_color=(10, 20, 30),
        back=BackMode.MIRROR,
        parts=(Part(name="wings", regions=(2,), build=Build.SLAB, thickness=Thickness.FLAT, layer=Layer.BACK),),
        tuning=Tuning(
            height_mm=40.0, base_height_mm=3.0, base_scale=1.3, thickness_scale=1.2, smooth=4, paint_outlines=False,
            mesh_step=3, texture_size=1024,
        ),
    )


class World:
    """Stand-ins for the other modules.  Change the public attributes before
    the call to steer what they return or raise; read ``calls`` afterwards."""

    def __init__(self) -> None:
        self.calls: list[SimpleNamespace] = []
        self.analysis = make_analysis()
        self.recipe = standin_recipe()
        self.interpret_result = InterpretResult(
            recipe=self.recipe,
            source=RecipeSource.MODEL,
            used_fields=("subject", "style"),
            warnings=("INTERPRET-WARN-1 the field 'base' was not usable",),
            raw_response='RAW-REPLY Sure! Here is the recipe:\n{"subject": "stand-in dragon", "style": "pawn"}\nBye.',
        )
        self.mesh = tetra_mesh()
        self.shape_result = ShapeResult(
            mesh=self.mesh, stats=honest_stats(self.mesh), warnings=("SHAPE-WARN-1 a part was too thin",)
        )
        self.export_warnings: tuple[str, ...] = ("EXPORT-WARN-1 the preview is small",)
        self.exported: dict[str, Path] = {}
        """What the stand-in ``export`` reported the last time it ran."""
        self.schema: dict = {
            "type": "object",
            "properties": {"subject": {"type": "string"}, "style": {"enum": ["figure", "pawn", "token"]}},
            "x-stand-in": [1, 2.5, None, True, "text"],
        }
        self.png = tiny_png()
        self.blender_found: Path | None = None
        """What the stand-in ``find_blender`` answers."""
        self.blender_version: str | None = "4.5.3"
        self.raise_in: dict[str, BaseException] = {}
        """Stage name -> error that stand-in raises instead of answering."""
        self.delay_in: dict[str, float] = {}
        """Stage name -> seconds that stand-in takes."""
        self.prompts: list[PromptBundle] = []
        # --- only used when the piece wears items (L9)
        self.extras: tuple[SketchLayer, ...] = standin_layers()
        """What the stand-in ``item_layers`` answers."""
        self.stacked_analysis = make_stacked_analysis()
        """What the stand-in ``analyze_layers`` answers."""
        self.dress_warnings: tuple[str, ...] = ("ITEMS-WARN-1 nothing of 'cape_2' is visible",)
        self.dress_result: DressResult | None = None
        """Set it to make the stand-in ``dress`` answer exactly this; None =
        ``standin_dressed`` of whatever recipe it is given."""
        self.dressed: DressResult | None = None
        """What the stand-in ``dress`` answered the last time it ran."""

    def use_mesh(self, mesh: Mesh) -> None:
        """Make the stand-in shape builder hand out this mesh from now on."""
        self.mesh = mesh
        self.shape_result = ShapeResult(mesh=mesh, stats=honest_stats(mesh), warnings=self.shape_result.warnings)

    def say(self, step: str, warnings) -> None:
        """Make the stand-in for ``step`` answer with exactly these warnings
        (``step`` is the function's name: analyze, interpret, analyze_layers,
        dress, build_shape or export)."""
        warnings = tuple(warnings)
        if step == "analyze":
            self.analysis = make_analysis(warnings=warnings)
        elif step == "interpret":
            self.interpret_result = self.interpret_result.model_copy(update={"warnings": warnings})
        elif step == "analyze_layers":
            self.stacked_analysis = make_stacked_analysis(warnings=warnings)
        elif step == "dress":
            self.dress_warnings = warnings
        elif step == "build_shape":
            self.shape_result = self.shape_result.model_copy(update={"warnings": warnings})
        elif step == "export":
            self.export_warnings = warnings
        else:
            raise ValueError(step)

    # ---- book-keeping ----------------------------------------------------
    def _enter(self, name: str, **args) -> None:
        self.calls.append(SimpleNamespace(name=name, args=args))
        if name in self.delay_in:
            time.sleep(self.delay_in[name])
        if name in self.raise_in:
            raise self.raise_in[name]

    def names(self) -> list[str]:
        return [call.name for call in self.calls]

    def ran(self, name: str) -> bool:
        return name in self.names()

    def call(self, name: str) -> SimpleNamespace:
        matching = [call for call in self.calls if call.name == name]
        assert len(matching) == 1, f"{name} was called {len(matching)} times, expected exactly once"
        return matching[0]

    # ---- the ten stand-ins (same parameter names as the contracts) ---------
    def _analyze(self, source, options=None):
        self._enter("analyze", source=source, options=options)
        return self.analysis

    def _build_prompt(self, description, analysis, include_image=True, *more, **named):
        # ``more`` / ``named`` catch a fourth argument however it is handed
        # over (L1: there is one exactly when the model's ``questions`` is not
        # FULL); ``questions_given`` and ``questions`` say what arrived.
        unknown = sorted(set(named) - {"questions"})
        given = len(more) + len(named)
        questions = more[0] if more else named.get("questions", Questions.FULL)
        self._enter(
            "build_prompt",
            description=description,
            analysis=analysis,
            include_image=include_image,
            questions_given=given > 0,
            questions=questions,
            surplus=(len(more) > 1 or bool(unknown) or given > 1),
        )
        if questions in (Questions.BASIC, "basic"):
            bundle = PromptBundle(
                system="SYSTEM-TEXT-BASIC Answer three questions with JSON only.",
                user=f"USER-TEXT-BASIC The user typed: [{description}]\nThe drawing is taller than wide.",
                json_schema={"type": "object", "properties": {"style": {"enum": ["figure", "pawn", "token"]}}, "x-basic": True},
                image_png=self.png if include_image is True else None,
            )
        else:
            bundle = PromptBundle(
                system=SYSTEM_TEXT,
                user=(
                    f"USER-TEXT The user typed: [{description}]\n"
                    "1: red, in the middle, large, fill\n"
                    "2: black, in the middle, small, detail"
                ),
                json_schema=self.schema,
                image_png=self.png if include_image is True else None,
            )
        self.prompts.append(bundle)
        return bundle

    def _interpret(self, description, analysis, model=None):
        self._enter("interpret", description=description, analysis=analysis, model=model)
        return self.interpret_result

    def _build_shape(self, analysis, recipe=None):
        self._enter("build_shape", analysis=analysis, recipe=recipe)
        return self.shape_result

    def _export(self, mesh, out_dir, options=None):
        self._enter("export", mesh=mesh, out_dir=out_dir, options=options)
        options = options if options is not None else ExportOptions()
        folder = Path(os.path.abspath(os.fspath(out_dir)))
        folder.mkdir(parents=True, exist_ok=True)
        files: dict[str, Path] = {}
        formats = list(dict.fromkeys(options.formats))
        for fmt in formats:
            files[fmt.value] = folder / f"{options.basename}.{fmt.value}"
            files[fmt.value].write_bytes(b"stand-in model file: " + fmt.value.encode())
        if ExportFormat.OBJ in formats and isinstance(mesh, Mesh) and mesh.has_texture:
            # the .obj's two companion files (contracts/export.py, E4)
            files["mtl"] = folder / f"{options.basename}.mtl"
            files["mtl"].write_text(f"newmtl stand_in\nmap_Kd {options.basename}_texture.png\n", encoding="utf-8")
            files["texture"] = folder / f"{options.basename}_texture.png"
            files["texture"].write_bytes(tiny_png((120, 40, 160)))
        if options.preview:
            files["preview"] = folder / "preview.png"
            files["preview"].write_bytes(tiny_png((30, 90, 200)))
        if options.viewer:
            files["viewer"] = folder / "viewer.html"
            files["viewer"].write_text("<html><body>stand-in viewer</body></html>", encoding="utf-8")
        if options.sprite_frames > 0:
            # the sprite sheet and its description (contracts/export.py, E10)
            files["sprites"] = folder / f"{options.basename}_sprites.png"
            files["sprites"].write_bytes(tiny_png((5, 150, 150)))
            files["sprites_meta"] = folder / f"{options.basename}_sprites.json"
            files["sprites_meta"].write_text(
                json.dumps({"image": files["sprites"].name, "frames": options.sprite_frames}), encoding="utf-8"
            )
        self.exported = dict(files)
        return ExportResult(out_dir=folder, files=files, warnings=self.export_warnings)

    def _find_blender(self, explicit=None):
        self._enter("find_blender", explicit=explicit)
        return self.blender_found

    def _finish_in_blender(self, mesh, out_dir, options=None):
        self._enter("finish_in_blender", mesh=mesh, out_dir=out_dir, options=options)
        options = options if options is not None else BlenderOptions()
        folder = Path(os.path.abspath(os.fspath(out_dir)))
        folder.mkdir(parents=True, exist_ok=True)
        files: dict[str, Path] = {}
        if options.save_blend:
            files["blend"] = folder / f"{options.basename}.blend"
            files["blend"].write_bytes(b"BLENDER stand-in")
        if options.render:
            files["render"] = folder / f"{options.basename}_render.png"
            files["render"].write_bytes(tiny_png((90, 200, 30)))
        return BlenderResult(
            blender_path=options.blender_path or self.blender_found or Path("blender"),
            version=self.blender_version,
            files=files,
            log_tail="stand-in Blender finished",
        )

    def _item_layers(self, outfit, pictures):
        self._enter("item_layers", outfit=outfit, pictures=pictures)
        return self.extras

    def _analyze_layers(self, base, extras=(), options=None):
        self._enter("analyze_layers", base=base, extras=extras, options=options)
        return self.stacked_analysis

    def _dress(self, recipe, outfit, analysis):
        self._enter("dress", recipe=recipe, outfit=outfit, analysis=analysis)
        if self.dress_result is not None:
            self.dressed = self.dress_result
        else:
            self.dressed = DressResult(recipe=standin_dressed(recipe), warnings=self.dress_warnings)
        return self.dressed

    def deps(self, item_functions: bool = True) -> Deps:
        """Stand-ins for all ten functions - or, with ``item_functions`` False,
        for the seven of a piece without items only (the three item functions
        are then left at None, which means the real ones)."""
        seven = dict(
            analyze=self._analyze,
            build_prompt=self._build_prompt,
            interpret=self._interpret,
            build_shape=self._build_shape,
            export=self._export,
            find_blender=self._find_blender,
            finish_in_blender=self._finish_in_blender,
        )
        if not item_functions:
            return Deps(**seven)
        return Deps(
            **seven, analyze_layers=self._analyze_layers, item_layers=self._item_layers, dress=self._dress
        )


# --------------------------------------------------------------------------
# checks shared by the contract, property and bulk tests
# --------------------------------------------------------------------------
def same_analysis(a, b) -> bool:
    return a is b or (
        isinstance(a, SketchAnalysis)
        and isinstance(b, SketchAnalysis)
        and np.array_equal(a.labels, b.labels)
        and a.regions == b.regions
        and a.warnings == b.warnings
        and a.layer_boxes == b.layer_boxes
        and a.base_ids == b.base_ids
    )


def _same_array(a, b) -> bool:
    return (a is None and b is None) or (a is not None and b is not None and np.array_equal(a, b))


def same_mesh(a, b) -> bool:
    return a is b or (
        isinstance(a, Mesh)
        and isinstance(b, Mesh)
        and np.array_equal(a.vertices, b.vertices)
        and np.array_equal(a.faces, b.faces)
        and np.array_equal(a.colors, b.colors)
        and _same_array(a.corner_uvs, b.corner_uvs)
        and _same_array(a.texture, b.texture)
    )


def check_prompt_files(out_dir: Path, prompt: PromptBundle) -> None:
    """prompt.txt, regions.png and reply_schema.json as L6 describes them."""
    out_dir = Path(out_dir)
    assert (out_dir / REGIONS_FILE).read_bytes() == prompt.image_png, "regions.png must be the prompt's picture"
    assert contains_text(out_dir / PROMPT_FILE, prompt.system), "prompt.txt must contain the system text word for word"
    assert contains_text(out_dir / PROMPT_FILE, prompt.user), "prompt.txt must contain the user text word for word"
    assert json.loads(read_text(out_dir / SCHEMA_FILE)) == prompt.json_schema


def wears_items(request: BuildRequest) -> bool:
    """L9: the piece "has items" as soon as its outfit lists one, put away or
    not."""
    return len(request.outfit.items) > 0


def said(warnings) -> list[tuple[str, str]]:
    """Each reported warning as (stage, sentence): the word before the first
    colon, and what follows it (blanks around it aside)."""
    pairs = []
    for warning in warnings:
        assert isinstance(warning, str)
        stage, colon, sentence = warning.partition(":")
        assert colon and stage in STAGES, f"warning without a stage prefix: {warning!r}"
        pairs.append((stage, sentence.strip()))
    return pairs


def warnings_by_the_book(world: World, *, worn: bool, interpreted: bool = True) -> list[list[tuple[str, str]]]:
    """What L7 and L9 say ``BuildReport.warnings`` holds for the stand-ins of
    ``world`` (Blender's own warning aside), as (stage, sentence) pairs: every
    stage's warnings in the order the steps ran, and NO SENTENCE TWICE - a
    warning that was already collected under the same prefix is left out, so
    each one stands at the place of its first occurrence.

    A piece that wears items gets two lists, because the contract can be read
    both ways about where the stacked drawing's 'sketch:' warnings stand:
    where that step ran (after the 'interpret:' warnings), or with the other
    'sketch:' warnings (before them).

    worn         the piece wears items (``analyze_layers`` and ``dress`` run)
    interpreted  ``interpret`` runs (no recipe file is used)
    """
    own = [("sketch", text) for text in world.analysis.warnings]
    reply = [("interpret", text) for text in world.interpret_result.warnings] if interpreted else []
    stacked = [("sketch", text) for text in world.stacked_analysis.warnings] if worn else []
    dress_warnings = world.dress_result.warnings if world.dress_result is not None else world.dress_warnings
    dressed = [("items", text) for text in dress_warnings] if worn else []
    later = [("shape", text) for text in world.shape_result.warnings] + [("export", text) for text in world.export_warnings]
    orders = [own + reply + stacked + dressed + later]
    if worn:
        orders.append(own + stacked + reply + dressed + later)
    return [list(dict.fromkeys(order)) for order in orders]


def check_warnings(report: BuildReport, world: World) -> None:
    """L7 / L9: every warning carries its stage prefix; nothing is lost; the
    warnings come in the order the steps ran; no sentence is listed twice.

    Without items that is the plain stage order.  With items the stacked
    drawing's warnings are 'sketch:' warnings that come AFTER the piece's own
    'sketch:' warnings and BEFORE the 'items:' warnings of ``dress``; whether
    they stand before or after the 'interpret:' warnings is not judged (the
    contract can be read both ways).  A sentence the piece's own reading gave
    already is not repeated for the stacked drawing (L7) and stays where it
    first stood."""
    assert len(set(report.warnings)) == len(report.warnings), f"a warning is listed twice: {report.warnings!r}"
    stacked = world.ran("analyze_layers")
    late_sketch = [text for text in world.stacked_analysis.warnings if text not in world.analysis.warnings] if stacked else []
    order = []
    for warning in report.warnings:
        assert isinstance(warning, str)
        stage = next((s for s in STAGES if warning.startswith(s + ":")), None)
        assert stage is not None, f"warning without a stage prefix: {warning!r}"
        if stage == "sketch" and any(text in warning for text in late_sketch):
            continue  # judged separately below
        order.append(STAGES.index(stage))
    assert order == sorted(order), f"warnings are not in stage order: {report.warnings!r}"

    expected = [("sketch", text) for text in world.analysis.warnings]
    if world.ran("interpret"):
        expected += [("interpret", text) for text in world.interpret_result.warnings]
    if stacked:
        expected += [("sketch", text) for text in world.stacked_analysis.warnings]
    if world.ran("dress") and world.dressed is not None:
        expected += [("items", text) for text in world.dressed.warnings]
    expected += [("shape", text) for text in world.shape_result.warnings]
    expected += [("export", text) for text in world.export_warnings]
    for stage, text in expected:
        assert any(w.startswith(stage + ":") and text in w for w in report.warnings), (
            f"the {stage} warning {text!r} is missing from {report.warnings!r}"
        )
    if not world.ran("dress"):
        assert not any(w.startswith("items:") for w in report.warnings), "an 'items:' warning without any items"

    if stacked:
        def places(stage: str, texts) -> list[int]:
            return [
                index
                for index, warning in enumerate(report.warnings)
                if warning.startswith(stage + ":") and any(text in warning for text in texts)
            ]

        own = places("sketch", world.analysis.warnings)
        late = places("sketch", late_sketch)
        after = [
            index
            for index, warning in enumerate(report.warnings)
            if warning.startswith(("items:", "shape:", "export:", "blender:"))
        ]
        assert late == sorted(late)
        if own and late:
            assert max(own) < min(late), "the stacked drawing's warnings must follow the piece's own"
        if late and after:
            assert max(late) < min(after), "the stacked drawing's warnings must come before those of the later steps"


def check_timings(report: BuildReport, world: World, blender_ran: bool) -> None:
    """L8 / L9: a non-negative number for every stage that ran, and 'total'."""
    required = {"sketch", "shape", "export", "total"}
    if world.ran("interpret"):
        required.add("interpret")
    if world.ran("dress"):
        required.add("items")
    if blender_ran:
        required.add("blender")
    assert required <= set(report.timings_s), f"timings_s lacks {required - set(report.timings_s)}"
    for key, value in report.timings_s.items():
        assert isinstance(value, (int, float)) and not isinstance(value, bool), key
        assert math.isfinite(value) and value >= 0, f"timings_s[{key!r}] = {value!r}"


def check_report(
    report, request: BuildRequest, world: World, *, blender_ran: bool = False, blender_failed: bool = False
) -> None:
    """Everything L2-L9 promise about a successful ``build_piece`` call that
    used the stand-ins of ``world`` (all ten of them).

    blender_ran     the stand-in Blender was run and succeeded
    blender_failed  it was run and raised (allowed in AUTO mode); the contract
                    does not say what ``blender_used`` is then, so it is not
                    checked in that case
    """
    assert isinstance(report, BuildReport)
    out_dir = Path(request.out_dir)
    assert same_path(report.out_dir, out_dir)
    from_file = request.recipe_file is not None
    reply = None if from_file else world.interpret_result.raw_response
    outfitted = wears_items(request)

    # L9 - which of the functions ran, and how often
    for name in ("analyze", "build_prompt", "build_shape", "export"):
        world.call(name)
    for name in ("item_layers", "analyze_layers", "dress"):
        if outfitted:
            world.call(name)
        else:
            assert not world.ran(name), f"{name} was called although the piece wears nothing"

    # L4 - what export was asked for
    export_options = world.call("export").args["options"]
    assert isinstance(export_options, ExportOptions)
    assert export_options.basename == request.name
    assert tuple(export_options.formats) == tuple(request.formats)
    assert export_options.sprite_frames == request.sprite_frames
    assert export_options.preview is True and export_options.viewer is True

    # L4 / L6 - which files, and where: every key export reported, the
    # pipeline's own five, the reply if there was one, Blender's two if it
    # ran - and only those
    expected = set(world.exported)
    assert {fmt.value for fmt in request.formats} | {"preview", "viewer"} <= expected  # (the stand-in did its job)
    expected |= {"recipe", "regions", "prompt", "schema", "report"}
    if reply is not None:
        expected.add("response")
    if outfitted:
        expected |= {"base_recipe", "outfit"}
    if blender_ran:
        expected |= {"blend", "render"}
    assert set(report.files) == expected, (
        f"missing {sorted(expected - set(report.files))}, unexpected {sorted(set(report.files) - expected)}"
    )
    for key, path in world.exported.items():
        assert same_path(report.files[key], path), f"files[{key!r}] is not the file export reported"
    for key, path in report.files.items():
        path = Path(path)
        assert path.is_absolute(), f"files[{key!r}] is not absolute"
        assert path.is_file(), f"files[{key!r}] does not exist"
        assert inside(path, out_dir), f"files[{key!r}] is outside out_dir"
    for key, name in (
        ("recipe", RECIPE_FILE),
        ("regions", REGIONS_FILE),
        ("prompt", PROMPT_FILE),
        ("schema", SCHEMA_FILE),
        ("report", REPORT_FILE),
    ):
        assert same_path(report.files[key], out_dir / name)
    if outfitted:
        assert same_path(report.files["base_recipe"], out_dir / BASE_RECIPE_FILE)
        assert same_path(report.files["outfit"], out_dir / OUTFIT_FILE)
    if reply is not None:
        assert same_path(report.files["response"], out_dir / RESPONSE_FILE)
        assert same_text(read_text(out_dir / RESPONSE_FILE), reply), "response.txt must hold the raw reply"
    else:
        assert not (out_dir / RESPONSE_FILE).exists(), "response.txt is only written when a model answered"

    # L2 / L3 - the recipe and where it came from
    if from_file:
        assert report.recipe_origin is RecipeOrigin.FILE
    else:
        assert report.recipe_origin.value == world.interpret_result.source.value
    built_from = world.call("build_shape").args["recipe"]
    assert isinstance(built_from, Recipe)
    assert report.recipe == built_from, "the reported recipe must be the one the shape was built from"
    assert Recipe.model_validate_json((out_dir / RECIPE_FILE).read_bytes()) == report.recipe
    if outfitted:
        # L9 - the piece's own recipe is what dress was given and what
        # base_recipe.json holds; the piece is built from what dress answered
        base_recipe = world.call("dress").args["recipe"]
        assert isinstance(base_recipe, Recipe)
        assert report.recipe == world.dressed.recipe, "the reported recipe must be the dressed recipe"
        assert Recipe.model_validate_json((out_dir / BASE_RECIPE_FILE).read_bytes()) == base_recipe
        assert same_analysis(world.call("build_shape").args["analysis"], world.stacked_analysis)
        assert same_analysis(world.call("dress").args["analysis"], world.stacked_analysis)
        assert world.call("dress").args["outfit"] == request.outfit
        assert Outfit.model_validate_json((out_dir / OUTFIT_FILE).read_bytes()) == request.outfit
        assert report.outfit == request.outfit
    else:
        base_recipe = report.recipe
        assert same_analysis(world.call("build_shape").args["analysis"], world.analysis)
        assert report.outfit.items == ()
    # L3 - the overrides are applied to the piece's own recipe
    if request.height_mm is not None:
        assert base_recipe.tuning.height_mm == request.height_mm
    if request.mesh_step is not None:
        assert base_recipe.tuning.mesh_step == request.mesh_step

    # L6 - the prompt files
    check_prompt_files(out_dir, world.prompts[-1])

    # L6 - report.json agrees with the returned report
    data = json.loads(read_text(out_dir / REPORT_FILE))
    assert isinstance(data, dict)
    assert data["recipe_origin"] == report.recipe_origin.value
    assert Recipe.model_validate(data["recipe"]) == report.recipe
    assert set(data["files"]) == set(report.files)
    for key, value in data["files"].items():
        assert same_path(value, report.files[key])
    assert same_path(data["out_dir"], report.out_dir)
    assert list(data["warnings"]) == list(report.warnings)
    assert data["stats"]["face_count"] == report.stats.face_count
    assert data["stats"]["vertex_count"] == report.stats.vertex_count
    assert data["stats"]["watertight"] == report.stats.watertight
    assert data["stats"]["pixel_mm"] == pytest.approx(report.stats.pixel_mm)
    assert data["stats"]["voxel_mm"] == pytest.approx(report.stats.voxel_mm)
    assert data["blender_used"] == report.blender_used
    assert data.get("blender_version") == report.blender_version
    assert isinstance(data["timings_s"], dict) and "total" in data["timings_s"]
    if outfitted or "outfit" in data:
        assert Outfit.model_validate(data["outfit"]) == report.outfit

    assert report.stats == world.shape_result.stats
    if blender_ran:
        assert report.blender_used is True
        assert report.blender_version == world.blender_version
    elif not blender_failed:
        assert report.blender_used is False
        assert report.blender_version is None

    check_warnings(report, world)
    check_timings(report, world, blender_ran)


def check_prompt_report(report, request: BuildRequest, world: World) -> None:
    assert isinstance(report, PromptReport)
    out_dir = Path(request.out_dir)
    assert same_path(report.out_dir, out_dir)
    assert set(report.files) == {"prompt", "regions", "schema"}
    for key, name in (("prompt", PROMPT_FILE), ("regions", REGIONS_FILE), ("schema", SCHEMA_FILE)):
        path = Path(report.files[key])
        assert path.is_absolute() and path.is_file()
        assert same_path(path, out_dir / name)
    assert report.prompt == world.prompts[-1]
    check_prompt_files(out_dir, world.prompts[-1])


# --------------------------------------------------------------------------
# the real command line
# --------------------------------------------------------------------------
def draw_sketch(path: Path, kind: str = "figure", size: int = 96) -> Path:
    """A tiny rough drawing on white paper.  The file type follows the name.

    figure  a red round head on a blue body
    disc    one big filled green circle (so round and so large that the
            shape builder promises a result at every ``mesh_step``, see
            contracts/shape.py, G12)
    blank   nothing at all (a white page)
    ring    a dark ring that does not quite join up: a small opening at the
            top.  Reading it gives a warning - the opening is treated as
            closed (contracts/sketch.py, G13) - so this is a drawing whose
            OWN reading has something to say.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (size, size), (255, 255, 255))
    if kind == "ring":
        s = size / 96.0
        ImageDraw.Draw(image).arc(
            [12 * s, 12 * s, 84 * s, 84 * s], start=-86, end=266, fill=(20, 20, 20), width=max(int(round(6 * s)), 2)
        )
        image.save(path)
        return path
    if kind == "figure":
        s = size / 96.0
        pen = ImageDraw.Draw(image)
        pen.rectangle([33 * s, 42 * s, 63 * s, 86 * s], fill=(40, 110, 200))
        pen.ellipse([27 * s, 8 * s, 69 * s, 50 * s], fill=(210, 40, 40))
    elif kind == "disc":
        s = size / 96.0
        ImageDraw.Draw(image).ellipse([8 * s, 8 * s, 88 * s, 88 * s], fill=(40, 150, 70))
    elif kind != "blank":
        raise ValueError(kind)
    image.save(path)
    return path


def run_cli(argv) -> SimpleNamespace:
    """Call ``main(argv)`` and capture everything: the return value, what was
    printed, and anything that (wrongly) came flying out."""
    from sketch2piece.pipeline import main

    out, err = io.StringIO(), io.StringIO()
    code = error = None
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(argv)
        except KeyboardInterrupt:
            raise
        except BaseException as exc:  # noqa: BLE001 - SystemExit included, on purpose
            error = exc
    return SimpleNamespace(code=code, error=error, out=out.getvalue(), err=err.getvalue())


_CLI_BLENDER = r'''# Stand-in for the Blender program, written by the test-suite.
import json
import sys

LOG = @LOG@
MODE = @MODE@
PNG = @PNG@


def main(argv):
    with open(LOG, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(argv) + "\n")
    if "--version" in argv:
        print("Blender 4.5.3\n\tbuild date: 2025-09-09")
        return 0
    with open(argv[argv.index("--") + 1], "rb") as handle:
        job = json.loads(handle.read().decode("utf-8"))
    if MODE == "fail":
        print("STANDIN-BLENDER-FAILED on purpose")
        return 3
    for key, payload in (("blend", b"BLENDER written by the stand-in\n"), ("render", PNG)):
        if job.get(key):
            with open(job[key], "wb") as handle:
                handle.write(payload)
    print("stand-in Blender finished")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
'''


def write_cli_blender(home: Path, mode: str = "ok") -> SimpleNamespace:
    """A program that behaves like Blender as far as the contract describes
    it (see contracts/blender.py, "HOW BLENDER IS RUN")."""
    home = Path(home)
    home.mkdir(parents=True, exist_ok=True)
    log = home / "calls.jsonl"
    source = _CLI_BLENDER
    for key, value in (("LOG", str(log)), ("MODE", mode), ("PNG", tiny_png())):
        source = source.replace(f"@{key}@", repr(value))
    if os.name == "nt":
        script = home / "standin_program.py"
        script.write_text(source, encoding="utf-8")
        python = getattr(sys, "_base_executable", None) or sys.executable
        launcher = home / "blender.cmd"
        launcher.write_text(f'@"{python}" -I -S "{script}" %*\r\n', encoding="utf-8")
    else:
        launcher = home / "blender"
        launcher.write_text(f"#!{sys.executable}\n" + source, encoding="utf-8")
        launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    def calls() -> list[list[str]]:
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]

    return SimpleNamespace(path=launcher, calls=calls)


def load_report(out_dir) -> dict:
    return json.loads(read_text(Path(out_dir) / REPORT_FILE))


def start_model_server(reply: str) -> SimpleNamespace:
    """A stand-in for an Ollama model server.  It listens on this computer
    only (127.0.0.1, a free port), remembers every request it is sent and
    always answers with ``reply`` in Ollama's envelope
    (contracts/interpret.py, I3)."""
    received: list[SimpleNamespace] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - the name the standard library asks for
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                body = json.loads(raw.decode("utf-8"))
            except ValueError:
                body = None
            received.append(SimpleNamespace(path=self.path, body=body))
            payload = json.dumps(
                {"model": "stand-in", "message": {"role": "assistant", "content": reply}, "done": True}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):  # keep the test output clean
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def stop() -> None:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    def chats() -> list[SimpleNamespace]:
        return [request for request in received if request.path.rstrip("/").endswith("/api/chat")]

    return SimpleNamespace(url=f"http://127.0.0.1:{server.server_address[1]}", received=received, chats=chats, stop=stop)


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def blender_free_env(monkeypatch, tmp_path_factory):
    """Every test runs on a computer "without Blender" and in an empty
    current folder: no test may find, let alone start, a real Blender, and
    nothing a faulty module writes "here" can land in the project.

    It also runs with a TEMPORARY DIRECTORY OF ITS OWN (``temp``): before it
    starts Blender the tool clears old leftovers of its own out of "the
    system's temporary directory" (contracts/blender.py, F6), and no test may
    count or remove anything in the user's real one.  The variables TMPDIR,
    TEMP and TMP and Python's ``tempfile.tempdir`` all point at the empty
    folder, for the test and for every program it starts."""
    root = tmp_path_factory.mktemp("no_blender_here")
    folders = SimpleNamespace(
        path_dir=root / "on_path",
        program_files=root / "Program Files",
        program_files_x86=root / "Program Files (x86)",
        local_app_data=root / "LocalAppData",
        home=root / "home",
        cwd=root / "current_folder",
        temp=root / "temp",
    )
    for folder in vars(folders).values():
        folder.mkdir()
    for variable in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(variable, str(folders.temp))
    monkeypatch.setattr(tempfile, "tempdir", str(folders.temp))
    monkeypatch.chdir(folders.cwd)
    monkeypatch.delenv(BLENDER_ENV_VAR, raising=False)
    monkeypatch.setenv("PATH", str(folders.path_dir))
    monkeypatch.setenv("ProgramFiles", str(folders.program_files))
    monkeypatch.setenv("ProgramW6432", str(folders.program_files))
    monkeypatch.setenv("ProgramFiles(x86)", str(folders.program_files_x86))
    monkeypatch.setenv("LOCALAPPDATA", str(folders.local_app_data))
    monkeypatch.setenv("USERPROFILE", str(folders.home))
    monkeypatch.setenv("HOME", str(folders.home))
    return folders


@pytest.fixture(scope="session")
def kit():
    """Small helpers shared by the test files of this folder."""
    return SimpleNamespace(
        World=World,
        same_path=same_path,
        inside=inside,
        read_text=read_text,
        contains_text=contains_text,
        same_text=same_text,
        tree=tree,
        tiny_png=tiny_png,
        closed_port=closed_port,
        make_analysis=make_analysis,
        make_stacked_analysis=make_stacked_analysis,
        standin_layers=standin_layers,
        standin_dressed=standin_dressed,
        make_outfit=make_outfit,
        standin_outfit=standin_outfit,
        draw_item=draw_item,
        wears_items=wears_items,
        tetra_mesh=tetra_mesh,
        plain_mesh=plain_mesh,
        honest_stats=honest_stats,
        standin_recipe=standin_recipe,
        same_analysis=same_analysis,
        same_mesh=same_mesh,
        check_prompt_files=check_prompt_files,
        check_warnings=check_warnings,
        said=said,
        warnings_by_the_book=warnings_by_the_book,
        check_timings=check_timings,
        check_report=check_report,
        check_prompt_report=check_prompt_report,
        draw_sketch=draw_sketch,
        run_cli=run_cli,
        write_cli_blender=write_cli_blender,
        load_report=load_report,
        stages=STAGES,
        system_text=SYSTEM_TEXT,
    )


@pytest.fixture
def world() -> World:
    return World()


@pytest.fixture
def model_server(monkeypatch):
    """``model_server('{"style": "pawn"}')`` -> a stand-in model server on this
    computer that answers every question with that text."""
    # the stand-in is reached directly, whatever proxy this computer is set up with
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    running = []

    def make(reply: str) -> SimpleNamespace:
        server = start_model_server(reply)
        running.append(server)
        return server

    yield make
    for server in running:
        server.stop()


@pytest.fixture
def sketch_file(tmp_path) -> Path:
    """A small real drawing (a PNG) - the stand-ins never open it, the real
    command line does."""
    return draw_sketch(tmp_path / "inputs" / "little figure.png")


@pytest.fixture
def disc_file(tmp_path) -> Path:
    """A drawing of one big filled circle (see ``draw_sketch``)."""
    return draw_sketch(tmp_path / "inputs" / "green disc.png", kind="disc")


@pytest.fixture
def make_request(tmp_path, sketch_file):
    """``make_request(height_mm=60)`` -> a valid BuildRequest whose out_dir
    does not exist yet.  Blender is OFF unless a test says otherwise."""
    counter = itertools.count(1)
    (tmp_path / "pieces").mkdir(exist_ok=True)

    def make(**overrides) -> BuildRequest:
        settings = dict(
            sketch=sketch_file,
            out_dir=tmp_path / "pieces" / f"piece {next(counter)}",
            description="a green dragon with red wings",
            name="dragon_7",
            blender=BlenderMode.OFF,
        )
        settings.update(overrides)
        return BuildRequest(**settings)

    return make


@pytest.fixture
def item_files(tmp_path) -> dict[str, Path]:
    """One small real item drawing (a PNG with a see-through canvas) for each
    item of ``standin_outfit`` - the stand-ins never open them, the real
    modules do."""
    folder = tmp_path / "inputs" / "item pictures"
    return {
        "sword": draw_item(folder / "sword.png", "sword"),
        "old-hat": draw_item(folder / "old hat.png", "hat"),
        "cape_2": draw_item(folder / "cape (2).png", "cape"),
    }


@pytest.fixture
def make_dressed_request(make_request, item_files):
    """``make_dressed_request(height_mm=60)`` -> a valid BuildRequest for a
    piece that wears the three items of ``standin_outfit``."""

    def make(**overrides) -> BuildRequest:
        settings = dict(outfit=standin_outfit(), item_pictures=dict(item_files))
        settings.update(overrides)
        return make_request(**settings)

    return make
