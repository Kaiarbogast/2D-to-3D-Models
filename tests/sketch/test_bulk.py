"""Bulk fake-data tests for the ``sketch`` module (Faker, black box).

Realistic volume: a few hundred made-up "rough sketches" - soft-edged blobs,
some with dark outlines, on white, cream, coloured, dark or transparent paper -
pushed through EVERY input form the contract names:

* a path as ``str``, as ``pathlib.Path`` and as another ``os.PathLike``
* the file's bytes as ``bytes`` and as ``bytearray``
* file types PNG, JPEG, BMP, GIF and WebP
* numpy uint8 arrays shaped (H, W, 3), (H, W, 4) and (H, W)

Every result must satisfy every guarantee of the contract.  Faker is seeded,
so the same pictures are made on every run.

Revision 2 adds: many outlined figures in made-up colours and sizes (the kinds
of their main regions never change), and the rule for safe file names against
a few thousand made-up names.

Revision 3 adds: the player's own picture for many made-up flat-colour
drawings (every flat colour must come back unchanged), and stacks of made-up
items on a base drawing - every form of source, every kind of placement,
blank and unusable items.

Revision 3.1 adds: the picture scale judged by the sum of rule G12 for every
made-up drawing that sits clearly inside one band, and made-up items placed
wholly outside the canvas on every side (they are kept and shown there).
"""

from __future__ import annotations

import io
import math
import re
import string
from pathlib import Path

import numpy as np
import pytest
from faker import Faker
from PIL import Image, ImageDraw

from contracts.common import RESERVED_NAMES, is_safe_name
import sketch2piece.sketch as sketch_module
from contracts.sketch import RegionKind, SketchEmptyError, SketchInputError, SketchLayer, SketchOptions
from sketch2piece.sketch import analyze


def analyze_layers(*args, **kwargs):
    """Looked up when called, so the tests of ``analyze`` still run on a module
    that does not offer ``analyze_layers`` yet."""
    return sketch_module.analyze_layers(*args, **kwargs)


SEED = 20261231

PAPERS = [(255, 255, 255), (255, 255, 255), (250, 246, 235), (232, 240, 250), (28, 28, 34), (245, 222, 179)]
FILE_TYPES = {
    "png": ("PNG", {}),
    "jpg": ("JPEG", {"quality": 90}),
    "bmp": ("BMP", {}),
    "gif": ("GIF", {}),
    "webp": ("WEBP", {"quality": 90}),
}
FORMS = ["str", "path", "pathlike", "bytes", "bytearray"]


class FsPath:
    def __init__(self, path) -> None:
        self._path = str(path)

    def __fspath__(self) -> str:
        return self._path


def make_fake(*salt) -> Faker:
    """A Faker with its own seeded random source (German, for names with
    umlauts in file and folder names)."""
    fake = Faker("de_DE")
    fake.seed_instance(f"{SEED}-{salt}")
    return fake


def distance(a, b) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def ink_far_from(fake: Faker, paper) -> tuple[int, int, int]:
    """A Faker colour that is clearly not the paper colour."""
    while True:
        text = fake.hex_color()
        color = (int(text[1:3], 16), int(text[3:5], 16), int(text[5:7], 16))
        if distance(color, paper) > 130:
            return color


def rough_sketch(fake: Faker) -> tuple[np.ndarray, tuple[int, int, int]]:
    """A soft-edged made-up sketch as an RGB array, and its paper colour."""
    width = fake.random_int(60, 180)
    height = fake.random_int(60, 180)
    paper = fake.random_element(PAPERS)
    scale = 3
    image = Image.new("RGB", (width * scale, height * scale), paper)
    draw = ImageDraw.Draw(image)
    w, h = image.size

    # the main body: always there, always clearly visible
    body = ink_far_from(fake, paper)
    left, top = fake.random_int(w // 10, w // 4), fake.random_int(h // 10, h // 4)
    right, bottom = fake.random_int(3 * w // 4, 9 * w // 10), fake.random_int(3 * h // 4, 9 * h // 10)
    outline = (20, 20, 24) if fake.boolean(chance_of_getting_true=40) and distance(paper, (20, 20, 24)) > 130 else None
    line_width = fake.random_int(2, 5) * scale
    if fake.boolean():
        draw.ellipse((left, top, right, bottom), fill=body, outline=outline, width=line_width)
    else:
        corners = [
            (left + fake.random_int(0, w // 10), top + fake.random_int(0, h // 10)),
            (right - fake.random_int(0, w // 10), top + fake.random_int(0, h // 10)),
            (right - fake.random_int(0, w // 10), bottom - fake.random_int(0, h // 10)),
            (left + fake.random_int(0, w // 10), bottom - fake.random_int(0, h // 10)),
        ]
        draw.polygon(corners, fill=body, outline=outline, width=line_width)

    # a few smaller parts: limbs, eyes, patches - anywhere on the page
    for _ in range(fake.random_int(0, 5)):
        color = ink_far_from(fake, paper)
        cx, cy = fake.random_int(w // 8, 7 * w // 8), fake.random_int(h // 8, 7 * h // 8)
        rx, ry = fake.random_int(w // 30, w // 6), fake.random_int(h // 30, h // 6)
        box = (cx - rx, cy - ry, cx + rx, cy + ry)
        kind = fake.random_element(["ellipse", "rectangle", "line"])
        if kind == "ellipse":
            draw.ellipse(box, fill=color)
        elif kind == "rectangle":
            draw.rectangle(box, fill=color)
        else:
            draw.line((cx - rx, cy - ry, cx + rx, cy + ry), fill=color, width=fake.random_int(2, 6) * scale)

    small = image.resize((width, height), Image.LANCZOS)
    return np.asarray(small).copy(), paper


def encode(picture: np.ndarray, ext: str) -> bytes:
    fmt, save_kw = FILE_TYPES[ext]
    buf = io.BytesIO()
    Image.fromarray(picture).save(buf, format=fmt, **save_kw)
    return buf.getvalue()


def random_options(fake: Faker) -> SketchOptions:
    return SketchOptions(
        work_size=fake.random_int(24, 64),
        max_colors=fake.random_int(2, 12),
        min_region_fraction=fake.random_element([0.0, 0.003, 0.01, 0.05]),
        close_gaps_px=fake.random_int(0, 4),
        gap_ratio=fake.random_element([0.0, 0.1, 0.25, 0.25, 0.5]),
        keep_picture=fake.boolean(chance_of_getting_true=80),
    )


# --------------------------------------------------------------------------
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("ext", sorted(FILE_TYPES))
def test_bulk_sketch_files_in_every_type_and_form(kit, tmp_path, ext, form):
    fake = make_fake("files", ext, form)
    folder = tmp_path / f"{fake.last_name()} {fake.word()}"  # names with spaces and accents
    folder.mkdir()
    for index in range(4):
        picture, _paper = rough_sketch(fake)
        data = encode(picture, ext)
        options = random_options(fake)
        if form == "bytes":
            source = data
        elif form == "bytearray":
            source = bytearray(data)
        else:
            path = folder / f"{index:02d} {fake.first_name()} {fake.word()}.{ext}"
            path.write_bytes(data)
            source = {"str": str(path), "path": path, "pathlike": FsPath(path)}[form]
        result = analyze(source, options)
        kit.check_guarantees(result, options)
        if form in ("str", "path", "pathlike"):
            assert Path(source if form != "pathlike" else source.__fspath__()).read_bytes() == data
    assert len(list(folder.iterdir())) == (4 if form in ("str", "path", "pathlike") else 0)


@pytest.mark.parametrize("layout", ["rgb", "rgba_opaque", "rgba_cutout", "grey"])
def test_bulk_sketch_arrays_in_every_layout(kit, layout):
    fake = make_fake("arrays", layout)
    for _ in range(20):
        picture, paper = rough_sketch(fake)
        if layout == "grey":
            source = np.asarray(Image.fromarray(picture).convert("L")).copy()
            if int(source.max()) - int(source.min()) < 100:
                continue  # the colours happened to have the same brightness
        elif layout == "rgba_opaque":
            source = np.dstack([picture, np.full(picture.shape[:2], 255, dtype=np.uint8)])
        elif layout == "rgba_cutout":
            far = np.sqrt(((picture.astype(np.int32) - np.array(paper)) ** 2).sum(axis=2)) > 60
            source = np.dstack([picture, np.where(far, 255, 0).astype(np.uint8)])
        else:
            source = picture
        before = source.copy()
        options = random_options(fake)
        try:
            result = analyze(source, options)
        except SketchEmptyError:
            assert layout == "grey", "only a grey conversion can lose the drawing"
            continue
        kit.check_guarantees(result, options)
        assert np.array_equal(source, before)


def test_bulk_main_body_is_found_whatever_the_paper(kit):
    """One clear body per page, 60 pages, six kinds of paper: the body is
    always found, it is the largest region, and it has the body's colour."""
    fake = make_fake("body")
    for index in range(60):
        paper = PAPERS[index % len(PAPERS)]
        width, height = fake.random_int(50, 160), fake.random_int(50, 160)
        body = ink_far_from(fake, paper)
        page = np.full((height, width, 3), paper, dtype=np.uint8)
        top, left = fake.random_int(4, height // 4), fake.random_int(4, width // 4)
        bottom, right = fake.random_int(3 * height // 4, height - 4), fake.random_int(3 * width // 4, width - 4)
        page[top:bottom, left:right] = body
        options = SketchOptions(work_size=fake.random_int(48, 80))
        result = analyze(page, options)
        kit.check_guarantees(result, options)
        assert len(result.regions) == 1
        assert distance(result.regions[0].color, body) < 0.3 * distance(paper, body)
        assert kit.fill_ratio(result) > 0.9
        for got, want in zip(result.background_color, paper):
            assert abs(got - want) <= 12
        c0, r0, c1, r1 = result.silhouette_bbox
        wanted_ratio = (right - left) / (bottom - top)
        assert (c1 - c0 + 1) / (r1 - r0 + 1) == pytest.approx(wanted_ratio, rel=0.3)


def test_bulk_same_sketch_twice_gives_the_same_result(kit):
    fake = make_fake("twice")
    for _ in range(15):
        picture, _paper = rough_sketch(fake)
        options = random_options(fake)
        kit.assert_identical(analyze(picture, options), analyze(picture.copy(), options))
        data = encode(picture, "png")
        kit.assert_identical(analyze(data, options), analyze(bytearray(data), options))


def test_bulk_default_options(kit):
    fake = make_fake("defaults")
    for _ in range(12):
        picture, _paper = rough_sketch(fake)
        kit.check_guarantees(analyze(picture), None)
        kit.check_guarantees(analyze(encode(picture, "jpg"), None), None)


def test_bulk_blank_pages_in_every_form(tmp_path):
    fake = make_fake("blank")
    for index in range(40):
        text = fake.hex_color()
        color = (int(text[1:3], 16), int(text[3:5], 16), int(text[5:7], 16))
        page = np.full((fake.random_int(1, 90), fake.random_int(1, 90), 3), color, dtype=np.uint8)
        ext = sorted(FILE_TYPES)[index % len(FILE_TYPES)]
        data = encode(page, ext)
        path = tmp_path / f"blank {index}.{ext}"
        path.write_bytes(data)
        for source in (page, data, bytearray(data), path, str(path)):
            with pytest.raises(SketchEmptyError):
                analyze(source, SketchOptions(work_size=32))


def test_bulk_files_that_are_not_pictures(tmp_path):
    fake = make_fake("junk")
    makers = [
        lambda: fake.text(max_nb_chars=400).encode("utf-8"),
        lambda: fake.json(num_rows=5).encode("utf-8"),
        lambda: fake.csv(num_rows=5).encode("utf-8"),
        lambda: fake.binary(length=fake.random_int(1, 3000)),
        lambda: ("<html><body>" + fake.paragraph() + "</body></html>").encode("utf-8"),
        lambda: fake.url().encode("utf-8"),
        lambda: b"\x89PNG\r\n\x1a\n" + fake.binary(length=fake.random_int(0, 500)),
        lambda: b"\xff\xd8\xff\xe0" + fake.binary(length=fake.random_int(0, 500)),
        lambda: b"GIF89a" + fake.binary(length=fake.random_int(0, 500)),
        lambda: b"BM" + fake.binary(length=fake.random_int(0, 500)),
    ]
    extensions = ["png", "jpg", "jpeg", "bmp", "gif", "webp", "txt", ""]
    seen_input_errors = 0
    for index in range(80):
        data = makers[index % len(makers)]()
        ext = extensions[index % len(extensions)]
        path = tmp_path / (f"{fake.word()} {index}" + (f".{ext}" if ext else ""))
        path.write_bytes(data)
        for source in (data, bytearray(data), path, str(path)):
            try:
                analyze(source, SketchOptions(work_size=32))
            except SketchInputError:
                seen_input_errors += 1
            except SketchEmptyError:
                # only thinkable for random bytes behind a real image header
                assert index % len(makers) >= 6
            else:
                assert index % len(makers) >= 6, "plain text was read as a picture"
    assert seen_input_errors >= 6 * 8 * 4  # every text/json/csv/binary/html/url case, in all four forms


def test_bulk_paths_that_do_not_exist(tmp_path):
    fake = make_fake("missing")
    for _ in range(60):
        name = fake.file_path(depth=fake.random_int(1, 3), extension=fake.random_element(["png", "jpg", "gif", "bmp", "webp"]))
        missing = tmp_path / name.lstrip("/\\")
        for source in (missing, str(missing), FsPath(missing)):
            with pytest.raises(SketchInputError):
                analyze(source)
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------
# Revision 2: outlined figures (G7) and safe names
# --------------------------------------------------------------------------
LIGHT_PAPERS = [(255, 255, 255), (250, 246, 235), (232, 240, 250)]
DARK_LINES = [(0, 0, 0), (20, 20, 24), (38, 30, 30)]


def brightness(color) -> float:
    return 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]


def figure_colours(fake: Faker, paper, line) -> dict:
    """Faker colours for the body, the wing and the eye of an outlined figure:
    not dark, and clearly different from the paper, the line and each other.
    Every second eye is plain white, as eyes usually are."""
    chosen: list = []
    while len(chosen) < 3:
        text = fake.hex_color()
        color = (int(text[1:3], 16), int(text[3:5], 16), int(text[5:7], 16))
        others = [paper, line, (255, 255, 255), *chosen]
        if brightness(color) >= 90 and all(distance(color, other) > 130 for other in others):
            chosen.append(color)
    eye = (255, 255, 255) if fake.boolean() else chosen[2]
    return {"body": chosen[0], "wing_color": chosen[1], "eye_color": eye, "line": line}


@pytest.mark.parametrize("form", ["array", "png_bytes", "png_file"])
def test_bulk_outlined_figures_keep_their_kinds_at_every_size(kit, tmp_path, form):
    """45 outlined figures in made-up colours, painted at made-up sizes and
    read at three working sizes: body FILL, strokes OUTLINE, eye DETAIL inside
    the body, the wing that sticks out FILL - every time (G7)."""
    fake = make_fake("figures", form)
    for index in range(15):
        paper = fake.random_element(LIGHT_PAPERS)
        colours = figure_colours(fake, paper, fake.random_element(DARK_LINES))
        wing = fake.boolean(chance_of_getting_true=70)
        picture = kit.outlined_figure(
            size=fake.random_int(120, 360),
            wing=wing,
            ring=fake.boolean(chance_of_getting_true=70),
            eye=fake.random_int(50, 110) / 1000.0,
            paper=paper,
            **colours,
        )
        options = SketchOptions(work_size=fake.random_element([128, 192, 256]))
        if form == "array":
            source = picture
        elif form == "png_bytes":
            source = encode(picture, "png")
        else:
            source = tmp_path / f"{index:02d} {fake.first_name()} {fake.word()}.png"
            source.write_bytes(encode(picture, "png"))
        result = analyze(source, options)
        kit.check_guarantees(result, options)
        kit.check_outlined_figure(result, wing=wing, **colours)
        for got, want in zip(result.background_color, paper):
            assert abs(got - want) <= 12  # G11


def test_bulk_outlined_figures_with_default_options(kit):
    fake = make_fake("figures-default")
    kinds_seen = set()
    for _ in range(10):
        paper = fake.random_element(LIGHT_PAPERS)
        colours = figure_colours(fake, paper, fake.random_element(DARK_LINES))
        picture = kit.outlined_figure(size=fake.random_int(150, 600), paper=paper, **colours)
        result = analyze(picture)
        assert max(result.width, result.height) <= 256  # the default working size
        kit.check_guarantees(result, None)
        kit.check_outlined_figure(result, **colours)
        kinds_seen |= {region.kind for region in result.regions}
    assert kinds_seen == set(RegionKind)  # FILL, OUTLINE and DETAIL all really occur


# --------------------------------------------------------------------------
# Revision 3: the player's own picture (G12)
# --------------------------------------------------------------------------
def crisp_drawing(fake: Faker, paper) -> np.ndarray:
    """A made-up drawing in flat colours with hard edges: a body and up to
    four parts that all sit on it (so nothing is a lonely speck)."""
    width, height = fake.random_int(70, 200), fake.random_int(70, 200)
    page = np.full((height, width, 3), paper, dtype=np.uint8)
    top, left = fake.random_int(8, height // 4), fake.random_int(8, width // 4)
    bottom, right = fake.random_int(3 * height // 4, height - 8), fake.random_int(3 * width // 4, width - 8)
    page[top:bottom, left:right] = ink_far_from(fake, paper)
    for _ in range(fake.random_int(0, 4)):
        cy, cx = fake.random_int(top, bottom - 1), fake.random_int(left, right - 1)
        half_h, half_w = fake.random_int(4, height // 5), fake.random_int(4, width // 5)
        page[max(2, cy - half_h) : min(height - 2, cy + half_h), max(2, cx - half_w) : min(width - 2, cx + half_w)] = ink_far_from(
            fake, paper
        )
    return page


@pytest.mark.parametrize("form", ["array", "png_bytes", "bmp_file"])
def test_bulk_picture_keeps_every_flat_colour(kit, tmp_path, form):
    """60 made-up flat-colour drawings on six kinds of paper, read at made-up
    working sizes and with as few as one colour allowed in the map: wherever
    the original is one flat colour, the picture shows exactly that colour."""
    fake = make_fake("picture", form)
    compared = 0
    scales = []
    for index in range(20):
        paper = PAPERS[index % len(PAPERS)]
        page = crisp_drawing(fake, paper)
        options = SketchOptions(
            work_size=fake.random_int(24, 110),
            max_colors=fake.random_int(1, 8),
            gap_ratio=fake.random_element([0.0, 0.25, 0.5]),
        )
        if form == "array":
            source = page
        elif form == "png_bytes":
            source = encode(page, "png")
        else:
            source = tmp_path / f"{index:02d} {fake.first_name()} {fake.word()}.bmp"
            source.write_bytes(encode(page, "bmp"))
        result = analyze(source, options)
        kit.check_guarantees(result, options)
        compared += kit.check_picture(result, page, paper=paper)
        # the scale (revision 3.1): with k = how many pixels of the original
        # one working pixel covers, the smallest whole number from 1 to
        # MAX_PICTURE_SCALE that is at least k.  k is measured on the result:
        # the drawing's longer side in the original against the working pixels
        # it takes.  A drawing whose k is too close to a whole number to be
        # told from outside is not judged; every other one must match exactly.
        left, top, right, bottom = kit.drawn_box(page, paper)
        c0, r0, c1, r1 = result.silhouette_bbox
        if right - left >= bottom - top:
            original, on_raster = right - left, c1 - c0 + 1
        else:
            original, on_raster = bottom - top, r1 - r0 + 1
        expected = kit.picture_scale_for(original, on_raster)
        if expected is not None:
            assert result.picture_scale == expected, (
                f"G12: drawing {index} is {original} pixels long and takes {on_raster} working pixels (reduced about "
                f"{original / on_raster:.2f} times), yet its picture has {result.picture_scale} pixels per working pixel"
            )
            scales.append(expected)
        if index % 4 == 0:  # and without the picture everything else is the same
            bare = analyze(source, options.model_copy(update={"keep_picture": False}))
            assert bare.picture is None
            kit.assert_identical(result, bare, picture=False)
    assert compared > 3000, f"only {compared} spots were compared"
    assert len(scales) >= 12, f"the scale of only {len(scales)} of the 20 drawings could be judged"
    assert len(set(scales)) >= 3  # small, medium and large originals all occurred


# --------------------------------------------------------------------------
# Revision 3: stacks of drawings (analyze_layers)
# --------------------------------------------------------------------------
ITEM_FORMS = ["array", "cut_out", "png_bytes", "bytearray", "path", "str", "pathlike", "jpg_bytes"]


def made_up_item(fake: Faker) -> tuple[np.ndarray, tuple[int, int, int]]:
    """A page of made-up size and paper with one block or oval on it."""
    width, height = fake.random_int(40, 160), fake.random_int(40, 160)
    paper = fake.random_element(PAPERS)
    image = Image.new("RGB", (width, height), paper)
    draw = ImageDraw.Draw(image)
    left, top = fake.random_int(2, width // 3), fake.random_int(2, height // 3)
    right, bottom = fake.random_int(2 * width // 3, width - 3), fake.random_int(2 * height // 3, height - 3)
    shape = draw.ellipse if fake.boolean() else draw.rectangle
    shape((left, top, right, bottom), fill=ink_far_from(fake, paper))
    return np.asarray(image).copy(), paper


def in_form(picture: np.ndarray, paper, form: str, path: Path):
    """The picture as a source of the given form (files go to ``path``)."""
    if form == "array":
        return picture
    if form == "cut_out":  # the paper cut away: transparent
        drawn = (picture != np.array(paper, dtype=np.uint8)).any(axis=2)
        return np.dstack([picture, np.where(drawn, 255, 0).astype(np.uint8)])
    if form == "jpg_bytes":
        return encode(picture, "jpg")
    data = encode(picture, "png")
    if form == "png_bytes":
        return data
    if form == "bytearray":
        return bytearray(data)
    path.write_bytes(data)
    return {"path": path, "str": str(path), "pathlike": FsPath(path)}[form]


def made_up_layer(fake: Faker, form: str, path: Path) -> SketchLayer:
    picture, paper = made_up_item(fake)
    return SketchLayer(
        source=in_form(picture, paper, form, path),
        under=fake.boolean(chance_of_getting_true=25),
        erase=fake.boolean(chance_of_getting_true=10),
        x=fake.random_int(10, 90) / 100,
        y=fake.random_int(10, 90) / 100,
        scale=fake.random_int(30, 120) / 100,
        rotate_deg=fake.random_element([0, 0, 90, 180, 270, fake.random_int(-180, 180)]),
        flip=fake.boolean(),
    )


def test_bulk_stacks_of_made_up_items_in_every_form(kit, tmp_path):
    """40 made-up sketches, each with one to four made-up items stacked on it:
    on top, underneath, as a rubber; moved, resized, turned and mirrored; as
    arrays, cut-outs, bytes and files.  Every stack must keep every promise."""
    fake = make_fake("stacks")
    folder = tmp_path / f"{fake.last_name()} {fake.word()}"
    folder.mkdir()
    built = with_items = 0
    for index in range(40):
        base, _paper = rough_sketch(fake)
        extras = [
            made_up_layer(fake, ITEM_FORMS[(index + k) % len(ITEM_FORMS)], folder / f"{index:02d}-{k} {fake.first_name()}.png")
            for k in range(fake.random_int(1, 4))
        ]
        options = random_options(fake)
        alone = analyze(base, options)
        before = base.copy()
        try:
            result = analyze_layers(base, extras, options)
        except SketchEmptyError:
            assert any(layer.erase for layer in extras), "nothing was rubbed out, yet nothing is left"
            continue
        kit.check_guarantees(result, options, extras=extras)
        assert len(result.layer_boxes) == 1 + len(extras)
        assert len(result.base_ids) == len(alone.regions)  # A4: one entry per region of the base read alone
        assert np.array_equal(base, before)
        if index % 4 == 0:  # A7
            kit.assert_identical(result, analyze_layers(base, tuple(extras), options))
        built += 1
        with_items += any(r.layer > 0 for r in result.regions)
    assert built >= 30 and with_items >= 20
    files = list(folder.iterdir())
    assert files and all(path.suffix == ".png" for path in files)  # nothing was written next to the sources


def test_bulk_items_on_top_land_where_they_are_put(kit):
    """40 made-up items on pages of made-up sizes, each put on top of the same
    body at a made-up place, size and angle: its region is found where the four
    steps of the SketchLayer description say."""
    fake = make_fake("placement")
    options = SketchOptions(work_size=96)
    for _ in range(40):
        page_w, page_h = fake.random_int(100, 300), fake.random_int(100, 300)
        width, height = fake.random_int(30, 50), fake.random_int(24, 40)
        # the block: within 40 pixels of the middle of its page, and whole
        left = min(max(2, page_w // 2 + fake.random_int(-40, 40) - width // 2), page_w - width - 2)
        top = min(max(2, page_h // 2 + fake.random_int(-40, 40) - height // 2), page_h - height - 2)
        ink = ink_far_from(fake, (255, 255, 255))
        factor = fake.random_int(60, 120) / 100  # canvas pixels per pixel of the item's page
        layer = SketchLayer(
            source=kit.item_picture((left, top, left + width, top + height), ink, size=(page_h, page_w)),
            x=fake.random_int(30, 70) / 100,
            y=fake.random_int(30, 70) / 100,
            scale=factor * page_h / 200,
            rotate_deg=fake.random_element([0, 90, -90, 180, fake.random_int(-180, 180), fake.random_int(-360, 360)]),
            flip=fake.boolean(),
        )
        result = analyze_layers(kit.body_picture(), [layer], options)
        kit.check_guarantees(result, options, extras=[layer])
        # an edge that falls between two working pixels may be a thin region of
        # a blended colour, so everything that came from the item counts together
        items = [r for r in result.regions if r.layer == 1]
        assert items, "nothing of the item is in the result"
        assert distance(max(items, key=lambda r: r.area_px).color, ink) < 60
        mask = kit.layer_mask(result, 1)
        found = kit.mask_centre(mask)
        centre = kit.placed((left + width / 2, top + height / 2), (page_w, page_h), (200, 200), layer)
        col, row = kit.stack_spot(result, kit.BODY_BOX, *centre)
        assert abs(found[0] + 0.5 - col) <= 3.5 and abs(found[1] + 0.5 - row) <= 3.5, (
            f"the item is at {found}, expected about ({col:.1f}, {row:.1f})"
        )
        per_pixel = kit.stack_scale(result, kit.BODY_BOX)
        assert int(mask.sum()) == pytest.approx(width * height * factor**2 * per_pixel**2, rel=0.25)


def test_bulk_items_placed_outside_the_canvas_are_kept_and_shown(kit, tmp_path):
    """48 made-up items - blocks of made-up size and colour on pages of made-up
    size, as arrays, cut-outs, bytes and files - each put wholly outside the
    canvas of the same body: to its left, to its right, above or below it, up
    to the limits of x and y, resized, turned and mirrored.  Revision 3.1:
    every one is kept and shown where its placement puts it, with its layer
    box, the body keeps its region, and no warning says it has nothing to
    show."""
    fake = make_fake("outside")
    options = SketchOptions(work_size=160)
    base = kit.body_picture()
    quiet = analyze(base, options).warnings
    sides = ["right", "left", "below", "above"]
    for index in range(48):
        page_w, page_h = fake.random_int(120, 300), fake.random_int(120, 300)
        width, height = fake.random_int(40, 60), fake.random_int(30, 48)
        left = min(max(2, page_w // 2 + fake.random_int(-40, 40) - width // 2), page_w - width - 2)
        top = min(max(2, page_h // 2 + fake.random_int(-40, 40) - height // 2), page_h - height - 2)
        box = (left, top, left + width, top + height)
        ink = ink_far_from(fake, (255, 255, 255))
        factor = fake.random_int(90, 150) / 100  # canvas pixels per pixel of the item's page
        picture = kit.item_picture(box, ink, size=(page_h, page_w))
        form = ITEM_FORMS[index % (len(ITEM_FORMS) - 1)]  # (not JPEG: its soft edges are no flat block)
        placement = dict(
            source=in_form(picture, (255, 255, 255), form, tmp_path / f"{index:02d} {fake.first_name()}.png"),
            scale=factor * page_h / 200,
            rotate_deg=fake.random_element([0, 90, -90, 180, fake.random_int(-180, 180)]),
            flip=fake.boolean(),
            under=fake.boolean(chance_of_getting_true=25),
        )
        # how far the block can reach from the middle of its page, in canvas pixels
        reach = factor * max(math.hypot(x - page_w / 2, y - page_h / 2) for x in (left, left + width) for y in (top, top + height))
        side = sides[index % 4]
        far = min(2.0, 1 + (reach + 6) / 200 + fake.random_int(0, 40) / 100)  # the middle of the page, beyond the canvas
        along = fake.random_int(20, 80) / 100
        x, y = {"right": (far, along), "left": (1 - far, along), "below": (along, far), "above": (along, 1 - far)}[side]
        layer = SketchLayer(x=x, y=y, **placement)
        there = kit.placed_box(box, (page_w, page_h), (200, 200), layer)
        assert kit.outside_canvas(there, (200, 200)), "the test's own arithmetic: the item is not outside"
        whole = kit.whole_box(kit.BODY_BOX, there)

        result = analyze_layers(base, [layer], options)
        kit.check_guarantees(result, options, extras=[layer])
        items = [r for r in result.regions if r.layer == 1]
        assert items, f"item {index}, placed {side} of the canvas, is not in the result"
        assert distance(max(items, key=lambda r: r.area_px).color, ink) < 60
        wanted = kit.spread_box(result, whole, there)
        found = kit.mask_centre(kit.layer_mask(result, 1))
        assert abs(found[0] + 0.5 - (wanted[0] + wanted[2]) / 2) <= 3 and abs(found[1] + 0.5 - (wanted[1] + wanted[3]) / 2) <= 3, (
            f"item {index} is at {found}, expected in the middle of {tuple(round(v, 1) for v in wanted)}"
        )
        entry = result.layer_boxes[1]
        assert entry is not None, f"A3: item {index} is shown but has no layer box"
        off = max(abs(entry[0] - wanted[0]), abs(entry[1] - wanted[1]), abs(entry[2] + 1 - wanted[2]), abs(entry[3] + 1 - wanted[3]))
        assert off <= 3.5, f"layer_boxes[1] of item {index} is {entry}, expected about {tuple(round(v, 1) for v in wanted)}"
        # A4: the body keeps its region
        assert len(result.base_ids) == 1 and result.base_ids[0] is not None
        body = result.region(result.base_ids[0])
        assert body.layer == 0 and distance(body.color, kit.GREEN) < 40
        # A6 does not apply
        told = [text for text in result.warnings if text not in quiet]
        assert not any(names_position(text, 1) for text in told), f"item {index}: {told}"


def names_position(text: str, position: int) -> bool:
    words = {1: ("first", "one"), 2: ("second", "two"), 3: ("third", "three")}
    return bool(re.search(rf"(?<!\d){position}(?!\d)", text)) or any(word in text.lower() for word in words[position])


def test_bulk_blank_and_unusable_items(kit, tmp_path):
    """30 rounds: a blank page of a made-up colour among the items is no error
    (a warning names its position, A6); a file that is not a picture is an
    input error that names its position."""
    fake = make_fake("bad items")
    base = kit.body_picture()
    options = SketchOptions(work_size=48)
    junk_makers = [
        lambda: fake.binary(length=fake.random_int(1, 400)),
        lambda: fake.text(max_nb_chars=200).encode("utf-8"),
        lambda: fake.json(num_rows=3).encode("utf-8"),
        lambda: b"\x89PNG\r\n\x1a\n" + fake.binary(length=fake.random_int(0, 200)),
        lambda: tmp_path / f"missing {fake.word()}.png",
        lambda: str(tmp_path / fake.file_name(extension="jpg")),
    ]
    for index in range(30):
        position = fake.random_int(1, 3)
        extras = [
            SketchLayer(source=kit.item_picture((70, 50, 95, 75), kit.RED)),
            SketchLayer(source=kit.item_picture((105, 85, 130, 110), kit.SKY)),
            SketchLayer(source=kit.item_picture((70, 120, 95, 145), kit.PURPLE)),
        ]
        text = fake.hex_color()
        colour = (int(text[1:3], 16), int(text[3:5], 16), int(text[5:7], 16))
        blank = np.full((fake.random_int(20, 90), fake.random_int(20, 90), 3), colour, dtype=np.uint8)
        path = tmp_path / f"blank {index} {fake.word()}.png"
        form = ["array", "png_bytes", "bytearray", "path", "str"][index % 5]
        extras[position - 1] = SketchLayer(
            source=in_form(blank, colour, form, path), x=fake.random_int(0, 100) / 100, rotate_deg=fake.random_int(-90, 90)
        )
        result = analyze_layers(base, extras, options)
        kit.check_guarantees(result, options, extras=extras)
        assert result.layer_boxes[position] is None
        assert not [r for r in result.regions if r.layer == position]
        assert sorted({r.layer for r in result.regions}) == [k for k in range(4) if k != position]
        assert any(names_position(warning, position) for warning in result.warnings), (position, result.warnings)

        extras[position - 1] = SketchLayer(source=junk_makers[index % len(junk_makers)]())
        with pytest.raises(SketchInputError) as caught:
            analyze_layers(base, extras, options)
        assert names_position(str(caught.value), position), f"the message does not name extra {position}: {caught.value}"
    assert not [path for path in tmp_path.iterdir() if path.name.startswith("missing")]


_NAME_LETTERS = set(string.ascii_letters + string.digits + "_-")
_DEVICES = ["CON", "PRN", "AUX", "NUL"] + [f"COM{i}" for i in range(1, 10)] + [f"LPT{i}" for i in range(1, 10)]


def name_is_plain(name: str) -> bool:
    """The rule for a safe name, one condition at a time."""
    if not 1 <= len(name) <= 64 or name[0] in "_-":
        return False
    return all(ch in _NAME_LETTERS for ch in name) and name.upper() not in _DEVICES


def test_bulk_safe_names(tmp_path):
    """A few thousand made-up names - user names, slugs, file names, German
    first names with umlauts, sentences, paths, device names in every letter
    case, names with a line break at the end - against the written rule.  Every
    accepted name must also really work as a folder name that stays where it
    is put."""
    fake = make_fake("names")
    assert set(RESERVED_NAMES) == set(_DEVICES)
    makers = [
        fake.user_name,
        fake.slug,
        fake.word,
        fake.first_name,
        fake.last_name,
        fake.file_name,
        fake.uuid4,
        fake.license_plate,
        fake.ipv4,
        fake.color_name,
        lambda: fake.sentence(nb_words=3),
        lambda: fake.file_path(depth=2),
        lambda: fake.pystr(min_chars=1, max_chars=70),
        lambda: fake.bothify("piece-##_??"),
        lambda: fake.bothify("#?" * fake.random_int(1, 40)),
        lambda: "".join(ch.lower() if fake.boolean() else ch for ch in fake.random_element(_DEVICES)),
        lambda: fake.random_element(_DEVICES) + fake.random_element(["0", "_", "-a", "x", ".txt", " ", ""]),
        lambda: fake.random_element(["..", "../", "..\\", "/", "C:\\", "~", "."]) + fake.word(),
    ]
    accepted, refused = [], []
    for index in range(3000):
        name = makers[index % len(makers)]()
        endings = ["", "", "", "\n", "\r\n", " ", "\x00"]
        name = name + endings[(index // len(makers)) % len(endings)]
        verdict = is_safe_name(name)
        assert verdict is name_is_plain(name), repr(name)
        (accepted if verdict else refused).append(name)
    assert len(accepted) > 500 and len(refused) > 500  # both answers, in volume
    assert not any(name.endswith(("\n", "\r", " ", "\x00")) for name in accepted)
    assert not any(name.upper() in _DEVICES for name in accepted)
    assert sum(name.upper() in _DEVICES for name in refused) > 50

    out = tmp_path / "pieces"
    out.mkdir()
    for name in sorted(set(accepted)):
        folder = out / name
        folder.mkdir(exist_ok=True)  # two names may differ only in letter case
        assert folder.is_dir() and folder.parent == out and folder.name == name
        (out / f"{name}.txt").write_text("x", encoding="utf-8")
    made = list(out.iterdir())
    assert made and all(path.parent == out for path in made)
    assert [path for path in tmp_path.iterdir()] == [out]  # nothing landed anywhere else
