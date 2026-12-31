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
"""

from __future__ import annotations

import io
import math
import string
from pathlib import Path

import numpy as np
import pytest
from faker import Faker
from PIL import Image, ImageDraw

from contracts.common import RESERVED_NAMES, is_safe_name
from contracts.sketch import RegionKind, SketchEmptyError, SketchInputError, SketchOptions
from sketch2piece.sketch import analyze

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
