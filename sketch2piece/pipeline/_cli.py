"""The command line of sketch2piece (private; the public name is
``sketch2piece.pipeline.main``).

    sketch2piece build  --sketch FILE [--desc TEXT | --desc-file FILE] ...
    sketch2piece prompt --sketch FILE [--desc TEXT | --desc-file FILE] ...
    sketch2piece check  [--blender-path FILE]

This file turns the words on the command line into a BuildRequest, hands it
to ``build_piece`` / ``write_prompt`` and explains the outcome in plain
language.  It never lets an error escape as a Python traceback.

Nothing heavy is imported when this file is loaded: the contracts (and with
them numpy and pydantic) are imported only when a command needs them, so
``sketch2piece check`` can still report what is missing on a computer where a
library is not installed.
"""

from __future__ import annotations

import argparse
import importlib
import os
import platform
import re
import sys
from pathlib import Path
from typing import Any, Sequence

from ._explain import explain_validation, one_line

__all__ = ["main"]

PROG = "sketch2piece"
MAX_DESCRIPTION_FILE_BYTES = 1_000_000
"""A description is a sentence or two; a file this big is something else."""

_FORMAT_NAMES = "glb, stl, ply, obj"

_REQUEST_OPTIONS = {
    "sketch": "--sketch",
    "out_dir": "--out",
    "description": "--desc",
    "name": "--name",
    "recipe_file": "--recipe",
    "height_mm": "--height",
    "mesh_step": "--mesh-step",
    "sprite_frames": "--sprites",
    "formats": "--formats",
    "blender": "--blender",
    "blender_path": "--blender-path",
    "outfit": "--item",
    "item_pictures": "--item",
}
_MODEL_OPTIONS = {
    "kind": "--model",
    "model": "--model-name",
    "url": "--model-url",
    "response_file": "--response",
    "api_key_env": "--api-key-env",
    "think": "--think",
    "questions": "--questions",
}
_SKETCH_OPTIONS = {"work_size": "--work-size"}

# The settings that may follow the picture file in an ``--item`` SPEC, in the
# order the contract lists them, and the field of an item each one sets.
_ITEM_SETTINGS = {
    "id": "id",
    "placement": "placement",
    "x": "x",
    "y": "y",
    "scale": "scale",
    "rotate": "rotate_deg",
    "flip": "flip",
    "thickness": "thickness",
    "hidden": "hidden",
}
_ITEM_NUMBERS = ("x", "y", "scale", "rotate")
_ITEM_SWITCHES = ("flip", "hidden")
_ITEM_FIELD_LABELS = {field: setting for setting, field in _ITEM_SETTINGS.items()}

# How each way of wearing an item reads in the final summary.
_WORN = {
    "front": "in front",
    "beside": "beside",
    "behind": "behind",
    "painted": "painted on",
    "erase": "rubs out what it covers",
}

# The other modules and the functions their contracts say they export.
_TOOL_PARTS = (
    ("sketch", ("analyze", "analyze_layers")),
    ("interpret", ("build_prompt", "interpret")),
    ("items", ("add_item", "remove_item", "modify_item", "item_layers", "dress")),
    ("shape", ("build",)),
    ("export", ("export",)),
    ("blender", ("find_blender", "finish")),
    ("server", ("make_server", "main")),
)

# What each file is for, in the order they are listed after a build.  This
# table only supplies the wording: a file under a key that is not listed here
# is still shown (see _file_lines), so new kinds of export files appear by
# themselves.
_FILE_PURPOSE = (
    ("glb", "the 3D model in ONE file, colours included (Blender, game engines, Windows 3D Viewer, web viewers)"),
    ("stl", "the shape without colour, for 3D-printer software"),
    ("ply", "the 3D model with a colour per point (Blender, MeshLab)"),
    ("obj", "the 3D model for almost every 3D program"),
    ("mtl", "the .obj's material file - keep it next to the .obj"),
    ("texture", "the colour picture the .obj uses - keep it next to the .obj"),
    ("sprites", "the piece pictured from all round on a see-through background, for games that draw flat pictures"),
    ("sprites_meta", "describes the sprite sheet: frame size, layout, where the piece stands"),
    ("blend", "the piece as a Blender file, ready to edit"),
    ("render", "a lit picture of the piece, made by Blender"),
    ("preview", "four pictures of the piece: front, side, back, three-quarter"),
    ("viewer", "double-click it to turn the piece around in your web browser"),
    ("recipe", "the recipe that was used - edit it and rebuild with --recipe"),
    ("base_recipe", "the piece's OWN recipe, without the items - the one to edit and to pass to --recipe"),
    ("outfit", "what the piece wears, and where each item sits"),
    ("regions", "the drawing as numbered colour areas (the numbers the recipe uses)"),
    ("prompt", "exactly what an AI model was, or would be, asked"),
    ("schema", "the answer format a model server can enforce"),
    ("response", "exactly what the AI model answered"),
    ("report", "warnings, sizes, timings and where each file is"),
)


# --------------------------------------------------------------------------
# Printing that cannot fail
# --------------------------------------------------------------------------
def _emit(stream: Any, text: str) -> None:
    """Write one line to a stream; never raises, whatever the console can show."""
    if stream is None:
        return
    line = text + "\n"
    try:
        try:
            stream.write(line)
        except UnicodeEncodeError:
            encoding = getattr(stream, "encoding", None) or "ascii"
            stream.write(line.encode(encoding, "backslashreplace").decode(encoding, "replace"))
        stream.flush()
    except Exception:
        pass


def _say(text: str = "") -> None:
    """Normal output (standard output)."""
    _emit(sys.stdout, text)


def _complain(text: str) -> None:
    """A problem, as one line on standard error."""
    _emit(sys.stderr, one_line(text, 900))


def _sentence(text: object, limit: int = 500) -> str:
    """Text on one line that ends like a sentence."""
    line = one_line(text, limit)
    if line and line[-1] not in ".!?":
        line += "."
    return line


# --------------------------------------------------------------------------
# Reading the command line
# --------------------------------------------------------------------------
class _UsageProblem(Exception):
    """The command line could not be understood."""

    def __init__(self, prog: str, message: str) -> None:
        super().__init__(message)
        self.prog = prog
        self.message = message


class _ParserStop(Exception):
    """The parser has finished by itself (after ``--help``)."""

    def __init__(self, status: int) -> None:
        super().__init__(status)
        self.status = status


class _InputProblem(Exception):
    """An option holds a value that cannot be used; the text is ready to show."""


class _Parser(argparse.ArgumentParser):
    """An ArgumentParser that reports problems instead of ending the program."""

    def error(self, message: str) -> None:  # type: ignore[override]
        raise _UsageProblem(self.prog, message)

    def exit(self, status: int = 0, message: str | None = None) -> None:  # type: ignore[override]
        if message:
            _emit(sys.stderr, message.rstrip("\n"))
        raise _ParserStop(status)

    def _print_message(self, message: str, file: Any = None) -> None:
        if message:
            _emit(file if file is not None else sys.stderr, message.rstrip("\n"))


def _lower(text: str) -> str:
    return text.strip().lower()


def _add_sketch_arguments(parser: argparse.ArgumentParser) -> None:
    """The options shared by ``build`` and ``prompt``."""
    parser.add_argument(
        "--sketch", required=True, metavar="FILE",
        help="the drawing: a PNG, JPEG, BMP, GIF or WebP picture",
    )
    words = parser.add_mutually_exclusive_group()
    words.add_argument(
        "--desc", default=None, metavar="TEXT",
        help='a few words about the piece, for example "a green dragon with red wings"',
    )
    words.add_argument(
        "--desc-file", default=None, metavar="FILE",
        help="read those words from a text file instead",
    )
    parser.add_argument(
        "--out", default=None, metavar="DIR",
        help="folder for this piece's files (default: out/<name> under the current folder)",
    )
    parser.add_argument(
        "--name", default=None, metavar="NAME",
        help="base name of the files; letters, digits, '-' and '_' (default: the sketch's file name)",
    )
    parser.add_argument(
        "--work-size", default=None, type=int, metavar="N",
        help="how finely the drawing is read, 16 to 512 (default 256); bigger gives crisper "
        "colour edges but is slower and makes bigger files; 128 is a quick draft",
    )


def _build_parser() -> _Parser:
    """The parser for all three commands."""
    raw = argparse.RawDescriptionHelpFormatter
    parser = _Parser(
        prog=PROG,
        allow_abbrev=False,
        formatter_class=raw,
        description="Turn a rough colour sketch and a few words into a 3D board-game piece,\n"
        "on your own computer.",
        epilog="examples:\n"
        f'  {PROG} build --sketch dragon.png --desc "a green dragon with red wings"\n'
        f"  {PROG} build --sketch dragon.png --recipe out/dragon/recipe.json --height 60\n"
        f"  {PROG} build --sketch knight.png --item sword.png,placement=beside,x=0.85,scale=0.5\n"
        f'  {PROG} prompt --sketch dragon.png --desc "a green dragon with red wings"\n'
        f"  {PROG} check\n"
        "\n"
        f"For the options of one command:  {PROG} build --help\n"
        "\n"
        "also:\n"
        "  serve: run as a service on the local network - see `python -m sketch2piece serve --help`",
    )
    commands = parser.add_subparsers(dest="command", title="commands", metavar="{build,prompt,check}")

    build = commands.add_parser(
        "build",
        allow_abbrev=False,
        formatter_class=raw,
        help="make the piece: model files, a preview picture and a 3D viewer page",
        description="Make the piece. Everything is written into one folder (see --out).",
        epilog="items - armour, a weapon, a hat, a scar:\n"
        "  Each --item puts one more drawing on the piece; a later one lies on top of\n"
        "  an earlier one. SPEC is the item's picture file, optionally followed by\n"
        "  settings separated by commas. Example:\n"
        "\n"
        f"    {PROG} build --sketch knight.png --item sword.png,placement=beside,x=0.85,y=0.45,scale=0.5,rotate=30\n"
        "\n"
        "  settings:\n"
        "    id=NAME            the item's name: letters, digits, '-' and '_', at most 40\n"
        "                       (default: the picture's file name without its ending,\n"
        "                       other characters turned into '_'; \"item\" if nothing\n"
        "                       usable is left)\n"
        "    placement=WORD     front (default) | beside | behind | painted | erase\n"
        "                       front = lies on the piece (shield, mask); beside = joined\n"
        "                       on at its edge (sword held out, hat); behind = only what\n"
        "                       sticks out is seen (cape, wings); painted = colour only\n"
        "                       (scar, war paint); erase = removes what it covers\n"
        "    x=N  y=N           where the item's centre goes on the piece's picture:\n"
        "                       0 = left / top edge, 1 = right / bottom edge (default 0.5)\n"
        "    scale=N            the item picture's height as a share of the piece\n"
        "                       picture's height (default 1)\n"
        "    rotate=N           degrees to turn it clockwise (default 0)\n"
        "    flip=true|false    mirror it left to right first (default false)\n"
        "    thickness=WORD     flat | thin (default) | normal | round\n"
        "    hidden=true|false  keep the item but build the piece without it\n"
        "\n"
        "  With no settings, an item drawn on a copy of the piece's picture lands\n"
        "  exactly where it was drawn. A picture whose file name contains a comma\n"
        "  cannot be given this way. The piece is built again from its drawings every\n"
        "  time: leave an --item out and the piece is exactly as it was. With items,\n"
        "  --recipe names the piece's OWN recipe (base_recipe.json), not recipe.json.",
    )
    _add_sketch_arguments(build)
    build.add_argument(
        "--model", default="none", type=_lower, choices=("none", "file", "ollama", "openai"),
        help="where the recipe comes from: none = built-in rules, no AI (default); "
        "file = a saved reply; ollama / openai = a model server",
    )
    build.add_argument(
        "--model-name", default=None, metavar="NAME",
        help="the model's name as the server knows it (needed for ollama and openai)",
    )
    build.add_argument(
        "--model-url", default=None, metavar="URL",
        help="address of the model server (default: this computer)",
    )
    build.add_argument(
        "--response", default=None, metavar="FILE",
        help="with --model file: the text file holding the model's reply",
    )
    build.add_argument(
        "--no-image", action="store_true",
        help="do not send the region picture to the model",
    )
    build.add_argument(
        "--api-key-env", default=None, metavar="NAME",
        help="with --model openai: NAME of an environment variable that holds an access token",
    )
    build.add_argument(
        "--strict-model", action="store_true",
        help="stop with an error when the model cannot be reached "
        "(default: carry on with the built-in rules)",
    )
    build.add_argument(
        "--think", action="store_true",
        help="with --model ollama: let a \"thinking\" model reason before it answers (slower)",
    )
    build.add_argument(
        "--questions", default=None, type=_lower, choices=("full", "basic"),
        help="how much the model is asked: full = about every part of the drawing (default); "
        "basic = only three multiple-choice questions (style, thickness, base) - fast, "
        "and reliable with a very small model",
    )
    build.add_argument(
        "--item", action="append", default=None, metavar="SPEC",
        help="put an item (armour, a weapon, a hat) on the piece: the item's picture file, "
        "optionally followed by settings separated by commas; can be given several times - "
        "see 'items' below for the settings and an example",
    )
    build.add_argument(
        "--recipe", default=None, metavar="FILE",
        help="rebuild from this (edited) recipe.json; no AI is used "
        "(with --item: the piece's own recipe, base_recipe.json)",
    )
    build.add_argument(
        "--height", default=None, type=float, metavar="MM",
        help="total height of the piece in millimetres, 5 to 500 (overrides the recipe)",
    )
    build.add_argument(
        "--mesh-step", default=None, type=int, metavar="N",
        help="how fine the 3D surface is, 1 to 8: 1 = finest and biggest files, larger = coarser "
        "and smaller files (overrides the recipe, which normally says 2); the colours stay "
        "sharp either way because they live in the texture picture",
    )
    build.add_argument(
        "--sprites", default=None, type=int, metavar="N",
        help="how many directions the sprite sheet shows the piece from, 0 to 64 (default 16); "
        "0 writes no sprite sheet",
    )
    build.add_argument(
        "--formats", default="glb,stl,ply,obj", metavar="LIST",
        help="model files to write, separated by commas (default: glb,stl,ply,obj)",
    )
    build.add_argument(
        "--blender", default="auto", type=_lower, choices=("auto", "off", "require"),
        help="auto = use Blender if it is installed (default); off = never; "
        "require = the build fails without it",
    )
    build.add_argument(
        "--blender-path", default=None, metavar="FILE",
        help="full path of the Blender program, if it is not found by itself",
    )

    prompt = commands.add_parser(
        "prompt",
        allow_abbrev=False,
        formatter_class=raw,
        help="only write the question for an AI model, so it can be put to any model by hand",
        description="Write prompt.txt, regions.png and reply_schema.json and stop. No model is asked.\n"
        "Put the question to any model yourself, save its answer in a text file and run:\n"
        f"  {PROG} build --sketch FILE --model file --response ANSWER_FILE",
    )
    _add_sketch_arguments(prompt)
    prompt.add_argument(
        "--questions", default=None, type=_lower, choices=("full", "basic"),
        help="which question to write: full = about every part of the drawing (default); "
        "basic = the short one, only three multiple-choice questions (style, thickness, base) - "
        "for a very small model",
    )

    check = commands.add_parser(
        "check",
        allow_abbrev=False,
        formatter_class=raw,
        help="show what is available on this computer (Python, the libraries, Blender)",
        description="Show what is available on this computer. Nothing is built.",
    )
    check.add_argument(
        "--blender-path", default=None, metavar="FILE",
        help="also look for Blender at this exact place",
    )
    return parser


# --------------------------------------------------------------------------
# From options to a BuildRequest
# --------------------------------------------------------------------------
def _path_option(value: str, option: str) -> Path:
    """A file or folder name given on the command line, as a Path."""
    if not value.strip():
        raise _InputProblem(f"{option} needs a file or folder name, but an empty one was given.")
    if "\x00" in value:
        raise _InputProblem(f"{option} holds a character that cannot be part of a file name.")
    return Path(value)


def _clean_name(stem: str, limit: int, fallback: str) -> str:
    """A file name's stem turned into a safe name of at most ``limit`` characters.

    Every character that is not a letter (A-Z, a-z), digit, '-' or '_' is
    replaced by '_', then any '_' and '-' at the start are dropped, then the
    rest is cut to ``limit``.  ``fallback`` if nothing usable is left (an
    empty stem, or one made only of other characters, '_' and '-').  A result
    the name rule still refuses - a Windows device name such as ``con`` or
    ``NUL`` - gets a '_' added (``con_``).  The result always passes
    ``contracts.common.is_safe_name``.
    """
    from contracts.common import is_safe_name

    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", stem).lstrip("_-")[:limit]
    if is_safe_name(cleaned):
        return cleaned
    if cleaned:
        padded = cleaned[: limit - 1] + "_"
        if is_safe_name(padded):
            return padded
    return fallback


def _default_name(sketch: Path) -> str:
    """The piece's name when ``--name`` is not given: the sketch's file name
    without extension, cleaned by :func:`_clean_name` and cut to 64
    characters; "piece" if nothing usable is left."""
    return _clean_name(sketch.stem, 64, "piece")


def _default_item_id(picture: Path) -> str:
    """An item's id when its SPEC gives none - the same rule as the client's:
    the picture's file name without ending, cleaned by :func:`_clean_name`
    and cut to 40 characters; "item" if nothing usable is left."""
    from contracts.items import MAX_ITEM_ID_CHARS

    return _clean_name(picture.stem, MAX_ITEM_ID_CHARS, "item")


# --------------------------------------------------------------------------
# --item SPEC
# --------------------------------------------------------------------------
def _item_problem(spec: str, text: str) -> _InputProblem:
    """An _InputProblem that says which ``--item`` it is about.

    A long SPEC is shortened from the front: its end - the file name and the
    settings - is what tells one ``--item`` from another.
    """
    shown = one_line(spec, 4000)
    if len(shown) > 80:
        shown = "..." + shown[-77:]
    return _InputProblem(f"--item {shown}: {text}")


def _parse_item(spec: str) -> tuple[dict[str, Any], Path]:
    """One ``--item`` SPEC -> (the item's settings as Item fields, its picture).

    SPEC is the picture file, optionally followed by ``setting=value`` pieces
    separated by commas; blanks around the commas and around '=' are ignored,
    setting names and word values may be in any letter case, and an empty
    piece (a doubled or trailing comma) is skipped.  The id is filled in from
    the file name when it is not given.  Anything that cannot be understood,
    and a picture file that does not exist, raises _InputProblem with a
    ready-to-show sentence.
    """
    import difflib
    import math

    from contracts.common import RESERVED_NAMES, is_safe_name
    from contracts.items import MAX_ITEM_ID_CHARS, Placement
    from contracts.recipe import Thickness

    pieces = spec.split(",")
    if not pieces[0].strip():
        raise _InputProblem(
            "--item needs the item's picture file first, for example --item sword.png,placement=beside."
        )
    # Blanks around the commas are not part of anything, the file name included.
    picture = _path_option(pieces[0].strip(), "--item")

    given: dict[str, str] = {}
    for raw in pieces[1:]:
        piece = raw.strip()
        if not piece:
            continue
        name, equals, value = piece.partition("=")
        name, value = name.strip().lower(), value.strip()
        if not equals or not name:
            raise _item_problem(
                spec,
                f"'{one_line(piece, 40)}' is not a setting. After the picture file come settings such as "
                "placement=beside, separated by commas (a picture whose file name contains a comma "
                "cannot be given this way).",
            )
        if name not in _ITEM_SETTINGS:
            guess = difflib.get_close_matches(name, list(_ITEM_SETTINGS), n=1, cutoff=0.6)
            hint = f" (did you mean '{guess[0]}'?)" if guess else ""
            raise _item_problem(
                spec,
                f"'{one_line(name, 40)}' is not a setting of an item{hint}. "
                f"The settings are: {', '.join(_ITEM_SETTINGS)}.",
            )
        if name in given:
            raise _item_problem(spec, f"the setting '{name}' is given twice.")
        if not value:
            raise _item_problem(spec, f"the setting '{name}' has no value; write it as {name}=VALUE.")
        given[name] = value

    fields: dict[str, Any] = {}
    for name, value in given.items():
        shown = one_line(value, 40)
        if name == "id":
            if value.upper() in RESERVED_NAMES:
                raise _item_problem(
                    spec,
                    f"the id '{shown}' cannot be used: Windows keeps that name for a device. "
                    "Choose another name.",
                )
            if not is_safe_name(value) or len(value) > MAX_ITEM_ID_CHARS:
                raise _item_problem(
                    spec,
                    f"the id '{shown}' cannot be used: an item's name may hold only letters, digits, '-' "
                    f"and '_', must start with a letter or digit and be at most {MAX_ITEM_ID_CHARS} "
                    "characters long.",
                )
            fields["id"] = value
        elif name in _ITEM_NUMBERS:
            try:
                number = float(value)
            except ValueError:
                number = math.nan
            if not math.isfinite(number):
                example = "30" if name == "rotate" else "0.5"
                raise _item_problem(
                    spec, f"{name} should be a number, such as {name}={example} (found '{shown}')."
                )
            fields[_ITEM_SETTINGS[name]] = number
        elif name in _ITEM_SWITCHES:
            word = value.lower()
            if word not in ("true", "false"):
                raise _item_problem(spec, f"{name} should be true or false (found '{shown}').")
            fields[name] = word == "true"
        else:  # placement, thickness: one word from a fixed list
            words = [member.value for member in (Placement if name == "placement" else Thickness)]
            if value.lower() not in words:
                raise _item_problem(spec, f"{name} should be one of {', '.join(words)} (found '{shown}').")
            fields[name] = value.lower()
    if "id" not in fields:
        fields["id"] = _default_item_id(picture)

    try:
        is_file, is_folder = os.path.isfile(picture), os.path.isdir(picture)
    except (OSError, ValueError):
        is_file = is_folder = False
    if is_folder:
        raise _InputProblem(f"The item picture '{picture}' is a folder, not a picture file.")
    if not is_file:
        raise _InputProblem(f"The item picture '{picture}' was not found.")
    return fields, picture


def _parse_items(specs: Sequence[str]) -> tuple[Any, dict[str, Path]]:
    """All ``--item`` options -> (the Outfit, item id -> picture file).

    The items keep the order they were given in (a later one lies on top of
    an earlier one).  A SPEC that cannot be understood, a missing picture, a
    value an item does not allow, an id used twice or more items than a piece
    can wear raises _InputProblem.
    """
    from pydantic import ValidationError

    from contracts.items import MAX_ITEM_ID_CHARS, MAX_ITEMS, Item, Outfit

    if len(specs) > MAX_ITEMS:
        raise _InputProblem(
            f"--item was given {len(specs)} times, but a piece can wear at most {MAX_ITEMS} items."
        )
    items: list[Any] = []
    pictures: dict[str, Path] = {}
    for spec in specs:
        fields, picture = _parse_item(spec)
        try:
            item = Item(**fields)
        except ValidationError as exc:
            raise _item_problem(
                spec, _sentence("unusable value: " + explain_validation(exc, labels=_ITEM_FIELD_LABELS))
            ) from None
        if item.id in pictures:
            raise _item_problem(
                spec,
                f"two items are both called '{item.id}'. Give one of them another name by adding "
                f"id=NAME to it, for example id={item.id[: MAX_ITEM_ID_CHARS - 2]}_2.",
            )
        items.append(item)
        pictures[item.id] = picture
    try:
        return Outfit(items=tuple(items)), pictures
    except ValidationError as exc:
        raise _InputProblem(_sentence("--item: unusable value: " + explain_validation(exc))) from None


def _read_description(args: argparse.Namespace) -> str:
    """The description from ``--desc`` or ``--desc-file`` ("" when neither)."""
    if args.desc_file is None:
        return args.desc or ""
    path = _path_option(args.desc_file, "--desc-file")
    try:
        if os.path.isdir(path):
            raise _InputProblem(f"The description file '{path}' is a folder, not a text file.")
        with open(path, "rb") as handle:
            data = handle.read(MAX_DESCRIPTION_FILE_BYTES + 1)
    except FileNotFoundError:
        raise _InputProblem(f"The description file '{path}' was not found.") from None
    except (OSError, ValueError) as exc:
        reason = one_line(getattr(exc, "strerror", None) or exc, 200)
        raise _InputProblem(f"The description file '{path}' could not be read ({reason}).") from None
    if len(data) > MAX_DESCRIPTION_FILE_BYTES:
        raise _InputProblem(f"The description file '{path}' is too large; a description is a few words.")
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    return data.decode("utf-8-sig", errors="replace")


def _parse_formats(text: str) -> tuple:
    """``glb,stl`` -> (ExportFormat.GLB, ExportFormat.STL); unknown names are refused."""
    from contracts.export import ExportFormat

    known = {item.value: item for item in ExportFormat}
    chosen = []
    for raw in text.split(","):
        word = raw.strip().lower().lstrip(".")
        if not word:
            continue
        if word not in known:
            raise _InputProblem(
                f"--formats: '{one_line(raw, 40)}' is not a kind of file this tool writes. "
                f"Choose from {_FORMAT_NAMES}, separated by commas."
            )
        if known[word] not in chosen:
            chosen.append(known[word])
    if not chosen:
        raise _InputProblem(f"--formats needs at least one of {_FORMAT_NAMES}.")
    return tuple(chosen)


def _model_config(args: argparse.Namespace) -> Any:
    """The ModelConfig the model options describe."""
    from pydantic import ValidationError

    from contracts.interpret import FailureMode, ModelConfig

    if args.model in ("ollama", "openai") and args.model_name is None:
        raise _InputProblem(
            f"--model {args.model} needs to know which model to ask: add --model-name NAME "
            "(the name the model server knows it by)."
        )
    if args.model == "file" and args.response is None:
        raise _InputProblem(
            "--model file needs the reply to read: add --response FILE "
            "(a text file holding the model's answer)."
        )
    settings: dict[str, Any] = {}
    if args.questions is not None:  # otherwise the contract's default (the full question) applies
        settings["questions"] = args.questions
    try:
        return ModelConfig(
            kind=args.model,
            model=args.model_name,
            url=args.model_url,
            response_file=None if args.response is None else _path_option(args.response, "--response"),
            send_image=not args.no_image,
            think=bool(args.think),
            api_key_env=args.api_key_env,
            on_failure=FailureMode.RAISE if args.strict_model else FailureMode.FALLBACK,
            **settings,
        )
    except ValidationError as exc:
        raise _InputProblem(
            _sentence("Unusable value: " + explain_validation(exc, labels=_MODEL_OPTIONS))
        ) from None


def _make_request(args: argparse.Namespace, *, for_build: bool) -> Any:
    """Turn the parsed options into a BuildRequest, or raise _InputProblem."""
    from pydantic import ValidationError

    from contracts.common import is_safe_name
    from contracts.pipeline import BuildRequest
    from contracts.sketch import SketchOptions

    sketch = _path_option(args.sketch, "--sketch")
    description = _read_description(args)
    if args.name is None:
        name = _default_name(sketch)
    elif is_safe_name(args.name):
        name = args.name
    else:
        raise _InputProblem(
            f"--name '{one_line(args.name, 80)}' cannot be used: a name may hold only letters, digits, "
            "'-' and '_', must start with a letter or digit and be at most 64 characters long."
        )
    out_dir = _path_option(args.out, "--out") if args.out is not None else Path("out") / name

    fields: dict[str, Any] = {"sketch": sketch, "out_dir": out_dir, "description": description, "name": name}
    if args.work_size is not None:
        try:
            fields["sketch_options"] = SketchOptions(work_size=args.work_size)
        except ValidationError as exc:
            raise _InputProblem(
                _sentence("Unusable value: " + explain_validation(exc, labels=_SKETCH_OPTIONS))
            ) from None
    if for_build:
        fields["model"] = _model_config(args)
        fields["formats"] = _parse_formats(args.formats)
        fields["blender"] = args.blender
        if args.recipe is not None:
            fields["recipe_file"] = _path_option(args.recipe, "--recipe")
        if args.height is not None:
            fields["height_mm"] = args.height
        if args.mesh_step is not None:
            fields["mesh_step"] = args.mesh_step
        if args.sprites is not None:
            fields["sprite_frames"] = args.sprites
        if args.blender_path is not None:
            fields["blender_path"] = _path_option(args.blender_path, "--blender-path")
        if args.item:
            fields["outfit"], fields["item_pictures"] = _parse_items(args.item)
    elif args.questions is not None:
        # ``prompt`` asks no model; of the model settings only the choice of
        # question matters, and it is written out exactly as a build would.
        from contracts.interpret import ModelConfig

        try:
            fields["model"] = ModelConfig(questions=args.questions)
        except ValidationError as exc:
            raise _InputProblem(
                _sentence("Unusable value: " + explain_validation(exc, labels=_MODEL_OPTIONS))
            ) from None
    try:
        return BuildRequest(**fields)
    except ValidationError as exc:
        raise _InputProblem(
            _sentence("Unusable value: " + explain_validation(exc, labels=_REQUEST_OPTIONS))
        ) from None


# --------------------------------------------------------------------------
# Explaining the outcome
# --------------------------------------------------------------------------
def _explain_failure(exc: BaseException, request: Any) -> tuple[int, str]:
    """The return code and the one-line explanation for a failed command.

    2 = the input was unusable, 1 = the input was fine but the work failed
    (or something unexpected happened).
    """
    from contracts.blender import BlenderError, BlenderNotFoundError
    from contracts.common import Sketch2PieceError
    from contracts.export import ExportIOError
    from contracts.interpret import ModelUnavailableError
    from contracts.items import ItemsError
    from contracts.pipeline import PipelineInputError
    from contracts.shape import ShapeEmptyError
    from contracts.sketch import SketchEmptyError, SketchInputError

    detail = _sentence(exc) or f"{type(exc).__name__}."
    wears_items = bool(_items_of(request))
    if isinstance(exc, PipelineInputError):
        return 2, detail
    if isinstance(exc, SketchInputError):
        if wears_items:  # the unusable picture may be the sketch or one of the items
            return 2, (
                f"A picture could not be used: {detail} "
                "Check that --sketch and every --item name a PNG, JPEG, BMP, GIF or WebP picture."
            )
        return 2, (
            f"The sketch could not be used: {detail} "
            "Check that --sketch names a PNG, JPEG, BMP, GIF or WebP picture."
        )
    if isinstance(exc, SketchEmptyError):
        if wears_items:
            return 1, (
                f"No drawing was left to build: {detail} "
                "Try stronger colours on a plain, evenly coloured background, and check that no "
                "'erase' item rubs out the whole piece."
            )
        return 1, (
            f"No drawing was found in the sketch: {detail} "
            "Try stronger colours on a plain, evenly coloured background."
        )
    if isinstance(exc, ItemsError):
        return 1, (
            f"The items could not be put on the piece: {detail} "
            "This looks like a fault inside the tool rather than in your pictures."
        )
    if isinstance(exc, ModelUnavailableError):
        return 1, (
            f"The AI model could not be used: {detail} Check that the model server is running and the "
            "address and model name are right, or leave out --strict-model to carry on with the built-in rules."
        )
    if isinstance(exc, ShapeEmptyError):
        return 1, (
            f"Nothing could be built from this sketch: {detail} "
            "Try a bolder drawing with filled-in areas, or a larger --work-size."
        )
    if isinstance(exc, ExportIOError):
        return 1, (
            f"The files could not be written: {detail} Check that the output folder can be written to "
            "and that none of the files is open in another program."
        )
    if isinstance(exc, BlenderError):
        written = f"The other files were still written to {_shown_folder(request)}."
        if isinstance(exc, BlenderNotFoundError):
            return 1, (
                f"{detail} {written} Install Blender or point at it with --blender-path, "
                "or use --blender auto to build without it."
            )
        return 1, (
            f"Blender was required but did not finish: {_sentence(exc, 300)} {written} "
            "Use --blender auto to build without it."
        )
    if isinstance(exc, Sketch2PieceError):
        return 1, f"The piece could not be made: {detail}"
    return 1, f"Unexpected problem: {type(exc).__name__}: {one_line(exc)}"


def _shown_folder(request: Any) -> str:
    """The request's output folder as an absolute path, for messages."""
    try:
        return os.path.abspath(os.fspath(request.out_dir))
    except Exception:
        return "the output folder"


def _items_of(holder: Any) -> tuple:
    """The items of ``holder.outfit`` (a request or a report); an empty tuple
    when there are none or the outfit cannot be read.  Never raises."""
    try:
        return tuple(holder.outfit.items)
    except Exception:
        return ()


def _items_text(items: Sequence[Any]) -> str:
    """The items a piece wears as one line: ``sword (beside), cape (behind)``.

    Each item is named by its id with how it is worn; one that is put away
    (hidden) says so.  Never raises.
    """
    said = []
    for item in items:
        try:
            placement = getattr(item.placement, "value", str(item.placement))
            how = _WORN.get(placement, placement)
            if item.hidden:
                how += "; put away, so not built"
            said.append(f"{item.id} ({how})")
        except Exception:
            said.append(one_line(item, 60))
    return ", ".join(said)


def _file_lines(files: Any, out_dir: Any, request: Any = None) -> list[tuple[str, str]]:
    """(file name, what it is for) for every written file, in a helpful order.

    Every key in ``files`` gets a line: the known ones with a plain-language
    purpose, any other with its key in brackets.
    """
    remaining = dict(files)
    wording = dict(_FILE_PURPOSE)
    if "texture" in remaining or "mtl" in remaining:  # the model carries a texture picture
        wording["glb"] = (
            "the 3D model in ONE file with its colour texture packed inside "
            "(Blender, game engines, Windows 3D Viewer, web viewers)"
        )
        wording["obj"] = (
            "the 3D model for almost every 3D program - its colours are in the .mtl "
            "and _texture.png files, which must stay next to it"
        )
    if "base_recipe" in remaining:  # the piece wears items: recipe.json is not the one to edit
        wording["recipe"] = (
            "the recipe that was used, items included - to change the piece itself, "
            "edit base_recipe.json instead"
        )
    frames = getattr(request, "sprite_frames", None)
    if isinstance(frames, int) and frames > 0:
        wording["sprites"] = (
            f"the piece pictured from {frames} directions on a see-through background, "
            "for games that draw flat pictures"
        )
    ordered: list[tuple[Any, str]] = []
    for key, _ in _FILE_PURPOSE:
        if key in remaining:
            ordered.append((remaining.pop(key), wording[key]))
    for key, path in remaining.items():
        ordered.append((path, f"({key})"))
    lines: list[tuple[str, str]] = []
    for path, purpose in ordered:
        try:
            shown = str(Path(path).relative_to(out_dir))
        except Exception:
            shown = str(path)
        lines.append((shown, purpose))
    return lines


def _print_files(files: Any, out_dir: Any, request: Any = None) -> None:
    lines = _file_lines(files, out_dir, request)
    width = min(32, max((len(name) for name, _ in lines), default=0))
    for name, purpose in lines:
        _say(f"  {name:<{width}}  {purpose}")


def _size_text(path: Any) -> str:
    """A file's size in everyday units ("" if it cannot be read)."""
    try:
        size = os.path.getsize(path)
    except (OSError, ValueError, TypeError):
        return ""
    if size < 1024:
        return f"{size} bytes"
    if size < 1024 * 1024:
        return f"{size / 1024:.0f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def _print_build_summary(report: Any, request: Any) -> None:
    """The final summary of a successful build, on standard output."""
    _say(f"Done. The piece is in this folder: {report.out_dir}")
    _say()
    _say("Files written:")
    _print_files(report.files, report.out_dir, request)
    _say()

    origin = getattr(report.recipe_origin, "value", str(report.recipe_origin))
    model_kind = getattr(request.model.kind, "value", "none")
    if origin == "file":
        source = f"read from your recipe file {request.recipe_file}"
    elif origin == "model":
        source = "filled in by the AI model"
    elif model_kind != "none":
        source = "from the built-in rules - the AI model supplied nothing usable (see the warnings)"
    else:
        source = "from the built-in rules (no AI model was asked)"
    _say(f"Recipe:   {source}")

    items = _items_of(report)
    if items:
        _say(f"Wearing:  {_items_text(items)}")

    width, height, depth = report.stats.size_mm
    _say(f"Size:     {width:.1f} mm wide, {height:.1f} mm tall, {depth:.1f} mm deep")

    model_line = f"Model:    {report.stats.face_count:,} triangles"
    glb = report.files.get("glb")
    glb_size = _size_text(glb) if glb is not None else ""
    if glb_size:
        model_line += f"; {Path(glb).name} is {glb_size}"
    _say(model_line)

    if report.blender_used:
        version = f" (version {report.blender_version})" if report.blender_version else ""
        _say(f"Blender:  used{version}")
    elif getattr(request.blender, "value", "") == "off":
        _say("Blender:  switched off")
    else:
        _say("Blender:  not used (see the warnings)")
    total = report.timings_s.get("total")
    if isinstance(total, (int, float)):
        _say(f"Time:     {total:.1f} seconds")

    _say()
    if report.warnings:
        count = len(report.warnings)
        _say(f"Warnings ({count}):")
        for warning in report.warnings:
            _say(f"  - {one_line(warning, 400)}")
    else:
        _say("No warnings.")
    _say()
    _say("To look at the piece, open viewer.html or preview.png in that folder.")
    for_a_game = []
    if glb is not None:
        for_a_game.append(f"load {Path(glb).name} in a 3D program or renderer (the colours travel inside it)")
    sprites = report.files.get("sprites")
    if sprites is not None:
        for_a_game.append(f"draw the pictures in {Path(sprites).name} (no 3D needed)")
    if for_a_game:
        _say("For a game: " + ", or ".join(for_a_game) + ".")
    if items:
        _say(
            "To change the piece itself, edit base_recipe.json and run build again with "
            "--recipe base_recipe.json and the same --item options."
        )
        _say(
            "To move, change, add or take off an item, run build again with other --item options "
            "(and --recipe base_recipe.json, so that no model is asked again)."
        )
    else:
        _say("To change it, edit recipe.json and run build again with --recipe.")


# --------------------------------------------------------------------------
# The three commands
# --------------------------------------------------------------------------
def _prepare(args: argparse.Namespace, *, for_build: bool) -> tuple[Any, int]:
    """(request, 0), or (None, return code) after explaining what is wrong."""
    try:
        return _make_request(args, for_build=for_build), 0
    except _InputProblem as problem:
        _complain(str(problem))
        return None, 2
    except ImportError as exc:
        _complain(
            f"{PROG} cannot start because something it needs could not be loaded ({one_line(exc, 200)}). "
            f"Run '{PROG} check' to see what is missing."
        )
        return None, 1


def _looks_like_dressed_recipe(recipe_file: Any) -> bool:
    """True when ``--recipe`` names a recipe.json that has a base_recipe.json
    next to it - the sign that it is the recipe WITH the items of an earlier
    build, not the piece's own.  Only used to print a hint.  Never raises."""
    try:
        from contracts.pipeline import BASE_RECIPE_FILE, RECIPE_FILE

        path = Path(recipe_file)
        return path.name.lower() == RECIPE_FILE and os.path.isfile(path.with_name(BASE_RECIPE_FILE))
    except Exception:
        return False


def _cmd_build(args: argparse.Namespace) -> int:
    request, code = _prepare(args, for_build=True)
    if request is None:
        return code
    if args.response is not None and args.model != "file":
        _say("Note: --response is only read with --model file; it is not used in this run.")
    if args.think and args.model != "ollama":
        _say("Note: --think only has an effect with --model ollama; it changes nothing in this run.")
    items = _items_of(request)
    if items and _looks_like_dressed_recipe(request.recipe_file):
        _say(
            "Note: with --item, --recipe should name the piece's OWN recipe (base_recipe.json). "
            "The recipe.json next to it already includes the items of an earlier build."
        )
    if items:
        count = f"{len(items)} item{'s' if len(items) != 1 else ''}"
        _say(f"Building '{request.name}' from the sketch {request.sketch}, wearing {count} ...")
    else:
        _say(f"Building '{request.name}' from the sketch {request.sketch} ...")
    pipeline = importlib.import_module("sketch2piece.pipeline")
    try:
        report = pipeline.build_piece(request)
    except Exception as exc:
        code, text = _explain_failure(exc, request)
        _complain(text)
        return code
    _print_build_summary(report, request)
    return 0


def _cmd_prompt(args: argparse.Namespace) -> int:
    request, code = _prepare(args, for_build=False)
    if request is None:
        return code
    _say(f"Reading the sketch {request.sketch} ...")
    pipeline = importlib.import_module("sketch2piece.pipeline")
    try:
        report = pipeline.write_prompt(request)
    except Exception as exc:
        code, text = _explain_failure(exc, request)
        _complain(text)
        return code
    _say(f"Done. The question for a model is in this folder: {report.out_dir}")
    _say()
    _say("Files written:")
    _print_files(report.files, report.out_dir)
    _say()
    # The full question is the default and is not mentioned; any shorter one is,
    # and is carried into the suggested build so its prompt.txt shows the same.
    asked = getattr(getattr(request.model, "questions", None), "value", "full")
    same_question = "" if asked == "full" else f" --questions {asked}"
    if same_question:
        _say(
            f"This is the short question (--questions {asked}): the model is asked for three "
            "multiple-choice answers only - style, thickness and base."
        )
        _say()
    _say("No model was asked. To use a model by hand: give it the text in prompt.txt")
    _say("(and the picture regions.png if it can see pictures), save its answer in a")
    _say("text file, then run:")
    _say(
        f"  {PROG} build --sketch {_quoted(request.sketch)} --model file --response ANSWER_FILE{same_question}"
    )
    return 0


def _quoted(value: object) -> str:
    """A path as it can be typed on a command line (quoted when it has blanks)."""
    text = str(value)
    return f'"{text}"' if any(ch.isspace() for ch in text) else text


def _library_version(module_name: str) -> str:
    """The version of an installed library, or 'not available (reason)'."""
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        return f"not available ({type(exc).__name__}: {one_line(exc, 120)})"
    version = getattr(module, "__version__", None) or getattr(module, "VERSION", None)
    return str(version) if version else "installed (version unknown)"


def _blender_version(blender: Any, found: Any) -> str | None:
    """Blender's version, read through the blender module without building
    anything (its contract: with nothing to save and nothing to render only
    the version is looked up).  None when it cannot be read."""
    import tempfile

    try:
        from contracts.blender import BlenderOptions
        from contracts.mesh import Mesh

        mesh = Mesh(
            vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
            faces=[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            colors=[[128, 128, 128]] * 4,
        )
        options = BlenderOptions(blender_path=found, save_blend=False, render=False, timeout_s=30.0)
        with tempfile.TemporaryDirectory(prefix="sketch2piece-check-") as folder:
            result = blender.finish(mesh, folder, options)
        version = getattr(result, "version", None)
        return str(version) if version else None
    except Exception:
        return None


def _cmd_check(args: argparse.Namespace) -> int:
    """Print what is available on this computer.  Always returns 0."""
    try:
        _say(f"{PROG} check - what is available on this computer")
        _say()

        bits = 64 if sys.maxsize > 2**32 else 32
        good = bits == 64 and sys.version_info >= (3, 11)
        verdict = "fine" if good else "this tool wants 64-bit Python 3.11 or newer"
        _say(f"  Python     {platform.python_version()}, {bits}-bit - {verdict}")

        for label, module_name in (("numpy", "numpy"), ("Pillow", "PIL"), ("pydantic", "pydantic")):
            _say(f"  {label:<10} {_library_version(module_name)}")

        ready, broken = [], []
        for part, entry_points in _TOOL_PARTS:
            try:
                module = importlib.import_module(f"sketch2piece.{part}")
            except Exception as exc:
                broken.append(f"{part} ({type(exc).__name__}: {one_line(exc, 120)})")
                continue
            missing = [name for name in entry_points if not callable(getattr(module, name, None))]
            if missing:
                broken.append(f"{part} (incomplete: no '{', '.join(missing)}')")
            else:
                ready.append(part)
        _say(f"  Tool parts ready: {', '.join(ready) if ready else 'none'}")
        if broken:
            _say(f"             not available: {'; '.join(broken)}")
        _say(
            "  Textures and sprite sheets are made by the tool itself - "
            "no extra software is needed for them"
        )

        explicit = args.blender_path if args.blender_path else None
        try:
            blender = importlib.import_module("sketch2piece.blender")
            found = blender.find_blender(explicit)
        except Exception as exc:
            _say(f"  Blender    could not be looked for ({type(exc).__name__}: {one_line(exc, 120)})")
            found = None
        else:
            if found is None:
                where = f"not found at {explicit}" if explicit else "not found"
                _say(
                    f"  Blender    {where} - it is optional: without it you still get the model "
                    "files with their colours, the sprite sheet, preview.png and viewer.html"
                )
            else:
                version = _blender_version(blender, found)
                shown = f"version {version}" if version else "version could not be read"
                _say(f"  Blender    found at {found} ({shown})")
    except Exception as exc:  # the check itself must never fail
        _say(f"  (part of the check could not be finished: {type(exc).__name__}: {one_line(exc, 200)})")
    return 0


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def _word_list(argv: object) -> list[str] | None:
    """``argv`` as a list of words, or None if it is not a list of text items."""
    if isinstance(argv, (str, bytes, bytearray)):
        return None
    try:
        words = list(argv)  # type: ignore[call-overload]
    except TypeError:
        return None
    return words if all(isinstance(word, str) for word in words) else None


def _dispatch(argv: Sequence[str] | None) -> int:
    """Parse the command line and run the chosen command."""
    words = list(sys.argv[1:]) if argv is None else _word_list(argv)
    if words is None:
        _complain("The arguments must be given as a list of words, such as ['build', '--sketch', 'dragon.png'].")
        return 2
    if words and words[0] == "serve":
        # ``serve`` belongs to the server module; ``python -m sketch2piece``
        # hands it over before this function is called.  Reaching this line
        # means the tool was started some other way, so point at the right one.
        _complain(
            "The 'serve' command (run as a service on the local network) is started with: "
            "python -m sketch2piece serve   - add --help to see its options."
        )
        return 2

    parser = _build_parser()
    try:
        args = parser.parse_args(words)
    except _ParserStop as stop:
        return 0 if stop.status == 0 else 2
    except _UsageProblem as problem:
        command = next((word for word in words if word in ("build", "prompt", "check")), None)
        helper = f"{PROG} {command}" if command else PROG
        _complain(f"{problem.prog}: {_sentence(problem.message)} To see the options, run: {helper} --help")
        return 2
    except SystemExit as stop:  # belt and braces: argparse must not end the program
        return 0 if stop.code in (0, None) else 2
    except Exception as exc:
        _complain(f"The command line could not be understood ({type(exc).__name__}: {one_line(exc, 200)}).")
        return 2

    if args.command == "build":
        return _cmd_build(args)
    if args.command == "prompt":
        return _cmd_prompt(args)
    if args.command == "check":
        return _cmd_check(args)
    parser.print_help(sys.stdout)
    _complain(f"No command was given. Choose one of: build, prompt, check (for example: {PROG} check).")
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    """The command line of sketch2piece: ``build``, ``prompt`` and ``check``.

    A fourth command, ``serve``, belongs to the server module:
    ``python -m sketch2piece serve`` hands it over before this function is
    called.  If ``serve`` arrives here anyway, one line says how to start it
    and 2 is returned.

    Inputs
        argv  the argument list without the program name, e.g.
              ``["build", "--sketch", "dragon.png", "--desc", "a dragon"]``.
              None means ``sys.argv[1:]``.

    Output - a return code; this function never raises and never ends the
    interpreter itself:
        0  the command did what was asked (``--help`` and ``check`` return 0)
        2  the command line or an input was unusable: no command, an unknown
           option, a missing ``--sketch``, an invalid value, a sketch that is
           not a readable picture, a bad recipe file, an unreadable
           ``--desc-file``, an unknown file format, an ``--item`` that cannot
           be understood, names a missing or unreadable picture, repeats an
           id or is one more than a piece can wear
        1  the inputs were fine but the work failed (nothing drawn, nothing
           buildable, model unreachable under ``--strict-model``, files not
           writable, Blender failed under ``--blender require``), or
           something unexpected happened

    Progress and the final summary (folder, files, recipe source, the items
    worn, size, warnings) go to standard output in plain language.  Problems
    go to standard error as one line, never as a Python traceback.

    Empty / None / malformed input: None reads the real command line; an
    empty list prints the help and returns 2; anything that is not a list of
    text items returns 2 with an explanation.
    """
    try:
        return _dispatch(argv)
    except KeyboardInterrupt:
        _complain("Stopped before the work was finished.")
        return 1
    except BaseException as exc:  # nothing may escape, by contract
        _complain(f"Unexpected problem: {type(exc).__name__}: {one_line(exc)}")
        return 1
