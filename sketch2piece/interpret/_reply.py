"""Reading a model's reply, however sloppy (private).

This is the part of the module that matters most.  A small model answers
imperfectly: wrapped in a ```json fence, preceded by <think> reasoning, with
its own words ("puffy", "behind"), region numbers that do not exist, a single
number where a list is expected, missing fields, or plain prose.  The reader
takes whatever is usable, field by field, on top of the baseline recipe, and
says in plain words what it dropped or repaired.  It never fails on a reply.

Two answers would wreck the player's drawing and are refused whoever gives
them: spinning a drawing that is not symmetric and solid (rule R9), and
taking the main body away or rebuilding it as a part (rule R6).  Regions of
items stacked on the piece are never the model's to place either.

Three steps:
    1. find the answer   - strip <think> blocks, then look for a JSON object
                           (code fences first, then anywhere in the text)
    2. parse it          - a small JSON reader of our own that also accepts a
                           trailing comma and Python's True / False / None
    3. take it over      - field by field, with the word lists of the contract
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any

from contracts.interpret import (
    BACK_SYNONYMS,
    BASE_SYNONYMS,
    BUILD_SYNONYMS,
    LAYER_SYNONYMS,
    STYLE_SYNONYMS,
    THICKNESS_SYNONYMS,
)
from contracts.recipe import BackMode, BaseShape, Build, Layer, Part, Recipe, Style, Thickness
from contracts.sketch import MAX_REGIONS

from ._regions import Drawing
from ._text import clean_text, join_some, show_value

__all__ = ["read_reply", "FIELD_ORDER"]

FIELD_ORDER = ("subject", "style", "thickness", "base", "back", "parts")
SUBJECT_CHARS = 80
NAME_CHARS = 40
DEFAULT_PART_NAME = "part"

MAX_WARNINGS = 200
"""A reply can hold thousands of broken items; after this many individual
warnings the rest are only counted."""

SEARCH_BUDGET = 100_000
"""How much work (in reading steps) may be spent on places that look like the
start of a JSON object but turn out not to be one.  Keeps the reader fast on
megabytes of adversarial brackets; a real reply needs a few hundred steps."""


# --------------------------------------------------------------------------
# Step 1a: <think> blocks
# --------------------------------------------------------------------------
# (the "*+" repeats never give characters back, so a "<" followed by a huge
# run of blanks cannot make the search slow)
_THINK_TAG = re.compile(r"<\s*+(/\s*+)?think\s*+>", re.IGNORECASE)


def _strip_think(text: str) -> tuple[str, int | None]:
    """Remove ``<think> ... </think>`` blocks (any letter case).

    * a closed block is removed with everything in it
    * an opening tag that is never closed is removed on its own; what follows
      it stays
    * a closing tag with no opening tag is removed on its own too.  Servers
      that swallow the opening tag leave exactly this behind, with the
      reasoning in front of it, so the position just after the last such tag
      is also returned: the answer is looked for there first.

    Returns ``(text_without_blocks, position_after_last_lone_closing_tag)``;
    the position is None when there was no lone closing tag.
    """
    pieces: list[str] = []
    length = 0  # length of the output so far
    last = 0  # everything before this index of ``text`` has been handled
    block_start: int | None = None
    open_tags: list[tuple[int, int]] = []  # opening tags not closed so far
    after_lone_close: int | None = None

    for tag in _THINK_TAG.finditer(text):
        closing = tag.group(1) is not None
        if not closing:
            if block_start is None:
                block_start = tag.start()
            open_tags.append(tag.span())
        elif block_start is not None:
            piece = text[last:block_start]
            pieces.append(piece)
            length += len(piece)
            last = tag.end()
            block_start = None
            open_tags.clear()
        else:
            piece = text[last : tag.start()]
            pieces.append(piece)
            length += len(piece)
            last = tag.end()
            after_lone_close = length

    for start, end in open_tags:  # never closed: drop just the tags
        pieces.append(text[last:start])
        last = end
    pieces.append(text[last:])
    return "".join(pieces), after_lone_close


# --------------------------------------------------------------------------
# Step 2: a small tolerant JSON reader
# --------------------------------------------------------------------------
# One token, after any blanks: punctuation, a "string", a number or a bare word.
_TOKEN = re.compile(
    r"\s*+(?:"
    r"(?P<p>[{}\[\],:])"
    r'|(?P<s>"[^"\\]*(?:\\.[^"\\]*)*")'
    r"|(?P<n>-?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|Infinity)|NaN)"
    r"|(?P<w>[A-Za-z_][A-Za-z0-9_]*)"
    r")",
    re.DOTALL,
)

_NO_VALUE = object()
_IN_LIST = object()

# JSON's own literals plus the Python spellings (tolerance R3)
_LITERALS: dict[str, Any] = {
    "true": True, "false": False, "null": None,
    "True": True, "False": False, "None": None,
}

_BLANKS = re.compile(r"\s*+")
_ESCAPE = re.compile(r"\\(u[0-9a-fA-F]{4}|.)", re.DOTALL)
_SIMPLE_ESCAPES = {"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_SURROGATE = re.compile(r"[\ud800-\udfff]")


def _unescape(match: re.Match[str]) -> str:
    code = match.group(1)
    if len(code) == 5:
        return chr(int(code[1:], 16))
    # \" \\ \/ give the character itself - and so does anything a model
    # escaped needlessly, like \'
    return _SIMPLE_ESCAPES.get(code, code)


def _string(token: str) -> str:
    body = token[1:-1]
    if "\\" not in body:
        return body
    body = _ESCAPE.sub(_unescape, body)
    if _SURROGATE.search(body):
        # join \ud83d\ude00-style pairs into the one character they stand for
        body = body.encode("utf-16", "surrogatepass").decode("utf-16", "surrogatepass")
    return body


def _number(token: str) -> Any:
    if token == "NaN":
        return float("nan")
    if token.endswith("Infinity") or len(token) > 400:
        return float("-inf") if token.startswith("-") else float("inf")
    if "." in token or "e" in token or "E" in token:
        return float(token)
    return int(token)


def _scalar(kind: str | None, token: str) -> Any:
    """Value of a string / number / word token, or _NO_VALUE."""
    if kind == "s":
        return _string(token)
    if kind == "n":
        return _number(token)
    if kind == "w":
        return _LITERALS.get(token, _NO_VALUE)
    return _NO_VALUE


def _no_token(text: str, pos: int, steps: int) -> tuple[None, int, int]:
    """The result of a read that found nothing readable at ``pos`` - with
    how far it had to look to find that out: past the blanks, and to the very
    end of the text when a string was opened there and never closed."""
    stop = _BLANKS.match(text, pos).end()
    if text.startswith('"', stop):
        stop = len(text)
    return None, stop, steps


def _parse_object(text: str, start: int) -> tuple[dict[str, Any] | None, int, int]:
    """Read the JSON object that starts with the ``{`` at ``text[start]``.

    Accepts standard JSON plus a trailing comma before ``}`` / ``]`` and
    Python-style True / False / None.  Works without recursion, so nesting
    depth is no problem, and stops at the first thing that is not JSON.

    Returns ``(object, end, steps)``: the dict and the index just after its
    closing ``}`` - or ``(None, how_far_it_looked, steps)``.
    """
    match = _TOKEN.match
    parents: list[tuple[Any, Any]] = []  # (container, key in it or _IN_LIST)
    current: Any = {}
    in_object = True
    fresh = True  # just after an opening bracket or a comma
    pos = start + 1
    steps = 0

    while True:
        steps += 1
        token = match(text, pos)
        if token is None:
            return _no_token(text, pos, steps)
        kind = token.lastgroup
        pos = token.end()
        char = text[pos - 1] if kind == "p" else ""

        closes = char == ("}" if in_object else "]")
        if not fresh:
            if char == ",":
                fresh = True
                continue
            if not closes:
                return None, pos, steps
        if closes:
            # fresh + closing = an empty container, or a trailing comma
            finished = current
            if not parents:
                return finished, pos, steps
            current, key = parents.pop()
            if key is _IN_LIST:
                current.append(finished)
                in_object = False
            else:
                current[key] = finished
                in_object = True
            fresh = False
            continue

        # a new member of the current container
        key = _IN_LIST
        if in_object:
            if kind != "s":
                return None, pos, steps
            key = _string(token.group("s"))
            steps += 2
            colon = match(text, pos)
            if colon is None:
                return _no_token(text, pos, steps)
            if colon.lastgroup != "p" or text[colon.end() - 1] != ":":
                return None, colon.end(), steps
            token = match(text, colon.end())
            if token is None:
                return _no_token(text, colon.end(), steps)
            kind = token.lastgroup
            pos = token.end()
            char = text[pos - 1] if kind == "p" else ""

        if char == "{" or char == "[":
            parents.append((current, key))
            current = {} if char == "{" else []
            in_object = char == "{"
            fresh = True
            continue
        value = _scalar(kind, token.group(kind)) if kind else _NO_VALUE
        if value is _NO_VALUE:
            return None, pos, steps
        if key is _IN_LIST:
            current.append(value)
        else:
            current[key] = value
        fresh = False


# --------------------------------------------------------------------------
# Step 1b: finding the answer
# --------------------------------------------------------------------------
_FENCE = re.compile(r"`{3,}")
_FENCE_TAG = re.compile(r"[A-Za-z0-9_+.\-]*\s*")
# a "{" that could start an object: followed by "}" or by a "key":
_OBJECT_START = re.compile(r'\{(?=\s*+(?:\}|"[^"\\]*(?:\\.[^"\\]*)*"\s*+:))', re.DOTALL)


def _fenced_object(content: str) -> dict[str, Any] | None:
    """The JSON object a code fence holds, if that is all it holds."""
    at = _FENCE_TAG.match(content).end()  # skip a language tag such as "json"
    if at >= len(content) or content[at] != "{":
        return None
    found, end, _ = _parse_object(content, at)
    if found is None or content[end:].strip():
        return None
    return found


def _find_answer(text: str) -> dict[str, Any] | None:
    """The first code fence whose content is a JSON object, or failing that
    the first balanced ``{ ... }`` anywhere in the text that is one."""
    marks = [mark.span() for mark in _FENCE.finditer(text)]
    for index in range(0, len(marks) - 1, 2):
        found = _fenced_object(text[marks[index][1] : marks[index + 1][0]])
        if found is not None:
            return found

    spent = 0
    for candidate in _OBJECT_START.finditer(text):
        if spent > SEARCH_BUDGET:
            break
        start = candidate.start()
        found, stop, steps = _parse_object(text, start)
        if found is not None:
            return found
        # a failed try costs its reading steps, plus a little for every
        # character it had to look at (long strings and runs of blanks)
        spent += steps + (stop - start) // 8
    return None


# --------------------------------------------------------------------------
# Step 3: taking the answer over, field by field
# --------------------------------------------------------------------------
class _Warnings:
    """Collects warnings, listing at most MAX_WARNINGS of them one by one."""

    def __init__(self) -> None:
        self.items: list[str] = []
        self.extra = 0

    def add(self, message: str) -> None:
        if len(self.items) < MAX_WARNINGS:
            self.items.append(message)
        else:
            self.extra += 1

    def result(self) -> list[str]:
        if self.extra:
            return self.items + [f"{self.extra} more problems in the model's reply are not listed."]
        return list(self.items)


def _word(value: Any, enum_cls: type[Enum], synonyms: dict[str, Any]) -> Any:
    """The enum member a word stands for, or None.  Ignores case and
    surrounding blanks; accepts the official values and the synonym table."""
    if not isinstance(value, str) or len(value) > 200:
        return None
    word = " ".join(value.split()).lower()
    for member in enum_cls:
        if member.value == word:
            return member
    return synonyms.get(word)


def _allowed(enum_cls: type[Enum]) -> str:
    return ", ".join(member.value for member in enum_cls)


def _by_lower_key(obj: dict[str, Any]) -> dict[str, Any]:
    """Keys matched ignoring case (and blanks around them); as in JSON
    itself, the last of several equal keys wins."""
    return {key.strip().lower(): value for key, value in obj.items()}


def _region_number(entry: Any) -> int | None:
    """An integer or a string of digits as an int; None for anything else.
    True / False are not numbers here."""
    if isinstance(entry, bool):
        return None
    if isinstance(entry, int):
        return entry
    if isinstance(entry, float):
        return int(entry) if entry.is_integer() and abs(entry) < 1e9 else None
    if isinstance(entry, str):
        digits = entry.strip()
        if digits.isdecimal():  # digits only: no sign, no point, not empty
            return int(digits) if len(digits) <= 9 else 10**9
    return None


def _read_part(item: Any, number: int, drawing: Drawing, claimed: set[int], warn: _Warnings) -> Part | None:
    """One item of the reply's ``parts`` as a Part, or None when it has to be
    dropped.  Every drop and every repair is said in ``warn``."""
    n_regions = len(drawing.regions)
    label = f"Reply field 'parts', item {number}"
    if not isinstance(item, dict):
        warn.add(f"{label} was dropped: it is {show_value(item)}, not an object with regions and build.")
        return None
    fields = _by_lower_key(item)

    # name (optional)
    raw_name = fields.get("name")
    name = DEFAULT_PART_NAME
    name_repaired = False
    if isinstance(raw_name, str):
        name = clean_text(raw_name, NAME_CHARS)[0] or DEFAULT_PART_NAME
        if name != DEFAULT_PART_NAME:
            label = f'{label} ("{name}")'
    elif raw_name is not None:
        name_repaired = True

    # build (required)
    if "build" not in fields:
        warn.add(f"{label} was dropped: it does not say how to build it ('build' is missing).")
        return None
    build = _word(fields["build"], Build, BUILD_SYNONYMS)
    if build is None:
        warn.add(
            f"{label} was dropped: its 'build' is {show_value(fields['build'])}, "
            f"which is not one of {_allowed(Build)}."
        )
        return None

    # regions (required)
    raw_regions = fields["regions"] if "regions" in fields else fields.get("region", _NO_VALUE)
    if raw_regions is _NO_VALUE:
        warn.add(f"{label} was dropped: it does not name any regions.")
        return None
    entries = raw_regions if isinstance(raw_regions, list) else [raw_regions]
    ids: list[int] = []
    not_numbers = 0
    unknown: list[int] = []
    of_items: list[int] = []
    body_refused = False
    taken: list[int] = []
    repeated: list[int] = []
    for entry in entries:
        rid = _region_number(entry)
        if rid is None:
            not_numbers += 1
        elif not 1 <= rid <= n_regions:
            unknown.append(rid)
        elif drawing.regions[rid - 1].layer != 0:
            # an item stacked on the piece: placed by the game, never by the model
            if rid not in of_items:
                of_items.append(rid)
        elif rid == drawing.main_body and build is not Build.PAINT:
            # the main body stays: it can be named as colour, nothing else
            body_refused = True
        elif rid in claimed:
            taken.append(rid)
        elif rid in ids:
            repeated.append(rid)
        else:
            ids.append(rid)
    if not_numbers == 1:
        warn.add(f"{label}: 1 entry of 'regions' is not a region number and was dropped.")
    elif not_numbers:
        warn.add(f"{label}: {not_numbers} entries of 'regions' are not region numbers and were dropped.")
    if unknown:
        shown = join_some("a very large number" if rid >= 10**9 or rid <= -(10**9) else rid for rid in unknown)
        warn.add(f"{label}: region ids that are not in the sketch were dropped ({shown}).")
    if of_items:
        warn.add(
            f"{label}: regions that belong to items the piece is wearing were dropped ({join_some(of_items)}); "
            "items are placed by the game, not by the model."
        )
    if body_refused:
        warn.add(
            f"{label}: region {drawing.main_body} is the main body of the drawing and has to stay as it is, "
            f"so it was taken out of this part (it may only be listed with build \"{Build.PAINT.value}\")."
        )
    if taken:
        warn.add(f"{label}: regions already used by an earlier part were dropped ({join_some(taken)}).")
    if repeated:
        warn.add(f"{label}: regions listed more than once were counted once ({join_some(repeated)}).")
    if not ids:
        warn.add(f"{label} was dropped: none of its regions could be used.")
        return None

    if name_repaired:
        warn.add(f"{label}: its 'name' is {show_value(raw_name)}, not text; it is called \"{DEFAULT_PART_NAME}\".")

    # thickness (optional)
    thickness = None
    raw_thickness = fields.get("thickness")
    if raw_thickness is not None:
        thickness = _word(raw_thickness, Thickness, THICKNESS_SYNONYMS)
        if thickness is None:
            warn.add(
                f"{label}: its 'thickness' is {show_value(raw_thickness)}, which is not one of "
                f"{_allowed(Thickness)}; the usual thickness for its build is used."
            )

    # layer (optional)
    layer = Layer.MIDDLE
    raw_layer = fields.get("layer")
    if raw_layer is not None:
        layer = _word(raw_layer, Layer, LAYER_SYNONYMS)
        if layer is None:
            layer = Layer.MIDDLE
            warn.add(
                f"{label}: its 'layer' is {show_value(raw_layer)}, which is not one of "
                f"{_allowed(Layer)}; \"{Layer.MIDDLE.value}\" is used."
            )

    claimed.update(ids)
    return Part(name=name, regions=tuple(ids), build=build, thickness=thickness, layer=layer)


def _read_parts(value: Any, drawing: Drawing, warn: _Warnings) -> tuple[Part, ...] | None:
    """The reply's parts, or None when ``value`` is not a list at all."""
    if isinstance(value, dict):
        items = [value]  # a lone object counts as a list of one
    elif isinstance(value, list):
        items = value
    else:
        return None
    parts: list[Part] = []
    claimed: set[int] = set()
    for number, item in enumerate(items, 1):
        if len(parts) >= MAX_REGIONS:
            warn.add(
                f"Reply field 'parts': only the first {MAX_REGIONS} usable parts were kept; "
                f"{len(items) - number + 1} more were dropped."
            )
            break
        part = _read_part(item, number, drawing, claimed, warn)
        if part is not None:
            parts.append(part)
    return tuple(parts)


def _take_over(answer: dict[str, Any], baseline: Recipe, drawing: Drawing, warn: _Warnings) -> tuple[Recipe, tuple[str, ...]]:
    given: dict[str, Any] = {}
    others: list[str] = []
    for key, value in answer.items():
        lowered = key.strip().lower()
        if lowered in FIELD_ORDER:
            given[lowered] = value
        else:
            others.append(key)

    values: dict[str, Any] = {
        "subject": baseline.subject,
        "style": baseline.style,
        "thickness": baseline.thickness,
        "base": baseline.base,
        "back": baseline.back,
        "parts": baseline.parts,
    }
    used: list[str] = []

    if "subject" in given:
        raw = given["subject"]
        if isinstance(raw, str):
            values["subject"] = clean_text(raw, SUBJECT_CHARS)[0]
            used.append("subject")
        else:
            warn.add(f"Reply field 'subject' is {show_value(raw)}, not text; the description is used instead.")

    words: tuple[tuple[str, type[Enum], dict[str, Any]], ...] = (
        ("style", Style, STYLE_SYNONYMS),
        ("thickness", Thickness, THICKNESS_SYNONYMS),
        ("base", BaseShape, BASE_SYNONYMS),
        ("back", BackMode, BACK_SYNONYMS),
    )
    for field, enum_cls, synonyms in words:
        if field not in given:
            continue
        raw = given[field]
        if field == "base" and (raw is None or isinstance(raw, bool)):
            member: Any = BaseShape.DISC if raw is True else BaseShape.NONE
        else:
            member = _word(raw, enum_cls, synonyms)
        if member is None:
            warn.add(
                f"Reply field '{field}' is {show_value(raw)}, which is not one of {_allowed(enum_cls)}; "
                f"\"{values[field].value}\" is kept."
            )
        elif member is Style.PAWN and not drawing.can_spin:
            # rule R9: spinning would lose the shape the player drew
            warn.add(
                f"Reply field 'style' is {show_value(raw)}, but the drawing is not symmetric enough to be spun "
                "(a spun piece needs a drawing whose left and right sides match and that is solid from side "
                f"to side, or the shape that was drawn is lost); \"{values[field].value}\" is kept."
            )
        else:
            values[field] = member
            used.append(field)

    if "parts" in given:
        parts = _read_parts(given["parts"], drawing, warn)
        if parts is None:
            warn.add(
                f"Reply field 'parts' is {show_value(given['parts'])}, not a list of parts; "
                "it was ignored."
            )
        else:
            values["parts"] = parts
            used.append("parts")

    # one warning for all other keys - and a word when the answer held
    # nothing of a recipe at all, so the user knows the model did not help
    if others:
        shown = join_some(show_value(key, 30) for key in others)
        message = f"Ignored reply fields that are not part of a recipe: {shown}."
        if not given:
            message += " The answer has none of the recipe fields, so the built-in rules were used."
        warn.add(message)
    elif not given:
        warn.add("The model's answer is an empty JSON object; the built-in rules were used.")

    recipe = Recipe(
        subject=values["subject"],
        style=values["style"],
        thickness=values["thickness"],
        base=values["base"],
        back=values["back"],
        parts=values["parts"],
    )
    return recipe, tuple(field for field in FIELD_ORDER if field in used)


def read_reply(text: str, baseline: Recipe, drawing: Drawing) -> tuple[Recipe, tuple[str, ...], list[str]]:
    """Turn a reply (already cut to the maximum length) into a recipe.

    Inputs
        text      the model's reply; any str at all
        baseline  the recipe to start from
        drawing   the sketch in words: which region ids exist (1..n), which
                  one is the main body, which belong to items, and whether
                  the drawing can be spun

    Output ``(recipe, used_fields, warnings)``.  Never raises: a reply that
    cannot be read at all gives the baseline, no used fields and a warning.
    """
    warn = _Warnings()
    try:
        # NUL characters are never part of an answer (they show up when a
        # reply file was saved in a two-byte encoding), so they go first
        cleaned, after_think = _strip_think(text.replace("\x00", ""))
        answer = None
        if after_think is not None:
            answer = _find_answer(cleaned[after_think:])
        if answer is None:
            answer = _find_answer(cleaned)
        if answer is None:
            if text.strip():
                warn.add("The model's reply contains no JSON answer that can be read; the built-in rules were used.")
            else:
                warn.add("The model's reply is empty; the built-in rules were used.")
            return baseline, (), warn.result()
        recipe, used = _take_over(answer, baseline, drawing, warn)
        return recipe, used, warn.result()
    except Exception as problem:  # the last line of defence for rule R1
        return (
            baseline,
            (),
            [
                "The model's reply could not be read "
                f"(unexpected problem: {type(problem).__name__}); the built-in rules were used."
            ],
        )
