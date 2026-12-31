"""Property-based tests for the ``interpret`` module (Hypothesis, black box).

The central property of every public function: for ANY input it either returns
a result that satisfies the contract's guarantees, or raises one of the
documented typed errors - never anything else, and it never hangs.

    build_prompt      any description, any region map       -> P1, P2, P4, P5
    baseline_recipe   any description                        -> B6, B7, B8,
                      and B1-B5 against an independent re-statement of the rules
    parse_response    any text, any JSON value, damaged and
                      wrapped replies, megabyte-sized noise  -> R1-R8
    interpret         any backend behaviour, any server answer, any file

Revision 2 adds: "inside region <id>" in the prompt for any drawing (P2), no
OUTLINE region in any part made from colour hints (B7), the ``think`` switch
on the wire for any settings (I3), and the new limits of the data types.

Revision 3 adds: the spin guard for any drawing (B9, R9), the main body and
stacked items for any reply (R6, B7) - every fourth made-up drawing now has
items stacked on it -, the short question for any description and drawing
(P6), and the question on the wire for any settings (I10).

All runs are derandomised (same examples every time) and keep no database.
"""

from __future__ import annotations

import io
import json
import re
import string
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from PIL import Image
from pydantic import ValidationError

from contracts.interpret import (
    BACK_SYNONYMS,
    BASE_SYNONYMS,
    BASIC_PROMPT_CHARS,
    BUILD_SYNONYMS,
    DISC_BASE_PHRASES,
    LAYER_SYNONYMS,
    MAX_DESCRIPTION_CHARS,
    MAX_PROMPT_CHARS,
    MAX_RESPONSE_CHARS,
    MODEL_UNAVAILABLE_PREFIX,
    NO_BASE_PHRASES,
    PAWN_WORDS,
    ROUND_WORDS,
    SQUARE_BASE_PHRASES,
    STYLE_SYNONYMS,
    THICKNESS_SYNONYMS,
    THIN_WORDS,
    TOKEN_WORDS,
    InterpretInputError,
    InterpretResult,
    ModelConfig,
    ModelUnavailableError,
    PromptBundle,
    Questions,
    RecipeSource,
)
from contracts.recipe import BackMode, BaseShape, Build, Layer, Part, Recipe, Style, Thickness, Tuning
from contracts.sketch import MAX_REGIONS, RegionKind, SketchAnalysis
from sketch2piece.interpret import baseline_recipe, build_prompt, interpret, parse_response

COMMON = dict(deadline=None, database=None, derandomize=True, suppress_health_check=list(HealthCheck))
MANY = settings(max_examples=150, **COMMON)
SOME = settings(max_examples=60, **COMMON)
FEW = settings(max_examples=25, **COMMON)

FIELDS = ("subject", "style", "thickness", "base", "back", "parts")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# --------------------------------------------------------------------------
# Strategies
# --------------------------------------------------------------------------
analysis_params = st.tuples(st.integers(0, 5000), st.integers(1, MAX_REGIONS))
"""(seed, most regions) for ``kit.random_analysis``."""

descriptions = st.one_of(
    st.text(max_size=200),
    st.text(min_size=1, max_size=30).map(lambda s: s * 100),  # up to 3000 characters
    st.sampled_from(["", " ", "a pawn", "red wings, no base", "thin token on a square stand"]),
)

junk = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.floats(allow_nan=True),
    st.binary(max_size=8),
    st.lists(st.integers(), max_size=3),
    st.dictionaries(st.text(max_size=4), st.integers(), max_size=2),
    st.tuples(st.integers()),
)
"""Things that are neither text nor a region map nor a model."""

json_scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-(10**6), 10**6),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(max_size=12),
)
json_values = st.recursive(
    json_scalars,
    lambda children: st.lists(children, max_size=4) | st.dictionaries(st.text(max_size=8), children, max_size=4),
    max_leaves=20,
)

WORD_TABLES = {
    "style": (STYLE_SYNONYMS, Style),
    "thickness": (THICKNESS_SYNONYMS, Thickness),
    "base": (BASE_SYNONYMS, BaseShape),
    "back": (BACK_SYNONYMS, BackMode),
    "build": (BUILD_SYNONYMS, Build),
    "layer": (LAYER_SYNONYMS, Layer),
}


def known_words(field: str) -> dict:
    """Every accepted word of a field -> the enum member it stands for."""
    table, enum = WORD_TABLES[field]
    words = {member.value: member for member in enum}
    words.update(table)
    return words


ALL_WORDS = sorted({word for field in WORD_TABLES for word in known_words(field)})


@st.composite
def dressed(draw, word: str) -> str:
    """The word in random letter case with blanks around it."""
    letters = "".join(ch.upper() if draw(st.booleans()) else ch for ch in word)
    if letters in ("None", "True", "False"):
        letters = letters.lower()  # keep clear of the Python literals that R3 repairs
    return draw(st.sampled_from(["", " ", "\t", "  "])) + letters + draw(st.sampled_from(["", " ", "\t ", "   "]))


@st.composite
def word_for(draw, field: str):
    """(text as the model writes it, the member it must be read as)."""
    words = known_words(field)
    word = draw(st.sampled_from(sorted(words)))
    return draw(dressed(word)), words[word]


plain_names = st.lists(
    st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=7), min_size=1, max_size=4
).map(" ".join)
"""Lower-case words with single blanks: cleaning leaves them untouched."""


@st.composite
def clean_replies(draw, region_ids: list[int]):
    """A well-formed reply: (the JSON document, field -> expected recipe value)."""
    document: dict = {}
    expected: dict = {}

    def key(name: str) -> str:
        return draw(st.sampled_from([name, name.upper(), name.capitalize()]))

    if draw(st.booleans()):
        subject = draw(plain_names)
        document[key("subject")] = subject
        expected["subject"] = subject
    for field in ("style", "thickness", "back"):
        if draw(st.booleans()):
            text, member = draw(word_for(field))
            document[key(field)] = text
            expected[field] = member
    if draw(st.booleans()):
        if draw(st.integers(0, 3)) == 0:
            literal = draw(st.sampled_from([True, False, None]))
            document[key("base")] = literal
            expected["base"] = BaseShape.DISC if literal is True else BaseShape.NONE
        else:
            text, member = draw(word_for("base"))
            document[key("base")] = text
            expected["base"] = member
    if draw(st.booleans()):
        pool = draw(st.lists(st.sampled_from(region_ids), unique=True, max_size=min(len(region_ids), 8)))
        items, parts = [], []
        while pool:
            take = draw(st.integers(1, len(pool)))
            group, pool = sorted(pool[:take]), pool[take:]
            build_text, build = draw(word_for("build"))
            fields = {"regions": tuple(group), "build": build}
            as_text = draw(st.booleans())
            shown = [str(r) if as_text and draw(st.booleans()) else r for r in group]
            if len(group) == 1 and draw(st.booleans()):
                shown = shown[0]
            item = {draw(st.sampled_from(["regions", "region"])): shown, "build": build_text}
            if draw(st.booleans()):
                name = draw(plain_names)
                item["name"] = name
                fields["name"] = name
            if draw(st.booleans()):
                text, member = draw(word_for("thickness"))
                item["thickness"] = text
                fields["thickness"] = member
            if draw(st.booleans()):
                text, member = draw(word_for("layer"))
                item["layer"] = text
                fields["layer"] = member
            items.append(item)
            parts.append(Part(**fields))
        document[key("parts")] = items
        expected["parts"] = tuple(parts)
    return document, expected


def dump(value, python: bool = False, trailing: bool = False) -> str:
    """json.dumps with two optional sloppinesses the contract tolerates (R3):
    Python-style True/False/None and a trailing comma in every list/object."""
    if value is True:
        return "True" if python else "true"
    if value is False:
        return "False" if python else "false"
    if value is None:
        return "None" if python else "null"
    if isinstance(value, (list, tuple)):
        inner = ", ".join(dump(v, python, trailing) for v in value)
        return "[" + inner + ("," if trailing and value else "") + "]"
    if isinstance(value, dict):
        inner = ", ".join(f"{json.dumps(k)}: {dump(v, python, trailing)}" for k, v in value.items())
        return "{" + inner + (", " if trailing and value else "") + "}"
    return json.dumps(value)


prose = st.sampled_from(
    ["", "Sure!", "Here is the recipe:", "Hope this helps.", "The dragon is a figure, I think.\n", "Answer:\n\n", "OK"]
)


@st.composite
def wrapped(draw, body: str) -> str:
    """The reply the way chatty models send it: think block, prose, code fence."""
    text = body
    style = draw(st.sampled_from(["bare", "fence_json", "fence_plain"]))
    if style == "fence_json":
        text = f"```json\n{text}\n```"
    elif style == "fence_plain":
        text = f"```\n{text}\n```"
    text = f"{draw(prose)}\n{text}\n{draw(prose)}"
    if draw(st.booleans()):
        tag = draw(st.sampled_from(["think", "THINK", "Think"]))
        decoy = draw(st.sampled_from(["", "Let me see.", '{"style": "token", "base": "square", "parts": []}', "```json\n{}\n```"]))
        text = f"<{tag}>{decoy}</{tag}>\n{text}"
    return text


def check_bundle(bundle, analysis: SketchAnalysis, include_image: bool) -> None:
    assert isinstance(bundle, PromptBundle)
    assert bundle.system and bundle.user
    assert len(bundle.system) + len(bundle.user) <= MAX_PROMPT_CHARS, "P1"
    assert isinstance(bundle.json_schema, dict) and bundle.json_schema["type"] == "object"
    json.dumps(bundle.json_schema)
    assert set(bundle.json_schema["properties"]) == set(FIELDS)
    if include_image:
        assert isinstance(bundle.image_png, bytes) and bundle.image_png[:8] == PNG_SIGNATURE, "P4"
        image = Image.open(io.BytesIO(bundle.image_png))
        image.load()
        assert max(image.size) <= 512, "P4"
    else:
        assert bundle.image_png is None, "P4"


# ==========================================================================
# build_prompt
# ==========================================================================
@SOME
@given(description=descriptions, params=analysis_params, include_image=st.booleans())
def test_build_prompt_always_gives_a_valid_bundle(kit, description, params, include_image):
    analysis = kit.random_analysis(*params)
    bundle = build_prompt(description, analysis, include_image)
    check_bundle(bundle, analysis, include_image)
    for region in analysis.regions:  # P2: one line per region
        lines = re.findall(rf"^{region.id}: .*$", bundle.user, flags=re.MULTILINE)
        assert len(lines) >= 1, f"no line for region {region.id}"
    assert bundle == build_prompt(description, analysis, include_image), "P5"
    if "skip" not in description.casefold():  # P3 (revision 3.1): leaving something out is not on offer
        assert "skip" not in bundle.system.lower() and "skip" not in bundle.user.lower(), "P3: the question mentions skip"


word_characters = st.characters(categories=("Lu", "Ll", "Lo", "Nd", "Po", "Pd", "Sm", "Sc"))
tidy_descriptions = st.lists(st.text(alphabet=word_characters, min_size=1, max_size=12), min_size=1, max_size=30).map(" ".join)
"""Words separated by single blanks: nothing for the cleaning to change."""


@SOME
@given(description=tidy_descriptions, params=analysis_params)
def test_P2_a_tidy_description_is_in_the_user_text_word_for_word(kit, description, params):
    assume(len(description) <= MAX_DESCRIPTION_CHARS)
    assume(not re.match(r"^\d+: ", description))  # would read like a region line
    analysis = kit.random_analysis(*params)
    bundle = build_prompt(description, analysis)
    assert description in bundle.user
    for region in analysis.regions:
        lines = re.findall(rf"^{region.id}: .*$", bundle.user, flags=re.MULTILINE)
        assert len(lines) == 1, f"region {region.id} has {len(lines)} lines"


@MANY
@given(
    seed=st.integers(0, 100_000),
    nested=st.booleans(),
    most=st.integers(1, MAX_REGIONS),
    description=st.sampled_from(["", "a happy dragon", "the eye is inside region 2", "red wings, black outline"]) | tidy_descriptions,
    include_image=st.booleans(),
)
def test_P2_inside_region_is_said_exactly_when_inside_is_set(kit, seed, nested, most, description, include_image):
    assume(len(description) <= MAX_DESCRIPTION_CHARS)
    assume(not re.match(r"^\d+: ", description))  # would read like a region line
    analysis = kit.random_nested_analysis(seed) if nested else kit.random_analysis(seed, most)
    user = build_prompt(description, analysis, include_image).user
    kit.check_inside_wording(user, analysis)
    for region in analysis.regions:  # said in another way: the enclosed_by number alone earns no "inside"
        if region.enclosed_by is not None and region.inside is None:
            (line,) = re.findall(rf"^{region.id}: (.*)$", user, flags=re.MULTILINE)
            assert kit.inside_claims(line) == []


@SOME
@given(words=st.lists(st.text(alphabet="abcdefghijklmnop", min_size=3, max_size=10), min_size=1, max_size=20), data=st.data())
def test_P2_words_survive_any_mess_of_blanks_and_control_characters(kit, words, data):
    glue = st.text(alphabet=" \t\n\r\x00\x0b\x1f", min_size=1, max_size=3)
    description = data.draw(glue) + "".join(word + data.draw(glue) for word in words)
    assume(len(description) <= MAX_DESCRIPTION_CHARS)
    user = build_prompt(description, kit.dragon()).user
    position = 0
    for word in words:  # every word is there, in order
        position = user.find(word, position)
        assert position >= 0, f"{word!r} is missing or out of order"
        position += len(word)
    assert re.search(r" +".join(re.escape(word) for word in words), user), "words are no longer side by side"


@SOME
@given(
    description=descriptions | junk,
    use_real_analysis=st.booleans(),
    other=junk | st.text(max_size=5),
    include_image=st.booleans() | junk | st.text(max_size=3),
    params=analysis_params,
)
def test_build_prompt_gives_a_bundle_or_an_input_error(kit, description, use_real_analysis, other, include_image, params):
    analysis = kit.random_analysis(*params) if use_real_analysis else other
    all_valid = isinstance(description, str) and use_real_analysis and isinstance(include_image, bool)
    if all_valid:
        check_bundle(build_prompt(description, analysis, include_image), analysis, include_image)
    else:
        with pytest.raises(InterpretInputError):
            build_prompt(description, analysis, include_image)


# ---- revision 3: the short question (P6) --------------------------------------------
def check_short_bundle(bundle, description: str, analysis: SketchAnalysis, include_image: bool) -> None:
    assert isinstance(bundle, PromptBundle)
    assert bundle.system and bundle.user
    schema = bundle.json_schema
    assert isinstance(schema, dict) and schema["type"] == "object"
    json.dumps(schema)
    assert set(schema["properties"]) == {"style", "thickness", "base"}, "P6"
    assert sorted(schema["required"]) == ["base", "style", "thickness"], "P6"
    # cleaning never makes a description longer, so this bound is at least as
    # generous as the contract's "plus the length of the cleaned description"
    assert len(bundle.system) + len(bundle.user) <= BASIC_PROMPT_CHARS + min(len(description), MAX_DESCRIPTION_CHARS), "P6"
    assert len(bundle.system) + len(bundle.user) <= MAX_PROMPT_CHARS, "P1"
    if include_image:
        assert isinstance(bundle.image_png, bytes) and bundle.image_png[:8] == PNG_SIGNATURE, "P4"
        image = Image.open(io.BytesIO(bundle.image_png))
        image.load()
        assert max(image.size) <= 512, "P4"
    else:
        assert bundle.image_png is None, "P4"


@SOME
@given(description=descriptions, params=analysis_params, include_image=st.booleans(), as_word=st.booleans())
def test_P6_the_short_question_is_always_a_valid_short_bundle(kit, description, params, include_image, as_word):
    analysis = kit.random_analysis(*params)
    questions = "basic" if as_word else Questions.BASIC
    bundle = build_prompt(description, analysis, include_image, questions)
    check_short_bundle(bundle, description, analysis, include_image)
    assert bundle == build_prompt(description, analysis, include_image, Questions.BASIC), "P5"


@SOME
@given(description=tidy_descriptions, seed=st.integers(0, 100_000), nested=st.booleans(), most=st.integers(1, MAX_REGIONS))
def test_P6_a_tidy_description_is_in_the_short_question_and_no_region_line_is(kit, description, seed, nested, most):
    assume(len(description) <= MAX_DESCRIPTION_CHARS)
    assume(not re.search(r"\d\s*:", description))  # could itself read like the start of a region line
    analysis = kit.random_nested_analysis(seed) if nested else kit.random_analysis(seed, most)
    bundle = build_prompt(description, analysis, False, Questions.BASIC)
    assert description in bundle.user
    assert len(bundle.system) + len(bundle.user) <= BASIC_PROMPT_CHARS + len(description)
    for region in analysis.regions:
        assert not re.findall(rf"^{region.id}:", bundle.user, flags=re.MULTILINE), f"a line for region {region.id}"


@SOME
@given(
    questions=junk | st.text(max_size=8) | st.sampled_from(["FULLY", "short", "basic ", "full\n", "none", "both"]),
    description=descriptions,
    include_image=st.booleans(),
)
def test_questions_that_are_neither_full_nor_basic_are_an_input_error(kit, questions, description, include_image):
    # upper-case spellings and blanks around the word are left out: the contract
    # names "the enum member or its text value" and does not say how strict that is
    assume(not (isinstance(questions, str) and questions.strip().lower() in ("full", "basic")))
    with pytest.raises(InterpretInputError):
        build_prompt(description, kit.dragon(), include_image, questions)


# ==========================================================================
# baseline_recipe
# ==========================================================================
@MANY
@given(description=descriptions, params=analysis_params)
def test_baseline_always_gives_a_valid_recipe(kit, description, params):
    analysis = kit.random_analysis(*params)
    recipe = baseline_recipe(description, analysis)
    kit.check_baseline(recipe, analysis)  # B7, B8
    assert recipe == baseline_recipe(description, analysis), "B8"
    assert (recipe.style, recipe.base, recipe.back) in {
        (style, base, back)
        for style, back in ((Style.PAWN, BackMode.MIRROR), (Style.TOKEN, BackMode.MIRROR), (Style.FIGURE, BackMode.PLAIN))
        for base in BaseShape
    }, "B1-B3: style and back always come as one of the three documented pairs"


_COLOUR_WORDS = ["red", "green", "blue", "yellow", "black", "white", "orange", "purple", "pink", "brown", "grey", "gray", "dark", "light"]
_THINGS = ["wings", "wing", "tail", "hat", "eyes", "feet", "outline", "lines", "body", "cape", "horns", "parts", "stripes"]
colour_hints = st.lists(
    st.tuples(st.sampled_from(_COLOUR_WORDS), st.sampled_from(_THINGS)).map(" ".join), min_size=1, max_size=6
).flatmap(lambda hints: st.sampled_from([", ", " and ", " "]).map(lambda glue: "a dragon with " + glue.join(hints)))


@MANY
@given(description=colour_hints, seed=st.integers(0, 100_000), nested=st.booleans(), most=st.integers(1, MAX_REGIONS))
def test_B7_no_part_ever_claims_an_outline_region(kit, description, seed, nested, most):
    analysis = kit.random_nested_analysis(seed) if nested else kit.random_analysis(seed, most)
    recipe = baseline_recipe(description, analysis)
    kit.check_baseline(recipe, analysis)
    outlines = {r.id for r in analysis.regions if r.kind is RegionKind.OUTLINE}
    claimed = {rid for part in recipe.parts for rid in part.regions}
    assert not outlines & claimed, f"OUTLINE regions {sorted(outlines & claimed)} were made into parts"
    assert recipe.tuning == Tuning(), "B8"


@SOME
@given(description=tidy_descriptions, params=analysis_params)
def test_B6_subject_is_the_start_of_a_tidy_description(kit, description, params):
    assume(len(description) <= MAX_DESCRIPTION_CHARS)
    recipe = baseline_recipe(description, kit.random_analysis(*params))
    assert recipe.subject.rstrip() == description[:80].rstrip()


def _appears(words, text: str) -> bool:
    pattern = r"(?<![A-Za-z0-9_])(?:%s)s?(?![A-Za-z0-9_])" % "|".join(re.escape(w) for w in words)
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def _phrase_appears(phrases, text: str) -> bool:
    for phrase in phrases:
        pattern = r"(?<![A-Za-z0-9_])" + r"\s+".join(re.escape(w) for w in phrase.split()) + r"(?![A-Za-z0-9_])"
        if re.search(pattern, text, flags=re.IGNORECASE):
            return True
    return False


def rules_restated(text: str, can_spin: bool = True):
    """B1-B5 and B9, written down a second time, independently of the module."""
    if can_spin and _appears(PAWN_WORDS, text):
        style, thickness, base, back = Style.PAWN, Thickness.ROUND, BaseShape.NONE, BackMode.MIRROR
    elif _appears(TOKEN_WORDS, text):
        style, thickness, base, back = Style.TOKEN, Thickness.FLAT, BaseShape.NONE, BackMode.MIRROR
    else:
        style, thickness, base, back = Style.FIGURE, Thickness.NORMAL, BaseShape.DISC, BackMode.PLAIN
    if _appears(ROUND_WORDS, text):
        thickness = Thickness.ROUND
    elif _appears(THIN_WORDS, text):
        thickness = Thickness.THIN
    if _phrase_appears(NO_BASE_PHRASES, text):
        base = BaseShape.NONE
    elif _phrase_appears(SQUARE_BASE_PHRASES, text):
        base = BaseShape.SQUARE
    elif _phrase_appears(DISC_BASE_PHRASES, text):
        base = BaseShape.DISC
    return style, thickness, base, back


_SAFE = ["a", "the", "big", "happy", "dragon", "knight", "wizard", "cat", "with", "and", "for", "my", "hero", "sword", "hat"]
_TRIGGERS = list(PAWN_WORDS + TOKEN_WORDS + ROUND_WORDS + THIN_WORDS)
_PHRASES = list(NO_BASE_PHRASES + SQUARE_BASE_PHRASES + DISC_BASE_PHRASES)

keyword_tokens = st.one_of(
    st.sampled_from(_SAFE),
    st.sampled_from(_SAFE),
    st.builds(
        lambda word, plural, case: getattr(word + ("s" if plural else ""), case)(),
        st.sampled_from(_TRIGGERS),
        st.booleans(),
        st.sampled_from(["lower", "upper", "capitalize"]),
    ),
    st.builds(lambda phrase, case: getattr(phrase, case)(), st.sampled_from(_PHRASES), st.sampled_from(["lower", "upper", "title"])),
)


@MANY
@given(tokens=st.lists(keyword_tokens, max_size=10))
def test_B1_to_B5_agree_with_the_rules_restated(kit, tokens):
    description = " ".join(tokens)
    recipe = baseline_recipe(description, kit.dragon())  # a drawing that can be spun
    assert (recipe.style, recipe.thickness, recipe.base, recipe.back) == rules_restated(description), description


shapes = st.tuples(st.integers(1, 24), st.integers(0, 12), st.integers(0, 12))
"""(full rows, short rows, split rows) for ``kit.block`` - drawings all around
the two limits of rule B9."""


@MANY
@given(tokens=st.lists(keyword_tokens, max_size=10), shape=shapes)
def test_B1_to_B5_and_B9_agree_with_the_rules_restated_for_any_drawing(kit, tokens, shape):
    description = " ".join(tokens)
    analysis = kit.block(*shape)
    can_spin = kit.spinnable(analysis)
    recipe = baseline_recipe(description, analysis)
    assert (recipe.style, recipe.thickness, recipe.base, recipe.back) == rules_restated(description, can_spin), (
        f"{description!r} on a drawing with symmetry {analysis.symmetry:.3f} and row solidity {analysis.row_solidity:.3f}"
    )
    kit.check_baseline(recipe, analysis)


@MANY
@given(tokens=st.lists(keyword_tokens, max_size=8), params=analysis_params, nested=st.booleans())
def test_B9_holds_for_any_made_up_drawing(kit, tokens, params, nested):
    description = " ".join(tokens)
    analysis = kit.random_nested_analysis(params[0]) if nested else kit.random_analysis(*params)
    recipe = baseline_recipe(description, analysis)
    wanted = rules_restated(description, kit.spinnable(analysis))
    assert (recipe.style, recipe.thickness, recipe.base, recipe.back) == wanted, description
    kit.check_baseline(recipe, analysis)


@MANY
@given(shape=shapes, word=st.sampled_from(sorted(w for w, m in {**STYLE_SYNONYMS, **{s.value: s for s in Style}}.items() if m is Style.PAWN)).flatmap(dressed), description=st.sampled_from(["a happy dragon", "", "a cardboard tower", "slim rook"]))
def test_R9_a_reply_spins_a_drawing_exactly_when_it_can_be_spun(kit, shape, word, description):
    analysis = kit.block(*shape)
    result = parse_checked(kit, json.dumps({"style": word, "base": "square"}), description, analysis)
    baseline = baseline_recipe(description, analysis)
    if kit.spinnable(analysis):
        assert result.recipe.style is Style.PAWN and result.used_fields == ("style", "base")
    else:
        assert result.recipe.style is baseline.style is not Style.PAWN
        assert result.used_fields == ("base",)
        assert result.warnings
    assert result.recipe.base is BaseShape.SQUARE


@SOME
@given(description=descriptions | junk, use_real_analysis=st.booleans(), other=junk | st.text(max_size=5), params=analysis_params)
def test_baseline_gives_a_recipe_or_an_input_error(kit, description, use_real_analysis, other, params):
    analysis = kit.random_analysis(*params) if use_real_analysis else other
    if isinstance(description, str) and use_real_analysis:
        kit.check_baseline(baseline_recipe(description, analysis), analysis)
    else:
        with pytest.raises(InterpretInputError):
            baseline_recipe(description, analysis)


# ==========================================================================
# parse_response
# ==========================================================================
def parse_checked(kit, text: str, description: str, analysis: SketchAnalysis) -> InterpretResult:
    result = parse_response(text, description, analysis)
    kit.check_result(result, text[:MAX_RESPONSE_CHARS], baseline_recipe(description, analysis), analysis)
    return result


@MANY
@given(text=st.text(max_size=400), description=descriptions, params=analysis_params)
def test_R1_any_text_gives_a_valid_result(kit, text, description, params):
    parse_checked(kit, text, description, kit.random_analysis(*params))


reply_alphabet = st.sampled_from(list('{}[]",:` \n') + ["style", "parts", "regions", "build", "pawn", "slab", "<think>", "</think>", "```", "```json", "true", "None", "1", "2", "\\"])


@MANY
@given(pieces=st.lists(reply_alphabet, max_size=60), params=analysis_params)
def test_R1_any_soup_of_json_punctuation_gives_a_valid_result(kit, pieces, params):
    parse_checked(kit, "".join(pieces), "a happy dragon", kit.random_analysis(*params))


@MANY
@given(value=json_values, description=descriptions, params=analysis_params, indent=st.sampled_from([None, 0, 2]))
def test_R1_any_json_value_gives_a_valid_result(kit, value, description, params, indent):
    text = json.dumps(value, indent=indent)
    parse_checked(kit, text, description, kit.random_analysis(*params))


region_values = st.one_of(
    st.integers(-3, 40),
    st.text(alphabet="0123456789", max_size=3),
    st.lists(st.integers(-3, 40) | st.text(alphabet="0123456789 -", max_size=3) | json_scalars, max_size=8),
    json_values,
)
loose_words = st.one_of(st.sampled_from(ALL_WORDS), st.sampled_from(ALL_WORDS).flatmap(dressed), st.text(max_size=8), json_values)
loose_parts = st.one_of(
    json_values,
    st.lists(
        st.one_of(
            json_scalars,
            st.fixed_dictionaries(
                {},
                optional={
                    "regions": region_values,
                    "region": region_values,
                    "build": loose_words,
                    "name": st.text(max_size=60) | json_scalars,
                    "thickness": loose_words,
                    "layer": loose_words,
                    "REGIONS": region_values,
                    "extra": json_values,
                },
            ),
        ),
        max_size=6,
    ),
)
loose_replies = st.fixed_dictionaries(
    {},
    optional={
        "subject": st.text(max_size=120) | json_values,
        "style": loose_words,
        "thickness": loose_words,
        "base": loose_words | st.booleans() | st.none(),
        "back": loose_words,
        "parts": loose_parts,
        "STYLE": loose_words,
        "Parts": loose_parts,
        "tuning": json_values,
        "mood": json_values,
    },
)


@MANY
@given(document=loose_replies, description=descriptions, params=analysis_params)
def test_R4_R6_any_reply_shaped_object_gives_a_valid_result(kit, document, description, params):
    analysis = kit.random_analysis(*params)
    result = parse_checked(kit, json.dumps(document), description, analysis)
    # R5 / R4 for the fields whose value is certainly a known word
    lower_keys = [key.lower() for key in document]
    for field in ("style", "thickness", "base", "back"):
        if lower_keys.count(field) != 1 or field not in document:
            continue  # the same key twice in different letter case: either may win
        if field == "base" and kit.may_ask_for_a_stand(description):
            continue  # a stand named by the player comes first in ``interpret`` (I12, tested below); for a bare parse_response the contract does not say
        value = document[field]
        words = known_words(field)
        if isinstance(value, str) and value.isascii() and value.strip(" \t").lower() in words:
            if field == "style" and words[value.strip(" \t").lower()] is Style.PAWN and not kit.spinnable(analysis):
                assert "style" not in result.used_fields, "R9: this drawing cannot be spun"
                continue
            assert getattr(result.recipe, field) is words[value.strip(" \t").lower()], f"{field}={value!r}"
            assert field in result.used_fields
        elif field == "base" and (value is None or isinstance(value, bool)):
            assert result.recipe.base is (BaseShape.DISC if value is True else BaseShape.NONE)
            assert "base" in result.used_fields
        elif field == "base" and isinstance(value, (int, float)) and value in (0, 1):
            continue  # 0 / 1 standing in for false / true: the contract does not say
        elif not isinstance(value, str):
            assert field not in result.used_fields, f"{field}={value!r} is not a word"
    assert result == parse_response(json.dumps(document), description, analysis), "R8"


@MANY
@given(data=st.data(), params=analysis_params, python=st.booleans(), trailing=st.booleans())
def test_R2_to_R7_a_well_formed_reply_is_taken_over_exactly(kit, data, params, python, trailing):
    analysis = kit.random_analysis(*params)
    # (descriptions that name no stand: one that does keeps it through
    # ``interpret`` whatever the reply says - I12, tested further down)
    description = data.draw(st.sampled_from(["a happy dragon", "", "a thin pawn", "red wings"]))
    document, asked = data.draw(clean_replies([r.id for r in analysis.regions]))
    # revision 3: no PAWN for a drawing that cannot be spun (R9); the main body
    # only in PAINT parts and no regions of stacked items (R6)
    expected = kit.what_survives(asked, analysis)
    text = data.draw(wrapped(dump(document, python=python, trailing=trailing)))
    result = parse_checked(kit, text, description, analysis)

    baseline = baseline_recipe(description, analysis)
    assert result.used_fields == tuple(f for f in FIELDS if f in expected)
    for field in FIELDS:
        wanted = expected[field] if field in expected else getattr(baseline, field)
        assert getattr(result.recipe, field) == wanted, f"{field}: {text!r}"
    assert result.source is (RecipeSource.MODEL if expected else RecipeSource.BASELINE)
    assert result.raw_response == text


# ---- revision 3.1: an answer that was cut off (R10) -----------------------------------
OTHER_MEMBERS = [
    ("version", 2),
    ("confidence", 0.75),
    ("mood", None),
    ("ok", True),
    ("tags", ["a", "b"]),
    ("extra", {"k": [1, {"deep": "x"}]}),
    ("note", 'a "quoted" {brace}, [bracket] and a back\\slash'),
]
BEFORE_THE_ANSWER = [
    "",
    "Sure! Here is the recipe:\n",
    "```json\n",
    "```\n",
    '<think>Let me see. {"style": "token", "base": "square"} maybe.</think>\n',
    "<THINK>hmm</THINK>\nAnswer:\n```json\n",
]


@MANY
@given(
    data=st.data(),
    params=analysis_params,
    layout=st.sampled_from(["compact", "tight", "pretty", "trailing"]),
    python=st.booleans(),
    prefix=st.sampled_from(BEFORE_THE_ANSWER),
    others=st.lists(st.sampled_from(OTHER_MEMBERS), unique_by=lambda member: member[0], max_size=3),
)
def test_R10_an_answer_cut_anywhere_keeps_what_was_finished(kit, data, params, layout, python, prefix, others):
    """Any tidy answer, written in any of four layouts, cut at any place: the
    members that were finished are read exactly as if they had been the whole
    reply - plus one "cut off" warning; nothing finished gives the baseline;
    the complete answer is never called cut off.  (A cut inside an inner
    object leaves several "{" open: only R1 is promised there.)"""
    analysis = kit.random_analysis(*params)
    description = data.draw(st.sampled_from(["a happy dragon", "", "a thin pawn", "red wings"]))
    baseline = baseline_recipe(description, analysis)
    document, _ = data.draw(clean_replies([r.id for r in analysis.regions]))
    members = [(key.lower(), value) for key, value in document.items()]
    for other in others:
        members.insert(data.draw(st.integers(0, len(members))), other)
    answer = kit.write_answer(members, layout, python)
    assert kit.unclosed_braces(answer.text) == 0

    cut = data.draw(st.integers(0, len(answer.text)))
    kit.check_cut(parse_response, answer, cut, description, analysis, baseline, prefix)
    # ... and a cut right at, just before or just after the end of something
    ends = {member.end for member in answer.members} | {member.comma for member in answer.members if member.comma}
    ends |= {end for member in answer.members if member.items for _, end in member.items}
    if ends:
        edge = data.draw(st.sampled_from(sorted(ends))) + data.draw(st.sampled_from([-1, 0, 1]))
        kit.check_cut(parse_response, answer, max(0, min(edge, len(answer.text))), description, analysis, baseline, prefix)


@SOME
@given(text=st.text(max_size=200) | json_values.map(json.dumps), cut=st.floats(0.0, 1.0), params=analysis_params)
def test_R10_R1_any_text_cut_anywhere_still_gives_a_valid_result(kit, text, cut, params):
    analysis = kit.random_analysis(*params)
    for arrived in (text[: int(cut * len(text))], "{" + text, '{"style": "token", ' + text):
        result = parse_checked(kit, arrived, "a happy dragon", analysis)
        assert result == parse_response(arrived, "a happy dragon", analysis), "R8"


FULL = json.dumps(
    {
        "subject": "blue knight",
        "style": "token",
        "thickness": "thin",
        "base": "square",
        "back": "mirror",
        "parts": [
            {"name": "wings", "regions": [2, 3], "build": "slab", "thickness": "flat", "layer": "back"},
            {"name": "eye", "regions": [5], "build": "skip"},
        ],
    }
)


@MANY
@given(
    edits=st.lists(
        st.tuples(
            st.sampled_from(["delete", "insert", "replace", "duplicate"]),
            st.floats(0.0, 1.0),
            st.sampled_from(list('{}[]",:\\ \n') + ["null", "true", "9", "x", "```", "<think>", "\x00", "é"]),
        ),
        min_size=1,
        max_size=4,
    )
)
def test_R1_a_damaged_reply_still_gives_a_valid_result(kit, edits):
    text = FULL
    for kind, where, piece in edits:
        at = int(where * len(text))
        if kind == "delete":
            text = text[:at] + text[at + 3 :]
        elif kind == "insert":
            text = text[:at] + piece + text[at:]
        elif kind == "replace":
            text = text[:at] + piece + text[at + len(piece) :]
        else:
            text = text[:at] + text[at : at + 20] + text[at:]
    result = parse_checked(kit, text, "a happy dragon", kit.dragon())
    assert result == parse_response(text, "a happy dragon", kit.dragon()), "R8"


@SOME
@given(
    text=st.text(max_size=40) | junk,
    description=st.text(max_size=40) | junk,
    use_real_analysis=st.booleans(),
    other=junk | st.text(max_size=5),
)
def test_parse_response_gives_a_result_or_an_input_error(kit, text, description, use_real_analysis, other):
    analysis = kit.dragon() if use_real_analysis else other
    if isinstance(text, str) and isinstance(description, str) and use_real_analysis:
        parse_checked(kit, text, description, analysis)
    else:
        with pytest.raises(InterpretInputError):
            parse_response(text, description, analysis)


# ---- megabyte-sized adversarial replies: each in its own process, so that a
# ---- hang is a failed test and not a frozen test run --------------------------
CHILD_SCRIPT = r'''
import json, sys, time
sys.path.insert(0, sys.argv[1])
case = sys.argv[2]
import numpy as np
from contracts.interpret import MAX_RESPONSE_CHARS, InterpretResult
from contracts.recipe import Recipe, Tuning
from contracts.sketch import SketchAnalysis
from sketch2piece.interpret import parse_response

M = 2_000_000
PAWN = '{"style": "pawn"}'
MAKERS = {
    "open_braces": lambda: "{" * M,
    "close_braces": lambda: "}" * M,
    "empty_objects": lambda: "{}" * (M // 2),
    "open_brackets": lambda: "[" * M,
    "nested_objects": lambda: '{"a":' * 400_000 + "1" + "}" * 400_000,
    "nested_lists": lambda: "[" * 1_000_000 + "]" * 1_000_000,
    "nested_parts_within_limit": lambda: '{"parts": ' + "[" * 90_000 + "]" * 90_000 + "}",
    "fence_marks": lambda: "```" * 700_000,
    "json_fences": lambda: "```json\n{" * 200_000,
    "think_tags": lambda: "<think>" * 300_000,
    "think_pairs": lambda: "<think></think>" * 150_000,
    "unclosed_think_then_braces": lambda: "<think>" + "{" * M,
    "quotes": lambda: '{"' * 1_000_000,
    "backslashes": lambda: '{"a": "' + "\\" * M,
    "commas": lambda: "{" + "," * M + "}",
    "digit_string": lambda: '{"parts": [{"regions": "' + "7" * 150_000 + '", "build": "slab"}]}',
    "four_thousand_parts": lambda: json.dumps({"parts": [{"regions": [i % 9], "build": "slab", "name": "p"} for i in range(4000)]}),
    "ten_megabytes_of_text": lambda: "lorem ipsum dolor sit amet " * 400_000,
    "valid_then_noise": lambda: PAWN + "x{" * 1_000_000,
    "noise_then_valid": lambda: "{x" * 90_000 + PAWN,
    "brackets_then_valid": lambda: "[{" * 45_000 + " " + PAWN,
    "fence_after_noise": lambda: "{[" * 40_000 + "\n```json\n" + PAWN + "\n```",
    "think_noise_then_valid": lambda: "<think>" + "{" * 100_000 + "</think>" + PAWN,
}
text = MAKERS[case]()
lab = np.zeros((20, 24), dtype=np.uint8)
lab[4:16, 8:16] = 1
lab[6:12, 2:8] = 2
lab[6:12, 16:22] = 3
lab[16:18, 8:16] = 4
lab[6:8, 10:12] = 5
analysis = SketchAnalysis.from_labels(lab, [(40, 180, 80), (225, 45, 45), (225, 45, 45), (0, 0, 0), (255, 255, 255)])
out = {"case": case, "size": len(text)}
started = time.perf_counter()
try:
    result = parse_response(text, "a happy dragon", analysis)
    out["seconds"] = time.perf_counter() - started
    problems = []
    if not isinstance(result, InterpretResult):
        problems.append("not an InterpretResult")
    else:
        Recipe.model_validate(result.recipe.model_dump())
        if result.raw_response != text[:MAX_RESPONSE_CHARS]:
            problems.append("raw_response is not the text cut to the limit")
        if result.recipe.tuning != Tuning():
            problems.append("tuning changed")
        if any(not 1 <= rid <= 5 for part in result.recipe.parts for rid in part.regions):
            problems.append("unknown region id")
        if (result.source.value == "model") != bool(result.used_fields):
            problems.append("source does not follow used_fields")
        out["style"] = result.recipe.style.value
        out["used"] = list(result.used_fields)
    out["problems"] = problems
except BaseException as exc:  # reported to the parent, which fails the test
    out["seconds"] = time.perf_counter() - started
    out["error"] = type(exc).__name__ + ": " + str(exc)[:200]
print("RESULT " + json.dumps(out))
'''

ADVERSARIAL = {
    # case -> style the reply must produce ("figure" is the baseline's)
    "open_braces": None,
    "close_braces": None,
    "empty_objects": None,
    "open_brackets": None,
    "nested_objects": None,
    "nested_lists": None,
    "nested_parts_within_limit": None,
    "fence_marks": None,
    "json_fences": None,
    "think_tags": None,
    "think_pairs": None,
    "unclosed_think_then_braces": None,
    "quotes": None,
    "backslashes": None,
    "commas": None,
    "digit_string": None,
    "four_thousand_parts": None,
    "ten_megabytes_of_text": "figure",
    "valid_then_noise": "pawn",
    "noise_then_valid": "pawn",
    "brackets_then_valid": "pawn",
    "fence_after_noise": "pawn",
    "think_noise_then_valid": "pawn",
}
TIME_LIMIT = 20.0  # seconds allowed for one parse_response call


@pytest.fixture(scope="module")
def adversarial_runs(tmp_path_factory):
    """Run every adversarial case in its own Python process (four at a time)."""
    folder = tmp_path_factory.mktemp("adversarial")
    script = folder / "child.py"
    script.write_text(CHILD_SCRIPT, encoding="utf-8")

    def run(case: str) -> dict:
        try:
            done = subprocess.run(
                [sys.executable, str(script), str(PROJECT_ROOT), case],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=TIME_LIMIT + 25,
                cwd=str(folder),
            )
        except subprocess.TimeoutExpired:
            return {"case": case, "hang": True}
        for line in done.stdout.splitlines():
            if line.startswith("RESULT "):
                return json.loads(line[len("RESULT ") :])
        return {"case": case, "crash": (done.stderr or done.stdout)[-600:], "code": done.returncode}

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(ADVERSARIAL, pool.map(run, ADVERSARIAL)))


@pytest.mark.parametrize("case", sorted(ADVERSARIAL))
def test_R1_megabytes_of_noise_give_a_result_quickly(adversarial_runs, case):
    outcome = adversarial_runs[case]
    assert not outcome.get("hang"), f"parse_response did not finish within {TIME_LIMIT + 25:.0f} s"
    assert "crash" not in outcome, f"the Python process died: {outcome.get('crash')}"
    assert "error" not in outcome, f"parse_response raised {outcome.get('error')}"
    assert outcome["problems"] == []
    assert outcome["seconds"] < TIME_LIMIT, f"took {outcome['seconds']:.1f} s"
    wanted = ADVERSARIAL[case]
    if wanted is not None:
        assert outcome["style"] == wanted
        assert outcome["used"] == (["style"] if wanted == "pawn" else [])


# ==========================================================================
# interpret
# ==========================================================================
class Scripted:
    def __init__(self, answer=None, error=None) -> None:
        self.answer, self.error, self.calls = answer, error, 0

    def complete(self, prompt):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.answer


def assert_like_parse(kit, result, text: str, description: str, analysis: SketchAnalysis) -> None:
    """The result of ``interpret`` is what ``parse_response`` makes of the same
    reply - apart from what ``interpret`` adds on top (revision 3.1): the
    warning of I11 and the stand of I12.  See ``kit.check_like_parse``."""
    expected = parse_response(text, description, analysis)
    assert expected.raw_response == text[:MAX_RESPONSE_CHARS]
    kit.check_like_parse(result, expected, baseline_recipe(description, analysis), description, analysis)


def assert_fell_back(kit, result, description: str, analysis: SketchAnalysis) -> None:
    baseline = baseline_recipe(description, analysis)
    kit.check_result(result, None, baseline, analysis)
    assert result.recipe == baseline
    assert result.source is RecipeSource.BASELINE and result.used_fields == ()
    assert any(w.startswith(MODEL_UNAVAILABLE_PREFIX) for w in result.warnings)


@SOME
@given(description=descriptions, params=analysis_params)
def test_I1_without_a_model_the_result_is_the_baseline(kit, description, params):
    analysis = kit.random_analysis(*params)
    baseline = baseline_recipe(description, analysis)
    for model in (None, ModelConfig()):
        result = interpret(description, analysis, model)
        kit.check_result(result, None, baseline, analysis)
        assert result.recipe == baseline
        assert result.source is RecipeSource.BASELINE and result.raw_response is None


# ---- revision 3.1: what interpret adds on top of a reply (I11, I12) -------------------
SAID = [
    None,  # nobody is asked
    '{"style": "token"}',
    '{"style": "pawn"}',
    '{"style": " Lathe ", "thickness": "thin"}',
    '{"thickness": "fat", "base": true}',
    '{"base": "square"}',
    "no idea",
    "",
]


@MANY
@given(tokens=st.lists(keyword_tokens, max_size=8), shape=shapes, said=st.sampled_from(SAID))
def test_I11_a_pawn_word_that_could_not_be_followed_is_always_reported(kit, tokens, shape, said):
    """Any description around the keyword rules, any drawing around the two
    limits of B9, any answer (or nobody to ask): a warning has the word
    "spun" whenever a pawn word was typed and the drawing cannot be spun -
    and never when the drawing can be spun."""
    description = " ".join(tokens)
    analysis = kit.block(*shape)
    can_spin = kit.spinnable(analysis)
    baseline = baseline_recipe(description, analysis)
    typed = _appears(PAWN_WORDS, description)
    assert kit.says_pawn(description) is typed  # the two yardsticks of the tests agree

    result = interpret(description, analysis, None if said is None else Scripted(answer=said))
    kit.check_result(result, said, baseline, analysis)
    if said is None:
        assert result.recipe == baseline and result.source is RecipeSource.BASELINE
    else:
        assert_like_parse(kit, result, said, description, analysis)
    where = f"{description!r}, symmetry {analysis.symmetry:.3f}, row solidity {analysis.row_solidity:.3f}, answer {said!r}"
    if typed and not can_spin:
        assert kit.spun_warnings(result), f'I11: no warning has the word "spun" - {where}: {result.warnings}'
    if can_spin:
        assert not kit.spun_warnings(result), f"I11: nothing to report - {where}: {result.warnings}"
    # I12, as far as it shows here: a stand that was typed is the recipe's
    if _phrase_appears(_PHRASES, description):
        assert result.recipe.base is rules_restated(description, can_spin)[2], f"I12: {where}"


@settings(max_examples=100, **COMMON)
@given(
    data=st.data(),
    tokens=st.lists(keyword_tokens, max_size=5),
    phrase=st.sampled_from(_PHRASES + ["", ""]),
    params=analysis_params,
    python=st.booleans(),
    trailing=st.booleans(),
)
def test_I12_a_well_formed_reply_through_interpret_keeps_the_stand_that_was_typed(kit, data, tokens, phrase, params, python, trailing):
    """Any tidy reply to any description around the keyword rules: everything
    usable is taken over (R4, R6, R9) - except a base that differs from the
    stand the player typed (I12), which costs a warning; the same base
    changes nothing and costs none."""
    description = " ".join(tokens + ([phrase] if phrase else []))
    analysis = kit.random_analysis(*params)
    baseline = baseline_recipe(description, analysis)
    stand = kit.stand_asked_for(description)
    assert (stand is not None) is _phrase_appears(_PHRASES, description)  # the two yardsticks of the tests agree
    assert stand is None or baseline.base is stand  # B5

    document, asked = data.draw(clean_replies([r.id for r in analysis.regions]))
    fields, verdict = kit.what_interpret_takes(asked, description, analysis)
    text = dump(document, python=python, trailing=trailing)
    backend = Scripted(answer=text)
    result = interpret(description, analysis, backend)
    assert backend.calls == 1
    kit.check_result(result, text, baseline, analysis)
    kit.check_taken_over(result, fields, verdict, baseline)
    assert_like_parse(kit, result, text, description, analysis)  # ... and I11
    if kit.spinnable(analysis):
        assert not kit.spun_warnings(result)

    if verdict != "as said":
        silent = {key: value for key, value in document.items() if key.lower() != "base"}
        plain = interpret(description, analysis, Scripted(answer=dump(silent, python=python, trailing=trailing)))
        assert result.recipe == plain.recipe, "I12: the rest of the reply is still used"
        if verdict == "kept":
            assert result.used_fields == plain.used_fields
            assert set(result.warnings) - set(plain.warnings), f"I12: no warning says that the description's own words were kept: {result.warnings}"
        elif silent:  # (a reply of the base alone has nothing to be compared with)
            assert sorted(result.warnings) == sorted(plain.warnings), "I12: the same base earns no warning"


@SOME
@given(text=st.text(max_size=300) | json_values.map(json.dumps), description=descriptions, params=analysis_params)
def test_I5_I8_whatever_text_a_backend_returns_goes_through_parse_response(kit, text, description, params):
    analysis = kit.random_analysis(*params)
    backend = Scripted(answer=text)
    result = interpret(description, analysis, backend)
    assert backend.calls == 1
    assert_like_parse(kit, result, text, description, analysis)
    kit.check_result(result, text, baseline_recipe(description, analysis), analysis)


ERROR_TYPES = [
    RuntimeError, ValueError, TypeError, KeyError, IndexError, AttributeError, OSError, TimeoutError,
    ConnectionError, ZeroDivisionError, UnicodeError, LookupError, ArithmeticError, EOFError, Exception,
]  # fmt: skip


@SOME
@given(error_type=st.sampled_from(ERROR_TYPES), message=st.text(max_size=30), description=descriptions, params=analysis_params)
def test_I5_I7_whatever_a_backend_raises_gives_the_baseline(kit, error_type, message, description, params):
    analysis = kit.random_analysis(*params)
    backend = Scripted(error=error_type(message))
    result = interpret(description, analysis, backend)
    assert backend.calls == 1
    assert_fell_back(kit, result, description, analysis)


@SOME
@given(answer=junk | json_values.filter(lambda v: not isinstance(v, str)), params=analysis_params)
def test_I5_I7_whatever_non_text_a_backend_returns_gives_the_baseline(kit, answer, params):
    analysis = kit.random_analysis(*params)
    result = interpret("a happy dragon", analysis, Scripted(answer=answer))
    assert_fell_back(kit, result, "a happy dragon", analysis)


@SOME
@given(
    model=st.one_of(st.integers(), st.floats(), st.text(max_size=6), st.binary(max_size=4), st.lists(st.integers(), max_size=2), st.dictionaries(st.text(max_size=3), st.text(max_size=3), max_size=2), st.booleans(), st.tuples(st.text(max_size=3))),
    description=descriptions | junk,
)
def test_interpret_refuses_any_model_that_is_none_of_the_three(kit, model, description):
    with pytest.raises(InterpretInputError):
        interpret(description, kit.dragon(), model)


def test_I2_any_file_content_goes_through_parse_response(kit, tmp_path):
    analysis = kit.dragon()
    path = tmp_path / "reply.txt"

    # no carriage returns and no byte-order mark: the contract does not say
    # how a reader treats those two
    contents = st.one_of(
        st.binary(max_size=300),
        st.text(max_size=200).map(lambda s: s.encode("utf-8")),
        json_values.map(lambda v: json.dumps(v).encode("utf-8")),
    ).map(lambda b: b.replace(b"\r", b"")).filter(lambda b: not b.startswith(b"\xef\xbb\xbf"))

    @SOME
    @given(content=contents, mode=st.sampled_from(["fallback", "raise"]))
    def run(content, mode):
        path.write_bytes(content)
        text = content.decode("utf-8", errors="replace")
        result = interpret("a happy dragon", analysis, ModelConfig(kind="file", response_file=path, on_failure=mode))
        assert_like_parse(kit, result, text, "a happy dragon", analysis)
        assert path.read_bytes() == content

    run()
    assert [p.name for p in tmp_path.iterdir()] == ["reply.txt"]


def test_I3_I4_I7_any_server_answer_gives_a_documented_outcome(kit):
    analysis = kit.dragon()
    description = "a happy dragon"

    bodies = st.one_of(
        st.binary(max_size=200),
        st.text(max_size=100).map(lambda s: s.encode("utf-8")),
        json_values.map(lambda v: json.dumps(v).encode("utf-8")),
        st.builds(lambda content: ("ollama", content), st.text(max_size=120) | json_values.map(json.dumps)),
        st.builds(lambda content: ("openai", content), st.text(max_size=120) | json_values.map(json.dumps)),
    )

    with kit.FakeServer() as server:

        @SOME
        @given(
            kind=st.sampled_from(["ollama", "openai"]),
            mode=st.sampled_from(["fallback", "raise"]),
            status=st.sampled_from([200, 200, 200, 400, 404, 422, 500, 503]),
            body=bodies,
            send_image=st.booleans(),
        )
        def run(kind, mode, status, body, send_image):
            proper = None  # the reply text, when the server answers in the proper shape
            if isinstance(body, tuple):
                shape, content = body
                answer = kit.ollama_answer(content, status) if shape == "ollama" else kit.openai_answer(content, status)
                if shape == kind and status == 200 and content.strip():
                    proper = content  # (an empty reply text may or may not count as "no text")
            else:
                answer = {"status": status, "body": body}
            server.reset([answer])
            config = ModelConfig(kind=kind, model="m", url=server.url, timeout_s=20, on_failure=mode, send_image=send_image)
            try:
                result = interpret(description, analysis, config)
            except ModelUnavailableError as exc:
                assert mode == "raise", "FALLBACK must never raise ModelUnavailableError"
                assert proper is None, "a proper answer is not a failure (I8)"
                assert str(exc).strip()
                return
            assert 1 <= len(server.requests) <= (1 if proper is not None else 4)
            assert all(r.method == "POST" for r in server.requests)
            if proper is not None:
                assert_like_parse(kit, result, proper, description, analysis)
            elif result.raw_response is None:
                assert mode == "fallback", "RAISE must raise when the model cannot be used"
                assert_fell_back(kit, result, description, analysis)
            else:
                assert_like_parse(kit, result, result.raw_response, description, analysis)

        run()


def test_I3_think_on_the_wire_is_the_configured_value_for_any_settings(kit):
    analysis = kit.dragon()
    description = "a happy dragon"
    reply = '{"style": "pawn"}'

    with kit.FakeServer() as server:

        @FEW
        @given(
            think=st.booleans(),
            send_image=st.booleans(),
            temperature=st.sampled_from([0.0, 0.3, 1.0, 2.0]),
            first_status=st.sampled_from([200, 200, 400, 404, 422]),
            mode=st.sampled_from(["fallback", "raise"]),
            model=st.sampled_from(["qwen3-vl:2b", "llava", "some/model:latest"]),
        )
        def run(think, send_image, temperature, first_status, mode, model):
            script = [kit.ollama_answer(reply)]
            if first_status != 200:
                script.insert(0, {"status": first_status, "body": {"error": "no"}})
            server.reset(script)
            config = ModelConfig(
                kind="ollama", model=model, url=server.url, timeout_s=20, think=think,
                send_image=send_image, temperature=temperature, on_failure=mode,
            )  # fmt: skip
            result = interpret(description, analysis, config)
            assert [(r.method, r.path) for r in server.requests] == [("POST", "/api/chat")] * len(script)
            first = server.requests[0].json
            assert first["think"] is think, "I3: think must be exactly the configured value"
            assert first["model"] == model and first["stream"] is False
            if len(script) == 2:
                retry = server.requests[1].json
                assert "think" not in retry, "I3: the simpler retry body has no think"
                assert retry["format"] == "json" and "images" not in retry["messages"][1]
            assert_like_parse(kit, result, reply, description, analysis)

        run()


# ==========================================================================
# The data types
# ==========================================================================
thicknesses = st.sampled_from(list(Thickness))
parts_strategy = st.lists(
    st.builds(
        Part,
        name=st.text(min_size=1, max_size=40),
        regions=st.lists(st.integers(1, MAX_REGIONS), min_size=1, max_size=6, unique=True).map(tuple),
        build=st.sampled_from(list(Build)),
        thickness=st.none() | thicknesses,
        thickness_scale=st.floats(0.1, 3.0),
        layer=st.sampled_from(list(Layer)),
    ),
    max_size=5,
).map(tuple)
recipes = st.builds(
    Recipe,
    subject=st.text(max_size=80),
    style=st.sampled_from(list(Style)),
    thickness=thicknesses,
    base=st.sampled_from(list(BaseShape)),
    base_color=st.none() | st.tuples(st.integers(0, 255), st.integers(0, 255), st.integers(0, 255)),
    back=st.sampled_from(list(BackMode)),
    parts=parts_strategy,
    tuning=st.builds(
        Tuning,
        height_mm=st.floats(5.0, 500.0),
        base_scale=st.floats(0.5, 3.0),
        thickness_scale=st.floats(0.1, 3.0),
        smooth=st.integers(0, 10),
        paint_outlines=st.booleans(),
        flat_colors=st.booleans(),
        mesh_step=st.integers(1, 8),
        texture_size=st.integers(256, 4096),
    ),
)


@MANY
@given(recipe=recipes)
def test_recipe_survives_json_and_dict_round_trips(recipe):
    assert Recipe.model_validate_json(recipe.model_dump_json(indent=2)) == recipe
    assert Recipe.model_validate(json.loads(recipe.model_dump_json())) == recipe
    assert Recipe.model_validate(recipe.model_dump()) == recipe


@MANY
@given(regions=st.lists(st.integers(-2, MAX_REGIONS + 3), max_size=MAX_REGIONS + 3))
def test_part_regions_rule(regions):
    allowed = (
        1 <= len(regions) <= MAX_REGIONS
        and all(1 <= r <= MAX_REGIONS for r in regions)
        and len(set(regions)) == len(regions)
    )
    if allowed:
        assert Part(regions=regions, build="paint").regions == tuple(regions)
    else:
        with pytest.raises(ValidationError):
            Part(regions=regions, build="paint")


@MANY
@given(height=st.floats(0.0, 600.0), base_height=st.none() | st.floats(0.0, 120.0))
def test_tuning_height_rules(height, base_height):
    allowed = 5.0 <= height <= 500.0 and (base_height is None or (0.5 <= base_height <= 100.0 and base_height <= 0.5 * height))
    if allowed:
        tuning = Tuning(height_mm=height, base_height_mm=base_height)
        assert tuning.height_mm == height and tuning.base_height_mm == base_height
    else:
        with pytest.raises(ValidationError):
            Tuning(height_mm=height, base_height_mm=base_height)


@MANY
@given(mesh_step=st.integers(-3, 12), texture_size=st.integers(0, 5000))
def test_tuning_mesh_and_texture_rules(mesh_step, texture_size):
    allowed = 1 <= mesh_step <= 8 and 256 <= texture_size <= 4096
    if allowed:
        tuning = Tuning(mesh_step=mesh_step, texture_size=texture_size)
        assert (tuning.mesh_step, tuning.texture_size) == (mesh_step, texture_size)
        assert Tuning.model_validate_json(tuning.model_dump_json()) == tuning
    else:
        with pytest.raises(ValidationError):
            Tuning(mesh_step=mesh_step, texture_size=texture_size)
    # each number is checked on its own, too
    for field, value, fine in (
        ("mesh_step", mesh_step, 1 <= mesh_step <= 8),
        ("texture_size", texture_size, 256 <= texture_size <= 4096),
    ):
        if fine:
            assert getattr(Tuning(**{field: value}), field) == value
        else:
            with pytest.raises(ValidationError):
                Tuning(**{field: value})


_url_characters = st.one_of(
    st.characters(min_codepoint=32, max_codepoint=126),
    st.characters(min_codepoint=0, max_codepoint=0x3000),
    st.sampled_from(list("\x00\x01\x08\t\n\x0b\x0c\r\x1b\x1f \x7f\x85\xa0\u2028\u3000")),
)


def _is_blank_or_control(ch: str) -> bool:
    return ch.isspace() or ord(ch) < 32 or ord(ch) == 127


@MANY
@given(
    url=st.one_of(
        st.text(alphabet=_url_characters, max_size=40),
        st.sampled_from(["http://", "https://", "ftp://", "file://", "HTTP://", ""]).flatmap(
            lambda start: st.text(alphabet=_url_characters, max_size=20).map(lambda rest: start + rest)
        ),
    )
)
def test_model_config_accepts_only_http_addresses_without_blanks_or_control_characters(url):
    try:
        config = ModelConfig(url=url)
    except ValidationError:
        return
    assert config.url == url
    assert url.lower().startswith(("http://", "https://"))
    assert not any(_is_blank_or_control(ch) for ch in url), ascii(url)


@MANY
@given(
    base=st.sampled_from(["http://localhost:11434", "https://example.org/v1", "http://192.168.1.50:8080", "http://[::1]:8080/x"]),
    position=st.floats(0.0, 1.0),
    intruder=st.sampled_from(list("\x00\x01\x07\x08\t\n\x0b\x0c\r\x1b\x1f \x7f\x85\xa0\u2028\u2029\u3000")),
)
def test_model_config_refuses_an_address_with_a_blank_or_control_character_anywhere(base, position, intruder):
    assert ModelConfig(url=base).url == base
    at = int(round(position * len(base)))
    assert _is_blank_or_control(intruder)
    with pytest.raises(ValidationError):
        ModelConfig(url=base[:at] + intruder + base[at:])
    with pytest.raises(ValidationError):
        ModelConfig(kind="ollama", model="m", url=base[:at] + intruder + base[at:])


_ENV_FIRST = set(string.ascii_letters + "_")
_ENV_REST = _ENV_FIRST | set(string.digits)
env_name_candidates = st.one_of(
    st.text(max_size=20),
    st.text(alphabet=string.ascii_letters + string.digits + "_", max_size=30),
    st.tuples(
        st.text(alphabet=string.ascii_letters + string.digits + "_", min_size=1, max_size=20),
        st.sampled_from(["\n", "\r\n", "\r", " ", "\t", "\x00", "-", "=", ".", "é", ""]),
    ).map("".join),
)


@settings(max_examples=400, **COMMON)
@given(name=env_name_candidates)
def test_model_config_api_key_env_is_a_variable_name_and_nothing_else(name):
    is_name = bool(name) and name[0] in _ENV_FIRST and all(ch in _ENV_REST for ch in name)
    if is_name:
        assert ModelConfig(kind="openai", model="m", api_key_env=name).api_key_env == name
    else:
        with pytest.raises(ValidationError):
            ModelConfig(kind="openai", model="m", api_key_env=name)


@MANY
@given(
    kind=st.sampled_from(["none", "file", "ollama", "openai"]),
    model=st.none() | st.text(max_size=5),
    response_file=st.none() | st.just("reply.txt"),
    temperature=st.floats(-1.0, 3.0),
    timeout_s=st.floats(-1.0, 4000.0),
    think=st.booleans(),
    questions=st.sampled_from(["full", "basic", Questions.FULL, Questions.BASIC, "short", "", "Both", None, 3]),
)
def test_model_config_is_refused_or_complete(kind, model, response_file, temperature, timeout_s, think, questions):
    try:
        config = ModelConfig(
            kind=kind, model=model, response_file=response_file, temperature=temperature, timeout_s=timeout_s, think=think,
            questions=questions,
        )  # fmt: skip
    except ValidationError:
        return
    assert config.think is think
    assert isinstance(config.questions, Questions) and config.questions == questions
    assert ModelConfig.model_validate_json(config.model_dump_json()) == config
    assert 0.0 <= config.temperature <= 2.0
    assert 0.0 < config.timeout_s <= 3600.0
    if kind in ("ollama", "openai"):
        assert config.model
    if kind == "file":
        assert config.response_file == Path("reply.txt")
