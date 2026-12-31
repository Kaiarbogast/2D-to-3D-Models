"""Bulk fake-data tests for the ``interpret`` module (Faker, seeded, black box).

Realistic volume, in every form the module accepts:

    descriptions   what people type - in six languages and scripts, short,
                   long and over the length limit; and descriptions that use
                   the keyword rules in every combination
    model replies  the same recipe written the many ways chat models write
                   it: compact and pretty JSON, a ```json fence, a plain
                   fence, prose around it, a think block first, trailing
                   commas, Python-style literals, Windows line ends, any key
                   case, official words and their synonyms
    model routes   the reply handed straight to ``parse_response``, read from
                   a file, served by a fake Ollama server, served by a fake
                   OpenAI-compatible server, returned by a custom backend
    settings       ModelConfig written as keywords, as a dict and as JSON
    line art       (revision 2) hundreds of made-up drawings with outlines,
                   rings and things inside things: the prompt says "inside
                   region <id>" exactly when it is so, parts made from colour
                   hints never take a stroke, and the ``think`` switch reaches
                   the Ollama server as configured
    cut-off and    (revision 3.1) answers that stop in the middle are used as
    left-out       far as they were finished (R10); parts a model wants to
                   skip stay on the piece as colour (R11)
    fidelity       (revision 3) drawings that can and cannot be spun, pieces
                   with items stacked on them: pawn words and pawn replies
                   only count for a drawing that can be spun, the main body
                   and the items are never taken into parts
    short question (revision 3) the three-answer question in six languages,
                   and on the wire for both kinds of server
    the player's   (revision 3.1) what ``interpret`` adds on top of a reply:
    own words      a pawn word that could not be followed is reported (I11),
                   and a stand named in the description is kept whatever a
                   model answers (I12) - for hundreds of descriptions and
                   replies, with nobody to ask, with every kind of model and
                   with models that cannot be used

Every Faker is seeded, so the made-up data are the same on every run.  The
servers run on 127.0.0.1 only; every file lives under pytest's temp folder.
"""

from __future__ import annotations

import io
import json
import re
import unicodedata
from collections import Counter

import pytest
from faker import Faker
from PIL import Image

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
    InterpretResult,
    ModelConfig,
    ModelUnavailableError,
    PromptBundle,
    Questions,
    RecipeSource,
)
from contracts.recipe import BackMode, BaseShape, Build, Layer, Part, Recipe, Style, Thickness, Tuning
from contracts.sketch import MAX_REGIONS, RegionKind
from sketch2piece.interpret import baseline_recipe, build_prompt, interpret, parse_response

SEED = 20261231
LOCALES = ("en_US", "de_DE", "fr_FR", "ja_JP", "ru_RU", "el_GR")
FIELDS = ("subject", "style", "thickness", "base", "back", "parts")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

PAWN_CORE = (Style.PAWN, Thickness.ROUND, BaseShape.NONE, BackMode.MIRROR)
TOKEN_CORE = (Style.TOKEN, Thickness.FLAT, BaseShape.NONE, BackMode.MIRROR)
FIGURE_CORE = (Style.FIGURE, Thickness.NORMAL, BaseShape.DISC, BackMode.PLAIN)


# --------------------------------------------------------------------------
# Making things up, repeatably
# --------------------------------------------------------------------------
def make_fake(*salt, locale: str = "en_US") -> Faker:
    """One Faker for one language, seeded from the fixed SEED and a label."""
    fake = Faker(locale)
    fake.seed_instance(f"{SEED}-{locale}-" + "-".join(str(part) for part in salt))
    return fake


def tidy(text: str, limit: int | None = None) -> str:
    """Words with single blanks between them and nothing the documented
    cleaning would change (no control characters, no odd kinds of space)."""
    words = [word for word in text.split() if all(unicodedata.category(ch)[0] not in "CZ" for ch in word)]
    out = " ".join(words)
    if limit is not None:
        out = out[:limit].strip()
    return out


def natural_description(fake: Faker, index: int) -> str:
    """What a person might type: a few words, a few sentences, or far too much."""
    kind = index % 5
    if kind == 0:
        text = fake.sentence(nb_words=8)
    elif kind == 1:
        text = fake.paragraph(nb_sentences=3)
    elif kind == 2:
        text = f"{fake.color_name()} {fake.first_name()}, {fake.job()}"
    elif kind == 3:
        text = fake.text(max_nb_chars=600)
    else:
        text = " ".join(fake.paragraphs(nb=30))  # usually longer than the 2000-character limit
    return tidy(text)


@pytest.fixture(scope="module")
def region_maps(kit):
    """A mix of region maps, from one region to the most there can be."""
    return [
        kit.dragon(),
        kit.primaries(),
        kit.single(),
        kit.grid(12),
        kit.grid(MAX_REGIONS),
        kit.nested(6),
        kit.nested(MAX_REGIONS),
        kit.stripes(9),
        kit.stripes(MAX_REGIONS),
        kit.random_analysis(11, 10),
        kit.random_analysis(12, 20),
        kit.random_analysis(13, MAX_REGIONS),
        kit.outlined(),
        kit.red_lines(),
        kit.colour_kinds(),
        kit.eyes_grid(),
        kit.random_nested_analysis(21),
        kit.random_nested_analysis(22),
        kit.random_nested_analysis(23),
        # revision 3: drawings on both sides of the spin limits, a crown, and
        # pieces with items stacked on them
        kit.block(7, 3),
        kit.block(6, 3),
        kit.block(16, 0, 4),
        kit.crown(),
        kit.dressed(),
        kit.hat_first(),
        kit.covered_base(),
        kit.random_analysis(15, 12),
        kit.random_analysis(19, MAX_REGIONS),
    ]


def test_bulk_region_maps_cover_what_revision_3_is_about(kit, region_maps):
    can_spin = [kit.spinnable(analysis) for analysis in region_maps]
    assert can_spin.count(True) >= 8 and can_spin.count(False) >= 8
    assert sum(1 for analysis in region_maps if kit.item_ids(analysis)) >= 5
    assert sum(1 for analysis in region_maps if kit.main_body(analysis) not in (1, None)) >= 2


# --------------------------------------------------------------------------
# Descriptions -> prompts
# --------------------------------------------------------------------------
def test_bulk_descriptions_in_six_languages_make_valid_prompts(kit, region_maps):
    count = longest = 0
    for locale in LOCALES:
        fake = make_fake("prompts", locale=locale)
        for index in range(40):
            description = natural_description(fake, index)
            analysis = region_maps[count % len(region_maps)]
            include_image = count % 6 == 0
            bundle = build_prompt(description, analysis, include_image)

            assert isinstance(bundle, PromptBundle)
            assert len(bundle.system) + len(bundle.user) <= MAX_PROMPT_CHARS, f"P1 ({locale}, {len(description)} characters)"
            shown = description[:MAX_DESCRIPTION_CHARS].rstrip()
            assert shown in bundle.user, f"P2: the description is not in the user text word for word ({locale})"
            if len(shown) >= 25:
                assert shown not in bundle.system, "P2: the description must not be in the system text"
            for region in analysis.regions:
                lines = re.findall(rf"^{region.id}: .*$", bundle.user, flags=re.MULTILINE)
                assert len(lines) == 1, f"P2: region {region.id} has {len(lines)} lines"
            kit.check_inside_wording(bundle.user, analysis)  # P2: "inside region <id>" follows ``inside``
            if "skip" not in description.casefold():  # P3 (revision 3.1): leaving something out is not on offer
                assert "skip" not in bundle.system.lower() and "skip" not in bundle.user.lower(), f"P3 ({locale})"
            assert bundle.json_schema["type"] == "object" and set(bundle.json_schema["properties"]) == set(FIELDS)
            json.dumps(bundle.json_schema)
            if include_image:
                assert isinstance(bundle.image_png, bytes) and bundle.image_png[:8] == PNG_SIGNATURE, "P4"
                picture = Image.open(io.BytesIO(bundle.image_png))
                picture.load()
                assert max(picture.size) <= 512, "P4"
            else:
                assert bundle.image_png is None, "P4"
            if count % 4 == 0:
                assert build_prompt(description, analysis, include_image) == bundle, "P5"
            longest = max(longest, len(description))
            count += 1
    assert count == 240
    assert longest > MAX_DESCRIPTION_CHARS, "the made-up descriptions should include some over the limit"


# --------------------------------------------------------------------------
# Descriptions -> baseline recipes
# --------------------------------------------------------------------------
def test_bulk_descriptions_in_six_languages_make_valid_baselines(kit, region_maps):
    count = 0
    for locale in LOCALES:
        fake = make_fake("baselines", locale=locale)
        for index in range(60):
            description = natural_description(fake, index)
            analysis = region_maps[count % len(region_maps)]
            recipe = baseline_recipe(description, analysis)
            kit.check_baseline(recipe, analysis)  # B7, B8
            assert recipe.subject.rstrip() == description[:80].rstrip(), f"B6 ({locale})"
            assert (recipe.style, recipe.back) in {
                (Style.PAWN, BackMode.MIRROR),
                (Style.TOKEN, BackMode.MIRROR),
                (Style.FIGURE, BackMode.PLAIN),
            }, "B1-B3"
            assert recipe == baseline_recipe(description, analysis), "B8"
            # it is a valid recipe.json, as a file and as a plain dict
            assert Recipe.model_validate_json(recipe.model_dump_json(indent=2)) == recipe
            assert Recipe.model_validate(json.loads(recipe.model_dump_json())) == recipe
            count += 1
    assert count == 360


_PHRASE_WORDS = {word for phrase in NO_BASE_PHRASES + SQUARE_BASE_PHRASES + DISC_BASE_PHRASES for word in phrase.split()} - {"a"}
_LOADED = set(PAWN_WORDS + TOKEN_WORDS + ROUND_WORDS + THIN_WORDS) | _PHRASE_WORDS


def harmless(token: str) -> bool:
    """True when a made-up word cannot set off (or help to set off) a keyword rule."""
    for word in re.findall(r"[a-z]+", token.lower()):
        if word in _LOADED or (word.endswith("s") and word[:-1] in _LOADED):
            return False
    return True


def keyword_description(fake: Faker, kit, can_spin: bool = True):
    """A description built around chosen keywords -> (text, what B1-B5 make of
    it).  With ``can_spin`` False the pawn words do not count (B9)."""
    rnd = fake.random
    style_choice = rnd.choice(["none", "pawn", "token", "both"])
    thickness_choice = rnd.choice(["none", "none", "round", "thin", "both"])
    base_choice = rnd.choice(["none", "none", "no", "square", "disc", "no+square", "square+disc", "no+disc", "no+square+disc"])

    def word(words) -> str:
        chosen = rnd.choice(words) + rnd.choice(["", "", "s"])
        return getattr(chosen, rnd.choice(["lower", "lower", "upper", "capitalize"]))()

    def phrase(phrases) -> str:
        return getattr(rnd.choice(phrases), rnd.choice(["lower", "lower", "upper", "title"]))()

    chunks = []
    if style_choice in ("pawn", "both"):
        chunks.append(word(PAWN_WORDS))
    if style_choice in ("token", "both"):
        chunks.append(word(TOKEN_WORDS))
    if thickness_choice in ("round", "both"):
        chunks.append(word(ROUND_WORDS))
    if thickness_choice in ("thin", "both"):
        chunks.append(word(THIN_WORDS))
    if "no" in base_choice.split("+"):
        chunks.append(phrase(NO_BASE_PHRASES))
    if "square" in base_choice.split("+"):
        chunks.append(phrase(SQUARE_BASE_PHRASES))
    if "disc" in base_choice.split("+"):
        chunks.append(phrase(DISC_BASE_PHRASES))
    rnd.shuffle(chunks)

    def padding() -> str:
        words = kit.filler(fake, 1, 4).split()
        for extra in (fake.first_name(), fake.color_name(), fake.city()):
            if rnd.random() < 0.3 and harmless(extra):
                words.insert(rnd.randint(0, len(words)), extra)
        return " ".join(words)

    text = padding()
    for chunk in chunks:
        text += " " + chunk + rnd.choice(["", "", ",", ".", "!"]) + " " + padding()
    text = tidy(text)

    if style_choice in ("pawn", "both") and can_spin:
        style, thickness, base, back = PAWN_CORE
    elif style_choice in ("token", "both"):
        style, thickness, base, back = TOKEN_CORE
    else:
        style, thickness, base, back = FIGURE_CORE
    if thickness_choice in ("round", "both"):
        thickness = Thickness.ROUND
    elif thickness_choice == "thin":
        thickness = Thickness.THIN
    if "no" in base_choice.split("+"):
        base = BaseShape.NONE
    elif "square" in base_choice.split("+"):
        base = BaseShape.SQUARE
    elif "disc" in base_choice.split("+"):
        base = BaseShape.DISC
    return text, (style, thickness, base, back)


def keyword_description_has_pawn_word(text: str) -> bool:
    words = re.findall(r"[a-z]+", text.lower())
    return any(word in PAWN_WORDS or (word.endswith("s") and word[:-1] in PAWN_WORDS) for word in words)


def test_bulk_keyword_descriptions_follow_B1_to_B5(kit, region_maps):
    fake = make_fake("keywords")
    seen = set()
    pawns = refused = 0
    for index in range(600):
        analysis = region_maps[index % len(region_maps)]
        can_spin = kit.spinnable(analysis)
        description, expected = keyword_description(fake, kit, can_spin)
        recipe = baseline_recipe(description, analysis)
        assert (recipe.style, recipe.thickness, recipe.base, recipe.back) == expected, (
            f"B1-B5, B9: {description!r} on a drawing that {'can' if can_spin else 'cannot'} be spun"
        )
        kit.check_baseline(recipe, analysis)
        assert recipe.subject.rstrip() == description[:80].rstrip(), "B6"
        seen.add(expected)
        has_pawn_word = keyword_description_has_pawn_word(description)
        pawns += has_pawn_word and can_spin
        refused += has_pawn_word and not can_spin
    assert len(seen) >= 20, "the made-up descriptions should cover many different outcomes"
    assert pawns >= 60 and refused >= 60, "both sides of the spin guard should be well covered"


# --------------------------------------------------------------------------
# Model replies in every way of writing them
# --------------------------------------------------------------------------
WORD_TABLES = {
    "style": (STYLE_SYNONYMS, Style),
    "thickness": (THICKNESS_SYNONYMS, Thickness),
    "base": (BASE_SYNONYMS, BaseShape),
    "back": (BACK_SYNONYMS, BackMode),
    "build": (BUILD_SYNONYMS, Build),
    "layer": (LAYER_SYNONYMS, Layer),
}
PART_NAMES = ("wings", "tail", "shield", "hat", "left eye", "cape", "sword", "horns", "ground shadow", "big nose")
_LITERAL_WORD = re.compile(r"\b(True|False|None)\b")


def label(text: str, limit: int) -> str:
    """Made-up text as a subject or part name: tidy, short enough, and clear
    of the three Python words that R3 repairs."""
    return tidy(_LITERAL_WORD.sub("word", text), limit) or "piece"


def spell(fake: Faker, word: str) -> str:
    """A word the way a model may write it: any letter case, blanks around."""
    rnd = fake.random
    shape = rnd.randint(0, 4)
    if shape == 1:
        word = word.upper()
    elif shape == 2:
        word = word.capitalize()
    elif shape == 3:
        word = "".join(ch.upper() if rnd.random() < 0.5 else ch for ch in word)
    if word in ("None", "True", "False"):
        word = word.lower()
    return rnd.choice(["", "", " ", "  "]) + word + rnd.choice(["", "", " ", "\t"])


def pick_word(fake: Faker, field: str):
    """(text as written, the member it stands for) - official word or synonym."""
    rnd = fake.random
    table, enum = WORD_TABLES[field]
    if rnd.random() < 0.5:
        member = rnd.choice(list(enum))
        return spell(fake, member.value), member
    word = rnd.choice(sorted(table))
    return spell(fake, word), table[word]


def make_reply(fake: Faker, region_ids: list[int], literal_base: bool = False):
    """A well-formed reply -> (the JSON document, field -> expected recipe value)."""
    rnd = fake.random
    document: dict = {}
    expected: dict = {}

    def key(name: str) -> str:
        return rnd.choice([name, name, name.upper(), name.capitalize()])

    if rnd.random() < 0.7:
        subject = label(f"{fake.color_name()} {fake.first_name()} {fake.last_name()}", 80)
        document[key("subject")] = subject
        expected["subject"] = subject
    for field in ("style", "thickness", "back"):
        if rnd.random() < 0.7:
            text, member = pick_word(fake, field)
            document[key(field)] = text
            expected[field] = member
    if literal_base or rnd.random() < 0.7:
        if literal_base or rnd.random() < 0.25:
            literal = rnd.choice([True, False, None])
            document[key("base")] = literal
            expected["base"] = BaseShape.DISC if literal is True else BaseShape.NONE
        else:
            text, member = pick_word(fake, "base")
            document[key("base")] = text
            expected["base"] = member
    if rnd.random() < 0.75:
        chosen = rnd.sample(region_ids, rnd.randint(0, min(len(region_ids), 8)))
        items, parts = [], []
        while chosen:
            take = rnd.randint(1, min(3, len(chosen)))
            group, chosen = sorted(chosen[:take]), chosen[take:]
            build_text, build = pick_word(fake, "build")
            fields: dict = {"regions": tuple(group), "build": build}
            shown: object = [str(rid) if rnd.random() < 0.3 else rid for rid in group]
            if len(group) == 1 and rnd.random() < 0.5:
                shown = shown[0]
            item = {rnd.choice(["regions", "regions", "region"]): shown, "build": build_text}
            if rnd.random() < 0.7:
                name = label(rnd.choice(PART_NAMES + (fake.first_name(), fake.last_name())), 40)
                item["name"] = name
                fields["name"] = name
            if rnd.random() < 0.5:
                text, member = pick_word(fake, "thickness")
                item["thickness"] = text
                fields["thickness"] = member
            if rnd.random() < 0.5:
                text, member = pick_word(fake, "layer")
                item["layer"] = text
                fields["layer"] = member
            entries = list(item.items())
            rnd.shuffle(entries)
            items.append(dict(entries))
            parts.append(Part(**fields))
        document[key("parts")] = items
        expected["parts"] = tuple(parts)
    entries = list(document.items())
    rnd.shuffle(entries)  # the order of the keys must not matter
    return dict(entries), expected


def write(value, python: bool = False, trailing: bool = False, depth: int = 0) -> str:
    """Pretty JSON with two optional sloppinesses the contract tolerates (R3):
    Python-style True / False / None, and a comma after every last item."""
    pad, pad_in = "  " * depth, "  " * (depth + 1)
    if value is True:
        return "True" if python else "true"
    if value is False:
        return "False" if python else "false"
    if value is None:
        return "None" if python else "null"
    if isinstance(value, (list, tuple)):
        if not value:
            return "[]"
        rows = [pad_in + write(item, python, trailing, depth + 1) for item in value]
        return "[\n" + ",\n".join(rows) + ("," if trailing else "") + "\n" + pad + "]"
    if isinstance(value, dict):
        if not value:
            return "{}"
        rows = [f"{pad_in}{json.dumps(k)}: {write(v, python, trailing, depth + 1)}" for k, v in value.items()]
        return "{\n" + ",\n".join(rows) + ("," if trailing else "") + "\n" + pad + "}"
    return json.dumps(value)


def prose(fake: Faker) -> str:
    """A harmless sentence: no braces, no back-ticks, no tags."""
    return re.sub(r"[{}`<>\[\]]", "", fake.sentence(nb_words=fake.random_int(3, 12)))


DECOY = {"subject": "decoy", "style": "token", "thickness": "flat", "base": "square", "back": "mirror", "parts": []}

FORMATS = {
    "compact_json": lambda doc, fake: json.dumps(doc),
    "pretty_json": lambda doc, fake: json.dumps(doc, indent=2),
    "letters_not_escaped": lambda doc, fake: json.dumps(doc, ensure_ascii=False, indent=1),
    "json_fence_with_prose": lambda doc, fake: f"{prose(fake)}\n\n```json\n{json.dumps(doc, indent=2)}\n```\n\n{prose(fake)}",
    "plain_fence": lambda doc, fake: f"```\n{json.dumps(doc)}\n```",
    "think_block_first": lambda doc, fake: f"<think>\n{prose(fake)}\n{json.dumps(DECOY)}\n</think>\n\n{json.dumps(doc, indent=2)}",
    "prose_around": lambda doc, fake: f"{prose(fake)}\n{json.dumps(doc)}\n{prose(fake)} {prose(fake)}",
    "trailing_commas": lambda doc, fake: write(doc, trailing=True),
    "python_literals": lambda doc, fake: write(doc, python=True),
    "sloppy_in_a_fence": lambda doc, fake: f"{prose(fake)}\n```json\n{write(doc, python=True, trailing=True)}\n```",
    "windows_line_ends": lambda doc, fake: json.dumps(doc, indent=2).replace("\n", "\r\n"),
}
LITERAL_FORMATS = ("python_literals", "sloppy_in_a_fence")
FILE_FORMATS = [name for name in FORMATS if name != "windows_line_ends"]
"""Formats used for the file route (how a reader treats "\\r\\n" in a file is
not part of the contract)."""


def reply_description(fake: Faker, kit) -> str:
    rnd = fake.random
    choice = rnd.randint(0, 4)
    if choice == 0:
        return ""
    if choice == 1:
        return kit.filler(fake)
    if choice == 2:
        return f"{kit.filler(fake)} {rnd.choice(PAWN_WORDS)}"
    if choice == 3:
        return f"{rnd.choice(THIN_WORDS)} {rnd.choice(TOKEN_WORDS)}, {rnd.choice(SQUARE_BASE_PHRASES)}"
    return tidy(fake.sentence(nb_words=10))


def assert_reply_taken_over(kit, result, text: str, expected: dict, description: str, analysis) -> None:
    """R4 for a reply handed straight to ``parse_response``.

    (Revision 3.1: when the description names a stand, ``interpret`` keeps it
    whatever base the reply names - I12.  What ``parse_response`` called on
    its own does then is not said, so here both outcomes are accepted: the
    reply's base taken and listed, or the description's stand kept and the
    base not listed.  ``interpret`` itself is held to I12 further down.)"""
    baseline = baseline_recipe(description, analysis)
    kit.check_result(result, text[:MAX_RESPONSE_CHARS], baseline, analysis)  # R7
    if "base" in expected and kit.stand_asked_for(description) is not None and "base" not in result.used_fields:
        expected = {field: value for field, value in expected.items() if field != "base"}
    assert result.used_fields == tuple(field for field in FIELDS if field in expected), f"R4: {text!r}"
    for field in FIELDS:
        wanted = expected[field] if field in expected else getattr(baseline, field)
        assert getattr(result.recipe, field) == wanted, f"{field}: {text!r}"
    assert result.source is (RecipeSource.MODEL if expected else RecipeSource.BASELINE)


@pytest.mark.parametrize("format_name", sorted(FORMATS))
def test_bulk_replies_written_in_every_format_are_read_exactly(kit, region_maps, format_name):
    fake = make_fake("replies", format_name)
    names = make_fake("reply-names", format_name, locale=LOCALES[sorted(FORMATS).index(format_name) % len(LOCALES)])
    used_any = 0
    for index in range(40):
        analysis = region_maps[index % len(region_maps)]
        description = reply_description(fake, kit)
        document, asked = make_reply(fake, [r.id for r in analysis.regions], literal_base=format_name in LITERAL_FORMATS and index % 2 == 0)
        if index % 3 == 0 and format_name not in LITERAL_FORMATS:  # a subject in another language and script
            subject = label(f"{names.first_name()} {names.last_name()} {names.job()}", 80)
            for existing in [k for k in document if k.lower() == "subject"]:
                del document[existing]
            document["subject"] = subject
            asked["subject"] = subject
        # revision 3: no spinning of a drawing that is not round (R9); the main
        # body stays and stacked items are not the model's to place (R6)
        expected = kit.what_survives(asked, analysis)
        text = FORMATS[format_name](document, fake)

        result = parse_response(text, description, analysis)
        assert_reply_taken_over(kit, result, text, expected, description, analysis)
        assert result == parse_response(text, description, analysis), "R8"
        assert Recipe.model_validate_json(result.recipe.model_dump_json(indent=2)) == result.recipe
        used_any += bool(expected)
    assert used_any >= 30


# --------------------------------------------------------------------------
# The same reply through every model route
# --------------------------------------------------------------------------
class Canned:
    """A custom backend: any object with ``complete(prompt) -> str``."""

    def __init__(self, answer) -> None:
        self.answer, self.prompts = answer, []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return self.answer


def assert_same(kit, result, reference, description: str, analysis) -> None:
    """``result`` came out of ``interpret``, ``reference`` straight out of
    ``parse_response`` for the same reply: the same thing, apart from what
    ``interpret`` adds on top - the warning of I11 and the stand of I12 (and
    the route may add warnings of its own).  See ``kit.check_like_parse``."""
    assert isinstance(result, InterpretResult)
    kit.check_like_parse(result, reference, baseline_recipe(description, analysis), description, analysis)


def test_bulk_the_same_reply_through_every_model_route(kit, region_maps, tmp_path):
    fake = make_fake("routes")
    stands_kept = 0
    with kit.FakeServer() as server:
        for index in range(44):
            analysis = region_maps[index % len(region_maps)]
            description = reply_description(fake, kit)
            format_name = FILE_FORMATS[index % len(FILE_FORMATS)]
            document, asked = make_reply(fake, [r.id for r in analysis.regions], literal_base=format_name in LITERAL_FORMATS)
            expected = kit.what_survives(asked, analysis)  # R6, R9
            text = FORMATS[format_name](document, fake)
            model_name = f"{fake.word()}-{fake.random_int(1, 9)}:{fake.random_int(1, 70)}b"
            temperature = fake.random_int(0, 20) / 10
            send_image = index % 2 == 0
            questions = Questions.BASIC if index % 3 == 1 else Questions.FULL  # I10
            wanted_fields = {"style", "thickness", "base"} if questions is Questions.BASIC else set(FIELDS)

            # 0. straight into parse_response - the reference
            reference = parse_response(text, description, analysis)
            assert_reply_taken_over(kit, reference, text, expected, description, analysis)
            # revision 3.1: through every route below, a stand named in the
            # description is kept whatever base the reply names (I12)
            baseline = baseline_recipe(description, analysis)
            fields, verdict = kit.what_interpret_takes(asked, description, analysis)
            stands_kept += verdict == "kept"

            def assert_route(result) -> None:
                assert_same(kit, result, reference, description, analysis)
                kit.check_taken_over(result, fields, verdict, baseline)

            # 1. no model at all: the baseline, whatever a model would have said
            for nothing in (None, ModelConfig()):
                plain = interpret(description, analysis, nothing)
                assert plain.recipe == baseline_recipe(description, analysis)
                assert plain.source is RecipeSource.BASELINE and plain.raw_response is None

            # 2. read from a file (path given as a Path and as text)
            path = tmp_path / f"reply {index}.txt"
            path.write_bytes(text.encode("utf-8"))
            for response_file in (path, str(path)):
                config = ModelConfig(kind="file", response_file=response_file, on_failure="raise")
                assert_route(interpret(description, analysis, config))
            assert path.read_bytes() == text.encode("utf-8"), "the response file must not be changed"

            # 3. a fake Ollama server (every third time with "think" switched on)
            think = index % 3 == 0
            server.reset([kit.ollama_answer(text)])
            config = ModelConfig(
                kind="ollama", model=model_name, url=server.url, send_image=send_image,
                temperature=temperature, timeout_s=30, on_failure="raise", think=think, questions=questions,
            )  # fmt: skip
            assert_route(interpret(description, analysis, config))
            assert [(r.method, r.path) for r in server.requests] == [("POST", "/api/chat")], "I3"
            assert server.requests[0].json["model"] == model_name
            assert server.requests[0].json["think"] is think, "I3: think exactly as configured"
            asked_bundle = build_prompt(description, analysis, send_image, questions)
            assert server.requests[0].json["format"] == asked_bundle.json_schema, "I10: the schema of the configured question"
            assert set(server.requests[0].json["format"]["properties"]) == wanted_fields, "I10"
            assert server.requests[0].json["messages"][1]["content"] == asked_bundle.user, "I10: the configured question"

            # 4. a fake OpenAI-compatible server (the "think" switch means nothing to it)
            server.reset([kit.openai_answer(text)])
            config = ModelConfig(
                kind="openai", model=model_name, url=server.url + ("/v1" if index % 4 == 0 else ""), send_image=send_image,
                temperature=temperature, timeout_s=30, on_failure="raise", think=think, questions=questions,
            )  # fmt: skip
            assert_route(interpret(description, analysis, config))
            assert [(r.method, r.path) for r in server.requests] == [("POST", "/v1/chat/completions")], "I4"
            assert server.requests[0].json["model"] == model_name
            schema = server.requests[0].json["response_format"]["json_schema"]["schema"]
            assert schema == asked_bundle.json_schema and set(schema["properties"]) == wanted_fields, "I10"

            # 5. a custom backend
            backend = Canned(text)
            assert_route(interpret(description, analysis, backend))
            assert len(backend.prompts) == 1, "I5: the backend is asked exactly once"
            assert backend.prompts[0] == build_prompt(description, analysis, True), "I5, I10: the full question with the picture"
            assert set(backend.prompts[0].json_schema["properties"]) == set(FIELDS), "I10"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f"reply {i}.txt" for i in range(44))
    assert stands_kept >= 3, "some of the made-up replies should name another base than the description"


# --------------------------------------------------------------------------
# Replies that are no recipe at all
# --------------------------------------------------------------------------
def junk_reply(fake: Faker, index: int) -> str:
    kind = index % 12
    if kind == 0:
        return fake.paragraph(nb_sentences=5)
    if kind == 1:
        return fake.text(max_nb_chars=400)
    if kind == 2:
        return fake.json(num_rows=3)  # a JSON list of people, not a recipe
    if kind == 3:
        return fake.csv(header=("name", "email"), data_columns=("{{name}}", "{{email}}"), num_rows=5)
    if kind == 4:
        return fake.tsv(data_columns=("{{name}}", "{{address}}"), num_rows=3)
    if kind == 5:
        return fake.binary(length=200).decode("latin-1")
    if kind == 6:
        return fake.pystr(min_chars=0, max_chars=300)
    if kind == 7:
        return f"{fake.uri()} {fake.user_agent()} {fake.file_path()}"
    if kind == 8:
        return fake.address()
    if kind == 9:
        return json.dumps(fake.pydict(nb_elements=5, value_types=[str, int, bool]))
    if kind == 10:
        return "".join(fake.random_elements(list('{}[]",:` \n') + ["```json", "<think>", "style", "parts"], length=80))
    return f"I am sorry, {fake.first_name()}. {fake.sentence()} ```{fake.word()}```"


def test_bulk_replies_that_are_no_recipe_still_give_a_usable_recipe(kit, region_maps):
    count = 0
    for locale in LOCALES:
        fake = make_fake("junk", locale=locale)
        for index in range(48):
            text = junk_reply(fake, index)
            analysis = region_maps[count % len(region_maps)]
            description = reply_description(fake, kit)
            baseline = baseline_recipe(description, analysis)

            result = parse_response(text, description, analysis)
            kit.check_result(result, text[:MAX_RESPONSE_CHARS], baseline, analysis)  # R1, R7
            if "{" not in text:  # R2: nothing that could be an answer
                assert result.recipe == baseline
                assert result.source is RecipeSource.BASELINE and result.used_fields == ()
                assert result.warnings, "R2: no answer found must be said in a warning"
            if index % 12 == 2:  # the list of people: an object, but none of its keys is a recipe field
                assert result.recipe == baseline and result.used_fields == ()
            if count % 3 == 0:
                assert result == parse_response(text, description, analysis), "R8"
            if count % 4 == 0:  # I8: nonsense from a model is not a failure
                assert_same(kit, interpret(description, analysis, Canned(text)), result, description, analysis)
            count += 1
    assert count == 288


# --------------------------------------------------------------------------
# Models that cannot be used
# --------------------------------------------------------------------------
def test_bulk_models_that_cannot_be_used_fall_back_or_raise(kit, region_maps, tmp_path):
    fake = make_fake("failures")
    with kit.FakeServer() as server:
        for index in range(36):
            analysis = region_maps[index % len(region_maps)]
            description = reply_description(fake, kit)
            baseline = baseline_recipe(description, analysis)
            kind = index % 4
            if kind == 0:  # a response file that is not there
                settings = dict(kind="file", response_file=tmp_path / f"{fake.word()}-{index}" / "reply.txt")
            elif kind == 1:  # a server that answers with an error page
                server.reset([{"status": fake.random_element([500, 502, 503]), "body": fake.sentence(), "content_type": "text/plain"}])
                settings = dict(kind="ollama", model=fake.word(), url=server.url, timeout_s=30)
            elif kind == 2:  # a server that answers something that is not a chat reply
                server.reset([{"status": 200, "body": {"name": fake.name(), "address": fake.address()}}])
                settings = dict(kind="openai", model=fake.word(), url=server.url, timeout_s=30)
            else:  # a server whose answer is not even JSON
                server.reset([{"status": 200, "body": fake.paragraph(), "content_type": "text/html"}])
                settings = dict(kind=fake.random_element(["ollama", "openai"]), model=fake.word(), url=server.url, timeout_s=30)

            result = interpret(description, analysis, ModelConfig(on_failure="fallback", **settings))
            kit.check_result(result, None, baseline, analysis)
            assert result.recipe == baseline, "I7"
            assert result.source is RecipeSource.BASELINE and result.used_fields == ()
            assert any(w.startswith(MODEL_UNAVAILABLE_PREFIX) for w in result.warnings), f"I7: {result.warnings}"

            with pytest.raises(ModelUnavailableError) as caught:
                interpret(description, analysis, ModelConfig(on_failure="raise", **settings))
            assert str(caught.value).strip()
    assert list(tmp_path.iterdir()) == [], "nothing may be written while failing"


# --------------------------------------------------------------------------
# Access tokens
# --------------------------------------------------------------------------
def test_bulk_access_tokens_are_sent_but_never_shown(kit, monkeypatch):
    fake = make_fake("tokens")
    analysis = kit.dragon()
    description = "a happy dragon"
    reply = json.dumps({"style": "pawn", "base": "square"})
    with kit.FakeServer() as server:
        for index in range(32):
            token = [
                fake.sha256(),
                fake.uuid4(),
                "sk-" + fake.password(length=40, special_chars=False),
                fake.password(length=24),
            ][index % 4]
            name = f"S2P_BULK_TEST_KEY_{index}"
            monkeypatch.setenv(name, token)
            failing = index % 3 == 2
            server.reset([{"status": 503, "body": {"error": "busy"}}] if failing else [kit.openai_answer(reply)])
            settings = dict(kind="openai", model="m", url=server.url, api_key_env=name, timeout_s=30)

            result = interpret(description, analysis, ModelConfig(**settings))
            assert server.requests, "no request reached the server"
            for request in server.requests:
                assert request.headers.get("authorization") == f"Bearer {token}", "I4"
            said = [result.model_dump_json(), repr(result), *result.warnings]
            if failing:
                assert result.raw_response is None
                with pytest.raises(ModelUnavailableError) as caught:
                    interpret(description, analysis, ModelConfig(on_failure="raise", **settings))
                said += [str(caught.value), repr(caught.value), *(str(arg) for arg in caught.value.args)]
            else:
                assert result.recipe.style is Style.PAWN and result.recipe.base is BaseShape.SQUARE
            for piece in said:
                assert token not in piece, "I9: the access token must never be shown"
            monkeypatch.delenv(name)


# --------------------------------------------------------------------------
# Settings in every format
# --------------------------------------------------------------------------
def test_bulk_model_settings_as_keywords_dict_and_json(tmp_path):
    fake = make_fake("settings")
    kinds = set()
    for index in range(200):
        kind = fake.random_element(["none", "file", "ollama", "openai"])
        settings: dict = {
            "kind": kind,
            "send_image": fake.boolean(),
            "temperature": fake.random_int(0, 200) / 100,
            "timeout_s": fake.random_int(1, 3600),
            "on_failure": fake.random_element(["fallback", "raise"]),
        }
        if fake.boolean(chance_of_getting_true=70):
            settings["think"] = fake.boolean()
        if kind in ("ollama", "openai"):
            settings["model"] = f"{fake.word()}{fake.random_int(1, 9)}:{fake.random_int(1, 70)}b"
            port = fake.port_number()
            settings["url"] = fake.random_element(
                [
                    None,
                    f"http://{fake.hostname()}:{port}",
                    f"https://{fake.ipv4()}:{port}/v1",
                    f"http://[{fake.ipv6()}]:{port}/",
                    fake.url(),
                ]
            )
        if kind == "openai" and fake.boolean():
            settings["api_key_env"] = "KEY_" + re.sub(r"[^A-Z_]", "", "_".join(fake.words(nb=2)).upper())
        if kind == "file":
            settings["response_file"] = str(tmp_path / fake.file_name(extension="txt"))

        config = ModelConfig(**settings)
        assert config.kind.value == kind
        assert config.think is settings.get("think", False)
        assert ModelConfig.model_validate(settings) == config
        assert ModelConfig.model_validate_json(json.dumps(settings)) == config
        assert ModelConfig.model_validate_json(config.model_dump_json()) == config
        assert ModelConfig.model_validate(config.model_dump()) == config
        kinds.add(kind)
    assert kinds == {"none", "file", "ollama", "openai"}
    assert list(tmp_path.iterdir()) == [], "describing a response file must not create it"


# --------------------------------------------------------------------------
# Revision 2: drawings with outlines
# --------------------------------------------------------------------------
HINT_COLOURS = ("red", "green", "blue", "yellow", "black", "white", "orange", "purple", "pink", "brown", "grey", "dark")
HINT_THINGS = ("wings", "tail", "hat", "eyes", "feet", "outline", "lines", "cape", "horns", "stripes", "shield", "boots")


def hint_description(fake: Faker) -> str:
    """What people type about a drawing with line art: colour words next to
    things, the made-up colour names of Faker among them."""
    hints = []
    for _ in range(fake.random_int(1, 5)):
        colour = fake.random_element(HINT_COLOURS) if fake.boolean(chance_of_getting_true=75) else fake.safe_color_name()
        hints.append(f"{colour} {fake.random_element(HINT_THINGS)}")
    opening = fake.random_element(["a dragon with", "my knight has", "a robot,", "", "please make the"])
    glue = fake.random_element([", ", " and ", " "])
    return tidy(f"{opening} {glue.join(hints)}")


def test_bulk_prompts_for_drawings_with_outlines_say_inside_exactly_when_it_is_so(kit):
    fake = make_fake("inside")
    regions = inside_regions = ringed = outlined_solids = 0
    for seed in range(200):
        analysis = kit.random_nested_analysis(1000 + seed)
        description = hint_description(fake) if seed % 2 else natural_description(fake, seed)
        bundle = build_prompt(description, analysis, include_image=seed % 10 == 0)
        assert len(bundle.system) + len(bundle.user) <= MAX_PROMPT_CHARS, "P1"
        kit.check_inside_wording(bundle.user, analysis)
        for region in analysis.regions:
            regions += 1
            inside_regions += region.inside is not None
            ringed += region.inside is not None and region.inside != region.enclosed_by
            outlined_solids += (
                region.kind is not RegionKind.OUTLINE and region.enclosed_by is not None and region.inside is None
            )
    # the made-up drawings really contain what this test is about
    assert regions > 1000 and inside_regions > 200 and ringed > 100 and outlined_solids > 15


def test_bulk_colour_hints_on_drawings_with_outlines_never_take_a_stroke(kit):
    fake = make_fake("strokes")
    drawings = [kit.outlined(), kit.red_lines(), kit.colour_kinds(), kit.eyes_grid(), kit.dragon()]
    drawings += [kit.random_nested_analysis(2000 + seed) for seed in range(45)]
    strokes = 0
    for index in range(400):
        analysis = drawings[index % len(drawings)]
        description = hint_description(fake)
        recipe = baseline_recipe(description, analysis)
        kit.check_baseline(recipe, analysis)  # B7 (ids exist, none twice, no stroke, not every fill), B8
        outlines = {r.id for r in analysis.regions if r.kind is RegionKind.OUTLINE}
        claimed = {rid for part in recipe.parts for rid in part.regions}
        assert not outlines & claimed, f"B7: OUTLINE regions {sorted(outlines & claimed)} were made into parts ({description!r})"
        assert recipe.tuning == Tuning(), "B8"
        assert recipe == baseline_recipe(description, analysis), "B8"
        strokes += len(outlines)
    assert strokes > 800  # there was plenty of line art to leave alone

# --------------------------------------------------------------------------
# Revision 3: the short question, in bulk
# --------------------------------------------------------------------------
def test_bulk_short_questions_in_six_languages(kit, region_maps):
    """240 made-up descriptions in six languages, asked the short way (P6):
    three required answers, the description word for word, no line per
    region, and short - whatever the drawing."""
    count = 0
    for locale in LOCALES:
        fake = make_fake("short questions", locale=locale)
        for index in range(40):
            description = natural_description(fake, index)
            analysis = region_maps[count % len(region_maps)]
            include_image = count % 6 == 0
            bundle = build_prompt(description, analysis, include_image, "basic" if count % 2 else Questions.BASIC)

            assert isinstance(bundle, PromptBundle)
            shown = description[:MAX_DESCRIPTION_CHARS].rstrip()
            assert shown in bundle.user, f"P6: the description is not in the user text word for word ({locale})"
            if len(shown) >= 25:
                assert shown not in bundle.system, "the description must not be in the system text"
            budget = BASIC_PROMPT_CHARS + len(description[:MAX_DESCRIPTION_CHARS])
            assert len(bundle.system) + len(bundle.user) <= budget, f"P6 ({locale}, {len(analysis.regions)} regions)"
            for region in analysis.regions:
                assert not re.findall(rf"^{region.id}:", bundle.user, flags=re.MULTILINE), f"P6: a line for region {region.id}"
            schema = bundle.json_schema
            assert schema["type"] == "object" and set(schema["properties"]) == {"style", "thickness", "base"}
            assert sorted(schema["required"]) == ["base", "style", "thickness"]
            json.dumps(schema)
            if include_image:
                assert isinstance(bundle.image_png, bytes) and bundle.image_png[:8] == PNG_SIGNATURE, "P4"
                picture = Image.open(io.BytesIO(bundle.image_png))
                picture.load()
                assert max(picture.size) <= 512, "P4"
            else:
                assert bundle.image_png is None, "P4"
            if count % 4 == 0:
                assert build_prompt(description, analysis, include_image, Questions.BASIC) == bundle, "P5"
            count += 1
    assert count == 240


# --------------------------------------------------------------------------
# Revision 3: replies that would wreck the drawing
# --------------------------------------------------------------------------
def test_bulk_replies_never_spin_a_lopsided_drawing_nor_take_the_body_or_the_items(kit, region_maps):
    """300 made-up replies that all ask for the two things the module must
    refuse - a pawn, and parts that swallow the main body and every stacked
    item - written in every format, for drawings of every kind."""
    fake = make_fake("fidelity")
    rnd = fake.random
    format_names = sorted(FILE_FORMATS)
    spun = not_spun = body_kept = body_dropped = items_dropped = 0
    for index in range(300):
        analysis = region_maps[index % len(region_maps)]
        description = reply_description(fake, kit)
        body, items = kit.main_body(analysis), sorted(kit.item_ids(analysis))
        others = [r.id for r in analysis.regions if r.id != body and r.id not in items]
        chosen = ([body] if body is not None else []) + items[:4] + rnd.sample(others, min(len(others), rnd.randint(0, 3)))
        rnd.shuffle(chosen)

        document: dict = {"style": spell(fake, rnd.choice(["pawn", "lathe", "chess", "turned", "peg"]))}
        asked: dict = {"style": Style.PAWN}
        entries, parts = [], []
        while chosen:
            take = rnd.randint(1, min(3, len(chosen)))
            group, chosen = sorted(chosen[:take]), chosen[take:]
            build_text, build = pick_word(fake, "build")
            name = label(rnd.choice(PART_NAMES), 40)
            entries.append({"name": name, "regions": [str(rid) if rnd.random() < 0.3 else rid for rid in group], "build": build_text})
            parts.append(Part(name=name, regions=tuple(group), build=build))
        document["parts"] = entries
        asked["parts"] = tuple(parts)
        if rnd.random() < 0.5:
            text_word, member = pick_word(fake, "thickness")
            document["thickness"] = text_word
            asked["thickness"] = member

        expected = kit.what_survives(asked, analysis)
        text = FORMATS[format_names[index % len(format_names)]](document, fake)
        result = parse_response(text, description, analysis)
        assert_reply_taken_over(kit, result, text, expected, description, analysis)

        can_spin = kit.spinnable(analysis)
        spun += can_spin
        not_spun += not can_spin
        assert (result.recipe.style is Style.PAWN) is (can_spin or baseline_recipe(description, analysis).style is Style.PAWN)
        kept = {rid for part in result.recipe.parts for rid in part.regions}
        assert not kept & set(items), "R6: a stacked item ended up in a part"
        items_dropped += bool(items)
        if body is not None:
            # (R11, revision 3.1: a part the reply wants to skip is read as a PAINT part)
            painted = any(body in part.regions for part in parts if part.build in (Build.PAINT, Build.SKIP))
            assert (body in kept) is painted, "R6: the main body may be in a PAINT part and nowhere else"
            body_kept += painted
            body_dropped += not painted
    assert spun >= 80 and not_spun >= 80
    assert body_kept >= 20 and body_dropped >= 150 and items_dropped >= 60


# --------------------------------------------------------------------------
# Revision 3.1: the player's own words (I11, I12)
# --------------------------------------------------------------------------
def test_bulk_pawn_words_that_could_not_be_followed_are_reported(kit, region_maps, tmp_path):
    """400 made-up descriptions around the keyword rules, for drawings that
    can and cannot be spun - with nobody to ask, with a model that answers
    and with a model that cannot be used: a warning has the word "spun"
    whenever a pawn word was typed for a drawing that cannot be spun, and
    never for a drawing that can."""
    fake = make_fake("spun")
    rnd = fake.random
    reported = followed = 0
    routes = Counter()
    for index in range(400):
        analysis = region_maps[index % len(region_maps)]
        can_spin = kit.spinnable(analysis)
        description, _ = keyword_description(fake, kit, can_spin)
        baseline = baseline_recipe(description, analysis)
        typed = keyword_description_has_pawn_word(description)
        assert kit.says_pawn(description) is typed  # the two yardsticks of the tests agree

        route = rnd.choice(["nobody", "nobody", "switched off", "answers", "answers", "missing file", "backend fails"])
        if route == "nobody":
            result = interpret(description, analysis)
        elif route == "switched off":
            result = interpret(description, analysis, ModelConfig(kind="none", questions=rnd.choice(["full", "basic"])))
        elif route == "answers":
            document, asked = make_reply(fake, [r.id for r in analysis.regions])
            text = json.dumps(document)
            result = interpret(description, analysis, Canned(text))
            kit.check_result(result, text, baseline, analysis)
            fields, verdict = kit.what_interpret_takes(asked, description, analysis)
            kit.check_taken_over(result, fields, verdict, baseline)  # R4, R6, R9, I12
        elif route == "missing file":
            config = ModelConfig(kind="file", response_file=tmp_path / f"missing {index}.txt", questions=rnd.choice(["full", "basic"]))
            result = interpret(description, analysis, config)
        else:

            class Broken:
                def complete(self, prompt):
                    raise RuntimeError(fake.sentence())

            result = interpret(description, analysis, Broken())
        if route != "answers":
            kit.check_result(result, None, baseline, analysis)
            assert result.recipe == baseline and result.source is RecipeSource.BASELINE
        if route in ("missing file", "backend fails"):
            assert any(w.startswith(MODEL_UNAVAILABLE_PREFIX) for w in result.warnings), f"I7: {result.warnings}"

        where = f"{description!r} ({route}; symmetry {analysis.symmetry:.3f}, row solidity {analysis.row_solidity:.3f})"
        if typed and not can_spin:
            assert kit.spun_warnings(result), f'I11: no warning has the word "spun" - {where}: {result.warnings}'
            reported += 1
            routes[route] += 1
        if can_spin:
            assert not kit.spun_warnings(result), f"I11: nothing to report - {where}: {result.warnings}"
            followed += typed
    assert reported >= 60 and followed >= 60, "both sides of the spin guard should be well covered"
    assert len(routes) == 5 and min(routes.values()) >= 5, f"every route should have had words to report: {dict(routes)}"
    assert list(tmp_path.iterdir()) == []


def test_bulk_a_stand_named_by_the_player_comes_first(kit, region_maps, tmp_path):
    """180 made-up replies to made-up descriptions, most of which name a
    stand - through a custom backend, a file and both kinds of server asked
    the short question: the stand that was typed is the recipe's, a reply
    naming another base loses just that (with a warning), a reply naming the
    same base changes nothing, and everything else is taken over."""
    fake = make_fake("stands")
    rnd = fake.random
    verdicts, routes = Counter(), Counter()
    path = tmp_path / "reply.txt"
    with kit.FakeServer() as server:
        for index in range(180):
            analysis = region_maps[index % len(region_maps)]
            description, wanted = keyword_description(fake, kit, kit.spinnable(analysis))
            baseline = baseline_recipe(description, analysis)
            stand = kit.stand_asked_for(description)
            assert stand is None or stand is wanted[2] is baseline.base  # B5, and the yardsticks of the tests agree

            document, asked = make_reply(fake, [r.id for r in analysis.regions], literal_base=index % 6 == 0)
            if "base" not in asked and rnd.random() < 0.6:
                written, member = pick_word(fake, "base")
                document["base"] = written
                asked["base"] = member
            silent = {key: value for key, value in document.items() if key.lower() != "base"}
            sloppy = index % 5 == 2
            fields, verdict = kit.what_interpret_takes(asked, description, analysis)
            # mostly a custom backend; every tenth reply comes from a server, every twentieth from a file
            route = {3: "ollama", 13: "openai", 7: "file"}.get(index % 20, "custom")

            def ask(text: str):
                if route == "custom":
                    return interpret(description, analysis, Canned(text))
                questions = rnd.choice(["full", "basic", "basic"])
                if route == "file":
                    path.write_text(text, encoding="utf-8", newline="")
                    return interpret(description, analysis, ModelConfig(kind="file", response_file=path, questions=questions))
                answer = kit.ollama_answer(text) if route == "ollama" else kit.openai_answer(text)
                server.reset([answer])
                config = ModelConfig(kind=route, model="m", url=server.url, timeout_s=30, on_failure="raise", questions=questions, send_image=False)
                result = interpret(description, analysis, config)
                assert len(server.requests) == 1
                return result

            text = write(document, python=sloppy, trailing=sloppy)
            result = ask(text)
            where = f"{description!r} ({route}), reply {text!r}"
            kit.check_result(result, text, baseline, analysis)
            kit.check_taken_over(result, fields, verdict, baseline)
            assert_same(kit, result, parse_response(text, description, analysis), description, analysis)
            if stand is not None:
                assert result.recipe.base is stand, f"I12: {where}"
            if verdict != "as said":
                plain = ask(write(silent, python=sloppy, trailing=sloppy))
                assert result.recipe == plain.recipe, f"I12: the rest of the reply is still used - {where}"
                if verdict == "kept":
                    assert result.used_fields == plain.used_fields, where
                    assert set(result.warnings) - set(plain.warnings), f"I12: no warning says that the description's own words were kept - {where}"
                elif silent:  # (a reply of the base alone has nothing to be compared with)
                    assert sorted(result.warnings) == sorted(plain.warnings), f"I12: the same base earns no warning - {where}"
            verdicts[verdict] += 1
            routes[route] += verdict == "kept"
    assert verdicts["kept"] >= 45 and verdicts["same"] >= 18 and verdicts["as said"] >= 30, dict(verdicts)
    assert len(routes) == 4 and min(routes.values()) >= 2, f"every route should have kept some stands: {dict(routes)}"


# --------------------------------------------------------------------------
# Revision 3.1: answers that were cut off (R10), parts a model wants to leave out (R11)
# --------------------------------------------------------------------------
def test_bulk_answers_that_were_cut_off_are_used_as_far_as_they_were_finished(kit, region_maps):
    """480 made-up answers in six languages, each cut at a made-up place (and
    once more right where one of its members ends): what the model had
    finished is used exactly as if it had been the whole reply, with one
    "cut off" warning; an answer that arrived whole is never called cut off."""
    layouts = sorted(kit.LAYOUTS)
    before = ["", "", "```json\n", "```\n", "<think>hm, {\"style\": \"token\"} perhaps</think>\n"]
    kinds = Counter()
    count = 0
    for locale in LOCALES:
        fake = make_fake("cut off", locale=locale)
        rnd = fake.random
        for index in range(80):
            analysis = region_maps[count % len(region_maps)]
            description = reply_description(fake, kit)
            baseline = baseline_recipe(description, analysis)
            document, _ = make_reply(fake, [r.id for r in analysis.regions], literal_base=index % 4 == 0)
            if index % 3 == 0:
                document["subject"] = label(f"{fake.first_name()} {fake.last_name()} {fake.job()}", 80)
            members = [(key.lower(), value) for key, value in document.items()]
            if index % 5 == 0:
                members.insert(rnd.randint(0, len(members)), ("confidence", rnd.randint(0, 99)))
            answer = kit.write_answer(members, layouts[count % len(layouts)], python=index % 7 == 0)
            if index % 4 == 1:
                prefix = prose(fake) + "\n"
            else:
                prefix = before[count % len(before)]

            def read(text: str, said: str, drawing):
                if count % 10 == 0:  # every tenth answer comes from a model (I8, I10)
                    return interpret(said, drawing, Canned(text))
                return parse_response(text, said, drawing)

            cuts = [rnd.randint(0, len(answer.text)), len(answer.text)]
            ends = sorted({member.end for member in answer.members} | {end for member in answer.members if member.items for _, end in member.items})
            if ends:
                cuts.append(rnd.choice(ends) + rnd.choice([0, 0, 1, -1]))
            for cut in cuts:
                kinds[kit.check_cut(read, answer, max(0, cut), description, analysis, baseline, prefix)] += 1
            count += 1
    assert count == 480
    assert kinds["complete"] >= 480 and kinds["used"] >= 400 and kinds["nothing finished"] >= 25 and kinds["nested"] >= 40, dict(kinds)


def test_bulk_parts_a_model_wants_to_leave_out_stay_as_colour(kit, region_maps):
    """300 made-up replies whose parts ask, in every spelling, to skip
    something the player drew: every such part comes back as a PAINT part
    with its regions - the main body included - and a warning says so."""
    fake = make_fake("left out")
    rnd = fake.random
    skip_words = ["skip"] + sorted(word for word, member in BUILD_SYNONYMS.items() if member is Build.SKIP)
    assert len(skip_words) == 5
    with_body = 0
    for index in range(300):
        analysis = region_maps[index % len(region_maps)]
        description = reply_description(fake, kit)
        baseline = baseline_recipe(description, analysis)
        body = kit.main_body(analysis)
        own = [r.id for r in analysis.regions if r.layer == 0]  # the model may not place stacked items at all (R6)
        if not own:
            continue
        chosen = rnd.sample(own, rnd.randint(1, min(len(own), 6)))
        if body is not None and body not in chosen and rnd.random() < 0.5:
            chosen.append(body)
        rnd.shuffle(chosen)
        skipped, painted, expected = [], [], []
        while chosen:
            take = rnd.randint(1, min(3, len(chosen)))
            group, chosen = sorted(chosen[:take]), chosen[take:]
            name = label(rnd.choice(PART_NAMES), 40)
            item = {"name": name, "regions": [str(rid) if rnd.random() < 0.3 else rid for rid in group]}
            if rnd.random() < 0.7:  # a part the model wants to leave out
                skipped.append(dict(item, build=spell(fake, rnd.choice(skip_words))))
                painted.append(dict(item, build="paint"))
                expected.append((name, tuple(group), Build.PAINT))
            else:
                word, build = pick_word(fake, "build")
                while build is Build.SKIP:  # a part the model wants built - any way but left out
                    word, build = pick_word(fake, "build")
                skipped.append(dict(item, build=word))
                painted.append(dict(item, build=word))
                group = [rid for rid in group if rid != body or build is Build.PAINT]  # R6: the main body stays
                if group:
                    expected.append((name, tuple(group), build))
        if not any(item["build"] == "paint" and other["build"] != "paint" for item, other in zip(painted, skipped)):
            continue
        format_name = FILE_FORMATS[index % len(FILE_FORMATS)]
        text = FORMATS[format_name]({"parts": skipped}, fake)
        twin = FORMATS[format_name]({"parts": painted}, make_fake("left out twin", index))
        if index % 10 == 0:
            result = interpret(description, analysis, Canned(text))
            wanted = interpret(description, analysis, Canned(twin))
        else:
            result = parse_response(text, description, analysis)
            wanted = parse_response(twin, description, analysis)
        kit.check_result(result, text, baseline, analysis)
        assert [(part.name, tuple(sorted(part.regions)), part.build) for part in result.recipe.parts] == expected, f"R11: {text!r}"
        assert result.recipe == wanted.recipe
        assert result.used_fields == ("parts",)
        assert len(result.warnings) > len(wanted.warnings), f"R11: no warning says that the model wanted to leave something out: {result.warnings}"
        with_body += body is not None and any(body in regions for _, regions, _ in expected)
    assert with_body >= 60, "the main body should often have been among the parts to be left out"


# --------------------------------------------------------------------------
# The made-up data themselves
# --------------------------------------------------------------------------
def test_bulk_data_are_the_same_on_every_run(kit):
    def corpus() -> list[str]:
        out = []
        for locale in LOCALES:
            fake = make_fake("repeat", locale=locale)
            out += [natural_description(fake, index) for index in range(10)]
        fake = make_fake("repeat")
        out += [keyword_description(fake, kit)[0] for _ in range(20)]
        for format_name in sorted(FORMATS):
            document, _ = make_reply(fake, list(range(1, 9)))
            out.append(FORMATS[format_name](document, fake))
        out += [junk_reply(fake, index) for index in range(24)]
        return out

    first, second = corpus(), corpus()
    assert first == second
    assert len(set(first)) > 90, "the made-up data should be varied"
