"""The no-AI recipe: keyword rules applied to the description (private).

Rules B1-B6 of the contract are fixed word lists (they live in the contract).
B7, the optional extra, is a modest "colour word + part word" rule:
"red wings" turns the red areas of the sketch into thin wings behind the body.
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

from contracts.interpret import (
    DISC_BASE_PHRASES,
    NO_BASE_PHRASES,
    PAWN_WORDS,
    ROUND_WORDS,
    SQUARE_BASE_PHRASES,
    THIN_WORDS,
    TOKEN_WORDS,
)
from contracts.recipe import BackMode, BaseShape, Build, Layer, Part, Recipe, Style, Thickness
from contracts.sketch import RegionKind

from ._regions import RegionFacts

__all__ = ["baseline"]

SUBJECT_CHARS = 80


def _appears(phrases: Iterable[str]) -> re.Pattern[str]:
    """A pattern that finds any of the words / phrases as whole words,
    ignoring case, each word optionally with a plural "s", the words of a
    phrase separated by blanks."""
    alternatives = [
        r"\s+".join(re.escape(word) + "s?" for word in phrase.split()) for phrase in phrases
    ]
    return re.compile(r"\b(?:" + "|".join(alternatives) + r")\b", re.IGNORECASE)


_PAWN = _appears(PAWN_WORDS)
_TOKEN = _appears(TOKEN_WORDS)
_ROUND = _appears(ROUND_WORDS)
_THIN = _appears(THIN_WORDS)
_NO_BASE = _appears(NO_BASE_PHRASES)
_SQUARE_BASE = _appears(SQUARE_BASE_PHRASES)
_DISC_BASE = _appears(DISC_BASE_PHRASES)


# --------------------------------------------------------------------------
# B7: colour hints
# --------------------------------------------------------------------------
# colour word in the description -> colour families (see _regions.name_color)
_COLOR_WORDS: dict[str, frozenset[str]] = {
    "red": frozenset({"red"}),
    "crimson": frozenset({"red"}),
    "scarlet": frozenset({"red"}),
    "orange": frozenset({"orange"}),
    "yellow": frozenset({"yellow"}),
    "gold": frozenset({"yellow", "orange"}),
    "golden": frozenset({"yellow", "orange"}),
    "green": frozenset({"green", "olive"}),
    "olive": frozenset({"olive"}),
    "teal": frozenset({"teal"}),
    "cyan": frozenset({"teal"}),
    "turquoise": frozenset({"teal"}),
    "blue": frozenset({"blue", "teal"}),
    "navy": frozenset({"blue"}),
    "purple": frozenset({"purple"}),
    "violet": frozenset({"purple"}),
    "pink": frozenset({"pink"}),
    "magenta": frozenset({"pink"}),
    "brown": frozenset({"brown"}),
    "tan": frozenset({"beige", "brown"}),
    "beige": frozenset({"beige"}),
    "black": frozenset({"black"}),
    "white": frozenset({"white"}),
    "grey": frozenset({"grey"}),
    "gray": frozenset({"grey"}),
    "silver": frozenset({"grey"}),
}

# part word -> how such a part is built
_PART_KINDS: tuple[tuple[tuple[str, ...], Build, Thickness, Layer], ...] = (
    (("wing", "cape", "cloak", "tail", "fin", "flag", "banner", "sail"), Build.INFLATE, Thickness.THIN, Layer.BACK),
    (("sword", "staff", "spear", "wand", "axe", "stick", "pole"), Build.INFLATE, Thickness.THIN, Layer.MIDDLE),
    (("shield", "book", "sign"), Build.SLAB, Thickness.FLAT, Layer.FRONT),
    (("hat", "helmet"), Build.INFLATE, Thickness.NORMAL, Layer.MIDDLE),
)
_PART_WORDS: dict[str, tuple[Build, Thickness, Layer]] = {
    word: (build, thickness, layer)
    for words, build, thickness, layer in _PART_KINDS
    for word in words
}

# words that end the link between a colour and a part: in "a green dragon
# with wings" the wings are not said to be green
_BREAKERS = frozenset(
    "with and or but has have having holding holds carrying carries wearing wears "
    "on in of at by to from for a an the his her its their is are that which "
    "behind under over plus no not without".split()
)
_NEGATIONS = frozenset({"no", "not", "without"})
_MAX_WORDS_BETWEEN = 2

_WORD_OR_MARK = re.compile(r"[^\W\d_]+|\S")


def _hinted_parts(description: str, facts: Sequence[RegionFacts]) -> tuple[Part, ...]:
    """Parts from "<colour> <part>" phrases such as "red wings".

    Only FILL regions other than the main body (the largest FILL region) are
    ever claimed - plus small enclosed details for things held in front - so
    a region is never claimed twice and never every FILL region.
    """
    fills = [fact for fact in facts if fact.kind is RegionKind.FILL]
    if not fills:
        return ()
    body = min(fills, key=lambda fact: (-fact.area_px, fact.id)).id

    tokens = _WORD_OR_MARK.findall(description.lower())
    claimed: set[int] = set()
    parts: list[Part] = []
    for index, token in enumerate(tokens):
        how = _PART_WORDS.get(token)
        if how is None and token.endswith("s"):
            how = _PART_WORDS.get(token[:-1])
        if how is None:
            continue
        build, thickness, layer = how

        # look back for the colour this part is said to have
        families: frozenset[str] | None = None
        words_between = 0
        back = index - 1
        while back >= 0:
            word = tokens[back]
            if word in _COLOR_WORDS:
                negated = back > 0 and tokens[back - 1] in _NEGATIONS
                families = None if negated else _COLOR_WORDS[word]
                break
            if word == "-":  # "blood-red wings"
                back -= 1
                continue
            if word in _BREAKERS or not word.isalpha():
                break
            words_between += 1
            if words_between > _MAX_WORDS_BETWEEN:
                break
            back -= 1
        if families is None:
            continue

        kinds = {RegionKind.FILL}
        if layer is Layer.FRONT:
            kinds.add(RegionKind.DETAIL)  # a shield drawn on the chest
        ids = tuple(
            fact.id
            for fact in facts
            if fact.id != body
            and fact.id not in claimed
            and fact.kind in kinds
            and fact.color_family in families
        )
        if ids:
            parts.append(Part(name=token[:40], regions=ids, build=build, thickness=thickness, layer=layer))
            claimed.update(ids)
    return tuple(parts)


# --------------------------------------------------------------------------
def baseline(description: str, facts: Sequence[RegionFacts]) -> Recipe:
    """Apply rules B1-B8 to an already cleaned description."""
    if _PAWN.search(description):
        style, thickness, base, back = Style.PAWN, Thickness.ROUND, BaseShape.NONE, BackMode.MIRROR
    elif _TOKEN.search(description):
        style, thickness, base, back = Style.TOKEN, Thickness.FLAT, BaseShape.NONE, BackMode.MIRROR
    else:
        style, thickness, base, back = Style.FIGURE, Thickness.NORMAL, BaseShape.DISC, BackMode.PLAIN

    if _ROUND.search(description):
        thickness = Thickness.ROUND
    elif _THIN.search(description):
        thickness = Thickness.THIN

    if _NO_BASE.search(description):
        base = BaseShape.NONE
    elif _SQUARE_BASE.search(description):
        base = BaseShape.SQUARE
    elif _DISC_BASE.search(description):
        base = BaseShape.DISC

    return Recipe(
        subject=description[:SUBJECT_CHARS],
        style=style,
        thickness=thickness,
        base=base,
        back=back,
        parts=_hinted_parts(description, facts),
    )
