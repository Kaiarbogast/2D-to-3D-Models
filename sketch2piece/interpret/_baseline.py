"""The no-AI recipe: keyword rules applied to the description (private).

Rules B1-B6 of the contract are fixed word lists (they live in the contract).
B7, the optional extra, is a modest "colour word + part word" rule:
"red wings" turns the red areas of the sketch into thin wings behind the body.
B9 keeps the piece what the player drew: a "pawn" word only spins a drawing
that is symmetric and solid enough to survive being spun.
"""

from __future__ import annotations

import re
from typing import Iterable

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

from ._regions import Drawing, RegionFacts

__all__ = ["baseline", "pawn_word", "stated_stand"]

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

# rule B5, in its order: the first list with a phrase in the description wins
_STANDS = (
    (_NO_BASE, BaseShape.NONE),
    (_SQUARE_BASE, BaseShape.SQUARE),
    (_DISC_BASE, BaseShape.DISC),
)


def _as_typed(found: re.Match[str]) -> str:
    """The words a pattern found, as the player typed them, single-spaced."""
    return " ".join(found.group(0).split())


def pawn_word(description: str) -> str | None:
    """The first pawn word (rule B1) in an already cleaned description, as it
    was typed - or None when there is none.  Says nothing about whether the
    drawing can be spun."""
    found = _PAWN.search(description)
    return _as_typed(found) if found else None


def stated_stand(description: str) -> tuple[BaseShape, str] | None:
    """Rule B5: the stand an already cleaned description asks for in so many
    words ("no base", "square base", "round stand", ...).

    Returns ``(stand, the words that say so, as typed)`` - or None when the
    description says nothing about the stand.
    """
    for pattern, stand in _STANDS:
        found = pattern.search(description)
        if found:
            return stand, _as_typed(found)
    return None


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


def _may_be_part(fact: RegionFacts, in_front: bool) -> bool:
    """Whether a region can be (part of) a separately built part.

    Outline strokes never are, and neither are the regions of items stacked
    on the piece (items are placed by the game).  A part in front of the body
    may be any solid area, small details inside the body included.  A part
    beside or behind the body has to stick out of it: a FILL region that does
    not lie inside another region (a mark on the body cannot be behind the
    body).
    """
    if fact.kind is RegionKind.OUTLINE or fact.layer != 0:
        return False
    if in_front:
        return True
    return fact.kind is RegionKind.FILL and fact.inside is None


def _hinted_parts(description: str, drawing: Drawing) -> tuple[Part, ...]:
    """Parts from "<colour> <part>" phrases such as "red wings".

    Which regions of the named colour a part takes:

    * never the main body (the lowest-numbered FILL region of the piece's own
      drawing - its largest), so never every FILL region; never an OUTLINE
      region; never a region of an item stacked on the piece; never a region
      an earlier part took
    * things that stick out of the body (wings, tails, hats, swords): FILL
      regions that do not lie inside another region.  An outlined wing that
      reaches the paper is exactly that.
    * things held in front of the body (shield, book, sign): FILL regions and
      small details, also when they lie inside the body - a shield drawn on
      the chest.

    A drawing without a main body (nothing solid in the piece's own drawing)
    gets no such parts at all.
    """
    body = drawing.main_body
    if body is None:
        return ()
    facts = drawing.regions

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

        in_front = layer is Layer.FRONT
        ids = tuple(
            fact.id
            for fact in facts
            if fact.id != body
            and fact.id not in claimed
            and fact.color_family in families
            and _may_be_part(fact, in_front)
        )
        if ids:
            parts.append(Part(name=token[:40], regions=ids, build=build, thickness=thickness, layer=layer))
            claimed.update(ids)
    return tuple(parts)


# --------------------------------------------------------------------------
def baseline(description: str, drawing: Drawing) -> Recipe:
    """Apply rules B1-B9 to an already cleaned description.

    B9: a pawn word only counts when the drawing can be spun; for any other
    drawing it is as if the word were not there, and B2 / B3 decide.
    """
    if drawing.can_spin and _PAWN.search(description):
        style, thickness, base, back = Style.PAWN, Thickness.ROUND, BaseShape.NONE, BackMode.MIRROR
    elif _TOKEN.search(description):
        style, thickness, base, back = Style.TOKEN, Thickness.FLAT, BaseShape.NONE, BackMode.MIRROR
    else:
        style, thickness, base, back = Style.FIGURE, Thickness.NORMAL, BaseShape.DISC, BackMode.PLAIN

    if _ROUND.search(description):
        thickness = Thickness.ROUND
    elif _THIN.search(description):
        thickness = Thickness.THIN

    stated = stated_stand(description)
    if stated is not None:
        base = stated[0]

    return Recipe(
        subject=description[:SUBJECT_CHARS],
        style=style,
        thickness=thickness,
        base=base,
        back=back,
        parts=_hinted_parts(description, drawing),
    )
