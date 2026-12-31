"""The four public functions of the interpret module (see contracts/interpret.py)."""

from __future__ import annotations

from typing import Any

from contracts.interpret import (
    MAX_DESCRIPTION_CHARS,
    MAX_RESPONSE_CHARS,
    MODEL_UNAVAILABLE_PREFIX,
    BackendKind,
    FailureMode,
    InterpretError,
    InterpretInputError,
    InterpretResult,
    ModelConfig,
    ModelSpec,
    ModelUnavailableError,
    PromptBundle,
    Questions,
    RecipeSource,
)
from contracts.recipe import Recipe
from contracts.sketch import SketchAnalysis

from ._backends import ModelFailure, ask_custom, ask_ollama, ask_openai, read_reply_file
from ._baseline import baseline, pawn_word, stated_stand
from ._prompt import (
    BASIC_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    basic_schema,
    basic_user_text,
    region_map_png,
    reply_schema,
    user_text,
)
from ._regions import Drawing, read_drawing
from ._reply import read_reply
from ._text import clean_text, show_value

__all__ = ["build_prompt", "baseline_recipe", "parse_response", "interpret"]

_DESCRIPTION_CUT = (
    f"The description is longer than {MAX_DESCRIPTION_CHARS} characters; "
    f"only the first {MAX_DESCRIPTION_CHARS} were used."
)
_REPLY_CUT = (
    f"The model's reply is longer than {MAX_RESPONSE_CHARS} characters; "
    f"only the first {MAX_RESPONSE_CHARS} were read."
)
_DAMAGED = "analysis is damaged: its regions and its region map do not fit together"


def _plain(text: str) -> str:
    """An exact str, whatever str subclass was passed in."""
    return text if type(text) is str else str.__getitem__(text, slice(None))


def _clean_description(description: object) -> tuple[str, bool]:
    """Check and clean the description.  Returns ``(cleaned, was_cut)``."""
    if not isinstance(description, str):
        raise InterpretInputError(
            f"description must be text (a str), got {type(description).__name__}"
        )
    return clean_text(_plain(description), MAX_DESCRIPTION_CHARS)


def _which_questions(value: object) -> Questions | None:
    """FULL or BASIC from the enum member or its text value ("full" /
    "basic"); None for anything else.  Never raises."""
    if isinstance(value, Questions):
        return value
    if isinstance(value, str):
        try:
            return Questions(str.__getitem__(value, slice(None)))
        except Exception:
            return None
    return None


def _from_reply(text: str, description_cut: bool, start: Recipe, drawing: Drawing) -> tuple[InterpretResult, bool]:
    """Read a reply on top of the baseline recipe ``start``.

    Returns the result :func:`parse_response` gives, and whether the reply
    asked for a spun piece that had to be refused (rule R9 - the result's
    warnings then already say that the drawing cannot be spun).  Never
    raises, whatever the text.
    """
    text = _plain(text)
    raw = text[:MAX_RESPONSE_CHARS]
    warnings: list[str] = []
    if description_cut:
        warnings.append(_DESCRIPTION_CUT)
    if len(text) > MAX_RESPONSE_CHARS:
        warnings.append(_REPLY_CUT)

    reading = read_reply(raw, start, drawing)
    result = InterpretResult(
        recipe=reading.recipe,
        source=RecipeSource.MODEL if reading.used_fields else RecipeSource.BASELINE,
        used_fields=reading.used_fields,
        warnings=tuple(warnings + reading.warnings),
        raw_response=raw,
    )
    return result, reading.pawn_refused


def _word_not_followed(word: str, drawing: Drawing) -> str:
    """Rule I11: the note for a pawn word in the description of a drawing
    that cannot be spun."""
    reasons = []
    if not drawing.symmetric:
        reasons.append("its left and right sides do not match")
    if not drawing.solid:
        reasons.append("it is not solid from side to side")
    return (
        f'The description says "{word}", but the drawing cannot be spun into a turned piece '
        f"without losing its shape ({' and '.join(reasons)}), so that word was not followed."
    )


def _stand_kept(asked: str, words: str, kept: str) -> str:
    """Rule I12: the note for a model's stand that lost against the
    description's own words."""
    return (
        f"Reply field 'base' asks for \"{asked}\", but the description itself says \"{words}\"; "
        f"the description's own words were kept and the base stays \"{kept}\"."
    )


# --------------------------------------------------------------------------
def build_prompt(
    description: str,
    analysis: SketchAnalysis,
    include_image: bool = True,
    questions: Questions = Questions.FULL,
) -> PromptBundle:
    """Write the question for the model.

    Inputs
        description    what the user typed.  "" is allowed (the prompt then
                       says that no description was given).  It is cleaned
                       first: every run of line breaks / control characters
                       becomes one space, blanks around it are removed, and
                       it is cut to MAX_DESCRIPTION_CHARS characters.
        analysis       the region map from the sketch module
        include_image  True to attach the region-map picture, False for none
        questions      how much is asked: Questions.FULL (the default) or
                       Questions.BASIC, or their text values "full" / "basic"

    Output - a PromptBundle

      With the FULL question
        system       the standing instructions.  The same text for every
                     piece; nothing from ``description`` ever goes into it.
                     It never offers the build "skip": a model is not given
                     the choice of leaving out something the player drew.
        user         "Description: ..." (the cleaned description, word for
                     word), then one line per region starting with
                     "<id>: " and giving its colour name, where it sits, its
                     share of the drawing and its kind ("fill", "outline
                     strokes" or "small detail"), then a one-line reminder to
                     answer with JSON only.  A region line ends in
                     "inside region <id>" exactly when that region's
                     ``inside`` is set, naming that id; ``enclosed_by`` is
                     never used.
                     ``len(system) + len(user)`` never exceeds
                     MAX_PROMPT_CHARS.
        json_schema  JSON Schema of the reply (a fresh dict on every call):
                     subject, style, thickness, base, back and parts, the
                     word lists exactly the recipe's enums - except that a
                     part's ``build`` leaves out "skip".  The word "skip" is
                     in the prompt only if the description itself has it.

      With the BASIC question (three multiple-choice answers, for very small
      or slow models)
        system       short standing instructions: the three lists of allowed
                     words for style, thickness and base, and one tiny
                     example.  The same text for every piece.
        user         "Description: ..." (the cleaned description, word for
                     word), ONE sentence about the drawing as a whole (taller
                     or wider, whether its left and right sides match, whether
                     it is one solid shape, its main colours) and a one-line
                     reminder.  There is no line per region.
                     ``len(system) + len(user)`` never exceeds
                     BASIC_PROMPT_CHARS plus the length of the cleaned
                     description.
        json_schema  JSON Schema with exactly style, thickness and base, all
                     three required (a fresh dict on every call)

      Either way
        image_png    PNG picture of the numbered regions, longer side at most
                     512 pixels - or None when ``include_image`` is False.
                     It is drawn from the region map only, never from the
                     player's own picture.

        The same inputs always give the identical bundle.  Nothing is sent
        anywhere and nothing is written to disk.

    Errors
        InterpretInputError  description is not a str (None included),
                             analysis is not a SketchAnalysis (or is a damaged
                             one), include_image is not a bool, questions is
                             not FULL or BASIC (None included).
        Nothing else is raised.
    """
    cleaned, _ = _clean_description(description)
    drawing = read_drawing(analysis)
    if not isinstance(include_image, bool):
        raise InterpretInputError(
            f"include_image must be True or False, got {type(include_image).__name__}"
        )
    asked = _which_questions(questions)
    if asked is None:
        got = show_value(questions) if isinstance(questions, str) else type(questions).__name__
        raise InterpretInputError(
            f'questions must be Questions.FULL or Questions.BASIC ("full" or "basic"), got {got}'
        )
    try:
        if asked is Questions.BASIC:
            system, user, schema = BASIC_SYSTEM_PROMPT, basic_user_text(cleaned, drawing), basic_schema()
        else:
            system, user, schema = SYSTEM_PROMPT, user_text(cleaned, drawing.regions), reply_schema()
        return PromptBundle(
            system=system,
            user=user,
            json_schema=schema,
            image_png=region_map_png(analysis) if include_image else None,
        )
    except Exception:
        raise InterpretInputError(_DAMAGED) from None


# --------------------------------------------------------------------------
def baseline_recipe(description: str, analysis: SketchAnalysis) -> Recipe:
    """The no-AI recipe: keyword rules applied to the description.

    Inputs
        description  what the user typed; cleaned as in :func:`build_prompt`.
                     "" is allowed and gives the plain default recipe.
        analysis     the region map from the sketch module

    Output - a Recipe built by rules B1-B9 of the contract
        * a pawn word ("pawn", "chess", "tower", ...) gives a turned piece -
          but only when the drawing can be spun without losing its shape:
          ``analysis.symmetry`` and ``analysis.row_solidity`` must both reach
          SPIN_MIN_SYMMETRY / SPIN_MIN_SOLIDITY.  For any other drawing the
          pawn words count as if they were not there.
        * otherwise a token word ("coin", "tile", "flat", ...) gives a flat
          piece, otherwise the piece is a puffed-up figure on a disc
        * "fat" / "thin" style words then set the thickness, and phrases such
          as "no base" or "square base" the stand
        * ``subject`` is the cleaned description cut to 80 characters
        * colour hints: "<colour> <part>" - e.g. "red wings", "blue shield",
          with at most two words in between - turns the regions of that
          colour into a separate part.  Things that stick out of the body
          (wings, tails, hats, swords) take fill regions that do not lie
          inside another region; things held in front (shield, book, sign)
          also take small details and areas inside the body.  Only regions
          that exist are named, no region is used twice, outline strokes are
          never taken, regions of items stacked on the piece are never
          taken, and neither is the main body (the lowest-numbered fill
          region of the piece's own drawing) - so never every fill region.
        * ``tuning`` stays at its defaults

        Words count as whole words, ignoring case, with an optional plural
        "s".  The same inputs always give the same recipe.

    Errors
        InterpretInputError  description is not a str (None included) or
                             analysis is not a SketchAnalysis (or is a damaged
                             one).  Nothing else is raised.
    """
    cleaned, _ = _clean_description(description)
    drawing = read_drawing(analysis)
    try:
        return baseline(cleaned, drawing)
    except Exception:
        raise InterpretInputError(_DAMAGED) from None


# --------------------------------------------------------------------------
def parse_response(text: str, description: str, analysis: SketchAnalysis) -> InterpretResult:
    """Read a model's reply, however sloppy, into a recipe.

    Inputs
        text         the reply.  ANY str is fine: empty, prose, half a JSON
                     object, megabytes of noise.  Only the first
                     MAX_RESPONSE_CHARS characters are read.  It is read the
                     same way whichever question (FULL or BASIC) was asked.
        description  what the user typed (for the baseline recipe)
        analysis     the region map from the sketch module

    Output - an InterpretResult
        recipe        ``baseline_recipe(description, analysis)`` with every
                      usable field of the reply taken over (rules R2-R6 and
                      R9-R11 of the contract): <think> blocks are thrown away,
                      the answer is the first code fence holding a JSON object
                      or else the first JSON object anywhere in the text; a
                      trailing comma and Python's True / False / None are
                      tolerated; words may be the official ones or the
                      contract's synonyms; unknown region ids, regions used
                      twice and parts without a usable ``build`` are dropped.

                      Three answers are refused because they would wreck
                      the drawing: style "pawn" (or a synonym) for a drawing
                      that cannot be spun keeps the baseline's style; the
                      main body - the lowest-numbered fill region of the
                      piece's own drawing - is taken out of every part that
                      is not "paint"; and a part whose build is "skip" (or a
                      synonym: "ignore", "remove", "omit", "none") is read as
                      "paint", so that what the player drew stays on the
                      piece as colour.  Regions of items stacked on the piece
                      are taken out of every part.

                      A CUT-OFF ANSWER IS STILL USED.  When there is no
                      complete JSON object but the text holds a "{" that is
                      never closed, what the model had finished counts: every
                      member of that object whose value was finished before
                      the cut (a string with its closing quote, a list or
                      object with its closing bracket, anything followed by a
                      comma), and an unfinished "parts" list when at least
                      one of its items was finished - read as the list of its
                      finished items.  These members are read exactly like a
                      complete answer holding just them, and one more warning
                      (it contains the words "cut off") is added at the end.
                      A finished object inside such a cut-off answer - one of
                      its parts - is never mistaken for the answer itself.
                      When nothing was finished, the baseline is returned
                      with a warning, as for any unreadable reply.
        used_fields   the fields accepted from the reply, in the order
                      subject, style, thickness, base, back, parts
        source        MODEL when ``used_fields`` is not empty, else BASELINE
        warnings      one plain-language note for everything that was
                      dropped, repaired, refused or ignored (after 200 notes
                      the rest are only counted), a note when the description
                      or the reply had to be cut, and a note when the model's
                      answer was cut off
        raw_response  ``text`` cut to MAX_RESPONSE_CHARS

        An empty or unreadable reply gives the baseline recipe with a
        warning - never an error.  The same inputs always give the same
        result.

    Errors
        InterpretInputError  text or description is not a str (None
                             included), or analysis is not a SketchAnalysis
                             (or is a damaged one).  Nothing else is raised.
    """
    if not isinstance(text, str):
        raise InterpretInputError(f"text must be the model's reply as text (a str), got {type(text).__name__}")
    cleaned, description_cut = _clean_description(description)
    drawing = read_drawing(analysis)
    try:
        start = baseline(cleaned, drawing)
    except Exception:
        raise InterpretInputError(_DAMAGED) from None

    return _from_reply(text, description_cut, start, drawing)[0]


# --------------------------------------------------------------------------
def _has_complete(model: Any) -> bool:
    try:
        return callable(getattr(model, "complete", None))
    except Exception:
        return False


def _wants_raise(config: Any) -> bool:
    try:
        return FailureMode(config.on_failure) is FailureMode.RAISE
    except Exception:
        return False


def _kind(config: Any) -> BackendKind | None:
    try:
        return BackendKind(config.kind)
    except Exception:
        return None


def _asked(config: Any) -> Questions | None:
    """Which question the settings ask for; None when they hold nonsense."""
    try:
        return _which_questions(config.questions)
    except Exception:
        return None


def interpret(description: str, analysis: SketchAnalysis, model: ModelSpec = None) -> InterpretResult:
    """Produce the recipe, asking a model if one is configured.

    Inputs
        description  what the user typed ("" is allowed)
        analysis     the region map from the sketch module
        model        * None, or a ModelConfig of kind NONE: no model, the
                       built-in keyword rules only
                     * a ModelConfig of kind FILE: the reply is read from
                       ``response_file`` (UTF-8, bad bytes replaced)
                     * a ModelConfig of kind OLLAMA / OPENAI: the prompt is
                       sent with one HTTP POST to ``{url}/api/chat`` /
                       ``{url}/v1/chat/completions``; if the server rejects
                       it with an HTTP 4xx status, one simpler request is
                       tried (no picture, no answer format).  The question
                       sent is ``build_prompt(description, analysis,
                       send_image, questions)`` with ``send_image`` and
                       ``questions`` from the settings - so with
                       ``questions`` BASIC the short question and its
                       three-word answer format.  For OLLAMA the request's
                       "think" switch is exactly ``think`` from the settings
                       (the simpler request has none); OPENAI and the other
                       kinds ignore that setting.
                     * any other object with a ``complete(prompt) -> str``
                       method: called once with the FULL question, picture
                       included

    Output - an InterpretResult
        * no model: the baseline recipe, ``source`` BASELINE,
          ``raw_response`` None
        * the model answered: whatever :func:`parse_response` makes of the
          reply, whichever question was asked (and the two points below).
          A reply that is nonsense is not a failure - it gives the baseline
          with a warning and ``raw_response`` holding the reply.
        * the model could not be used (connection refused, timeout, HTTP
          error, a reply without the expected text, a missing or unreadable
          reply file, a custom backend that raises or returns something that
          is not a str): the baseline recipe, ``source`` BASELINE,
          ``raw_response`` None and a warning starting with
          MODEL_UNAVAILABLE_PREFIX - unless the ModelConfig says
          ``on_failure`` RAISE (custom backends always fall back).

        Whoever answers, the recipe never spins a drawing that cannot be
        spun and never takes the main body away (see :func:`parse_response`
        and :func:`baseline_recipe`).

        Two things the player typed are looked after here, with or without a
        model and whichever question was asked:
        * A PAWN WORD THAT COULD NOT BE FOLLOWED IS REPORTED.  When the
          description has a pawn word ("pawn", "chess", "tower", ...) but
          the drawing cannot be spun, ``warnings`` holds one plain sentence
          saying that the drawing cannot be spun and why.  When a model's
          reply asked for "pawn" as well, the warning about that reply
          already says it and no second one is added.
        * A STAND ASKED FOR IN SO MANY WORDS COMES FIRST.  When the
          description says "no base", "square base", "round stand" or
          another of the contract's stand phrases, the recipe's ``base`` is
          the one :func:`baseline_recipe` takes from it, whatever a model
          answered.  A model's different ``base`` is not used, "base" is
          then not in ``used_fields`` (and ``source`` is BASELINE if nothing
          else was taken over), and a warning says that the description's
          own words were kept.  A model that gave the same ``base`` changes
          nothing and earns no warning; so does a description without a
          stand phrase.

        The only network traffic goes to the configured ``url``, directly
        (no proxy, no redirects).  Access tokens never appear in results,
        warnings or error messages.

    Errors
        InterpretInputError    description is not a str, analysis is not a
                               SketchAnalysis (or is a damaged one), model is
                               not None / a ModelConfig / an object with a
                               callable ``complete``.
        ModelUnavailableError  the model could not be used and ``on_failure``
                               is RAISE.
        Nothing else is raised.
    """
    cleaned, description_cut = _clean_description(description)
    drawing = read_drawing(analysis)
    is_config = isinstance(model, ModelConfig)
    if model is not None and not is_config and not _has_complete(model):
        raise InterpretInputError(
            "model must be None, a ModelConfig, or an object with a complete(prompt) method; "
            f"got {type(model).__name__}"
        )
    try:
        start = baseline(cleaned, drawing)
    except Exception:
        raise InterpretInputError(_DAMAGED) from None

    # rule I11: a pawn word the drawing does not allow is reported, whoever
    # (or nobody) is asked
    word = pawn_word(cleaned)
    not_followed = None if word is None or drawing.can_spin else _word_not_followed(word, drawing)

    def without_model(*notes: str) -> InterpretResult:
        warnings = notes + ((_DESCRIPTION_CUT,) if description_cut else ())
        if not_followed is not None:
            warnings += (not_followed,)
        return InterpretResult(recipe=start, source=RecipeSource.BASELINE, warnings=warnings)

    kind = _kind(model) if is_config else None
    if model is None or kind is BackendKind.NONE:
        return without_model()

    reply = ""
    failure: str | None = None  # why the model could not be used, if so
    try:
        if not is_config:
            reply = ask_custom(model, build_prompt(description, analysis, True, Questions.FULL))
        elif kind is BackendKind.FILE:
            reply = read_reply_file(model.response_file)
        elif kind in (BackendKind.OLLAMA, BackendKind.OPENAI):
            asked = _asked(model)
            if asked is None:
                failure = "the model settings name a kind of question this tool does not know"
            else:
                prompt = build_prompt(description, analysis, bool(model.send_image), asked)
                reply = ask_ollama(model, prompt) if kind is BackendKind.OLLAMA else ask_openai(model, prompt)
        else:
            failure = "the model settings name a kind of model this tool does not know"
    except ModelFailure as problem:
        failure = problem.detail
    except InterpretError:
        raise
    except Exception as problem:
        failure = f"something unexpected went wrong ({type(problem).__name__})"

    # (handled out here, not inside the "except", so that the error raised
    # below carries no trace of the request - and so of any access token)
    if failure is not None:
        message = f"{MODEL_UNAVAILABLE_PREFIX}: {failure}"
        if is_config and _wants_raise(model):
            raise ModelUnavailableError(message + ".")
        return without_model(message + "; the built-in rules were used instead.")

    result, pawn_refused = _from_reply(reply, description_cut, start, drawing)
    recipe, used = result.recipe, result.used_fields
    notes: tuple[str, ...] = ()

    # rule I12: a stand the description asks for in so many words is not the
    # model's to change (``start.base`` is that stand, by rule B5)
    stated = stated_stand(cleaned)
    if stated is not None and "base" in used and recipe.base is not start.base:
        notes += (_stand_kept(recipe.base.value, stated[1], start.base.value),)
        recipe = Recipe(
            subject=recipe.subject,
            style=recipe.style,
            thickness=recipe.thickness,
            base=start.base,
            back=recipe.back,
            parts=recipe.parts,
        )
        used = tuple(field for field in used if field != "base")

    # rule I11 - unless the reply said "pawn" too and R9 has already said it
    if not_followed is not None and not pawn_refused:
        notes += (not_followed,)

    if not notes:
        return result
    return InterpretResult(
        recipe=recipe,
        source=RecipeSource.MODEL if used else RecipeSource.BASELINE,
        used_fields=used,
        warnings=result.warnings + notes,
        raw_response=result.raw_response,
    )
