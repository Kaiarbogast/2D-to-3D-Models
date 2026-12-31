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
    RecipeSource,
)
from contracts.recipe import Recipe
from contracts.sketch import SketchAnalysis

from ._backends import ModelFailure, ask_custom, ask_ollama, ask_openai, read_reply_file
from ._baseline import baseline
from ._prompt import SYSTEM_PROMPT, region_map_png, reply_schema, user_text
from ._regions import region_facts
from ._reply import read_reply
from ._text import clean_text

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


# --------------------------------------------------------------------------
def build_prompt(description: str, analysis: SketchAnalysis, include_image: bool = True) -> PromptBundle:
    """Write the question for the model.

    Inputs
        description    what the user typed.  "" is allowed (the prompt then
                       says that no description was given).  It is cleaned
                       first: every run of line breaks / control characters
                       becomes one space, blanks around it are removed, and
                       it is cut to MAX_DESCRIPTION_CHARS characters.
        analysis       the region map from the sketch module
        include_image  True to attach the region-map picture, False for none

    Output - a PromptBundle
        system       the standing instructions.  The same text for every
                     piece; nothing from ``description`` ever goes into it.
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
        json_schema  JSON Schema of the reply (a fresh dict on every call),
                     whose word lists are exactly the recipe's enums
        image_png    PNG picture of the numbered regions, longer side at most
                     512 pixels - or None when ``include_image`` is False

        The same inputs always give the identical bundle.  Nothing is sent
        anywhere and nothing is written to disk.

    Errors
        InterpretInputError  description is not a str (None included),
                             analysis is not a SketchAnalysis (or is a damaged
                             one), include_image is not a bool.
        Nothing else is raised.
    """
    cleaned, _ = _clean_description(description)
    facts = region_facts(analysis)
    if not isinstance(include_image, bool):
        raise InterpretInputError(
            f"include_image must be True or False, got {type(include_image).__name__}"
        )
    try:
        return PromptBundle(
            system=SYSTEM_PROMPT,
            user=user_text(cleaned, facts),
            json_schema=reply_schema(),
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

    Output - a Recipe built by rules B1-B8 of the contract
        * a pawn word ("pawn", "chess", "tower", ...) gives a turned piece,
          otherwise a token word ("coin", "tile", "flat", ...) a flat one,
          otherwise a puffed-up figure on a disc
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
          never taken, and neither is the main body (the largest fill
          region) - so never every fill region.
        * ``tuning`` stays at its defaults

        Words count as whole words, ignoring case, with an optional plural
        "s".  The same inputs always give the same recipe.

    Errors
        InterpretInputError  description is not a str (None included) or
                             analysis is not a SketchAnalysis (or is a damaged
                             one).  Nothing else is raised.
    """
    cleaned, _ = _clean_description(description)
    facts = region_facts(analysis)
    try:
        return baseline(cleaned, facts)
    except Exception:
        raise InterpretInputError(_DAMAGED) from None


# --------------------------------------------------------------------------
def parse_response(text: str, description: str, analysis: SketchAnalysis) -> InterpretResult:
    """Read a model's reply, however sloppy, into a recipe.

    Inputs
        text         the reply.  ANY str is fine: empty, prose, half a JSON
                     object, megabytes of noise.  Only the first
                     MAX_RESPONSE_CHARS characters are read.
        description  what the user typed (for the baseline recipe)
        analysis     the region map from the sketch module

    Output - an InterpretResult
        recipe        ``baseline_recipe(description, analysis)`` with every
                      usable field of the reply taken over (rules R2-R6 of
                      the contract): <think> blocks are thrown away, the
                      answer is the first code fence holding a JSON object or
                      else the first JSON object anywhere in the text; a
                      trailing comma and Python's True / False / None are
                      tolerated; words may be the official ones or the
                      contract's synonyms; unknown region ids, regions used
                      twice and parts without a usable ``build`` are dropped.
        used_fields   the fields accepted from the reply, in the order
                      subject, style, thickness, base, back, parts
        source        MODEL when ``used_fields`` is not empty, else BASELINE
        warnings      one plain-language note for everything that was
                      dropped, repaired or ignored (after 200 notes the rest
                      are only counted), and a note when the description or
                      the reply had to be cut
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
    facts = region_facts(analysis)
    try:
        start = baseline(cleaned, facts)
    except Exception:
        raise InterpretInputError(_DAMAGED) from None

    text = _plain(text)
    raw = text[:MAX_RESPONSE_CHARS]
    warnings: list[str] = []
    if description_cut:
        warnings.append(_DESCRIPTION_CUT)
    if len(text) > MAX_RESPONSE_CHARS:
        warnings.append(_REPLY_CUT)

    recipe, used, notes = read_reply(raw, start, len(facts))
    return InterpretResult(
        recipe=recipe,
        source=RecipeSource.MODEL if used else RecipeSource.BASELINE,
        used_fields=used,
        warnings=tuple(warnings + notes),
        raw_response=raw,
    )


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
                       tried (no picture, no answer format).  For OLLAMA the
                       request's "think" switch is exactly ``think`` from the
                       settings (the simpler request has none); OPENAI and
                       the other kinds ignore that setting.
                     * any other object with a ``complete(prompt) -> str``
                       method: called once with the full prompt bundle

    Output - an InterpretResult
        * no model: the baseline recipe, ``source`` BASELINE,
          ``raw_response`` None
        * the model answered: whatever :func:`parse_response` makes of the
          reply.  A reply that is nonsense is not a failure - it gives the
          baseline with a warning and ``raw_response`` holding the reply.
        * the model could not be used (connection refused, timeout, HTTP
          error, a reply without the expected text, a missing or unreadable
          reply file, a custom backend that raises or returns something that
          is not a str): the baseline recipe, ``source`` BASELINE,
          ``raw_response`` None and a warning starting with
          MODEL_UNAVAILABLE_PREFIX - unless the ModelConfig says
          ``on_failure`` RAISE (custom backends always fall back).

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
    facts = region_facts(analysis)
    is_config = isinstance(model, ModelConfig)
    if model is not None and not is_config and not _has_complete(model):
        raise InterpretInputError(
            "model must be None, a ModelConfig, or an object with a complete(prompt) method; "
            f"got {type(model).__name__}"
        )
    try:
        start = baseline(cleaned, facts)
    except Exception:
        raise InterpretInputError(_DAMAGED) from None

    def without_model(*notes: str) -> InterpretResult:
        warnings = notes + ((_DESCRIPTION_CUT,) if description_cut else ())
        return InterpretResult(recipe=start, source=RecipeSource.BASELINE, warnings=warnings)

    kind = _kind(model) if is_config else None
    if model is None or kind is BackendKind.NONE:
        return without_model()

    reply = ""
    failure: str | None = None  # why the model could not be used, if so
    try:
        if not is_config:
            reply = ask_custom(model, build_prompt(description, analysis, True))
        elif kind is BackendKind.FILE:
            reply = read_reply_file(model.response_file)
        elif kind is BackendKind.OLLAMA:
            reply = ask_ollama(model, build_prompt(description, analysis, bool(model.send_image)))
        elif kind is BackendKind.OPENAI:
            reply = ask_openai(model, build_prompt(description, analysis, bool(model.send_image)))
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

    return parse_response(reply, description, analysis)
