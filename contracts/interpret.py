"""Contract for the ``interpret`` module: the model-agnostic AI step.

WHAT THE MODULE DOES (plain language)
    It turns "what the user typed + what the sketch module saw" into a Recipe.
    It can do that in three ways, all giving the same kind of result:

      * no AI at all - built-in keyword rules (the *baseline*)
      * a local AI model - it writes the question, sends it to whatever model
        server is configured, and reads the answer
      * an answer somebody already has in a text file (used for testing and
        for trying a model by hand: copy the prompt in, paste the reply back)

    The model never has to be right or even well-formed.  The module starts
    from the baseline recipe and only takes over the bits of the model's
    answer that make sense, so the tool ALWAYS ends up with a usable recipe.

    The piece must stay what the player drew.  The recipe only decides how
    DEEP things are; this module therefore refuses the two answers that would
    wreck a drawing - spinning a drawing that is not round (B9, R9) and
    taking the main body away (R6) - whoever gives them.

    For very small or slow models there is a SHORT form of the question
    (``Questions.BASIC``): three multiple-choice answers instead of a region
    by region description.

    "Model-agnostic" means: nothing here knows about any particular model.
    A model is just "something that takes a prompt and returns text"
    (:class:`ModelBackend`).  Two wire formats are built in - Ollama's and the
    OpenAI-compatible one that llama.cpp, LM Studio and most local servers
    speak - and any Python object with a ``complete`` method works too.

WHERE THE IMPLEMENTATION LIVES
    Package ``sketch2piece.interpret`` must export four functions with exactly
    the signatures of the :class:`Interpreter` methods::

        from sketch2piece.interpret import (
            build_prompt, baseline_recipe, parse_response, interpret)

PRIVACY
    The only network traffic this module ever causes goes to the ``url`` in
    the ModelConfig (default: this computer).  What is sent is the
    description, the table of regions and, if enabled, a simplified picture of
    the region map - never the original sketch file.
"""

from __future__ import annotations

import re
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, Union, runtime_checkable
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator

from .common import ContractModel, Sketch2PieceError
from .recipe import BackMode, BaseShape, Build, Layer, Recipe, Style, Thickness
from .sketch import SketchAnalysis

__all__ = [
    "MAX_DESCRIPTION_CHARS",
    "MAX_RESPONSE_CHARS",
    "MAX_PROMPT_CHARS",
    "BASIC_PROMPT_CHARS",
    "SPIN_MIN_SYMMETRY",
    "SPIN_MIN_SOLIDITY",
    "DEFAULT_OLLAMA_URL",
    "DEFAULT_OPENAI_URL",
    "MODEL_UNAVAILABLE_PREFIX",
    "PAWN_WORDS",
    "TOKEN_WORDS",
    "ROUND_WORDS",
    "THIN_WORDS",
    "NO_BASE_PHRASES",
    "SQUARE_BASE_PHRASES",
    "DISC_BASE_PHRASES",
    "STYLE_SYNONYMS",
    "THICKNESS_SYNONYMS",
    "BUILD_SYNONYMS",
    "LAYER_SYNONYMS",
    "BASE_SYNONYMS",
    "BACK_SYNONYMS",
    "BackendKind",
    "FailureMode",
    "Questions",
    "RecipeSource",
    "ModelConfig",
    "PromptBundle",
    "InterpretResult",
    "ModelBackend",
    "Interpreter",
    "InterpretError",
    "InterpretInputError",
    "ModelUnavailableError",
]

MAX_DESCRIPTION_CHARS = 2000
"""Longer descriptions are cut to this length (with a warning)."""
MAX_RESPONSE_CHARS = 200_000
"""Longer model replies are cut to this length before being read."""
MAX_PROMPT_CHARS = 8000
"""Upper bound on len(system) + len(user) for any valid input, so the prompt
fits the small context window of a small model."""
BASIC_PROMPT_CHARS = 1500
"""Upper bound on len(system) + len(user) for the short question
(``Questions.BASIC``), not counting the description itself."""

SPIN_MIN_SYMMETRY = 0.85
SPIN_MIN_SOLIDITY = 0.85
"""A drawing can be spun (style PAWN) only when ``analysis.symmetry`` and
``analysis.row_solidity`` both reach these values - see rule B9."""

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OPENAI_URL = "http://localhost:8080"

MODEL_UNAVAILABLE_PREFIX = "Model unavailable"
"""Every warning caused by a model that could not be reached or did not
answer starts with these words."""

# --- baseline keyword rules (see Interpreter.baseline_recipe) --------------
PAWN_WORDS = (
    "pawn", "chess", "peg", "bishop", "rook", "tower", "pillar", "column",
    "bottle", "vase", "skittle", "lighthouse", "rocket", "candle", "lathe", "turned",
)
TOKEN_WORDS = (
    "token", "coin", "tile", "standee", "badge", "medal", "chip", "counter",
    "cutout", "cardboard", "flat",
)
ROUND_WORDS = ("fat", "chubby", "plump", "puffy", "bulky", "thick", "stout")
THIN_WORDS = ("thin", "slim", "skinny", "slender", "narrow")
NO_BASE_PHRASES = ("no base", "without base", "without a base", "baseless", "no stand", "without a stand")
SQUARE_BASE_PHRASES = ("square base", "square stand")
DISC_BASE_PHRASES = ("disc base", "disk base", "round base", "circular base", "round stand")

# --- words a model may use instead of the official ones --------------------
# Keys are lower-case; matching ignores case and surrounding spaces.  The
# official enum values themselves are always accepted too.
STYLE_SYNONYMS: dict[str, Style] = {
    "figurine": Style.FIGURE, "character": Style.FIGURE, "miniature": Style.FIGURE,
    "statue": Style.FIGURE, "object": Style.FIGURE, "inflate": Style.FIGURE,
    "lathe": Style.PAWN, "chess": Style.PAWN, "turned": Style.PAWN, "peg": Style.PAWN,
    "standee": Style.TOKEN, "flat": Style.TOKEN, "coin": Style.TOKEN, "tile": Style.TOKEN,
    "slab": Style.TOKEN, "relief": Style.TOKEN,
}
THICKNESS_SYNONYMS: dict[str, Thickness] = {
    "very thin": Thickness.FLAT, "paper": Thickness.FLAT,
    "slim": Thickness.THIN, "skinny": Thickness.THIN, "narrow": Thickness.THIN,
    "medium": Thickness.NORMAL, "average": Thickness.NORMAL, "default": Thickness.NORMAL,
    "fat": Thickness.ROUND, "thick": Thickness.ROUND, "chubby": Thickness.ROUND, "full": Thickness.ROUND,
}
BUILD_SYNONYMS: dict[str, Build] = {
    "inflated": Build.INFLATE, "puff": Build.INFLATE, "puffy": Build.INFLATE,
    "balloon": Build.INFLATE, "blob": Build.INFLATE,
    "revolve": Build.LATHE, "spin": Build.LATHE, "turned": Build.LATHE, "rotate": Build.LATHE,
    "extrude": Build.SLAB, "flat": Build.SLAB, "plate": Build.SLAB, "cutout": Build.SLAB,
    "color": Build.PAINT, "colour": Build.PAINT, "texture": Build.PAINT,
    "surface": Build.PAINT, "detail": Build.PAINT,
    "ignore": Build.SKIP, "remove": Build.SKIP, "omit": Build.SKIP, "none": Build.SKIP,
}
LAYER_SYNONYMS: dict[str, Layer] = {
    "forward": Layer.FRONT, "foreground": Layer.FRONT, "top": Layer.FRONT,
    "center": Layer.MIDDLE, "centre": Layer.MIDDLE, "mid": Layer.MIDDLE, "same": Layer.MIDDLE,
    "behind": Layer.BACK, "rear": Layer.BACK, "background": Layer.BACK,
}
BASE_SYNONYMS: dict[str, BaseShape] = {
    "disk": BaseShape.DISC, "round": BaseShape.DISC, "circle": BaseShape.DISC,
    "circular": BaseShape.DISC, "yes": BaseShape.DISC,
    "rectangle": BaseShape.SQUARE, "box": BaseShape.SQUARE,
    "no": BaseShape.NONE, "off": BaseShape.NONE,
}
BACK_SYNONYMS: dict[str, BackMode] = {
    "mirrored": BackMode.MIRROR, "same": BackMode.MIRROR, "copy": BackMode.MIRROR,
    "blank": BackMode.PLAIN, "empty": BackMode.PLAIN, "simple": BackMode.PLAIN,
}


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------
class InterpretError(Sketch2PieceError):
    """Base class for everything the interpret module raises on purpose."""


class InterpretInputError(InterpretError):
    """The caller passed something of the wrong type (not: the model was wrong)."""


class ModelUnavailableError(InterpretError):
    """The model could not be reached or gave no usable envelope, and the
    caller asked for failures to be raised instead of falling back."""


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
class BackendKind(str, Enum):
    NONE = "none"
    """No model: use the built-in keyword rules."""
    FILE = "file"
    """Read the model's reply from a text file."""
    OLLAMA = "ollama"
    """Ask an Ollama server (its /api/chat endpoint)."""
    OPENAI = "openai"
    """Ask any OpenAI-compatible server (/v1/chat/completions): llama.cpp
    server, LM Studio, vLLM, ..."""


class FailureMode(str, Enum):
    FALLBACK = "fallback"
    """If the model cannot be reached, carry on with the baseline recipe and
    say so in the warnings."""
    RAISE = "raise"
    """If the model cannot be reached, stop with ModelUnavailableError."""


class Questions(str, Enum):
    """How much the model is asked."""

    FULL = "full"
    """Everything: subject, style, thickness, base, back and the parts,
    region by region.  Best results from a model that can follow it."""
    BASIC = "basic"
    """Only style, thickness and base - three multiple-choice answers and a
    short prompt.  Much faster, and reliable even with a very small model."""


class RecipeSource(str, Enum):
    MODEL = "model"
    """At least one field of the recipe came from the model's reply."""
    BASELINE = "baseline"
    """Nothing from a model was used: built-in rules only."""


_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class ModelConfig(ContractModel):
    """Which model to ask, and how.  Plain settings only - no secrets."""

    kind: BackendKind = BackendKind.NONE
    model: str | None = Field(None, min_length=1, max_length=200)
    """Model name as the server knows it, e.g. 'qwen3-vl:2b'.  Required for
    OLLAMA and OPENAI."""
    url: str | None = None
    """Server address.  None = DEFAULT_OLLAMA_URL / DEFAULT_OPENAI_URL.  May
    point at another computer on the network.  Must be http:// or https://."""
    response_file: Path | None = None
    """FILE only (required there): text file holding the model's reply."""
    send_image: bool = True
    """Also send the region-map picture (for models that can see images)."""
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    think: bool = False
    """OLLAMA only: let a "thinking" model reason before it answers.  Slower
    (often several times), sometimes better.  Whatever it thinks is thrown
    away; only the answer is read.  Ignored by the other kinds."""
    questions: Questions = Questions.FULL
    """How much the model is asked (see :class:`Questions`)."""
    timeout_s: float = Field(180.0, gt=0.0, le=3600.0)
    api_key_env: str | None = None
    """OPENAI only: NAME of an environment variable holding an access token,
    for servers that demand one.  The token itself is never stored here."""
    on_failure: FailureMode = FailureMode.FALLBACK

    @field_validator("url")
    @classmethod
    def _url_is_http(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value):
            raise ValueError("url must not contain spaces or control characters")
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("url must look like http://host:port or https://host:port")
        return value

    @field_validator("api_key_env")
    @classmethod
    def _env_name(cls, value: str | None) -> str | None:
        if value is not None and not _ENV_NAME_RE.fullmatch(value):
            raise ValueError("api_key_env must be the NAME of an environment variable")
        return value

    @model_validator(mode="after")
    def _kind_needs(self) -> "ModelConfig":
        if self.kind in (BackendKind.OLLAMA, BackendKind.OPENAI) and not self.model:
            raise ValueError(f"kind '{self.kind.value}' needs a model name")
        if self.kind is BackendKind.FILE and self.response_file is None:
            raise ValueError("kind 'file' needs response_file")
        return self


class PromptBundle(ContractModel):
    """Everything a model is given.  Saved to disk so a person can see, copy
    and replay exactly what was asked."""

    system: str = Field(min_length=1)
    """Standing instructions: the task and the allowed words."""
    user: str = Field(min_length=1)
    """This piece: the description and the table of regions."""
    json_schema: dict[str, Any]
    """JSON Schema of the expected reply, for servers that can force a model
    to answer in a given shape."""
    image_png: bytes | None = None
    """PNG picture of the region map with each region's id written on it."""


class InterpretResult(ContractModel):
    recipe: Recipe
    source: RecipeSource
    used_fields: tuple[str, ...] = ()
    """Which top-level reply fields were accepted from the model, in the
    order subject, style, thickness, base, back, parts."""
    warnings: tuple[str, ...] = ()
    raw_response: str | None = None
    """The model's reply exactly as received (cut to MAX_RESPONSE_CHARS);
    None when no model was asked or it could not be reached."""


@runtime_checkable
class ModelBackend(Protocol):
    """Anything that can answer a prompt.  This is the whole plug-in surface
    for a new kind of model."""

    def complete(self, prompt: PromptBundle) -> str:
        """Return the model's reply as text.  May raise anything on failure."""
        ...


ModelSpec = Union[ModelConfig, ModelBackend, None]


@runtime_checkable
class Interpreter(Protocol):
    """The interpret module's one public interface (four functions)."""

    # ------------------------------------------------------------------
    def build_prompt(
        self,
        description: str,
        analysis: SketchAnalysis,
        include_image: bool = True,
        questions: Questions = Questions.FULL,
    ) -> PromptBundle:
        """Write the question for the model.

        Inputs
            description    what the user typed; "" is allowed.  It is cleaned
                           first: surrounding blanks removed, line breaks and
                           control characters turned into single spaces, cut
                           to MAX_DESCRIPTION_CHARS.
            analysis       the region map
            include_image  whether to attach the region-map picture
            questions      FULL or BASIC (the enum member or its text value)

        Output - a PromptBundle where (P1-P3 as written are for FULL; P6 says
        what changes for BASIC)
            P1  ``len(system) + len(user) <= MAX_PROMPT_CHARS``.
            P2  ``user`` contains the cleaned description word for word, and
                one line per region that starts with ``"<id>: "`` followed by
                that region's colour name, where it sits, how big it is and
                what kind it is - all in plain words a text-only model can
                use.  A region is described as sitting inside another one
                only when its ``inside`` is set, and then that line names
                exactly that region's id (``"inside region <id>"``); the
                ``enclosed_by`` number, which is usually just the drawn
                outline, is never used for this.  The description appears
                only in ``user``, never in ``system`` (it is data, not
                instructions).
            P3  ``json_schema`` is a JSON-Schema object (``"type": "object"``)
                that ``json.dumps`` can write, whose ``properties`` are exactly
                subject, style, thickness, base, back, parts.  The ``enum``
                lists of style, thickness, base and back hold exactly the
                values of the matching recipe enums.  ``parts`` is an array of
                objects with properties name, regions (array of integers),
                build, thickness, layer - their enums again exactly the recipe
                enums, except that ``build`` leaves out "skip": a model is
                not offered the choice of leaving out something the player
                drew (R11), and neither ``system`` nor the instructions in
                ``user`` mention it (the word "skip" appears in the prompt
                only if the description or a region line contains it).
            P4  ``image_png`` is PNG data (longer side at most 512 px) when
                ``include_image`` is True, otherwise None.
            P5  Same inputs give the identical bundle.
            P6  THE SHORT QUESTION.  With ``questions`` BASIC:
                  * ``json_schema`` has exactly the properties style,
                    thickness and base (enums as in P3) and lists all three
                    as required;
                  * ``user`` contains the cleaned description word for word
                    and NO line per region (no line starts with a region id
                    and a colon); it may say in a sentence or two what the
                    drawing is like as a whole (tall or wide, symmetric or
                    not, its main colours);
                  * ``len(system) + len(user)`` is at most BASIC_PROMPT_CHARS
                    plus the length of the cleaned description;
                  * P4 and P5 hold unchanged.

        Errors
            InterpretInputError  description is not a str, analysis is not a
                                 SketchAnalysis, include_image is not a bool,
                                 questions is not FULL or BASIC.
        """
        ...

    # ------------------------------------------------------------------
    def baseline_recipe(self, description: str, analysis: SketchAnalysis) -> Recipe:
        """The no-AI recipe: keyword rules applied to the description.

        A word "appears" when it occurs as a whole word, ignoring case,
        optionally with a plural "s" ("Pawns" counts as "pawn").  A phrase
        appears when its words occur in that order separated by blanks.

            B1  any PAWN_WORDS appears, and the drawing can be spun (B9)
                                        -> style PAWN,  thickness ROUND,
                                           base NONE,   back MIRROR
            B2  else any TOKEN_WORDS    -> style TOKEN, thickness FLAT,
                                           base NONE,   back MIRROR
            B3  else                    -> style FIGURE, thickness NORMAL,
                                           base DISC,    back PLAIN
            B4  then, a thickness word overrides the thickness: any
                ROUND_WORDS -> ROUND, else any THIN_WORDS -> THIN
            B5  then, a base phrase overrides the base: NO_BASE_PHRASES ->
                NONE, else SQUARE_BASE_PHRASES -> SQUARE, else
                DISC_BASE_PHRASES -> DISC
            B6  ``subject`` is the cleaned description cut to 80 characters
            B7  it MAY add parts from colour hints ("red wings" -> the red
                regions become a thin part behind the body).  Whatever it adds
                refers only to region ids that exist, never claims a region
                twice, never claims an OUTLINE region, never claims every
                FILL region, and never claims the main body (R6).
            B8  ``tuning`` is left at its defaults; same inputs, same recipe.
            B9  CAN IT BE SPUN?  Spinning a drawing round its centre line
                keeps its look only when the drawing is close to mirror
                symmetric and solid from side to side:
                ``analysis.symmetry >= SPIN_MIN_SYMMETRY`` and
                ``analysis.row_solidity >= SPIN_MIN_SOLIDITY``.  Any other
                drawing would lose the shape the player drew (a crown turns
                into a drum), so for it the PAWN_WORDS count as if they were
                not in the description and B2 / B3 decide.

        Errors
            InterpretInputError  description is not a str or analysis is not a
                                 SketchAnalysis.
        """
        ...

    # ------------------------------------------------------------------
    def parse_response(self, text: str, description: str, analysis: SketchAnalysis) -> InterpretResult:
        """Read a model's reply, however sloppy, into a recipe.

        The result always starts as ``baseline_recipe(description, analysis)``
        and takes over what is usable from the reply.

            R1  NEVER FAILS ON THE REPLY.  Any str - empty, prose, half a
                JSON object, megabytes of noise - gives a result.
            R2  FINDING THE ANSWER.  ``<think> ... </think>`` blocks are
                thrown away first (any letter case; a lone unclosed
                ``<think>`` tag is just removed).  The answer is then the
                first Markdown code fence (``` or ```json) whose content
                parses as a JSON object, or failing that the first balanced
                ``{ ... }`` in the text that parses as a JSON object - but
                never an object that is a value inside an unfinished one (a
                ``{`` that is never closed): a finished part inside a cut-off
                answer is not the answer; R10 reads that answer instead.  If
                there is none: R10 is tried, and failing that the baseline is
                returned with a warning.  (When a complete object follows the
                place where an unfinished one breaks off - a model that
                starts over - either may be taken; only R1 is promised.)
            R3  TOLERANCES while parsing: a trailing comma before ``}`` or
                ``]``; Python-style ``True`` / ``False`` / ``None``.
            R4  FIELD BY FIELD.  Keys are matched ignoring case.  For each of
                subject, style, thickness, base, back, parts: a usable value
                replaces the baseline's and the field is listed in
                ``used_fields``; an unusable value keeps the baseline's and
                adds a warning naming the field.  Any other key is ignored
                (one warning listing them).  ``subject`` must be a str and is
                cleaned like a description, then cut to 80 characters.
            R5  WORDS.  Word values are matched ignoring case and surrounding
                blanks; the official enum values and the ``*_SYNONYMS`` tables
                above are accepted.  For ``base`` only, JSON ``true`` means
                DISC and ``false`` / ``null`` mean NONE.
            R6  PARTS.  ``parts`` must be a list (a lone object counts as a
                list of one).  If it is usable - even when empty - it REPLACES
                the baseline's parts.  Each item must be an object with
                  * ``regions`` (or ``region``): an integer, a string of
                    digits, or a list of those.  Ids the analysis does not
                    have are dropped; a region already claimed by an earlier
                    part is dropped; an item left with no ids is dropped.
                  * ``build``: required, a Build word.  Unusable -> the item
                    is dropped.
                  * ``name``: optional str, cleaned and cut to 40 characters;
                    missing or empty -> "part".
                  * ``thickness``: optional Thickness word; unusable -> None.
                  * ``layer``: optional Layer word; unusable -> MIDDLE.
                THE MAIN BODY STAYS.  The main body is the largest FILL
                region of the base drawing: the lowest id whose kind is FILL
                and whose ``layer`` is 0.  It may be listed in a PAINT part
                only; in an item with any other build that id is dropped.
                Ids of regions with ``layer`` above 0 (items stacked on the
                piece) are dropped as well: items are placed by the game, not
                by the model.
                Every drop or repair adds a warning.  At most MAX_REGIONS
                parts are kept.
            R7  THE RESULT.  ``source`` is MODEL when ``used_fields`` is not
                empty, else BASELINE.  ``raw_response`` is ``text`` cut to
                MAX_RESPONSE_CHARS.  The recipe is valid, refers only to
                region ids that exist, and its ``tuning`` is the default.
            R8  Same inputs, same result.
            R9  NOT EVERYTHING CAN BE SPUN.  A reply's ``style`` PAWN is
                usable only when the drawing can be spun (B9).  Otherwise the
                baseline's style stays, ``style`` is not listed in
                ``used_fields``, and a warning says that the drawing is not
                symmetric enough to be spun.
            R10 A CUT-OFF ANSWER IS STILL AN ANSWER (revision 3.1).  Small
                models often stop in the middle of their reply.  When R2
                finds no complete JSON object, but the text (think blocks
                removed) holds a ``{`` that is never closed, then - counted
                from the first such ``{``, reading strings as strings - what
                the model had finished is used:
                  * a member of that top object counts when its value was
                    finished before the cut: a string with its closing quote,
                    a list or object with its closing bracket, or any value
                    that is followed by a comma;
                  * an unfinished ``parts`` list counts when at least one of
                    its items was finished (closed with ``}``) before the
                    cut; it is read as the list of those finished items;
                  * everything else is dropped.
                The members that count are read by R3-R9 and R11 exactly as
                if the reply had been a JSON object holding just them (same
                recipe, same ``used_fields``, same warnings), and ONE more
                warning, containing the words "cut off", says that the
                model's answer was cut off and only what it had finished was
                used.  When no member counts: the baseline with the R2
                warning, as before.  (Texts with several unclosed ``{`` are
                read as well as can be; only R1 is promised for them.)
            R11 THE MODEL CANNOT LEAVE OUT WHAT THE PLAYER DREW (revision
                3.1).  A part item whose build is SKIP - the word itself or
                one of its synonyms - is read as PAINT, and a warning says
                that the model wanted to leave something out and that it
                stays on the piece as colour.  (SKIP remains a valid recipe
                value for a person who edits recipe.json by hand; only a
                model's reply cannot choose it.)

        Errors
            InterpretInputError  text or description is not a str, or analysis
                                 is not a SketchAnalysis.
        """
        ...

    # ------------------------------------------------------------------
    def interpret(self, description: str, analysis: SketchAnalysis, model: ModelSpec = None) -> InterpretResult:
        """Produce the recipe, asking a model if one is configured.

        ``model`` is None, a ModelConfig, or any object with a
        ``complete(prompt) -> str`` method.

            I1  None, or ``kind`` NONE: the baseline.  ``source`` BASELINE,
                ``raw_response`` None, no model contacted.
            I2  FILE: the reply is the content of ``response_file`` read as
                UTF-8 text (bad bytes replaced), then ``parse_response``.
            I3  OLLAMA: one HTTP ``POST {url}/api/chat`` with a JSON body
                holding ``"model"``, ``"stream": false``, ``"think"`` (JSON
                true or false, exactly ``config.think``),
                ``"format": <json_schema>``, ``"options": {"temperature": t}``
                and ``"messages"``: a ``system`` message and a ``user``
                message (``"content"`` = the prompt texts).  With
                ``send_image`` the user message also has
                ``"images": [<base64 PNG>]``.  The reply text is
                ``answer["message"]["content"]``.  If the server answers with
                an HTTP 4xx status, exactly one retry is made with a simpler
                body: no ``images``, no ``think``, and ``"format": "json"``.
            I4  OPENAI: one HTTP ``POST {url}/v1/chat/completions`` (if
                ``url`` already ends in ``/v1`` it is not repeated) with a
                JSON body holding ``"model"``, ``"temperature"``,
                ``"messages"`` (system + user) and ``"response_format":
                {"type": "json_schema", "json_schema": {"name": "recipe",
                "schema": <json_schema>}}``.  With ``send_image`` the user
                content is a list: ``{"type": "text", "text": ...}`` and
                ``{"type": "image_url", "image_url": {"url":
                "data:image/png;base64,..."}}``; without, a plain string.
                When ``api_key_env`` names a non-empty environment variable,
                the header ``Authorization: Bearer <its value>`` is sent.  The
                reply text is ``answer["choices"][0]["message"]["content"]``.
                On an HTTP 4xx status, exactly one retry with a simpler body:
                plain-string user content and no ``response_format``.
            I5  Custom backend: ``model.complete(prompt)`` is called once with
                the bundle from ``build_prompt(..., include_image=True)``.
            I6  Trailing slashes on ``url`` are ignored; with ``url`` None the
                default for the kind is used; requests carry
                ``Content-Type: application/json`` and give up after
                ``timeout_s`` seconds.
            I7  WHEN THE MODEL CANNOT BE USED - connection refused, timeout,
                HTTP error (after the retry), a reply envelope without the
                expected text, a missing/unreadable response file, a custom
                backend that raises or returns something that is not a str:
                with ``on_failure`` FALLBACK (and always for custom backends)
                the baseline is returned with ``source`` BASELINE,
                ``raw_response`` None and a warning that starts with
                MODEL_UNAVAILABLE_PREFIX; with RAISE, ModelUnavailableError.
            I8  A model that answers nonsense is NOT a failure: that is
                handled by ``parse_response`` (R1).
            I9  Access tokens are never written into results, warnings or
                error messages.
            I10 THE QUESTION ASKED is ``build_prompt(description, analysis,
                include_image, questions)`` with the config's ``send_image``
                and ``questions`` - for a custom backend, with the picture and
                FULL.  The reply is read by ``parse_response`` in the same way
                whichever question was asked.
            I11 A WORD THAT COULD NOT BE FOLLOWED IS REPORTED.  When the
                description contains one of the PAWN_WORDS but the drawing
                cannot be spun (B9), ``warnings`` says so in a plain sentence
                that contains the word "spun" - whether or not a model was
                asked - so that someone who typed "pawn" and got a figure
                knows why.  (When a model's reply also said "pawn", R9 has
                already said it: one such warning is enough.)
            I12 AN EXPLICIT STAND COMES FIRST.  When the description contains
                one of NO_BASE_PHRASES, SQUARE_BASE_PHRASES or
                DISC_BASE_PHRASES, the recipe's ``base`` is the one the
                built-in rules take from it (B5), whatever a model answered.
                A model's different ``base`` is not used and is not listed in
                ``used_fields``, and a warning says that the description's
                own words were kept.  A model that gave the same ``base``
                changes nothing and earns no warning.  (Asked the short
                question, a small model has to answer something for the
                stand and usually gives the everyday one; "no base" typed by
                the player must not be lost that way.)

        Errors
            InterpretInputError    description not a str, analysis not a
                                   SketchAnalysis, ``model`` not one of the
                                   three allowed things.
            ModelUnavailableError  see I7.
        """
        ...
