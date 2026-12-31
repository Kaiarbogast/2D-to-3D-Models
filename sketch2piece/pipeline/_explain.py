"""Turns pydantic's list of validation errors into one plain sentence.

Private helper of the pipeline package.  It is used for two things: saying
what is wrong with a hand-edited ``recipe.json`` and saying which command-line
option holds an unusable value.  It imports nothing heavy and never raises.
"""

from __future__ import annotations

import difflib
import typing
from typing import Any, Mapping

__all__ = ["explain_validation", "one_line"]


def one_line(value: object, limit: int = 500) -> str:
    """Return ``str(value)`` squeezed onto one line and cut to ``limit`` characters.

    Inputs: anything (None gives ""); ``limit`` below 4 is treated as 4.
    Output: text without line breaks or runs of blanks.  Never raises.
    """
    try:
        text = " ".join(str(value if value is not None else "").split())
    except Exception:
        text = type(value).__name__
    limit = max(4, limit)
    if len(text) > limit:
        text = text[: limit - 3].rstrip() + "..."
    return text


def explain_validation(
    exc: Any,
    *,
    model: Any = None,
    labels: Mapping[str, str] | None = None,
    limit: int = 5,
) -> str:
    """Describe a pydantic ``ValidationError`` in plain words.

    Inputs
        exc     the ValidationError (anything else is simply turned into text)
        model   the pydantic model class that was being read; used only to
                suggest the right spelling of a misspelled field.  May be None.
        labels  optional other names for top-level fields, e.g.
                ``{"height_mm": "--height"}`` for command-line messages
        limit   how many separate problems to spell out at most

    Output
        One line such as ``'stlye' is not a known setting (did you mean
        'style'?); tuning > height_mm should be less than or equal to 500
        (found 9000)``.  Every problem names the field it is about.

    Never raises: malformed or empty error lists fall back to ``str(exc)``.
    """
    names = dict(labels or {})
    try:
        errors = list(exc.errors(include_url=False))
    except Exception:
        return one_line(exc) or "it is not valid"
    if not errors:
        return one_line(exc) or "it is not valid"
    limit = max(1, limit)
    said: list[str] = []
    for error in errors[:limit]:
        try:
            sentence = _describe(error, model, names)
        except Exception:
            sentence = one_line(error.get("msg", "is not valid") if isinstance(error, dict) else error)
        if sentence and sentence not in said:
            said.append(sentence)
    text = "; ".join(said) if said else (one_line(exc) or "it is not valid")
    extra = len(errors) - limit
    if extra > 0:
        text += f"; and {extra} more problem{'s' if extra != 1 else ''}"
    return text


def _describe(error: Mapping[str, Any], model: Any, labels: Mapping[str, str]) -> str:
    """One problem from pydantic's list, as a short phrase naming its field."""
    loc = tuple(error.get("loc") or ())
    kind = str(error.get("type", ""))
    message = one_line(error.get("msg", "is not valid"), 300)
    for prefix in ("Value error, ", "Assertion failed, "):
        if message.startswith(prefix):
            message = message[len(prefix):]

    if kind == "json_invalid":
        detail = message[len("Invalid JSON: "):] if message.startswith("Invalid JSON: ") else message
        return f"the text is not valid JSON ({detail})"

    if kind == "extra_forbidden" and loc:
        name = str(loc[-1])
        parent = _where(loc[:-1], labels)
        known = _field_names(model, loc[:-1])
        text = f"'{name}' is not a known setting"
        if parent:
            text += f" inside {parent}"
        guess = difflib.get_close_matches(name, known, n=1, cutoff=0.6)
        if guess:
            text += f" (did you mean '{guess[0]}'?)"
        elif known:
            text += f" (the known ones are: {', '.join(known)})"
        return text

    where = _where(loc, labels)
    if kind == "missing" and where:
        return f"{where} is missing"
    if not where:
        return message

    if message.startswith("Input should be "):
        text = f"{where} should be {message[len('Input should be '):]}"
    else:
        text = f"{where}: {message}"
    found = _shown_input(error)
    if found:
        text += f" (found {found})"
    return text


def _where(loc: tuple, labels: Mapping[str, str]) -> str:
    """A location such as ('parts', 0, 'build') as 'parts > item 1 > build'."""
    words: list[str] = []
    for position, step in enumerate(loc):
        if isinstance(step, int) and not isinstance(step, bool):
            words.append(f"item {step + 1}")
        elif position == 0 and str(step) in labels:
            words.append(labels[str(step)])
        else:
            words.append(str(step))
    return " > ".join(words)


def _shown_input(error: Mapping[str, Any]) -> str:
    """The offending value, if it is a short plain value worth showing."""
    if "input" not in error:
        return ""
    value = error["input"]
    if value is None or isinstance(value, (bool, int, float, str)):
        return one_line(repr(value), 60)
    return ""


def _field_names(model: Any, path: tuple) -> list[str]:
    """Field names of the model found by following ``path`` down from ``model``."""
    current = model
    for step in path:
        if current is None:
            return []
        if isinstance(step, int):
            continue
        field = getattr(current, "model_fields", {}).get(str(step))
        if field is None:
            return []
        current = _find_model(getattr(field, "annotation", None), depth=0)
    fields = getattr(current, "model_fields", None)
    return list(fields) if isinstance(fields, dict) else []


def _find_model(annotation: Any, depth: int) -> Any:
    """The first pydantic model class mentioned inside a type annotation."""
    if isinstance(annotation, type) and isinstance(getattr(annotation, "model_fields", None), dict):
        return annotation
    if depth > 6:
        return None
    for inner in typing.get_args(annotation):
        found = _find_model(inner, depth + 1)
        if found is not None:
            return found
    return None
