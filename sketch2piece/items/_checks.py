"""Boundary checks and plain wording shared by the items functions.

Private to ``sketch2piece.items``: other modules use the five functions the
package exports and nothing from this file.

Everything handed to the items functions is treated as if it came from a
stranger.  The helpers here either return a value the rest of the code can
rely on, or raise ``ItemsInputError`` with a message that names the field and
can be read by someone who is not a programmer.  Pydantic's own error text is
never passed on.
"""

from __future__ import annotations

import math
import numbers
import types
from enum import Enum
from typing import Any, Mapping, TypeVar, Union, get_args, get_origin

import numpy as np
from pydantic import BaseModel

from contracts.items import ItemsInputError, Outfit

_M = TypeVar("_M", bound=BaseModel)

_PLAIN_NAMES: tuple[tuple[type, str], ...] = (
    (dict, "a dict (a table of names and values)"),
    (list, "a list"),
    (tuple, "a tuple (a fixed list)"),
    (set, "a set"),
    (frozenset, "a set"),
    (bytes, "raw bytes"),
    (bytearray, "raw bytes"),
    (np.ndarray, "an array of numbers"),
)


# --------------------------------------------------------------------------
# Wording
# --------------------------------------------------------------------------
def plain_text(text: str) -> str:
    """``text`` as an ordinary ``str`` - also when it was handed in as an
    enum member that is text, which would otherwise print as 'Placement.FRONT'
    and cannot be used to look up a field by name."""
    return "".join(text)


def quote(text: str, limit: int = 60) -> str:
    """``text`` in single quotes, ready to be put into a message.

    A name is shown exactly as it is whenever it is short and printable;
    anything longer than ``limit`` characters is cut (with '...'), and
    characters that cannot be printed (line breaks, control codes) are shown
    as escape codes so that a message always stays on one line.
    """
    plain = plain_text(text)
    shown = plain if len(plain) <= limit else plain[:limit] + "..."
    if not shown.isprintable():
        shown = repr(shown)[1:-1]
    return f"'{shown}'"


def listing(names: Any, most: int = 12) -> str:
    """Names separated by commas: ``'sword', 'helmet'``.  Only the first
    ``most`` are spelled out, so a message stays short whatever was sent."""
    names = list(names)
    text = ", ".join(quote(name) for name in names[:most])
    if len(names) > most:
        text += f" and {len(names) - most} more"
    return text


def describe(value: Any) -> str:
    """A few plain words for what was handed in.

    Safe for any object: it never calls the object's own ``repr`` or ``len``,
    so nothing a caller passes in can make an error message fail.
    """
    if value is None:
        return "nothing (None)"
    if isinstance(value, type):
        return f"the type {quote(value.__name__)} itself, not a value of it"
    if isinstance(value, (bool, np.bool_)):
        return f"the yes/no value {bool(value)}"
    if isinstance(value, str):
        return f"the text {quote(value)}"
    if isinstance(value, numbers.Real):
        return _describe_number(value)
    for kind, words in _PLAIN_NAMES:
        if isinstance(value, kind):
            return words
    name = type(value).__name__
    article = "an" if name[:1].lower() in "aeiou" else "a"
    return f"{article} {quote(name)} object"


def _describe_number(value: Any) -> str:
    try:
        if isinstance(value, numbers.Integral):
            whole = int(value)
            if abs(whole) >= 10**15:
                return "a very large whole number"
            return f"the number {whole}"
        number = float(value)
    except Exception:
        return "a number that cannot be read"
    if math.isnan(number):
        return "NaN (not a number)"
    if math.isinf(number):
        return "infinity"
    return f"the number {number!r}"


# --------------------------------------------------------------------------
# "Is this really an Outfit / Item / Recipe / SketchAnalysis?"
# --------------------------------------------------------------------------
def require_model(value: Any, model: type[_M], field: str, meaning: str) -> _M:
    """Check that ``value`` is a well-formed instance of ``model``.

    Inputs
        value    whatever the caller handed in
        model    the contract class it has to be (Outfit, Item, Recipe, ...)
        field    the argument's name, used at the start of the message
        meaning  the class in plain words, e.g. "an Outfit (what a piece wears)"

    Output
        ``value`` itself when it is a properly built instance.  An instance
        that was put together without the contract's checks (pydantic's
        ``model_construct`` or ``model_copy(update=...)``) is checked again
        here: if its content is acceptable a clean, checked copy is returned
        (for example with the word "behind" turned into ``Placement.BEHIND``);
        the instance handed in is never changed.

    Errors
        ItemsInputError  ``value`` is None, a dict, text, a list or any other
                         type; or it is an instance whose content breaks the
                         contract's rules (a damaged one).
    """
    if not isinstance(value, model):
        raise ItemsInputError(f"{field}: expected {meaning}, but got {describe(value)}.")
    try:
        content = value.model_dump(warnings=False)
        checked = type(value).model_validate(content)
        pristine = _identical(content, checked.model_dump(warnings=False))
    except Exception:
        raise ItemsInputError(
            f"{field}: this {model.__name__} is damaged - what it holds breaks the rules for "
            f"{meaning}. Build it again in the normal way (for example by reading it from its file)."
        ) from None
    return value if pristine else checked


def _identical(a: Any, b: Any) -> bool:
    """True when two dumped values are the same down to the type of every
    entry (so the number 1 and the yes/no value True are NOT the same)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_identical(a[key], b[key]) for key in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_identical(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(a, b))
    return bool(a == b)


def require_outfit(value: Any) -> Outfit:
    """``require_model`` for the ``outfit`` argument every items function has.

    Errors
        ItemsInputError  ``value`` is not an Outfit (None, a dict, text, a
                         damaged instance, ...).
    """
    return require_model(value, Outfit, "outfit", "an Outfit (the list of what a piece wears)")


def require_mapping(value: Any, field: str, holds: str) -> Mapping[Any, Any]:
    """Check that ``value`` is a mapping (a dict or something that works like
    one).  ``holds`` says in plain words what it should contain.

    Errors
        ItemsInputError  ``value`` is None, text, a list, or any other type
                         that is not a mapping.
    """
    if not isinstance(value, Mapping):
        raise ItemsInputError(f"{field}: expected {holds}, but got {describe(value)}.")
    return value


def require_text(value: Any, field: str, holds: str) -> str:
    """Check that ``value`` is text (a ``str``).

    Errors
        ItemsInputError  ``value`` is None, a number, bytes or anything else
                         that is not a ``str``.  (Empty text passes: whether
                         it names anything is the caller's question.)
    """
    if not isinstance(value, str):
        raise ItemsInputError(f"{field}: expected {holds}, but got {describe(value)}.")
    return value


# --------------------------------------------------------------------------
# One new value for one field of a contract model
# --------------------------------------------------------------------------
def limits(model: type[BaseModel], field: str) -> tuple[float | None, float | None]:
    """The smallest and largest value the contract allows for a number field
    (either may be None = no limit), read from the contract model itself."""
    low: float | None = None
    high: float | None = None
    for rule in model.model_fields[field].metadata:
        if getattr(rule, "ge", None) is not None:
            low = rule.ge
        if getattr(rule, "le", None) is not None:
            high = rule.le
    return low, high


def clean_value(model: type[BaseModel], field: str, value: Any, where: str) -> Any:
    """Check one new value for ``model.<field>`` and return it in the form the
    model stores.

    The check is stricter than pydantic's own, on purpose - a caller's slip
    should be reported, not quietly reinterpreted:

    * a number field takes a whole or decimal number inside the contract's
      limits - not a yes/no value, not text such as "0.5", not NaN or
      infinity;
    * a yes/no field takes True or False - not 0 / 1, not "yes";
    * a field with fixed word choices takes one of the contract's words,
      given as the enum member or as its exact text ("behind", "thin");
    * None is taken only where the contract allows the field to be empty.

    Inputs
        model  the contract class (``Item``)
        field  the name of one of its fields
        value  the new value, of any type
        where  the name of the argument it came from, for the message

    Errors
        ItemsInputError  the value is not allowed for the field; the message
                         names the field, says what is allowed and what was
                         given.
    """
    kind, may_be_empty = _field_kind(model.model_fields[field].annotation)
    low, high = limits(model, field)
    wanted = _wanted(field, kind, low, high, may_be_empty)

    def refuse() -> ItemsInputError:
        return ItemsInputError(f"{where}: {wanted}, but got {describe(value)}.")

    if value is None:
        if may_be_empty:
            return None
        raise refuse()
    if kind is bool:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        raise refuse()
    if kind is float:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise refuse()
        try:
            number = float(value)
        except Exception:
            raise refuse() from None
        if not math.isfinite(number):
            raise refuse()
        if (low is not None and number < low) or (high is not None and number > high):
            raise refuse()
        return number
    if isinstance(kind, type) and issubclass(kind, Enum):
        if isinstance(value, kind):
            return value
        if isinstance(value, str) and not isinstance(value, Enum):
            for member in kind:
                if member.value == value:
                    return member
        raise refuse()
    # A kind of field this code has no rule for: the model's own check, which
    # the caller runs on the finished item, has the last word.
    return value


def _field_kind(annotation: Any) -> tuple[Any, bool]:
    """(the type a field holds, whether it may also be None)."""
    if get_origin(annotation) in (Union, types.UnionType):
        members = get_args(annotation)
        others = [member for member in members if member is not type(None)]
        may_be_empty = len(others) != len(members)
        if len(others) == 1:
            return others[0], may_be_empty
        return annotation, may_be_empty
    return annotation, False


def _wanted(field: str, kind: Any, low: float | None, high: float | None, may_be_empty: bool) -> str:
    """'x must be a number from -1 to 2' - what a field accepts, in words."""
    if kind is bool:
        text = f"{field} must be True or False"
    elif kind is float:
        text = f"{field} must be a number"
        if low is not None and high is not None:
            text += f" from {low:g} to {high:g}"
        elif low is not None:
            text += f" of at least {low:g}"
        elif high is not None:
            text += f" of at most {high:g}"
    elif isinstance(kind, type) and issubclass(kind, Enum):
        text = f"{field} must be one of: " + ", ".join(str(member.value) for member in kind)
    else:
        text = f"{field} must be a value its field allows"
    if may_be_empty:
        text += " (or None to leave it unset)"
    return text
