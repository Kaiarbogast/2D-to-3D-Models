"""Building blocks shared by every contract.

Nothing in here does any real work: it is the root error type, the colour
type, the rule for safe file names, and one helper that checks arrays.
"""

from __future__ import annotations

import re
from typing import Annotated, Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "Sketch2PieceError",
    "ContractModel",
    "Channel",
    "RGB",
    "SAFE_NAME_PATTERN",
    "RESERVED_NAMES",
    "is_safe_name",
    "as_array",
]


class Sketch2PieceError(Exception):
    """Root of every error this project raises on purpose.

    Each module defines its own subclasses.  Catching this one class is enough
    to turn any expected failure into a friendly message; anything else that
    escapes is a bug.
    """


class ContractModel(BaseModel):
    """Base for all data that crosses a module boundary.

    * frozen  - once built it cannot be changed, so it can be passed around safely
    * forbid  - unknown fields are rejected (catches typos in hand-edited files)
    * every instance has been validated, so holding one means it is well-formed
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        arbitrary_types_allowed=True,
        validate_default=True,
        ser_json_bytes="base64",
        val_json_bytes="base64",
    )


Channel = Annotated[int, Field(ge=0, le=255)]
RGB = tuple[Channel, Channel, Channel]
"""A colour as (red, green, blue), each 0-255, in ordinary sRGB."""


SAFE_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
"""File base names we are willing to write: letters, digits, '-' and '_',
1-64 characters, not starting with punctuation.  No dots, slashes or spaces,
so a name can never point outside the output folder."""

_SAFE_NAME_RE = re.compile(SAFE_NAME_PATTERN)

RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
"""Names Windows keeps for devices; a file called NUL.glb cannot be created
there.  Refused on every system (compared ignoring case) so that a piece made
on one computer can always be copied to another."""


def is_safe_name(name: object) -> bool:
    """True when ``name`` is a str that matches SAFE_NAME_PATTERN from its first
    character to its last (a trailing line break does NOT pass) and is not one
    of RESERVED_NAMES in any letter case.  Never raises."""
    return (
        isinstance(name, str)
        and _SAFE_NAME_RE.fullmatch(name) is not None
        and name.upper() not in RESERVED_NAMES
    )


def as_array(value: Any, *, dtype: Any, shape: tuple[int | None, ...], name: str) -> np.ndarray:
    """Check ``value`` and return it as a read-only array of exactly ``dtype``.

    Inputs
        value  a numpy array or nested lists/tuples of plain numbers
        dtype  the required element type (e.g. np.uint8, np.float32)
        shape  required size per axis; ``None`` means "any size" for that axis
        name   used in error messages

    Output
        A new C-contiguous numpy array, marked read-only, that does not share
        memory with ``value``.

    Errors (always ``ValueError``, never anything else)
        * ``value`` is None, text, bytes, a dict or a set
        * it holds anything but plain numbers (objects, text, complex)
        * wrong number of axes or wrong size on a fixed axis
        * NaN / infinity anywhere
        * an integer ``dtype`` was asked for and a value is fractional or does
          not fit (no silent wrap-around)

    Empty arrays are accepted here; callers decide whether empty is allowed.
    """
    if value is None or isinstance(value, (str, bytes, bytearray, memoryview, dict, set, frozenset)):
        raise ValueError(f"{name}: expected an array of numbers, got {type(value).__name__}")
    try:
        arr = np.asarray(value)
    except Exception as exc:  # ragged lists, exotic objects
        raise ValueError(f"{name}: cannot be read as an array ({exc})") from None
    if arr.dtype.kind not in "biuf":
        raise ValueError(f"{name}: must contain plain numbers, got dtype {arr.dtype}")
    if arr.ndim != len(shape):
        raise ValueError(f"{name}: expected {len(shape)} axes, got {arr.ndim}")
    for axis, want in enumerate(shape):
        if want is not None and arr.shape[axis] != want:
            raise ValueError(f"{name}: axis {axis} must have size {want}, got {arr.shape[axis]}")
    target = np.dtype(dtype)
    if arr.dtype.kind == "f" and arr.size and not np.isfinite(arr).all():
        raise ValueError(f"{name}: contains NaN or infinite values")
    if target.kind in "iu":
        if arr.dtype.kind == "f" and arr.size and not np.equal(arr, np.round(arr)).all():
            raise ValueError(f"{name}: must contain whole numbers")
        if arr.size:
            info = np.iinfo(target)
            if arr.min() < info.min or arr.max() > info.max:
                raise ValueError(f"{name}: values must be between {info.min} and {info.max}")
    with np.errstate(over="ignore"):  # too-large values are refused just below
        out = np.array(arr, dtype=target, order="C", copy=True)
    if target.kind == "f" and out.size and not np.isfinite(out).all():
        raise ValueError(f"{name}: values are too large")
    out.setflags(write=False)
    return out
