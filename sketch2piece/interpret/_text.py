"""Text helpers shared inside the interpret package (private).

Two jobs: cleaning free text that came from outside (the user's description,
names written by a model) and showing untrusted values safely in warnings.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

# What counts as "line breaks and control characters":
#   * Unicode control characters (category Cc): U+0000-001F and U+007F-009F,
#     which includes tab, \n, \r, form feed and the C1 "next line" character
#   * the line and paragraph separators U+2028 / U+2029
#   * lone surrogates, which cannot be written to a UTF-8 file at all
_CONTROL_RUN = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]+")


def clean_text(text: str, limit: int) -> tuple[str, bool]:
    """Clean free text and cut it to ``limit`` characters.

    Every run of line breaks / control characters becomes one space, blanks
    around the text are removed, then the text is cut.  Ordinary spaces inside
    the text are left alone.

    Returns ``(cleaned, was_cut)``.  ``text`` must be a str; "" gives "".
    """
    cleaned = _CONTROL_RUN.sub(" ", text).strip()
    if len(cleaned) > limit:
        return cleaned[:limit], True
    return cleaned, False


def show_value(value: Any, limit: int = 40) -> str:
    """A short, safe, one-line way to show an untrusted value in a warning.

    Never raises and never produces more than about ``limit`` characters,
    whatever ``value`` is (huge numbers, deeply nested lists, odd text).
    """
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, str):
        text, cut = clean_text(value, limit)
        return '"' + text + ('..."' if cut else '"')
    if isinstance(value, (int, float)):
        try:
            text = repr(value)
        except Exception:  # an integer too long to print
            return "a very large number"
        return text if len(text) <= limit else "a very large number"
    if isinstance(value, list):
        return "a list"
    if isinstance(value, dict):
        return "an object"
    return "a " + type(value).__name__


def join_some(items: Iterable[Any], limit: int = 8) -> str:
    """Join items with commas, showing at most ``limit`` of them."""
    shown = [str(item) for item in items]
    if len(shown) <= limit:
        return ", ".join(shown)
    return ", ".join(shown[:limit]) + f" and {len(shown) - limit} more"
