"""The ``sketch`` module: reading the drawing.

It looks at a rough colour sketch, separates the drawing from the paper and
splits the drawing into numbered flat-colour regions.  The one public
function is :func:`analyze`; its promises are written down in
``contracts/sketch.py``.

    from sketch2piece.sketch import analyze
    analysis = analyze("dragon.png")
"""

from ._analyze import analyze

__all__ = ["analyze"]
