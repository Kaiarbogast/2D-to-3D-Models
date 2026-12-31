"""The ``sketch`` module: reading the drawing.

It looks at a rough colour sketch, separates the drawing from the paper and
splits the drawing into numbered flat-colour regions.  It only reads: the
drawing is never tidied, recoloured or filled in, and the player's own
picture is carried along next to the region map.

There are two public functions; their promises are written down in
``contracts/sketch.py``.

    from sketch2piece.sketch import analyze, analyze_layers

    analysis = analyze("dragon.png")                      # one drawing
    analysis = analyze_layers("dragon.png", [             # a drawing with
        SketchLayer(source="helmet.png"),                  # items stacked
    ])                                                     # on it
"""

from ._analyze import analyze
from ._layers import analyze_layers

__all__ = ["analyze", "analyze_layers"]
