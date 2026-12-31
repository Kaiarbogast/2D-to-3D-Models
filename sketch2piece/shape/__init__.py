"""The ``shape`` module: region map + recipe -> coloured 3-D model.

Public interface: :func:`build` (see ``contracts/shape.py``).  Everything
else in this package is private.
"""

from ._build import build

__all__ = ["build"]
