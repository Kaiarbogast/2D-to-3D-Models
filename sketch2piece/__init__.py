"""sketch2piece - a rough colour sketch plus a few words in, a 3D board-game piece out.

Each sub-package implements exactly one contract from the top-level
``contracts`` package and talks to the others only through those contracts:

    sketch2piece.sketch     reads the drawing            (contracts/sketch.py)
    sketch2piece.interpret  model-agnostic AI step       (contracts/interpret.py)
    sketch2piece.shape      our shape-building algorithm (contracts/shape.py)
    sketch2piece.export     files, preview, 3D viewer    (contracts/export.py)
    sketch2piece.blender    optional Blender hand-off    (contracts/blender.py)
    sketch2piece.pipeline   runs it all + command line   (contracts/pipeline.py)
    sketch2piece.server     the tool as a network service (contracts/server.py, server.yaml)
    sketch2piece.client     use such a server from another program (contracts/client.py)
"""

__version__ = "0.2.0"
