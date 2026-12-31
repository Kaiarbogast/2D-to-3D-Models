"""Public contracts for sketch2piece.

Every module of the tool exposes exactly one public interface, and that
interface is written down here *before* the module is implemented.  Modules
talk to each other only through the types in this package.

    common.py     shared building blocks (root error, colour type, array checks)
    sketch.py     reading the drawing        -> SketchAnalysis
    recipe.py     the editable "recipe"      (shared data, filled in by the AI)
    interpret.py  description + analysis     -> Recipe   (model-agnostic AI step)
    items.py      what a piece wears: add / remove / modify items
    mesh.py       the 3D model in memory     (shared data)
    shape.py      analysis + recipe          -> Mesh     (our shape-building algorithm)
    export.py     Mesh                       -> files, preview picture, 3D viewer
    blender.py    Mesh                       -> .blend + render (optional, needs Blender)
    pipeline.py   one call / command line that runs all of the above
    server.py     the tool as a service on your own network (Python side)
    server.yaml   ... and its web interface, as an OpenAPI description
    client.py     calling such a server from another program (standard
                  library only, so it can be copied on its own)
"""
