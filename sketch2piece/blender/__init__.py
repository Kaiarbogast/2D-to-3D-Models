"""sketch2piece.blender - the optional hand-off to Blender.

Implements ``contracts/blender.py``.  If Blender (free, from blender.org) is
installed, ``finish`` starts it invisibly in the background, hands it the
finished model and gets back a ready-to-edit ``.blend`` file and a lit
render.  ``find_blender`` says where Blender is, without starting anything.

Nothing here downloads or installs anything, and no window is opened.

    from sketch2piece.blender import find_blender, finish

Internals (private - other modules use only the two functions above):
    _locate.py       where to look for Blender
    _bridge.py       checking inputs, preparing the job, judging the outcome
    _tidy.py         removing temporary folders that killed jobs left behind
    _runner.py       starting a program with a time limit and stopping it
    _winjob.py       Windows-only helper for stopping a whole program family
    _blender_job.py  the script that Blender itself runs (never imported here)
"""

from ._bridge import finish
from ._locate import find_blender

__all__ = ["find_blender", "finish"]
