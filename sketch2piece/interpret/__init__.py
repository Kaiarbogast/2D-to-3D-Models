"""interpret: description + region map -> recipe (the model-agnostic AI step).

The contract is ``contracts/interpret.py``.  Four public functions:

    build_prompt     write the question for a model (the full one, or the
                     short one for very small models)
    baseline_recipe  the no-AI recipe from keyword rules
    parse_response   read a model's reply, however sloppy
    interpret        do it all: ask the configured model (or none) and
                     always come back with a usable recipe

Whoever answers - keyword, model or reply file - the piece stays what the
player drew: a drawing that is not symmetric and solid is never spun, the
main body is never taken away or rebuilt as a part, and a model can leave
nothing out ("skip" is read as "paint").  What the player typed counts too:
a stand asked for in so many words is kept whatever a model answers, and a
"pawn" word that could not be followed is reported.  A model's answer that
was cut off is used as far as it had got.

Everything else in this package is private:

    _text.py      cleaning free text
    _regions.py   the drawing and its regions in plain words (colour names,
                  positions, sizes; can it be spun; which region is the body)
    _prompt.py    instructions and reply schemas for both questions, and the
                  region-map picture
    _baseline.py  the keyword rules
    _reply.py     finding and reading the JSON answer in a reply
    _backends.py  reply file, Ollama, OpenAI-compatible servers, custom objects
    _api.py       the four public functions
"""

from ._api import baseline_recipe, build_prompt, interpret, parse_response

__all__ = ["build_prompt", "baseline_recipe", "parse_response", "interpret"]
