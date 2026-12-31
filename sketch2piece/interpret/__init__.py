"""interpret: description + region map -> recipe (the model-agnostic AI step).

The contract is ``contracts/interpret.py``.  Four public functions:

    build_prompt     write the question for a model
    baseline_recipe  the no-AI recipe from keyword rules
    parse_response   read a model's reply, however sloppy
    interpret        do it all: ask the configured model (or none) and
                     always come back with a usable recipe

Everything else in this package is private:

    _text.py      cleaning free text
    _regions.py   regions in plain words (colour names, positions, sizes)
    _prompt.py    instructions, reply schema, region-map picture
    _baseline.py  the keyword rules
    _reply.py     finding and reading the JSON answer in a reply
    _backends.py  reply file, Ollama, OpenAI-compatible servers, custom objects
    _api.py       the four public functions
"""

from ._api import baseline_recipe, build_prompt, interpret, parse_response

__all__ = ["build_prompt", "baseline_recipe", "parse_response", "interpret"]
