# sketch2piece — plan

## Goal
A rough colour sketch plus a few words in, a 3D board-game piece out. Runs on the
user's own computer. Sloppy best guesses are acceptable; a result every time matters
more than a perfect result some of the time.

## Decisions (made on the user's behalf, 2026-12-30)
- **No scoping quiz.** The user declined it; these decisions are best judgement.
- **Written from scratch.** Runtime libraries are only NumPy (number arrays), Pillow
  (reading/writing pictures) and pydantic (checking data). No accounts, no cloud,
  no cloned projects. Ideas borrowed from published work: "inflate the outline"
  (Teddy 1999, Monster Mash 2020) and "let the AI fill a form, not write code"
  (lesson from LL3M / BlenderLLM, which need big models to write Blender scripts).
- **Model-agnostic.** The AI step only needs "something that takes a prompt and
  returns text". Built in: no model at all (keyword rules), a reply read from a
  file, an Ollama server, any OpenAI-compatible local server. The target is a small
  Qwen model (under 4B), run on the user's other machine — this laptop has no GPU
  and no model. During development the model's replies are written by hand and fed
  through the reply-from-file route, which uses the same reading code a live model
  would.
- **The AI fills in a recipe; our algorithm builds the shape.** A model this small
  cannot reliably write Blender code or 3D geometry. It can pick words from short
  lists ("pawn", "thin", "back"). Everything it gets wrong falls back to defaults.
- **Blender is optional.** The tool writes model files, a preview picture and a
  3D viewer page by itself. If Blender is installed it also produces a `.blend`
  and a lit render. Blender is not installed on the development laptop, so that
  hand-off is tested only against a stand-in program until run on a machine that
  has Blender.
- **One sketch, one object, front view, plain background.** Depth and the back
  side are guesses steered by the recipe.

## How a piece is made
```
sketch.png + "a green dragon with red wings"
   │
   ▼  sketch      find the drawing, split it into numbered colour regions
   ▼  interpret   description + regions → recipe  (model, or rules, or a file)
   ▼  shape       outline + recipe → 3D model     (puff up / spin / slab, stand, colours)
   ▼  export      .glb .stl .ply .obj, preview.png, viewer.html
   ▼  blender     optional: .blend + render
out/dragon/   …plus recipe.json (editable), regions.png, prompt.txt, report.json
```
`pipeline` runs these in order and is the command line.

## Modules (one contract each, in `contracts/`)
| Module | Plain-language job | Contract |
|---|---|---|
| sketch | Reads the picture; separates drawing from paper; numbers the colour areas | `contracts/sketch.py` |
| interpret | Gets the recipe: asks a model if configured, otherwise keyword rules; never fails on a bad answer | `contracts/interpret.py`, `contracts/recipe.py` |
| shape | Our geometry algorithm: builds the coloured 3D model from outline + recipe | `contracts/shape.py`, `contracts/mesh.py` |
| export | Writes the model files, the four-view picture and the offline 3D viewer page | `contracts/export.py` |
| blender | Finds Blender and runs it in the background for a `.blend` and a render | `contracts/blender.py` |
| pipeline | Runs everything, saves one folder per piece, command line, plain-language messages | `contracts/pipeline.py` |

Shared conventions: millimetres; X right, Y up, Z toward the viewer; picture row 0
is the top; region id 0 is background. Every expected failure is a subclass of
`Sketch2PieceError`.

## Where to look when something is wrong
- **Wrong regions / missing parts of the drawing** → `regions.png` (sketch module;
  try `--work-size`, a cleaner background).
- **Right regions, wrong idea of the piece** → `recipe.json`, `prompt.txt`,
  `response.txt` (interpret module / the model). Fix by editing `recipe.json` and
  rebuilding with `--recipe`.
- **Right recipe, wrong shape** → shape module; `report.json` lists warnings.
- **No `.blend`** → Blender not found; `sketch2piece check` says what it sees.

## Security and data
- Nothing leaves the computer unless a model server address on another machine is
  configured; then only the description, the region table and a simplified region
  picture go to that address. No telemetry, no accounts, no keys stored in files.
- Pictures are size-checked before decoding. File names are restricted to safe
  characters so output cannot land outside the chosen folder. Blender is started
  with a fixed argument list, never through a command shell.

## Definition of done
Full test suite green: contract tests, property-based tests (Hypothesis) and bulk
fake-data tests (Faker) per module, written black-box from the contracts, plus an
end-to-end run.

## Not in this version
Multiple views of the same object, photos of real objects, textures finer than
per-point colour, articulated or multi-piece models, automatic print supports.
