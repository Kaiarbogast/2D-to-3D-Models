# sketch2piece

Turn a small, rough colour sketch and a few words into a 3D board-game piece —
on your own computer, with no accounts and no cloud service.

```
dragon.png  +  "a green dragon with red wings"   →   out/dragon/dragon.glb, .stl, preview.png, viewer.html …
```

It will not be perfect. A front-view sketch has no depth in it, so thickness and
the back of the piece are educated guesses. The aim is a recognisable piece every
time, which you can then nudge by editing a small text file.

## How it works

| Step | What happens | Who does it |
|---|---|---|
| 1. Read the sketch | Finds the drawing on the paper and splits it into numbered colour areas ("regions") | our code |
| 2. Get the recipe | Decides what kind of piece it is and which regions are wings, shields, hats… | a small AI model **or** built-in keyword rules |
| 3. Build the shape | Puffs up, spins or slabs the outline, adds a stand, colours it from the sketch | our code (the algorithm) |
| 4. Write the files | 3D model files, a four-view picture, a 3D viewer page | our code |
| 5. Blender (optional) | A ready-to-edit `.blend` file and a lit render | Blender, if installed |

The AI model never draws anything and never writes code. It only fills in a short
form (the **recipe**) by choosing from fixed words such as `pawn`, `thin`, `back`.
Anything it gets wrong falls back to a sensible default, so you always get a piece.

## What you need

- **Windows, macOS or Linux** with **64-bit Python 3.11 or newer**.
- Three Python libraries, installed once (see below): NumPy, Pillow, pydantic.

Optional — both free and open source, neither needs an account:

- **Blender** (blender.org) — for the `.blend` file and nicer renders. The tool
  finds it by itself once it is installed.
- **Ollama** (ollama.com) with a small Qwen model — for the AI step. It can run on
  a different computer from the one running this tool.

### One-time setup

In PowerShell, from this folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pillow pydantic
.\.venv\Scripts\python.exe -m sketch2piece check
```

`check` prints what the tool can see on this computer (Python, the libraries,
Blender).

## Making a piece

```powershell
.\.venv\Scripts\python.exe -m sketch2piece build --sketch examples\dragon.png --desc "a green dragon with red wings and a yellow belly"
```

The piece lands in `out\dragon\`. Open **`viewer.html`** (double-click) to spin it
around, or **`preview.png`** for four still views.

Five rough example sketches are in `examples\`; `examples\make_examples.py`
redraws them.

### Tips for sketches

- One object, seen from the front, on plain paper or a plain background.
- Flat colours work best. Outlines are fine. Small is fine (a 200-pixel doodle
  from Paint is plenty).
- Close your outlines. Small gaps are bridged; big ones let the "paper" leak in.
- Phone photos of paper work less well than drawings made on the computer
  (shadows become shapes). Crop tightly and use even light.

## Using an AI model

Without `--model`, the tool uses built-in keyword rules: words like *pawn*,
*token*, *fat*, *thin*, *no base* in the description are understood, and a phrase
like *red wings* turns the red areas into thin wings behind the body.

A model does the same job with more understanding. Three ways to use one:

**1. Ollama** (on this computer, or on another one — give its address):

```powershell
# on the computer that has the GPU, once:   ollama pull qwen3-vl:2b
.\.venv\Scripts\python.exe -m sketch2piece build --sketch examples\dragon.png --desc "a green dragon with red wings" `
    --model ollama --model-name qwen3-vl:2b --model-url http://192.168.1.50:11434
```

Leave out `--model-url` when Ollama runs on the same computer. For a text-only
model add `--no-image`. To reach Ollama from another computer it must be started
with `OLLAMA_HOST=0.0.0.0` on the machine that runs it.

**2. Any OpenAI-compatible local server** (llama.cpp server, LM Studio, …):

```powershell
... --model openai --model-name <name> --model-url http://localhost:8080
```

**3. By hand** — useful for trying any model, or any chat window:

```powershell
.\.venv\Scripts\python.exe -m sketch2piece prompt --sketch examples\dragon.png --desc "a green dragon with red wings"
```

This writes `out\dragon\prompt.txt` (the exact question) and `regions.png` (the
picture that goes with it). Put the question to a model, save its answer in a
text file, then:

```powershell
.\.venv\Scripts\python.exe -m sketch2piece build --sketch examples\dragon.png --desc "a green dragon with red wings" `
    --model file --response out\dragon\answer.txt
```

If a model cannot be reached, the tool says so and carries on with the built-in
rules. Add `--strict-model` to make it stop instead.

**Model size.** The form is small on purpose so that models under 4B parameters
can fill it in. Models that can see images (Qwen3-VL 2B, Qwen3.5 2B) get the
numbered region picture as well as the text; text-only models (Qwen3 1.7B) work
from the text table alone.

## The recipe — changing a piece without the AI

Every build saves `recipe.json` next to the piece. Edit it in Notepad and rebuild:

```powershell
.\.venv\Scripts\python.exe -m sketch2piece build --sketch examples\dragon.png --recipe out\dragon\recipe.json
```

`regions.png` in the same folder shows which number is which colour area.

| Setting | Choices | Meaning |
|---|---|---|
| `style` | `figure`, `pawn`, `token` | Puffed-up figure / spun round like a chess pawn / flat cut-out |
| `thickness` | `flat`, `thin`, `normal`, `round` | How deep the body is (`round` = as deep as it is wide) |
| `base` | `disc`, `square`, `none` | The stand. `none` cuts the bottom flat instead |
| `back` | `plain`, `mirror` | `plain` leaves small details (eyes, buttons) and outlines off the back |
| `parts` | a list | Regions that get their own shape — see below |
| `tuning.height_mm` | 5–500 | Total height of the piece in millimetres |
| `tuning.thickness_scale` | 0.1–3 | Make the whole piece deeper or shallower |
| `tuning.base_scale` | 0.5–3 | Stand width compared with the drawing's width |
| `tuning.smooth` | 0–10 | Surface smoothing (0 keeps every wobble) |
| `tuning.paint_outlines` | `true`, `false` | Whether outline strokes are painted on |

A part looks like this:

```json
{ "name": "wings", "regions": [4, 5], "build": "inflate", "thickness": "thin", "layer": "back" }
```

- `build`: `inflate` (own puffy shape), `lathe` (own round shape), `slab` (own
  flat plate), `paint` (colour only — what every unlisted region is), `skip`
  (leave it out completely).
- `layer`: `front` (on top of the body), `middle` (beside it), `back` (behind it).

A misspelled setting is refused with a message that names it.

## What ends up in the folder

| File | What it is for |
|---|---|
| `<name>.glb` | The model with colours — Blender, Windows 3D Viewer, PowerPoint, game engines |
| `<name>.stl` | Shape only — what 3D-printer software wants |
| `<name>.ply`, `<name>.obj` | The model with colours for other 3D programs |
| `preview.png` | Front, side, back and three-quarter pictures |
| `viewer.html` | Double-click to turn the piece around in a web browser (works offline) |
| `recipe.json` | The recipe that was used; edit and rebuild |
| `regions.png` | The sketch as numbered colour areas |
| `prompt.txt`, `reply_schema.json` | Exactly what a model was (or would be) asked |
| `response.txt` | Exactly what the model answered, if one did |
| `report.json` | Warnings, sizes, timings |
| `<name>.blend`, `<name>_render.png` | Only when Blender was found |

## When something looks wrong

| What you see | Where to look | What to try |
|---|---|---|
| Parts of the drawing missing, or paper included | `regions.png` | Cleaner background; close gaps in the outline; `--work-size 192` for fine detail |
| Regions are right but the piece is the wrong kind of thing | `recipe.json`, `response.txt` | Edit `recipe.json` and rebuild with `--recipe`; make the description more specific |
| Too thin / too fat | `recipe.json` | `thickness`, or `tuning.thickness_scale` |
| A wing or shield is just painted on | `recipe.json` | Add it to `parts` with its region numbers |
| "Model unavailable" warning | the message itself | Is the model server running? Right address and model name? |
| No `.blend` file | `sketch2piece check` | Install Blender, or pass `--blender-path` |
| A plain error line | the line itself | It says what was wrong and usually what to try |

## Privacy and safety

- Everything runs on your computer. Nothing is sent anywhere unless you point
  `--model-url` at another machine — then only the description, the table of
  regions and a simplified region picture go to that address. The original
  sketch file is never sent.
- No accounts, no telemetry, no keys stored in files.
- The tool never installs or downloads anything by itself.

## For developers

- `contracts/` holds the typed interface of every module; `plan/plan.md` the
  design. Modules talk only through those contracts.
- `sketch2piece/` holds the six modules: `sketch`, `interpret`, `shape`,
  `export`, `blender`, `pipeline`.
- Tests (black-box, written from the contracts):

  ```powershell
  .\.venv\Scripts\python.exe -m pip install pytest hypothesis faker
  .\.venv\Scripts\python.exe -m pytest
  ```

- A new kind of model needs no change to the tool: anything with a
  `complete(prompt) -> str` method can be passed to
  `sketch2piece.interpret.interpret`.
