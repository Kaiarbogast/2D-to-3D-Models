# sketch2piece — plan

## Goal
A rough colour sketch plus a few words in, a 3D board-game piece out — as files a
game can use directly, with the colours travelling inside the model file. Runs on
the user's own computer. Sloppy best guesses are acceptable; a result every time
matters more than a perfect result some of the time.

## Decisions (made on the user's behalf, 2026-12-30 / 31)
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
- **Quality before speed (user, 2026-12-30): up to about a minute per piece is
  fine.** The drawing is therefore read at twice the earlier detail (256 instead
  of 128 working pixels). The time is not the limit; file size is, see next point.
- **Made for use in a game (user, 2026-12-30).** Everything the model needs comes
  with it:
  - the colours are a **texture picture packed inside the `.glb`** (one file that
    Blender, game engines and lightweight renderers all read), with the `.obj`
    getting the same picture as a companion file;
  - because the colour lives in the picture, the 3D surface itself can be
    **coarser and much smaller** (`mesh_step`) without the colours going blurry;
  - the model is **watertight** (no pinch points), which printers and engines want.
- **The game has no engine (user, 2026-12-30).** Two ways to show a piece without
  one, both written by this tool:
  - a **sprite sheet** — the piece pictured from 16 directions on a transparent
    background, plus a small description file. A game that can draw a picture can
    use it; no 3D needed at all.
  - the **textured `.glb`**, for a lightweight renderer: the tool's own
    `viewer.html` is a from-scratch WebGL viewer that can be reused for a
    browser game; three.js (browser) and raylib (C / C++ / C# / Python) are the
    one-or-two open-source options if a ready-made renderer is preferred. Which
    one depends on what the game is written in — still an open question.

- **Usable from another application, over the local network (user, 2026-12-31).**
  The tool can run as a small server on one machine - started with one command,
  like a local model server - and be called from a program on another machine:
  - the **server** speaks ordinary web requests (described in
    `contracts/server.yaml`), so any language can use it, and it serves a small
    web page for trying it from a browser;
  - the **client** is one Python file with no dependencies that the other
    application imports (or copies in);
  - it listens only on its own machine unless started with `--host 0.0.0.0`;
    a shared password is optional (environment variable `SKETCH2PIECE_TOKEN`)
    and the server warns when it is open to the network without one;
  - a caller can never name a file, folder, program or network address on the
    server: where pieces are kept, which model is asked and where Blender is
    are fixed when the server is started.

## How a piece is made
```
sketch.png + "a green dragon with red wings"
   │
   ▼  sketch      find the drawing, split it into numbered colour regions
   ▼  interpret   description + regions → recipe  (model, or rules, or a file)
   ▼  shape       outline + recipe → 3D model     (puff up / spin / slab, stand,
   │                                               colours, texture picture)
   ▼  export      .glb .stl .ply .obj(+.mtl +texture), preview.png, viewer.html,
   │              sprite sheet (.png + .json)
   ▼  blender     optional: .blend + render
out/dragon/   …plus recipe.json (editable), regions.png, prompt.txt, report.json
```
`pipeline` runs these in order and is the command line.

Used over the network, the same thing happens on the server machine:
```
your application ──(client module, or any web request)──▶ server ──▶ pipeline ──▶ files
        ▲                                                   │
        └──────────── model, texture, sprites, zip ◀────────┘
```

## Modules (one contract each, in `contracts/`)
| Module | Plain-language job | Contract |
|---|---|---|
| sketch | Reads the picture; separates drawing from paper; numbers the colour areas; works out which areas are outline strokes, which are small details and what each one sits inside | `contracts/sketch.py` |
| interpret | Gets the recipe: asks a model if configured, otherwise keyword rules; never fails on a bad answer | `contracts/interpret.py`, `contracts/recipe.py` |
| shape | Our geometry algorithm: builds the 3D model from outline + recipe, colours it and makes its texture picture | `contracts/shape.py`, `contracts/mesh.py` |
| export | Writes the model files, the four-view picture, the offline 3D viewer page and the sprite sheet | `contracts/export.py` |
| blender | Finds Blender and runs it in the background for a `.blend` and a render | `contracts/blender.py` |
| pipeline | Runs everything, saves one folder per piece, command line, plain-language messages | `contracts/pipeline.py` |
| server | Runs the tool as a service on the local network: takes a sketch and description by web request, builds the piece through the pipeline, keeps the results and hands the files out | `contracts/server.py`, `contracts/server.yaml` |
| client | One dependency-free Python file another application imports to use a server | `contracts/client.py` |

Shared conventions: millimetres; X right, Y up, Z toward the viewer; picture row 0
is the top; region id 0 is background; texture positions count from the picture's
top-left corner. Every expected failure is a subclass of `Sketch2PieceError`.

## Contract revision 2 (2026-12-31) — what changed and why
| Change | Why |
|---|---|
| Each region records what it sits **inside**, looking through outline strokes | Every outlined shape used to count as "inside its outline", so wings and hats were mistaken for small details and lost their colour on the back |
| Outline / detail rules no longer depend on the working size | The same drawing was classified differently at different detail levels |
| Default detail doubled (256), surface step `mesh_step` 2, texture 2048 px | User accepted longer builds for quality; texture keeps colour crisp while the mesh stays small |
| Model carries a texture picture and its wrapping | So colours arrive in Blender, game engines and renderers without setup |
| No dark band round the rim; narrower stand (0.85 of the drawing's width) | Seen in the first real previews: heavy black edge in side view, stand wider than the piece |
| Always watertight | The first high-detail dragon had a pinch point |
| Sprite sheet output | The game has no engine: a sheet of pictures needs no 3D at all |
| `--think`, `--mesh-step`, `--sprites` on the command line | Reach the new settings without editing files |
| File names: no trailing line break, no Windows device names (CON, NUL, …) | Found by the black-box tests |
| New `server` and `client` modules | User wants to call the tool from another application, running on another machine on the local network |

## Where to look when something is wrong
- **Wrong regions / missing parts of the drawing** → `regions.png` (sketch module;
  try `--work-size`, a cleaner background).
- **Right regions, wrong idea of the piece** → `recipe.json`, `prompt.txt`,
  `response.txt` (interpret module / the model). Fix by editing `recipe.json` and
  rebuilding with `--recipe`.
- **Right recipe, wrong shape** → shape module; `report.json` lists warnings.
- **Files too big / build too slow** → raise `--mesh-step` (coarser surface, same
  colours) or lower `--work-size`.
- **Colours missing in another program** → use the `.glb`; for `.obj` keep the
  `.mtl` and `_texture.png` files next to it.
- **No `.blend`** → Blender not found; `sketch2piece check` says what it sees.
- **Another machine cannot reach the server** → was it started with
  `--host 0.0.0.0`? Is the address the one the server printed at start-up? Is
  the server machine's firewall allowing the port (8765 by default)? Open
  `http://<server address>:8765/api/health` in a browser on the other machine:
  an answer means the network path works.
- **"Unauthorized" from the server** → the server has a password set
  (`SKETCH2PIECE_TOKEN`); the caller must send the same one.
- **A request fails on the server** → the answer carries a plain-language
  error; the server's window shows one line per request; each piece's folder
  under the server's data folder holds the same troubleshooting files as a
  local build.

## Security and data
- Nothing leaves the computer unless a model server address on another machine is
  configured; then only the description, the region table and a simplified region
  picture go to that address. No telemetry, no accounts, no keys stored in files.
- Pictures are size-checked before decoding. File names are restricted to safe
  characters so output cannot land outside the chosen folder. Blender is started
  with a fixed argument list, never through a command shell.
- The viewer page and the sprite files are self-contained: they load nothing from
  the internet.
- **The server.** By default it is reachable only from its own machine. Opened
  to the network it accepts requests from anyone on that network unless a shared
  password is set - set one on any network you do not fully control. It is meant
  for a home or office network, never for the internet: it has no encryption of
  its own, so the password and the pictures travel readable inside the network.
  What it stores: the finished pieces (models, pictures, recipe, the description,
  the exact prompt and the model's reply) in its data folder, at most 200 before
  the oldest are removed; the uploaded sketch itself is deleted as soon as the
  piece is built. Deleting a piece through the server removes its folder.
  Requests are size-limited, queued, and can only ever read files the server
  itself wrote for a piece.

## Definition of done
Full test suite green: contract tests, property-based tests (Hypothesis) and bulk
fake-data tests (Faker) per module, written black-box from the contracts, plus an
end-to-end run.

## Not in this version
Multiple views of the same object, photos of real objects, articulated or
multi-piece models, animation, automatic print supports, a game renderer of our
own beyond the viewer page; for the server: user accounts, encryption (HTTPS),
use across the internet.
