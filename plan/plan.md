# sketch2piece — plan

## Goal
A rough colour sketch plus a few words in, a 3D board-game piece out — as files a
game can use directly, with the colours travelling inside the model file. Runs on
the user's own computer. Sloppy best guesses are acceptable; a result every time
matters more than a perfect result some of the time.

The pieces are for a party game: players draw on their phones, and during the game
a piece picks up and loses items (armour, weapons, hats), each of them one more
drawing.

## The one rule above the others: it stays the player's drawing
(user, 2026-12-31: "we want the 3-D renderings to match the sketches as well as
possible … not improve upon them, that way it feels like the player was the
creative one.")

The tool works out **depth** and reads the drawing correctly. It never tidies,
recolours, straightens, makes symmetric or fills in. Concretely:
- the front of every model shows the **player's own picture**, stroke for stroke,
  not flattened colours;
- an outline the player did not quite close still makes a solid shape, but **no
  ink is added** to the picture;
- a stroke standing on its own (a stick figure's arm) keeps the colour it was
  drawn in, all the way round;
- nothing a model or a keyword can say may wreck the drawing: a drawing that is
  not round is never "spun", and the main body is never taken away;
- things tried and **rejected** because they improve on the player: tinting
  unfilled areas, smoothing over scribble gaps, spinning round-looking drawings
  automatically.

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

- **Items: add, take off, change (user, 2026-12-31).** A piece is kept as its
  drawings: the piece's own drawing plus one drawing per item. Every change -
  putting an item on, taking it off, moving / turning / resizing it, hiding it,
  changing how it is worn - **rebuilds the piece from those drawings** (a few
  seconds, no AI model asked again). So taking an item off gives back exactly
  the piece as it was, and nothing is ever cut out of or glued onto an old
  model. An item is worn in one of five ways: in front (shield, chest plate),
  beside (sword held out, hat), behind (cape, wings), painted on (scar, war
  paint), or as an eraser that removes what it covers (a bite, a lost arm). The
  piece keeps its size and its place on the stand when it picks something up.
- **Weak and slow models.** Besides the full question there is a short one
  (`--questions basic`): three multiple-choice answers, a prompt of a few
  hundred words. The guards above apply whichever is used.

## How a piece is made
```
sketch.png + "a green dragon with red wings"
   │
   ▼  sketch      find the drawing, split it into numbered colour regions,
   │              keep the player's picture alongside
   ▼  interpret   description + regions → recipe  (model, or rules, or a file)
   ▼  shape       outline + recipe → 3D model     (puff up / spin / slab, stand,
   │                                               the player's picture as texture)
   ▼  export      .glb .stl .ply .obj(+.mtl +texture), preview.png, viewer.html,
   │              sprite sheet (.png + .json)
   ▼  blender     optional: .blend + render
out/dragon/   …plus recipe.json (editable), regions.png, prompt.txt, report.json
```
`pipeline` runs these in order and is the command line.

With items, two steps are added and the AI step is skipped after the first build:
```
piece drawing + item drawings + outfit (who wears what, where)
   ▼  sketch      stack the item drawings on the piece's drawing, read the stack
   ▼  items       extend the piece's saved recipe with one part per item
   ▼  shape → export → (blender)        as above
```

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
| interpret | Gets the recipe: asks a model if configured (long or short question), otherwise keyword rules; never fails on a bad answer; refuses answers that would wreck the drawing | `contracts/interpret.py`, `contracts/recipe.py` |
| items | What a piece wears: add / take off / change an item, and how the piece's recipe is extended to build the items. Bookkeeping only - no pictures, no files | `contracts/items.py` |
| shape | Our geometry algorithm: builds the 3D model from outline + recipe, colours it and makes its texture picture | `contracts/shape.py`, `contracts/mesh.py` |
| export | Writes the model files, the four-view picture, the offline 3D viewer page and the sprite sheet | `contracts/export.py` |
| blender | Finds Blender and runs it in the background for a `.blend` and a render | `contracts/blender.py` |
| pipeline | Runs everything, saves one folder per piece, command line, plain-language messages | `contracts/pipeline.py` |
| server | Runs the tool as a service on the local network: takes a sketch and description by web request, builds the piece through the pipeline, keeps the results and hands the files out; puts items on a finished piece, changes them and takes them off | `contracts/server.py`, `contracts/server.yaml` |
| client | One dependency-free Python file another application imports to use a server (make a piece, fetch its files, add / change / remove items) | `contracts/client.py` |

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

## Contract revision 3 (2026-12-31) — what changed and why
Tested first on twelve phone-style doodles (`examples/doodles/`); version 1 rated
them 1.5 to 4.5 out of 5.
| Change | Why |
|---|---|
| The player's own picture travels with the region map and is shown on the front of the model | Fidelity rule: flattened colours lost the hand-drawn look |
| An outline that is nearly closed counts as closed (no ink added) | The doodle cat's head had a small gap and was built as an empty wire loop |
| Coloured lines drawn round or across a shape count as outline strokes, like black ones | A brown line round a tree top was built as a raised band |
| A stroke on its own keeps its colour all round | Stick-figure limbs were being recoloured at the edges |
| A drawing is only "spun" when it is symmetric and solid; the main body can never be taken away by a model's answer | Spinning turned the doodle crown into a drum; small models sometimes drop the biggest region |
| Short question for small models (`--questions basic`) | Faster and more reliable with weak models |
| A part worn in front no longer thickens the body where it sticks out | Needed for flat items such as a sword held in front |
| Nothing drawn is lost: a feature too thin for the building grid is built as thin as the grid allows instead of being left out | Whiskers, hairs and dots were vanishing; the stated height and the drawing's real height disagreed |
| The building grid goes by the drawing's longer side, not its height alone | A single drawn line became a model of two million triangles and took half a minute |
| The client passes the server's error wording on unchanged (the password is still blotted out) | The calling game should see what the server actually said |

### Revision 3.1 (2026-12-31) — rulings and gaps found while building revision 3
| Change | Why |
|---|---|
| The kept picture is never smaller than the player drew it | Two sentences of the rule disagreed; a drawing could lose a tenth of its sharpness |
| An item is kept wherever it is placed, also wholly beside or above the piece's picture | A sword held out beside a piece whose drawing fills its picture vanished |
| The server marks every piece folder as its own and, when it starts, removes folders of pieces that were never finished | A piece being made when the server was killed left its folder - with the player's drawing - on disk for good |
| The Blender hand-off clears its own temporary folders older than two hours before each job | A job killed outright cannot tidy up after itself |
| A warning when the word "pawn" could not be followed; an explicit "no base" / "square base" in the description beats a model's answer | Someone who typed it should know why, and a weak model must not overrule the player's own words |
| A piece keeps its own detail while it wears items: the working picture grows (up to twice the working size) instead of the piece being squeezed to make room | A sword held beside a piece made the piece itself about a quarter coarser, and small areas could change character |
| The paper between a piece and an item held beside it is never filled in: what counts as drawing is settled picture by picture | A sword held close beside the dragon closed off the gap between them, and the tool built a solid white slab there that nobody drew |
| A piece keeps its own areas when it wears an item: small areas are not merged away and solid shapes do not turn into outlines because of what lies next to them | With a cape behind the piece, about one in seven of the piece's own areas disappeared and some changed character |
| A model's answer that was cut off in the middle is still used as far as it got | Small models often stop mid-answer; the whole answer was thrown away although its first lines were fine |
| A model can no longer choose to leave out ("skip") part of the drawing; it stays on the piece as colour | A weak model's guess deleted the eyes a player had drawn |
| `prompt --questions basic`; one rule for an item's default name on the command line and in the client | The short question could not be written out by hand; the two default names differed for awkward file names |
| Items: new `items` module, stacked drawings in `sketch`, outfit in `pipeline`, three item requests in `server` and `client` | User wants to add, remove and modify armour, weapons and other items during the game |
| The server keeps the uploaded drawings with the piece (privately) | A piece can only be rebuilt with different items from its drawings |

## Where to look when something is wrong
- **Wrong regions / missing parts of the drawing** → `regions.png` (sketch module;
  try `--work-size`, a cleaner background).
- **Right regions, wrong idea of the piece** → `recipe.json`, `prompt.txt`,
  `response.txt` (interpret module / the model). Fix by editing `recipe.json` and
  rebuilding with `--recipe`.
- **Right recipe, wrong shape** → shape module; `report.json` lists warnings.
- **A drawn shape came out as a hollow loop** → its outline has a wide opening;
  the warnings say when an opening WAS treated as closed. Wider openings stay
  open on purpose (a letter C is not a disc).
- **An item is in the wrong place or missing** → `outfit.json` in the piece's
  folder (position `x`, `y`, `scale`, `rotate_deg`, how it is worn); warnings
  starting with `items:` say when nothing of an item is visible.
- **A piece changed size or shape when an item was added** → the piece's own
  recipe is `base_recipe.json`; the recipe with the items is `recipe.json`.
- **"Busy" / "NotChangeable" when changing an item on the server** → another
  change of the same piece is still running (try again), or the server no
  longer has that piece's drawings (make the piece again).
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
  the oldest are removed - **and, since revision 3, the uploaded drawings
  themselves** (the piece's and each item's), because a piece can only be
  rebuilt with other items from its drawings. The drawings are never handed out
  by any address and are deleted with the piece; an item's drawing is deleted
  when the item is taken off. Deleting a piece through the server removes its
  whole folder.
  Requests are size-limited, queued, and can only ever read files the server
  itself wrote for a piece.

## Definition of done
Full test suite green: contract tests, property-based tests (Hypothesis) and bulk
fake-data tests (Faker) per module, written black-box from the contracts, plus an
end-to-end run.

## Not in this version
Multiple views of the same object, photos of real objects, articulated or
multi-piece models, animation, automatic print supports, items that move on their
own (an item is part of the rebuilt model, not a separate object), a game renderer of our
own beyond the viewer page; for the server: user accounts, encryption (HTTPS),
use across the internet.
