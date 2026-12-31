# sketch2piece

Turn a small, rough colour sketch and a few words into a 3D board-game piece —
on your own computer, with no accounts and no cloud service.

```
dragon.png  +  "a green dragon with red wings"   →   out/dragon/dragon.glb, sprite sheet, .stl, preview.png, viewer.html …
```

The pieces are made to be **used in a game**: the colours travel inside the
model file, and a ready-made sheet of pictures lets a game with no 3D engine
show the piece from any side. Pieces can **wear items** - armour, a weapon, a
hat - that are added, changed and taken off again as the game goes on. The
tool can also run as a **small server on your own network**, so another
application - on another computer - can ask it for pieces.

**It stays the player's drawing.** The tool works out depth and nothing else.
The front of the piece shows the drawing itself - every wobbly stroke,
scribbled fill and stray mark - not a tidied or recoloured version of it. If a
drawing is lopsided, so is the piece. That is on purpose: the person who drew
it should recognise their own work.

It will not be perfect. A front-view sketch has no depth in it, so thickness and
the back of the piece are educated guesses. The aim is a recognisable piece every
time, which you can then nudge by editing a small text file.

## How it works

| Step | What happens | Who does it |
|---|---|---|
| 1. Read the sketch | Finds the drawing on the paper and splits it into numbered colour areas ("regions"); item drawings are stacked on top | our code |
| 2. Get the recipe | Decides what kind of piece it is and which regions are wings, shields, hats… | a small AI model **or** built-in keyword rules |
| 3. Build the shape | Puffs up, spins or slabs the outline, adds a stand, and paints the front with the drawing itself | our code (the algorithm) |
| 4. Write the files | 3D model files, a four-view picture, a 3D viewer page, a sprite sheet | our code |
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

Five rough example sketches are in `examples\`, and twelve finger-drawn,
phone-style doodles in `examples\doodles\` (`make_examples.py` and
`make_doodles.py` redraw them). Pictures of what the tool makes from the
doodles - each drawing next to its piece - are in `docs\doodle-test\`.

A piece takes a few seconds with the built-in rules; with a model, add however
long the model takes to answer.

Useful extras on the `build` command:

| Option | What it does |
|---|---|
| `--height 60` | Total height of the piece in millimetres (default 40) |
| `--mesh-step 4` | Coarser surface, far fewer triangles, smaller files - the colours stay just as sharp. 1 = finest, 8 = lightest. Default 2 |
| `--sprites 32` | How many directions the sprite sheet shows (default 16; 0 = no sprite sheet) |
| `--work-size 384` | Read the sketch in more detail (default 256) |
| `--formats glb,stl` | Write only these model files |
| `--item sword.png,placement=beside` | Put an item on the piece - see "Items" below. Can be given several times |
| `--questions basic` | With an AI model: ask it only three multiple-choice questions (what kind of piece, how thick, which stand). Quicker, and more dependable with a very small model |

### Tips for sketches

- One object, seen from the front, on plain paper or a plain background.
- Flat colours work best. Outlines are fine. Small is fine (a 200-pixel doodle
  from Paint is plenty).
- Outlines do not have to be perfectly closed: a small opening is treated as
  closed (a warning says when that happened). A wide opening is left open on
  purpose - a letter C is not a disc.
- Thin things are kept: whiskers, hairs and dots are built as thin as the model
  allows, never dropped.
- A piece is always the height you ask for, so a very wide, low drawing gives a
  very wide piece.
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
picture that goes with it); add `--questions basic` for the short question. Put
the question to a model, save its answer in a text file, then:

```powershell
.\.venv\Scripts\python.exe -m sketch2piece build --sketch examples\dragon.png --desc "a green dragon with red wings" `
    --model file --response out\dragon\answer.txt
```

If a model cannot be reached, the tool says so and carries on with the built-in
rules. Add `--strict-model` to make it stop instead.

**Model size.** The form is small on purpose so that models under 4B parameters
can fill it in. Models that can see images (Qwen3-VL 2B, Qwen3.5 2B) get the
numbered region picture as well as the text; text-only models (Qwen3 1.7B) work
from the text table alone. For the smallest models use `--questions basic`:
three multiple-choice answers instead of a list of parts.

Whatever a model answers, it cannot spoil the drawing: it can never take the
piece's main body away or leave out anything that was drawn, a drawing is only
"spun" like a pawn when its two sides match, and "no base" or "square base"
typed in the description wins over the model's own idea. Each time the tool
overrules a model it says so in the warnings. An answer that stops in the
middle (small models do that) is used as far as it got.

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
| `tuning.base_scale` | 0.5–3 | Stand width compared with the drawing's width (default 0.85: a little narrower than the piece) |
| `tuning.mesh_step` | 1–8 | How coarse the surface is (see `--mesh-step`) |
| `tuning.texture_size` | 256–4096 | Size of the colour picture that travels with the model (default 2048) |
| `tuning.smooth` | 0–10 | Surface smoothing (0 keeps every wobble) |
| `tuning.paint_outlines` | `true`, `false` | Whether outline strokes are painted on |
| `tuning.flat_colors` | `true`, `false` | `true` paints each area in one flat colour instead of showing the drawing itself (default `false`) |

A part looks like this:

```json
{ "name": "wings", "regions": [4, 5], "build": "inflate", "thickness": "thin", "layer": "back" }
```

- `build`: `inflate` (own puffy shape), `lathe` (own round shape), `slab` (own
  flat plate), `paint` (colour only — what every unlisted region is), `skip`
  (leave it out completely — only you can choose this here; a model cannot).
- `layer`: `front` (on top of the body), `middle` (beside it), `back` (behind it).

A misspelled setting is refused with a message that names it.

## Items - armour, weapons and anything else a piece picks up

During a game a piece can gain things and lose them again. Each thing is an
**item**: one more small drawing, plus where it goes and how it is worn. Three
things can be done with items: **add** one, **remove** one, **change** one
(move, turn, resize, wear it differently, hide it, or swap its drawing).

A piece with items is always built again from the drawings - the piece's own
and the items' - never by cutting up the old model. So taking an item off gives
back exactly the piece as it was. A piece can wear up to 12 items.

**How an item is worn**

| `placement` | What it does | Good for |
|---|---|---|
| `front` (default) | Its own shallow shape lying on the front of the piece | shield, chest plate, mask |
| `beside` | In line with the piece, joined on at its edge | sword held out, hat on top |
| `behind` | Behind the piece; only what sticks out is seen | cape, wings, backpack |
| `painted` | Colour on the surface only, no shape of its own | scar, tattoo, war paint |
| `erase` | A rubber: removes what the drawing covers | a bite out of it, a lost arm |

**Where it goes.** The easy way: let the player draw the item on a see-through
canvas the same shape as the piece's drawing (on top of a faint copy of the
piece). Then it lands exactly where it was drawn and no numbers are needed.
For a stand-alone picture give the position: `x` and `y` are the centre of the
item, from 0 to 1 across and down the piece's picture (values below 0 or above
1 put it outside the picture - a hat above the head); `scale` is its height as
a share of the picture's height; `rotate` turns it clockwise in degrees;
`flip` mirrors it.

**Good to know**

- An item never changes the piece itself. The piece keeps its size, its
  detail and its colours; only what the item covers is hidden.
- The space between a piece and an item held beside it stays empty. An item
  that does not touch the piece hangs in the air next to it - fine in a game,
  not for a 3D printer.
- The stand goes under the lowest thing drawn. A cape that hangs below the
  piece's feet reaches the stand and the piece becomes taller by that much.
- An item placed very far from the piece, or one several times its size, makes
  the whole thing be read more coarsely; a warning says so.

**On the command line**

```powershell
.\.venv\Scripts\python.exe -m sketch2piece build --sketch examples\doodles\robot.png --desc "a robot" `
    --item examples\doodles\crown.png,placement=beside,x=0.5,y=0.0,scale=0.22 `
    --item examples\doodles\sword.png,placement=beside,x=0.93,y=0.52,scale=0.55,rotate=25
```

Next to the piece you then also find `outfit.json` (the list of items and how
they are worn) and `base_recipe.json` (the recipe of the piece without items -
the one to edit and to pass to `--recipe`). Run the same command without an
`--item` and the piece is exactly as it was before.

**Through the server (Python client)**

```python
piece = s2p.build("knight.png", "a knight")

piece = s2p.add_item(piece["id"], "helmet.png")                          # drawn on the piece's canvas
piece = s2p.add_item(piece["id"], "sword.png", placement="beside", x=0.9, y=0.45, scale=0.5)
piece = s2p.change_item(piece["id"], "sword", rotate_deg=30)             # turn it
piece = s2p.change_item(piece["id"], "helmet", hidden=True)              # take it off but keep it
piece = s2p.remove_item(piece["id"], "sword")                            # gone for good

s2p.download(piece["id"], "assets/knight", keys=["glb", "sprites", "sprites_meta"])
```

Each call returns when the piece has been rebuilt, with the new list of files.
Until then the server keeps handing out the old model, so the game never sees
a half-finished piece; if a change cannot be built, the piece stays exactly as
it was and the call says why.

From another language these are `POST /api/pieces/<id>/items`,
`PATCH /api/pieces/<id>/items/<item id>` and
`DELETE /api/pieces/<id>/items/<item id>` - see `contracts/server.yaml`.

## What ends up in the folder

| File | What it is for |
|---|---|
| `<name>.glb` | The model with its colour picture packed inside — **one file that carries everything**. Blender, game engines, 3D renderers, Windows 3D Viewer, PowerPoint |
| `<name>_sprites.png`, `<name>_sprites.json` | The piece pictured from all round on a transparent background, and a small description of the sheet — for games that draw flat pictures |
| `<name>.stl` | Shape only — what 3D-printer software wants |
| `<name>.obj`, `<name>.mtl`, `<name>_texture.png` | The model for other 3D programs; keep the three files together |
| `<name>.ply` | The model with a colour per point (Blender, MeshLab) |
| `preview.png` | Front, side, back and three-quarter pictures |
| `viewer.html` | Double-click to turn the piece around in a web browser (works offline) |
| `recipe.json` | The recipe that was used; edit and rebuild |
| `outfit.json`, `base_recipe.json` | Only with items: what the piece wears, and the recipe of the piece itself without the items (with items, edit this one) |
| `regions.png` | The sketch as numbered colour areas |
| `prompt.txt`, `reply_schema.json` | Exactly what a model was (or would be) asked |
| `response.txt` | Exactly what the model answered, if one did |
| `report.json` | Warnings, sizes, timings |
| `<name>.blend`, `<name>_render.png` | Only when Blender was found |

## When something looks wrong

| What you see | Where to look | What to try |
|---|---|---|
| Parts of the drawing missing, or paper included | `regions.png` | Cleaner background; `--work-size 384` for fine detail |
| A drawn shape came out as a hollow loop | the warnings in `report.json` | Its outline has a wide opening. Small openings are closed for you (a warning says so); wide ones are left open on purpose. Close the outline in the drawing |
| An item is in the wrong place, or cannot be seen | `outfit.json`; warnings starting with `items:` | Change `x`, `y`, `scale`, `rotate` or the placement |
| Regions are right but the piece is the wrong kind of thing | `recipe.json`, `response.txt` | Edit `recipe.json` and rebuild with `--recipe`; make the description more specific |
| Too thin / too fat | `recipe.json` | `thickness`, or `tuning.thickness_scale` |
| A wing or shield is just painted on | `recipe.json` | Add it to `parts` with its region numbers |
| "Model unavailable" warning | the message itself | Is the model server running? Right address and model name? |
| Files too big, or a game slows down | `report.json` (triangle count) | `--mesh-step 4` or `8`; the colours stay sharp |
| Colours missing in another program | which file you opened | Use the `.glb`. With `.obj`, keep the `.mtl` and `_texture.png` next to it |
| No `.blend` file | `sketch2piece check` | Install Blender, or pass `--blender-path` |
| Another computer cannot reach the server | the address the server printed when it started | Start it with `--host 0.0.0.0`; allow the port in the server computer's firewall; open `http://<address>:8765/api/health` in a browser to test |
| "Unauthorized" from the server | — | The server has a password set; the caller must use the same one |
| "Busy" when changing an item on the server | — | Another change of the same piece is still being built; try again in a moment |
| "NotChangeable" from the server | — | The server no longer has that piece's drawings; make the piece again |
| The server says at start that it "left pieces alone" | the `served` folder | Those pieces were saved by a different version of the tool. Nothing was deleted; they are not listed. Run the version that made them, or delete their folders by hand |
| A warning says the model's answer was "cut off" | `response.txt` | The model stopped mid-answer; what it had finished was used. If it happens often, raise the answer-length limit in the model server's own settings, or use `--questions basic` |
| "The picture could not be analysed" followed by a technical name in brackets (such as `TypeError`) | the line itself | That is a fault in the tool, not in the picture. Try the same picture without items or at another `--work-size`, and pass the exact line on to whoever maintains the tool |
| A plain error line | the line itself | It says what was wrong and usually what to try |

## Using the pieces in a game

**Do the colours come with the model?** Yes. The `.glb` file holds the shape,
the colour picture (texture) and how the picture wraps onto the shape. Import
that one file and the piece looks as it does in `viewer.html` — no materials to
set up.

- **Blender:** File → Import → glTF 2.0, pick the `.glb`. (With Blender installed,
  the tool also writes a ready `.blend`.)
- **A game engine** (Godot, Unity, Unreal, …): drop the `.glb` into the project.
- **No engine at all:** two routes.

  1. **Sprite sheet — no 3D needed.** `<name>_sprites.png` is a grid of pictures
     of the piece, each from a different direction, on a transparent background.
     `<name>_sprites.json` says how the grid is laid out. Any program that can
     draw part of a picture can show the piece and turn it:

     ```
     frame  = round(angle_in_degrees / step_deg)  mod  frames
     column = frame mod columns          row = frame div columns
     cut out the rectangle at (column × frame_width, row × frame_height),
     size frame_width × frame_height, and draw it so that the pixel "anchor"
     inside it lands on the spot of the board where the piece stands
     ```

     Frame 0 is the front view. `mm_per_pixel` tells you the piece's real size,
     so pieces of different heights keep their proportions.

  2. **A lightweight 3D renderer.** Load the `.glb` with a small open-source
     library instead of a full engine: **three.js** for a game that runs in a
     web browser, **raylib** for C, C++, C# or Python. Both are free and need
     no account. `viewer.html` is itself a small from-scratch WebGL viewer and
     shows what such a renderer has to do.

Keep game models light with `--mesh-step`: 2 (the default) gives a detailed
model of roughly a hundred thousand triangles; 8 gives one of roughly ten
thousand, and the colours look the same because they live in the picture.

## Running it as a server on your network

The tool can run on one computer and be used from another — the same idea as a
local model server. Typical setup: the server runs on the computer that also
runs your model; your application runs anywhere on the same Wi-Fi.

**On the server computer** (once: copy this folder there and do the one-time
setup above), then:

```powershell
.\.venv\Scripts\python.exe -m sketch2piece serve --host 0.0.0.0 --model ollama --model-name qwen3-vl:2b
```

It prints the address other computers should use, for example
`http://192.168.1.50:8765`. Leave the window open; Ctrl+C stops it.

- Without `--host 0.0.0.0` only the server computer itself can reach it.
- Leave out the `--model…` options to use the built-in rules.
- The first time, the server computer's firewall may ask whether to allow it;
  it must be allowed on *private* networks for other computers to get through.
- **Try it from a browser:** open that address on any computer on the network.
  A small page lets you pick a sketch, type a description and download the
  result.

**From your own application (Python):** import the client — one file with no
other requirements. Either install this project next to your application, or
copy `sketch2piece\client\__init__.py` into it under a name such as
`sketch2piece_client.py`.

```python
from sketch2piece.client import Client          # or: from sketch2piece_client import Client

s2p = Client("http://192.168.1.50:8765")
print(s2p.health())                              # is it there?

piece = s2p.build("dragon.png", "a green dragon with red wings", mesh_step=4)
s2p.download(piece["id"], "assets/dragon", keys=["glb", "sprites", "sprites_meta"])
```

`build` returns when the piece is finished. `piece["files"]` lists everything
that was made; `download` with no `keys` fetches all of it; `bundle` gives one
zip.

**A quick test from the other computer** — the copied client file also runs as
a small program (server address, sketch, description, folder for the files):

```powershell
python sketch2piece_client.py http://192.168.1.50:8765 dragon.png "a green dragon" got
```

It prints what the server says about itself, builds one piece and saves every
file into `got`. If this works, your application will work the same way.

**From any other language:** it is ordinary web requests, described in
`contracts/server.yaml`. In short: `POST /api/pieces` with JSON
`{"sketch": "<the picture file as base64>", "description": "…"}`; the answer
lists the files; `GET` the ones you want.

**A password (recommended on any network you share).** Set the environment
variable `SKETCH2PIECE_TOKEN` to a password of your choice before starting the
server; callers must then send the same one (`Client(url, token="…")`, or set
the same variable where your application runs). Without it, anyone on the
network can use the server — it says so when it starts.

**What the server keeps.** Finished pieces, in a folder called `served` next to
where it was started — the newest 200; older ones are removed. **It also keeps
the drawings that were uploaded** (the piece's own and its items') and the
description that came with them, because a piece can only be rebuilt with
different items from its drawings. They are kept privately: no web address
hands them out, they are not in the zip, and they are deleted together with
the piece. If the drawings are personal, treat the `served` folder on the
server computer accordingly. A caller can never choose where files go on the
server, which model it asks or which programs it runs; those are fixed when
you start it.

**Stopping and starting again.** Finished pieces are there again after a
restart, items included. A piece that was still being made when the server
was stopped or crashed is not: its half-made folder, drawing included, is
removed the next time the server starts, and the server says how many it
removed. Run only **one server per `served` folder** — a second one started
on the same folder would clear away pieces the first is still making.

## Privacy and safety

- Everything runs on your computer. Nothing is sent anywhere unless you point
  `--model-url` at another machine — then only the description, the table of
  regions and a simplified region picture go to that address. The original
  sketch file is never sent.
- No accounts, no telemetry, no keys stored in files.
- A `.blend` file written by Blender records the folder it was saved in. Start
  the server with `--blender off` if you do not want `.blend` files handed out.
- The tool never installs or downloads anything by itself.
- The server is for your own home or office network, never the internet. It has
  no encryption of its own, so on the network the password and the pictures
  travel readable. By default it is not reachable from other computers at all.

## For developers

- `contracts/` holds the typed interface of every module; `plan/plan.md` the
  design. Modules talk only through those contracts.
- `sketch2piece/` holds the nine modules: `sketch`, `interpret`, `shape`,
  `items`, `export`, `blender`, `pipeline`, `server`, `client`.
- Tests (black-box, written from the contracts):

  ```powershell
  .\.venv\Scripts\python.exe -m pip install pytest hypothesis faker pyyaml
  .\.venv\Scripts\python.exe -m pytest
  ```

- A new kind of model needs no change to the tool: anything with a
  `complete(prompt) -> str` method can be passed to
  `sketch2piece.interpret.interpret`.
