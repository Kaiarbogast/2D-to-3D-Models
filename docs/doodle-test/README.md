# Doodle test sheets

Pictures from testing the tool on twelve finger-drawn, phone-style doodles
(`examples/doodles/`). Each sheet shows the drawing next to the piece that was
built from it.

| File | What it shows |
|---|---|
| `0-the-doodles.png` | The twelve doodles |
| `1-version1-a/b/c.png` | The first results, before any improvement |
| `2-before-after-a/b/c.png` | Before and after the first round of fixes |
| `3-puffed-vs-spun.png` | The same drawings puffed up and spun like a pawn |
| `4-revision2-a/b/c.png` | Results with revision 2 (textured models) |
| `5-items-on-doodles.png` | A crown and a sword put on two doodles |
| `6-small-model-answers.png` | Pieces built from deliberately sloppy answers of the kind a very small AI model gives, with the short and the full question |
| `7-items-revision3.png` | Items in revision 3: a sword held close beside a piece, a cape behind, a crown, and a hole rubbed out |
| `8-revision3-a/b/c.png` | All twelve doodles with revision 3: the front of each piece shows the drawing itself |
| `9-first-version-vs-revision3-a/b/c.png` | Each drawing next to its first-version result and its revision 3 result |

## How the results were rated

Each piece was rated from 1 to 5 on one question: does it look like the
player's drawing, in 3D? These are the tool author's own ratings, not
measurements.

| Doodle | First version | Revision 3 | What changed |
|---|---|---|---|
| cat | 1.5 | 4 | Was a wire frame; now a solid head with the face as drawn |
| pizza | 4 | 4.5 | The scribbled filling shows as drawn |
| ghost | 4 | 4.5 | Outline and eyes exactly as drawn |
| robot | 3.5 | 4.5 | Crisp face and chest panel, straight from the drawing |
| tree | 3 | 4 | The scribble strokes are kept instead of a flat green blob |
| stickman | 3 | 4 | Limbs are black on both sides; the head is solid |
| sword | 3.5 | 4.5 | Blade lines and grip as drawn |
| mushroom | 3.5 | 4 | Cap streaks and spots as drawn |
| snake | 4.5 | 4.5 | Was already good |
| house | 3.5 | 4.5 | Roof strokes, window and door as drawn |
| fish | 3 | 4 | Solid body; the bubbles float beside it as drawn |
| crown | 4 | 4.5 | Scribbled gold and jewels as drawn |
| **average** | **3.5** | **4.3** | |

Still weak: the back of an outlined drawing is plain (set `"back": "mirror"`
in the recipe to repeat the front there), and thickness is a guess - a front
view holds no depth.
