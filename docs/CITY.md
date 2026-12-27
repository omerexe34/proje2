# Scenery kits: how models are made in this game

The game must run at 60 fps on phones **and** look like a hand-built, path-traced diorama. So all scenery is baked: a model is built from code
with exact dimensions and rich procedural materials, our own ray tracer computes sun, shadow, sky light, bounce light and reflections, and
everything ends up in ONE picture per model (or one picture for a set of small props). The game only shows that picture (one texture read per
pixel). There is no real-time light on scenery, so what you see in the preview picture is what the player gets.

Python for everything here: 3.13 with the packages of `tools/bake/requirements.txt` (`$BAKE_PY` in `tools/make.sh`). No Blender needed. GitHub's machines have it ready: workflow "Assets", for example `kit liman container_20`.

| file (`tools/bake/`) | what it does |
|---|---|
| `shape.py` | `B`: mesh builder. `quad, face, box, bevbox, prism, tube, lathe, blob, sheet, wall` (with holes and arches), `cornice`, `with b.at(x=, y=, z=, rot=, rx=, ry=, scale=)`, `with b.moving(wind=, hop=, wave=)`, helpers `arch_pts, pointed_arch, scallop` |
| `surf.py` | materials: `plaster, stone (rubble/ashlar/smooth), brick, concrete, wood, paintwood, metal, rooftiles, glass, cloth, leaf, flat, printed (pictures, signs, murals), cobble, asphalt`. Write new ones the same way when you need them (in your own file or, if generally useful, add at the end of `surf.py`) |
| `houses.py` | parts of old Istanbul houses: `Kit` (materials of one house), sash windows, shutters, doors, bays, balconies, shop fronts, awnings, roofs, chimneys, gutters, lamps, plants, air conditioners, dishes, laundry, cables |
| `bake.py` | `bake(mesh, look, size)` one model → one picture, `bake_many([meshes], look, size)` small props → one shared picture, `save_kit(path, baked)`, `show(baked, 'pic.png', eye=, at=, fov=, places=[(index, x, y, z, flip, tint)])` renders exactly what the game will show |
| `look.py` + `src/render/looks.json` | light of each map: `balat` (sunny late morning), `mardin` (golden evening), `liman` (clear noon by the sea), `istanbul` (night, lamps, lit windows), `uludag` (alpine). Shared with the game |
| `../human/` | real people: heads, faces, hands, forearms, feet, eyes of any sex, age and build, moods, poses, landmarks, masks, skin painter. The anatomy is based on public-domain data (MakeHuman base mesh and targets, CC0 1.0, `tools/human/LICENSE.md`); how to use it: `tools/human/README.md` |
| `kit_balat.py` | the example: two finished houses, `main(PROPS, look, out)` for the command line |
| `kit_play.py` | what the rides without an end need on every map: the things in the way (sizes in `src/game/hazards.js`), the record flag, the moped in three pieces. `--look <look>` → `kit_play_<look>.glb` |
| `kit_gate.py` | the tunnel that joins the end of a trail with its beginning, in the building style of the place: `mouth` (front and the first 9.2 m) and `vault` (4.6 m). `--look <look>` → `kit_gate_<look>.glb` |
| `skins.py`, `skin.py` | the fine structure that the game lays over all scenery near the camera: see "Close to the camera" below |

Try it: `python tools/bake/kit_balat.py house_a --draft --sheet tmp/city` (draft: 512 px, ~20 s; full: 1024 px, ~1 min).

## THE CAMERA (changed on 22 December: read this first)

The main view is now **an upright phone held in one hand: the camera follows 8–9 m behind and 3–4 m above the rider and looks almost along the street**
(72° away from the old side view; `tmp/show/dikey_1.png` and `tmp/dik/*.png` show it). The side view stays for wide screens. For models this means:

* The player looks at a house first from its **LEFT END**, from 60 m away until it passes 5 m from the lens. The LEFT SIDE WALL is as important as the front: it must
  never be a big empty surface (windows with frames and curtains, blind windows, a painted advert or mural of your own, pipes, meters, ivy, repaired plaster, exposed brick, chimney breast, roof edge with depth).
* Fronts are seen at a shallow angle: **depth counts** (bays, balconies, awnings, hanging signs at right angles to the wall, shutters, lamps, laundry on poles, flower boxes, steps that stick out). Signs that stand out from the wall
  are readable, flat ones are not. Give fronts strong relief and a lively outline against the sky; roofs and eaves are visible from below and from the left.
* Rideable things (ramps, containers, roofs) are approached from the LEFT END and from above: the entrance side, the riding surface and its texture, the left end wall and the edges are what the player sees. Riding surfaces need the same care as fronts.
* The rider may move sideways between y = −1.2 (towards the old camera) and y = +3.3; ramps are at least 2.4 m wide (y −1.2 … +1.2).
* Judge every model with two pictures: `show(…, eye=(-14, -5, 3.6), at=(3, -1, 2.4), fov=50)` upright (e.g. 600 × 1100) and the old view from the front.

## Conventions

* Metres. **Builder axes: x to the right, y INTO the picture, z up.** The camera and the street are at y < 0, so fronts face −y. The game converts to its own axes.
* The camera looks from the front, slightly from the left and from above, 9–17 m from the rider; houses are 5–12 m behind the rider. It sees fronts
  and LEFT side walls (and roofs of low things), never backs. Unseen faces are removed automatically; do not model them, do not worry about them.
* **Buildings**: left front corner at the origin, front in the plane y = 0, x from 0 to width. Walls continue 4 m below street level (z from −4), because
  streets are steep and the ground cuts the wall at an angle. Depth 6–8 m. `b.extras = dict(kind='house', door=x of the door, floors=…)`.
* **Props**: centre at the origin, standing on z = 0, front to −y, length along x.
* Return a `B`; `PROPS = {'name': function}`; names are lower case ascii. File: `tools/bake/kit_<kit>.py` → `assets/models/kit_<kit>.glb`.
* **Colours the game may change**: the paint mask comes from the materials' `tint=` (walls of houses, car bodies, containers …). Make those near
  white (`#efeae0`), the level multiplies them with its colours. Trims, stone, doors, plants stay as they are.
* **Movement**: `with b.moving(wind=0.6)` for leaves, laundry, flags (function of the point allowed: `wind=lambda p: …`); `hop` and `wave` for people.
* **Lamps of a model** (night): `b.light(x, y, z, '#ffd2a0', power=0.5, size=0.04, to=None)` is a bulb (0.5) … street lamp (26), with `to=(x, y, z)` a neon tube; a material with `mat.glow = radiance` (or a function of the faces' random numbers) shines on its neighbours. Both only add light in the bake: the visible bulb is your own geometry (`S.flat(…, emit=4)`).
* `bake(…, rear='all')`: for things that are seen from all sides (they turn, roll, or the mirror shows their back). `indoor=True`: for rooms and tunnels, whose inside would otherwise count as never seen.
* `bake(…, relief=True)`: lamps and sky light the bumps of stone, brick and tiles from the side they really come from (directional light map; use it for night looks, about 30 % slower).
* Budgets (visible triangles, picture): house 2–5 k, 1024²; large building 4–8 k, 1024 × 2048 or 2048²; prop 150–2500, share pictures with `bake_many`
  (a 1024² picture holds about 10 props at 100+ px/m). Leave room for detail where the player looks: fronts at 45–60 px/m, props near the trail at 100–160 px/m.
* Flat things that need holes (railings, leaves, nets) are cheaper as geometry than as cut-outs. `printed(..., cut=True)` exists for pictures with holes.
* No real brands, logos, shop names, licence plates or real persons. Invented Turkish shop signs are welcome (`printed` with a picture drawn by PIL; fonts in `assets/fonts`).
* Religious buildings only as respectful distant silhouettes, never as something to ride on.

## Quality bar

The reference is `house_a`: real mouldings with depth, sills, frames, curtains, worn paint, clean light. Things that make a model look cheap and must
be fixed before you hand it over: large empty surfaces; elements without thickness; edges without bevel where the light should catch; repeated
identical windows; parts that float or do not touch; stretched or blurry texture; noise that looks like noise instead of dirt, wear or material;
colours too saturated or everything the same brightness; silhouettes that are plain boxes. Look at every model in a picture, close up and from game
distance, compare with photographs you remember of the real thing, and iterate until you would put it on the store page.

## Close to the camera: the fine structure

A baked picture holds 40 to 100 points per metre, a phone shows up to 300 there. The missing part is laid over it in the game (`src/render/skin.js`, `SKIN` in `src/render/kits.js`), nothing of it is baked:

* `tools/bake/skins.py` draws one small repeating picture for each of 14 kinds of material (plaster, cut stone, rubble, tuff, brick and tile, wood, painted wood, paint on metal, rust, concrete, cloth, bark,
  earth, dense leaves): 1.28 m wide, 400 points per metre, only the difference from its surroundings, light from the upper right → `assets/tiles/skin.webp`. `--sheet out.jpg` shows them side by side.
* `tools/bake/skin.py` says for every triangle of every finished model which of them lies on it, how strongly, and how the grain of wood, cloth and bark runs → `assets/models/skin.bin` (0.8 MB for all kits).
  It runs the generators without baking (they know the maker of every face: `surf.plaster`, `mardin_parts.ashlar` …) and looks for the same faces in the .glb. **`TABLE` in that file: which maker is which kind.
  A new maker goes in there** (or into `NOTHING`: glass, signs, water, fruit, skin); until then the name of the material decides, and `skin.py` lists it at the end.
* **After every change of a kit: `bash tools/make.sh skin all`** (about 15 minutes; `skin all kit_balat kit_street_balat` does only these; `skin join` only writes the file again from the faces in `tmp/skin`). On GitHub: workflow "Assets",
  `skin all kit_galata …`. A model that is newer than the file still gets a weak neutral grain on everything, nothing breaks.
* In the game the models nearer than about 40 m (medium) have it. How much is seen depends on the size of a point of the screen: the structure comes in where one point covers less than four of its own, so nothing sparkles in the distance and a
  phone that draws fewer points gets less of it. The baked picture itself gets clearer edges close by, and joints and borders follow the structure instead of being blurred. Off on low quality.
  `node tools/try/pair.mjs mardin "60 110" time=12` takes the same picture without and with it, times both and measures how much sparkles; `node tools/try/frames.mjs balat medium race 3 noskin` is a ride without it.

## Working together

The machine has 4 cores shared by several people. Bake drafts at 512 with few samples while modelling, full size only for the final file; run one bake
at a time (`nice -n 5`), keep single commands under ~100 s (bake models one by one or in the background and poll). Only touch your own files; if a
shared module has a bug, fix it minimally and say so in your report. Scratch pictures go to `tmp/` (git-ignored).

## Finished kits: lighter without a visible change (harbour, 23 December)
Five tools work on the finished .glb and need no new bake (all in tools/bake, each explains itself; the whole order for the harbour is in harbour_light.sh, job `harbour`):
- `ribs.py`: corrugated sheets become one rectangle. Their picture was laid on straight, so ribs, rust and shade stay at their places (container_40: 1734 → 883 triangles together with the next two).
- `unseen.py`: takes out what no camera reaches (backs of bars on a door, inner sides of wheels). Give eyes below the foot as well (`around=-14,-8,-4,-1.5`): the mirror looks uphill, under things. `from=low as=NAME` makes a second model for the lower yard. `twice=1` instead takes out faces that lie wholly on other faces of the same plane: posts and floors that flickered (warehouse_a 10 465 → 664 in job flicker). Only for models of one opaque material whose doubled faces show the same thing: a sign that lies exactly on its wall would go as well.
- `box_roof.py`: paints the roofs of the containers anew, without baking. The ribs are drawn as seen from behind and 30° above, with their hidden near edge and their far slope: they look 2 cm deep on a flat sheet. Left and right share the picture.
- `far_seen.py`: one bit for each triangle of each far block says whether it can be seen from the trail; liman.js leaves the rest out (32 000 → 13 500). Only valid for the trail and models it was made for, otherwise everything is drawn: run it again after a change of either.
- `one_picture.py`: pictures of several sets in one, only where they fill a rectangle.
`extras.light` keeps a model out of the two or three lists by distance: one draw call instead of two, always in its full shape. Worth it for things up to about 2000 triangles of which few stand in view.

## Water, tar and ships of the harbour (23 December)
- `src/render/sea.js`: the small waves are one picture of 8 m (`assets/tiles/liman/waves.webp`, made by `tools/bake/sea_tile.py` in seconds: slopes in red and green, broken foam in blue, as ranks: above a threshold q lies the share 1 − q of the water), looked up at 9 m, 3.3 m and 37 m. The biome gives it the material: `tiles: [… 'waves']`, `sea(w, { map: w.tiles.texture('waves'), near, shore, … })`; `brine` in the biome holds colours, sparkle (`glint`: where the sun seems to stand for it) and `rain: true` (drops).
- `shoreMap(items, box)`: a tiny picture worked out while loading that says what stands in the water. An item is the outline at the waterline (convex), the colour one sees of it in the water, how far foam, reflection and shade reach. Whatever is newly put into the water (boat, pile, barge) needs one line there, otherwise it looks pasted on. From the saddle the quay hides the first 1.5 to 5 m of water beside it: foam must reach further to be seen.
- `street.tide` (level of the sea) gives walls of the tile `quay` that stand in water a green, wet line (`_weed` in street.js); `street.joint: { tar: true, tile: 'asphalt', z0, z1 }` lays asphalt over concrete with a broken edge, tar in the joint and in cracks, two patches. Both only colour points of parts that are there anyway: no extra draw call.
- `kit_port.py`: `bridge()` builds a ship's deckhouse (decks, wings, leaning window band, mast, funnel, stairs, boats), `deck_crane()` a crane with cabin, lattice jib, ropes and hook. The freighter behind the finish turns its bow to the right; `FREIGHTER` holds the places from which it is seen there. After a new bake of the far set: `graft.py` into the finished kit (the gantry stays), `far_seen.py`, `node tools/kits.mjs`.
## Yards of the harbour: terraces instead of a slope (24 December)
- `src/render/terraces.js`, class `Ground`: level ground beside a street that falls. `floor`, `along`, `across` (a step with its wall), `side` (one flat side of a plain body), and what makes things stand on it: `foot` (dark line round a box), `spot`, `cast` (shadow after the sun of the map), `patch`. Everything becomes two meshes, one with the biome's `yard.tile`, one with edges; `done()` registers them in `street.parts`, so the city draws only what is ahead. `liman.js: yards()` lays the terraces: containers, lorries and stacks get the height of their own terrace (tables `SET`, `GOODS`), so nothing hangs or sinks, whatever the slope.
- The ship of the last basin stands on a pier (`PIER`, `PIER_UP`); beyond 130 m, where things are not drawn, a copy of its own version for the distance takes its place (`offing()` in liman.js); the haze of ship and pier stays there what it is at the change-over, else both were a blank shape before the clear freighter in the rain. Ships of `Distant` end at the water: their mirror image is not drawn, it broke the red waterline into steps. The pier needs its own line in `shoreMap`. In the rain the far harbour (`Distant`) gets more haze than on a clear day, else the freighter behind is sharper than what stands before it.
- Nothing may stand in the feet of a crane: they reach 2.75 to 4.25 m before and behind its place in the lower yard and on the left behind the pavement. `node tools/try/twice.mjs liman,tersane` lists what stands in one place (it compares boxes: what stands between the feet is no fault).
- `tools/bake/mend_liman.sh` (job `mend liman`): what was repaired in the finished `kit_liman.glb` without a new bake. `replate.py` paints a material anew into the place that a surface has in the kit's picture (here the tread plates, `tread.py`), lit like in the bake.
