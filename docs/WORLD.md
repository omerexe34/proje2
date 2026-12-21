# Making a trail and its world

Read `docs/CONTRACT.md` first (axes, materials, kits, house rules). This file is about one trail = one **level** (the ground
the rider rides on) + one **biome** (everything around it). `src/game/levels/uludag.js` and `src/render/biomes/uludag.js` are
the working example.

| file (yours) | what |
|---|---|
| `src/game/levels/<id>.js` | default export `() => track`, drawn with `TrackBuilder` |
| `src/render/biomes/<id>.js` | default export: light, air, ground, plants, scenery, hooks |
| `assets/models/kit_<id>.glb` from `tools/blender/kit_<id>.py` | your own props (houses, rocks, vehicles, animals …) |
| `assets/sky/<id>.webp`, `assets/backdrop/<id>_*.webp` from `tools/sky/<id>.py` | pre-rendered sky and far scenery |

## What the player sees

* Side view. The riding plane is z = 0. The camera sits at z ≈ +9 … +17 m, 1.5-3 m above the rider, turned 15-26° so that it looks
  forwards along the trail, pitched down about 10°, field of view 39-45° (vertical), 16:9 up to 20:9, also portrait phones.
  So the picture shows about x − 6 m … x + 16 m on the riding plane and much more behind it; the rider is at the left third.
* Everything at z > 0 is **in front of** the rider: keep it lower than the rider's wheels (grass, small stones, fence tops), except for
  rare, short "whoosh" objects (a tree trunk, a lamp post, an arch) that cross the view for a fraction of a second.
* z = −2 … −12 m is the stage behind the rider: put the storytelling there. z = −12 … −60 m: mid-ground masses. Beyond: backdrop cards and sky.
* The rider moves at 8-22 m/s: big readable shapes, strong silhouettes and colour rhythm beat small detail. Each 150-200 m of trail needs its
  own memorable picture (a "set piece"), so that the ride feels like a journey, not like a repeating tile.
* The mood is **bright, crisp, joyful, high contrast**: this is an arcade game, not a gloomy simulator. Night and mist are allowed to be moody, but the rider,
  the trail surface and the next obstacle must always be readable at a glance.

## Level (`TrackBuilder`)

`new TrackBuilder({ seed, surface })`, a turtle that walks to the right. Angles in degrees, negative = downhill; lengths in metres.

* Ground: `go(len, angle)`, `turn(angle, len)`, `natural(len, angle, { amp, wave, bumps })`, `rollers(n, { h, len })`, `rocks(len, angle, amp)`, `steps(n, { h, w })` (stairs),
  `cliff(h, w)`, `surface(name)`: dirt grass rock wood sand snow ice cobble metal tile, `roughness(amp)`.
* Jumps: `jump({ angle, up, gap, drop, land, down, out, table, depth, title, points, lipSurf, landSurf })`: `up` = length of the lip's curve, `gap` and `drop` from lip to landing, `land` landing
  slope, `down` its length, `out` slope afterwards, `table` = filled in (no pit; safe for beginners). `drop({ h, gap, land, down, out, edge })`, `canyon({ gap, drop, depth, … })`.
  `title` + `points` = named gap, pays a bonus the first time it is cleared.
* Decks (anything rideable above the ground: ladders, roofs, bridges, stone arches): `deck({ surf, style, y, x, z: halfWidth }, (d) => d.go(len, angle).turn(angle, len)…)` starts at the
  current position plus (x, y); the ground below continues with normal calls. Decks are one-sided (you can fall onto them from above, not hit them from below).
* Objects: `gearLine(n, { from, step, h })`, `gearArc(n, { v })` after a jump, `gearRow`, `smashable(kind, dx, h, n, step)`, `boost(len, v)`, `checkpoint()`, `zone(name, len)`, `chase({ speed, gap })` … `chase(null)`, `finish()`.
* Physics facts: gravity 10.4 m/s². Rolling speed on −5° 35-47 km/h, −10° 52, −15° 65, −20° 77, −30° 99 km/h. The game speeds the rider up for the next gap by itself in easy mode (it computes
  the needed speed from `gap`, `drop`, `angle`), pedals automatically, and one key press = one complete flip if the flight is long enough (≥ 1.0 s; 1.3 s or more feels great).

**Rules for a good trail**

* 900-1300 m, 70-100 s. A first easy 60 m, then a rhythm of *tension, big moment, breather*: every 6-9 s something to do, every 20-25 s something to remember, the biggest jump last, right
  before the finish.
* It must be **easy and fun**: a player who does nothing at all reaches the finish without a crash; a player who hammers random keys falls less than once per run on average. No blind traps, no dead stops,
  no place where one gets stuck. Landings are long, sloped −22° … −32° and visible in time. Lips 22-36°.
* 10-14 jumps, 3-5 of them named (Turkish names), 4-5 checkpoints on calm ground (never between lip and landing), 55-75 gears that draw the ideal line (arcs over jumps, high ones as a reward).
  2-4 groups of smashables on the riding line (they never slow the rider down). At least two decks with character.
* Test it: `node tools/bots.mjs <id>` (5 s). Required: `nobody` finishes with 0 crashes, masher average ≤ 1.0, `good` ≤ 1 crash, 70-105 s.

## Biome (default export object)

* `id, name, surface`; `sun { az, el, color, intensity, soft }` (az 0 = far behind the scene straight ahead of the camera, + = right, 90 = from the right, 180 = from the camera), `ambient` (strength of sky light),
  `fill { color, intensity, az, el }` (a second light without shadow; brighten the camera side with it).
* `sky { image: '<id>.webp', top, mid, low, below, gain, glow, glowExp, sunSize, discGain, stars }`. The picture covers azimuth −100 … +100° (left to right; 0 = −Z, + = +X) and elevation −10 … +80°, equirectangular,
  3072 × 1382 px, **without sun disc**. The colours are the fallback and light the scene, keep them close to the picture.
* `backdrop: [{ image, dist, height, width?, y, x, follow, followY, haze, hazeLow, gain, tint, glow, tile, repeat }]`: cards with alpha, far to near. `follow` 1 = stands still relative to the camera (infinitely far), 0.9 = slides
  slowly. `tile: true` repeats horizontally. `glow` makes bright pixels shine (lit windows at night).
* `fog { color, sun, density, falloff, base, sunExp, sunAmount, sunGain }`: height fog (falloff per metre, base relative to the trail), tinted towards the sun.
* `cookie { kind: 'leaves' | 'clouds', strength, scale, wind }`: moving light and shade. `grade { exposure, sat, contrast, bloom, shafts, vignette, gain, lift }`. `wind`, `leaf { translucency }`.
* `shape { width, smooth, far(x, z), near(x, z), rough(x, z, t), crown, ruts, bank }`: the hillside. `far` returns the height above the smoothed trail line for z < 0, `near` the depth below it for z > 0.
* `ground { layers: [4 names from the material library], tint, rough, wetness, sparkle, macro, paint(c, o) }`: `paint` writes the four weights, a colour factor and wetness per vertex; `c = { x, z, h, ny, d (metres outside the trail edge), surf, n1, n2 }`.
* `scatter: [rule …]`: instanced plants, rocks, props; fields in `src/render/scatter.js` `add()`. `kits: { mine: 'assets/models/kit_<id>.glb' }`, then `kit: 'mine'`. Shared kits: `trees`, `plants`, `rocks`
  (names in the task text), `trail` (trail furniture). Missing models show simple stand-ins, so you can start before a kit is finished.
* `decks: { styleName(world, deck, rng) → Object3D }`: own looks for decks. Helpers: `src/render/build.js` (`Geo`: box, beam, log, quad, mesh; `canvasTexture`), `src/render/decks.js` (`deckPath`, `ladder`, `bridge`, `kicker`).
* `smash: { kind: { kit, props, name, colors, sound: 'pot'|'crate'|'snowPoof', puff: 'dirt'|'sand'|'snow'|'grass'|'stone' } }`, `weather: [{ kind: 'motes'|'leaves'|'snow'|'rain'…, count, color, size, wind, fall, box, opacity, turbulence, stretch }]`, `dust`.
* `trail: { … }`: theme for the shared trail furniture (start gate, finish arch, checkpoint flags, spectators, signs), see `src/render/furniture.js`.
* `preload(world)` async; `build(world)`: place your scenery: `world.place(kit, name, { x, z, y, rot, scale })`, `world.addStatic(object3D, x0, x1)` (drawn only near x0 … x1), `world.addUpdater((dt, world, hero) => …)` for movement
  (`hero = { x, y, z, speed, run }`; `run.sim`, `run.chase`), `world.block(x0, x1, z0, z1)` keeps plants out, `world.H(x, z)` ground height, `world.lib.get('planks', '#tint')` library material, `world.on('land' | 'crash' | 'smash' | 'checkpoint' | 'finish' | 'restart' …, fn)`.
  Place things by the features of the track (`world.track.features`, `.marks`, `.checkpoints`, `.zones`, `.decks`, `.finishX`), never by hard-coded x values that break when the level changes.

## Budget (medium quality, any point of the trail)

≤ 260 draw calls, ≤ 450 000 triangles; kit GLB ≤ 3 MB, sky ≤ 700 KB, all backdrops together ≤ 900 KB. Updaters ≤ 0.5 ms. No allocations per frame. At most 6 real point lights at a time (none in daylight).

## Looking at it

* `node tools/shot.mjs "dev/world.html?biome=<id>&x=60&q=medium&info=0" --size 960x540 --wait window.__ready --multi "a.png=0;;b.png=__at(200);;c.png=__at(330,3);;d.png=__look({ grade: { exposure: 1.4 } })"`
  takes many pictures from one page load. `__at(x, heightOfTheRider)` moves on, `__look({...})` tries other light settings. `&cam=px:py:pz:tx:ty:tz` is a free camera.
* `node tools/ride.mjs level=<id> at=40,120,300 out=<dir>/` rides the trail in the real game, with the interface.
* Put several pictures on one sheet and look at them at full size. Compare with how a photo of the real place looks and with good commercial side-scrolling games: is it beautiful? Is there depth (near, middle, far)? Does the rider stand out? Is the next
  obstacle clear? Is any area empty, muddy, repeated, floating, intersecting, flickering?
