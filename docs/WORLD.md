# Making a trail

One trail = one level (`src/game/levels/<id>.js`, the ground) + one biome (`src/render/biomes/<id>.js`, everything around it) + kits, sky, surfaces and baked light in `assets/`. Models: `docs/CITY.md`. Axes and riders: `docs/CONTRACT.md`. `balat` is the simplest example, `galata` has roofs and lamps, `liman` has the sea, `uludag` has a hillside instead of houses.

## Level: `new TrackBuilder({ seed, surface, rough, kits })`

A turtle that goes downhill along +X. Angles in degrees, negative = down; lengths in metres. All calls can be chained.

* Ground: `go(len, angle)`, `turn(angle, len)`, `natural(len, angle, { amp, wave, bumps })`, `stairs(n, { h, w })`, `rollers(n, { h, len, angle })`, `ledge(h, w)` (a wall down), `surface(name)`, `roughness(amp)`.
* Ramps from a kit: `kicker(model, { top, title, points })`, then `go(gap)`, then `land({ dx, y })`. `ride(model)` puts any rideable model on the street, `block(model, { up, top })` a solid one with a roof (`b.roof.y1`), `edge({ y, h, gap, title, points })` makes its end a jump.
* Earth: `jump({ angle, up, gap, drop, table, depth, land, down, out, title, points })`.
* Things: `gearLine`, `gearArc` (follows the flight), `smashable(kind, dx, h, n, step, z)`, `boost`, `checkpoint`, `hint`, `hintAir`, `mark`, `finish(len)`, `build({ biome })`.

Rules: 540–930 m, 40–75 s. Who touches nothing arrives without a fall; who hammers all buttons falls at most once per ride. `node tools/bots.mjs <id>` checks that. The game speeds the rider up for the next gap by itself. Landings are long and steep, checkpoints on calm ground, the biggest jump last.

## Biome

`id, look` (light, from `src/render/looks.json`), `tiles`, `kits`, `street.section(surface, x, g)` → lanes of the cross-section, `smash`, `grade { bloom, threshold, vignette }`, `skyArea`, `wind`, `cam`.

Detail: `near` (metres with full models, default 26), `err` (metres of allowed error in the simpler ones), `dim` (light factor for a kit baked for another map), `reach`.

`prepare(track)` runs before the street is built, `build(world)` places things: `world.put(name, { x, z, y, dy, rot, slope, tint, order })`, `world.row(x0, x1, { list, tints, z, step })` a closed row of houses, `world.lower(rows, { list })` the quarter below on the right, `world.every(x0, x1, step, name, f)`. On a placed thing `e.plain = true` never uses the full model, `e.low = true` is drawn only for the camera behind the rider.

Extra parts: `src/render/sea.js` (water; how it works: end of CITY.md), `halos.js` (lamps at night), `hill.js` (hillside, bank, mixed ground), `skyline.js` (far card), `balloons.js` (what hangs in the air and goes along with the rider, a flock that flies up, mist in the hollows, sunbeams).

* `hill()`: `land: (x, z) => height` replaces its own hillside (Karadeniz: valley floor below the bridges), `patch: [[r, g, b dry], [r, g, b lush]]` large patches of colour in a meadow. Low plants and stones lean with the slope by themselves.
* A biome that strews something new gives it a random generator of its own (`rng(1818)`), otherwise everything after it moves and the baked light no longer fits.
* `hill()`: `rimA`, `rimB` bring the hillside to the colour of the lane at its border, `tintBank` the earth bank, `part` = length of its pieces in metres (longer = fewer draw calls). `hill.shade({ trees, plants, middle })` lays soft shadows of the placed things on the hillside; `middle: true` = from the middle of a model instead of its origin (rocks and houses have it at their front left corner).
* `new Balloons(world, list, { haze })` (on one entry: `haze` = share of the mist it gets, `dim: [r, g, b]` darker, `follow`, `still` for a rock on the horizon), `rays(world, list)` (sunbeams, only visible up to 80 m), `Flock`: see the notes in the file. `tools/bake/kapadokya_sky.py` paints the same balloons into the sky.
* Draw calls: `world.kits.get(name).until = metres` (small things end there), `.unseen = true` (left out of the rear mirror).
* Long shadows across the lane: what stands on the side of the sun is part of the light bake. A chimney whose top shall fall into the middle of the lane is set by its peak, not by its origin (`caster` in `biomes/kapadokya.js`); the light has to be baked again afterwards.

`skyArea: [az0, az1, el0, el1, marksAz, marksEl]`: the part of the sky the picture covers, in degrees (90 = straight ahead behind the rider). The two lists are optional: `[[60, 0.45]]` = up to 60 degrees lie the first 45 % of the picture. So the part a trail looks at gets most of the pixels; the painter must use the same numbers (`AM`, `EM` in `tools/bake/kapadokya_sky.py`). Marks at multiples of 5 degrees.

Place by the features of the track (`features`, `checkpoints`, `finishX`), never by fixed numbers.

## Light

`node tools/level.mjs <id>` bakes sun, shadows and bounced light into `assets/levels/<id>/strip.webp` and `light.json`, about one minute. Run it again whenever the track or the placement changes. `node tools/kits.mjs` after every change of a kit.

A file `tools/bake/<id>_ground.py` with `paint(P, N, tile, d, look)` paints tracks, ruts, cracks and layers of the lane into this light, for every point of the lane one colour factor and one factor for the sun: detail that never repeats, for no cost in the game (see Kapadokya).

## The same region at another place and hour (second trails)

Fener, Midyat, Tersane, Sarıalan and Karaköy use the models and tiles of Balat, Mardin, Liman, Uludağ and Galata, so a trail costs about 2 MB instead of 20.

* `LEVELS` (`src/game/levels/index.js`): `map` = the region whose kits, tiles, gate and obstacles it uses; `mapOf(id)` answers for every trail.
* `src/render/looks.json`: `of` = the look the models were baked in. The variant has its own sky, fog, sun direction, clouds (`air`), light of the street bake (`set`), and `mood { dark, light, color }`: everything that is baked is tinted by it in the shader, dark parts by `dark`, bright ones by `light`, `color` is the saturation. The models keep the shadows they were baked with, so a tint can make morning, haze, rain, evening or dusk out of a day, but never a night.
* `src/render/biomes/<id>.js`: `{ ...base, lv, look, wet, grade, alt }`. `lv` = folder in `assets/levels/`; `alt` holds what the base biome builds differently (colours of the houses, order of the fronts, share of beeches, huts, cranes). The base biome reads it as `w.biome.alt` and must look exactly as before without it.
* Far world: a function of the same name in `tools/bake/far.py` (Sarıalan: `kit_uludag_sky.py sarialan`), then `tools/level.mjs` and `tools/probes.mjs` as for every trail.
* Light strip and wet map hold 24 pieces of 40 m, measured along the street (steps, 30 m before the start and 68 m after the finish count). Longer trails stretch the pieces by themselves; up to about 930 m of trail (1060 m of street) nothing of it can be seen.
* Where two of these pieces meet, the road itself is cut too, but only if its light was made with `cut` in light.json (since 24 December). With older light the last metre or two before the border shows one row of light, damp and puddles drawn out, and the next piece begins with a ruler-straight line across the road: `node tools/level.mjs <id>` mends it.

## Limits

At most 120 draw calls and 300 000 triangles at every place (`drawInfo` in `tools/ride.mjs`), kits up to 9 MB, sky up to 700 KB.

## Looking at it

`node tools/ride.mjs level=<id> size=440x956 q=medium at=60,170,330 finish=1 out=tmp/x_` rides in the real game and takes pictures. No area may be empty, floating, repeated or flickering, and the next obstacle must be clear at a glance.

The first screen, the loading screen and the list of trails show one picture per trail: `node tools/heroes.mjs only=<id>` takes them in the real game and writes `assets/ui/hero/<id>.webp` (upright), `<id>_w.webp` (wide) and `<id>_s.webp` (strip of the list). Where the rider and the camera are stands in `HERO` there. Run it again when a map, a bike or a kit of clothes looks different.

## Distance and close-up (`src/render/kits.js`)

* A house has four versions: full, simpler, simplest (still whole: error 0.28 m, a coarser one tears walls and drops window panes) and, from 60 m on (back rows from 26 m), a **box** with four pictures of itself, taken once while loading (`Kits.boxes`). Far trees are crossed pictures (`Kits.cards`).
* The box of a house keeps its pitched roof when the full model has one (`pitch()`): otherwise a street in the distance looks like a row of crates.
* **Soft window** (`PEEK`): gates, lamps, washing lines and whatever else hangs over the street (`OVER` in `kits.js`) become transparent in dots where they stand between the camera and the rider.
* The game draws no back sides, and the bakery leaves out what nobody sees. `node tools/seen.mjs <id>` lets a robot ride and notes from where every model is really seen (`tools/bake/seen.json`, read by `bake()`): run it again when a trail or its placement changes.
  `python tools/bake/through.py kit_x` lists models one can look through, `python tools/bake/graft.py kit.glb part.glb` puts single new models into a finished kit, `node tools/try/flaws.mjs <id> 6` rides and marks every place where a back side shows.
* Everything that is ridden on (`top`, `surf`, `lip` or kind roof/ramp/ride/bridge) gets sharper edges and a fine grain in the shader, because its baked picture is seen from close up.
* `pave: { model: [tile, height] }` in a biome lays the crisp stones of a street tile on the walked surface of a model at that height (Mardin's terraces).
* Pictures are packed on the device to ETC2 while loading (`src/render/pictures.js`); software graphics need `?pack=1` to test it. `node tools/mem.mjs all q=medium leak=1` measures memory, triangles and draw calls.

## Size of the picture, order and speed

* Levels `low, medium, high, ultra`: `QUALITY` in `src/render/stage.js`. Each one draws every pixel of the screen, up to its limit `px`. When the chip is late the picture gets smaller in small steps, and larger again after a long calm time (`src/render/pace.js`). The buffers stay as they are, only the used part of them changes: new ones would stop the ride for a moment, so they are made only before a ride (`Stage.calm`).
* Automatic: `Game._tune` measures behind the loading screen and takes the best level that still has enough pixels (`keep`). It remembers what this device can do (`fits`).
* Order of drawing (`renderOrder`), from near to far so that hidden things cost nothing: rider and people 0, things close by 0.5–1.1, gears and marks 1, street 2, hillside 3, other solid things 4–10, cut-outs 30–36, sky 50, sun 51, sea and far pictures 55–69, lamps 70, veil of the sun and dark edges 90. The placer sets 0.5, 4–10 and 30–36 by itself.
* Leaves and grass are cards with holes, the most expensive thing in a forest. `node tools/trim.mjs [kit_uludag …]` pulls their corners in towards what is painted (`assets/models/trim.bin`). Run it again after every change of a kit that has them, otherwise its cards stay rectangles.
* Far copies that share a picture are drawn in one call (`Placer._pool`). Kits with few different pictures are the cheapest.
* `src/render/sun.js`: the sun in the sky, and a warm veil when riding towards it, only where the trail is in the sun. `flare` in a biome sets its strength (0: none).

## Wet ground (`src/render/wet.js`)

* `wet` in a biome: `share` (part of the riding surface under water, at most 0.25), `damp`, `mud` (patches per 100 m), `polish` (sheen of dry stone), `oil`, `long` (stretched puddles), `lamps`, `glit: [strength, colour]` of the sun on the water. Without the block the ground stays dry. Where water lies follows from the trail; steps, ramps and wood stay free. `world.wet.at(x, z)` tells tyres and splashes what is there.
* `clear: true`: puddles between grass show the clouds sharply and the grass itself does not shine (Karadeniz).
* What the water mirrors is one picture per trail: `node tools/probes.mjs <id>` looks at the surroundings from the ground in the real game and writes `mirror.webp` and `wet.json` into `assets/levels/<id>/`. Run it again when houses or the trail change; after new ground tiles `python tools/bake/mirror.py <id> --numbers` is enough. Without them puddles mirror only the sky.
* Texture reads per ground pixel: two more on `medium` (map and mirror), three on `high` (the sky as well), none on `low`.

## Rain (`src/render/rain.js`)

* `rain` in a biome: `at: [[metres along the trail, strength 0..1], …]`, smooth in between. Nothing else is needed. Also possible: `drip` (0..1, what falls from the eaves once the shower is over), `side` (wind across the trail), `flash` (seconds between two flashes in the sky, about; for the night). Without the block nothing is built and the ground keeps its shader. Rings need standing water (`wet`).
* `world.rain.now` is the strength at the rider: sound, tyres and clothes follow it. What it sounds like belongs to the place: `rain` in `AMBIENCE[<id of the biome>]` (`src/audio/ambience.js`), stones or leaves. A new biome needs an entry of its own there, otherwise it sounds like Balat.
* All of it is one draw call of small pictures (600 on `low`, 1700 on `medium`, 2300 on `high`), two while the sky lights up. Where it does not rain nothing is drawn, except the drips.

## Sound (`src/audio/`)

* A trail names its music in `src/game/levels/index.js` (one of `TRACKS` in `audio.js`) and sounds like its biome: `AMBIENCE[<id of the biome>]` in `ambience.js`, a bed, single events, an echo, rain. What is missing sounds like Balat, and the console says so. New music needs a line in `TUNE` as well, so that gears and tricks stay in its key.
* Tyres, hub, stairs, water, mud, brakes and wind follow the physics by themselves. A new ground needs a row in `GROUNDS` (`rideSynth.js`, how it rolls) and a name in `GROUND` (`sfx.js`, how one lands on it).
* `audio.load(music, place, chase)` runs behind the loading screen, so that music, bed, echo and rain are there when the ride starts. One-shots that are still missing come from the worker and are copied in portions of 0.3 ms. Rare sounds (`ask` in `sfx.js`: melon, sofa, moped …) are made when they are first asked for, so a trail or a mode that needs them calls `audio.prepare('melon', …)` while it loads.
* `dev/audio.html` plays all of it: every ground, hub, place and one-shot, with sliders for speed, water, mud, rain, slow motion.
