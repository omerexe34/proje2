# Ways to play, goals, shop, screens

What a ride is about, what is kept, and how the screens look. The trails themselves: `docs/WORLD.md`; models: `docs/CITY.md`.

## Ways to play

`src/game/modes.js` holds the rules (pure logic), `src/ways.js` joins them with the game, `src/render/playset.js` draws what they need besides the trail.

| id | name | what happens |
|---|---|---|
| `race` | Yarış | the trail with its three stars |
| `day` | Günün Parkuru | chosen by the date, with one thing that is different (`RULES` in `goals.js`) |
| `free` | Serbest | no clock and no end; every trail is open |
| `last` | Ölene Kadar | one life; every round is faster, has more in the way and brings something new: logs, barrels, two things one behind the other. One thing in the first round only bursts |
| `chase` | Dayıdan Kaç | the dayı on his moped gets nearer whenever the rider is slow. Every 26 s he opens the throttle and comes close, then he falls back; who does not push for 5 s is "tired" (the stick rings) and is caught soon. He gains `LATE` m/s with every minute, so nobody rides away from him for ever |
| `duel` | Düello | another rider (`src/render/foe.js`), driven by the autopilot |
| `tour` | Türkiye Turu | all trails one after the other with three lives (`tour.js`) |

* **A trail without an end**: behind the finish lies a tunnel, before the start its other half. In the dark the rider is moved from one to the other (`track.loop`, event `lap`), so a round never stops and nothing has to be loaded.
* **In the way** (`src/game/hazards.js`): barriers, crates, carts, logs to jump over, melons and barrels that roll. They are dealt anew for every round, only on calm ground: nothing deadly stands in the first 20 m behind a landing (`CLEAR`; who comes down from a long flight goes through whatever is there all the same), always with a gap of at least 1.5 m, and a line of gears leads through it.
* When the dayı gets him, he takes the bike and drives off on his moped (`run.halt`, `Chase._stand()`, camera `_caught()`). A tap shortens this scene and the finish: `hurry()` in `src/game.js` is the only place that does it.
* **Against oneself**: the best ride of every trail is kept as a line of times (`save.d.trace`), at every gate the display shows how far ahead or behind one is.
* A new way: an entry in `MODES`, a class with `begin, on, update, hud, end, record`, an icon in `src/ui/icons.js`, its last screen in `src/ui/ways.js`.
* `node` tests need no browser: a `Run` with an `Autopilot`; the good rider and the one who only rolls must both get round.

## Who comes from behind

Hunters never pass the back wheel. Because the camera stands behind the rider, `src/render/rear.js` shows them in a **mirror** at the top of the picture: a small picture of its own, drawn every second frame. It shows the street, the houses, the people and the tunnel; whatever moves and is not in one of the usual lists has to be handed to `Rear.bring()`. Its rim turns red when the moped is nearer than 5.5 m, or somebody on foot nearer than 3 m.

**In the race** (`src/game/hunt.js`) the distance is what the rider makes of it: pushing pulls away, rolling lets him come closer, and in the middle he has one spurt in him, so he is close behind everybody once. Before he catches anybody his hand is at the saddle for 1.35 s (event `near`: call, buzz, the stick rings). Half a second of pushing, a jump or a swerve is a way out (`slip`, 300 points); nothing at all is not: up to 8 gears (dog: 5), half of the speed and half of the flow. With full help ("Kolay") he only follows, and catches who stands.

## What riding is worth

* Every trail has one **great jump**, the one that pays most (`Game._great`): time slows down there for everybody, with a trick or without. Elsewhere it does so only for a flight of more than 2.3 s with a trick in it.
* A landing pays ×1.5 when it is perfect, ×0.9 good, ×0.5 sketchy. Perfect also asks for 0.2 s of calm before the wheels touch (`CALM` in `tricks.js`): that is what tells riding from pressing everything.
* With full help points are worth half (`WORTH`), and after 5 s without a thumb on the glass (`NAP` in `run.js`) the bike only rolls along, beside the gears: it arrives, late and without stars.
* Gears of a race that was left are paid once per trail until it has been ridden to its end (`Game.part()`): starting again and again brings nothing more.
* `node tools/try/fair.mjs` rides all of this with robot hands and says when it is no longer so. Points in thousands, falls per ride, at 1.04 top speed, two rides each:

| | careful (skill 1) | average (0.6) | presses everything | only rolls | Kolay, untouched (gears) |
|---|---|---|---|---|---|
| Balat | 85 · 46 s · 0.0 | 73 · 47 s · 0.0 | 40 · 51 s · 1.0 | 11 · 54 s · 0.0 | 5 · 55 s · 57% |
| Mardin | 152 · 45 s · 0.0 | 107 · 45 s · 0.0 | 53 · 49 s · 1.0 | 15 · 53 s · 0.0 | 8 · 52 s · 41% |
| Fener | 162 · 55 s · 0.0 | 176 · 55 s · 0.0 | 42 · 65 s · 2.0 | 25 · 67 s · 0.0 | 23 · 64 s · 64% |
| Liman | 148 · 42 s · 0.0 | 110 · 43 s · 0.0 | 60 · 48 s · 0.5 | 22 · 50 s · 0.0 | 13 · 52 s · 40% |
| Kapadokya | 161 · 65 s · 0.0 | 120 · 65 s · 0.0 | 67 · 71 s · 0.5 | 18 · 76 s · 0.0 | 9 · 74 s · 29% |
| Uludağ | 216 · 58 s · 0.0 | 174 · 59 s · 0.0 | 86 · 64 s · 2.0 | 24 · 66 s · 0.0 | 26 · 64 s · 60% |
| Midyat | 250 · 56 s · 0.0 | 178 · 56 s · 0.0 | 111 · 60 s · 1.0 | 32 · 69 s · 0.0 | 27 · 63 s · 62% |
| Karadeniz | 216 · 69 s · 0.0 | 187 · 69 s · 0.0 | 98 · 79 s · 2.5 | 25 · 78 s · 0.0 | 11 · 80 s · 47% |
| Galata | 133 · 41 s · 0.0 | 111 · 41 s · 0.0 | 32 · 44 s · 1.5 | 18 · 51 s · 0.0 | 9 · 53 s · 55% |
| Tersane | 189 · 54 s · 0.0 | 156 · 54 s · 0.0 | 105 · 61 s · 1.0 | 21 · 67 s · 0.0 | 24 · 63 s · 56% |
| Sarıalan | 255 · 58 s · 0.0 | 184 · 59 s · 0.0 | 104 · 65 s · 2.0 | 31 · 66 s · 0.0 | 31 · 63 s · 69% |
| Karaköy | 164 · 51 s · 0.0 | 127 · 51 s · 0.0 | 46 · 60 s · 1.5 | 32 · 62 s · 0.0 | 24 · 61 s · 65% |

## Goals, levels, every day (`src/game/goals.js`)

Three goals at a time out of `POOL`, each in three sizes; a finished one is replaced after the ride. On Kolay the game keeps the rider on the street, so no goal asks for a wall or a roof there (`_can()`). Goals and rides bring experience, a level every now and then, a present with it. One present per day, seven steps, a missed day costs nothing. The trail of the day changes at midnight. All words are in the tables of that file.

* **Tasks of the trails** (`src/game/tasks.js`): three for every trail, one of them in another way to play. They stay until they are done, each brings `TASK_PAY` gears, all three the paint of that trail (`TRAIL_PAINT` in `garage.js`), which nobody can buy. `at` and `all` are titles of `features` in the trail's file: whoever renames a jump there has to do it here too (`tools/try/logic.mjs list` tells).
* **Aim of the week** (`WEEKS` in `goals.js`): one of four, from Monday to Sunday, always to be reached by going to other trails or trying other ways to play. Nothing is lost when a week passes.
* **How long it lasts**: `need` never asks for more than two stars from every trail before it. `node tools/economy.mjs` plays the career of three kinds of people (clever, average, a child who presses everything) with the real functions and prints when what happens and where it is dull; `trails`, `ways`, `goals`, `tasks` print the tables behind the numbers. Run it after every change of a trail, of points, gears or prices.

## Garage and shop (`src/game/market.js`, `src/core/shop.js`)

* Bikes: `STATS` (speed, jump, grip, tough), prices in gears in `SHOP`, five steps of tuning each. `run.base` gets the numbers when a ride begins.
* Every bike has one talent of its own (`GIFT`): pulls gears from further away, turns faster in the air, longer Deli Mod.
* Real money is prepared but switched off: `PRODUCTS` names the products, `provider()` finds the store of the phone. How to switch it on: `docs/mobil/SATIS.md`. Without a store no price is shown.
* What is bought is never lost: `again()` asks the store at every start, a payment that waits is written down.

## Screens

One picture, white type on it, a single colour.

* `--ink` asphalt, white, and one orange-red (`--go`). It is only for the one thing to press next, for progress, earned stars, something new, and danger in the mirror. What is chosen is white with dark type.
* No boxes around entries: a line between them. Sheets come from below, their upper edge falls to the right like a trail. The thin line under a name is the real profile of that trail.
* The main button always lies at the bottom, under the thumb. Everything that is pressed is at least 44 px high, no type below 13 px.
* The button for the next ride, on the first and on the last screen, carries the hill it goes down as its upper edge (`ui.rideButton()`).
* While riding one voice speaks at a time. A landing is one message: the trick, below it the name of the jump. What loses its place within 0.65 s becomes the second line of the next call, so that nothing won flashes by unread. Neighbours never talk into a tip or a call and say nothing twice before everything has been said; a pennant waits until it is quiet and no ramp is near. Only one message stands on the whole screen (`_word()` in `src/ui/ui.js`): fall, rush and finish > the trick in the air and what it has brought > tip > neighbour > left edge; whoever takes the word silences everybody below him, a pennant that was cut off within 1.2 s comes back later, and a tip that cannot be shown is given again at the next place. A new kind of message has to go through it. No writing stands on his helmet or trunk either: `Game._crown()` gives the real edge of both on the screen (`d.top`, `d.left`, `d.right`), a call or a trick stands in the middle as long as there is room above him, and where he would reach it (`UI._hit()`) it hangs from the left edge beside him from then on, one way only; hints on upright phones end before his shoulders. `first.mjs` counts the seconds. `node tools/try/first.mjs <out>` rides the first three rides of a newcomer, lists every message with its time and takes its picture: stay below 35 in the first ride, and "two at once" near 0. `node tools/try/words.mjs` needs no graphics and eight seconds: do all calls fit on every phone, does the name of a jump stay in one line, who may speak when, one message at a time whatever comes after whatever. Run it after every change of `.toast`, `.say` or `shout()`.
* `node tools/try/hour.mjs <out> 412x915` walks through all screens of the first hour in the real page (`parts=start,ways,tour,test,pages,caught`, `notch=59,34`, `calm=1`), takes a picture of each and names what is cut, too small, on top of something else or has to be scrolled.
* While riding nothing asks the page for its layout, and numbers are written only when they change (`ui.sayW`, `src/ui/ui.js`): one such question costs more than drawing the whole display.
* The star is ours: the spider of a crank, five blunt arms round a bored hub (`star` in `src/ui/icons.js`; `spider` has bolts, for the large ones of the last screen). Earned it is red, missing a thin outline or dimmed, a new one is tightened like a bolt.
* What a ride can bring (`UI.aims()`): the three stars in one line as long as one is missing, then the open tasks of the trail, then the aim of the week. The pause shows all of it, the loading screen as well once every tip has been read, the countdown at most three lines; somebody on his first ride sees only the stars. In the pause of a test ride stands which bike it is, the way back to it in the shop (`Game.shop()`) and "Baştan, kendi bisikletinle" (a test ride is one ride: `restart()` gives the own bike back).
* Pictures of the menu: `node tools/heroes.mjs` takes them in the real game (`assets/ui/hero/`). Icon, start picture and store pictures: `tools/mobile/*.mjs`.

## What is kept, and what happens at bad moments

* Everything that comes from the store goes through `heal()` (`src/game/heal.js`): numbers that are none, names that do not exist, settings out of range. A new field in the save gets its line there. `save.earn()` takes no number that is none.
* `save.d.open` lists the trails that have been open once: they stay open, even when `need` goes up in a later version.
* The app is closed in the background (`_note()`, `_noted()`, `_goOn()` in `src/game.js`): a race goes on for one hour, the tour for twelve, also when it was between two trails. The other ways end, but their gears and records count, and what they brought for goals, week and level is shown and paid after the next ride (`Goals.late()`). Every payment happens once.
* A ride that is ended in the pause stands still behind the last screen (`_rest()`): nothing more is ridden, paid or said there. A ride that is left without a last screen (menu, "from the start", shop) has kept its goals, level and paint all the same; the next last screen tells them (`Ways.news()`). The ghost and the times at the checkpoints always belong to the best run, also when the phone had closed the game in the middle of it.
* No network while a trail loads (only in a browser, the app has everything): the page says so and offers to try again. Parts of the program that are loaded late go through `bring()` (`src/core/late.js`) before `import()`, because many browsers never ask again for a module that did not come. A way to play that cannot be fetched becomes a race and says so.
* A trail that is ready while another app or a call is in front waits behind the pause screen (`away`). In the ways without an end the ride stops when nobody has touched anything for 40 seconds (`Ways.seen()`), or it would earn gears all night.
* `node tools/try/logic.mjs` plays the real game without a page in about a minute: every way on every trail, twenty rounds, the tour through all trails, old and broken saves, interruptions, rewards. `node tools/try/stops.mjs` does the bad moments in the real page. Both end with 1 when something is wrong; run the first after every change of the rules.

## How a ride feels

* `CameraRig._rush()` (`src/render/camera.js`): the faster, the wider, closer and lower the picture (`rush`), more of it in Deli Mod (`mad`), closer in the crouch before a jump (`load`). `kick(v)` opens the picture for half a second (jump, boost, start, finish), `press(v)` is a landing: down and up again. With the shaking switched off in the settings about a third of it is left, and nothing tilts.
* `FX.slam()` is the blow of a hard landing, `Wind` the pale threads at the edge of the picture: one drawing call that changes only three numbers, and none at all below about 40 km/h.
* A landing takes no speed: `Run._down()` remembers the speed along the ground, `_carry()` holds it for 0.4 s, and the brake lowers it like the speed itself. Any push that is spread over time has to end by itself, or it comes back much later in the air.
* Time runs down to 0.7 at the top of a long flight and under the finish arch (`tick()` in `src/game.js`), never less: a picture that stands still is taken for a hang.
* From a fall to riding again: 1.5 s at most, a tap after 0.5 s.
* Things close to the bars (`_brush()`, list `closeBy()`) are heard on their side. Within 40 cm they give some flow.
* `node tools/try/feel.mjs` writes down speed, camera, flights and sounds of a whole ride and takes series of pictures at the moments that are asked for. It rides twice: "NOT the same ride" means that something is left over from the ride before.

## Never stop while riding

* No new buffers, textures or shaders after the countdown. `Stage.calm()` says whether something large may be done now.
* Lists of the town are fixed when it is built (`Placer._pool`): the picture only moves the range that is drawn. Something that changes sends a few hundred bytes, never a whole list.
* `src/core/diary.js` writes down every picture that came late on the player's phone, with the place and the reason, and sends nothing anywhere. The player finds it under Ayarlar, Oyun bilgisi, and can copy it.
* No objects are made in the step of the physics or in the loops of the drawing code: `lean.js` replaces the parts of three.js that do.
