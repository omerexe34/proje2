// The application: owns renderer, sound, input, save game and the current run, and moves between menu and riding.
import { Stage } from './render/stage.js';
import { CityWorld } from './render/city.js';
import { CameraRig } from './render/camera.js';
import { Hero } from './render/hero.js';
import { FX, Pickups } from './render/fx.js';
import { Input } from './core/input.js';
import { Save } from './core/save.js';
import { platform, store } from './core/platform.js';
import { Run, EASY, NORMAL, EXPERT } from './game/run.js';
import { Autopilot } from './game/autopilot.js';
import { LEVELS, levelById, loadLevel, scanLevels, starsFor } from './game/levels/index.js';
import { Tour, LIVES } from './game/tour.js';
import { READY, RIDERS } from './game/garage.js';
import { UI, HINTS } from './ui/ui.js';
import { clamp, damp, lerp } from './core/math.js';

const HELP = { easy: EASY, normal: NORMAL, expert: EXPERT };

export class Game {
  constructor(canvas, uiRoot) { this.canvas = canvas; this.save = new Save(); this.input = new Input(); this.state = 'boot'; this.scale = 1; this.time = 0; this.uiRoot = uiRoot; this.slow = 0; this.freeze = 0; this.hud = {}; this.audio = null; this.hasGarage = true; this.riders = READY.riders; this.bodyKit = READY.body; }

  async boot() {
    const S = this.save.d.set, mobile = matchMedia('(pointer: coarse)').matches; this.mobile = mobile; this.first = weak() ? 'low' : { low: 'low', medium: 'medium' }[this.save.d.tuned] || (mobile ? 'medium' : 'high'); this.level = S.quality === 'auto' ? this.first : S.quality; this.stage = new Stage(this.canvas, this.level); this.stage.onSlow = () => this._lower(); this.rig = new CameraRig(this.stage.camera); this.rig.reduce = !S.shake; this._view();
    this.ui = new UI(this.uiRoot, this); await this.ui.init?.(); await scanLevels(); if (!levelById(this.save.d.level)?.ready) this.save.d.level = 'balat'; this._audio(); this._bind(); this.last = performance.now(); requestAnimationFrame(this.frame);
    const id = new URLSearchParams(location.search).get('level') || this.save.d.level; await this.load(!levelById(id) || levelById(id).endless ? 'balat' : id, { menu: true }); document.getElementById('boot')?.remove();
  }
  async _audio() { try { const { AudioEngine } = await import('./audio/audio.js'); const a = new AudioEngine({ base: 'assets/audio/' }), S = this.save.d.set; a.setVolumes({ master: 1, sfx: S.sfx, music: S.music }); this.audio = a; platform.music(S.music > 0); const un = () => { a.unlock().then(() => a.setMusic(this.state === 'menu' ? 'menu' : this.def?.music)).catch(() => {}); removeEventListener('pointerdown', un); removeEventListener('keydown', un); }; addEventListener('pointerdown', un); addEventListener('keydown', un); if (platform.native) un(); } catch (e) { console.warn('no sound: ' + e.message); } }
  sfx(name, o) { try { this.audio?.play(name, o); } catch { /* sound is optional */ } }
  _bind() {
    let px = null; const cv = this.canvas, up = () => { px = null; if (this.ga) this.ga.hold = false; }; cv.addEventListener('pointerdown', (e) => { if (this.state === 'garage') { px = e.clientX; this.ga.hold = true; this.ga.v = 0; cv.setPointerCapture?.(e.pointerId); } }); cv.addEventListener('pointermove', (e) => { if (px === null || this.state !== 'garage') return; const dx = e.clientX - px; px = e.clientX; this.ga.a += dx * 0.45; this.ga.v = dx * 20; }); cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
    const I = this.input; I.listen('pause', () => { if (RIDING.has(this.state)) this.pause(); else if (this.state === 'pause' && this.ui.name === 'pause') this.resume(); else this.ui.back?.(); }); I.listen('hidden', () => this.pause()); I.listen('restart', () => { if (this.state === 'ride' || this.state === 'pause') this.restart(); }); I.listen('fullscreen', () => this.fullscreen());
    I.listen('mute', () => this.set('music', this.save.d.set.music > 0 ? 0 : 0.7)); addEventListener('resize', () => { this.stage.resize(); this._view(); });
    // the graphics chip has forgotten everything (long time in the background): stop, and load the map again as soon as it is back
    if (!platform.native) { cv.addEventListener('webglcontextlost', () => this.pause()); cv.addEventListener('webglcontextrestored', () => { if (this.def && this.state !== 'loading') this.load(this.def.id, { menu: true }); }); }
    platform.onBack(() => this.back()); platform.onPause(() => { this.pause(); this.save.flush(); this.audio?.ctx?.suspend().catch(() => {}); }); platform.onResume(() => this.audio?.ctx?.resume().catch(() => {}));
  }
  // Upright screen: from behind and above, with steering. Wide screen: from the side.
  _view() { const S = this.save.d.set.view, v = S === 'side' || S === 'behind' ? S : innerHeight > innerWidth ? 'behind' : 'side'; if (this.rig.view !== v) { this.rig.view = v; this.rig.snap(); if (this.run) this.run.hand = !this.demo && v === 'behind'; } this.uiRoot.classList.toggle('behind', v === 'behind'); }
  // Back button of the phone: closes what is open, stops the ride, and leaves the game only from the main menu
  back() { if (RIDING.has(this.state)) this.pause(); else if (this.state === 'garage') this.leaveGarage(); else if (this.ui.name === 'menu') platform.exitApp(); else if (this.ui.name === 'pause') this.resume(); else this.ui.back?.(); }
  fullscreen() { try { const d = document; if (d.fullscreenElement) d.exitFullscreen(); else d.documentElement.requestFullscreen?.()?.catch?.(() => {}); } catch { /* not allowed here */ } }

  // ---- levels ------------------------------------------------------------------------------------------------------------
  // A newer call wins; when a file does not arrive, the player can try again or go back to the map that worked last.
  async load(id, opt = {}) {
    const n = (this._ln = (this._ln || 0) + 1), old = () => n !== this._ln; store.set(BUSY, String((+store.get(BUSY) || 0) + 1));
    try { await this._load(id, opt, old); if (!old()) this.good = id; } catch (e) { if (old()) return; console.error(e); this.state = 'trouble'; this._drop()(); this.def = null; this.audio?.resume?.(); this.ui.show('trouble', { retry: () => this.load(id, opt), menu: this.good && this.good !== id ? () => { this.tour = null; this.load(this.good, { menu: true }); } : null }); } finally { if (!old()) store.set(BUSY, ''); }
  }
  async _load(id, { menu = false } = {}, old) {
    this.state = 'loading'; this.ui.loading(id, 0); const { def, track, biome } = await loadLevel(id); if (old()) return; const past = this._drop(); const w = this.world = new CityWorld(this.stage, track, biome); this.def = def; this.track = track;
    await w.load((p) => old() || this.ui.loading(id, p * 0.85)); if (old()) { past(); return; } if (w.kits.failed) throw new Error('kit ' + w.kits.failed.join(', ')); const s = biome.sun || w.look?.d.sun, L = { dir: w.sun, color: s.color, intensity: s.intensity ?? s.power ?? 3, ambient: biome.fog?.color || w.look?.d.sky.mid || '#b8c8d4', ambientGain: 0.85 };
    const hero = await Hero.create(w, { rider: READY.riders.includes(this.save.d.look.rider) ? this.save.d.look.rider : (this.save.d.look.rider = 'kaan') }); if (old()) { hero.dispose(); past(); return; } this.hero = hero; await this.dress(); if (old()) { past(); return; } this.fx = new FX(w, L); this.pick = new Pickups(w, track); this.newRun(menu); this.ui.loading(id, 1); this.rig.style = biome.cam || {}; this.rig.snap(); this._camera(0); w.update(0.016, this.stage.camera, this._heroInfo()); this.stage.warm(w.scene); past(); w.kits.release(); this._bench();
    if (menu) this.menu(); else this.start();
  }
  // Picks a quality level that this device can draw at 60 pictures per second, before the player sees anything stutter
  _bench() {
    if (this.save.d.set.quality !== 'auto' || this.benched) return; this.benched = true; const T = this.stage, sc = this.world.scene, go = () => T.measure(sc, this.world.sun); let ms = go(); this.benchLog = [[this.level, ms]];
    while (ms > 12.5 && this._lower()) { ms = go(); this.benchLog.push([this.level, ms]); } if (ms > 12.5) { T.scale = clamp(Math.sqrt(11.5 / ms), 0.55, 1); T.resize(true); this.benchLog.push(['scale', T.scale]); }
    this.save.d.tuned = ms < 6 ? '' : this.level; this.save.write();      // the next start begins with this level; with plenty of time left it tries the better one again
  }
  // While riding only what costs no waiting: from high to medium the shaders change too, that has to wait for the next start
  _lower() { const n = { high: 'medium', medium: 'low' }[this.level], ride = RIDING.has(this.state); if (!n || this.save.d.set.quality !== 'auto') return false; if (ride && this.level === 'high') { this.late = true; return false; } this.level = n; this.stage.setQuality(n); this.world?.applyQuality(ride); return true; }
  _settle() { if (this.late) { this.late = false; this.state = 'menu'; this._lower(); } else if (this.world?.softLate) this.world.applyQuality(); }
  // Takes the old map away at once; rider and bike follow when the new ones are ready (returned function), so that their shaders are kept
  _drop() { const { world: w, hero: h, fx } = this; w?.dispose(); this.world = this.hero = this.fx = this.pick = null; this.stage.renderer.renderLists.dispose(); if (h) h.group.removeFromParent(); return () => { h?.dispose(); fx?.p.u.map.value.dispose(); w?.scene.traverse((o) => { o.geometry?.dispose?.(); for (const m of [].concat(o.material || [])) m.dispose?.(); }); }; }
  async dress() { try { const { dress } = await import('./render/gear.js'); await dress(this.hero, this.save); } catch (e) { console.warn(e.message); } }
  newRun(demo = false) { this._settle(); const r = RIDERS.find((q) => q.id === this.save.d.look.rider) || RIDERS[0]; this.run = new Run(this.track, { stats: r.stats, assist: demo ? EASY : HELP[this.save.d.set.help] ?? EASY }); this.run.hand = !demo && this.rig.view === 'behind'; this.demo = demo ? new Autopilot(this.run, { skill: 1, seed: Date.now() & 1023 }) : null; this.fx?.reset(); this.world?.emit('restart'); this.slow = 0; this.teach = null; }

  // ---- flow --------------------------------------------------------------------------------------------------------------
  menu() { this.state = 'menu'; if (!this.demo) this.newRun(true); this.run.go(); this._away(); this.ui.show('menu'); this.audio?.setMusic('menu'); this.rig.snap(); }
  // The rider of the menu is already rolling, clear of the posts of the start gate
  _away() { this.run.sim.reset(this.track.startX + 7, 5); }
  play(id = this.save.d.level) { this.save.d.level = id; this.save.write(); this.tour = null; if (levelById(id)?.endless) { this.tour = new Tour(this.def?.id); id = this.tour.map; } this._ride(id); }
  _ride(id) { if (this.def?.id === id && this.world) { this.newRun(); this.start(); } else this.load(id); }
  start() { this.audio?.resume?.(); this.state = 'count'; this.count = 2.4; this.ui.show('hud'); this.ui.countdown?.(3); this.rig.snap(); this.audio?.setMusic(this.def.music || this.world.biome.id); this.audio?.setAmbience?.(this.world.biome.id); }
  // Leaving the endless ride before the lives are gone still pays score, gears and record
  _endTour() { if (!this.tour || this.tour.done) return false; this.tour.done = true; this.finish(this.run.result()); this.audio?.resume?.(); this.state = 'results'; this.ui.show('results', this.results); return true; }
  restart() { if (this._endTour()) return; if (this.tour) { const T = this.tour = new Tour(this.def.id); if (T.map !== this.def.id) { this.load(T.map); return; } } this.newRun(); this.start(); this.count = 1.2; this.ui.show('hud'); }
  pause() { if (!RIDING.has(this.state)) return; this.before = this.state === 'count' ? 'count' : 'ride'; this.state = 'pause'; this.ui.show('pause'); this.audio?.suspend?.(); }
  // … and a short three, two, one, so that the thumbs are back in place before the bike moves
  resume() { if (this.state !== 'pause') return; this.input.clear(); this.ui.show('hud'); if (this.before === 'count') { this.state = 'count'; this.audio?.resume?.(); return; } this.state = 'back'; this.count = 1.2; this.ui.countdown(3); }
  quit() { if (this._endTour()) return; this.tour = null; this.audio?.resume?.(); this.newRun(true); this.menu(); }
  // ---- garage --------------------------------------------------------------------------------------------------------------
  // The rider stands at the start and turns with the finger; the camera goes to the part that is being chosen
  garage() { this.newRun(true); this.demo = null; this.run.hand = true; this.run.sim.reset(this.track.startX + 9, 0); this.state = 'garage'; this.ga = this.ga || { a: -38, d: 5.3, y: 0.92, v: 0, F: [5.3, 0.92] }; this.fx.reset(); this.ui.show('garage'); this.rig.snap(); }
  garageFocus(tab) { this.ga.F = { rider: [5.3, 0.92], bike: [6.3, 0.72], helmet: [2.1, 1.62], goggles: [1.7, 1.62], jersey: [2.6, 1.32], chest: [2.4, 1.3], neck: [2.0, 1.5], elbow: [2.4, 1.25], gloves: [2.3, 1.15], pack: [2.5, 1.1], pants: [2.9, 0.85], knee: [2.4, 0.75], shoes: [2.1, 0.45] }[tab] || [5, 0.95]; }
  changeRider() { return (this._wait = this._change().catch((e) => console.warn(e.message))); }
  async _change() { const n = (this._ch = (this._ch || 0) + 1), h = await Hero.create(this.world, { rider: this.save.d.look.rider }); const { dress } = await import('./render/gear.js'); h.setVisible(false); await dress(h, this.save); if (n !== this._ch || this.state !== 'garage' || !this.hero) { h.dispose(); return; } const old = this.hero; this.hero = h; old.group.removeFromParent(); h.setVisible(true); this.stage.warm(this.world.scene); old.dispose(); }
  async leaveGarage(play = false) { if (this._leaving) return; this._leaving = true; try { await this._wait; if (this.state !== 'garage') return; this.state = 'menu'; if (play) this.play(); else this.quit(); } finally { this._leaving = false; } }
  _garageCam(dt) {
    const G = this.ga, c = this.stage.camera, P = this.hero.pos, up = innerHeight > innerWidth; if (!G.hold) { G.a += G.v * dt; G.v *= Math.exp(-3 * dt); } G.d = damp(G.d, G.F[0], 5, dt); G.y = damp(G.y, G.F[1], 5, dt);
    const fov = up ? 42 : 34, a = G.a * Math.PI / 180, d = G.d * (up ? 1.12 : 1), half = d * Math.tan(fov * Math.PI / 360), y = P.y - 0.62 + G.y; c.fov = fov; c.updateProjectionMatrix(); const x = P.x + 0.05, z = P.z || 0, sx = Math.cos(a), sz = -Math.sin(a);     // angle 0 = from the front
    const side = up ? 0 : -half * 0.62 * c.aspect * 0.55, ty = y - (up ? half * 0.36 : 0); c.position.set(x + sx * d, ty + 0.24 * d * 0.6 + 0.1, z + sz * d); c.up.set(0, 1, 0); c.lookAt(x, ty, z); if (side) c.translateX(-side); c.updateMatrixWorld();
  }
  next() { const i = LEVELS.findIndex((l) => l.id === this.def.id), n = LEVELS[i + 1]; if (n?.ready && !n.endless && this.unlocked(n)) this.play(n.id); else this.quit(); }
  unlocked(l) { return this.save.stars() >= (l.need || 0) || !!this.save.best(l.id); }
  // Everything back to the first day: progress, rider and settings
  async wipe() { this.save.reset(); this.save.flush(); this.tour = null; this.results = null; for (const [k, v] of Object.entries(this.save.d.set)) this.set(k, v); await this.load('balat', { menu: true }); }
  set(k, v) { const S = this.save.d.set; S[k] = v; this.save.write(); if (k === 'music' || k === 'sfx') { this.audio?.setVolumes({ master: 1, sfx: S.sfx, music: S.music }); platform.music(S.music > 0); } if (k === 'quality') { this.level = v === 'auto' ? this.first : v; this.stage.setQuality(this.level); this.stage.ad = null; this.world?.applyQuality(); if (v === 'auto') { this.benched = false; this._bench(); } } if (k === 'view') this._view(); if (k === 'shake') this.rig.reduce = !v; this.ui.refresh?.(); }
  // The endless ride goes on with the next trail
  _onward() { const T = this.tour; T.next(); this.load(T.map); }
  finish(r) {
    if (this.tour) { const T = this.tour; T.add(r); if (!T.done) return; r = T.result(); } const def = this.tour ? LEVELS.find((l) => l.endless) : this.def;
    const stars = starsFor(def, r), had = new Set(LEVELS.filter((l) => l.ready && this.unlocked(l)).map((l) => l.id)), news = this.save.record(def.id, r, stars), earn = r.gears + (news.stars.filter(Boolean).length * 25) + (news.first ? 20 : 0); this.save.earn(earn); this.results = { def, r, stars, news, earn, unlocked: LEVELS.filter((l) => l.ready && this.unlocked(l) && !had.has(l.id)) };
  }

  // ---- main loop ---------------------------------------------------------------------------------------------------------
  frame = (now) => {
    requestAnimationFrame(this.frame); platform.keepAwake(RIDING.has(this.state)); const raw = Math.min(0.1, (now - this.last) / 1000); this.last = now; if (!this.world || this.state === 'loading' || this.state === 'boot' || this.state === 'trouble') { return; } this.time += raw;
    try { this.tick(Math.min(raw, 1 / 20), raw); } catch (e) { if (!this.failed) { this.failed = true; console.error(e); } }
  };
  tick(dt, raw = dt) {
    const run = this.run, st = this.state; if (st === 'pause') { this.stage.render(this.world.scene, 0, this.world.sun); return; }
    if (st === 'back') { const c = Math.ceil(this.count / 0.4); this.count -= dt; const n = Math.ceil(this.count / 0.4); if (n !== c) { this.ui.countdown(Math.max(0, n)); this.sfx(n > 0 ? 'count' : 'go'); } if (this.count <= 0) { this.state = 'ride'; this.audio?.resume?.(); } this.stage.render(this.world.scene, 0, this.world.sun); return; }
    if (st === 'count') { const c = Math.ceil(this.count / 0.8); this.count -= dt; const n = Math.ceil(this.count / 0.8); if (n !== c && n > 0) { this.ui.countdown?.(n); this.sfx('count'); } if (this.count <= 0) { this.state = 'ride'; run.go(); this.ui.countdown?.(0); this.sfx('go'); } }
    // slow motion on very big airs and on the last trick before a landing, never for long
    const S = run.sim, big = st === 'ride' && !S.grounded && S.landPred && S.airTime > 0.45 && S.airTime + S.landPred.t > 2.3 && run.tricks.air.any; this.slow = damp(this.slow, big && S.landPred.t > 0.35 ? 1 : 0, 5, dt); if (this.freeze > 0) this.freeze -= dt;
    let k = this.freeze > 0 ? 0.12 : lerp(1, 0.55, this.slow); if (this.teach) k = Math.min(k, this._teach(dt)); const g = dt * k; this.stage.fx.slowmo = this.slow;
    run.update(g, this.demo ? this.demo.think() : this.input.poll()); this._events(run); this.hero.update(run, g); if (run.state === 'ride' || run.state === 'finish') this.fx.ride(S, this.hero, g); this.pick.hide = st === 'garage'; this.pick.face = this.rig.view === 'behind' ? -1.0 : 0; this.pick.update(g, run.taken, this.stage.camera.position.x);
    this._camera(dt); this.fx.update(g, this.stage.camera); this.world.update(g, this.stage.camera, this._heroInfo()); const F = this.stage.fx, sp = S.speed, cz = run.tricks.crazy > 0 ? 1 : 0; F.speed = damp(F.speed, clamp((sp - 17) / 14, 0, 1) * 0.42 + cz * 0.16, 3, dt); F.flash = Math.max(0, F.flash - dt * 2.4);
    this.stage.render(this.world.scene, raw, this.world.sun); this.audio?.update?.(dt, { speed: sp, grounded: S.grounded, wheelsDown: S.wheelsDown, surface: S.surface, pedaling: S.cad > 0.5, braking: S.input.brake, skid: S.skid, compression: Math.max(S.jr.s, S.jf.s) / 0.2, airTime: S.airTime, paused: false, slowmo: this.slow, avalanche: run.threat || 0 }); this.audio?.setIntensity?.(clamp(run.tricks.flow + cz, 0, 1));
    if (st === 'ride' || st === 'count' || st === 'finish') this.ui.hud(this._hud());
    if (this.tour?.done && st === 'ride' && run.crashT > 1.2) { this.state = 'finish'; this.finishT = 1.4; }
    if (st === 'ride' && run.state === 'finish') { this.state = 'finish'; this.finishT = 0; } if (this.state === 'finish') { this.finishT += dt; if (this.finishT > 2.6 && this.tour && !this.tour.done) { this._onward(); return; } if (this.finishT > 2.6) { this.state = 'results'; this.ui.show('results', this.results); this.sfx('medal'); } }
    if (this.demo && (run.state === 'finish')) this.newRun(true), this.run.go(), this._away(), this.rig.snap();
  }
  // First-time tips: the world almost stops until the right button is pressed
  _teach(dt) {
    const t = this.teach, I = this.input.held, R = this.run; t.t += dt; if (t.air ? (t.id === 'trick' ? R.airAction : R.sim.input.lean) : t.key.some((k) => I[k])) { t.done = (t.done || 0) + dt; } if (t.done > 0.05 || t.t > 3.5 || this.run.state !== 'ride') { if (t.done) { this.save.d.taught[t.id] = (this.save.d.taught[t.id] || 0) + 1; this.save.write(); } this.teach = null; this.ui.clearHint(); return 1; }
    return Math.max(0.07, 1 - t.t * 6);
  }
  _hint(id) { const H = HINTS[id]; if (!H || this.demo || (id === 'steer' && !this.run.hand) || (this.save.d.taught[id] || 0) >= 2 || this.save.d.set.help === 'expert') return; this.ui.hint(id); const key = [].concat(H.key || []); if (H.air || (H.key && !key.some((k) => this.input.held[k]))) this.teach = { id, key, air: H.air, t: 0 }; else if (H.key) this.save.d.taught[id] = (this.save.d.taught[id] || 0) + 1; }
  _heroInfo() { const S = this.run.sim, i = this._hi || (this._hi = {}); i.x = this.hero.pos.x || S.x; i.y = this.hero.pos.y || S.y; i.z = this.hero.look.z; i.speed = S.speed; i.run = this.run; return i; }
  _camera(dt) {
    if (this.state === 'garage') { this._garageCam(dt || 0.016); return; }
    const run = this.run, S = run.sim, c = this._ci || (this._ci = {}), crash = run.state === 'crash', R = crash && run.ragdoll.active ? run.ragdoll.p[0] : null; c.x = R ? R.x : S.x; c.y = R ? R.y : S.y; c.z = R ? R.z : this.hero.look.z; c.vz = run.vz; c.floor = this._fl || (this._fl = (x) => this.track.top(x)); c.vx = crash ? 2 : S.ch.vx; c.vy = crash ? 0 : S.ch.vy; c.speed = crash ? 4 : S.speed; c.air = S.airTime; c.height = crash ? 0 : Math.max(0, S.y - 0.55 - this.track.topBelow(S.x, S.y)); c.grounded = S.grounded && !crash; c.slowmo = this.slow > 0.5; c.crash = crash; c.finish = run.state === 'finish'; c.menu = this.state === 'menu'; c.rough = S.surface === 'rock' ? 2.4 : 1; this.rig.update(dt || 0.016, c, this.world);
  }
  _hud() { const r = this.run, S = r.sim, T = r.tricks, h = this.hud; h.speed = S.speed * 3.6; h.time = r.time; h.score = this.tour && !this.demo ? this.tour.score + (this.tour.done || this.state === 'finish' || r.state === 'finish' ? 0 : Math.round(T.score * this.tour.bonus)) : T.score; h.lives = this.tour && !this.demo ? this.tour.lives : -1; h.mult = T.mult; h.flow = T.flow; h.crazy = T.crazy; h.progress = r.progress; h.live = r.state === 'ride' && !S.grounded ? T.live : ''; h.livePts = T.livePts || 0; h.gears = r.taken.size; h.gearsTotal = this.track.gears.length; h.air = S.airTime; h.manual = Math.max(S.manual, S.noseManual); h.charge = S.charge; h.state = r.state;
    const p = this._pv || (this._pv = this.hero.pos.clone()); p.copy(this.hero.pos); p.y += 0.9; const top = (1 - p.project(this.stage.camera).y) / 2; h.low = h.low ? top < 0.45 : top < 0.34; return h; }

  _events(run) {
    const fx = this.fx, S = run.sim, z = this.hero.look.z, demo = !!this.demo, sfx = (n, o) => { if (!demo) this.sfx(n, o); }, ui = demo ? NOUI : this.ui, buzz = (kind, p) => { if (!demo && this.save.d.set.vibrate && this.mobile) platform.haptic(kind, p); };
    for (const e of run.drain()) { this.world.emit(e.type, e); switch (e.type) {
      case 'preload': sfx('preload'); break; case 'hop': sfx('jump', { gain: 0.5 + 0.5 * e.power }); break;
      case 'air': fx.burst(e.x - 0.3, this.track.topBelow(e.x, e.y + 0.5), z, S.surface, 0.45, S.ch.vx); break;
      case 'trickStart': sfx('whoosh', { pitch: 0.9 + Math.random() * 0.3 }); break; case 'trickDone': sfx('trick', { pitch: 1 + 0.08 * Math.min(6, e.n) }); break;
      case 'land': { const p = clamp(e.vn / 7, 0.25, 1.8); fx.burst(e.x, this.track.topBelow(e.x, S.y), z, e.surface, p, S.ch.vx); this.rig.addShake(p * 0.34 + (e.grade === 'sketchy' ? 0.25 : 0)); sfx(e.grade === 'perfect' && e.air > 0.6 ? 'landPerfect' : e.vn > 7 ? 'landHard' : 'land', { gain: clamp(0.35 + e.vn / 9, 0.3, 1) }); buzz('land', p); ui.landed(e); if (e.scored?.big) { this.stage.fx.flash = 0.10; sfx('cheer', { gain: 0.6 }); } else if (e.scored && e.air > 0.6 && this.world.crowdAt?.(e.x, 40, 4)) sfx('cheer', { gain: 0.3 }); break; }
      case 'crash': this.hero.update(run, 0); run.startRagdoll(this.hero.joints(), clamp(e.speed / 14, 0.4, 1.3)); fx.burst(e.x, this.track.topBelow(e.x, e.y), z, S.surface, 1.6, S.ch.vx); this.rig.addShake(0.9); this.freeze = 0.09; sfx('crash'); buzz('crash'); if (this.tour && !demo && this.state !== 'finish') { const T = this.tour; T.lives--; if (T.lives <= 0) { T.done = true; run.over = true; this.finish(run.result()); } } if (this.state !== 'finish') ui.crashed(e, this.tour?.lives); break;
      case 'bodyHit': for (const h of e.hits) if (h.v > 2.5) { fx.burst(h.x, h.y, h.z, S.surface, clamp(h.v / 9, 0.2, 1), 0); if (h.v > 4) sfx('bail', { gain: clamp(h.v / 12, 0.2, 0.9) }); } break;
      case 'gear': fx.pickup(e.x, e.y, e.z); sfx('gear', { pitch: Math.pow(2, Math.min(12, e.combo) / 12) }); ui.gear?.(e); break;
      case 'smash': { const d = this.world.smash.look(e.kind); fx.bits(e.x, e.y + 0.3, e.z || 0, d.colors, d.bits || 22, clamp(e.speed / 12, 0.6, 1.6)); if (d.puff) fx.burst(e.x, e.y + 0.3, e.z || 0, d.puff, 0.9, S.ch.vx * 0.5); sfx(d.sound || 'crate'); ui.bonus({ name: d.name, points: 100, smash: true }); break; }
      case 'boost': sfx('whoosh', { gain: 1, pitch: 1.4 }); this.rig.addShake(0.25); break;
      case 'crazy': this.stage.fx.flash = 0.22; sfx('flow'); this.rig.addShake(0.4); ui.crazy?.(true); buzz('crazy'); break; case 'crazyEnd': ui.crazy?.(false); break;
      case 'bonus': ui.bonus(e); sfx('combo'); break; case 'hint': this._hint(e.id); break;
      case 'checkpoint': ui.checkpoint?.(e); sfx('checkpoint'); sfx('cowbell', { gain: 0.35 }); fx.confetti(e.x, this.track.top(e.x) + 0.2, -1.6, 26, -0.15); fx.confetti(e.x, this.track.top(e.x) + 0.2, 1.7, 26, -0.15); break;
      case 'respawn': this.hero.mode = 'ride'; if (Math.abs(S.x - this.rig.o.x) > 8) { this.rig.snap(); this.stage.fx.flash = 0.2; } else this.rig.first = false; fx.tr.last = null; ui.respawned?.(); break;
      case 'finish': if (!demo) { this.finish(e.result); ui.finished?.(this.results, this.tour); sfx('finish'); sfx('cheer'); sfx('airhorn', { gain: 0.3 }); for (const q of [-2, 0, 2]) fx.confetti(S.x + 4 + q, this.track.top(S.x + 4) + 0.3, -1.8, 50, 0); } break;
    } }
  }
}
const RIDING = new Set(['ride', 'count', 'back']);
// Counts loads that never ended. Two in a row: the phone probably closed the game because of too little memory, so it starts with the light pictures
const BUSY = 'dik-inis-busy', weak = () => +store.get(BUSY) >= 2 || (navigator.deviceMemory || 8) <= 3;
const NOUI = new Proxy({}, { get: () => () => {} });
void levelById;
