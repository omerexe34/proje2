// The application: owns renderer, sound, input, save game and the current run, and moves between menu and riding.
import { Stage, QUALITY, LEVELS as STEPS } from './render/stage.js';
import { CityWorld } from './render/city.js';
import { CameraRig } from './render/camera.js';
import { Hero } from './render/hero.js';
import { FX, Pickups } from './render/fx.js';
import { Input } from './core/input.js';
import { Save, KEY } from './core/save.js';
import { platform, store } from './core/platform.js';
import { view } from './core/screen.js';
import { Run, EASY, NORMAL, EXPERT } from './game/run.js';
import { Autopilot } from './game/autopilot.js';
import { LEVELS, levelById, loadLevel, nextOf, scanLevels, starsFor } from './game/levels/index.js';
import { Tour, LIVES } from './game/tour.js';
import { both } from './game/goals.js';
import { Ways } from './ways.js';
import { Market } from './game/market.js';
import { Trace } from './game/trace.js';
import { Diary } from './core/diary.js';
import { bring } from './core/late.js';
import { READY, RIDERS } from './game/garage.js';
import { Folk } from './render/folk.js';
import { Rear } from './render/rear.js';
import { UI, hintOf } from './ui/ui.js';
import { bikeOf, hubOf, lookOf } from './game/garage.js';
import { show } from './render/lists.js';
import { cast } from './render/caster.js';
import { breath } from './render/kits.js';
import { dropGLB } from './core/assets.js';
import { clamp, damp, lerp } from './core/math.js';

const HELP = { easy: EASY, normal: NORMAL, expert: EXPERT };
const TURNS = { bar: 1.2, whip: 0.85, spin: 0.95 }, BREAKS = { hay_bale: 'hay', stump: 'log', barrel: 'barrel' }, LOOSE = new Set(['dirt', 'grass', 'sand', 'snow']);      // for the ears: tricks in which something turns (and how high it sings), things that do not break like a crate, ground a fallen bike ploughs through

export class Game {
  constructor(canvas, uiRoot) { this.canvas = canvas; this.save = new Save(); this.input = new Input(); this.state = 'boot'; this.scale = 1; this.time = 0; this.uiRoot = uiRoot; this.slow = 0; this.hud = {}; this.audio = null; this.hasGarage = true; this.busy = 0; this.riders = READY.riders; this.bodyKit = READY.body; this.diary = new Diary(); }

  // Right after a chip has fallen over it may refuse the first call or two
  async _stage() { for (let i = 0; ; i++) try { return new Stage(this.canvas, this.level); } catch (e) { if (i > 3) throw e; console.warn(e.message); await new Promise((r) => setTimeout(r, 900)); } }
  async boot() {
    this.ways = new Ways(this); this.market = new Market(this.save);
    const S = this.save.d.set, mobile = matchMedia('(pointer: coarse)').matches; this.mobile = mobile; this.weak = weak(); this.level = this._begin(); if (mobile) platform.rate(60);      // (a phone with a faster screen shows 60 as well: even pictures, and it stays cool)
    this.stage = await this._stage(); this.stage.pace.cool = mobile; this.stage.onSlow = () => this._lower(); this.stage.onWrong = (t) => this.diary.wrong(t); this.rig = new CameraRig(this.stage.camera); this.rig.reduce = !S.shake; this.rig.far = S.dist; this._view();
    this.ui = new UI(this.uiRoot, this); await this.ui.init?.(); await scanLevels(); this._opened(); this._start(); this.heard = this._audio(); this._bind(); this.last = performance.now(); requestAnimationFrame(this.frame); const N = this._noted(); if (N) { await this.load(N.id, { menu: true, then: () => this._reopen(N) }); document.getElementById('boot')?.remove(); this._shop(); return; }
    const want = new URLSearchParams(location.search).get('level'), id = want || this.save.d.level; if (this.flat && !want) this.menu(); else await this.load(!levelById(id) || levelById(id).endless ? 'balat' : id, { menu: true }); document.getElementById('boot')?.remove(); this._shop();
  }
  // Phones: the menu is a picture. Nothing is drawn, moved or made ready behind it, so it is there at once, answers every finger and leaves the phone cool; trail and workshop are fetched
  // when they are wanted. Strong machines show the trail itself, with somebody riding down
  get flat() { return this.mobile || this.weak || this.level === 'low'; }
  // The shop of the phone, when the app has been built with it (docs/mobil/SATIS.md): prices, and what has been paid for before
  async _shop() { try { const { provider } = await import('./core/shop.js'); if (await this.market.connect(await provider())) this.ui.refresh?.(); } catch (e) { console.warn('shop: ' + e.message); } }
  async _audio() { try { const { AudioEngine } = await import('./audio/audio.js'); const a = new AudioEngine({ base: 'assets/audio/', lean: this.weak }), S = this.save.d.set; a.setVolumes({ master: 1, sfx: S.sfx, music: S.music }); this.audio = a; platform.music(S.music > 0); const un = () => { a.unlock().then(() => a.setMusic(this.state === 'menu' ? 'menu' : this.def?.music)).catch(() => {}); removeEventListener('pointerdown', un); removeEventListener('keydown', un); }; addEventListener('pointerdown', un); addEventListener('keydown', un); if (platform.native) un(); } catch (e) { console.warn('no sound: ' + e.message); } }
  sfx(name, o) { try { this.audio?.play(name, o); } catch { /* sound is optional */ } }
  _bind() {
    // garage: one finger turns the stand and lifts the camera, two fingers (or the wheel) come closer
    const cv = this.canvas, on = new Map(), apart = () => { const [a, b] = [...on.values()]; return b ? Math.hypot(a.x - b.x, a.y - b.y) : 0; }, up = (e) => { on.delete(e.pointerId); if (this.ga) this.ga.hold = on.size > 0; }; cv.addEventListener('pointerdown', (e) => { if (this.state !== 'garage') return; on.set(e.pointerId, { x: e.clientX, y: e.clientY }); this.ga.hold = true; this.ga.v = 0; cv.setPointerCapture?.(e.pointerId); });
    cv.addEventListener('pointermove', (e) => { const p = on.get(e.pointerId), G = this.ga; if (!p || this.state !== 'garage') return; const dx = e.clientX - p.x, dy = e.clientY - p.y, was = apart(); p.x = e.clientX; p.y = e.clientY; if (on.size > 1) { if (was > 20) G.zoom = clamp(G.zoom * apart() / was, 0.85, 5); return; } const k = 0.45 / Math.sqrt(G.zoom); G.a += dx * k; G.v = dx * k * 44; G.lift = clamp(G.lift + dy * 0.0045, -0.75, 1.1); }); cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
    cv.addEventListener('wheel', (e) => { if (this.state !== 'garage') return; e.preventDefault(); this.ga.zoom = clamp(this.ga.zoom * Math.exp(-e.deltaY * 0.0012), 0.85, 5); }, { passive: false });
    const I = this.input; I.listen('pause', () => { if (RIDING.has(this.state)) this.pause(); else if (this.state === 'pause' && this.ui.name === 'pause') this.resume(); else this.ui.back?.(); }); I.listen('hidden', () => this.pause()); I.listen('restart', () => { if (this.tour) this.pause(); else if (this.state === 'ride' || this.state === 'pause') this.restart(); }); I.listen('fullscreen', () => this.fullscreen());
    I.listen('mute', () => this.set('music', this.save.d.set.music > 0 ? 0 : 0.7)); addEventListener('resize', () => { this.stage.resize(); this._view(); if (this.ga) this.ga.free = null; });
    // the graphics chip has forgotten everything (long time in the background, or its driver fell over): stop, and go on at the same place as soon as it is back
    cv.addEventListener('webglcontextlost', () => this._lost()); cv.addEventListener('webglcontextrestored', () => this._again());
    // away: another app or a phone call is in front. A trail that is ready only now waits behind the pause screen (start())
    // (Whoever taps on play, go on or start again is here: when another app keeps the sound for good, Android never says that it is over)
    platform.onPause((why) => { if (why === 'away' || why === 'call') this.away = true; }); platform.onResume(() => (this.away = false)); addEventListener('pagehide', () => this.save.leave()); I.listen('hidden', () => this.save.leave());
    // a browser with the game in two tabs: what the other one has saved is taken over as soon as this one is looked at again
    if (!platform.native) { document.addEventListener('visibilitychange', () => document.hidden || this._other()); addEventListener('storage', (e) => e.key === KEY && !RIDING.has(this.state) && this._other()); }
    platform.onBack(() => this.back()); platform.onPause(() => { this.pause(); this.save.flush(); this._note(); this.audio?.ctx?.suspend().catch(() => {}); }); platform.onResume(() => this.audio?.ctx?.resume().catch(() => {}));
  }
  _other() { if (!this.save.again()) return; this._opened(); const n = this.ui.name; if ((this.state === 'menu' && (n === 'menu' || n === 'goals')) || (this.state === 'garage' && n === 'garage')) this.ui.show(n); }
  // Upright screen: from behind and above, with steering. Wide screen: from the side.
  _view() { const S = this.save.d.set.view, v = S === 'side' || S === 'behind' ? S : innerHeight > innerWidth ? 'behind' : 'side'; if (this.rig.view !== v) { this.rig.view = v; this.rig.snap(); if (this.run) this.run.hand = !this.demo && v === 'behind'; } this.uiRoot.classList.toggle('behind', v === 'behind'); }
  // Back button of the phone: closes what is open, stops the ride, and leaves the game only from the main menu
  back() { if (this.ui.shut?.()) return; if (RIDING.has(this.state)) this.pause(); else if (this.state === 'garage') this.leaveGarage(); else if (this.ui.name === 'menu') platform.exitApp(); else if (this.ui.name === 'pause') this.resume(); else this.ui.back?.(); }
  fullscreen() { try { const d = document; if (d.fullscreenElement) d.exitFullscreen(); else d.documentElement.requestFullscreen?.()?.catch?.(() => {}); } catch { /* not allowed here */ } }

  // ---- levels ------------------------------------------------------------------------------------------------------------
  // A newer call wins; when a file does not arrive, the player can try again or go back to the map that worked last.
  async load(id, opt = {}) {
    this.asked = [id, opt]; this.busy++; const n = (this._ln = (this._ln || 0) + 1), old = () => n !== this._ln, D = this.diary, name = levelById(id)?.name || id; D.load(name); D.at(`${name}, yükleme`); store.set(BUSY, String((+store.get(BUSY) || 0) + 1));
    try { await this._load(id, opt, old); if (!old()) this.good = id; } catch (e) { if (old()) return; console.error(e); D.wrong(e); this.state = 'trouble'; this._drop()(); this.def = null; this.audio?.resume?.(); this.ui.show('trouble', { retry: () => this._retry(id, opt), menu: (this.good || 'balat') !== id ? () => this._giveUp() : null }); } finally { this.busy--; this._sweep(); if (!old()) { store.set(BUSY, ''); D.loaded(this); } }
  }
  // "Tekrar dene". If not even the first trail has come, the page starts anew: parts of the program may be missing, and many browsers do not ask for them again (core/late.js). Still no network: it stays here
  async _retry(id, opt) { if (!this.good && !platform.native) try { await fetch(location.href, { cache: 'no-store' }); location.reload(); return; } catch { /* no network */ } return this.load(id, opt); }
  async _load(id, { menu = false, note = '', then, held = null } = {}, old) {
    this._noRoom(); this.state = 'loading'; this.stage.near = false; if (this.late) this._level(this.late); this.ui.loading(id, 0); if (note) { const p = this.ui.scr?.querySelector('p'); if (p) p.textContent = note; } const { def, track, biome } = await loadLevel(id); if (old()) return; const sound = this.heard.then(() => this.audio?.load(def.music || biome.id, biome.id, !!track.hunts?.length)); this.save.tryOn = null; const stay = this.hero?.sig === this._sig() && this.hero, past = this._drop(stay); const w = this.world = new CityWorld(this.stage, track, biome); this.def = def; this.track = track;
    await w.load((p) => old() || this.ui.loading(id, p * 0.75)); if (old()) { past(); return; } if (w.kits.failed) throw new Error('kit ' + w.kits.failed.join(', ')); const s = biome.sun || w.look?.d.sun, L = { dir: w.sun, color: s.color, intensity: s.intensity ?? s.power ?? 3, ambient: biome.fog?.color || w.look?.d.sky.mid || '#b8c8d4', ambientGain: 0.85 };
    const hero = stay || await Hero.create(w, { bike: bikeOf(this.save), rider: READY.riders.includes(this.save.d.look.rider) ? this.save.d.look.rider : (this.save.d.look.rider = 'kaan') }); if (old()) { hero.dispose(); past(); return; } this.hero = hero; hero.detail = this._detail(); if (stay) { w.scene.add(hero.group); hero.world = w; hero.mode = 'ride'; show(hero.group, hero.detail); } else await this.dress(); if (old()) { past(); return; } await this._folk(w, track); if ((!menu || held) && !old()) await this.ways.prepare(w, old); if (old()) { past(); return; } this.ui.loading(id, 0.85);
    await breath(); if (old()) { past(); return; }      // (as long as one piece of work goes on the loading bar stands still)
    this.fx = new FX(w, L); this.pick = new Pickups(w, track); this._rear(); this.newRun(menu); this.rig.style = biome.cam || {}; this.rig.snap(); this._camera(0); w.update(0.016, this.stage.camera, this._heroInfo()); if (!(await this.stage.compile(w.scene, w.scene, { stop: old, on: (k) => this.ui.loading(id, 0.85 + 0.13 * k) }))) { past(); return; }
    await breath(); if (old()) { past(); return; } this.stage.prime(w.scene, w.sun); this.ui.loading(id, 1); past(); w.kits.release(); await breath(); if (old()) return; await this._tune(); await this._fits; this.stage.calm(); if (!menu) await Promise.race([sound, new Promise((r) => setTimeout(r, 3000))]); if (old()) return;      // a ride starts with its music and the sounds of its place: nothing of them is left to be made on the way
    if (then) then(); else if (menu) this.menu(); else this.start();
  }
  // The level to begin with: the one chosen by hand, or what this device could do the last time
  _begin() { const d = this.save.d, q = d.set.quality; return q !== 'auto' && QUALITY[q] ? q : this.weak ? 'low' : QUALITY[d.fits] && !(this.mobile && STEPS.indexOf(d.fits) > 1) ? d.fits : this.mobile ? 'medium' : 'high'; }
  // Finds out what this device can draw without stuttering, before the player sees anything: the size of the picture and, in automatic mode, the best level. Every pixel of the screen
  // comes first, then glow, finer filters and larger pictures
  async _tune() {
    if (this.benched) return; this.benched = true; const T = this.stage, P = T.pace, d = this.save.d, L = this.benchLog = [], go = () => { const b = T.bench(this.world.scene, this.world.sun); L.push([this.level, b]); return b; }, few = (b) => b.px < Math.min(T.q.keep, 0.86 * T.full[0] * T.full[1]), by = (k) => STEPS[STEPS.indexOf(this.level) + k]; let b = go(); if (d.set.quality !== 'auto') return;
    while (few(b) && by(-1)) { d.fell = this.level; if (!(await this._turn(by(-1)))) return; b = go(); }
    // up while there is plenty of time left; a level that has already been too much gets another chance only with much more of it
    // (a phone never goes above medium by itself: glow and fine structures are hardly seen on a small screen, but make it hot. Whoever wants them can choose them)
    for (let n; (n = by(1)) && !this.weak && n !== this.hot && !(this.mobile && n !== 'medium') && b.chip < P.T * { medium: 0.35, high: 0.4, ultra: 0.5 }[n] * (d.fell === n ? 0.6 : 1) && b.all < P.T * 0.65;) { const was = this.level; if (!(await this._turn(n))) return; b = go(); if (few(b)) { d.fell = n; if (await this._turn(was)) go(); break; } }
    // (twice in a row the phone gave up while loading, so this time it is the lowest level: once that is no verdict about the phone. When it happens again, it stays there)
    if (!this.hot) { if (this.weak && !d.frail && (navigator.deviceMemory || 8) > 3) { d.frail = 1; if (STEPS.indexOf(d.fits) > STEPS.indexOf('medium')) d.fits = 'medium'; } else d.fits = this.level; } this.save.write();
  }
  // Another level: its shaders are built in peace, behind the loading screen or a still picture. false: something newer has come in between
  async _turn(n) {
    const S = this.stage, w = this.world, k = (this._lv = (this._lv || 0) + 1), old = () => k !== this._lv || this.world !== w; if (this.room && !this.room.on) this._noRoom(); this.level = n; this.late = ''; S.setQuality(n); w.applyQuality(); S.rear?.fit();
    await Promise.all([this._fit(), S.compile(w.scene, w.scene, { stop: old })]); if (old()) return false; S.prime(w.scene, w.sun); return true;
  }
  // The same with the map in view (settings, or a phone that has become hot): meanwhile the last picture stands still
  async _level(n) {
    const S = this.stage, w = this.world, k = (this._lq = (this._lq || 0) + 1); this.benched = false; this.late = ''; if (!w || this.state === 'loading') { this.level = n; S.setQuality(n); this.stopped = false; return; }
    const pic = this._seen ? null : S.still(w.scene, w.sun); this.stopped = true; this.ui.quality?.(true); try { if (await this._turn(n) && this.state !== 'loading') await this._tune(); } finally { pic?.remove(); if (k === this._lq) { this.stopped = false; this.still = 0; this.ui.quality?.(); } }
  }
  // Pictures come late although they are small already (a hot phone): the level below. While riding only what costs no waiting, new shaders are built at the next stop (see frame())
  _lower() {
    const n = STEPS[STEPS.indexOf(this.level) - 1]; if (!n || this.late || this.save.d.set.quality !== 'auto') return; this.hot = this.level; this.late = n; this.diary.event('kalite', `Telefon yavaşladı, görüntü bir kademe düştü: ${n} (${this.def?.name || ''} ${Math.round(this.run?.sim.x || 0)} m)`); if (!this.world || !RIDING.has(this.state)) return; if (this.stage.q.post && !QUALITY[n].post) { this.stage.ease(n); return; } this.level = n; this.stage.setQuality(n, true); this.world.applyQuality(true);
  }
  _settle() { if (this.world?.softLate && !this.late) { this.world.applyQuality(); this._fit(); } this.stage.calm(); }
  // Triangles and pictures that fit what is on the screen: everything in the garage, less while riding (nothing moves by more than a point of the screen). hero: only rider and bike
  _detail() { return this.state === 'garage' || this.level === 'ultra' ? 'full' : 'ride'; }
  _fit(hero = false) { const h = this.hero, S = this.stage; S.near = this.state === 'garage'; if (h) { h.detail = this._detail(); show(h.group, h.detail); } return (this._fits = (async () => { if (h) await S.put('hero', [h.group]); if (!hero) await this.world?.pictures(); })().catch((e) => console.warn(e.message))); }
  // What rider and bike look like, as text: when it is the same on the next map, they simply go along
  _sig() { const L = this.save.d.look; return JSON.stringify([L.rider, lookOf(this.save), L.bike, bikeOf(this.save), this.level === 'low']); }
  // Frees the pictures of what nobody wears any more, and the files of the other riders; not while somebody is being dressed
  _sweep() { this.stage.pics.sweep(() => (this.busy || !this.world || !this.hero ? null : [this.world.scene, this.hero.group])); for (const r of READY.riders) if (r !== this.save.d.look.rider) dropGLB(`assets/models/rider_${r}.glb`); for (const b of READY.bikes) if (b !== bikeOf(this.save)) dropGLB(`assets/models/bike_${b}.glb`); }
  // Takes the old map away at once; rider and bike follow when the new ones are ready (returned function), so that their shaders are kept
  // The neighbours of this map; without their files the ride goes on without them
  async _folk(w, track) { const n = {}; for (const p of [...(track.hunts || []), ...(track.people || [])]) n[p.kind] = p.kind === 'teyze' ? 2 : 1; if (!Object.keys(n).length) return; try { const f = await Folk.create(w, n); if (this.world === w) this.folk = f; else f.dispose(); } catch (e) { console.warn('folk: ' + e.message); } }
  // The mirror at the top: only where somebody comes from behind
  _rear() { const w = this.world, S = this.stage, P = this.folk?.pool; S.rear?.dispose(); S.rear = w && P && (P.dayi || P.kopek) ? new Rear(S, w).bring(this.folk, this.ways.set?.moving, this.ways.set?.tunnel) : null; }
  _look(dt, run) {
    const R = this.stage.rear, U = this.ui; if (!R) { this.hud.who = ''; return; } const h = run.hunter, on = h && !run.halt && !this.demo && RIDING.has(this.state) && (h.mode === 'run' || h.mode === 'throw' || h.mode === 'ride'); if (R.css !== this.stage.css && RIDING.has(this.state)) { const b = U.way.place(); if (b) { R.css = this.stage.css; R.place(b); } }
    // (it looks at the figure as it is drawn: in a leap down a wall that is up to a metre above the place where the game counts it, and a dog's head was cut off)
    let q = null; if (on) { const o = this.folk?.pool[h.kind]?.[0], P = o?.id === 'hunter' && o.seen && Math.abs(o.root.position.x - h.x) < 1.5 ? o.root.position : h; q = this._who || (this._who = {}); q.kind = h.kind; q.mode = h.mode; q.x = P.x; q.y = P.y; q.z = P.z; }
    R.aim(dt, q, this.hero.pos.x, this.hero.pos.z); this.hud.who = on ? h.kind : ''; this.hud.whoGap = on ? Math.max(0, Math.min(run.sim.x, run.sim.rw.x) - h.x - 1.1) : 0;
  }
  _drop(stay) { this.stage.rear?.dispose(); this.stage.rear = null; this.ways?.drop(); this.folk?.dispose(); this.folk = null; const { world: w, hero: h, fx } = this; w?.dispose(); this.world = this.hero = this.fx = this.pick = null; this.stage.renderer.renderLists.dispose(); if (h) h.group.removeFromParent(); return () => { if (!stay) h?.dispose(this.hero); fx?.p.u.map.value.dispose(); w?.scene.traverse((o) => { o.geometry?.dispose?.(); for (const m of [].concat(o.material || [])) m.dispose?.(); }); }; }
  dress() { return (this._putting = this._dress()); }
  // Clothes that are being put on are finished before a ride begins, or it would begin with standstills and without a shadow (but nobody waits for a slow network)
  async _worn() { for (let p, late; p !== this._putting;) { late ||= new Promise((r) => setTimeout(r, 3000, 'late')); p = this._putting; if ((await Promise.race([p, late])) === 'late') return; } }
  async _dress() { if (this.state !== 'garage') { this.save.tryOn = null; this.save.bare = false; } try { const { dress } = await import('./render/gear.js'); const h = this.hero, s = this._sig(); this.busy++; try { await dress(h, this.save); h.sig = s; this.room?.fresh(); } finally { this.busy--; } this._sweep(); } catch (e) { console.warn(e.message); } }
  newRun(demo = false) { if (this.hero) cast(this.hero); this._settle(); this._unnote(); this.ui?.urge?.(false); const r = RIDERS.find((q) => q.id === this.save.d.look.rider) || RIDERS[0]; const T = demo ? null : this.tour, k = T?.pace || 1, M = this.ways.make(demo), can = this.market.stats(r.stats, bikeOf(this.save)); this.run = new Run(this.track, { loop: !!M?.loop,  stats: { ...can, topSpeed: can.topSpeed * k, power: can.power * k }, hard: T?.hard, assist: demo ? EASY : HELP[this.save.d.set.help] ?? EASY }); this.run.hand = !demo && this.rig.view === 'behind'; this.demo = demo ? new Autopilot(this.run, { skill: 1, seed: Date.now() & 1023 }) : null; this.ways.begin(this.run); this._fresh(!!demo); this.world?.emit('restart'); this.slow = 0; this.teach = this.flipTip = null; }
  // Tracks and dirt are gone; splashes are heard only when the player rides
  _fresh(demo) { this.hero?.clean(demo); if (this.fx) { this.fx.reset(); this.fx.on = demo ? null : (n, gain) => this.sfx(n, { gain, pitch: 0.92 + 0.16 * Math.random() }); } }

  // The graphics chip is gone. The ride stands still and is written down. Usually the chip is back within a moment; when it is not, the page starts anew and finds the ride again (_noted())
  _lost() {
    const now = performance.now(), again = !document.hidden && now - (this.lostAt ?? -1e9) < 18e4; this.lostAt = now; this.gone = true; this.diary.event('çip', `Grafik çipi kayboldu (${document.hidden ? 'arka planda' : 'öndeyken'}, ${this.state})`, true); this.pause(); this.save.flush(); this._note(true);
    // (twice within three minutes and nobody was away: too much for this chip, so one level down)
    if (again && this.save.d.set.quality === 'auto') { const n = STEPS[STEPS.indexOf(this.level) - 1]; if (n) { this.hot = this.level; this.late = n; } }
    clearInterval(this._goneT); let left = 5; this._goneT = setInterval(() => { if (!document.hidden && --left < 0) { clearInterval(this._goneT); location.reload(); } }, 1000);
  }
  // It is back but empty: the map is loaded again, and everything goes on where it was (a ride: from the last safe place, on the pause screen)
  _again() {
    this.gone = false; clearInterval(this._goneT); this.diary.event('çip', `Grafik çipi ${Math.round((performance.now() - this.lostAt) / 1000)} sn sonra geri geldi`); if (RIDING.has(this.state)) this.pause();      // (a ride that began in between)
    if (this.state === 'loading' || !this.def) { if (this.asked) this.load(...this.asked); return; } const M = this.ways.mode; if (this.state === 'pause' && M?.over) { if (!this.ways.paid) this.ways.finish(this.run.result()); this.state = 'results'; }      // (it was over already, only the last scene is missing)
    const was = this.state, R = this.run, T = this.tour, res = this.results; this.hero = this.hero && Object.assign(this.hero, { sig: null });
    if (was === 'finish' && T && !T.done) { this._onward(); return; } const held = was === 'pause' && !this.demo ? M : null, then = was === 'pause' && !this.demo ? () => { this._hold(R, M); this._note(); } : was === 'garage' ? () => this.garage() : was === 'finish' || was === 'results' ? () => { this.menu(); this.tour = T; this.results = res; this.state = 'results'; this.ui.show('results', res); } : undefined; this.load(this.def.id, { menu: true, note: 'Görüntü yenileniyor', then, held });
  }
  // A ride that was interrupted stands still again behind the pause screen. M: its way of playing, with the things and people that belong to it
  _hold(R, M = null) {
    if (M) { const W = this.ways; this.track = this.pick.track = R.track; W.mode = M; W.set?.show(M.loop || M.hazards ? R : null, M); W.foe?.show(M.rival || null); }
    this.run = R; this.demo = null; if (R.state === 'crash') R.respawn(); for (const id of R.broken) this.world.smash?.set(id, false); this._fresh(false); this.hero.mode = 'ride'; this.hero.update(R, 0.001); this.rig.snap(); this._camera(0); this.world.update(0.001, this.stage.camera, this._heroInfo()); this.before = R.state === 'ready' ? 'count' : 'ride'; if (this.before === 'count') this.count = 2.4; this.state = 'pause'; this.still = 0; this.ui.show('pause'); this._told(); }
  // The numbers over the pause screen (after a new start of the page they would stand at 0)
  _told() { const h = this._hud(), L = this.ui.last; L.shown = h.score; L.n = 0; this.ui.hud(h); }
  // The app may be thrown away while it is in the background: the ride is written down, and the next start goes on with it
  _unnote() { if (platform.native || this.noted) { this.noted = false; store.set(NOTE, ''); } }
  // (in a browser only when the graphics chip is gone and the page may have to start anew)
  _note(lost = false) {
    if (!platform.native && !lost) return; this.noted = true; const r = this.run, T = this.tour && !this.tour.done ? this.tour : null, t = r?.tricks, at = Date.now(), tour = T && { shift: T.shift, lives: T.lives, stage: T.stage, score: T.score, sum: T.sum, goals: T.goals, level: T.level, paint: T.paint };
    // Between two trails of the tour, or in the count of the next one: it goes on with that trail
    if (T && (this.state === 'finish' || this.state === 'loading' || this.state === 'trouble' || (this.state === 'pause' && r?.state === 'ready'))) { tour.stage += this.state === 'finish' ? 1 : 0; store.set(NOTE, tour.stage ? JSON.stringify({ at, lost, id: T.maps[(tour.stage + T.shift) % T.maps.length], tour }) : ''); return; }
    // The other ways to play cannot be taken up again; what was collected is paid at the next start (_noted)
    const here = this.state === 'pause' && !this.demo, pay = here && this.ways.mode ? this.ways.note() : 0; if (!here || this.ways.mode || r.over || r.state === 'ready') { store.set(NOTE, pay > 0 ? JSON.stringify({ at, pay, on: this.def.id, goals: this.ways.goals.now, m: this.ways.mode?.far ?? r.metres }) : ''); return; }
    store.set(NOTE, JSON.stringify({ at, lost, got: r.got, id: this.def.id, goals: this.ways.goals.now, m: r.metres, x: r.state === 'crash' ? r.crashX : r.sim.x, trace: this._tr?.run === r && this._tr.T ? this._tr.T.t.map((t) => Math.round(t * 100)) : null, run: { time: r.time, cp: r.cp, crashes: r.crashes, maxSpeed: r.maxSpeed, splits: r.splits, hintI: r.hintI, airBest: Math.max(r.airBest || 0, r.sim.maxAir) }, sets: { taken: [...r.taken], broken: [...r.broken] }, gaps: [...r.gapsDone].map((f) => r.track.features.indexOf(f)), tricks: { score: t.score, flow: t.flow, count: t.count, used: t.used, stats: t.stats }, tour }));
  }
  _noted() {
    let N = null; try { N = JSON.parse(store.get(NOTE) || 'null'); } catch { /* damaged */ } if (!N || typeof N !== 'object') return null; this.noted = true;
    if (N.id && levelById(N.id)?.ready && Math.abs(Date.now() - N.at) < (!platform.native ? (N.lost ? 12e4 : 0) : N.tour ? 432e5 : 36e5) && !(+store.get(BUSY) >= 2)) return N;      // (twice in a row the phone has given up while it was loading: not a third time)
    // too long ago (a ride one hour, the tour twelve), or a way to play that ends when it is left: the gears are paid, once
    const n = Math.min(9999, Math.floor(Number(N.pay ?? (N.got || 0) + (N.tour?.sum?.gears || 0)))); if (n > 0) { this.save.earn(n); this.save.flush(); } store.set(NOTE, '');
    if (N.goals && typeof N.goals === 'object' && levelById(N.on || N.id)?.ready) { this.ways.goals.late(N.goals, N.on || N.id, N.m); this.save.flush(); } return null;      // (and what the ride had brought for the goals)
  }
  _reopen(N) { try { this._goOn(N); } catch (e) { console.warn('ride: ' + e.message); /* damaged */ this.tour = null; store.set(NOTE, ''); this.newRun(true); this.menu(); } }
  _goOn(N) {
    const T = this.tour = N.tour?.lives > 0 ? Object.assign(new Tour(N.id), N.tour) : null; if (T) { const n = T.maps.length; T.shift = ((T.maps.indexOf(N.id) - T.stage) % n + n) % n; /* (a new version may have more trails) */ }
    if (!N.run) { if (!this.tour) throw new Error('nothing in it'); this.newRun(); this.start(); this.pause(); return; } this.newRun(); const r = this.run; Object.assign(r, N.run); for (const k in N.sets) r[k] = new Set(N.sets[k]); r.gapsDone = new Set(N.gaps.map((i) => this.track.features[i])); Object.assign(r.tricks, N.tricks); if (N.goals && typeof N.goals === 'object') this.ways.goals.back(N.goals); r.crashX = N.x - 3; r.respawn(); { const Q = T ? null : this._trace(); if (Q) { if (Array.isArray(N.trace)) Q.t = N.trace.map((t) => t / 100); else this._tr.T = null; /* (nobody knows how it began: no best run is made of this) */ } } this._hold(r);
  }
  // The next trail does not come (no file, no memory) and the player would rather leave: what the tour has brought so far counts
  _giveUp() {
    const T = this.tour; let res = null; if (T && !T.done && T.stage) { T.done = true; this.finish(null); res = this.results; } this.tour = null;
    this.load(this.good || 'balat', { menu: true, then: res ? () => { this.menu(); this.tour = T; this.results = res; this.state = 'results'; this.ui.show('results', res); } : undefined });
  }

  // ---- flow --------------------------------------------------------------------------------------------------------------
  menu() {
    this.state = 'menu'; this.diary.at('menü'); clearTimeout(this._roomT); if (this.world) { if (!this.demo) this.newRun(true); this.run.go(); this._away(); this.rig.snap(); } this.ui.show('menu'); this.audio?.setMusic('menu');
    if (!this.flat) this._roomT = setTimeout(() => { if (this.state === 'menu' && !this.busy) this._atelier(); }, 1500);
  }
  // The rider of the menu is already rolling, clear of the posts of the start gate
  _away() { this.run.sim.reset(this.track.startX + 7, 5); }
  // Trails that can be ridden, for the trail of the day
  trails() { return LEVELS.filter((l) => l.ready && !l.endless).map((l) => l.id); }
  play(id = this.ways.fixed || this.save.d.level, again) {
    if (!again) this.away = false;                                     // (again: later than the tap, the phone may have been put away in between)
    if (this.state === 'results' && this._tried(() => this.play(id, true))) return;
    if (!this.ways.fixed && !levelById(id)?.endless) this.save.d.level = id; this.save.write(); this.tour = null; if (levelById(id)?.endless || this.ways.pick.id === 'tour') { this.tour = new Tour(levelById(id)?.endless ? this.def?.id : id); id = this.tour.map; } this._ride(id);
  }
  // A trail that waits for its stars cannot be ridden from the workshop or the goals either: then it is the next one that is open
  _may(id = this.ways.fixed || this.save.d.level) { const l = levelById(id); if (this.ways.fixed || !l || l.endless || this.ways.open(l)) return id; return (this.ui.nextFor?.('') || LEVELS.find((q) => q.ready && !q.endless && this.unlocked(q)))?.id || 'balat'; }
  // The trail the menu begins with. (In the first versions the endless ride stood among the trails)
  _start() { const l = levelById(this.save.d.level); if (!l?.ready || l.endless) this.save.d.level = 'balat'; }
  // What has been open once stays open, even when a later version asks for more stars
  _opened() { const O = this.save.d.open; for (const l of LEVELS) if (l.ready && !l.endless && !O.includes(l.id) && this.unlocked(l)) O.push(l.id); }
  async _ride(id) { if (this.def?.id === id && this.world) { if (this.ways.missing && !(await this.ways.fetch())) return; this.newRun(); this.start(); } else this.load(id); }
  // The way that was chosen could not be fetched (no network), so this is a race: say so when it begins
  _sorry() { const s = this.ways.sorry; this.ways.sorry = ''; if (s && !this.ways.mode) this.ui.toast(`${s} açılamadı<small>Şimdilik yarış</small>`, '', 2600); }
  // Free riding: back to before the last jump
  rewind() { if (this.state !== 'ride' || !this.ways.mode?.rewind) return; this.ways.mode.rewind(); this.sfx('whoosh', { pitch: 0.7 }); }
  start() { this._noRoom(); this.audio?.resume?.(); this.state = 'count'; this.diary.at(`${this.def.name}, ${this.ways.id}`); this.count = 2.4; this.ui.show('hud'); this.ui.countdown?.(3); this.rig.snap(); this.audio?.setMusic(this.def.music || this.world.biome.id); this.audio?.setAmbience?.(this.world.biome.id); if (this.away || document.hidden) { this.pause(); this._note(); } }
  // Leaving the endless ride before the lives are gone still pays score, gears and record
  _endTour() { if (!this.tour || (this.tour.done && this.state !== 'pause')) return false; this._unnote(); if (!this.tour.done) { this.tour.done = true; this.finish(this.run.result()); } this.audio?.resume?.(); this.state = 'results'; this.ui.show('results', this.results); return true; }
  restart(again) { if (!again) this.away = false; if (this._endTour()) return; if (this.save.trial && this.state !== 'results') { this.ways.settle(); this._keep(); } if (this._tried(() => this.restart(true))) return;      // (a test ride is one ride: whoever starts again does so on his own bike. The phone may have been put away while that one was coming)
    this.ways.settle(); if (this.tour) { const T = this.tour = new Tour(this.def.id); if (T.map !== this.def.id) { this.load(T.map); return; } } this._keep();
    if (!this.tour && (this.ways.missing || (this.ways.fixed && this.ways.fixed !== this.def.id))) { this.audio?.resume?.(); this.play(this.ways.fixed || this.def.id, true); return; }      // (midnight has passed: another trail or another rule today)
    this.newRun(); this.start(); this.count = 1.2; }      // (start() has shown the right screen: the ride, or the pause when somebody else has the sound)
  pause() { if (!RIDING.has(this.state)) return; this.before = this.state === 'count' ? 'count' : 'ride'; this.state = 'pause'; this.still = 0; this.stage.rear?.away(); this.ui.show('pause'); this.audio?.suspend?.(); }
  // … and a short three, two, one, so that the thumbs are back in place before the bike moves
  resume() { if (this.state !== 'pause') return; this.away = false; this._unnote(); this.input.clear(); this.ui.show('hud'); if (this.before === 'count') { this.state = 'count'; this.audio?.resume?.(); return; } this.state = 'back'; this.count = 1.2; this.ui.countdown(3); }
  // Free riding goes on from a gate of the trail. (When the pause came before the start he rides already now: no second count, in which the bike would run off by itself)
  from(x) { const M = this.ways.mode; if (this.state === 'pause' && M?.back) { M.back(x); this.before = 'ride'; } this.resume(); }
  // Whoever stops in the middle keeps the gears of the ride (at the finish they are paid by finish())
  _keep() { const r = this.run; if (!this.tour && !this.ways.mode && !this.demo && r?.got && r.state !== 'finish' && (this.state === 'pause' || this.state === 'ride')) this.part(r.got); }
  // The first metres of a trail pay only once until it has been ridden to its end: starting again and again is no way to get rich. (`half`: what was paid for rides that were left, by trail)
  part(n) { const H = (this.half ||= {}), id = this.def.id, more = n - (H[id] || 0); if (more > 0) { H[id] = n; this.save.earn(more); } return Math.max(0, more); }
  quit() { if (this._endTour()) return; this._unnote(); if (this.state === 'pause' && this.ways.settle(true)) { this.audio?.resume?.(); this.state = 'results'; this.ui.show('results', this.results); return; } this._keep(); if (this._tried(() => this.quit())) return; this.tour = null; this.audio?.resume?.(); this.newRun(true); this.menu(); }
  // From the pause of a test ride straight back to that bike in the shop
  shop() { if (this.state !== 'pause' || !this.save.trial) return; this._unnote(); const T = this.tour; if (T && !T.done) { T.done = true; this.finish(this.run.result()); this.ways.unsaid = this.results.goals; } this.ways.settle(); this._keep(); this.tour = null; this.audio?.resume?.(); this.garage(); }
  // ---- garage --------------------------------------------------------------------------------------------------------------
  // The rider is shown in the workshop (render/showroom.js); without its file he stands at the start of the map. The stand turns with the finger, the camera goes to the part that is being chosen
  garage() {
    if (!this.world) { this.load(this._may(), { menu: true, note: 'Garaj açılıyor', then: () => this.garage() }); return; }
    if (this.save.trial) { this.save.tryBike = this.save.trial; this.save.trial = null; this.ui.gtab = 'bike'; } this.newRun(true); this.demo = null; this.run.hand = true; this.run.sim.reset(this.track.startX + 9, 0); this.state = 'garage'; this.diary.at('garaj'); const G = this.ga = { a: -38, d: 5.3, v: 0, F: SHOT.rider, tab: '', T: null, zoom: 1, lift: 0, free: null }; this.fx.reset(); this.ui.show('garage'); this.rig.snap(); this._fit(true); this.audio?.prepare('hub0', 'hub1', 'hub2');
    const wait = this.room ? null : this.ui.waits?.('Garaj hazırlanıyor'); this._fade(1, 0.16).then(() => this._atelier()).then(() => this.room?.enter(() => (this.ga === G && this.state === 'garage' ? this.hero : null))).catch((e) => console.warn(e.message)).then(() => { wait?.remove(); return this._fade(0, 0.32); });
  }
  // Fetched in peace while the menu is up, and gone again before a ride begins
  _atelier() { if (this.room) return Promise.resolve(); if (this._roomWait) return this._roomWait; const k = (this._rk = (this._rk || 0) + 1); return (this._roomWait = bring('render/showroom.js').then(() => import('./render/showroom.js')).then((m) => m.Showroom.load(this.stage, () => k === this._rk)).then((r) => { if (k !== this._rk || !r) { r?.dispose(); return; } this.room = r; const h = this.hero, still = () => this.room === r && this.hero === h && this.state === 'menu' && !this.busy; if (h && still()) r.warm(h, still).catch((e) => console.warn(e.message)); }).catch((e) => console.warn('showroom: ' + e.message)).finally(() => { if (k === this._rk) this._roomWait = null; })); }
  _noRoom() { clearTimeout(this._roomT); this._rk = (this._rk || 0) + 1; this._roomWait = null; const r = this.room; if (!r) return; this.room = null; if (r.on) r.leave(this.world); r.dispose(); }
  _fade(to, s) { this._fd?.ok(); return new Promise((ok) => { this._fd = { a: this.stage.fx.fade, to, s, t: 0, ok }; }); }
  _fading(dt) { const f = this._fd; if (!f) return; f.t += dt; const k = Math.min(1, f.t / f.s); this.stage.fx.fade = lerp(f.a, f.to, k); if (k === 1) { this._fd = null; f.ok(); } }
  // Where the rider is chosen he shows his face: helmet and goggles are off, every other tab brings them back
  _head(tab) { const bare = tab === 'rider'; if (!!this.save.bare === bare) return; this.save.bare = bare; this._wait = Promise.resolve(this._wait).then(() => this.dress()); }
  garageFocus(tab) { const G = this.ga; G.free = null; if (G.tab === tab) return; G.tab = tab; this._head(tab); this._bare(); this._shot(SHOT[tab === 'rider' ? 'face' : tab] || SHOT.rider); G.spin = tab === 'bike' ? 1 : 0; }
  // Views of the bike: all of it, fork, shock and links, rear wheel
  garageView(id) { this._shot(VIEW[id] || SHOT.bike); this.ga.view = id; if (id !== 'bike') this.ga.spin = 0; else this.ga.spin = 1; }
  _shot(F) { const G = this.ga; G.F = F; G.zoom = 1; G.lift = 0; G.view = 'bike'; if (!G.hold) { G.turn = F.a ?? -38; G.v = 0; } }
  // Turns the rear wheel by hand, so that the free hub can be heard and seen
  spinHub() { const G = this.ga; G.roll = 15; G.turned ||= 0; this.sfx('hub' + hubOf(this.save)); }
  _roll(dt) { const G = this.ga; if (G.roll) { G.turned = (G.turned + G.roll * dt) % 6.2832; G.roll = Math.max(0, G.roll - (2 + G.roll * 1.1) * dt); } if (G.turned) this.hero.bike.nodes.RearWheel.rotation.z -= G.turned; }
  // The bike is shown alone: the rider's leg would stand in front of shock and frame
  _bare() { if (this.hero) this.hero.rig.root.visible = !(this.state === 'garage' && (this.ga.tab === 'bike' || this.ga.tab === 'hub')); this.room?.fresh(); }
  changeRider() { return (this._wait = this._change().catch((e) => console.warn(e.message))); }
  async _change() { this.busy++; try { await this._swap(); } finally { this.busy--; this._sweep(); } }
  // What is chosen while the new bike or rider is still loading (a colour, a helmet) was put on the old one: the new one has to wear it too before it comes on the stand
  async _swap() {
    const n = (this._ch = (this._ch || 0) + 1), level = this.level, w = this.world, st = this.state, me = this.hero, here = () => n === this._ch && this.state === st && this.world === w && !!this.hero, { dress, dressed, paintBike } = await import('./render/gear.js'), rider = this.save.d.look.rider;
    const ready = async (h) => { await this.stage.compile(h.group, w.scene); if (this.room?.on) await this.room.feed(h); }, put = async (h, f) => { let s; for (let i = 0; i < 7 && (!i || (n === this._ch && this.world === w && s !== this._sig())); i++) { s = this._sig(); await f(h, this.save); await ready(h); } return level === this.level ? s : null; };
    // only the bike is another one: rider and clothes stay as they are
    if (me?.kind === `${rider}|${level === 'low'}`) { const h = await me.other(bikeOf(this.save)), s = await put(h, paintBike); if (!here() || this.hero !== me) { h.drop(); return; } me.mount(h); me.clean(true); me.update(this.run, 0.016); this._bare(); if (dressed(me, this.save)) me.sig = s; else await this.dress(); return; }
    const h = await Hero.create(w, { bike: bikeOf(this.save), rider }); h.setVisible(false); h.sig = await put(h, dress); if (!here()) { h.dispose(this.hero); return; }
    const old = this.hero; this.hero = h; old.group.removeFromParent(); h.setVisible(true); h.clean(true); h.update(this.run, 0.016); if (this.room?.on) this.room.take(h); this._bare(); old.dispose(h);
  }
  async leaveGarage(play = false) { if (this._leaving) return; this._leaving = true; if (play) this.away = false; try { await this._wait; if (this.state !== 'garage') return; const bare = this.save.bare; this.save.bare = false; if (this.save.tryBike) { this.save.tryBike = this.save.tryOn = null; await this.changeRider(); } else if (this.save.tryOn || bare) { this.save.tryOn = null; await this.dress(); } if (this.room?.on) await this._fade(1, 0.14); await this._worn(); if (this.state !== 'garage') { this._fade(0, 0.3); return; } if (this.room?.on) this.room.leave(this.world); this.state = 'menu'; this._bare(); /* (a phone that got too slow in the workshop: the lower level now, while the screen is dark) */ if (this.late) await this._turn(this.late).catch((e) => console.warn(e.message)); else this._fit(true); if (play) this.play(this._may(), true); else this.quit(); this._fade(0, 0.3); } finally { this._leaving = false; } }
  // Angle of the stand: to the side that belongs to the chosen part, then slowly from side to side; a push with the finger runs out
  _spin(dt) {
    const G = this.ga; if (G.hold) { G.turn = null; G.spin = 0; G.rest = 0; } else { if (G.turn != null) { const e = ((G.turn - G.a) % 360 + 540) % 360 - 180; G.a += e * (1 - Math.exp(-4 * dt)); if (Math.abs(e) < 0.5) G.turn = null; } else if (G.spin) { G.spin += dt; G.a -= (this.room?.on ? 11 * Math.min(1, (G.spin - 1) * 0.5) : 9 * Math.cos((G.spin - 1) * 0.4)) * dt; } else if (G.tab === 'bike' && G.view === 'bike' && (G.rest = (G.rest || 0) + dt) > 4) G.spin = 1; G.a += G.v * dt; G.v *= Math.exp(-3 * dt); }
  }
  // What the interface leaves free of the screen: left, top, right, bottom as shares
  _free() {
    const G = this.ga; if (G.free) return G.free; const q = (c) => this.ui.scr?.querySelector(c)?.getBoundingClientRect(), b = q('.gbox'), t = q('.gtop'), v = q('.gview'), W = innerWidth, H = innerHeight; if (!b?.height) return [0, 0.06, 1, 0.62];
    return (G.free = b.top > H * 0.2 ? [0, (t?.bottom || 0) / H, 1, (v?.height ? v.top : b.top) / H, Math.min(1, (b.top + 34) / H)] : [0, Math.min(0.12, (t?.bottom || 0) / H), b.left / W, (v?.height ? v.top : H) / H]);
  }
  _garageCam(dt) {
    const G = this.ga, F = G.F, c = this.stage.camera, P = this.hero.pos, up = innerHeight > innerWidth, B = this.hero.rig.bones, q = G.q || (G.q = P.clone()), w = G.w || (G.w = P.clone()), k = G.T ? 1 - Math.exp(-6 * dt) : 1, T = G.T || (G.T = P.clone());
    this._spin(dt); G.d = damp(G.d, F.d, 5, dt);
    // the point in the middle of the picture: a bone, the middle of two, or a place on the bike; it follows slowly, because the standing rider sways
    if (F.at) { q.setFromMatrixPosition(B[F.at[0]].matrixWorld); if (F.at[1]) q.lerp(w.setFromMatrixPosition(B[F.at[1]].matrixWorld), 0.5); q.y += F.y || 0; } else if (F.node) q.setFromMatrixPosition(this.hero.bike.nodes[F.node].matrixWorld); else q.set(P.x + (F.x || 0), P.y - 0.62 + F.y, P.z); T.lerp(q, k);
    const fov = up ? 42 : 34, a = G.a * Math.PI / 180, room = (F.long * Math.abs(Math.sin(a)) + 0.5 * Math.abs(Math.cos(a))) / (2 * Math.tan(fov * Math.PI / 360) * c.aspect * (up ? 1 : 0.5)) || 0, d = Math.max(G.d * (up ? 1.12 : 1), room), half = d * Math.tan(fov * Math.PI / 360); c.fov = fov; c.updateProjectionMatrix(); const { x, y, z } = T, sx = Math.cos(a), sz = -Math.sin(a);     // angle 0 = from the front
    this._roll(dt);
    const side = up ? 0 : -half * c.aspect * Math.min(420 / innerWidth, 0.46), ty = y - (up ? half * 0.36 : 0), py = ty + 0.144 * d + (F.lift ?? 0.1); c.position.set(x + sx * d, Math.max(py, this.track.top(x + sx * d) + 0.14), z + sz * d); c.up.set(0, 1, 0); c.lookAt(x, ty, z); if (side) c.translateX(-side); c.updateMatrixWorld();
  }
  // One ride on a bike of the shop: it stands there already, so off it goes. Afterwards the player's own comes back, behind the loading screen
  testRide(id) { const S = this.save; if (this.state !== 'garage' || this._leaving || !this.market.try(id)) return false; S.tryBike = null; this.leaveGarage(true); return true; }
  _tried(then) { if (!this.save.trial) return false; this.save.trial = null; const w = this.world; this.audio?.resume?.(); this.state = 'loading'; this.ui.loading(this.def.id, 0.4); this.changeRider().then(() => { if (this.world === w && this.state === 'loading') { this.state = 'menu'; then(); } }); return true; }
  next() { const n = nextOf(this.def.id); if (n && this.unlocked(n)) { this.save.trial = null; this.play(n.id); } else this.quit(); }
  unlocked(l) { return this.save.stars() >= (l.need || 0) || !!this.save.best(l.id) || this.save.d.open.includes(l.id); }
  // Everything back to the first day: progress, rider and settings
  async wipe() {
    const V = this.save; V.trial = V.tryBike = V.tryOn = null; V.reset(); this.half = this.ways.unsaid = null; this.ways.goals.begin(); this.ways.goals._fill(); this._opened(); this.market.restore().catch(() => {});      // (a bike that was paid with money comes back)
    this.save.flush(); this.diary.clear(); this.tour = null; this.results = null; for (const [k, v] of Object.entries(this.save.d.set)) this.set(k, v); await this.load('balat', { menu: true });
  }
  set(k, v) { const S = this.save.d.set; S[k] = v; this.save.write(); if (k === 'music' || k === 'sfx') { this.audio?.setVolumes({ master: 1, sfx: S.sfx, music: S.music }); platform.music(S.music > 0); } if (k === 'quality') { this.hot = ''; this._level(this._begin()).catch((e) => console.warn(e.message)); } if (k === 'help' && this.run && !this.demo) this.run.wish = HELP[v] ?? EASY; if (k === 'view') this._view(); if (k === 'dist') this.rig.far = v; if (k === 'shake') this.rig.reduce = !v; this.ui.refresh?.(); }
  // The endless ride goes on with the next trail
  _onward() { const T = this.tour; T.next(); this.load(T.map); }
  // Behind the finish line paper rains on whoever has made it: thrown up on both sides, so far ahead that the rider comes through it
  _party(dt) {
    const S = this.run.sim, x = S.x + 2.5 + S.speed * 0.45; if (this.run.state !== 'finish' || this.finishT > 1.6 || this.results?.r?.win === false || (this._paper = (this._paper || 0) - dt) > 0) return; this._paper = this.stage.q.grass < 0.6 ? 0.12 : 0.07;
    const y = this.track.top(x) + 0.4; this.fx.confetti(x, y, -2.4, 6, 0.05, 1.8, 1.9); this.fx.confetti(x + 1.4, y, 2.0, 6, 0.05, -1.8, 1.9); this.fx.paper(x - 1.5, y + 2.6, 9); this.fx.shower(S.x + 0.6, S.y + 0.8, this.run.z, 7, S.ch.vx, S.ch.vy);
  }
  // The best run on this trail rides along: a pale dot on the line of the trail, and by how much one is ahead or behind at the checkpoints (game/trace.js). Only in a plain race
  _trace() {
    const run = this.run, T = this._tr; if (T?.run === run) { if (T.T) T.T.add(run.state === 'finish' ? this.track.finishX : run.sim.x, run.time); return T.T; }
    this._tr = { run, T: this.demo || this.tour || this.ways.mode ? null : new Trace(this.track, this.save.d.trace[this.def.id]) }; return this._tr.T;
  }
  // A tap or a key behind the finish line, or while the dayı scolds: the last screen at once. Not in the first moment: the thumb may still be busy with the last jump
  hurry() { const C = this.ways.mode?.C; if (this.state === 'finish' && this.finishT > 0.8) this.finishT = 9; else if (this.state === 'ride' && this.run?.halt && C?.t > 0.5) C.skip = true; }      // (not at once: whoever was just about to jump did not mean it; `_skipped` carries it out)
  _skipped() { const C = this.ways.mode?.C; if (C?.skip && C.t > 1.4 && C.t < 9) C.t = 9; }
  finish(r) {
    this.results = null; if (this.half) delete this.half[this.def.id]; if (this.ways.mode) return this.ways.finish(r);
    let goals = this.ways.news(r ? this.ways.goals.finish(r, this.ways.id, this.def.id) : undefined); this.ways.paid = true; if (this.tour) { const T = this.tour; goals = both({ done: T.goals || [], level: T.level, paint: T.paint }, goals); T.goals = goals.done; T.level = goals.level; T.paint = goals.paint; if (r) T.add(r); if (!T.done) { T.settle(r); if (!T.done) return; } r = T.result(); } const def = this.tour ? LEVELS.find((l) => l.endless) : this.def;
    const was = this.save.best(def.id)?.time || 0, trace = this._trace()?.pack();      // (the time to beat, before it is overwritten)
    const stars = starsFor(def, r), had = new Set(LEVELS.filter((l) => l.ready && this.unlocked(l)).map((l) => l.id)), news = this.save.record(def.id, r, stars), earn = r.gears + (news.stars.filter(Boolean).length * 25) + (news.first ? 20 : 0); this.save.earn(earn); this.results = { def, r, stars, news, earn, goals, unlocked: LEVELS.filter((l) => l.ready && !l.endless && this.unlocked(l) && !had.has(l.id)) };
    this._opened(); this.results.was = was; if (news.time) { if (trace) this.save.d.trace[def.id] = trace; else delete this.save.d.trace[def.id]; this.save.write(); }      // (only the best run rides along: checkpoints and last screen speak of the same ride)
  }

  // ---- main loop ---------------------------------------------------------------------------------------------------------
  frame = (now) => {
    requestAnimationFrame(this.frame); platform.keepAwake(RIDING.has(this.state)); if (!this.stage.pace.beat(now)) return; this._see(); const raw = Math.min(0.1, (now - this.last) / 1000); this.last = now; if (!this.world || this.state === 'loading' || this.state === 'boot' || this.state === 'trouble' || this.stopped || this.gone) { this.diary.wait(now); return; } this.time += raw;
    if (this.late && !RIDING.has(this.state) && this.state !== 'finish' && this.state !== 'garage') this._level(this.late).catch((e) => console.warn(e.message));
    const riding = (RIDING.has(this.state) || this.state === 'finish') && !this.demo, t0 = performance.now(); try { this.tick(Math.min(raw, 1 / 20), raw); } catch (e) { this.diary.wrong(e); if (!this.failed) { this.failed = true; console.error(e); } } if (riding) this.stage.pace.busy(performance.now() - t0);
    this.diary.picture(riding, now, now + performance.now() - t0, this.stage.renderer.info, this);
  };
  // A canvas nobody can see is not handed to the screen either
  _see() { const v = this.flat && (this.state === 'menu' || this.state === 'loading' || this.state === 'boot' || this.state === 'trouble') ? 'hidden' : ''; if (v !== this._seen) { this._seen = v; this.canvas.style.visibility = v; } }
  _hush(dt) { this.audio?.update?.(dt, HUSH); this.audio?.setIntensity?.(0); }
  tick(dt, raw = dt) {
    if (this.state === 'menu' && this.flat) { this._fading(raw); if ((this._mute = (this._mute || 0) + 1) % 6 === 0) this._hush(dt * 6); return; }
    const run = this.run, st = this.state; this._fading(raw); if (st === 'garage' && this.room?.on) { this._shown(dt, raw); return; } const left = st === 'results' && !run.over && !this.demo; if (left) this._rest(dt, run); if (st === 'pause' || left) { if (this.still-- > 0 && !this.stage.stale) return; this.still = 20; this.stage.render(this.world.scene, 0, this.world.sun); return; }      // nothing moves: a few pictures per second are enough, the phone cools down
    if (st === 'back') { const c = Math.ceil(this.count / 0.4); this.count -= dt; const n = Math.ceil(this.count / 0.4); if (n !== c) { this.ui.countdown(Math.max(0, n)); this.sfx(n > 0 ? 'count' : 'go'); } if (this.count <= 0) { this.state = 'ride'; this.audio?.resume?.(); } this.stage.render(this.world.scene, 0, this.world.sun); return; }
    if (this.ways.sorry && st === 'ride' && run.time > 1) this._sorry();      // (after the large word of the start)
    if (st === 'count') { const c = Math.ceil(this.count / 0.8); this.count -= dt; const n = Math.ceil(this.count / 0.8); if (n !== c && n > 0) { this.ui.countdown?.(n); this.sfx('count'); } if (this.count <= 0) { this.state = 'ride'; run.go(); this.ui.countdown?.(0); this.sfx('go'); this.rig.kick(0.9); } }
    // slow motion on very big airs and on the last trick before a landing, never for long
    const S = run.sim, big = st === 'ride' && !S.grounded && S.landPred && S.airTime > 0.45 && (S.airTime + S.landPred.t > 2.3 ? run.tricks.air.any || this._great(S) : S.airTime + S.landPred.t > 1.1 && this._great(S)); this.slow = damp(this.slow, big && S.landPred.t > 0.35 ? 1 : 0, 5, dt);
    if (this._of !== run) { this._of = run; this.hang = this._bi = 0; this._bt = this._ct = -9; } if (st === 'count') this.world.close ||= closeBy(this.world, this.track);      // (nothing is left over from the ride before)
    // and the top of every long flight (and the moment under the finish arch) is held a little: time runs slower while the bike neither climbs nor falls, and is back long before the wheels touch
    const top = st === 'finish' && run.state === 'finish' && this.finishT < 0.8 && !this.demo ? 1 : st === 'ride' && !S.grounded && S.landPred && S.airTime > 0.25 && S.landPred.t > 0.5 && S.airTime + S.landPred.t > 1.4 ? 1 - clamp(Math.abs(S.ch.vy) / 5, 0, 1) : 0; this.hang = damp(this.hang || 0, top, top > this.hang ? 9 : 6, dt);
    let k = Math.max(0.7, 1 - 0.2 * this.slow - 0.28 * this.hang); if (this.teach) k = Math.min(k, this._teach(dt)); const g = dt * k; this.stage.fx.slowmo = this.slow;
    run.update(g, this.demo ? this.demo.think() : this.ways.stop || this.ways.seen(this.input.poll(), dt)); this.ways.update(g); this._events(run); this.hero.update(run, g); if (run.state === 'ride' || run.state === 'finish') this.fx.ride(S, this.hero, g); this.pick.hide = st === 'garage'; this.pick.face = this.rig.view === 'behind' ? -1.0 : 0; this.pick.update(g, run.taken, this.stage.camera.position.x);
    { const R = this.world.rain; if (R) { R.pace = k; R.hide = st === 'garage'; this.audio?.setRain?.(R.now, R.air); } }
    this._camera(dt); this.ways.draw(g, this.stage.camera); this.fx.fast = this._wind(); this.fx.update(g, this.stage.camera); this.folk?.update(g, run, this.stage.camera); this._look(dt, run); { const h = run.hunter, on = h && !this.demo && (h.mode === 'run' || h.mode === 'throw' || h.mode === 'ride') && !run.halt ? clamp(1.25 - (S.x - h.x) / 14, 0.35, 1) : 0; if (on !== this._chOn && (this.track.hunts?.length || this.ways.mode)) this.audio?.setChase?.(this._chOn = on); } this.world.update(g, this.stage.camera, this._heroInfo()); const F = this.stage.fx, sp = S.speed, cz = run.tricks.crazy > 0 ? 1 : 0; F.speed = damp(F.speed, clamp((sp - 17) / 14, 0, 1) * 0.42 + cz * 0.16, 3, dt); F.flash = Math.max(0, F.flash - dt * 2.4);
    this.stage.render(this.world.scene, raw, this.world.sun); this.audio?.update?.(dt, { speed: sp, grounded: S.grounded, wheelsDown: S.wheelsDown, surface: S.surface, pedaling: this.hero._go, braking: S.input.brake, skid: S.skid, compression: Math.max(S.jr.s, S.jf.s) / 0.2, airTime: S.airTime, paused: false, slowmo: this.slow, avalanche: run.threat || 0, ...this.fx.under(S), rain: this.world.rain?.now || 0, turn: S.grounded ? Math.abs(this.hero.roll || 0) / 0.42 : 0, hub: hubOf(this.save) }); this.audio?.setIntensity?.(clamp(run.tricks.flow + cz, 0, 1));
    const G = st === 'ride' || st === 'finish' ? this._trace() : null; this.hud.ghost = G?.best ? clamp((G.where(run.time) - this.track.startX) / (this.track.finishX - this.track.startX), 0, 1) : null;
    if (st === 'ride' || st === 'count' || st === 'finish') { this.ui.hud(this._hud()); this._bubble(); }
    if (this.tour?.done && st === 'ride' && run.crashT > 1.2) { this.state = 'finish'; this.finishT = 1.4; }
    this._skipped();
    if (st === 'ride' && this.ways.over) { this.ways.finish(run.result()); this.state = 'finish'; this.finishT = run.halt ? 2.7 : 1.8; }
    if (st === 'finish' && !this.demo) this._party(dt);
    if (st === 'ride' && run.state === 'finish') { this.state = 'finish'; this.finishT = 0; } if (this.state === 'finish') { this.finishT += dt; if (this.finishT > 2.6 && this.tour && !this.tour.done) { this._onward(); return; } if (this.finishT > 2.6) { this.state = 'results'; this.ui.show('results', this.results); this.sfx('medal'); } }
    if (this.demo && (run.state === 'finish')) this.newRun(true), this.run.go(), this._away(), this.rig.snap();
  }
  // The ride was ended in the pause and the last screen is open: the bike stays where it was. Nothing more is ridden, collected, paid or said; tyres, chase and mirror fall silent
  _rest(dt, run) {
    this._look(dt, run); if (this._chOn) this.audio?.setChase?.(this._chOn = 0); this.audio?.update?.(dt, { speed: 0, grounded: true, wheelsDown: 2, surface: run.sim.surface, pedaling: false, braking: 0, skid: 0, compression: 0, airTime: 0, paused: false, slowmo: 0, avalanche: 0 }); this.audio?.setIntensity?.(0);
  }
  // How much of the wind is seen. It costs one drawing call: on phones, where the picture already has as many as they like, there is none
  _wind() {
    const R = this.rig, n = this.stage.drawInfo?.calls || 0; this._full = this.stage.q.post === false && n > (this._full ? 113 : 118); if (this._full || R.view !== 'behind' || this.demo) return 0;
    return clamp((R.rush - 0.35) * 1.8 + 0.35 * R.mad + 0.3 * R.pulse, 0, 1) * (R.reduce ? 0.35 : 0.85);
  }
  // The workshop: nothing of the map moves or is drawn
  // Every trail has one great jump, the one that pays most (the last of them): time slows down there for everybody, with a trick or without
  _great(S) { const T = this.track; if (T.great === undefined) { T.great = null; for (const f of T.features) if (f.title && f.lipX !== undefined && (f.points || 500) >= (T.great?.points || 500)) T.great = f; } const x = S.airStart?.x; return !!T.great && x > T.great.lipX - 3 && x < T.great.lipX + 2.5; }
  _shown(dt, raw) { const run = this.run, S = run.sim; run.update(dt, this.input.poll()); run.drain(); this.hero.face?.look(this.stage.camera.position); this.hero.update(run, dt); this._spin(dt); this._roll(dt); this.room.update(dt, this.ga, this._free()); this.room.render(raw); this.audio?.update?.(dt, { speed: 0, grounded: S.grounded, wheelsDown: S.wheelsDown, surface: S.surface, pedaling: false, braking: false, skid: 0, compression: 0, airTime: 0, paused: false, slowmo: 0, avalanche: 0 }); this.audio?.setIntensity?.(0); }
  // First-time tips: the world goes a little slower until the right button is pressed (never so slow that it looks like a hang)
  _teach(dt) {
    const t = this.teach, R = this.run; t.t += dt; if (t.air ? (t.id === 'trick' ? R.airAction || R.tricks.cur : R.sim.flip || R.sim.input.lean) : t.key.some((k) => this.input.is(k))) { t.done = (t.done || 0) + dt; } if (t.done > 0.05 || t.t > 2.6 || this.run.state !== 'ride') { if (t.done) { if (t.id.startsWith('flip')) this.flipTip = t.id; else this._learned(t.id); } this.teach = null; this.ui.clearHint(); return 1; }
    return Math.max(0.62, 1 - t.t * 1.2);
  }
  _learned(id) { this.save.d.taught[id] = (this.save.d.taught[id] || 0) + 1; this.save.write(); }
  _hint(id) { const H = hintOf(id, this.run.free); if (!H || this.demo || (id === 'steer' && !this.run.hand) || (this.save.d.taught[id] || 0) >= 2 || this.save.d.set.help === 'expert') return; if (this.ui.hint(id) === false) return; const key = [].concat(H.key || []); if (H.air || (H.key && !key.some((k) => this.input.is(k)))) this.teach = { id, key, air: H.air, t: 0 }; else if (H.key) this.save.d.taught[id] = (this.save.d.taught[id] || 0) + 1; }
  _heroInfo() { const S = this.run.sim, i = this._hi || (this._hi = {}); i.x = this.hero.pos.x || S.x; i.y = this.hero.pos.y || S.y; i.z = this.hero.pos.z; i.speed = S.speed; i.hold = 6 * (this._ci?.intro || 0) ** 2; i.run = this.run; i.bike = this.hero.bike; i.bones = this.hero.rig?.bones; i.tones = this.hero.tones; return i; }
  _camera(dt) {
    if (this.state === 'garage') { this._garageCam(dt || 0.016); return; }
    const run = this.run, S = run.sim, c = this._ci || (this._ci = {}), crash = run.state === 'crash', R = crash && run.ragdoll.active ? run.ragdoll.p[0] : null; c.x = R ? R.x : S.x; c.y = R ? R.y : S.y; c.z = R ? R.z : this.hero.look.z; c.vz = run.vz; c.chase = !!run.hunter && run.hunter.mode !== 'sit' && run.hunter.mode !== 'stop' && !(run.hunter.gap > 9); c.roof = this.ways.roof; c.floor = this._fl || (this._fl = (x) => this.track.top(x)); c.vx = crash ? 2 : S.ch.vx; c.vy = crash ? 0 : S.ch.vy; c.speed = crash ? 4 : S.speed; c.air = S.airTime; c.height = crash ? 0 : Math.max(0, S.y - 0.55 - this.track.topBelow(S.x, S.y)); c.grounded = S.grounded && !crash; c.slowmo = this.slow > 0.5; c.crash = crash; c.finish = run.state === 'finish'; c.caught = run.halt; c.menu = this.state === 'menu'; c.rough = S.surface === 'rock' ? 2.4 : 1; c.charge = crash || this.demo ? 0 : S.charge; c.crazy = run.tricks.crazy > 0 && !this.demo; 
    // counting down the camera comes a third of the way and waits there: rider, gate and trail in one picture. The rest it dives together with him, through the gate (at rest behind him the banner would hang in front of points and clock)
    c.intro = this.state === 'count' ? 0.68 + 0.32 * clamp((this.count - 0.2) / 2.2, 0, 1) : this.state === 'ride' && run.time < 1.1 && !run.crashes ? 0.68 * (1 - run.time / 1.1) : 0; this.rig.update(dt || 0.016, c, this.world);
  }
  _hud() { const r = this.run, S = r.sim, T = r.tricks, h = this.hud; h.speed = S.speed * 3.6 * (r.state === 'crash' ? Math.exp(-2.6 * r.crashT) : 1); h.time = r.time; h.score = this.tour && !this.demo ? this.tour.score + (this.tour.done || this.state === 'finish' || r.state === 'finish' ? 0 : Math.round(T.score * this.tour.bonus)) : T.score; h.lives = this.tour && !this.demo ? this.tour.lives : -1; h.mult = T.mult; h.flow = T.flow; h.crazy = T.crazy; h.progress = r.progress; h.live = r.state === 'ride' && !S.grounded ? T.live : ''; h.livePts = T.livePts || 0; h.gears = r.got; h.gearsTotal = this.track.total; h.air = S.airTime; h.manual = Math.max(S.manual, S.noseManual); h.charge = S.charge; h.state = r.state;
    this.ways.hud(h); h.vy = S.grounded || r.state !== 'ride' ? 0 : S.ch.vy; this._crown(h); return h; }
  // Where helmet and trunk are on the screen, in points: upper edge, left and right. What is written never stands on them (UI._hit)
  _crown(h) {
    const c = this.stage.camera, G = this.hero.rig, P = c.projectionMatrix, v = this._pv || (this._pv = this.hero.pos.clone()); let top = 9, base = -9, l = 9, r = -9;
    for (let i = 0; i < CROWN.length; i += 2) { const o = G?.anchor?.[CROWN[i]] || G?.bones?.[CROWN[i]], q = CROWN[i + 1]; if (o) v.setFromMatrixPosition(o.matrixWorld); else if (i) continue; else { v.copy(this.hero.pos); v.y += 0.8; }
      v.applyMatrix4(c.matrixWorldInverse); if (v.z > -0.6) continue; const w = q * P.elements[0] / -v.z, u = q * P.elements[5] / -v.z; v.applyMatrix4(P); top = Math.min(top, -v.y - u); base = Math.max(base, -v.y + u); l = Math.min(l, v.x - w); r = Math.max(r, v.x + w); }
    h.top = top > 8 ? view.h : (1 + top) / 2 * view.h; h.base = (1 + base) / 2 * view.h; h.left = (1 + l) / 2 * view.w; h.right = (1 + r) / 2 * view.w;
  }

  // The neighbours: what is heard (from the side where they are in the picture), read and felt
  _folkSays(e, sfx, ui, buzz) {
    const F = { dayi: { start: 'dayiHey', near: 'dayiHey', shout: 'dayiGrumble', throw: 'terlikThrow', caught: 'dayiHey', take: 'dayiGrumble', slip: 'dayiYell', escape: 'dayiYell' }, teyze: { shout: 'teyzeShout', throw: 'terlikThrow' }, kopek: { start: 'bark', shout: 'bark', near: 'bark', caught: 'bark', slip: 'pant', escape: 'pant' } }[e.kind]?.[e.what] || { hit: 'terlikHit', miss: 'terlikMiss' }[e.what];
    const M = this.stage.camera.matrixWorld.elements, x = e.x - M[12], y = e.y - M[13], z = e.z - M[14], pan = 0.8 * (x * M[0] + y * M[1] + z * M[2]) / Math.max(3, Math.hypot(x, y, z)); if (F) sfx(F, { pan }); if (e.moped) sfx('moped', { pan, gain: e.what === 'near' ? 1 : 0.6 });
    if (!e.moped && (e.what === 'near' || e.what === 'slip')) { this._grab(e, sfx, ui, buzz); return; } if (e.what === 'caught') ui.urge?.(false);
    if (!['hit', 'escape', 'caught'].includes(e.what)) ui.shout(e.kind, e.what); /* (these three are said in the call itself) */ this.sayer = e.kind === 'teyze' ? { x: e.x, y: e.y, z: e.z } : null; if (e.what === 'hit') { this.rig.addShake(0.45); this.stage.fx.flash = 0.08; buzz('crash'); ui.toast(`Terlik yedin!${ui.quote(e.kind, 'hit')}`, 'sketchy', 1300); } else if (e.what === 'caught') { buzz('crash'); ui.toast(e.kind === 'dayi' ? `Yakalandın!<small>${e.lost ? `Çay parası: ${e.lost} dişli` : 'Hızlan!'}</small>` : `Paçanı kaptı!<small>${e.lost ? `${e.lost} dişli düştü` : 'Hızlan!'}</small>`, 'crash', 1500); this.rig.addShake(0.5); } else if (e.what === 'escape') ui.toast(e.kind === 'dayi' ? `Dayıdan kaçtın!${ui.quote('dayi', 'escape')}` : 'Köpekten kaçtın!', 'perfect', e.kind === 'dayi' ? 1900 : 1500);
  }
  // His hand is at the saddle: about a second to get away, by pushing on, a jump or a swerve. on: it begins; otherwise it is over
  _grab(e, sfx, ui, buzz) {
    const T = this.save.d.taught; if (e.what === 'near') { T.near = (T.near || 0) + 1; ui.toast(`Kaç!${T.near < 6 ? '<small>Hızlan ya da zıpla</small>' : ''}`, 'sketchy', 1150); ui.urge?.(true); buzz('land', 1); return; }
    ui.urge?.(false); ui.toast('Son anda!', 'perfect', 1000); sfx('whoosh', { gain: 0.9, pitch: 1.2 }); buzz('land', 0.7); this.rig.kick(0.7);
  }
  _bubble() {
    const w = this.run.hunter || this.sayer; if (!this.ui.say || !w) return; const stood = !!this.run.halt && w === this.run.hunter, q = (this._bp || (this._bp = this.hero.pos.clone())).set(w.x, w.y + (stood ? 1.86 : 2.05), w.z), c = this.stage.camera; q.project(c); const [W, H] = this.stage.css, half = this.ui.sayW / 2 + 8; const near = q.z > 1; if (stood) { this.ui.place(clamp(near ? 0 : (q.x + 1) / 2 * W, half, W - half), clamp(near ? H : (1 - q.y) / 2 * H, H * (W < H ? 0.17 : 0.26), H * 0.6)); return; }      // he scolds and we look him in the face: above the cap
    const U = this.ui, A = U.at; let x = near ? 0 : (q.x + 1) / 2 * W; if (W < H && A) { U.sayAt ||= x < W / 2 ? -1 : 1; x = U.sayAt < 0 ? Math.min(x, A.left - half) : Math.max(x, A.right + half); }      // upright: beside him, on one side for as long as it lasts
    this.ui.place(clamp(x, half, W - half), clamp(near ? H : (1 - q.y) / 2 * H, W < H ? Math.max(H * 0.38, Math.min(336, H * 0.53)) : H * (this.run.hunter ? 0.6 : 0.38), H * (W < H ? 0.53 : 0.6)));   // above the helmet, never over the rider
  }
  _events(run) {
    const fx = this.fx, S = run.sim, z = this.hero.look.z, demo = !!this.demo, sfx = (n, o) => { if (!demo) this.sfx(n, o); }, ui = demo ? NOUI : this.ui, buzz = (kind, p) => { if (!demo && this.save.d.set.vibrate && this.mobile) platform.haptic(kind, p); };
    let hop = false, down = false; for (const e of run.drain()) { this.world.emit(e.type, e); if (!demo) { this.ways.on(e); this.diary.note(e.type, this.last); } switch (e.type) {
      case 'preload': sfx('preload'); break; case 'hop': sfx('jump', { gain: 0.5 + 0.5 * e.power }); hop = true; this.rig.kick(0.25 + 0.55 * e.power); break;
      case 'air': fx.burst(e.x - 0.3, this.track.topBelow(e.x, e.y + 0.5), z, S.surface, 0.45, S.ch.vx); break;
      case 'trickStart': sfx(TURNS[e.id] ? 'trickSpin' : 'trickBody', { pitch: TURNS[e.id] || 1 }); break; case 'trickDone': sfx('grab'); sfx('trick', { pitch: 1 + 0.08 * Math.min(6, e.n) }); break;
      case 'land': { const p = clamp(e.vn / 7, 0.25, 1.8); fx.burst(e.x, this.track.topBelow(e.x, S.y), z, e.surface, p, S.ch.vx); if (e.surface === 'metal') fx.sparks(e.x, this.track.topBelow(e.x, S.y) + 0.05, z, 14, S.ch.vx); this.rig.addShake(0.1 + 0.0036 * e.vn * e.vn + (e.grade === 'sketchy' ? 0.25 : 0)); down = true; this.rig.press(e.vn); if (e.vn > 5.5 && e.surface !== 'metal') fx.slam(e.x, this.track.topBelow(e.x, S.y), z, e.surface, clamp((e.vn - 5.5) / 8, 0, 1), S.ch.vx); sfx('land', { v: e.vn, grade: e.grade, air: e.air, surface: e.surface, ...fx.g[2] }); buzz('land', p); ui.landed(e); if (this.flipTip) { if (e.scored?.flips) this._learned(this.flipTip); this.flipTip = null; } if (e.scored?.big) { this.stage.fx.flash = 0.10; sfx('cheer', { gain: 0.6 }); } else if (e.scored && e.air > 0.6 && this.world.crowdAt?.(e.x, 40, 4)) sfx('cheer', { gain: 0.3 }); break; }
      case 'crash': this.hero.update(run, 0); run.startRagdoll(this.hero.joints(), clamp(e.speed / 14, 0.4, 1.3)); fx.burst(e.x, this.track.topBelow(e.x, e.y), z, S.surface, 1.6, S.ch.vx, 0.6); this.rig.addShake(0.9); this.felt = { run, hit: 0, drag: 0, v: e.speed }; sfx('crash'); buzz('crash'); if (!this.ways.mode) ui.urge?.(false); if (this.tour && !demo && this.state !== 'finish') { const T = this.tour; T.lives--; if (T.lives <= 0) { T.done = true; run.over = true; this.finish(run.result()); } } if (this.state !== 'finish') ui.crashed(e, this.tour?.lives); break;
      case 'bodyHit': { let top = 0, n = 0; for (const h of e.hits) if (h.v > 2.5) { fx.burst(h.x, h.y, h.z, S.surface, clamp(h.v / 9, 0.2, 1), 0, 0.3); if (h.v < 3.5) continue; if (h.i === 2) sfx('helmet', { gain: clamp(h.v / 9, 0.35, 1) }); else { n++; top = Math.max(top, h.v); } } if (n) sfx(n > 1 ? 'bail' : 'limb', { gain: clamp(top / 9, 0.35, 1) }); break; }
      case 'gear': fx.pickup(e.x, e.y, e.z); sfx('gear', { pitch: Math.pow(2, Math.min(12, e.combo) / 12) }); ui.gear?.(e); break;
      case 'smash': { const d = this.world.smash.look(e.kind); fx.bits(e.x, e.y + 0.3, e.z || 0, d.colors, d.bits || 22, clamp(e.speed / 12, 0.6, 1.6)); if (d.puff) fx.burst(e.x, e.y + 0.3, e.z || 0, d.puff, 0.9, S.ch.vx * 0.5); sfx(BREAKS[d.props[e.id % d.props.length]] || d.sound || 'crate', { gain: clamp(e.speed / 12, 0.6, 1) }); ui.bonus({ name: d.name, points: 100, smash: true }); break; }
      case 'boost': sfx('whoosh', { gain: 1, pitch: 1.4 }); this.rig.addShake(0.25); this.rig.kick(1.1); break;
      case 'crazy': this.stage.fx.flash = 0.22; sfx('flow'); this.rig.addShake(0.4); this.rig.kick(1.6); ui.crazy?.(true); buzz('crazy'); break; case 'crazyEnd': ui.crazy?.(false); break;
      case 'transfer': ui.toast(`${e.name}<small>Transfer!</small>`, 'perfect' + (e.name.length > 17 ? ' long' : ''), 1300); sfx('transfer'); buzz('land', 0.8); this.rig.addShake(0.15); break;
      case 'folk': this._folkSays(e, sfx, ui, buzz); break;
      case 'bonus': { const d = run.clock - (this._ct ?? -9), n = this._cn = d >= 0 && d < 4 ? Math.min(CLIMB.length - 1, (this._cn || 0) + 1) : 0; this._ct = run.clock; ui.bonus(e); sfx('combo', { pitch: CLIMB[n] }); break; }      // (one after the other: every time a step higher)
      case 'hint': this._hint(e.id); break;
      case 'checkpoint': e.gap = this._trace()?.gap(e.x, e.time) ?? null; ui.checkpoint?.(e); sfx('checkpoint'); sfx('cowbell', { gain: 0.35 }); fx.confetti(e.x, this.track.top(e.x) + 0.2, -1.6, 26, -0.15); fx.confetti(e.x, this.track.top(e.x) + 0.2, 1.7, 26, -0.15); break;
      case 'respawn': this.hero.mode = 'ride'; if (Math.abs(S.x - this.rig.o.x) > 8) { this.rig.snap(); this.stage.fx.flash = 0.2; } else this.rig.first = false; fx.tr.last = null; this.felt = null; sfx('back'); ui.respawned?.(); break;
      case 'finish': if (!demo) { this.finish(e.result); ui.finished?.(this.results, this.tour); sfx('finish'); sfx('cheer'); sfx('airhorn', { gain: 0.3 }); this.rig.kick(1.1); fx.shower(S.x + 1.5, S.y, z, 60, S.ch.vx, S.ch.vy); for (const q of [-2, 0, 2]) fx.confetti(S.x + 4 + q, this.track.top(S.x + 4) + 0.3, -1.8, 50, 0); for (const q of [-1, 1]) fx.confetti(S.x + 1.2, this.track.top(S.x + 1.2) + 0.2, q * 1.7, 34, -0.1, -q * 1.4, 1.5); } break;
      default: if (!demo) this.ways.says(e, { sfx, ui, buzz });
    } } this._feel(run, sfx, hop, down);
  }
  // What no event tells. Riding (hop, down: a jump or a landing was told and heard just now): the bike leaves the ground by itself, a flip begins, a small hop ends, the wheel is set on an edge it has hit (more than a metre: a street without end has begun anew).
  // After a fall: every time the bike hits the ground its parts knock, it grinds along, and in the end only the wheel still turns
  _feel(run, sfx, hop, down) {
    const S = run.sim, t = S.airTime, now = run.clock, vy = S.ch.vy, q = this.felt?.run === run ? this.felt : (this.felt = { run, hop: -9, now, y: S.y });
    if (run.state === 'crash') {
      const L = run.loose, c = run.crashT, w = Math.hypot(L.vx, L.vy); if (L.hit > 1.5 && c - q.hit > 0.12) { q.hit = c; sfx('tumble', { gain: clamp(L.hit / 7, 0.3, 1) }); if (w > 2 && c >= q.drag) { q.drag = c + 0.6; sfx(LOOSE.has(S.surface) ? 'slide' : 'scrape', { gain: clamp(w / 8, 0.3, 1) }); } }
      if (!q.wheel && c > 0.3) { q.wheel = true; const hub = hubOf(this.save); sfx('wheel', { take: hub, pitch: clamp(q.v / 10, 0.85, 1.12), gain: clamp(q.v / 10, 0.4, 1) * (hub === 2 ? 0.5 : 1) }); }
    } else if (run.state === 'ride') {
      if (hop) q.hop = now; else if (t > 0.04 && now - q.hop > t + 0.15 && S.landPred && t + S.landPred.t > 0.42) { q.hop = now; sfx('jump', { gain: clamp(S.speed / 16, 0.3, 0.75) }); } if (S.flip && !q.flip) sfx('flip');
      const up = S.y - q.y - Math.max(vy, q.vy, 0) * (now - q.now); if (up > 0.1 && up < 1) { sfx('land', { v: 4.5, surface: S.surface }); sfx('pedal'); } else if (!t && !down && q.t > 0.1 && !this.fx.under(S).steps) sfx('land', { v: 1.4 + S.impact, surface: S.surface, ...this.fx.g[1] });
      q.flip = S.flip; q.t = t; q.y = S.y; q.vy = vy; q.now = now; this._brush(run, sfx);
    } else this.felt = null;
  }
  // Posts, lamps, trees and carts that rush past close to the bars: heard on their side, the closer and the faster the louder. Whoever dares to go within a hand's breadth also feels it and wins some flow
  _brush(run, sfx) {
    const S = run.sim, L = this.world.close, x = S.x, v = S.speed; if (!L || this.demo) return; let i = this._bi || 0; const n = L.length / 5; if (i > n || (i > 0 && L[i * 5 - 5] > x + 4)) i = 0; if (i < n && x - L[i * 5] > 6) { while (i < n && L[i * 5] < x) i++; this._bi = i; return; }
    let best = 9, side = 0; for (; i < n && L[i * 5] < x; i++) { const j = i * 5; if (L[j + 3] > S.y + 1.1 || L[j + 4] < S.y - 0.3) continue; const d = L[j + 1] - run.z, gap = Math.abs(d) - L[j + 2] - 0.36; if (gap > 0 && gap < best) { best = gap; side = Math.sign(d); } } this._bi = i;
    if (best > 1.5 || v < 8 || run.clock - (this._bt ?? -9) < 0.14 && run.clock >= this._bt) return; this._bt = run.clock; const near = 1 - best / 1.5, fast = clamp((v - 7) / 9, 0, 1); sfx('whoosh', { gain: (0.12 + 0.5 * near) * (0.3 + 0.7 * fast), pitch: 1.15 + 0.35 * near + 0.2 * fast, pan: side * 0.85 });
    if (best < 0.4 && v > 9) { run.tricks._gain(0.02); this.rig.addShake(0.12); if (this.save.d.set.vibrate && this.mobile) platform.haptic('land', 0.3); }
  }
}
// Garage: distance, start angle (0 = from the front, negative = from the drive side) and what stands in the middle, for every tab. In the workshop: p = place on the bike (from the middle
// between the wheels, above the plate) or at = bones, then x forward and y up; high and wide = metres that must be seen
const SHOT = {
  hub: { d: 1.95, node: 'RearWheel', a: -118, p: [-0.60, 0.37], high: 0.86, wide: 0.80 }, rider: { d: 5.3, y: 0.92, x: 0.05, p: [0.02, 0.90], high: 1.98, wide: 1.75 }, bike: { d: 4.0, y: 0.66, x: 0.19, a: -56, long: 2.05 /* m: always fits in the width */, p: [0, 0.53], high: 1.24, wide: 2.16, slim: 1.15 }, helmet: { d: 1.6, at: ['head'], x: 0.045, y: 0.09, high: 0.41, wide: 0.45 }, goggles: { d: 1.2, at: ['head'], x: 0.09, y: 0.095, a: -28, high: 0.29, wide: 0.34 }, jersey: { d: 2.4, at: ['chest', 'spine1'], high: 0.92, wide: 0.86 }, chest: { d: 1.9, at: ['chest'], y: -0.03, a: -26, high: 0.62, wide: 0.54 }, neck: { d: 1.5, at: ['neck'], a: -50, high: 0.46, wide: 0.46 },
  elbow: { d: 1.5, at: ['foreArmR'], a: -62, high: 0.46, wide: 0.46 }, gloves: { d: 0.92, at: ['handR'], x: 0.03, y: -0.045, a: -22, high: 0.25, wide: 0.30, lift: 0.12 }, pack: { d: 1.8, at: ['hips'], y: 0.08, a: -150, high: 0.56, wide: 0.52 }, pants: { d: 2.4, at: ['thighR', 'footR'], a: -52, high: 1.12 }, knee: { d: 1.5, at: ['shinR'], a: -34, high: 0.54, wide: 0.48 }, shoes: { d: 1.15, at: ['footR'], a: -58, lift: 0.22, high: 0.32, wide: 0.42 }, face: { d: 2.7, at: ['chest'], x: 0.07, y: 0.17, a: -30, high: 0.86, wide: 0.72 } /* where the rider is chosen: near enough to see who it is */,
};
for (const F of Object.values(SHOT)) { F.high ||= 0.5 * F.d; F.wide ||= 0.34 * F.d; }
// (tight: how high the piece is that has to be seen where the sheet leaves only a strip of the screen; otherwise a small phone shows the whole bike three times)
const VIEW = { fork: { a: -58, p: [0.50, 0.56], high: 1.16, tight: 0.70, wide: 0.80 }, shock: { a: -82, p: [-0.03, 0.46], high: 0.64, tight: 0.46, wide: 0.74 }, rear: { a: -138, p: [-0.60, 0.37], high: 0.84, tight: 0.62, wide: 0.80 } };
const CLIMB = [1, 1.122, 1.26, 1.498, 1.682, 2];      // steps that sound well with any of the others
// Narrow things as high as a rider beside the way, in the order in which they are passed: [x, z, half width, foot, top] … Made once, when a world is ready
const closeBy = (world, track) => {
  const A = []; for (const [m, L] of world.placer?.lists || []) if (m.box) for (const e of L) { if (e.x1 - e.x0 > 2.4 || e.zr > 1.5) continue; const k = e.m[5], x = (e.x0 + e.x1) / 2, foot = e.y + m.box.min.y * k, top = e.y + m.box.max.y * k, y = track.street(x); if (top - y < 1.3 || foot - y > 1.3 || e.zc - e.zr > 4.4 || e.zc + e.zr < -5.4) continue; A.push([x, e.zc, Math.min(e.zr, 0.75), foot, top]); }
  return Float32Array.from(A.sort((a, b) => a[0] - b[0]).flat());
};
const CROWN = ['headCenter', 0.19, 'chest', 0.20, 'hips', 0.17];      // helmet and trunk as three balls (metres)
const RIDING = new Set(['ride', 'count', 'back']);
// Counts loads that never ended. Two in a row: the phone probably closed the game because of too little memory, so it starts with the light pictures
const NOTE = 'dik-inis-ride', BUSY = 'dik-inis-busy', weak = () => +store.get(BUSY) >= 2 || (navigator.deviceMemory || 8) <= 3;
const HUSH = { speed: 0, grounded: true, wheelsDown: 2, surface: 'stone', pedaling: false, braking: 0, skid: 0, compression: 0, airTime: 0, paused: false, slowmo: 0, avalanche: 0 };      // a bike that stands still
const NOUI = new Proxy({}, { get: () => () => {} });
void levelById;
