// The real game (src/game.js, ways.js, run.js, save.js …) in node: no page, no pictures, no sound, so robot hands ride it a hundred times faster than a phone does. Used by logic.mjs.
//   import { game, ride, clock, box, phone } from './dry.mjs';   const g = await game({ save }); g.ways.choose('last'); g.play('balat'); await until(g, 'count'); ride(g, 60);
// Only what draws is replaced; the order of loading is the one of Game._load(), with the same pauses in between, so that a test can come in the middle of it.
import { registerHooks } from 'node:module'; import { pathToFileURL, fileURLToPath } from 'node:url'; import path from 'node:path';
export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..'), LIB = pathToFileURL(ROOT + '/vendor/three/').href, src = (p) => import(pathToFileURL(ROOT + '/src/' + p).href);
registerHooks({ resolve: (s, c, next) => (s === 'three' ? { url: LIB + 'three.module.min.js', shortCircuit: true } : s.startsWith('three/addons/') ? { url: LIB + 'addons/' + s.slice(13), shortCircuit: true } : next(s, c)) });

// ---- the phone: what it has stored, its clock, what it tells the app ---------------------------------------------------------
export const box = { d: {}, full: false, shut: false }, clock = { t: null }, phone = { on: {}, tell(event, x) { for (const f of this.on[event] || []) f(x); } }, page = { on: {}, tell(event, x = {}) { for (const f of this.on[event] || []) f(x); } }, logs = [];
const True = Date; globalThis.Date = class extends True { constructor(...a) { if (a.length || clock.t === null) super(...a); else super(clock.t); } static now() { return clock.t ?? True.now(); } };
globalThis.localStorage = { getItem(k) { if (box.shut) throw new Error('SecurityError'); return box.d[k] ?? null; }, setItem(k, v) { if (box.shut || box.full) throw new Error('QuotaExceededError'); box.d[k] = String(v); }, removeItem(k) { delete box.d[k]; } };
const hear = (o) => Object.assign(o, { addEventListener(e, f) { (page.on[e] ||= []).push(f); }, removeEventListener(e, f) { page.on[e] = (page.on[e] || []).filter((q) => q !== f); } }), leaf = () => ({ style: {}, dataset: {}, classList: { toggle() {}, add() {}, remove() {} }, getContext: () => null, append() {}, remove() {} });
hear(globalThis); globalThis.document = hear({ hidden: false, createElement: leaf, getElementById: () => null, documentElement: {} }); globalThis.matchMedia = () => ({ matches: true }); globalThis.requestAnimationFrame = () => 0; globalThis.innerWidth = 412; globalThis.innerHeight = 915; globalThis.location = { search: '', reload() {} };
globalThis.Capacitor = { isNativePlatform: () => true, getPlatform: () => 'android', PluginHeaders: [{ name: 'App' }, { name: 'DikHost' }], nativePromise: async () => ({}), addListener(p, e, f) { (phone.on[e] ||= []).push(f); } };
for (const k of ['warn', 'error']) { const old = console[k]; console[k] = (...a) => { const t = a.map((x) => x?.stack?.split('\n').slice(0, 3).join(' | ') || String(x)).join(' '); logs.push(k + ': ' + t); if (process.env.LOUD) old(t); }; }

const T = await import('three'), { Game } = await src('game.js'), { UI } = await src('ui/ui.js'), { CameraRig } = await src('render/camera.js'), { Ways } = await src('ways.js'), { Market } = await src('game/market.js'), { Tour } = await src('game/tour.js');
export const L = await src('game/levels/index.js'), { Autopilot, Masher } = await src('game/autopilot.js'), { platform } = await src('core/platform.js'); void Tour;
export const nap = () => new Promise((r) => setImmediate(r)), J = { hips: [-0.25, 0.35, 0], chest: [0.05, 0.75, 0], head: [0.25, 1.0, 0], shR: [0.08, 0.78, 0.19], elR: [0.25, 0.55, 0.34], haR: [0.45, 0.5, 0.33], shL: [0.08, 0.78, -0.19], elL: [0.25, 0.55, -0.34], haL: [0.45, 0.5, -0.33], hiR: [-0.25, 0.33, 0.1], knR: [0.1, 0.1, 0.14], anR: [-0.02, -0.28, 0.13], hiL: [-0.25, 0.33, -0.1], knL: [0.12, 0.12, -0.14], anL: [-0.1, -0.25, -0.13] };

class NoHero {
  constructor() { this.pos = new T.Vector3(); this.look = { z: 0 }; this.group = new T.Group(); this.bike = { nodes: { RearWheel: new T.Object3D() } }; this.rig = { root: { visible: true }, bones: {} }; this.mode = 'ride'; this.kind = ''; this.sig = ''; this._go = false; this.roll = 0; }
  update(run) { this.pos.set(run.sim.x, run.sim.y, run.z); this.look.z = run.z; } clean() {} setVisible() {} dispose() {} drop() {} mount() {}
  joints() { const o = {}; for (const [k, [x, y, z]] of Object.entries(J)) o[k] = { x: this.pos.x + x, y: this.pos.y + y, z: this.pos.z + z }; return o; }
}
const thing = { look: () => ({ colors: ['#fff'], props: ['kasa'], name: 'Kasa' }), set() {} };
class NoWorld { constructor(track, biome) { Object.assign(this, { track, biome, scene: new T.Scene(), smash: thing, rain: null, H: (x) => track.top(x), kits: { failed: [], release() {} }, sun: null, disposed: false }); } emit() {} update() {} dispose() { this.disposed = true; } applyQuality() {} async pictures() {} crowdAt() { return false; } }
const noFx = () => ({ g: [{}, {}, {}], p: { clear() {} }, tr: {}, tf: {}, on: null, under: () => ({ steps: false }), ...Object.fromEntries(['burst', 'slam', 'bits', 'sparks', 'pickup', 'confetti', 'shower', 'paper', 'ride', 'update', 'reset'].map((k) => [k, () => {}])) });
// The screens: only which one is open, and what a player can press there. Every number of the riding display is looked at
export class NoUI {
  constructor(g) { this.g = g; this.name = ''; this.seen = []; this.said = []; this.bad = ''; this.way = { place: () => null }; this.big = this.tip = this.say = null; this.open = null; this.last = {}; }
  show(name, data) { this.name = name; this.data = data; this.open = null; this.seen.push(name); if (name === 'results' && !(data?.r && data.def)) this.bad ||= 'the last screen has nothing to show'; }
  loading(id, p) { if (!L.levelById(id)) this.bad ||= 'loads ' + id; if (this.name !== 'loading') this.show('loading', id); void p; }
  hud(h) { for (const k in h) if (typeof h[k] === 'number' && !Number.isFinite(h[k])) this.bad ||= `${k} on the display is ${h[k]}`; }
  shut() { const o = this.open; this.open = null; return !!o; } back() { return UI.prototype.back.call(this); }
  toast(t) { this.said.push(t); } goal(q) { this.said.push('goal ' + q.text); } finished(r) { if (!r && !this.g.tour) this.bad ||= 'finish without a result'; }
}
// (whatever else the real screens can do does nothing here; something they cannot do is a fault here as well)
NoUI.prototype.nextFor = UI.prototype.nextFor; for (const k of Object.getOwnPropertyNames(UI.prototype)) if (!(k in NoUI.prototype) && !Object.getOwnPropertyDescriptor(UI.prototype, k).get) NoUI.prototype[k] = () => {};
const noStage = () => ({ fx: { flash: 0, fade: 0, dim: 0, speed: 0, slowmo: 0 }, camera: new T.PerspectiveCamera(42, 412 / 915, 0.3, 6000), css: [412, 915], out: [412, 915], full: [412, 915], q: { grass: 1, keep: 0 }, quality: 'medium', pace: { beat: () => true, scale: 1, D: 16, T: 16 }, pics: { sweep() {}, has: () => true }, rear: null, stale: false, near: false,
  renderer: { info: { memory: {}, programs: [], render: {} }, renderLists: { dispose() {} } }, render() {}, resize() {}, calm() {}, prime() {}, setQuality() {}, still: () => null, put: async () => {}, bench: () => ({ px: 1e6, chip: 1, all: 1 }), async compile(o, s, { stop = () => false } = {}) { await nap(); return !stop(); } });

export class Dry extends Game {
  async boot() {
    this.ways = new Ways(this); this.market = new Market(this.save); this.mobile = true; this.weak = false; this.level = this._begin(); this.stage = noStage(); this.rig = new CameraRig(this.stage.camera); this.rig.far = this.save.d.set.dist; this.uiRoot = leaf(); this.ui = new NoUI(this); this._view();
    await L.scanLevels(); this._opened(); this._start(); this.heard = Promise.resolve(); this._bind(); this.last = 0; const N = platform.native && this._noted(); if (N) { await this.load(N.id, { menu: true, then: () => this._reopen(N) }); return; } const id = this.save.d.level; await this.load(L.levelById(id)?.endless ? 'balat' : id, { menu: true });
  }
  // The same steps in the same order as in the game, each of them with a moment in which something else can happen
  async _load(id, { menu = false, then, way = false } = {}, old) {
    this._noRoom(); this.state = 'loading'; this.ui.loading(id, 0); if (this.failNext) { this.failNext = false; throw new Error('no file (test)'); } const { def, track, biome } = await L.loadLevel(id); await nap(); if (old()) return; this.save.tryOn = null; const past = this._drop(); const w = this.world = new NoWorld(track, biome); this.def = def; this.track = track; await nap(); if (old()) { past(); return; }
    this.hero = new NoHero(); this.hero.sig = this._sig(); await nap(); if (old()) { past(); return; } if ((!menu || way) && !old()) await this.ways.prepare(w, old); if (old()) { past(); return; } this.fx = noFx(); this.pick = { update() {} }; this.newRun(menu); this.rig.style = biome.cam || {}; this.rig.snap(); this._camera(0); if (!(await this.stage.compile(null, null, { stop: old }))) { past(); return; } past(); if (then) then(); else if (menu) this.menu(); else this.start();
  }
  _drop() { this.ways?.drop(); this.folk = null; this.world?.dispose(); this.world = this.hero = this.fx = this.pick = null; return () => {}; }
  _fit() { return (this._fits = Promise.resolve()); } _sweep() {} _rear() {} _look() {} _atelier() { return Promise.resolve(); } async dress() { if (this.hero) this.hero.sig = this._sig(); } async _swap() { await nap(); if (this.hero) this.hero.sig = this._sig(); } async _turn(n) { this.level = n; await nap(); return true; }
  _shop() {} async _audio() {}
}
// What the ways need besides the trail (models): only that it is there, and that it comes a little later
const prop = (o = {}) => ({ show() {}, update() {}, dispose() {}, look: () => ({ colors: ['#fff'] }), roof: () => 4, moving: [], ...o });
Ways.prototype.prepare = async function (w, old = () => w.disposed) { const g = this.g; if (g.tour || !this.missing) return; await nap(); if (old()) return; if (this._things && !this.set) this.set = prop(); if (this.pick.id === 'chase' && !g.folk?.pool.dayi) g.folk = prop({ pool: { dayi: 1 } }); if (this.pick.id === 'duel' && this.foe?.who !== this._pair) this.foe = prop({ who: this._pair }); };

let live = null; const NONE = {};
// Opens the game. save: what lies in the phone's store ('keep': what is there already, after the phone has thrown the game away)
export async function game({ save = null, open = true } = {}) {
  phone.tell('appStateChange', { isActive: true }); page.on = {}; platform.native = true; if (live) live.dead = true; if (save !== 'keep') { box.d = {}; if (save) box.d['dik-inis-v1'] = typeof save === 'string' ? save : JSON.stringify(save); } if (open) for (const l of L.LEVELS) if (l.soon) l.soon = false;
  const g = live = new Dry({ addEventListener() {} }, leaf()); g.paid = []; const earn = g.save.earn; g.save.earn = function (n) { g.paid.push(n); return earn.call(this, n); }; await g.boot(); return g;
}
// (platform.js keeps the listeners of every game that was ever opened in this process: only the living one may answer)
for (const k of ['pause', 'back']) { const f = Dry.prototype[k] || Game.prototype[k]; Dry.prototype[k] = function (...a) { return this.dead ? undefined : f.apply(this, a); }; }
{ const f = Game.prototype._note; Dry.prototype._note = function (...a) { return this.dead ? undefined : f.apply(this, a); }; }
export const until = async (g, ...states) => { for (let i = 0; i < 400; i++) { if (states.includes(g.state)) return true; await nap(); } return false; };
// Rides on for so many seconds, or until the state changes. hands: 'good', 'none' (nobody touches anything), 'roll' (steers, but never jumps), 'masher' (a child on all buttons). stop(g): enough
export function ride(g, sec, { hands = 'good', seed = 3, stop = null } = {}) {
  const from = g.state; let n = 0; for (; n < sec * 60; n++) {
    if (g._bot?.run !== g.run || g._bot.hands !== hands) { g._bot = hands === 'none' ? { run: g.run, think: () => NONE } : hands === 'masher' ? new Masher(g.run, { seed }) : new Autopilot(g.run, { skill: hands === 'good' ? 1 : 0, seed }); g._bot.hands = hands; } g.input.poll = () => g._bot.think(); g.tick(1 / 60, 1 / 60); if (g.failed) break; if (stop?.(g) || (from !== 'results' && g.state === 'results')) break;
  } return n / 60;
}
