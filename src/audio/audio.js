// AudioEngine: music, riding, one-shots, ambience. Everything except the music is synthesised while the game runs.
//
//   const audio = new AudioEngine({ base: 'assets/audio/' });
//   await audio.unlock();                 from a click, tap or key press
//   audio.setMusic('uludag'); audio.setAmbience('uludag');
//   await audio.load('uludag', 'uludag', true);      behind the loading screen: music, place and (true) the band of a chase for the next ride. Then nothing has to be decoded, made or copied while somebody rides
//   audio.update(dt, { speed, grounded, wheelsDown, surface, pedaling, braking, skid, compression, airTime, paused, slowmo, avalanche,
//                       steps, edge, water, mud, damp, rain, turn, hub });      missing = 0. steps: depth of a stair tread in metres while riding down stairs, edge: 0..1 = where the front wheel is
//                                         between two edges; water, mud, damp: under the wheels, 0..1; rain: how hard it rains; turn: how hard the tyres scrub in a curve; hub: kind of free hub (HUBS)
//   audio.play('gear', { gain, pitch, pan, take });      take: this variant, else any but the last one
//   audio.play('land', { v, grade, air, surface, water, mud, damp });      v: speed into the ground, m/s. The engine puts a landing together from layers
//   audio.prepare('melon', 'rock', …);     makes these now. Rare sounds (`ask` in sfx.js) are otherwise made when they are first asked for; a place or a mode that needs them says so while it loads
//   audio.setRain(0..1, { … });           in every picture: how hard it rains and what of it is near; silent where the ambience knows no rain
//   audio.setChase(0..1);                 davul and zurna over the music, in its key and time: the drum comes first, the zurna from 0.3 on.
//                                         Any call, also with 0, gets the loop of the map ready, so call setChase(0) when a map with a chase starts
//
// The music follows the game: setIntensity opens the drums and leads, slow motion slows it down (and tunes the rewards with
// it), and play('flow') lands on the next beat and takes the track to its next climax ("drops" in music.json) without losing the bar.
//
// Signal flow:   ride synth ─ ride ─┐
//                one-shots ─ sfx ───┼─ effects volume ─┐
//                reverb, ambience ──┘                  ├─ master ─ limiter ─ out
//                stem a + stem b ─ brightness ─ duck ─ music volume ─┘       (the chase joins behind the brightness)
//
// Without sound (no Web Audio, blocked autoplay, missing files) every call is a harmless no-op.

import { SFX, HIDDEN, GROUND, RISE } from './sfx.js';
import { AMBIENCE, RAIN } from './ambience.js';
import { bake, rateFor } from './bake.js';
import { CHASE } from './chase.js';
import { RideSynth, RIDE_PARAMS, SURFACES } from './rideSynth.js';

export const SOUNDS = Object.keys(SFX).filter((n) => !HIDDEN.includes(n));
const FORD = RIDE_PARAMS.indexOf('water');
export const TRACKS = ['menu', 'balat', 'uludag', 'kapadokya', 'kackar', 'erciyes', 'istanbul'];

// Rewards are written on D. root: semitones to the note of each track that carries a fifth and a ninth inside its scale;
// climb: the steps that collected gears take, in the mode of the track; steps: where a reward may be moved to (its fifth and
// ninth have to stay in the scale)
const PENTA = [0, 3, 5, 7, 10, 12, 15, 17, 19, 22, 24], STEPS = [0, 3, 5, 7, 10];
const TUNE = { menu: { root: 0, climb: PENTA }, balat: { root: 5, climb: [0, 2, 4, 7, 9, 12, 14, 16, 19, 21], steps: [0, 2, 5, 7, 9] }, uludag: { root: 2, climb: PENTA }, kapadokya: { root: 5, climb: [-5, -4, -1, 0, 2, 3, 5, 7, 8, 11, 12, 14, 15, 17], steps: [0, 5, 7] }, kackar: { root: -5, climb: PENTA }, erciyes: { root: -3, climb: PENTA }, istanbul: { root: 5, climb: [0, 3, 5, 7, 10, 12, 15, 17, 19] } };

const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
const db = (d) => Math.pow(10, d / 20), clamp = (x, a, b) => (x < a ? a : x > b ? b : x), loud = (v) => Math.pow(clamp(+v || 0, 0, 1), 1.6), semi = (n) => Math.pow(2, n / 12);
const TRIM = { master: db(4), music: db(0.5), ride: db(-7.8), sfx: 1, amb: db(8) };              // the balance. A ride comes to about -14 LUFS (-16 on a phone speaker); hub, tyres and rain stay audible through the music
const CHANNELS = 26, SPARE = 14;                                      // one-shot voices; the spare ones let stolen voices fade out
const SPARE_PLACE = 'balat';                                         // for maps that have no music or ambience of their own yet
const DRY = { drip: 0, flash: 0 };                                   // no rain
const GLIDE = 0.05;                                                  // time constant of tempo changes
const PORTION = 16384;                                               // samples that are copied at a time
const FIRST = ['ui', 'uiBack', 'uiDeny', 'count', 'go', 'preload', 'jump', 'land', 'onStone', 'onDirt', 'onRoad', 'landSoft', 'gear', 'puddle', 'puddleS', 'onWet', 'squelch', 'squelchS', 'landHard', 'landPerfect', 'trickSpin', 'trickBody', 'grab', 'trick', 'crash', 'tumble', 'bail', 'wheel', 'checkpoint'];     // baked first

export class AudioEngine {
  // base: folder of the music; resolve(file) may return another URL (bundled builds); context: use this AudioContext (tests);
  // worklet: URL of rideSynth.js, or false to synthesise on the main thread; worker: false bakes in idle time instead of a worker;
  // lean: little memory, never two pieces of music at once (the next one is decoded when it is wanted, not by load())
  constructor({ base = 'assets/audio/', resolve = null, context = null, worklet = null, worker = true, lean = false } = {}) {
    this.opt = { base, resolve, worklet, worker, lean }; this.ctx = null; this.given = context; this.ready = false; this.vol = { master: 1, sfx: 1, music: 1 };
    this.want = null; this.fade = 1.5; this.token = 0; this.track = null; this.info = null; this.files = new Map(); this.discs = new Map(); this.next = null; this.fails = 0; this.cue = 0; this.intensity = 0; this.chase = 0; this.hunting = false; this.amb = null; this.ambWant = null; this.held = false; this.warned = new Set();
    this.bank = new Map(); this.kept = new Map(); this.wish = null; this.jobs = new Map(); this.jobId = 0; this.out = 0; this.queue = []; this.worker = null; this.chan = []; this.last = new Map(); this.row = 0; this.rowT = -9;
    this.q = new Float64Array(RIDE_PARAMS.length); this.sent = new Float64Array(RIDE_PARAMS.length).fill(NaN); this.beat = 0; this.grace = 0; this.surface = 'dirt'; this.sm = 0; this.smSent = 0; this.slowOn = false; this.crashV = null; this.avaSent = 0; this.trimNow = -1;
    try { if (typeof window !== 'undefined' && (window.AudioContext || window.webkitAudioContext || context)) this._idle(() => this._bakeAll()); } catch (e) { this._oops(e); }
  }

  // ---- life cycle --------------------------------------------------------------------------------------------------------
  async unlock() {
    try {
      if (!this.ctx) {
        const C = typeof window !== 'undefined' && (window.AudioContext || window.webkitAudioContext); if (!this.given && !C) return false;
        this.ctx = this.given || new C({ latencyHint: 'interactive' }); this._graph(); this._listen(); this.ready = true; this._volumes(); for (const [j, chs] of this.later || []) this._done(j, chs); this.later = null; if (this.held) this._hold(true); this._ride().catch((e) => this._oops(e)); if (this.want) this._music(); if (this.ambWant) this._ambience(); if (this.next) this.load(this.next.music, this.next.place, this.next.chase); if (!this.given) this.timer = setInterval(() => this._tick(), 250);
      }
      if (!this.given && this.ctx.state !== 'running') this.grace = performance.now() + 700, await Promise.race([this.ctx.resume(), new Promise((r) => setTimeout(r, 400))]);      // resume() can stay pending for ever when there was no real gesture
      return this.ctx.state === 'running';
    } catch (e) { this._oops(e); return false; }
  }
  // Pause screen: riding, ambience and running one-shots stop, the music goes on quietly behind a curtain, menu sounds still work.
  suspend() { if (this.held) return; this.held = true; if (this.ready) try { this._hold(true); } catch (e) { this._oops(e); } }
  resume() { if (!this.held) return; this.held = false; if (this.ready) try { this._hold(false); if (!this.given && this.ctx.state !== 'running') this.ctx.resume().catch(() => {}); } catch (e) { this._oops(e); } }
  _hold(on) {
    const t = this.ctx.currentTime; this._to(this.ambG.gain, on ? 0 : TRIM.amb, on ? 0.15 : 0.4); this._to(this.curtain.frequency, on ? 520 : 20000, on ? 0.12 : 0.15); this._to(this.curtainG.gain, on ? 0.42 : 1, on ? 0.12 : 0.15); this._to(this.revG.gain, on ? 0 : 1, 0.1);
    this.trimNow = on ? 0 : -1; if (!on) return; this._to(this.rideG.gain, 0, 0.04); for (const c of this.chan) if (c.src && c.end > t && !c.name.startsWith('ui')) this._cut(c, 0.06);
  }

  setVolumes({ master = this.vol.master, sfx = this.vol.sfx, music = this.vol.music } = {}) { this.vol = { master, sfx, music }; if (this.ready) try { this._volumes(); } catch (e) { this._oops(e); } }
  _volumes() { this._to(this.master.gain, loud(this.vol.master) * TRIM.master, 0.03); this._to(this.sfxV.gain, loud(this.vol.sfx), 0.03); this._to(this.musV.gain, loud(this.vol.music) * TRIM.music, 0.03); }

  // ---- music -------------------------------------------------------------------------------------------------------------
  setMusic(id, { fade = 1.5 } = {}) { id = this._known('music', id, TRACKS.includes(id)); if (id === this.want && !(this.fails && !this.track)) return; this.fails = 0; this.want = id; this.fade = Math.max(0.02, fade); if (this.ready) this._music(); }
  setIntensity(v) { v = clamp(+v || 0, 0, 1); if (this.track && (v === this.intensity || (Math.abs(v - this.intensity) < 0.02 && v > 0 && v < 1))) return; this.intensity = v; if (this.track) try { this._mixStems(this.track, 0.45); } catch (e) { this._oops(e); } }

  _mixStems(t, tau) {
    const v = this.intensity, u = clamp(v / 0.65, 0, 1), f = t.T.bFloor ?? 0.34, b = f + (1 - f) * u * u * (3 - 2 * u);
    const c = t.hunt?.buf ? this.chase : 0;                          // the band makes room for the zurna: its leads most of all
    this._to(t.gb.gain, b * (1 - 0.45 * c), tau); this._to(t.ga.gain, (1.06 - 0.06 * u) * (1 - 0.18 * c), tau); this._to(t.tone.frequency, f > 0.8 ? 20000 : 6500 * Math.pow(20000 / 6500, Math.pow(u, 0.8)), tau);
  }
  // Somebody is after the rider: 0 = nobody, 1 = right behind
  setChase(v) {
    v = clamp(+v || 0, 0, 1); if (this.hunting && (v === this.chase || (Math.abs(v - this.chase) < 0.02 && v > 0 && v < 1))) return; this.hunting = true; this.chase = v; if (this.track) try { this._chase(this.track); } catch (e) { this._oops(e); }
  }
  _chase(t) {
    const band = this._band(t.id), v = this.chase, c = this.ctx; if (!band) return; if (!t.hunt) { const h = t.hunt = { buf: null, src: null }; this._bake('chase', band, 0, (b) => { if (this.track !== t) return; h.buf = b; if (this.chase) this._chase(t); }); }
    const h = t.hunt; if (!h.buf) return; this._mixStems(t, 0.3); if (!h.g) { h.g = [0, 1].map((k) => { const g = c.createGain(), p = c.createStereoPanner ? c.createStereoPanner() : c.createGain(); g.gain.value = 0; if (p.pan) p.pan.value = k ? 0.18 : -0.12; g.connect(p); p.connect(t.g); return g; }); }
    this._to(h.g[0].gain, clamp(v / 0.5, 0, 1), v ? 0.12 : 0.45); this._to(h.g[1].gain, clamp((v - 0.25) / 0.6, 0, 1), v ? 0.12 : 0.45);
    if (v && !h.src) this._hunt(t, c.currentTime + 0.03, 0, this._beat(0.05));                 // from then on it runs along, silent when nobody is there
  }
  // Starts the loop at time `at` where the track is then (or at `pos`), silent until `on`, so that it always comes in on a beat
  _hunt(t, at, pos, on) {
    const c = this.ctx, h = t.hunt, s = c.createBufferSource(), x = c.createGain(), split = c.createChannelSplitter(2); s.buffer = h.buf; s.loop = true; s.playbackRate.value = this._rate(); s.connect(x); x.connect(split); split.connect(h.g[0], 0); split.connect(h.g[1], 1);
    x.gain.setValueAtTime(0, c.currentTime); x.gain.setValueAtTime(0, Math.max(at, on - 0.004)); x.gain.linearRampToValueAtTime(1, Math.max(at, on - 0.004) + 0.008); s.start(at, (pos || this._pos(at)) % h.buf.duration); h.src = { s, x }; s.onended = () => { s.disconnect(); s.buffer = null; x.disconnect(); split.disconnect(); };
  }
  // Davul and zurna for a track, as bake() wants it: "track:seconds of one bar"
  _band(id) { const T = this.info?.tracks[id]; return T && CHASE[id] ? id + ':' + 60 / T.bpm * T.beatsPerBar : ''; }
  async _music() {
    const id = this.want, tok = ++this.token, fade = this.fade; clearTimeout(this.retry); if (!id) { this._stopTrack(fade); return; } if (this.track?.id === id) return;             // it is still playing
    let t = null; try { t = await this._disc(id); } catch (e) { this._warn('load:' + id, `music "${id}" could not be loaded (${e.message || e})`); }
    if (tok !== this.token) return;                                  // something else was asked for in the meantime
    try { this._stopTrack(fade); if (t) { this.fails = 0; this._startTrack(id, t, fade); } else if (!this.given && this.fails < 6) this.retry = setTimeout(() => { if (tok === this.token) this._music(); }, 2000 * Math.pow(2, this.fails++)); } catch (e) { this._oops(e); }       // the network may come back
  }
  _url(file) { return this.opt.resolve?.(file) || this.opt.base + file; }
  // Compressed files stay in memory (1.5 MB per track)
  _file(name) { let f = this.files.get(name); if (!f) { f = fetch(this._url(name)).then((r) => { if (!r.ok) throw new Error(name + ' ' + r.status); return name.endsWith('.json') ? r.json() : r.arrayBuffer(); }); this.files.set(name, f); f.catch(() => this.files.delete(name)); } return f; }
  async _files(id) { this.info = await this._file('music.json'); const T = this.info.tracks[id]; if (!T) throw new Error('not in music.json'); return [T, ...await Promise.all([this._file(T.a), this._file(T.b)])]; }
  // A decoded track, { T, a, b }. Only the wanted one and the one of the next ride stay (27 MB per stem, which the browser copies on the main thread)
  _disc(id) {
    const D = this.discs, on = (k) => k === this.want || (k === this.next?.music && !this.opt.lean); for (const k of D.keys()) if (!on(k)) D.delete(k); if (D.has(id)) return D.get(id); const drop = () => { if (D.get(id) === d) D.delete(id); };
    const d = this._files(id).then(async ([T, ...data]) => { if (!this.given) await new Promise((r) => setTimeout(r, 60)); if (!on(id)) return null; const [a, b] = await Promise.all(data.map((x) => this._decode(x.slice(0)))); return { T, a, b }; });                // do not decode what nobody wants any more
    D.set(id, d); d.then((t) => t || drop(), drop); return d;
  }
  _decode(data) { return new Promise((ok, no) => { const p = this.ctx.decodeAudioData(data, ok, no); if (p?.catch) p.catch(no); }); }
  _startTrack(id, { T, a, b }, fade) {
    const c = this.ctx, at = c.currentTime + 0.06, r = this._rate(), t = { id, T, a, b, g: c.createGain(), ga: c.createGain(), gb: c.createGain(), tone: c.createBiquadFilter(), src: [], t0: at, p0: 0, r0: r, r1: r };
    t.tone.type = 'lowpass'; t.tone.Q.value = 0.5; t.ga.connect(t.tone); t.gb.connect(t.tone); t.tone.connect(t.g); t.g.connect(this.musIn); this._mixStems(t, 0); this._launch(t, at, 0, 0);
    t.g.gain.setValueAtTime(0.0001, c.currentTime); t.g.gain.setTargetAtTime(1, at, fade / 3.5); this.track = t; this.cue = 0; if (this.hunting) this._chase(t);
  }
  // Starts both stems at time `at`, `pos` seconds into the loop
  _launch(t, at, pos, fade) {
    const c = this.ctx, T = t.T; t.src = [[t.a, t.ga], [t.b, t.gb]].map(([buffer, g]) => { const s = c.createBufferSource(), x = c.createGain(); s.buffer = buffer; s.loop = true; s.loopStart = T.start - 0.03; s.loopEnd = s.loopStart + T.length; s.playbackRate.value = this._rate(); s.connect(x); x.connect(g); if (fade) { x.gain.setValueAtTime(0, at); x.gain.linearRampToValueAtTime(1, at + fade); } s.start(at, T.start + pos); return { s, x }; });
  }
  _stopTrack(fade) {
    const t = this.track; if (!t) return; this.track = null; const now = this.ctx.currentTime; t.g.gain.cancelScheduledValues(now); t.g.gain.setTargetAtTime(0, now, fade / 3.5); if (t.hunt?.src) { t.hunt.src.s.stop(now + fade * 1.6 + 0.1); t.hunt.src = null; }
    for (const { s, x } of t.src) { s.stop(now + fade * 1.6 + 0.1); s.onended = () => { s.disconnect(); s.buffer = null; x.disconnect(); t.g.disconnect(); }; }
  }
  _rate() { return 1 - 0.16 * this.sm; }
  // Where the track is (s) at time t: the tempo glides exponentially after every change, so it can be integrated exactly
  _pos(t) { const k = this.track, d = Math.max(0, t - k.t0); return k.p0 + k.r1 * d + (k.r0 - k.r1) * GLIDE * (1 - Math.exp(-d / GLIDE)); }
  _tempo(r, t) { const k = this.track, d = Math.max(0, t - k.t0), r0 = k.r1 + (k.r0 - k.r1) * Math.exp(-d / GLIDE); k.p0 = this._pos(t); k.r0 = r0; k.r1 = r; k.t0 = Math.max(t, k.t0); for (const { s } of k.hunt?.src ? [...k.src, k.hunt.src] : k.src) s.playbackRate.setTargetAtTime(r, k.t0, GLIDE); }
  // Time of the first beat that is at least `wait` seconds away (7/8 counts 2+2+3, 9/8 2+2+2+3, slow tracks in eighths)
  _beat(wait) {
    const now = this.ctx.currentTime, k = this.track; if (!k) return 0; const T = k.T, bpb = T.beatsPerBar, u = 60 / T.bpm, bar = u * bpb, grid = bpb === 7 ? [0, 2, 4, 7] : bpb === 9 ? [0, 2, 4, 6, 9] : null, half = u > 0.5 ? 2 : 1, p = this._pos(now + wait), b = Math.floor(p / bar) * bar, q = (p - b) / u;
    const next = grid ? grid.find((g) => g >= q - 1e-6) : Math.ceil(q * half - 1e-6) / half; return now + wait + (b + next * u - p) / this._rate();
  }
  // Takes the track to the bar before its next climax, at the same place in the bar: the fill leads over, the beat goes on
  _toDrop() {
    const k = this.track, T = k?.T; this.cue = 0; if (!T?.drops?.length) return; const c = this.ctx, at = c.currentTime + 0.02, bar = 60 / T.bpm * T.beatsPerBar, p = this._pos(at) % T.length, b = p / bar; let to = -1, dist = 1e9;
    for (const [first, last] of T.drops) { if (b >= first - 2 && (last - b) * bar > 6) return; const d = (first - 2 - Math.floor(b) + T.bars) % T.bars; if (d < dist) { dist = d; to = first - 2; } }                     // it is there already
    for (const { s, x } of k.src) { x.gain.cancelScheduledValues(at); x.gain.setValueAtTime(1, at); x.gain.linearRampToValueAtTime(0, at + 0.05); s.stop(at + 0.08); s.onended = () => { s.disconnect(); s.buffer = null; x.disconnect(); }; }
    const h = k.hunt?.src; if (h) { h.x.gain.cancelScheduledValues(at); h.x.gain.setValueAtTime(1, at); h.x.gain.linearRampToValueAtTime(0, at + 0.05); h.s.stop(at + 0.08); }
    k.r0 = k.r1 = this._rate(); k.t0 = at; k.p0 = to * bar + p % bar; this._launch(k, at, k.p0, 0.03); if (h) this._hunt(k, at, k.p0, at);
  }
  _duck(d) { const g = this.duck.gain, t = this.ctx.currentTime; g.cancelScheduledValues(t); g.setTargetAtTime(db(d[0]), t, 0.015); g.setTargetAtTime(1, t + 0.05 + d[1], d[2] / 3); }

  // ---- riding ------------------------------------------------------------------------------------------------------------
  update(dt, s) {
    if (!s) return; const ford = s.surface === 'water'; this.surface = ford ? 'rock' : s.surface || 'dirt'; if (!this.ready) return;      // through a stream: over the stones of its bed, with water around the tyres
    try {
      const q = this.q; q[0] = +s.speed || 0; q[1] = s.grounded ? 1 : 0; q[2] = s.wheelsDown === undefined ? q[1] * 2 : +s.wheelsDown || 0; const i = SURFACES.indexOf(this.surface); q[3] = i < 0 ? 0 : i; if (i < 0) this._warn('surface:' + this.surface, `no surface called "${this.surface}", using dirt`); q[4] = s.pedaling ? 1 : 0; q[5] = clamp(+s.braking || 0, 0, 1); q[6] = clamp(+s.skid || 0, 0, 1); q[7] = clamp(+s.compression || 0, 0, 1.5); q[8] = +s.airTime || 0; q[10] = clamp(+s.slowmo || 0, 0, 1); q[11] = clamp(+s.avalanche || 0, 0, 1); q[12] = this.beat = (this.beat + 1) % 65536; for (let k = 13; k < q.length; k++) q[k] = +s[RIDE_PARAMS[k]] || 0; if (ford) q[FORD] = Math.max(q[FORD], 0.85);
      let mute = s.paused || this.held; if (this.crashV !== null) { if (this.crashV !== this.crashV) this.crashV = q[0]; if (q[0] === this.crashV) mute = true; else this.crashV = null; }     // after a crash the rider is a rag doll and the bike state stands still
      q[9] = mute ? 1 : 0; this.sm = q[10];
      if (this.synth) for (let k = 0; k < q.length; k++) this.synth.in[k] = q[k]; else if (this.params) for (let k = 0; k < q.length; k++) if (q[k] !== this.sent[k]) { this.params[k].value = q[k]; this.sent[k] = q[k]; }
      const trim = this.held ? 0 : this.want === 'menu' ? 0.16 : 1; if (trim !== this.trimNow) { this.trimNow = trim; this._to(this.rideG.gain, trim * TRIM.ride, 0.15); this._to(this.rideLP.frequency, trim < 1 ? 1500 : 20000, 0.15); }        // behind the menu the demo ride is only hinted at
      if (Math.abs(this.sm - this.smSent) > 0.01 || (this.sm === 0 && this.smSent !== 0)) {
        this.smSent = this.sm; const r = this._rate(), t = this.ctx.currentTime + 0.004; if (this.track) this._tempo(r, t); for (const v of this.chan) if (v.tuned && v.end > t) { v.src.playbackRate.setTargetAtTime(v.tuned * r, t, GLIDE); v.end += (v.end - t) * 0.03; }                 // ringing rewards stay in tune
        this._to(this.slowLP.frequency, 20000 * Math.pow(0.17, this.sm), 0.06); this._to(this.airLP.frequency, 20000 * Math.pow(0.1, this.sm), 0.06);
        const on = this.sm > (this.slowOn ? 0.2 : 0.35); if (on !== this.slowOn) { this.slowOn = on; if (!mute && this.want !== 'menu') this._play(on ? 'slowIn' : 'slowOut', 1, 1, 0, true); }
      }
      if (this.cue && this.ctx.currentTime > this.cue - 0.03) this._toDrop();
      if (Math.abs(q[11] - this.avaSent) > 0.03) { this.avaSent = q[11]; this._to(this.room.gain, 1 - 0.38 * q[11], 0.4); }
    } catch (e) { this._oops(e); }
  }
  async _ride() {
    const c = this.ctx, w = this.opt.worklet;
    if (w !== false && c.audioWorklet && typeof AudioWorkletNode !== 'undefined') try {
      await c.audioWorklet.addModule(w || new URL('./rideSynth.js', import.meta.url).href); const n = new AudioWorkletNode(c, 'ride-synth', { numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [2] }); n.connect(this.rideIn); this.params = RIDE_PARAMS.map((p) => n.parameters.get(p)); this.node = n; return;
    } catch (e) { this._warn('worklet', 'riding sounds run on the main thread (' + (e.message || e) + ')'); }
    if (!c.createScriptProcessor || this.given) return; const s = new RideSynth(c.sampleRate), n = c.createScriptProcessor(2048, 0, 2); s.in[9] = 1; n.onaudioprocess = (e) => { const o = e.outputBuffer; s.process(o.getChannelData(0), o.getChannelData(1), o.length); }; n.connect(this.rideIn); this.synth = s; this.node = n;
  }

  // ---- one-shots ---------------------------------------------------------------------------------------------------------
  play(name, o) {
    if (!has(SFX, name)) { this._warn('sfx:' + name, `no sound called "${name}"`); return; } if (name === 'crash') this.crashV = NaN;
    if (!this.ready || (this.ctx.state !== 'running' && !this.given && performance.now() > this.grace)) return;                                  // the very first click may play while the context wakes up
    try { if (name === 'land') this._land(o || {}); else this._play(name, o?.gain ?? 1, o?.pitch ?? 1, o?.pan ?? 0, false, o?.take === undefined ? null : [o.take, o.take + 1]); } catch (e) { this._oops(e); }
  }
  prepare(...names) { try { for (const n of names) if (has(SFX, n) && SFX[n].ask) this._hurry(n); } catch (e) { this._oops(e); } }
  // pick: [from, to) = only these variants
  _play(name, gain, pitch, pan, layer = false, pick = null) {
    const d = SFX[name], bufs = this.bank.get(name), now = this.ctx.currentTime; if (!(gain > 0.001)) return;
    if (!bufs?.length) { this._hurry(name, d.or ? null : [name, gain, pitch, pan, layer, pick]); if (d.or) this._play(d.or, gain, pitch, pan, layer); return; }
    const since = now - (this.last.get(name) ?? -9); if (since < (d.gap ?? 0.03)) return; if (d.again && since < d.again[1]) { this._play(d.again[0], gain, pitch, pan, layer); return; } this.last.set(name, now);        // the rear wheel follows the front one through the same puddle
    let rate = clamp(+pitch || 1, 0.25, 4);
    if (d.key) rate = this._tuned(name, rate, now) * this._rate(); else rate *= semi((Math.random() * 2 - 1) * (d.vary ?? 0.7)) * (1 - 0.32 * this.sm);
    let set = pick ? bufs.filter((b) => b.take >= pick[0] && b.take < pick[1]) : bufs; if (!set.length) set = bufs; let k = Math.floor(Math.random() * set.length); if (set.length > 1 && set[k] === d.was) k = (k + 1) % set.length; const b = d.was = set[k];        // never the same take twice in a row
    let wait = 0; if (name === 'flow') { wait = RISE; if (this.track) { this.cue = this._beat(0.22); wait = this.cue - now; } this._play('flowUp', gain, RISE / wait, pan, true); }        // the chord strikes on the beat, together with the music
    this._voice(name, b, rate, gain * (d.key || d.vary === 0 ? 1 : 0.9 + 0.2 * Math.random()), clamp(+pan || 0, -1, 1), d.rev, this.sfxIn, d.max, d.key ? rate / this._rate() : 0, wait);
    if (d.duck && gain > 0.3) this._duck(d.duck); if (d.ends) for (const v of this.chan) if (d.ends.includes(v.name) && v.end > now && !v.cut) this._cut(v, 0.12);
    if (d.ground && !layer) { const g = GROUND[this.surface]; if (g) this._play(g, gain * d.ground, 1, pan, true); }
  }
  // The bike (three strengths), the ground, what lies on it, and how clean the landing was. Twice the speed is 5 dB more (below 5 m/s, for which everything in SFX is balanced, 3 dB)
  _land({ v = 6, grade = 'good', air = 0, surface = this.surface, water = 0, mud = 0, damp = 0, pan = 0 }) {
    v = clamp(+v || 0, 1.2, 13); damp = clamp(+damp || 0, 0, 1); const hard = v > 8.4, name = hard ? 'landHard' : v < 3.6 ? 'landSoft' : 'land', g = GROUND[surface], clean = SFX[name].clean, k = Math.pow(v / 5, v < 5 ? 0.55 : 0.8), lay = (n, a, pitch = 1) => this._play(n, k * a, pitch, pan, true);
    this._play(name, k * db(SFX.land.lv - SFX[name].lv), 1, pan, true, clean ? grade === 'perfect' ? [0, clean] : [clean, 99] : null); if (g) lay(g, water + mud > 0.25 ? 0.5 : 1 - 0.3 * damp);
    if (g === 'onDirt' || g === 'onGrass' || g === 'onSnow') { if (hard) lay('spray', 0.7, 0.9); } else { if (damp > 0.15 && water + mud <= 0.25) lay('onWet', 0.4 + 0.6 * damp); if (hard && (g === 'onRock' || g === 'onStone')) lay('pebbles', 0.45); }
    if (grade === 'sketchy') { lay('chain', 1.2); lay('tumble', 0.55 / k, 1.15); } else if (grade === 'perfect' && air > 0.6) this._play('landPerfect', clamp(0.35 + v / 9, 0.3, 1), 1, pan, true);
  }
  // Rewards follow the music: they start on its root, gears climb its scale
  _tuned(name, rate, now) {
    const T = TUNE[this.want] || TUNE.menu, n = Math.round(12 * Math.log2(rate)), P = T.climb;
    if (name === 'gear') { this.row = now - this.rowT < 1.25 ? this.row + 1 : 0; this.rowT = now; return semi(T.root + P[Math.min(P.length - 1, n > 0 ? n : this.row)]); }        // pitch 2^(n/12) = the n-th in a row
    let best = 0; if (n) for (const o of [-12, 0, 12]) for (const p of T.steps || STEPS) if (Math.abs(p + o - n) < Math.abs(best - n)) best = p + o; return semi(T.root + best);
  }
  _voice(name, buffer, rate, gain, pan, rev, bus, max = 3, tuned = 0, wait = 0) {
    const c = this.ctx, now = c.currentTime; let v = null, same = 0, live = 0, oldest = null, old = null;
    for (const x of this.chan) { if (x.end <= now) { if (!v) v = x; } else if (!x.cut) { live++; if (x.name === name) { same++; if (!oldest || x.t < oldest.t) oldest = x; } if (!x.name.startsWith('amb') && (!old || x.t < old.t)) old = x; } }
    if (same >= max) this._cut(oldest, 0.03); else if (live >= CHANNELS && old) this._cut(old, 0.03);                     // stolen voices fade, the new one takes another channel
    if (!v) { if (this.chan.length >= CHANNELS + SPARE) return null; v = { g: c.createGain(), p: c.createStereoPanner ? c.createStereoPanner() : c.createGain(), s: c.createGain(), src: null, end: 0, t: 0, name: '' }; v.g.connect(v.p); v.p.connect(v.s); v.s.connect(this.revIn); this.chan.push(v); }
    if (v.src) v.src.disconnect(); if (v.bus !== bus) { if (v.bus) v.p.disconnect(v.bus); v.p.connect(bus); v.bus = bus; }
    const s = c.createBufferSource(), at = now + wait, g = gain * (buffer.numberOfChannels === 1 && v.p.pan ? 1.414 : 1); s.buffer = buffer; s.playbackRate.value = rate; v.g.gain.cancelScheduledValues(0); v.g.gain.setValueAtTime(g, now); if (v.p.pan) v.p.pan.setValueAtTime(pan, now); v.s.gain.setValueAtTime(rev ? db(rev) : 0, now); s.connect(v.g); s.start(at);
    v.src = s; v.name = name; v.t = now; v.tuned = tuned; v.cut = false; v.end = at + buffer.duration / rate + 0.02; return v;
  }
  _cut(v, fade) { const t = this.ctx.currentTime; v.g.gain.cancelScheduledValues(t); v.g.gain.setTargetAtTime(0, t, fade / 3); try { v.src.stop(t + fade * 1.5); } catch { /* it has ended */ } v.end = t + fade * 1.5; v.cut = true; }

  // ---- ambience ----------------------------------------------------------------------------------------------------------
  setAmbience(id) { id = this._known('ambience', id, has(AMBIENCE, id)); if (id === this.ambWant) return; this.ambWant = id; if (this.ready) this._ambience(); }
  // What a place is made of: [kind, name, takes] for _bake()
  _parts(id) { const A = AMBIENCE[id], W = A.rain; return [['bed', id, 1], ['space', id, 1], ...[...new Set(W ? [...W.field, ...W.near.map((x) => x[0]), ...W.by, ...W.more] : [])].map((n) => ['rain', n, RAIN[n].n]), ...A.events.map((e, i) => ['event', id + ':' + i, e.n])]; }
  _ambience() {
    const id = this.ambWant, c = this.ctx, old = this.amb; this.amb = null; if (old) { old.g.gain.setTargetAtTime(0, c.currentTime, 0.5); for (const n of old.nodes) n.stop(c.currentTime + 2.5); for (const l of old.wet?.loops || []) l.s?.stop(c.currentTime + 2.5); }
    this._tidy(); if (!id) return; const A = AMBIENCE[id], amb = this.amb = { id, A, g: c.createGain(), nodes: [], ev: A.events.map((e, i) => ({ e, i, bufs: [], next: 0 })) };
    amb.g.gain.value = 0; amb.g.connect(this.ambIn); amb.dry = c.createGain(); amb.dry.connect(amb.g); if (A.rain) amb.wet = this._wet(amb, A.rain); const here = {
      bed: (b) => {
        const s = c.createBufferSource(), f = c.createBiquadFilter(), g = c.createGain(), [depth, lo, hi] = A.gust; s.buffer = b; s.loop = true; f.type = 'lowpass'; f.Q.value = 0.4; f.frequency.value = (lo + hi) / 2; g.gain.value = 1 - depth * 0.45; s.connect(f); f.connect(g); g.connect(amb.dry);
        for (const [hz, k] of [[0.071, 0.3], [0.113, 0.22]]) { const o = c.createOscillator(), a = c.createGain(), h = c.createGain(); o.frequency.value = hz; a.gain.value = depth * k; h.gain.value = (hi - lo) * k * 0.9; o.connect(a); a.connect(g.gain); o.connect(h); h.connect(f.frequency); o.start(); amb.nodes.push(o); }       // gusts that never repeat
        s.start(); amb.nodes.push(s); amb.g.gain.setTargetAtTime(1, c.currentTime, 0.8);
      },
      space: (n) => { const old = this.space; if (n === old) return; this.revIn.connect(n); n.connect(this.revG); this.space = n; if (old) setTimeout(() => { if (this.space !== old) try { this.revIn.disconnect(old); old.disconnect(); } catch { /* gone */ } }, 60); },
      rain: (b, n) => { (amb.wet.bufs[n] ||= []).push(b); },
      event: (b, n) => { const x = amb.ev[n.split(':')[1]]; if (!x.bufs.length) x.next = c.currentTime + 1 + Math.random() * x.e.every[0]; x.bufs.push(b); },
    };
    for (const [kind, name, n] of this._parts(id)) for (let v = 0; v < n; v++) this._bake(kind, name, v, (b) => { if (this.amb === amb) here[kind](b, name); });
  }
  // Before the first tap there is no audio context: then only the files are fetched and what needs none is made, and unlock() does the rest. The music that is wanted now is decoded first
  async load(music, place, chase = false) {
    try {
      music = this._known('music', music, TRACKS.includes(music)); place = this._known('ambience', place, has(AMBIENCE, place)); this.next = { music, place, chase }; this._tidy(); const wait = [], make = (kind, name, v) => wait.push(new Promise((ok) => this._bake(kind, name, v, ok)));
      if (place) for (const [kind, name, n] of this._parts(place)) if (kind !== 'space' || this.ready) for (let v = 0; v < n; v++) make(kind, name, v);
      if (music) { await this.discs.get(this.want)?.catch(() => {}); await (this.ready && !this.opt.lean ? this._disc(music) : this._files(music)); if (chase && this.next.music === music && this._band(music)) make('chase', this._band(music), 0); } await Promise.all(wait);
    } catch (e) { this._oops(e); }
  }
  // What neither the present place nor the next ride needs is given back, or not even made
  _tidy() {
    const N = this.next, K = new Set([this.want, N?.music].map((m) => `chase/${this._band(m)}/0`)); for (const p of new Set([this.ambWant, N?.place])) if (p) for (const [kind, name, n] of this._parts(p)) for (let v = 0; v < n; v++) K.add(`${kind}/${name}/${v}`);
    for (const k of this.kept.keys()) if (!K.has(k)) this.kept.delete(k); this.queue = this.queue.filter((j) => j.kind === 'sfx' || K.has(j.key));
  }
  // How hard it rains, 0..1, and what of it is near: { drip: how much falls from the eaves; tin, cloth, gutter: how close a tin roof, an awning, a downpipe is, 0..1; tinAt, clothAt, gutterAt: on which side, -1..1;
  // flash: number of the last lightning, wait: seconds until its thunder, power: 0..1 } (Rain.air in render/rain.js). To be called in every picture. What the rain falls on belongs to the place: `rain` in ambience.js
  setRain(k = 0, o = DRY) {
    const w = this.amb?.wet; if (!w) return; const c = this.ctx, t = c.currentTime; w.k = clamp(+k || 0, 0, 1); w.drip = o.drip || 0; if (o.flash !== w.flash) { if (w.flash >= 0 && o.flash > w.flash) this._fall(w, 'thunder', t + o.wait, 0.4 + 0.6 * o.power, 2, 0.85 + 0.25 * Math.random()); w.flash = o.flash; } if (t < w.due) return; w.due = t + 0.05; if (Math.abs(w.k - w.hush) > 0.02) { w.hush = w.k; this._to(this.amb.dry.gain, 1 - 0.7 * w.k, 0.5); }      // the rain covers the town and the forest
    w.met = 0.95 + 0.6 * clamp(this.q[0] / 12, 0, 1); /* (heard through tyres and music) */ for (const l of w.loops) {      // who rides faster meets more drops
      const v = w.met * l.level(w.k, o), b = w.bufs[l.n]?.[0], rate = l.rate * (1 - 0.32 * this.sm); if (v > 0.004) l.end = t + 1; if (!l.s) { if (!b || v <= 0.004) continue; const s = l.s = c.createBufferSource(); s.buffer = b; s.loop = true; s.playbackRate.value = l.now = rate; s.connect(l.g); s.start(t, l.from * b.duration); } else if (t > l.end) { l.s.stop(); l.s = null; continue; }
      if (Math.abs(v - l.v) > 0.01) { l.v = v; this._to(l.g.gain, v, 0.12); } if (l.at && l.p.pan) this._to(l.p.pan, o[l.at] || 0, 0.05); if (Math.abs(rate - l.now) > 0.01) { l.now = rate; this._to(l.s.playbackRate, rate, 0.06); }
    }
  }
  // Two loops of different length on each side, so that nothing comes back; light rain is made of drops one can tell apart, heavy rain of a carpet
  _wet(amb, W) {
    const c = this.ctx, side = (v) => { const p = c.createStereoPanner ? c.createStereoPanner() : c.createGain(); if (p.pan) p.pan.value = v; p.connect(amb.g); return p; }, w = { W, bufs: {}, side: [-0.9, -0.45, 0, 0.45, 0.9].map(side), loops: [], k: 0, met: 1, hush: 0, drip: 0, flash: -1, due: 0, next: [0, 0] };
    const loop = (n, p, rate, from, level, at) => { const g = c.createGain(); g.gain.value = 0; g.connect(p); w.loops.push({ n, g, p, rate, from, level, at, v: 0, now: rate, s: null, end: 0 }); }, few = (k) => 1.15 * Math.pow(clamp(k / 0.4, 0, 1), 0.75), many = (k) => 1.35 * clamp((k - 0.04) / 0.8, 0, 1);
    for (const [i, level] of [few, many].entries()) { loop(W.field[i], w.side[0], 1, 0, level); loop(W.field[i], w.side[4], 0.945, 0.46, level); } for (const n of W.by) loop(n, side(0), 1, 0, (k, o) => (o[n] || 0) * clamp(1.8 * k + (n === 'gutter' ? 0.6 * (o.drip || 0) : 0), 0, 1), n + 'At');
    return w;
  }
  _fall(w, name, at, gain, side, rate) { const B = w.bufs[name], c = this.ctx; if (!B) return; const s = c.createBufferSource(), g = c.createGain(); s.buffer = B[Math.floor(Math.random() * B.length)]; s.playbackRate.value = rate; g.gain.value = gain; s.connect(g); g.connect(w.side[side]); s.start(at); }
  // Single drops near the ear and from the eaves, for the next moments, each at its own time
  _drops(w, now) {
    const R = Math.random, slow = 1 - 0.32 * this.sm, L = w.W.near; for (const [i, rate] of [w.k > 0.01 ? 1.5 + 12 * w.k : 0, 2.6 * w.drip].entries()) {
      let t = Math.max(w.next[i], now + 0.02); if (rate) for (; t < now + 0.6; t -= Math.log(1 - R()) / (rate * (1 - 0.5 * this.sm))) {
        if (i) { this._fall(w, 'drip', t, (0.25 + 0.75 * R()) * Math.min(1, 0.4 + w.drip), R() < 0.75 ? Math.floor(2 * R()) : 3, (0.8 + 0.5 * R()) * slow); continue; }
        let u = R(), j = 0; while (j < L.length - 1 && (u -= L[j][1]) > 0) j++; this._fall(w, L[j][0], t, w.met * L[j][2] * (0.75 + 0.35 * w.k) * (0.25 + 0.75 * R() ** 2), L[j][0] === 'shell' ? 1 + Math.floor(3 * R()) : Math.floor(5 * R()), (0.85 + 0.35 * R()) * slow);
      } w.next[i] = t;
    }
  }
  _tick() {                                                          // four times a second: birds, bells, burners …
    try { const amb = this.amb, now = this.ctx.currentTime; if (!amb || this.held || this.ctx.state !== 'running' && !this.given) return; if (amb.wet) this._drops(amb.wet, now);
      for (const x of amb.ev) if (x.e.dry && amb.wet?.k > 0.2) x.next = now + 0.5 + Math.random() * x.e.every[0]; else if (x.bufs.length && now >= x.next) { const b = x.bufs[Math.floor(Math.random() * x.bufs.length)], w = x.e.wide ?? 0.5; x.next = now + b.duration + x.e.every[0] + Math.random() * (x.e.every[1] - x.e.every[0]); this._voice('amb' + x.i, b, semi(Math.random() * 1.6 - 0.8), 0.55 + 0.45 * Math.random(), (Math.random() * 2 - 1) * w, null, this.ambIn, 1); }
    } catch (e) { this._oops(e); }
  }

  // ---- graph -------------------------------------------------------------------------------------------------------------
  _graph() {
    const c = this.ctx, G = (v, to) => { const g = c.createGain(); g.gain.value = v; if (to) g.connect(to); return g; }, F = (type, f, q, to, gain = 0) => { const n = c.createBiquadFilter(); n.type = type; n.frequency.value = f; n.Q.value = q; n.gain.value = gain; n.connect(to); return n; };
    // what is quicker than the limiter is rounded off: straight up to 0.7, never above 0.86, which keeps the true peak below -1 dB
    const clip = c.createWaveShaper(), curve = new Float32Array(2049); for (let i = 0; i < 2049; i++) { const x = (i / 1024 - 1) * 2, a = Math.abs(x); curve[i] = Math.sign(x) * (a < 0.7 ? a : 0.7 + 0.16 * Math.tanh((a - 0.7) / 0.16)); } clip.curve = curve; clip.connect(c.destination);
    const pre = G(0.5, clip), lim = c.createDynamicsCompressor(); lim.threshold.value = -4.5; lim.knee.value = 3; lim.ratio.value = 14; lim.attack.value = 0.002; lim.release.value = 0.14; const make = G(1 / LIMITER_GAIN, pre); lim.connect(make);          // the limiter adds make-up gain by itself
    this.lim = lim; this.master = G(0, lim); this.musV = G(0, this.master); this.sfxV = G(0, this.master); this.fx = this.sfxV; this.airLP = F('lowpass', 20000, 0.5, this.fx);
    // music: slow motion and pause filters, ducking, and a small dent where tyres, wind and rewards live
    this.curtainG = G(1, this.musV); this.curtain = F('lowpass', 20000, 0.5, this.curtainG); this.slowLP = F('lowpass', 20000, 0.6, this.curtain); this.room = G(1, this.slowLP); this.duck = G(1, this.room); this.musIn = F('peaking', 2600, 0.7, this.duck, -1.5);
    this.rideG = G(TRIM.ride, this.fx); this.rideLP = F('lowpass', 20000, 0.5, this.rideG); this.rideIn = F('highpass', 78, 0.6, this.rideLP);                                                                     // leaves the bottom octave to kick and bass
    this.sfxIn = G(TRIM.sfx, this.fx); this.ambG = G(TRIM.amb, this.airLP); this.ambIn = G(1, this.ambG); this.revG = G(1, this.fx); this.revIn = G(1);
  }
  _to(p, v, tau) { const t = this.ctx.currentTime; if (!tau) { p.setValueAtTime(v, t); return; } p.setTargetAtTime(v, t, tau); }
  _listen() {
    if (this.given || typeof document === 'undefined') return; const c = this.ctx, wake = () => { if (c.state !== 'running' && !document.hidden) c.resume().catch(() => {}); };
    document.addEventListener('visibilitychange', () => { if (document.hidden) c.suspend().catch(() => {}); else wake(); }); for (const e of ['pointerdown', 'touchend', 'keydown']) window.addEventListener(e, wake, { passive: true, capture: true });              // iOS interrupts the context after calls
  }

  // ---- baking ------------------------------------------------------------------------------------------------------------
  _bakeAll() { const names = [...FIRST, ...Object.keys(SFX).filter((n) => !FIRST.includes(n) && !SFX[n].ask)]; for (let v = 0, m = Math.max(...names.map((n) => SFX[n].n)); v < m; v++) for (const n of names) if (v < SFX[n].n) this._make(n, v); }
  _make(n, v) { this._bake('sfx', n, v, (b) => { const l = this.bank.get(n) || [], w = this.wish; b.take = v; l.push(b); this.bank.set(n, l); if (w?.a[0] === n) { this.wish = null; if (this.ctx.currentTime - w.t < (SFX[n].ask || 0.1)) this._play(...w.a); } }); }
  // Somebody wants a sound that is not there yet: it comes next, and still plays if it is ready soon enough (a: the arguments of _play)
  _hurry(name, a = null) { if (a) this.wish = { a, t: this.ctx.currentTime }; if (SFX[name].ask && !this.bank.has(name)) { this.bank.set(name, []); for (let v = 0; v < SFX[name].n; v++) this._make(name, v); } const i = this.queue.findIndex((j) => j.kind === 'sfx' && j.name === name); if (i > 0) this.queue.unshift(...this.queue.splice(i, 1)); }
  // done(b): as soon as it is there. What belongs to a place or a chase is made once and stays while it is needed (_tidy); of an echo the finished node stays, because to build that one takes the main thread 10 ms and more
  _bake(kind, name, v, done) {
    const key = `${kind}/${name}/${v}`; if (kind !== 'sfx') {
      const k = this.kept.get(key); if (k) { if (k.b) done(k.b); else k.wait.push(done); return; } const n = { b: null, wait: [done] }; this.kept.set(key, n);
      done = (b) => { if (kind === 'space') { n.b = this.ctx.createConvolver(); n.b.normalize = false; n.b.buffer = b; } else n.b = b; for (const f of n.wait) f(n.b); };
    }
    const job = { id: ++this.jobId, key, kind, name, v, rate: rateFor(kind, name) || this.ctx.sampleRate, done };
    if (kind === 'sfx') this.queue.push(job); else { let i = 0; while (this.queue[i] && this.queue[i].kind !== 'sfx') i++; this.queue.splice(i, 0, job); }          // a new place comes before rarely used effects
    if (this.opt.worker && this.worker === null) this._startWorker(); this._pump();
  }
  _startWorker(blob = false) {                                       // directly, else through a blob (a sandboxed frame may not start a worker from a URL), else in idle time
    const next = () => { this.queue.unshift(...this.jobs.values()); this.jobs.clear(); this.out = 0; if (!blob) this._startWorker(true); else this.worker = false; this._pump(); };
    try { const url = new URL('./bake.js', import.meta.url).href, w = this.worker = new Worker(blob ? URL.createObjectURL(new Blob([`import ${JSON.stringify(url)};`], { type: 'text/javascript' })) : url, { type: 'module' }); w.onmessage = ({ data: { id, chs } }) => { this.out--; this._pump(); this._done(this.jobs.get(id), chs, () => this.jobs.delete(id)); };
      w.onerror = (e) => { e.preventDefault?.(); if (this.worker !== w) return; w.terminate(); next(); };
    } catch { next(); }
  }
  _idle(fn) { if (typeof requestIdleCallback === 'function') requestIdleCallback(fn, { timeout: 1200 }); else setTimeout(fn, 60); }
  _pump() {
    if (this.worker) { while (this.out < 2 && this.queue.length) { const j = this.queue.shift(); this.jobs.set(j.id, j); this.out++; this.worker.postMessage({ id: j.id, kind: j.kind, name: j.name, v: j.v, rate: j.rate }); } return; }
    if (this.pumping || !this.queue.length) return; this.pumping = true; this._idle(() => { const j = this.queue.shift(), end = () => { this.pumping = false; this._pump(); }; if (!j) { end(); return; } let chs = null; try { chs = bake(j.kind, j.name, j.v, j.rate); } catch (e) { this._oops(e); } this._done(j, chs, end); });
  }
  // The numbers go into the buffer in small portions with breaks between them: a rare sound that is made during the ride must not hold up a picture
  _done(job, chs, end = () => {}) {
    if (!job || !chs) { end(); return; } const n = chs[0].length; let b, c = 0, i = 0; try { b = new AudioBuffer({ numberOfChannels: chs.length, length: n, sampleRate: job.rate }); } catch { if (!this.ctx) { (this.later ||= []).push([job, chs]); end(); return; } b = this.ctx.createBuffer(chs.length, n, job.rate); }
    const go = () => { try { const t = performance.now(); do { b.copyToChannel(chs[c].subarray(i, i + PORTION), c, i); if ((i += PORTION) >= n) { i = 0; c++; } } while (c < chs.length && performance.now() - t < 0.3); if (c < chs.length) { setTimeout(go); return; } job.done(b); } catch (e) { this._oops(e); } end(); }; go();
  }

  // The name when it is known, else the one of a place that has everything
  _known(what, id, ok) { if (!id || ok) return id || null; this._warn(what + ':' + id, `no ${what} called "${id}", using ${SPARE_PLACE}`); return SPARE_PLACE; }
  _warn(key, text) { if (this.warned.has(key)) return; this.warned.add(key); console.warn('audio: ' + text); }
  _oops(e) { this._warn('error:' + (e?.message || e), String(e?.message || e)); }
}
const LIMITER_GAIN = 1.2545;                                           // measured in dev/audio.html (limiterGain): gain of the limiter for quiet signals
