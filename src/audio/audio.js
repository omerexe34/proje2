// AudioEngine: music, riding, one-shots, ambience. Everything except the music is synthesised while the game runs.
//
//   const audio = new AudioEngine({ base: 'assets/audio/' });
//   await audio.unlock();                 from a click, tap or key press
//   audio.setMusic('uludag'); audio.setAmbience('uludag');
//   audio.update(dt, { speed, grounded, wheelsDown, surface, pedaling, braking, skid, compression, airTime, paused, slowmo, avalanche, steps });
//                                         steps: depth of a stair tread in metres while riding down stairs, else 0 or missing
//   audio.play('gear');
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
import { AMBIENCE } from './ambience.js';
import { bake, rateOf, RATE, CHASE_RATE } from './bake.js';
import { CHASE } from './chase.js';
import { RideSynth, RIDE_PARAMS, SURFACES } from './rideSynth.js';

export const SOUNDS = Object.keys(SFX).filter((n) => !HIDDEN.includes(n));
export const TRACKS = ['menu', 'balat', 'uludag', 'kapadokya', 'kackar', 'erciyes', 'istanbul'];

// Rewards are written on D. root: semitones to the note of each track that carries a fifth and a ninth inside its scale;
// climb: the steps that collected gears take, in the mode of the track; steps: where a reward may be moved to (its fifth and
// ninth have to stay in the scale)
const PENTA = [0, 3, 5, 7, 10, 12, 15, 17, 19, 22, 24], STEPS = [0, 3, 5, 7, 10];
const TUNE = { menu: { root: 0, climb: PENTA }, balat: { root: 5, climb: [0, 2, 4, 7, 9, 12, 14, 16, 19, 21], steps: [0, 2, 5, 7, 9] }, uludag: { root: 2, climb: PENTA }, kapadokya: { root: 5, climb: [-5, -4, -1, 0, 2, 3, 5, 7, 8, 11, 12, 14, 15, 17], steps: [0, 5, 7] }, kackar: { root: -5, climb: PENTA }, erciyes: { root: -3, climb: PENTA }, istanbul: { root: 5, climb: [0, 3, 5, 7, 10, 12, 15, 17, 19] } };

const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
const db = (d) => Math.pow(10, d / 20), clamp = (x, a, b) => (x < a ? a : x > b ? b : x), loud = (v) => Math.pow(clamp(+v || 0, 0, 1), 1.6), semi = (n) => Math.pow(2, n / 12);
const TRIM = { master: db(2), music: db(1.5), ride: db(-9.8), sfx: 1, amb: db(8) };
const CHANNELS = 26, SPARE = 14;                                      // one-shot voices; the spare ones let stolen voices fade out
const SPARE_PLACE = 'balat';                                         // for maps that have no music or ambience of their own yet
const GLIDE = 0.05;                                                  // time constant of tempo changes
const FIRST = ['ui', 'uiBack', 'uiDeny', 'count', 'go', 'jump', 'preload', 'land', 'landSoft', 'onDirt', 'onRoad', 'gear', 'puddle', 'squelch', 'whoosh', 'landHard', 'landPerfect', 'trick', 'crash', 'bail', 'checkpoint'];     // baked first

export class AudioEngine {
  // base: folder of the music; resolve(file) may return another URL (bundled builds); context: use this AudioContext (tests);
  // worklet: URL of rideSynth.js, or false to synthesise on the main thread; worker: false bakes in idle time instead of a worker
  constructor({ base = 'assets/audio/', resolve = null, context = null, worklet = null, worker = true } = {}) {
    this.opt = { base, resolve, worklet, worker }; this.ctx = null; this.given = context; this.ready = false; this.vol = { master: 1, sfx: 1, music: 1 };
    this.want = null; this.fade = 1.5; this.token = 0; this.track = null; this.info = null; this.files = new Map(); this.fails = 0; this.cue = 0; this.intensity = 0; this.chase = 0; this.hunting = false; this.amb = null; this.ambWant = null; this.held = false; this.warned = new Set();
    this.bank = new Map(); this.jobs = new Map(); this.jobId = 0; this.queue = []; this.worker = null; this.chan = []; this.last = new Map(); this.row = 0; this.rowT = -9;
    this.q = new Float64Array(RIDE_PARAMS.length); this.sent = new Float64Array(RIDE_PARAMS.length).fill(NaN); this.beat = 0; this.grace = 0; this.surface = 'dirt'; this.sm = 0; this.smSent = 0; this.slowOn = false; this.crashV = null; this.avaSent = 0; this.trimNow = -1;
    try { if (typeof window !== 'undefined' && (window.AudioContext || window.webkitAudioContext || context)) this._idle(() => this._bakeAll()); } catch (e) { this._oops(e); }
  }

  // ---- life cycle --------------------------------------------------------------------------------------------------------
  async unlock() {
    try {
      if (!this.ctx) {
        const C = typeof window !== 'undefined' && (window.AudioContext || window.webkitAudioContext); if (!this.given && !C) return false;
        this.ctx = this.given || new C({ latencyHint: 'interactive' }); this._graph(); this._listen(); this.ready = true; this._volumes(); for (const [j, chs] of this.later || []) this._done(j, chs); this.later = null; if (this.held) this._hold(true); this._ride().catch((e) => this._oops(e)); if (this.want) this._music(); if (this.ambWant) this._ambience(); if (!this.given) this.timer = setInterval(() => this._tick(), 250);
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
  setMusic(id, { fade = 1.5 } = {}) { id = id || null; if (id && !TRACKS.includes(id)) { this._warn('music:' + id, `no music called "${id}", using ${SPARE_PLACE}`); id = SPARE_PLACE; } if (id === this.want && !(this.fails && !this.track)) return; this.fails = 0; this.want = id; this.fade = Math.max(0.02, fade); if (this.ready) this._music(); }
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
    const C = CHASE[t.id], v = this.chase, c = this.ctx; if (!C) return; if (!t.hunt) { const h = t.hunt = { buf: null, src: null }; this._bake('chase', t.id + ':' + 60 / t.T.bpm * t.T.beatsPerBar, 0, (b) => { if (this.track !== t) return; h.buf = b; if (this.chase) this._chase(t); }); }
    const h = t.hunt; if (!h.buf) return; this._mixStems(t, 0.3); if (!h.g) { h.g = [0, 1].map((k) => { const g = c.createGain(), p = c.createStereoPanner ? c.createStereoPanner() : c.createGain(); g.gain.value = 0; if (p.pan) p.pan.value = k ? 0.18 : -0.12; g.connect(p); p.connect(t.g); return g; }); }
    this._to(h.g[0].gain, clamp(v / 0.5, 0, 1), v ? 0.12 : 0.45); this._to(h.g[1].gain, clamp((v - 0.25) / 0.6, 0, 1), v ? 0.12 : 0.45);
    if (v && !h.src) this._hunt(t, c.currentTime + 0.03, 0, this._beat(0.05));                 // from then on it runs along, silent when nobody is there
  }
  // Starts the loop at time `at` where the track is then (or at `pos`), silent until `on`, so that it always comes in on a beat
  _hunt(t, at, pos, on) {
    const c = this.ctx, h = t.hunt, s = c.createBufferSource(), x = c.createGain(), split = c.createChannelSplitter(2); s.buffer = h.buf; s.loop = true; s.playbackRate.value = this._rate(); s.connect(x); x.connect(split); split.connect(h.g[0], 0); split.connect(h.g[1], 1);
    x.gain.setValueAtTime(0, c.currentTime); x.gain.setValueAtTime(0, Math.max(at, on - 0.004)); x.gain.linearRampToValueAtTime(1, Math.max(at, on - 0.004) + 0.008); s.start(at, (pos || this._pos(at)) % h.buf.duration); h.src = { s, x }; s.onended = () => { s.disconnect(); s.buffer = null; x.disconnect(); split.disconnect(); };
  }
  async _music() {
    const id = this.want, tok = ++this.token, fade = this.fade; clearTimeout(this.retry); if (!id) { this._stopTrack(fade); return; } if (this.track?.id === id) return;             // it is still playing
    let t = null; try { t = await this._load(id, tok); } catch (e) { this._warn('load:' + id, `music "${id}" could not be loaded (${e.message || e})`); }
    if (tok !== this.token) return;                                  // something else was asked for in the meantime
    try { this._stopTrack(fade); if (t) { this.fails = 0; this._startTrack(id, t, fade); } else if (!this.given && this.fails < 6) this.retry = setTimeout(() => { if (tok === this.token) this._music(); }, 2000 * Math.pow(2, this.fails++)); } catch (e) { this._oops(e); }       // the network may come back
  }
  _url(file) { return this.opt.resolve?.(file) || this.opt.base + file; }
  async _file(name) { let d = this.files.get(name); if (!d) { const r = await fetch(this._url(name)); if (!r.ok) throw new Error(name + ' ' + r.status); d = name.endsWith('.json') ? await r.json() : await r.arrayBuffer(); this.files.set(name, d); } return d; }       // compressed files stay in memory (1.5 MB per track)
  async _load(id, tok) {
    this.info = await this._file('music.json'); const T = this.info.tracks[id]; if (!T) throw new Error('not in music.json');
    const data = await Promise.all([this._file(T.a), this._file(T.b)]); if (!this.given) await new Promise((r) => setTimeout(r, 60)); if (tok !== this.token) return null;                // do not decode what nobody wants any more
    const [a, b] = await Promise.all(data.map((d) => this._decode(d.slice(0)))); return { T, a, b };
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
    if (!s) return; this.surface = s.surface || 'dirt'; if (!this.ready) return;
    try {
      const q = this.q; q[0] = +s.speed || 0; q[1] = s.grounded ? 1 : 0; q[2] = s.wheelsDown === undefined ? q[1] * 2 : +s.wheelsDown || 0; const i = SURFACES.indexOf(this.surface); q[3] = i < 0 ? 0 : i; if (i < 0) this._warn('surface:' + this.surface, `no surface called "${this.surface}", using dirt`); q[4] = s.pedaling ? 1 : 0; q[5] = clamp(+s.braking || 0, 0, 1); q[6] = clamp(+s.skid || 0, 0, 1); q[7] = clamp(+s.compression || 0, 0, 1.5); q[8] = +s.airTime || 0; q[10] = clamp(+s.slowmo || 0, 0, 1); q[11] = clamp(+s.avalanche || 0, 0, 1); q[12] = this.beat = (this.beat + 1) % 65536; q[13] = +s.steps || 0;
      let mute = s.paused || this.held; if (this.crashV !== null) { if (this.crashV !== this.crashV) this.crashV = q[0]; if (q[0] === this.crashV) mute = true; else this.crashV = null; }     // after a crash the rider is a rag doll and the bike state stands still
      q[9] = mute ? 1 : 0; this.sm = q[10];
      if (this.synth) for (let k = 0; k < q.length; k++) this.synth.in[k] = q[k]; else if (this.params) for (let k = 0; k < q.length; k++) if (q[k] !== this.sent[k]) { this.params[k].value = q[k]; this.sent[k] = q[k]; }
      const trim = this.held ? 0 : this.want === 'menu' ? 0.22 : 1; if (trim !== this.trimNow) { this.trimNow = trim; this._to(this.rideG.gain, trim * TRIM.ride, 0.15); this._to(this.rideLP.frequency, trim < 1 ? 1500 : 20000, 0.15); }        // behind the menu the demo ride is only hinted at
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
    try { this._play(name, o?.gain ?? 1, o?.pitch ?? 1, o?.pan ?? 0); } catch (e) { this._oops(e); }
  }
  _play(name, gain, pitch, pan, layer = false) {
    const d = SFX[name], bufs = this.bank.get(name), now = this.ctx.currentTime; if (!(gain > 0.001)) return;
    if (!bufs?.length) { this._hurry(name); return; }
    if (now - (this.last.get(name) ?? -9) < 0.03) return; this.last.set(name, now);
    let rate = clamp(+pitch || 1, 0.25, 4);
    if (d.key) rate = this._tuned(name, rate, now) * this._rate(); else rate *= semi((Math.random() * 2 - 1) * (d.vary ?? 0.7)) * (1 - 0.32 * this.sm);
    let k = Math.floor(Math.random() * bufs.length); if (bufs.length > 1 && bufs[k] === d.was) k = (k + 1) % bufs.length; d.was = bufs[k];        // never the same take twice in a row
    let wait = 0; if (name === 'flow') { wait = RISE; if (this.track) { this.cue = this._beat(0.22); wait = this.cue - now; } this._play('flowUp', gain, RISE / wait, pan, true); }        // the chord strikes on the beat, together with the music
    this._voice(name, bufs[k], rate, gain * (d.key || d.vary === 0 ? 1 : 0.9 + 0.2 * Math.random()), clamp(+pan || 0, -1, 1), d.rev, this.sfxIn, d.max, d.key ? rate / this._rate() : 0, wait);
    if (d.duck && gain > 0.3) this._duck(d.duck); if (layer) return;
    if (d.with) this._play(d.with[0], gain * d.with[1], 1, pan, true);
    if (name === 'land' || name === 'landHard' || name === 'landPerfect') { const g = GROUND[this.surface]; if (g) this._play(g, gain * (name === 'landHard' ? 1.25 : 0.8), 1, pan, true); if (name === 'landHard' && (g === 'onDirt' || g === 'onSnow')) this._play('spray', gain * 0.8, 0.85, pan, true); }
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
  setAmbience(id) { id = id || null; if (id && !has(AMBIENCE, id)) { this._warn('amb:' + id, `no ambience called "${id}", using ${SPARE_PLACE}`); id = SPARE_PLACE; } if (id === this.ambWant) return; this.ambWant = id; if (this.ready) this._ambience(); }
  _ambience() {
    const id = this.ambWant, c = this.ctx, old = this.amb; this.amb = null; if (old) { old.g.gain.setTargetAtTime(0, c.currentTime, 0.5); for (const n of old.nodes) n.stop(c.currentTime + 2.5); }
    this.queue = this.queue.filter((j) => j.kind === 'sfx' || j.kind === 'chase'); if (!id) return; const A = AMBIENCE[id], amb = this.amb = { id, A, g: c.createGain(), nodes: [], ev: A.events.map((e, i) => ({ e, i, bufs: [], next: 0 })) };
    amb.g.gain.value = 0; amb.g.connect(this.ambIn);
    this._bake('bed', id, 0, (b) => { if (this.amb !== amb) return; const s = c.createBufferSource(), f = c.createBiquadFilter(), g = c.createGain(), [depth, lo, hi] = A.gust; s.buffer = b; s.loop = true; f.type = 'lowpass'; f.Q.value = 0.4; f.frequency.value = (lo + hi) / 2; g.gain.value = 1 - depth * 0.45; s.connect(f); f.connect(g); g.connect(amb.g);
      for (const [hz, k] of [[0.071, 0.3], [0.113, 0.22]]) { const o = c.createOscillator(), a = c.createGain(), h = c.createGain(); o.frequency.value = hz; a.gain.value = depth * k; h.gain.value = (hi - lo) * k * 0.9; o.connect(a); a.connect(g.gain); o.connect(h); h.connect(f.frequency); o.start(); amb.nodes.push(o); }       // gusts that never repeat
      s.start(); amb.nodes.push(s); amb.g.gain.setTargetAtTime(1, c.currentTime, 0.8); });
    this._bake('space', id, 0, (b) => { if (this.amb !== amb) return; const old = this.space, n = c.createConvolver(); n.normalize = false; n.buffer = b; this.revIn.connect(n); n.connect(this.revG); this.space = n; if (old) setTimeout(() => { try { this.revIn.disconnect(old); old.disconnect(); } catch { /* gone */ } }, 60); });
    for (const x of amb.ev) for (let v = 0; v < x.e.n; v++) this._bake('event', id + ':' + x.i, v, (b) => { if (this.amb !== amb) return; if (!x.bufs.length) x.next = c.currentTime + 1 + Math.random() * x.e.every[0]; x.bufs.push(b); });
  }
  _tick() {                                                          // four times a second: birds, bells, burners …
    try { const amb = this.amb, now = this.ctx.currentTime; if (!amb || this.held || this.ctx.state !== 'running' && !this.given) return;
      for (const x of amb.ev) if (x.bufs.length && now >= x.next) { const b = x.bufs[Math.floor(Math.random() * x.bufs.length)], w = x.e.wide ?? 0.5; x.next = now + b.duration + x.e.every[0] + Math.random() * (x.e.every[1] - x.e.every[0]); this._voice('amb' + x.i, b, semi(Math.random() * 1.6 - 0.8), 0.55 + 0.45 * Math.random(), (Math.random() * 2 - 1) * w, null, this.ambIn, 1); }
    } catch (e) { this._oops(e); }
  }

  // ---- graph -------------------------------------------------------------------------------------------------------------
  _graph() {
    const c = this.ctx, G = (v, to) => { const g = c.createGain(); g.gain.value = v; if (to) g.connect(to); return g; }, F = (type, f, q, to, gain = 0) => { const n = c.createBiquadFilter(); n.type = type; n.frequency.value = f; n.Q.value = q; n.gain.value = gain; n.connect(to); return n; };
    const clip = c.createWaveShaper(), curve = new Float32Array(2049); for (let i = 0; i < 2049; i++) { const x = (i / 1024 - 1) * 2, a = Math.abs(x); curve[i] = Math.sign(x) * (a < 0.8 ? a : 0.8 + 0.18 * Math.tanh((a - 0.8) / 0.18)); } clip.curve = curve; clip.connect(c.destination);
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
  _bakeAll() { const names = [...FIRST, ...Object.keys(SFX).filter((n) => !FIRST.includes(n))]; for (let v = 0, m = Math.max(...names.map((n) => SFX[n].n)); v < m; v++) for (const n of names) if (v < SFX[n].n) this._bake('sfx', n, v, (b) => { const l = this.bank.get(n) || []; l.push(b); this.bank.set(n, l); }); }
  _hurry(name) { const i = this.queue.findIndex((j) => j.kind === 'sfx' && j.name === name); if (i > 0) this.queue.unshift(...this.queue.splice(i, 1)); }
  _bake(kind, name, v, done) {
    const job = { id: ++this.jobId, kind, name, v, rate: kind === 'space' ? this.ctx.sampleRate : kind === 'chase' ? CHASE_RATE : kind === 'sfx' ? rateOf(name) : RATE, done };
    if (kind === 'sfx') this.queue.push(job); else { let i = 0; while (this.queue[i] && this.queue[i].kind !== 'sfx') i++; this.queue.splice(i, 0, job); }          // a new place comes before rarely used effects
    if (this.opt.worker && this.worker === null) this._startWorker(); this._pump();
  }
  _startWorker(blob = false) {                                       // directly, else through a blob (a sandboxed frame may not start a worker from a URL), else in idle time
    const next = () => { this.queue.unshift(...this.jobs.values()); this.jobs.clear(); if (!blob) this._startWorker(true); else this.worker = false; this._pump(); };
    try { const url = new URL('./bake.js', import.meta.url).href, w = this.worker = new Worker(blob ? URL.createObjectURL(new Blob([`import ${JSON.stringify(url)};`], { type: 'text/javascript' })) : url, { type: 'module' }); w.onmessage = ({ data: { id, chs } }) => { const j = this.jobs.get(id); this.jobs.delete(id); this._pump(); if (j && chs) this._done(j, chs); };
      w.onerror = (e) => { e.preventDefault?.(); if (this.worker !== w) return; w.terminate(); next(); };
    } catch { next(); }
  }
  _idle(fn) { if (typeof requestIdleCallback === 'function') requestIdleCallback(fn, { timeout: 1200 }); else setTimeout(fn, 60); }
  _pump() {
    if (this.worker) { while (this.jobs.size < 2 && this.queue.length) { const j = this.queue.shift(); this.jobs.set(j.id, j); this.worker.postMessage({ id: j.id, kind: j.kind, name: j.name, v: j.v, rate: j.rate }); } return; }
    if (this.pumping || !this.queue.length) return; this.pumping = true; this._idle(() => { this.pumping = false; const j = this.queue.shift(); if (j) { let chs = null; try { chs = bake(j.kind, j.name, j.v, j.rate); } catch (e) { this._oops(e); } if (chs) this._done(j, chs); } this._pump(); });
  }
  _done(job, chs) { try { const o = { numberOfChannels: chs.length, length: chs[0].length, sampleRate: job.rate }; let b; try { b = new AudioBuffer(o); } catch { if (!this.ctx) { this.later = this.later || []; this.later.push([job, chs]); return; } b = this.ctx.createBuffer(o.numberOfChannels, o.length, o.sampleRate); } chs.forEach((x, i) => b.copyToChannel(x, i)); job.done(b); } catch (e) { this._oops(e); } }

  _warn(key, text) { if (this.warned.has(key)) return; this.warned.add(key); console.warn('audio: ' + text); }
  _oops(e) { this._warn('error:' + (e?.message || e), String(e?.message || e)); }
}
const LIMITER_GAIN = 1.2545;                                           // measured in dev/audio.html (limiterGain): gain of the limiter for quiet signals
