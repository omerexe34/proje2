// AudioEngine: music, riding, one-shots, ambience. Everything except the music is synthesised while the game runs.
//
//   const audio = new AudioEngine({ base: 'assets/audio/' });
//   await audio.unlock();                 from a click, tap or key press
//   audio.setMusic('uludag'); audio.setAmbience('uludag');
//   audio.update(dt, { speed, grounded, wheelsDown, surface, pedaling, braking, skid, compression, airTime, paused, slowmo, avalanche });
//   audio.play('gear');
//
// Signal flow:   ride synth ─ ride ─┐
//                one-shots ─ sfx ───┼─ effects volume ─┐
//                reverb, ambience ──┘                  ├─ master ─ limiter ─ out
//                stem a + stem b ─ brightness ─ duck ─ music volume ─┘
//
// Without sound (no Web Audio, blocked autoplay, missing files) every call is a harmless no-op.

import { SFX, HIDDEN, GROUND } from './sfx.js';
import { AMBIENCE } from './ambience.js';
import { bake, RATE } from './bake.js';
import { RideSynth, RIDE_PARAMS, SURFACES } from './rideSynth.js';

export const SOUNDS = Object.keys(SFX).filter((n) => !HIDDEN.includes(n));
export const TRACKS = ['menu', 'uludag', 'kapadokya', 'kackar', 'erciyes', 'istanbul'];

// Rewards are written on D. root: semitones to the note of each track that carries a fifth and a ninth inside its scale;
// climb: the steps that collected gears take, in the mode of the track
const PENTA = [0, 3, 5, 7, 10, 12, 15, 17, 19, 22, 24];
const TUNE = { menu: { root: 0, climb: PENTA }, uludag: { root: 2, climb: PENTA }, kapadokya: { root: 5, climb: [-5, -4, -1, 0, 2, 3, 5, 7, 8, 11, 12, 14, 15, 17] }, kackar: { root: -5, climb: PENTA }, erciyes: { root: -3, climb: PENTA }, istanbul: { root: 5, climb: [0, 3, 5, 7, 10, 12, 15, 17, 19] } };

const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
const db = (d) => Math.pow(10, d / 20), clamp = (x, a, b) => (x < a ? a : x > b ? b : x), loud = (v) => Math.pow(clamp(+v || 0, 0, 1), 1.6), semi = (n) => Math.pow(2, n / 12);
const TRIM = { master: db(2), music: db(1.5), ride: db(-11), sfx: 1, amb: db(8) };
const CHANNELS = 26;                                                 // one-shot voices
const FIRST = ['ui', 'uiBack', 'uiDeny', 'count', 'go', 'jump', 'preload', 'land', 'landSoft', 'gear', 'whoosh', 'landHard', 'landPerfect', 'trick', 'crash', 'bail', 'checkpoint'];     // baked first

export class AudioEngine {
  // base: folder of the music; resolve(file) may return another URL (bundled builds); context: use this AudioContext (tests);
  // worklet: URL of rideSynth.js, or false to synthesise on the main thread; worker: false bakes in idle time instead of a worker
  constructor({ base = 'assets/audio/', resolve = null, context = null, worklet = null, worker = true } = {}) {
    this.opt = { base, resolve, worklet, worker }; this.ctx = null; this.given = context; this.ready = false; this.vol = { master: 1, sfx: 1, music: 1 };
    this.want = null; this.fade = 1.5; this.token = 0; this.track = null; this.info = null; this.intensity = 0; this.amb = null; this.ambWant = null; this.held = false; this.warned = new Set();
    this.bank = new Map(); this.jobs = new Map(); this.jobId = 0; this.queue = []; this.worker = null; this.chan = []; this.last = new Map(); this.row = 0; this.rowT = -9;
    this.q = new Float64Array(RIDE_PARAMS.length); this.sent = new Float64Array(RIDE_PARAMS.length).fill(NaN); this.beat = 0; this.grace = 0; this.surface = 'dirt'; this.sm = 0; this.smSent = 0; this.crashV = null; this.avaSent = 0; this.trimNow = -1;
    try { if (typeof window !== 'undefined' && (window.AudioContext || window.webkitAudioContext || context)) this._idle(() => this._bakeAll()); } catch (e) { this._oops(e); }
  }

  // ---- life cycle --------------------------------------------------------------------------------------------------------
  async unlock() {
    try {
      if (!this.ctx) {
        const C = typeof window !== 'undefined' && (window.AudioContext || window.webkitAudioContext); if (!this.given && !C) return false;
        this.ctx = this.given || new C({ latencyHint: 'interactive' }); this._graph(); this._listen(); this.ready = true; this._volumes(); for (const [j, chs] of this.later || []) this._done(j, chs); this.later = null; this._ride().catch((e) => this._oops(e)); if (this.want) this._music(); if (this.ambWant) this._ambience(); if (!this.given) this.timer = setInterval(() => this._tick(), 250);
      }
      if (!this.given && this.ctx.state !== 'running') this.grace = performance.now() + 700, await Promise.race([this.ctx.resume(), new Promise((r) => setTimeout(r, 400))]);      // resume() can stay pending for ever when there was no real gesture
      return this.ctx.state === 'running';
    } catch (e) { this._oops(e); return false; }
  }
  // Pause screen: riding, ambience and running one-shots stop, the music goes on quietly behind a curtain, menu sounds still work.
  suspend() { if (this.held) return; this.held = true; if (!this.ready) return; try { const t = this.ctx.currentTime; this._to(this.rideG.gain, 0, 0.04); this._to(this.ambG.gain, 0, 0.15); this._to(this.curtain.frequency, 520, 0.12); this._to(this.curtainG.gain, 0.42, 0.12); this._to(this.revG.gain, 0, 0.1); this.trimNow = 0; for (const c of this.chan) if (c.src && c.end > t && !c.name.startsWith('ui')) this._cut(c, 0.06); } catch (e) { this._oops(e); } }
  resume() { if (!this.held) return; this.held = false; if (!this.ready) return; try { this._to(this.ambG.gain, TRIM.amb, 0.4); this._to(this.curtain.frequency, 20000, 0.15); this._to(this.curtainG.gain, 1, 0.15); this._to(this.revG.gain, 1, 0.1); this.trimNow = -1; if (!this.given && this.ctx.state !== 'running') this.ctx.resume().catch(() => {}); } catch (e) { this._oops(e); } }

  setVolumes({ master = this.vol.master, sfx = this.vol.sfx, music = this.vol.music } = {}) { this.vol = { master, sfx, music }; if (this.ready) try { this._volumes(); } catch (e) { this._oops(e); } }
  _volumes() { this._to(this.master.gain, loud(this.vol.master) * TRIM.master, 0.03); this._to(this.sfxV.gain, loud(this.vol.sfx), 0.03); this._to(this.musV.gain, loud(this.vol.music) * TRIM.music, 0.03); }

  // ---- music -------------------------------------------------------------------------------------------------------------
  setMusic(id, { fade = 1.5 } = {}) { id = id || null; if (id && !TRACKS.includes(id)) { this._warn('music:' + id, `no music called "${id}"`); return; } if (id === this.want) return; this.want = id; this.fade = Math.max(0.02, fade); if (this.ready) this._music(); }
  setIntensity(v) { v = clamp(+v || 0, 0, 1); if (Math.abs(v - this.intensity) < 0.004 && this.track) return; this.intensity = v; if (this.track) try { this._mixStems(this.track, 0.45); } catch (e) { this._oops(e); } }

  _mixStems(t, tau) {
    const v = this.intensity, u = clamp(v / 0.65, 0, 1), f = t.T.bFloor ?? 0.34, b = f + (1 - f) * u * u * (3 - 2 * u);
    this._to(t.gb.gain, b, tau); this._to(t.ga.gain, 1.06 - 0.06 * u, tau); this._to(t.tone.frequency, f > 0.8 ? 20000 : 6500 * Math.pow(20000 / 6500, Math.pow(u, 0.8)), tau);
  }
  async _music() {
    const id = this.want, tok = ++this.token, fade = this.fade; if (!id) { this._stopTrack(fade); return; }
    let t = null; try { t = await this._load(id); } catch (e) { this._warn('load:' + id, `music "${id}" could not be loaded (${e.message || e})`); }
    if (tok !== this.token) return;                                  // something else was asked for in the meantime
    try { this._stopTrack(fade); if (t) this._startTrack(id, t, fade); else this.want = null; } catch (e) { this._oops(e); }
  }
  _url(file) { return this.opt.resolve?.(file) || this.opt.base + file; }
  async _load(id) {
    if (!this.info) { const r = await fetch(this._url('music.json')); if (!r.ok) throw new Error('music.json ' + r.status); this.info = await r.json(); }
    const T = this.info.tracks[id]; if (!T) throw new Error('not in music.json');
    const [a, b] = await Promise.all([T.a, T.b].map(async (f) => { const r = await fetch(this._url(f)); if (!r.ok) throw new Error(f + ' ' + r.status); return this._decode(await r.arrayBuffer()); })); return { T, a, b };
  }
  _decode(data) { return new Promise((ok, no) => { const p = this.ctx.decodeAudioData(data, ok, no); if (p?.catch) p.catch(no); }); }
  _startTrack(id, { T, a, b }, fade) {
    const c = this.ctx, t = { id, T, g: c.createGain(), ga: c.createGain(), gb: c.createGain(), tone: c.createBiquadFilter(), src: [], at: c.currentTime + 0.06 };
    t.tone.type = 'lowpass'; t.tone.Q.value = 0.5; t.ga.connect(t.tone); t.gb.connect(t.tone); t.tone.connect(t.g); t.g.connect(this.musIn); this._mixStems(t, 0);
    for (const [buffer, g] of [[a, t.ga], [b, t.gb]]) { const s = c.createBufferSource(); s.buffer = buffer; s.loop = true; s.loopStart = T.start - 0.03; s.loopEnd = s.loopStart + T.length; s.playbackRate.value = this._rate(); s.connect(g); s.start(t.at, T.start); t.src.push(s); }
    t.g.gain.setValueAtTime(0.0001, c.currentTime); t.g.gain.setTargetAtTime(1, t.at, fade / 3.5); this.track = t;
  }
  _stopTrack(fade) {
    const t = this.track; if (!t) return; this.track = null; const now = this.ctx.currentTime; t.g.gain.cancelScheduledValues(now); t.g.gain.setTargetAtTime(0, now, fade / 3.5);
    for (const s of t.src) { s.stop(now + fade * 1.6 + 0.1); s.onended = () => { s.disconnect(); s.buffer = null; t.g.disconnect(); }; }
  }
  _rate() { return 1 - 0.16 * this.sm; }
  _duck(d) { const g = this.duck.gain, t = this.ctx.currentTime; g.cancelScheduledValues(t); g.setTargetAtTime(db(d[0]), t, 0.015); g.setTargetAtTime(1, t + 0.05 + d[1], d[2] / 3); }

  // ---- riding ------------------------------------------------------------------------------------------------------------
  update(dt, s) {
    if (!s) return; this.surface = s.surface || 'dirt'; if (!this.ready) return;
    try {
      const q = this.q; q[0] = +s.speed || 0; q[1] = s.grounded ? 1 : 0; q[2] = s.wheelsDown === undefined ? q[1] * 2 : +s.wheelsDown || 0; const i = SURFACES.indexOf(this.surface); q[3] = i < 0 ? 0 : i; if (i < 0) this._warn('surface:' + this.surface, `no surface called "${this.surface}", using dirt`); q[4] = s.pedaling ? 1 : 0; q[5] = clamp(+s.braking || 0, 0, 1); q[6] = clamp(+s.skid || 0, 0, 1); q[7] = clamp(+s.compression || 0, 0, 1.5); q[8] = +s.airTime || 0; q[10] = clamp(+s.slowmo || 0, 0, 1); q[11] = clamp(+s.avalanche || 0, 0, 1); q[12] = this.beat = (this.beat + 1) % 65536;
      let mute = s.paused || this.held; if (this.crashV !== null) { if (this.crashV !== this.crashV) this.crashV = q[0]; if (q[0] === this.crashV) mute = true; else this.crashV = null; }     // after a crash the rider is a rag doll and the bike state stands still
      q[9] = mute ? 1 : 0; this.sm = q[10];
      if (this.synth) for (let k = 0; k < q.length; k++) this.synth.in[k] = q[k]; else if (this.params) for (let k = 0; k < q.length; k++) if (q[k] !== this.sent[k]) { this.params[k].value = q[k]; this.sent[k] = q[k]; }
      const trim = this.held ? 0 : this.want === 'menu' ? 0.22 : 1; if (trim !== this.trimNow) { this.trimNow = trim; this._to(this.rideG.gain, trim * TRIM.ride, 0.15); this._to(this.rideLP.frequency, trim < 1 ? 1500 : 20000, 0.15); }        // behind the menu the demo ride is only hinted at
      if (Math.abs(this.sm - this.smSent) > 0.01 || (this.sm === 0 && this.smSent !== 0)) { this.smSent = this.sm; const r = this._rate(), t = this.ctx.currentTime; if (this.track) for (const x of this.track.src) x.playbackRate.setTargetAtTime(r, t, 0.05); this._to(this.slowLP.frequency, 20000 * Math.pow(0.055, this.sm), 0.06); this._to(this.sfxLP.frequency, 20000 * Math.pow(0.14, this.sm), 0.06); }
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
    if (d.key) rate = this._tuned(name, rate, now); else rate *= semi((Math.random() * 2 - 1) * (d.vary ?? 0.7)) * (1 - 0.32 * this.sm);
    let k = Math.floor(Math.random() * bufs.length); if (bufs.length > 1 && bufs[k] === d.was) k = (k + 1) % bufs.length; d.was = bufs[k];        // never the same take twice in a row
    this._voice(name, bufs[k], rate, gain * (d.key || d.vary === 0 ? 1 : 0.9 + 0.2 * Math.random()), clamp(+pan || 0, -1, 1), d.rev, this.sfxIn, d.max);
    if (d.duck && gain > 0.3) this._duck(d.duck); if (layer) return;
    if (d.with) this._play(d.with[0], gain * d.with[1], 1, pan, true);
    if (name === 'land' || name === 'landHard' || name === 'landPerfect') { const g = GROUND[this.surface]; if (g) this._play(g, gain * (name === 'landHard' ? 1.25 : 0.8), 1, pan, true); if (name === 'landHard' && (!g || g === 'onSnow')) this._play('spray', gain * 0.8, 0.85, pan, true); }
  }
  // Rewards follow the music: they start on its root, gears climb its scale
  _tuned(name, rate, now) {
    const T = TUNE[this.want] || TUNE.menu, n = Math.round(12 * Math.log2(rate)), P = T.climb;
    if (name === 'gear') { this.row = now - this.rowT < 1.25 ? this.row + 1 : 0; this.rowT = now; return semi(T.root + P[Math.min(P.length - 1, n > 0 ? n : this.row)]); }        // pitch 2^(n/12) = the n-th in a row
    let best = 0; if (n) for (const o of [-12, 0, 12]) for (const p of [0, 3, 5, 7, 10]) if (Math.abs(p + o - n) < Math.abs(best - n)) best = p + o; return semi(T.root + best);
  }
  _voice(name, buffer, rate, gain, pan, rev, bus, max = 3) {
    const c = this.ctx, now = c.currentTime; let v = null, same = 0, oldest = null, old = null;
    for (const x of this.chan) { if (x.end <= now) { if (!v) v = x; } else { if (x.name === name) { same++; if (!oldest || x.t < oldest.t) oldest = x; } if (!x.name.startsWith('amb') && (!old || x.t < old.t)) old = x; } }
    if (same >= max) { v = v || oldest; if (oldest !== v) this._cut(oldest, 0.03); } if (!v && this.chan.length < CHANNELS) { v = { g: c.createGain(), p: c.createStereoPanner ? c.createStereoPanner() : c.createGain(), s: c.createGain(), src: null, end: 0, t: 0, name: '' }; v.g.connect(v.p); v.p.connect(v.s); v.s.connect(this.revIn); this.chan.push(v); } v = v || old; if (!v) return null;
    if (v.src) { try { v.src.stop(now); } catch { /* it has ended */ } v.src.disconnect(); } if (v.bus !== bus) { if (v.bus) v.p.disconnect(v.bus); v.p.connect(bus); v.bus = bus; }
    const s = c.createBufferSource(); s.buffer = buffer; s.playbackRate.value = rate; v.g.gain.cancelScheduledValues(now); v.g.gain.setValueAtTime(gain * (buffer.numberOfChannels === 1 && v.p.pan ? 1.414 : 1), now); if (v.p.pan) v.p.pan.setValueAtTime(pan, now); v.s.gain.setValueAtTime(rev ? db(rev) : 0, now); s.connect(v.g); s.start(now); v.src = s; v.name = name; v.t = now; v.end = now + buffer.duration / rate + 0.02; return v;
  }
  _cut(v, fade) { const t = this.ctx.currentTime; v.g.gain.cancelScheduledValues(t); v.g.gain.setTargetAtTime(0, t, fade / 3); try { v.src.stop(t + fade * 1.5); } catch { /* it has ended */ } v.end = t + fade * 1.5; }

  // ---- ambience ----------------------------------------------------------------------------------------------------------
  setAmbience(id) { id = has(AMBIENCE, id || '') ? id : (id && this._warn('amb:' + id, `no ambience called "${id}"`), null); if (id === this.ambWant) return; this.ambWant = id; if (this.ready) this._ambience(); }
  _ambience() {
    const id = this.ambWant, c = this.ctx, old = this.amb; this.amb = null; if (old) { old.g.gain.setTargetAtTime(0, c.currentTime, 0.5); for (const n of old.nodes) n.stop(c.currentTime + 2.5); }
    if (!id) return; const A = AMBIENCE[id], amb = this.amb = { id, A, g: c.createGain(), nodes: [], ev: A.events.map((e, i) => ({ e, i, bufs: [], next: 0 })) };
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
    this.lim = lim; this.master = G(0, lim); this.musV = G(0, this.master); this.sfxV = G(0, this.master); this.sfxLP = F('lowpass', 20000, 0.5, this.sfxV); this.fx = this.sfxLP;
    // music: slow motion and pause filters, ducking, and a small dent where tyres, wind and rewards live
    this.curtainG = G(1, this.musV); this.curtain = F('lowpass', 20000, 0.5, this.curtainG); this.slowLP = F('lowpass', 20000, 0.6, this.curtain); this.room = G(1, this.slowLP); this.duck = G(1, this.room); this.musIn = F('peaking', 2600, 0.7, this.duck, -1.5);
    this.rideG = G(TRIM.ride, this.fx); this.rideLP = F('lowpass', 20000, 0.5, this.rideG); this.rideIn = F('highpass', 78, 0.6, this.rideLP);                                                                     // leaves the bottom octave to kick and bass
    this.sfxIn = G(TRIM.sfx, this.fx); this.ambG = G(TRIM.amb, this.fx); this.ambIn = G(1, this.ambG); this.revG = G(1, this.fx); this.revIn = G(1);
  }
  _to(p, v, tau) { const t = this.ctx.currentTime; if (!tau) { p.setValueAtTime(v, t); return; } p.setTargetAtTime(v, t, tau); }
  _listen() {
    if (this.given || typeof document === 'undefined') return; const c = this.ctx, wake = () => { if (c.state !== 'running' && !document.hidden) c.resume().catch(() => {}); };
    document.addEventListener('visibilitychange', () => { if (document.hidden) c.suspend().catch(() => {}); else wake(); }); for (const e of ['pointerdown', 'touchend', 'keydown']) window.addEventListener(e, wake, { passive: true, capture: true });              // iOS interrupts the context after calls
  }

  // ---- baking ------------------------------------------------------------------------------------------------------------
  _bakeAll() { const names = [...FIRST, ...Object.keys(SFX).filter((n) => !FIRST.includes(n))]; for (let v = 0; v < 4; v++) for (const n of names) if (v < SFX[n].n) this._bake('sfx', n, v, (b) => { const l = this.bank.get(n) || []; l.push(b); this.bank.set(n, l); }); }
  _hurry(name) { if (this.worker) return; const i = this.queue.findIndex((j) => j.kind === 'sfx' && j.name === name); if (i > 0) this.queue.unshift(...this.queue.splice(i, 1)); }
  _bake(kind, name, v, done) {
    const id = ++this.jobId, rate = kind === 'space' ? this.ctx.sampleRate : RATE, job = { id, kind, name, v, rate, done }; if (this.opt.worker && !this.worker && this.worker !== false) this._startWorker();
    if (this.worker) { this.jobs.set(id, job); this.worker.postMessage({ id, kind, name, v, rate }); } else { if (kind === 'sfx') this.queue.push(job); else this.queue.unshift(job); this._pump(); }
  }
  _startWorker(blob = false) {                                       // directly, else through a blob (a sandboxed frame may not start a worker from a URL), else in idle time
    const next = () => { if (!blob) { this._startWorker(true); return; } this.worker = false; this.queue.push(...this.jobs.values()); this.jobs.clear(); this._pump(); };
    try { const url = new URL('./bake.js', import.meta.url).href, w = this.worker = new Worker(blob ? URL.createObjectURL(new Blob([`import ${JSON.stringify(url)};`], { type: 'text/javascript' })) : url, { type: 'module' }); for (const { id, kind, name, v, rate } of this.jobs.values()) w.postMessage({ id, kind, name, v, rate }); w.onmessage = ({ data: { id, chs } }) => { const j = this.jobs.get(id); this.jobs.delete(id); if (j && chs) this._done(j, chs); };
      w.onerror = (e) => { e.preventDefault?.(); if (this.worker !== w) return; w.terminate(); next(); };
    } catch { next(); }
  }
  _idle(fn) { if (typeof requestIdleCallback === 'function') requestIdleCallback(fn, { timeout: 1200 }); else setTimeout(fn, 60); }
  _pump() { if (this.pumping || !this.queue.length) return; this.pumping = true; this._idle(() => { this.pumping = false; const j = this.queue.shift(); if (j) { let chs = null; try { chs = bake(j.kind, j.name, j.v, j.rate); } catch (e) { this._oops(e); } if (chs) this._done(j, chs); } this._pump(); }); }
  _done(job, chs) { try { const o = { numberOfChannels: chs.length, length: chs[0].length, sampleRate: job.rate }; let b; try { b = new AudioBuffer(o); } catch { if (!this.ctx) { this.later = this.later || []; this.later.push([job, chs]); return; } b = this.ctx.createBuffer(o.numberOfChannels, o.length, o.sampleRate); } chs.forEach((x, i) => b.copyToChannel(x, i)); job.done(b); } catch (e) { this._oops(e); } }

  _warn(key, text) { if (this.warned.has(key)) return; this.warned.add(key); console.warn('audio: ' + text); }
  _oops(e) { this._warn('error:' + (e?.message || e), String(e?.message || e)); }
}
const LIMITER_GAIN = 1.2545;                                           // measured in dev/audio.html (limiterGain): gain of the limiter for quiet signals
