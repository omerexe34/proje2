// All one-shot sounds, synthesised from scratch. Each entry of SFX renders into Float32Arrays, so this file has no Web Audio
// in it and can be tested in node. The engine turns the results into AudioBuffers in idle time.
//
//   SFX[name] = { fn(sr, r, variant) -> Float32Array | [L, R],  n: variants,  lv: loudness target (dB, K-weighted, loudest 60 ms),
//                 max: simultaneous voices,  key: true = written on D, transposed to the key of the music,
//                 rev: reverb send in dB,  duck: [dB, hold s, release s] for the music,  vary: random detune in semitones,
//                 with: [name, gain] another sound played on top,  rate: sample rate if not 48 kHz (voices need no more than 32) }

import { TAU, mtof, noise, filt, mul, shape, add, drive, peak, norm, perc, curve, fades, modal, osc, burst, wander, room, fdn, panTo, coef, clamp } from './dsp.js';
import { dayiHey, dayiGrumble, dayiYell, teyzeShout, bark, pant } from './voice.js';

const buf = (sr, s) => new Float32Array(Math.ceil(sr * s));
const D4 = 62, note = (semi) => mtof(D4 + semi);                    // musical sounds are written relative to D4

// ---- building blocks ---------------------------------------------------------------------------------------------------------
function thump(o, sr, at, f0, f1, t60, g = 1, tau = 0.03) { return osc(o, sr, 'sin', (t) => f1 + (f0 - f1) * Math.exp(-t / tau), (t) => g * Math.min(1, t / 0.0015) * Math.exp(-6.9 * t / t60), at, t60 * 1.2, 0.02); }
// Shower of tiny ringing pieces: gravel, shards, splinters. n pieces inside dur seconds, denser at the beginning.
function pieces(o, sr, r, { at = 0, dur = 0.3, n = 30, f = [1500, 5000], ms = [2, 6], g = 1, bias = 2, fall = 1.2 }) {
  for (let i = 0; i < n; i++) {
    const u = Math.pow(r(), bias), a = Math.pow(1 - u, fall) * (0.15 + 0.85 * r() * r()) * g, fr = f[0] * Math.pow(f[1] / f[0], r());
    modal(o, sr, [fr, fr * r.range(1.5, 2.3)], [a, a * 0.4], r.range(ms[0], ms[1]) * 0.001 * 3, at + u * dur);
  }
  return o;
}
function chainHit(o, sr, r, at, g) { const d = r.range(0.94, 1.07); modal(o, sr, [1180 * d, 2130 * d, 3420 * d, 5200 * d, 7900 * d], [0.5, 0.7, 0.8, 0.5, 0.3], [0.05, 0.045, 0.035, 0.028, 0.018], at, g * 0.4); burst(o, sr, r, { at, dur: 0.02, f: 4800, q: 0.8, gain: g * 0.35, t60: 0.014 }); return o; }
function chainRattle(o, sr, r, at, n, span, g) { for (let i = 0; i < n; i++) { const u = i / n; chainHit(o, sr, r, at + u * span + r.range(0, span / n * 0.7), g * (1 - 0.65 * u) * r.range(0.5, 1)); } return o; }
// One tyre meeting the ground: carcass thud, the hollow knock of the air inside, a slap of rubber. Small speakers live from the last two.
function tyre(o, sr, r, at, g, f = 1, slap = 1) {
  thump(o, sr, at, 168 * f, 70 * f, 0.14, 0.62 * g, 0.02); modal(o, sr, [236 * f, 371 * f, 552 * f, 830 * f, 1260 * f], [0.5, 0.46, 0.4, 0.3, 0.18], [0.085, 0.06, 0.046, 0.034, 0.024], at, g);
  burst(o, sr, r, { at, dur: 0.075, f: 640 * f, q: 0.6, gain: 1.9 * g, t60: 0.055 }); burst(o, sr, r, { at, dur: 0.04, f: 1900 * f, q: 0.6, gain: 1.5 * g * slap, t60: 0.026 }); return o;
}
// Struck tube: handlebar, frame, wheel
function tube(o, sr, r, at, f, g, t60 = 0.4) { const k = [1, 2.756, 5.404, 8.933, 1.47, 3.9, 6.7]; modal(o, sr, k.map((x) => f * x * r.range(0.985, 1.015)), [0.8, 1, 0.7, 0.4, 0.35, 0.5, 0.35], k.map((x) => t60 * Math.pow(x, -0.62) * r.range(0.7, 1.2)), at, g * 0.4); burst(o, sr, r, { at, dur: 0.012, f: 3800, q: 0.6, gain: g * 0.4, t60: 0.009 }); return o; }
// Bright mallet instrument, the common voice of all rewards. Two slightly detuned copies make it wide.
function bell(L, R, sr, semi, at, g, t60 = 0.9, hard = 1, pan = 0) {
  const f = note(semi), a = (pan + 1) * Math.PI / 4;
  for (const [o, d, gg] of [[L, 0.9993, Math.cos(a) * 1.41], [R, 1.0007, Math.sin(a) * 1.41]]) modal(o, sr, [f * d, f * 2.003 * d, f * 3.01 * d, f * 4.17 * d, f * 5.43 * d, f * 8.2 * d], [0.8, 0.26, 0.11, 0.14 * hard, 0.10 * hard, 0.05 * hard], [t60, t60 * 0.62, t60 * 0.45, t60 * 0.2, t60 * 0.14, 0.05], at, g * gg * 0.5);
}
// Detuned saws through a moving low-pass: stabs, brass, pads
function saws(L, R, sr, semis, at, dur, g, { det = 0.11, voices = 4, cut = () => 3000, amp = null, q = 0.8, r, wave = 'saw' }) {
  const n = Math.ceil(dur * sr), l = new Float32Array(n), rr = new Float32Array(n);
  for (const s of semis) for (let i = 0; i < voices; i++) { const u = voices > 1 ? i / (voices - 1) * 2 - 1 : 0, f = note(s + u * det + r.range(-0.02, 0.02)); osc(i & 1 ? rr : l, sr, wave, f, 0.5 / Math.sqrt(voices * semis.length), 0, dur, r()); }
  for (const x of [l, rr]) { filt(x, 'lp', cut, q, sr); shape(x, amp || perc(0.005, dur), sr); fades(x, sr, 0.001, 0.02); }
  const x = 0.25; add(L, l, Math.round(at * sr), g); add(R, rr, Math.round(at * sr), g); add(L, rr, Math.round(at * sr), g * x); add(R, l, Math.round(at * sr), g * x);
}
const duo = (sr, s) => [buf(sr, s), buf(sr, s)];
// Renders one layer on its own and places it in the stereo field
function put(L, R, sr, p, at, len, fn) { const o = buf(sr, len); fn(o); fades(o, sr, 0.0003, 0.02); panTo(L, R, o, p, Math.round(at * sr)); }
// Loose ground thrown up on both sides: air, grit and single stones
function grit(L, R, sr, r, at, g, { dur = 0.4, n = 34, f = [900, 4600], hiss = 2600 } = {}) {
  for (const o of [L, R]) { burst(o, sr, r, { at, dur, f: curve([[0, hiss * 1.3], [dur, hiss * 0.65]]), q: 0.5, gain: 0.5 * g, a: 0.004, t60: dur * 0.8 }); pieces(o, sr, r, { at: at + 0.004, dur: dur * 1.2, n, f, ms: [1.2, 4.2], g: 0.42 * g, bias: 1.7 }); }
}
const wet = (L, R, sr, w, opt) => { const m = new Float32Array(L.length); for (let i = 0; i < m.length; i++) m[i] = (L[i] + R[i]) * 0.5; const [a, b] = fdn(m, sr, { tail: 0, ...opt }); add(L, a, 0, w); add(R, b, 0, w); return [L, R]; };
const tailOff = (x, sr, s) => { for (const c of Array.isArray(x) ? x : [x]) fades(c, sr, 0.0005, s); return x; };

// Vocal tract for crowds, cats and sheep: source through moving formants. F: list of [freq(t), q, gain]
function tract(src, sr, F) { const o = new Float32Array(src.length); for (const [f, q, g] of F) { const x = src.slice(); filt(x, 'bp', f, q, sr); add(o, x, 0, g); } return o; }

// ---- riding ------------------------------------------------------------------------------------------------------------------
// Take-off: the tyres snap off the lip, the rider's clothes catch the air, the chain hops once
const jump = (sr, r) => { const [L, R] = duo(sr, 0.5), k = r.range(0.88, 1.14);
  put(L, R, sr, 0, 0, 0.16, (o) => { thump(o, sr, 0, 190 * k, 92, 0.09, 0.5, 0.018); burst(o, sr, r, { dur: 0.05, f: 820 * k, q: 0.8, gain: 1.1, t60: 0.034 }); modal(o, sr, [410 * k, 655 * k, 990 * k], [0.3, 0.22, 0.12], [0.05, 0.036, 0.026]); });
  for (const o of [L, R]) { const q = r.range(0.92, 1.1) * k;
    burst(o, sr, r, { dur: 0.2, f: curve([[0, 620 * q], [0.1, 2000 * q], [0.2, 2700 * q]]), q: 1.2, gain: 0.95, env: curve([[0, 0], [0.018, 1], [0.08, 0.6], [0.2, 0]]) });
    burst(o, sr, r, { at: 0.04, dur: 0.42, f: curve([[0, 420 * q], [0.2, 1350 * q], [0.42, 900 * q]]), q: 0.9, gain: 0.72, env: curve([[0, 0], [r.range(0.08, 0.13), 1], [0.42, 0]]) }); }
  put(L, R, sr, -0.3, r.range(0.03, 0.07), 0.3, (o) => { chainRattle(o, sr, r, 0, r() < 0.5 ? 2 : 4, r.range(0.08, 0.15), 0.4); tube(o, sr, r, 0.004, r.range(390, 470), 0.1, 0.07); }); grit(L, R, sr, r, 0, 0.22, { dur: 0.16, n: 10 }); return tailOff([L, R], sr, 0.05); };
// The rider sinks in: a groan of rubber, oil in the dampers
const preload = (sr, r) => { const [L, R] = duo(sr, 0.32), k = r.range(0.9, 1.14);
  for (const o of [L, R]) { burst(o, sr, r, { dur: 0.27, f: curve([[0, 1700 * k], [0.2, 640 * k]]), q: 1.5, gain: 0.9, env: curve([[0, 0], [0.04, 1], [0.13, 0.6], [0.27, 0]]) }); burst(o, sr, r, { dur: 0.2, f: 3300 * k, q: 1.0, gain: 0.34, env: curve([[0, 0], [0.03, 1], [0.2, 0]]) }); }
  put(L, R, sr, 0, 0, 0.26, (o) => { osc(o, sr, 'sin', curve([[0, 138 * k], [0.2, 84 * k]]), curve([[0, 0], [0.04, 0.11], [0.2, 0]]), 0, 0.22); osc(o, sr, 'tri', (t) => (330 - 520 * t) * k * (1 + 0.05 * Math.sin(TAU * 31 * t)), curve([[0, 0], [0.05, 0.13], [0.17, 0]]), 0.01, 0.19); modal(o, sr, [640 * k, 1170 * k], [0.2, 0.13], 0.03, 0.012); }); return tailOff([L, R], sr, 0.04); };
// Both wheels come down a moment apart, rear left, front right. gap s, f pitch, slap rubber, stroke dampers, parts chain and frame, clack bottoming out
function touch(L, R, sr, r, { gap, f, body, slap, stroke, parts, clack = 0, len = 0.2 }) {
  const w = r() < 0.6 ? -0.28 : 0.28, d2 = gap + 0.012;
  put(L, R, sr, w, 0, 0.32, (o) => tyre(o, sr, r, 0, body, f, slap)); put(L, R, sr, -w, gap, 0.32, (o) => tyre(o, sr, r, 0, body * r.range(0.6, 0.85), f * r.range(0.86, 1.02), slap * r.range(0.8, 1.2)));
  for (const o of [L, R]) burst(o, sr, r, { at: 0.004, dur: len * 1.15, f: curve([[0, 1750 * f], [len, 560 * f]]), q: 1.0, gain: 1.15 * stroke, env: curve([[0, 0], [0.012, 1], [len * 0.35, 0.55], [len * 1.15, 0]]) });
  if (clack) put(L, R, sr, w * 0.5, 0.026, 0.4, (o) => { modal(o, sr, [262, 418, 655, 1010, 1540, 2350, 3300].map((x) => x * r.range(0.95, 1.05)), [0.4, 0.55, 0.6, 0.5, 0.42, 0.3, 0.18], [0.12, 0.1, 0.085, 0.07, 0.05, 0.038, 0.026], 0, 0.62 * clack); burst(o, sr, r, { dur: 0.05, f: 1700, q: 0.6, gain: 1.1 * clack, t60: 0.032 }); });       // fork and shock run out of travel
  put(L, R, sr, -0.4, d2, 0.6, (o) => { chainRattle(o, sr, r, 0, 2 + Math.floor(r() * 5), r.range(0.09, 0.2), 0.6 * parts); tube(o, sr, r, 0.002, r.range(250, 330), 0.2 * parts, 0.16); });
}
const land = (sr, r) => { const [L, R] = duo(sr, 0.75); touch(L, R, sr, r, { gap: r.range(0.014, 0.055), f: r.range(0.94, 1.16), body: 0.8, slap: r.range(0.8, 1.3), stroke: r.range(0.3, 0.6), parts: r.range(0.35, 0.9), len: r.range(0.16, 0.24) }); for (const o of [L, R]) drive(o, 1.15); return tailOff([L, R], sr, 0.1); };
const landHard = (sr, r) => { const [L, R] = duo(sr, 1.15); touch(L, R, sr, r, { gap: r.range(0.008, 0.024), f: r.range(0.8, 0.94), body: 1.0, slap: r.range(1.2, 1.7), stroke: r.range(0.7, 1.1), parts: r.range(0.9, 1.5), clack: r.range(0.8, 1.2), len: 0.3 });
  put(L, R, sr, 0, 0, 0.6, (o) => { thump(o, sr, 0, 135, 52, 0.3, 0.6, 0.035); burst(o, sr, r, { dur: 0.1, type: 'lp', f: 1500, gain: 1.6, t60: 0.075 }); }); for (const o of [L, R]) drive(o, 1.25); return tailOff([L, R], sr, 0.14); };
const landSoft = (sr, r) => { const [L, R] = duo(sr, 0.6); touch(L, R, sr, r, { gap: r.range(0.02, 0.04), f: r.range(1.0, 1.14), body: 0.6, slap: 0.55, stroke: 0.75, parts: 0.25, len: 0.3 }); return tailOff([L, R], sr, 0.1); };
// What the ground adds to a landing. Loose earth flies up on both sides …
const onDirt = (sr, r) => { const [L, R] = duo(sr, 0.8); grit(L, R, sr, r, 0.003, 1, { dur: r.range(0.28, 0.5), n: Math.round(r.range(34, 56)), hiss: r.range(2300, 3000) }); return tailOff([L, R], sr, 0.1); };
// … a road only slaps back, and the rubber chirps while the wheels catch up with it …
const onRoad = (sr, r) => { const [L, R] = duo(sr, 0.42), k = r.range(0.9, 1.12), f = r.range(840, 1060), len = r.range(0.05, 0.085);
  for (const [at, p, g] of [[0, -0.3, 1], [r.range(0.016, 0.042), 0.3, 0.75]]) put(L, R, sr, p, at, 0.2, (o) => { modal(o, sr, [318 * k, 560 * k, 905 * k, 1480 * k], [0.5, 0.6, 0.5, 0.3], [0.045, 0.032, 0.024, 0.016], 0, 0.75 * g); burst(o, sr, r, { dur: 0.05, f: 1500 * k, q: 0.5, gain: 1.4 * g, t60: 0.032 });
    const c = buf(sr, len + 0.03), w = wander(c.length, sr, 160, r); let i = 0; osc(c, sr, 'saw', (t) => f * (1.1 - 0.28 * t / len) * (1 + 0.10 * w[Math.min(c.length - 1, i++)]), (t) => 0.55 * g * Math.min(1, t / 0.006) * clamp((len - t) / 0.025, 0, 1), 0, len); for (let j = 0; j < c.length; j++) c[j] *= 0.55 + 0.9 * Math.abs(w[j]); filt(c, 'bp', 1900, 0.7, sr); add(o, c, Math.round(0.006 * sr)); });
  return tailOff([L, R], sr, 0.05); };
// … and a tiled roof clatters
const onTile = (sr, r) => { const [L, R] = duo(sr, 0.75), clink = (at, f, g, p) => put(L, R, sr, p, at, 0.16, (o) => { modal(o, sr, [f, f * 2.32, f * 4.18, f * 6.3].map((x) => x * r.range(0.98, 1.02)), [0.8, 0.6, 0.35, 0.16], [0.085, 0.05, 0.03, 0.017], 0, 0.7 * g); burst(o, sr, r, { dur: 0.01, f: 4200, q: 0.7, gain: 0.5 * g, t60: 0.007 }); });
  for (const [at, p] of [[0, -0.35], [r.range(0.02, 0.045), 0.35]]) { for (let i = 0; i < 3; i++) clink(at + i * r.range(0.003, 0.009), r.range(560, 1250), r.range(0.6, 1), p + r.range(-0.2, 0.2)); put(L, R, sr, p, at, 0.3, (o) => modal(o, sr, [148, 231, 392], [0.7, 0.6, 0.35], [0.13, 0.09, 0.06], 0, 0.5)); }
  const n = 7 + Math.floor(r() * 5); let t = 0.07; for (let i = 0; i < n; i++) { clink(t, r.range(800, 2100), 0.62 * Math.pow(1 - i / (n + 1), 1.4) * r.range(0.5, 1), r.range(-0.8, 0.8)); t += r.range(0.018, 0.055); } return tailOff([L, R], sr, 0.08); };
// Planks boom, stones crack, snow crunches, steel rings
const onWood = (sr, r) => { const [L, R] = duo(sr, 0.55), k = r.range(0.92, 1.1);
  for (const [at, f, g, p] of [[0, 134 * k, 1, -0.3], [r.range(0.02, 0.04), 121 * k, 0.8, 0.3]]) put(L, R, sr, p, at, 0.4, (o) => { modal(o, sr, [f, f * 1.63, f * 2.41, f * 3.52, f * 5.1, f * 7.3], [0.8, 0.9, 0.85, 0.6, 0.4, 0.22], [0.2, 0.14, 0.1, 0.065, 0.04, 0.025], 0, g * 0.6); burst(o, sr, r, { dur: 0.04, f: 1300, q: 0.6, gain: 0.8 * g, t60: 0.03 }); });
  for (let i = 0; i < 5; i++) put(L, R, sr, r.range(-0.7, 0.7), 0.06 + i * r.range(0.025, 0.05), 0.12, (o) => modal(o, sr, [r.range(260, 560), r.range(620, 1100), r.range(1300, 1900)], [0.4, 0.3, 0.12], [0.06, 0.04, 0.02], 0, 0.42 * (1 - i * 0.16))); return tailOff([L, R], sr, 0.06); };
const onRock = (sr, r) => { const [L, R] = duo(sr, 0.5), k = r.range(0.9, 1.12); for (const [at, p] of [[0, -0.3], [r.range(0.018, 0.036), 0.3]]) put(L, R, sr, p, at, 0.1, (o) => { modal(o, sr, [710 * k, 1240 * k, 2080 * k, 3350 * k], [0.6, 0.7, 0.5, 0.3], [0.035, 0.028, 0.02, 0.012], 0, 0.8); burst(o, sr, r, { dur: 0.03, type: 'hp', f: 1400, gain: 0.7, t60: 0.02 }); }); for (const o of [L, R]) pieces(o, sr, r, { at: 0.02, dur: 0.38, n: 15, f: [900, 3600], ms: [3, 9], g: 0.46 }); return tailOff([L, R], sr, 0.06); };
const onSnow = (sr, r) => { const [L, R] = duo(sr, 0.65); for (const o of [L, R]) { burst(o, sr, r, { dur: 0.2, type: 'lp', f: curve([[0, 1900], [0.2, 420]]), gain: 1, t60: 0.17 }); burst(o, sr, r, { at: 0.01, dur: 0.55, f: 3300 * r.range(0.9, 1.1), q: 0.5, gain: 0.45, a: 0.02, t60: 0.5 }); pieces(o, sr, r, { at: 0.005, dur: 0.32, n: 45, f: [1200, 2600], ms: [2, 4], g: 0.45 }); } return tailOff([L, R], sr, 0.08); };
const onMetal = (sr, r) => { const [L, R] = duo(sr, 0.95), k = r.range(0.94, 1.08); for (const [at, p] of [[0, -0.3], [r.range(0.024, 0.04), 0.3]]) put(L, R, sr, p, at, 0.7, (o) => { modal(o, sr, [186, 304, 447, 760, 1190, 1840, 2650].map((f) => f * k * r.range(0.99, 1.01)), [0.4, 0.7, 0.7, 0.8, 0.65, 0.45, 0.28], [0.5, 0.42, 0.36, 0.28, 0.2, 0.13, 0.08], 0, 0.5); burst(o, sr, r, { dur: 0.02, f: 2600, q: 0.6, gain: 0.5, t60: 0.014 }); });
  for (let i = 0; i < 5; i++) put(L, R, sr, r.range(-0.7, 0.7), 0.06 + i * r.range(0.035, 0.05), 0.14, (o) => modal(o, sr, [r.range(600, 900), r.range(1500, 2300)], [0.4, 0.3], [0.08, 0.05], 0, 0.34 * (1 - i * 0.17))); return tailOff([L, R], sr, 0.1); };
const perfectChime = (sr, r) => { const L = buf(sr, 1.5), R = buf(sr, 1.5);
  bell(L, R, sr, 12, 0.02, 0.55, 1.0, 0.7, -0.25); bell(L, R, sr, 19, 0.055, 0.6, 1.0, 0.8, 0.25); bell(L, R, sr, 26, 0.09, 0.5, 0.9, 0.9, 0); bell(L, R, sr, 31, 0.125, 0.22, 0.7, 1, 0.4);
  saws(L, R, sr, [0, 7, 12], 0.0, 0.8, 0.16, { r, cut: curve([[0, 500], [0.06, 2600], [0.8, 500]]), amp: curve([[0, 0], [0.03, 1], [0.25, 0.4], [0.8, 0]]) });
  return tailOff(wet(L, R, sr, 0.5, { t60: 1.1, damp: 6500 }), sr, 0.2); };

// Bike and rider go down: one hard impact, then the bike tumbles on to the right, scraping, until its wheel runs out
const crash = (sr, r) => { const [L, R] = duo(sr, 2.4), hits = [[0, 268, 1], [0.085, 392, 0.75], [0.21, 231, 0.85], [0.37, 455, 0.5], [0.56, 305, 0.45], [0.83, 520, 0.22], [0.98, 348, 0.16]];
  put(L, R, sr, 0, 0, 0.5, (o) => { thump(o, sr, 0, 138, 46, 0.28, 0.75, 0.04); burst(o, sr, r, { dur: 0.13, type: 'lp', f: 1300, gain: 1.7, t60: 0.1 }); burst(o, sr, r, { dur: 0.07, f: 1900, q: 0.5, gain: 2.0, t60: 0.045 }); modal(o, sr, [262, 431, 690, 1130, 1780, 2600].map((x) => x * r.range(0.94, 1.06)), [0.5, 0.6, 0.6, 0.5, 0.35, 0.2], [0.13, 0.11, 0.09, 0.07, 0.045, 0.03], 0.002, 0.7); drive(o, 1.4); });
  put(L, R, sr, -0.2, 0.012, 0.3, (o) => tyre(o, sr, r, 0, 0.7, 0.85));
  for (const [t, f, g] of hits) put(L, R, sr, clamp(-0.35 + t * 0.9 + r.range(-0.25, 0.25), -0.8, 0.8), t * r.range(0.88, 1.14), 0.6, (o) => {
    tube(o, sr, r, 0.004, f * r.range(0.92, 1.09), g * 0.75, r.range(0.24, 0.42)); if (g > 0.4) { burst(o, sr, r, { dur: 0.09, type: 'lp', f: 1300, gain: g * 0.9, t60: 0.07 }); burst(o, sr, r, { dur: 0.04, f: 1700, q: 0.6, gain: g * 0.8, t60: 0.026 }); thump(o, sr, 0, 142, 68, 0.12, g * 0.35); } chainRattle(o, sr, r, 0.01, 3, 0.07, g * 0.5); });
  for (const o of [L, R]) { const sc = noise(Math.ceil(sr * 1.05), r); filt(sc, 'bp', curve([[0, 2000], [0.5, 1250], [1, 800]]), 0.8, sr); const w = wander(sc.length, sr, 26, r); for (let i = 0; i < sc.length; i++) { const t = i / sr; sc[i] *= Math.max(0, 0.6 + 0.9 * w[i]) * Math.min(1, t / 0.04) * Math.exp(-3.2 * t); } add(o, sc, Math.round(0.06 * sr), 0.7); pieces(o, sr, r, { at: 0.02, dur: 1.2, n: 80, f: [800, 4400], ms: [1.5, 5], g: 0.3 }); }       // scraping, stones
  put(L, R, sr, 0.35, 0.62, 1.7, (o) => { let t = 0, iv = 0.019; while (t < 1.53 && iv < 0.16) { modal(o, sr, [2350, 3870, 6100, 1120], [1, 0.8, 0.5, 0.4], [0.012, 0.009, 0.006, 0.01], t, 0.17 * Math.pow(1 - t / 1.7, 1.2)); t += iv; iv *= 1.052; } });       // the wheel runs out
  for (const o of [L, R]) drive(o, 1.25); return tailOff([L, R], sr, 0.12); };
// A body part hits the ground: flesh and pads, the slap of the jersey, some gravel
const bail = (sr, r) => { const [L, R] = duo(sr, 0.6), f = r.range(0.84, 1.18), p = r.range(-0.25, 0.25);
  put(L, R, sr, p, 0, 0.4, (o) => { thump(o, sr, 0, 128 * f, 68 * f, 0.12, 0.42, 0.022); modal(o, sr, [146 * f, 238 * f, 371 * f, 560 * f], [0.35, 0.3, 0.24, 0.14], [0.09, 0.065, 0.048, 0.034], 0.001); burst(o, sr, r, { dur: 0.1, f: 480 * f, q: 0.5, gain: 1.7, t60: 0.07 }); burst(o, sr, r, { at: 0.002, dur: 0.06, f: 1250 * f, q: 0.6, gain: 1.7, t60: 0.042 }); modal(o, sr, [820 * f, 1430 * f, 2210 * f], [0.2, 0.16, 0.08], [0.035, 0.028, 0.02], r.range(0.012, 0.05)); });
  for (const o of [L, R]) { const c = noise(Math.ceil(sr * 0.42), r), w = wander(c.length, sr, 34, r); filt(c, 'bp', curve([[0, 1700 * f], [0.4, 820 * f]]), 0.6, sr); for (let i = 0; i < c.length; i++) { const t = i / sr; c[i] *= Math.max(0, 0.45 + w[i]) * Math.min(1, t / 0.008) * Math.exp(-9 * t); } add(o, c, 0, 0.8); }                         // jersey and pads
  grit(L, R, sr, r, 0.015, r.range(0.35, 0.7), { dur: 0.3, n: 18, f: [900, 3600] }); for (const o of [L, R]) drive(o, 1.15); return tailOff([L, R], sr, 0.08); };
const chain = (sr, r) => { const o = buf(sr, 0.45); chainRattle(o, sr, r, 0, r() < 0.5 ? 5 : 6, 0.24, 1); tube(o, sr, r, 0.004, 505 * r.range(0.95, 1.05), 0.22, 0.09); burst(o, sr, r, { dur: 0.3, f: 3400, q: 1.1, gain: 0.14, t60: 0.26 }); return tailOff(o, sr, 0.06); };
const spray = (sr, r) => { const L = buf(sr, 0.85), R = buf(sr, 0.85);
  for (const o of [L, R]) { burst(o, sr, r, { dur: 0.6, f: curve([[0, 1500], [0.12, 2600], [0.6, 1300]]), q: 0.5, gain: 0.7, env: curve([[0, 0], [0.05, 1], [0.2, 0.45], [0.6, 0]]) }); pieces(o, sr, r, { at: 0.04, dur: 0.72, n: 70, f: [1000, 5200], ms: [1.2, 3.5], g: 0.4, bias: 1.3 }); }
  return tailOff([L, R], sr, 0.1); };
const whoosh = (sr, r) => { const L = buf(sr, 0.52), R = buf(sr, 0.52), k = r.range(0.85, 1.15), dir = r() < 0.5 ? 1 : -1, x = noise(L.length, r), y = noise(L.length, r), env = curve([[0, 0], [0.07, 0.25], [0.19, 1], [0.27, 0.8], [0.5, 0]]);
  filt(x, 'bp', curve([[0, 260 * k], [0.19, 1350 * k], [0.5, 420 * k]]), 1.5, sr); filt(y, 'bp', curve([[0, 900 * k], [0.2, 3600 * k], [0.5, 1500 * k]]), 0.9, sr);
  for (let i = 0; i < x.length; i++) { const t = i / sr, e = env(t); x[i] = (x[i] + y[i] * 0.32) * e * e; } for (let i = 0; i < x.length; i++) { const p = dir * (i / x.length * 2 - 1) * 0.65, a = (p + 1) * Math.PI / 4; L[i] = x[i] * Math.cos(a); R[i] = x[i] * Math.sin(a); }
  return tailOff([L, R], sr, 0.06); };

// Time stretches and snaps back: air rushing past the ears, falling and rising with the music
const slowIn = (sr, r) => { const [L, R] = duo(sr, 0.95); for (const o of [L, R]) { burst(o, sr, r, { dur: 0.9, f: curve([[0, 2600 * r.range(0.93, 1.07)], [0.3, 760], [0.9, 260]]), q: 1.1, gain: 0.9, env: curve([[0, 0], [0.09, 1], [0.3, 0.5], [0.9, 0]]) }); osc(o, sr, 'sin', curve([[0, 190], [0.35, 88 * r.range(0.99, 1.01)], [0.9, 66]]), curve([[0, 0], [0.08, 0.15], [0.4, 0.12], [0.9, 0]]), 0, 0.9); } return tailOff([L, R], sr, 0.1); };
const slowOut = (sr, r) => { const [L, R] = duo(sr, 0.5); for (const o of [L, R]) burst(o, sr, r, { dur: 0.46, f: curve([[0, 380], [0.3, 2100 * r.range(0.93, 1.07)], [0.46, 3400]]), q: 1.2, gain: 0.9, env: curve([[0, 0], [0.26, 1], [0.34, 0.8], [0.46, 0]]) }); return tailOff([L, R], sr, 0.05); };

// ---- rewards -----------------------------------------------------------------------------------------------------------------
const gear = (sr, r) => { const L = buf(sr, 0.75), R = buf(sr, 0.75);
  bell(L, R, sr, 7, 0, 0.45, 0.16, 1.8, -0.12); bell(L, R, sr, 19, 0, 0.25, 0.12, 1.2, -0.12); bell(L, R, sr, 12, 0.048, 0.75, 0.62, 1.9, 0.12); bell(L, R, sr, 24, 0.048, 0.52, 0.42, 1.5, 0); bell(L, R, sr, 36, 0.05, 0.12, 0.22, 0.6, 0.2);
  for (const o of [L, R]) { modal(o, sr, [2350, 3870, 6100], [0.5, 0.45, 0.3], [0.012, 0.009, 0.006], 0, 0.20); modal(o, sr, [2350, 3870, 6100], [0.5, 0.45, 0.3], [0.012, 0.009, 0.006], 0.024, 0.14); }
  return tailOff(wet(L, R, sr, 0.22, { t60: 0.6, damp: 7500, size: 0.7 }), sr, 0.12); };
const trick = (sr, r) => { const L = buf(sr, 0.75), R = buf(sr, 0.75);
  saws(L, R, sr, [7], 0, 0.12, 0.5, { r, voices: 3, cut: curve([[0, 5200], [0.1, 900]]) }); saws(L, R, sr, [12], 0.06, 0.26, 0.62, { r, voices: 3, cut: curve([[0, 6500], [0.22, 900]]) });
  bell(L, R, sr, 24, 0.06, 0.42, 0.5, 0.9, 0.2); bell(L, R, sr, 19, 0, 0.25, 0.25, 0.9, -0.2); for (const o of [L, R]) burst(o, sr, r, { at: 0.05, dur: 0.08, type: 'hp', f: 5200, gain: 0.16, t60: 0.06 });
  return tailOff(wet(L, R, sr, 0.35, { t60: 0.8, damp: 6500 }), sr, 0.12); };
const combo = (sr, r) => { const L = buf(sr, 0.9), R = buf(sr, 0.9);
  [12, 14, 19, 24].forEach((s, i) => { bell(L, R, sr, s, i * 0.052, 0.42 + 0.12 * i, 0.32 + 0.13 * i, 1.1, (i & 1 ? 1 : -1) * 0.3); saws(L, R, sr, [s], i * 0.052, 0.12, 0.22, { r, voices: 2, cut: curve([[0, 5000], [0.1, 1200]]) }); });
  for (let i = 0; i < 4; i++) burst(i & 1 ? L : R, sr, r, { at: i * 0.052, dur: 0.02, type: 'hp', f: 6500, gain: 0.12, t60: 0.014 }); return tailOff(wet(L, R, sr, 0.4, { t60: 0.9, damp: 7000 }), sr, 0.15); };
const checkpoint = (sr, r) => { const L = buf(sr, 1.7), R = buf(sr, 1.7);
  [0, 7, 12, 19].forEach((s, i) => { const at = 0.05 + i * 0.085; bell(L, R, sr, s + 12, at, 0.62, 0.55 + 0.2 * i, 1.0, (i - 1.5) * 0.25); saws(L, R, sr, [s, s + 12], at, 0.34, 0.30, { r, voices: 3, cut: curve([[0, 4800], [0.3, 700]]) }); });
  saws(L, R, sr, [0, 7, 14], 0.31, 1.1, 0.30, { r, voices: 5, cut: curve([[0, 700], [0.08, 3800], [1.1, 600]]), amp: curve([[0, 0], [0.02, 1], [0.35, 0.45], [1.1, 0]]) });
  for (const o of [L, R]) { const f = noise(Math.ceil(sr * 0.42), r); filt(f, 'bp', 1400, 0.6, sr); for (let i = 0; i < f.length; i++) { const t = i / sr; f[i] *= Math.pow(Math.max(0, Math.sin(TAU * (17 * t + 4 * t * t))), 2) * Math.min(1, t / 0.03) * Math.exp(-6 * t); } add(o, f, 0, 0.35); }       // the flag in the slipstream
  return tailOff(wet(L, R, sr, 0.45, { t60: 1.3, damp: 6500 }), sr, 0.25); };
const trickBig = (sr, r) => { const L = buf(sr, 2.0), R = buf(sr, 2.0), sub = buf(sr, 0.7);
  thump(sub, sr, 0.03, 150, 73.4, 0.62, 1.0, 0.035); burst(sub, sr, r, { at: 0.03, dur: 0.09, type: 'lp', f: 2200, gain: 0.7, t60: 0.06 }); drive(sub, 1.6); add(L, sub, 0, 0.62); add(R, sub, 0, 0.62);
  saws(L, R, sr, [-12, -5, 0, 7, 14], 0.03, 1.25, 0.95, { r, voices: 5, det: 0.14, cut: curve([[0, 7500], [0.14, 3600], [0.5, 1700], [1.2, 500]]), amp: curve([[0, 0], [0.004, 1], [0.12, 0.72], [0.5, 0.32], [1.25, 0]]) });
  [12, 14, 19, 24, 26, 31].forEach((s, i) => bell(L, R, sr, s + (i > 3 ? 0 : 12), 0.10 + i * 0.055, 0.34, 0.7, 1.1, Math.sin(i * 2.1) * 0.7));
  for (const o of [L, R]) { burst(o, sr, r, { at: 0.03, dur: 0.9, type: 'hp', f: 4200, gain: 0.30, a: 0.002, t60: 0.8 }); burst(o, sr, r, { at: 0, dur: 0.14, f: 1400, q: 0.6, gain: 0.35, t60: 0.1 }); }
  return tailOff(wet(L, R, sr, 0.42, { t60: 1.5, damp: 6000, size: 1.2 }), sr, 0.3); };
// The rush: air sucked in for RISE seconds, played faster or slower by the engine so that the chord strikes on the beat …
export const RISE = 0.42;
const flowUp = (sr, r) => { const [L, R] = duo(sr, 0.52); for (const o of [L, R]) { const k = r.range(0.95, 1.05);
  burst(o, sr, r, { dur: 0.5, f: curve([[0, 350 * k], [RISE, 6200 * k], [0.5, 6800]]), q: 1.1, gain: 0.8, env: curve([[0, 0], [0.06, 0.16], [0.3, 0.42], [RISE, 1], [0.5, 0]]) }); burst(o, sr, r, { dur: 0.5, f: curve([[0, 160 * k], [RISE, 1300 * k], [0.5, 1400]]), q: 2.2, gain: 0.7, env: (t) => clamp(t / RISE, 0, 1) * clamp((0.5 - t) / 0.08, 0, 1) * (0.7 + 0.3 * Math.sin(TAU * (9 * t + 22 * t * t))) }); } return tailOff([L, R], sr, 0.03); };
// … and the world glows: a pulsing chord over a deep drum
const flow = (sr, r) => { const [L, R] = duo(sr, 2.5), sub = buf(sr, 1.4);
  thump(sub, sr, 0, 170, 73.4, 0.9, 1.0, 0.04); drive(sub, 1.5); add(L, sub, 0, 0.6); add(R, sub, 0, 0.6); for (const o of [L, R]) burst(o, sr, r, { dur: 0.09, f: 1500, q: 0.5, gain: 0.9, t60: 0.06 });
  const gate = (t) => { const p = (t * 9.0) % 1; return 0.55 + 0.45 * Math.min(1, Math.min(p * 12, (1 - p) * 2.2)); };
  saws(L, R, sr, [-12, 0, 7, 12, 14, 19], 0, 2.2, 1.0, { r, voices: 5, det: 0.16, q: 1.4, cut: (t) => 900 + 5200 * Math.exp(-1.7 * t) * (0.75 + 0.25 * Math.sin(TAU * 2.25 * t)), amp: (t) => Math.min(1, t / 0.006) * Math.exp(-1.35 * t) * gate(t) * clamp((2.2 - t) / 0.5, 0, 1) });
  [24, 31, 26, 36, 31, 38, 36, 43].forEach((s, i) => bell(L, R, sr, s, 0.02 + i * 0.111, 0.36 * (1 - i * 0.07), 0.6, 1.2, i & 1 ? 0.6 : -0.6)); for (const o of [L, R]) burst(o, sr, r, { at: 0, dur: 1.3, type: 'hp', f: 5200, gain: 0.26, a: 0.002, t60: 1.2 });
  return tailOff(wet(L, R, sr, 0.42, { t60: 1.8, damp: 6500, size: 1.3 }), sr, 0.4); };
const finish = (sr, r) => { const L = buf(sr, 3.8), R = buf(sr, 3.8), low = buf(sr, 3.0), T = 0.145;
  const br = (s, at, dur, g) => saws(L, R, sr, s, at, dur, g, { r, voices: 5, det: 0.10, q: 0.9, cut: (t) => 600 + 4600 * Math.min(1, t / 0.035) * Math.exp(-(dur > 0.5 ? 1.2 : 3) * t), amp: (t) => Math.min(1, t / 0.012) * clamp((dur - t) / (dur > 0.5 ? 0.9 : 0.05), 0, 1) * (0.62 + 0.38 * Math.exp(-7 * t)) });
  br([-5, 2, 7], 0, T * 0.82, 0.62); br([-5, 2, 7], T, T * 0.82, 0.55); br([-5, 2, 7], 2 * T, T * 0.82, 0.66); br([-12, 0, 7, 12, 14], 3 * T, 0.48, 0.95); br([-7, 0, 5, 14, 17], 3 * T + 0.50, 0.24, 0.8); br([-5, 2, 7, 14, 19], 3 * T + 0.75, 0.24, 0.85); br([-12, -5, 0, 7, 12, 19, 24], 3 * T + 1.0, 1.9, 1.15);
  for (const [at, f, g] of [[0, 110, 0.6], [T, 110, 0.5], [2 * T, 110, 0.65], [3 * T, 73.4, 1], [3 * T + 0.5, 98, 0.75], [3 * T + 0.75, 110, 0.85], [3 * T + 1, 73.4, 1.2]]) { thump(low, sr, at, f * 1.6, f, 0.5, 0.8 * g, 0.02); burst(low, sr, r, { at, dur: 0.05, type: 'lp', f: 1500, gain: 0.45 * g, t60: 0.035 }); } drive(low, 1.4); add(L, low, 0, 0.55); add(R, low, 0, 0.55);
  [24, 26, 31, 36, 38, 43].forEach((s, i) => bell(L, R, sr, s, 3 * T + 1.02 + i * 0.075, 0.38, 1.0, 1.1, Math.sin(i * 2) * 0.7));
  for (const o of [L, R]) { burst(o, sr, r, { at: 3 * T, dur: 0.8, type: 'hp', f: 4000, gain: 0.22, t60: 0.7 }); burst(o, sr, r, { at: 3 * T + 1, dur: 2.0, type: 'hp', f: 3600, gain: 0.36, t60: 1.9 }); }
  return tailOff(wet(L, R, sr, 0.42, { t60: 1.9, damp: 6000, size: 1.4 }), sr, 0.5); };
const medal = (sr, r) => { const L = buf(sr, 2.4), R = buf(sr, 2.4);
  for (const [o, d] of [[L, 1], [R, 1.012]]) { modal(o, sr, [2790 * d, 4130 * d, 5480 * d, 6910 * d, 8620 * d], [0.30, 0.34, 0.28, 0.2, 0.14], [0.8, 0.65, 0.5, 0.4, 0.3], 0, 0.32); burst(o, sr, r, { dur: 0.3, f: curve([[0, 3000], [0.16, 9000]]), q: 1.2, gain: 0.5, env: curve([[0, 0], [0.12, 1], [0.3, 0]]) }); }
  [12, 19, 24, 31].forEach((s, i) => bell(L, R, sr, s, 0.13 + i * 0.105, 0.6, 0.9 + 0.2 * i, 1.0, (i - 1.5) * 0.3)); saws(L, R, sr, [-12, 0, 7, 14], 0.45, 1.5, 0.42, { r, voices: 5, cut: curve([[0, 600], [0.12, 3000], [1.5, 500]]), amp: curve([[0, 0], [0.05, 1], [0.5, 0.45], [1.5, 0]]) });
  for (let i = 0; i < 14; i++) bell(L, R, sr, r.pick([36, 38, 43, 48, 50]), 0.5 + r() * 0.9, 0.09, 0.3, 0.6, r.range(-0.9, 0.9)); return tailOff(wet(L, R, sr, 0.5, { t60: 1.7, damp: 7500, size: 1.2 }), sr, 0.4); };
const beep = (sr, semi, dur, g = 1) => { const n = buf(sr, dur + 0.05), f = note(semi); for (const [k, a] of [[1, 1], [2, 0.34], [3, 0.2], [4, 0.07], [5, 0.05]]) osc(n, sr, 'sin', f * k, (t) => a * g * 0.6 * Math.min(1, t / 0.004) * clamp((dur - t) / 0.03, 0, 1) * (0.75 + 0.25 * Math.exp(-t * 14)), 0, dur + 0.04); return n; };
const count = (sr, r) => { const x = beep(sr, 12, 0.17); burst(x, sr, r, { dur: 0.012, f: 3200, q: 0.8, gain: 0.35, t60: 0.008 }); return tailOff(room(x, sr, 0.35, { t60: 0.55, damp: 4500, size: 0.8, tail: 0.4 }), sr, 0.1); };
const go = (sr, r) => { const x = buf(sr, 0.95); add(x, beep(sr, 24, 0.52)); add(x, beep(sr, 12, 0.52, 0.45));
  tube(x, sr, r, 0.05, 236, 0.75, 0.32); tube(x, sr, r, 0.13, 318, 0.4, 0.22); thump(x, sr, 0.05, 140, 60, 0.2, 0.7); burst(x, sr, r, { at: 0.05, dur: 0.07, type: 'lp', f: 1800, gain: 0.8, t60: 0.05 });                        // the start gate drops
  burst(x, sr, r, { at: 0.06, dur: 0.42, type: 'hp', f: 3200, gain: 0.20, a: 0.01, t60: 0.4 }); return tailOff(room(x, sr, 0.35, { t60: 0.8, damp: 4500, tail: 0.5 }), sr, 0.15); };

// ---- interface ---------------------------------------------------------------------------------------------------------------
const ui = (sr, r) => { const o = buf(sr, 0.14), f = note(19); modal(o, sr, [f, f * 2.4, f * 4.1], [0.7, 0.3, 0.14], [0.07, 0.03, 0.016]); burst(o, sr, r, { dur: 0.01, f: 3800, q: 0.7, gain: 0.35, t60: 0.007 }); thump(o, sr, 0, 420, 190, 0.05, 0.35, 0.008); return tailOff(o, sr, 0.03); };
const uiBack = (sr, r) => { const o = buf(sr, 0.2); for (const [at, s, g] of [[0, 14, 0.7], [0.055, 7, 1]]) { const f = note(s); modal(o, sr, [f, f * 2.4, f * 4.1], [0.7, 0.24, 0.1], [0.075, 0.03, 0.016], at, g); burst(o, sr, r, { at, dur: 0.01, f: 2600, q: 0.7, gain: 0.26 * g, t60: 0.007 }); } return tailOff(o, sr, 0.04); };
const uiDeny = (sr, r) => { const o = buf(sr, 0.36); for (const at of [0, 0.115]) { osc(o, sr, 'sqr', curve([[0, note(-11)], [0.09, note(-12.6)]]), (t) => 0.5 * Math.min(1, t / 0.003) * Math.exp(-28 * t), at, 0.16); osc(o, sr, 'sqr', curve([[0, note(-10)], [0.09, note(-11.6)]]), (t) => 0.3 * Math.min(1, t / 0.003) * Math.exp(-28 * t), at, 0.16); thump(o, sr, at, 190, 95, 0.09, 0.6, 0.015); } filt(o, 'lp', 1500, 0.8, sr); return tailOff(o, sr, 0.05); };
const uiBuy = (sr, r) => { const L = buf(sr, 1.25), R = buf(sr, 1.25);
  for (let i = 0; i < 7; i++) { const t = 0.03 * i * (1 - i * 0.03); for (const o of [L, R]) modal(o, sr, [2350, 3870, 6100, 1120], [0.6, 0.5, 0.3, 0.3], [0.014, 0.01, 0.007, 0.012], t, 0.35 + 0.05 * i); }                             // ratchet
  for (const o of [L, R]) { tube(o, sr, r, 0.2, 660, 0.25, 0.1); burst(o, sr, r, { at: 0.2, dur: 0.03, f: 2600, q: 0.7, gain: 0.35, t60: 0.02 }); } [12, 19, 24].forEach((s, i) => bell(L, R, sr, s, 0.215 + 0.07 * i, 0.62, 0.7 + 0.15 * i, 1.2, (i - 1) * 0.3)); return tailOff(wet(L, R, sr, 0.35, { t60: 0.9, damp: 7500 }), sr, 0.2); };

// ---- people and things on the way --------------------------------------------------------------------------------------------
const cheer = (sr, r) => { const dur = 3.0, L = buf(sr, dur), R = buf(sr, dur), n = L.length, swell = curve([[0, 0], [0.16, 0.7], [0.5, 1], [1.4, 0.82], [2.2, 0.4], [3, 0]]);
  // three groups of voices, each group shares its vowels: "vooo", "eeey", "aaa"
  const vow = [[[330, 6, 1], [780, 7, 0.55], [2400, 7, 0.10]], [[430, 6, 1], [1950, 9, 0.55], [2650, 9, 0.35]], [[760, 5, 1], [1230, 7, 0.8], [2600, 8, 0.22]]];
  vow.forEach((F, k) => { for (const o of [L, R]) { const s = new Float32Array(n); for (let i = 0; i < 8; i++) { const f0 = (k === 1 ? 260 : 190) * Math.pow(2, r.range(-0.55, 0.75)), t0 = r.range(0, 0.45), len = r.range(0.7, 2.1), top = r.range(1.15, 1.6), v = r.range(4.5, 6.5), ph = r();
      osc(s, sr, 'saw', (t) => f0 * (1 + (top - 1) * Math.sin(Math.PI * clamp(t / len, 0, 1))) * (1 + 0.012 * Math.sin(TAU * (v * t + ph))), (t) => 0.2 * Math.min(1, t / 0.08) * clamp((len - t) / 0.35, 0, 1), t0, len, r()); }
    const hiss = noise(n, r); add(s, mul(hiss, 0.10)); const scale = r.range(0.95, 1.06), y = tract(s, sr, F.map(([f, q, g]) => [f * scale, q, g])); shape(y, swell, sr); add(o, y, 0, 0.9); } });
  for (const o of [L, R]) { for (let i = 0; i < 110; i++) { const t = 0.1 + Math.pow(r(), 0.9) * 2.6, f = r.range(850, 2100); burst(o, sr, r, { at: t, dur: 0.018, f, q: 1.4, gain: r.range(0.1, 0.42) * swell(t), t60: 0.013 }); } const b = noise(n, r); filt(b, 'bp', 1100, 0.45, sr); shape(b, swell, sr); add(o, b, 0, 0.18); filt(o, 'peak', 2100, 0.7, sr, 4); }
  for (let i = 0; i < 3; i++) { const len = r.range(0.28, 0.6), f = r.range(1750, 2500), up = r.range(0.2, 0.45), w = buf(sr, len + 0.05), wob = wander(w.length, sr, 22, r), F = (t) => f * (1 + up * Math.sin(Math.PI * Math.min(1, t / len) * r.k)); r.k = r.range(0.7, 1.5);
    osc(w, sr, 'sin', (t) => F(t) * (1 + 0.012 * wob[Math.min(wob.length - 1, Math.round(t * sr))]), (t) => 0.5 * Math.min(1, t / 0.05) * (0.7 + 0.3 * wob[Math.min(wob.length - 1, Math.round(t * sr))]), 0, len); add(w, filt(noise(w.length, r), 'bp', F, 7, sr), 0, 1.6); shape(w, (t) => Math.min(1, t / 0.03) * clamp((len - t) / 0.12, 0, 1), sr); panTo(L, R, w, r.range(-0.8, 0.8), Math.round((0.25 + i * r.range(0.35, 0.6)) * sr), r.range(0.045, 0.075)); }                 // whistles through the fingers
  return tailOff(wet(L, R, sr, 0.3, { t60: 0.9, damp: 3800, size: 1.2 }), sr, 0.3); };
const cowbell = (sr, r) => { const o = buf(sr, 1.5); let t = 0; const f = r.range(560, 640); for (let i = 0; i < 8; i++) { const g = (i & 1 ? 0.72 : 1) * r.range(0.8, 1); modal(o, sr, [f, f * 1.506, f * 2.05, f * 2.74, f * 3.61, f * 4.93, f * 6.4], [0.75, 1, 0.45, 0.5, 0.35, 0.22, 0.12], [0.34, 0.26, 0.2, 0.15, 0.11, 0.08, 0.05], t, g * 0.3); burst(o, sr, r, { at: t, dur: 0.012, f: 2900, q: 0.8, gain: 0.3 * g, t60: 0.008 }); t += i & 1 ? r.range(0.15, 0.17) : r.range(0.115, 0.13); } return tailOff(room(o, sr, 0.22, { t60: 0.8, damp: 4500, tail: 0.3 }), sr, 0.2); };
const airhorn = (sr, r) => { const o = buf(sr, 1.15);
  for (const [at, len] of [[0, 0.26], [0.34, 0.62]]) for (const [f, g] of [[466, 1], [469.5, 0.7], [588, 0.55]]) osc(o, sr, 'saw', (t) => f * (1 - 0.13 * Math.exp(-t / 0.018)) * (1 - 0.03 * clamp((t - len + 0.08) / 0.08, 0, 1)), (t) => 0.42 * g * Math.min(1, t / 0.012) * clamp((len - t) / 0.05, 0, 1), at, len, r());
  drive(o, 2.2); filt(o, 'hp', 320, 0.8, sr); filt(o, 'peak', 1500, 1.2, sr, 7); filt(o, 'peak', 2900, 1.6, sr, 5); filt(o, 'lp', 6200, 0.8, sr); return tailOff(room(o, sr, 0.3, { t60: 1.0, damp: 3500, tail: 0.6 }), sr, 0.2); };
const pot = (sr, r) => { const o = buf(sr, 1.05), f = r.range(0.9, 1.12);
  modal(o, sr, [365 * f, 612 * f, 905 * f, 1480 * f], [0.9, 0.7, 0.5, 0.35], [0.075, 0.06, 0.045, 0.03], 0, 0.8); thump(o, sr, 0, 210, 110, 0.09, 0.6, 0.012); burst(o, sr, r, { dur: 0.07, type: 'hp', f: 1500, gain: 0.9, t60: 0.045 });
  for (let i = 0; i < 34; i++) { const u = Math.pow(r(), 1.9), at = 0.006 + u * 0.72, b = 1150 * Math.pow(4.2, r()) * f, g = (0.12 + 0.5 * r() * r()) * Math.pow(1 - u, 1.1); modal(o, sr, [b, b * r.range(1.45, 1.75), b * r.range(2.3, 2.8)], [g, g * 0.6, g * 0.3], [r.range(0.05, 0.13), 0.05, 0.03], at, 0.55); if (g > 0.25) burst(o, sr, r, { at, dur: 0.012, type: 'hp', f: 3000, gain: g * 0.6, t60: 0.008 }); }      // shards
  pieces(o, sr, r, { at: 0.02, dur: 0.6, n: 40, f: [2500, 7500], ms: [1.5, 5], g: 0.14 }); return tailOff(room(o, sr, 0.14, { t60: 0.5, damp: 5500, size: 0.7, tail: 0.15 }), sr, 0.12); };
const crate = (sr, r) => { const o = buf(sr, 0.95), wood = (at, f, g) => { modal(o, sr, [f, f * 1.62, f * 2.31, f * 3.4, f * 4.9], [1, 0.75, 0.6, 0.4, 0.25], [0.085, 0.065, 0.05, 0.035, 0.022], at, g * 0.5, r); burst(o, sr, r, { at, dur: 0.03, f: 1900, q: 0.6, gain: g * 0.7, t60: 0.02 }); };
  thump(o, sr, 0, 165, 74, 0.17, 0.9, 0.02); burst(o, sr, r, { dur: 0.09, type: 'lp', f: 1500, gain: 0.9, t60: 0.07 }); wood(0, 212, 1); wood(0.012, 338, 0.9); wood(0.045, 268, 0.7);
  for (let i = 0; i < 5; i++) { const at = 0.02 + i * r.range(0.012, 0.03); burst(o, sr, r, { at, dur: 0.006, f: r.range(1500, 4200), q: 0.7, gain: r.range(0.5, 1), t60: 0.005 }); }                        // cracks
  for (let i = 0; i < 13; i++) { const u = Math.pow(r(), 1.4); wood(0.12 + u * 0.6, r.range(320, 980), 0.42 * (1 - u) * r.range(0.4, 1)); } pieces(o, sr, r, { at: 0.02, dur: 0.6, n: 36, f: [1200, 4200], ms: [1.2, 4], g: 0.13 }); return tailOff(drive(o, 1.2), sr, 0.12); };
const chirp = (o, sr, at, f0, f1, len, g, vib = 0) => osc(o, sr, 'sin', (t) => (f0 + (f1 - f0) * Math.sin(Math.PI / 2 * Math.min(1, t / len))) * (1 + vib * Math.sin(TAU * 38 * t)), (t) => g * Math.sin(Math.PI * clamp(t / len, 0, 1)), at, len);
const bird = (sr, r) => { const L = buf(sr, 1.5), R = buf(sr, 1.5);
  for (let b = 0; b < 3; b++) { let t = b * 0.045, rate = r.range(13, 17); const p0 = r.range(-0.4, 0.1); for (let i = 0; i < 15 && t < 1.3; i++) { const o = buf(sr, 0.07); burst(o, sr, r, { dur: 0.06, f: r.range(700, 1100) * (1 + i * 0.03), q: 0.7, gain: 1, env: curve([[0, 0], [0.012, 1], [0.03, 0.35], [0.06, 0]]) }); panTo(L, R, o, p0 + t * 0.7, Math.round(t * sr), 0.62 * Math.pow(1 - t / 1.4, 1.5)); t += 1 / rate; } }
  for (let i = 0; i < 6; i++) { const o = buf(sr, 0.12), f = r.range(3400, 4700); chirp(o, sr, 0, f, f * r.range(0.72, 1.3), r.range(0.045, 0.09), 0.5, 0.03); panTo(L, R, o, r.range(-0.6, 0.7), Math.round((0.03 + i * 0.12 + r() * 0.06) * sr), 0.5 * (1 - i * 0.12)); } return tailOff(wet(L, R, sr, 0.22, { t60: 0.9, damp: 5000 }), sr, 0.2); };
const balloon = (sr, r) => { const L = buf(sr, 2.7), R = buf(sr, 2.7), env = curve([[0, 0], [0.05, 1], [0.25, 0.8], [1.75, 0.85], [2.05, 0.15], [2.6, 0]]);
  for (const o of [L, R]) { const a = noise(o.length, r), b = noise(o.length, r), h = noise(o.length, r), w = wander(o.length, sr, 14, r); filt(a, 'lp', 260, 0.9, sr); filt(b, 'bp', (t) => 620 + 160 * Math.sin(t * 5), 0.5, sr); filt(h, 'hp', 3000, 0.7, sr); for (let i = 0; i < o.length; i++) o[i] = (a[i] * 2.6 + b[i] * 1.0 + h[i] * 0.10) * (1 + 0.55 * w[i]); shape(o, env, sr); thump(o, sr, 0.01, 95, 50, 0.4, 0.8, 0.06); }
  for (const o of [L, R]) modal(o, sr, [1900, 3150], [0.15, 0.1], 0.03, 0, 0.6); return tailOff(wet(L, R, sr, 0.25, { t60: 1.4, damp: 2500, size: 1.4 }), sr, 0.4); };
const ferry = (sr, r) => { const x = buf(sr, 3.9), len = 2.7;
  for (const [f, g] of [[110, 1], [110.7, 0.8], [146.8, 0.75], [147.5, 0.6], [55, 0.35]]) osc(x, sr, 'saw', (t) => f * (1 - 0.05 * Math.exp(-t / 0.12)) * (1 - 0.03 * clamp((t - len + 0.3) / 0.3, 0, 1)), (t) => 0.3 * g * Math.min(1, t / 0.18) * clamp((len - t) / 0.35, 0, 1) * (1 + 0.03 * Math.sin(TAU * 5.2 * t)), 0, len, r());
  add(x, mul(shape(filt(noise(x.length, r), 'bp', 900, 0.6, sr), curve([[0, 0], [0.08, 1], [0.5, 0.35], [2.4, 0.35], [2.75, 0]]), sr), 0.10)); filt(x, 'lp', curve([[0, 350], [0.3, 1100], [2.4, 950], [2.8, 400]]), 0.9, sr); filt(x, 'peak', 330, 1, sr, 4); drive(x, 1.4); return tailOff(room(x, sr, 0.75, { t60: 2.4, damp: 2200, size: 1.8, tail: 0.6 }), sr, 0.8); };
const meow = (sr, r) => { const len = r.range(0.55, 0.75), o = buf(sr, len + 0.12), k = r.range(0.93, 1.1), s = buf(sr, len + 0.12), P = curve([[0, 0], [0.16, 0.6], [0.4, 1], [0.7, 0.75], [1, 0.1]]);
  osc(s, sr, 'saw', (t) => k * (470 + 270 * P(t / len) - 130 * clamp((t / len - 0.6) / 0.4, 0, 1)) * (1 + 0.012 * Math.sin(TAU * 7 * t)), (t) => 0.5 * Math.min(1, t / 0.05) * clamp((len - t) / 0.16, 0, 1), 0, len); add(s, mul(shape(noise(s.length, r), (t) => 0.5 * clamp((len - t) / 0.16, 0, 1) * Math.min(1, t / 0.05), sr), 0.06));
  const F1 = curve([[0, 420], [0.28 * len, 700], [0.55 * len, 1050], [len, 560]]), F2 = curve([[0, 2500], [0.28 * len, 2300], [0.55 * len, 1650], [len, 1050]]); add(o, tract(s, sr, [[(t) => F1(t) * k, 5, 1], [(t) => F2(t) * k, 7, 0.75], [3500 * k, 7, 0.25]])); return tailOff(room(o, sr, 0.16, { t60: 0.7, damp: 4000, tail: 0.2 }), sr, 0.12); };
const simit = (sr, r) => { const o = buf(sr, 1.6), f = 1870 * r.range(0.985, 1.015); [[0, 1], [0.17, 0.7], [0.36, 1], [0.52, 0.6]].forEach(([t, g]) => { modal(o, sr, [f, f * 1.004, f * 2.41, f * 2.42, f * 4.05, f * 0.5], [0.7, 0.5, 0.4, 0.3, 0.16, 0.12], [0.75, 0.7, 0.3, 0.28, 0.12, 0.3], t * r.range(0.97, 1.03), g * 0.35); burst(o, sr, r, { at: t, dur: 0.008, f: 5200, q: 0.8, gain: 0.2 * g, t60: 0.006 }); }); return tailOff(room(o, sr, 0.25, { t60: 0.9, damp: 6000, tail: 0.3 }), sr, 0.25); };
const firework = (sr, r) => { const L = buf(sr, 3.4), R = buf(sr, 3.4), t0 = 0.78, w = buf(sr, t0);
  osc(w, sr, 'sin', (t) => 900 + 1900 * Math.pow(t / t0, 0.7) + 40 * Math.sin(TAU * 23 * t), (t) => 0.24 * Math.min(1, t / 0.08) * Math.pow(1 - t / t0, 0.8), 0, t0); add(w, mul(shape(filt(noise(w.length, r), 'bp', 3000, 1.2, sr), curve([[0, 0.8], [t0, 0]]), sr), 0.12)); panTo(L, R, w, -0.2);
  const b = buf(sr, 1.0); thump(b, sr, 0, 130, 42, 0.6, 1.2, 0.05); burst(b, sr, r, { dur: 0.5, type: 'lp', f: curve([[0, 2600], [0.4, 260]]), gain: 1.2, t60: 0.42 }); drive(b, 1.6); add(L, b, Math.round(t0 * sr), 0.8); add(R, b, Math.round(t0 * sr), 0.8);
  for (const o of [L, R]) for (let i = 0; i < 150; i++) { const u = Math.pow(r(), 1.3), at = t0 + 0.14 + u * 1.7; burst(o, sr, r, { at, dur: 0.008, f: r.range(2600, 7500), q: 0.8, gain: 0.65 * Math.pow(1 - u, 1.1) * r.range(0.2, 1), t60: 0.006 }); } return tailOff(wet(L, R, sr, 0.5, { t60: 2.0, damp: 2800, size: 1.7 }), sr, 0.5); };
const snowPoof = (sr, r) => { const L = buf(sr, 0.95), R = buf(sr, 0.95); for (const o of [L, R]) { thump(o, sr, 0, 135, 58, 0.2, 0.9, 0.03); burst(o, sr, r, { dur: 0.22, type: 'lp', f: curve([[0, 1500], [0.2, 350]]), gain: 1.1, t60: 0.17 }); burst(o, sr, r, { at: 0.01, dur: 0.85, f: curve([[0, 2600], [0.8, 5200]]), q: 0.5, gain: 0.36, env: curve([[0, 0], [0.03, 1], [0.2, 0.5], [0.85, 0]]) }); pieces(o, sr, r, { at: 0.02, dur: 0.6, n: 60, f: [1100, 2900], ms: [1.5, 3.5], g: 0.22 }); } return tailOff([L, R], sr, 0.12); };
const splash = (sr, r) => { const L = buf(sr, 1.15), R = buf(sr, 1.15);
  for (const o of [L, R]) { thump(o, sr, 0, 150, 70, 0.12, 0.6, 0.02); burst(o, sr, r, { dur: 0.6, f: curve([[0, 900], [0.08, 2400], [0.6, 1500]]), q: 0.45, gain: 1.0, env: curve([[0, 0], [0.025, 1], [0.12, 0.5], [0.6, 0]]) }); burst(o, sr, r, { at: 0.05, dur: 0.9, type: 'hp', f: 3800, gain: 0.20, a: 0.05, t60: 0.8 });
    for (let i = 0; i < 26; i++) { const u = Math.pow(r(), 1.4), f = r.range(420, 1700), len = r.range(0.02, 0.06); osc(o, sr, 'sin', (t) => f * (1 + 0.6 * t / len), (t) => 0.30 * (1 - 0.7 * u) * r.range(0.95, 1) * Math.min(1, t / 0.002) * Math.exp(-5 * t / len), 0.05 + u * 0.8, len); } } return tailOff([L, R], sr, 0.15); };

// A tyre cuts through a puddle: the water is pushed aside with a soft slap, hisses past on both sides, drops fall back in
const puddle = (sr, r) => { const [L, R] = duo(sr, 0.5), k = r.range(0.88, 1.14), w = r() < 0.5 ? -0.3 : 0.3;
  put(L, R, sr, w * 0.4, 0, 0.14, (o) => { burst(o, sr, r, { dur: 0.09, type: 'lp', f: curve([[0, 1100 * k], [0.09, 420 * k]]), gain: 0.9, t60: 0.07 }); thump(o, sr, 0.002, 210 * k, 120 * k, 0.05, 0.22, 0.012); });
  [L, R].forEach((o, i) => { const d = i ? r.range(0.008, 0.02) : 0; burst(o, sr, r, { at: d, dur: 0.3, f: curve([[0, 1100 * k], [0.05, 2400 * k], [0.3, 1500 * k]]), q: 0.6, gain: 0.95, env: curve([[0, 0], [0.014, 1], [0.08, 0.48], [0.17, 0.16], [0.3, 0]]) }); burst(o, sr, r, { at: d + 0.02, dur: 0.4, type: 'hp', f: 4200, gain: 0.07, env: curve([[0, 0], [0.03, 1], [0.4, 0]]) }); });
  for (let i = 0; i < 9; i++) { const u = Math.pow(r(), 1.2), f = r.range(620, 1900) * k, len = r.range(0.014, 0.034); put(L, R, sr, r.range(-0.8, 0.8), 0.07 + u * 0.32, len + 0.03, (o) => osc(o, sr, 'sin', (t) => f * (1 + 0.55 * t / len), (t) => 0.20 * (1 - 0.6 * u) * Math.min(1, t / 0.0015) * Math.exp(-5 * t / len), 0, len)); }
  return tailOff([L, R], sr, 0.08); };
// Mud: the tyre sinks in with a dull smack, sucks itself free again (a hollow tone that opens), bubbles burst and lumps fall
const squelch = (sr, r) => { const [L, R] = duo(sr, 0.5), k = r.range(0.86, 1.16), t0 = r.range(0.045, 0.075);
  put(L, R, sr, 0, 0, 0.2, (o) => { thump(o, sr, 0, 128 * k, 74 * k, 0.09, 0.5, 0.018); burst(o, sr, r, { dur: 0.1, type: 'lp', f: curve([[0, 1300 * k], [0.1, 340 * k]]), gain: 1.0, t60: 0.07 }); });
  for (const p of [-0.35, 0.35]) put(L, R, sr, p, t0 * r.range(0.85, 1.15), 0.3, (o) => { const x = noise(o.length, r), w = wander(o.length, sr, 46, r), up = curve([[0, 330 * k], [0.09, 560 * k], [0.17, 1050 * k], [0.26, 760 * k]]); filt(x, 'bp', (t) => up(t) * (1 + 0.12 * w[Math.min(w.length - 1, Math.round(t * sr))]), 5, sr); shape(x, (t) => 2.6 * Math.max(0, 0.55 + 0.75 * w[Math.min(w.length - 1, Math.round(t * sr))]) * Math.min(1, t / 0.02) * Math.max(0, 1 - t / 0.27), sr); add(o, x); });
  for (let i = 0; i < 6; i++) { const f = r.range(260, 620) * k, len = r.range(0.018, 0.04); put(L, R, sr, r.range(-0.5, 0.5), t0 + r() * 0.2, len + 0.03, (o) => osc(o, sr, 'sin', (t) => f * (1 + 0.9 * t / len), (t) => 0.22 * Math.min(1, t / 0.002) * Math.exp(-4.5 * t / len), 0, len)); }
  for (let i = 0; i < 7; i++) put(L, R, sr, r.range(-0.7, 0.7), 0.12 + r() * 0.3, 0.05, (o) => burst(o, sr, r, { dur: 0.03, type: 'lp', f: r.range(700, 1700), gain: 0.32 * r.range(0.4, 1), t60: 0.02 }));
  return tailOff([L, R], sr, 0.08); };

// ---- the street strikes back -------------------------------------------------------------------------------------------------
// A plastic slipper turns over in the air: every half turn pushes a breath of air, the loose strap flaps
const terlikThrow = (sr, r) => { const [L, R] = duo(sr, 0.8), rate = r.range(8.5, 10), x = noise(L.length, r), y = noise(L.length, r), turn = (t) => Math.max(0, Math.sin(TAU * rate * t * (1 - 0.18 * t))), env = curve([[0, 0], [0.05, 0.8], [0.4, 1], [0.6, 0.7], [0.78, 0]]);
  filt(x, 'bp', (t) => 480 + 950 * turn(t), 1.6, sr); filt(y, 'bp', (t) => 1500 + 2100 * turn(t), 1.1, sr); for (let i = 0; i < x.length; i++) { const t = i / sr, g = turn(t); x[i] = (x[i] * (0.12 + g * g) * 1.5 + y[i] * g * g * g * 0.55) * env(t); }
  for (let i = 0; i < 7; i++) { const t = (i + 0.3) / rate; if (t < 0.7) modal(x, sr, [410, 690, 1240], [0.5, 0.4, 0.25], [0.03, 0.022, 0.014], t, 0.34 * env(t) * r.range(0.6, 1)); } for (let i = 0; i < x.length; i++) { const a = (0.5 + 0.42 * (i / x.length * 2 - 1)) * Math.PI / 2; L[i] = x[i] * Math.cos(a) * 1.4; R[i] = x[i] * Math.sin(a) * 1.4; } return tailOff([L, R], sr, 0.05); };
// Flat rubber on something hard: the slap itself, the sole that keeps wobbling
function slap(o, sr, r, at, g, f = 1) { burst(o, sr, r, { at, dur: 0.03, f: 2300 * f, q: 0.45, gain: 2.6 * g, a: 0.0004, t60: 0.016 }); burst(o, sr, r, { at: at + 0.0045, dur: 0.03, f: 1250 * f, q: 0.6, gain: 1.5 * g, a: 0.0004, t60: 0.022 }); modal(o, sr, [335 * f, 560 * f, 910 * f], [0.5, 0.45, 0.3], [0.05, 0.036, 0.022], at, g * 0.8); }
// "Şap!" on the helmet: slap, the hollow shell answers, the rubber bends back with a small "bwop"
const terlikHit = (sr, r) => { const o = buf(sr, 0.5), k = r.range(0.95, 1.07); slap(o, sr, r, 0, 1); modal(o, sr, [512, 804, 1236, 1890, 2710].map((f) => f * k), [0.9, 0.8, 0.5, 0.3, 0.16], [0.13, 0.095, 0.06, 0.04, 0.025], 0.001, 0.62); thump(o, sr, 0, 260, 150, 0.07, 0.3, 0.012);
  osc(o, sr, 'tri', (t) => (330 + 390 * Math.exp(-t / 0.05)) * k * (1 + 0.10 * Math.sin(TAU * 27 * t)), (t) => 0.42 * Math.min(1, t / 0.012) * Math.exp(-15 * t), 0.022, 0.34); return tailOff(o, sr, 0.08); };
// It misses: a slap on the stones, a hop, then it slides to a stop
const terlikMiss = (sr, r) => { const o = buf(sr, 0.75); let t = 0, g = 1; for (const w of [r.range(0.15, 0.19), r.range(0.09, 0.12), 0]) { slap(o, sr, r, t, g, r.range(0.8, 1.05)); pieces(o, sr, r, { at: t + 0.004, dur: 0.07, n: 8, f: [1500, 4200], ms: [1.5, 4], g: 0.25 * g }); t += w; g *= 0.5; }
  burst(o, sr, r, { at: t, dur: 0.3, f: curve([[0, 1900], [0.3, 1100]]), q: 0.8, gain: 0.34, env: curve([[0, 0.4], [0.05, 1], [0.3, 0]]) }); return tailOff(o, sr, 0.08); };
// Thin tulip glass on its saucer: it rocks faster and faster, the spoon jumps, tea runs out
const teaGlass = (sr, r) => { const [L, R] = duo(sr, 1.25), f = r.range(2050, 2300), ting = (at, g, p) => put(L, R, sr, p, at, 0.6, (o) => { modal(o, sr, [f, f * 1.007, f * 2.32, f * 4.05], [0.8, 0.5, 0.5, 0.2], [0.34, 0.3, 0.16, 0.07], 0, 0.42 * g); modal(o, sr, [1430, 2790, 4650], [0.5, 0.45, 0.25], [0.06, 0.045, 0.025], 0, 0.45 * g); burst(o, sr, r, { dur: 0.006, f: 5200, q: 0.8, gain: 0.3 * g, t60: 0.004 }); });
  const spoon = (at, g, p) => put(L, R, sr, p, at, 0.5, (o) => modal(o, sr, [3180, 5230, 7900, 1610].map((x) => x * r.range(0.98, 1.02)), [0.7, 0.55, 0.3, 0.25], [0.22, 0.14, 0.08, 0.07], 0, 0.5 * g)); let t = 0, iv = r.range(0.125, 0.15); ting(0, 0.9, -0.1); spoon(0.035, 0.5, 0.3);
  for (let i = 0; i < 6; i++) { t += iv; iv *= 0.78; ting(t, 0.4 + 0.07 * i, i & 1 ? 0.2 : -0.25); } t += 0.1; ting(t, 1.25, 0.1); spoon(t + 0.03, 1, 0.4); spoon(t + 0.12, 0.6, 0.55); spoon(t + 0.19, 0.35, 0.6);
  put(L, R, sr, 0.15, t + 0.02, 0.4, (o) => { burst(o, sr, r, { dur: 0.3, f: curve([[0, 1500], [0.3, 2600]]), q: 0.6, gain: 0.3, env: curve([[0, 0], [0.02, 1], [0.3, 0]]) }); for (let i = 0; i < 8; i++) { const q = r.range(600, 1500), len = r.range(0.02, 0.045); osc(o, sr, 'sin', (u) => q * (1 + 0.6 * u / len), (u) => 0.16 * Math.min(1, u / 0.002) * Math.exp(-5 * u / len), 0.02 + i * 0.03 * r.range(0.7, 1.2), len); } }); return tailOff([L, R], sr, 0.2); };
// Sideways to another line: a rope is pulled through the air, a short swell, and a bright strike TRANSFER seconds later on the root of the music
export const TRANSFER = 0.13;
const transfer = (sr, r) => { const [L, R] = duo(sr, 1.15), T = TRANSFER, x = noise(Math.ceil(sr * 0.34), r), y = noise(x.length, r); filt(x, 'bp', curve([[0, 420], [T, 3000], [0.34, 1100]]), 1.7, sr); filt(y, 'bp', curve([[0, 1600], [T, 6200], [0.34, 2600]]), 1.0, sr);
  for (let i = 0; i < x.length; i++) { const t = i / sr, e = t < T ? Math.pow(t / T, 1.3) : Math.exp(-(t - T) * 15), a = clamp(t / 0.26, 0, 1) * Math.PI / 2, v = (x[i] * 2.1 + y[i] * 0.7) * e * (0.68 + 0.32 * Math.sin(TAU * (34 * t + 60 * t * t))); L[i] += v * (0.35 + Math.cos(a)); R[i] += v * (0.35 + Math.sin(a)); }                   // the twist of the rope hums
  saws(L, R, sr, [0, 7, 12], 0, T + 0.05, 0.5, { r, voices: 3, cut: curve([[0, 500], [T, 5200]]), amp: curve([[0, 0], [T, 1], [T + 0.05, 0]]) }); saws(L, R, sr, [0, 7, 12, 19], T, 0.5, 0.62, { r, voices: 4, cut: curve([[0, 7500], [0.12, 2600], [0.5, 700]]), amp: curve([[0, 0], [0.004, 1], [0.12, 0.5], [0.5, 0]]) });
  bell(L, R, sr, 24, T, 0.62, 0.7, 1.7, -0.2); bell(L, R, sr, 31, T, 0.5, 0.55, 1.5, 0.25); bell(L, R, sr, 36, T + 0.055, 0.3, 0.6, 1, 0.1); for (const o of [L, R]) burst(o, sr, r, { at: T, dur: 0.06, f: 3000, q: 0.5, gain: 0.7, t60: 0.03 }); return tailOff(wet(L, R, sr, 0.35, { t60: 0.9, damp: 6500 }), sr, 0.2); };
const transferReady = (sr, r) => { const o = buf(sr, 0.12), f = note(24); modal(o, sr, [f, f * 2.4], [0.7, 0.22], [0.06, 0.025]); burst(o, sr, r, { dur: 0.008, f: 3400, q: 0.8, gain: 0.2, t60: 0.005 }); return tailOff(o, sr, 0.03); };

export const SFX = {
  jump: { fn: jump, n: 4, lv: -18.5, max: 2, rev: -20 }, preload: { fn: preload, n: 3, lv: -21, max: 1, rev: -26 }, land: { fn: land, n: 6, lv: -14.5, max: 2, rev: -18 },
  landHard: { fn: landHard, n: 4, lv: -10, max: 2, rev: -14, duck: [-4.5, 0.10, 0.45] }, landSoft: { fn: landSoft, n: 3, lv: -16, max: 2, rev: -16 }, landPerfect: { fn: perfectChime, n: 1, lv: -17, max: 2, key: true, rev: -14, with: ['landSoft', 1] },
  crash: { fn: crash, n: 3, lv: -9.5, max: 2, rev: -14, duck: [-8, 0.5, 1.2] }, bail: { fn: bail, n: 5, lv: -14.5, max: 4, rev: -18 }, chain: { fn: chain, n: 3, lv: -21, max: 2, rev: -22 }, spray: { fn: spray, n: 3, lv: -20, max: 3, rev: -22 }, whoosh: { fn: whoosh, n: 3, lv: -20, max: 3, rev: -18 },
  onDirt: { fn: onDirt, n: 4, lv: -18.5, max: 2, rev: -22 }, onRoad: { fn: onRoad, n: 3, lv: -17.5, max: 2, rev: -16 }, onTile: { fn: onTile, n: 3, lv: -16.5, max: 2, rev: -16 },
  onWood: { fn: onWood, n: 3, lv: -15.5, max: 2, rev: -16 }, onRock: { fn: onRock, n: 3, lv: -18, max: 2, rev: -16 }, onSnow: { fn: onSnow, n: 2, lv: -16, max: 2, rev: -22 }, onMetal: { fn: onMetal, n: 3, lv: -16, max: 2, rev: -14 },
  slowIn: { fn: slowIn, n: 2, lv: -23, max: 1, rev: -14, vary: 0.4 }, slowOut: { fn: slowOut, n: 2, lv: -24, max: 1, rev: -18, vary: 0.4 },
  flowUp: { fn: flowUp, n: 1, lv: -17, max: 1, rev: -16, vary: 0 },
  gear: { fn: gear, n: 1, lv: -19, max: 5, key: true, rev: -18, vary: 0 }, trick: { fn: trick, n: 1, lv: -18.5, max: 3, key: true, rev: -16, vary: 0 }, combo: { fn: combo, n: 1, lv: -18, max: 2, key: true, rev: -16, vary: 0 }, trickBig: { fn: trickBig, n: 1, lv: -13, max: 2, key: true, rev: -14, duck: [-3.5, 0.25, 0.9], vary: 0 },
  flow: { fn: flow, n: 1, lv: -13, max: 1, key: true, rev: -14, duck: [-3, 0.35, 0.7], vary: 0 }, checkpoint: { fn: checkpoint, n: 1, lv: -15.5, max: 1, key: true, rev: -14, duck: [-2.5, 0.4, 0.8], vary: 0 }, finish: { fn: finish, n: 1, lv: -12, max: 1, key: true, rev: -12, duck: [-9, 2.4, 1.5], vary: 0 }, medal: { fn: medal, n: 1, lv: -15.5, max: 1, key: true, rev: -14, duck: [-4, 1.0, 1.2], vary: 0 },
  count: { fn: count, n: 1, lv: -18, max: 2, key: true, rev: -18, vary: 0 }, go: { fn: go, n: 1, lv: -15.5, max: 1, key: true, rev: -14, vary: 0 },
  ui: { fn: ui, n: 1, lv: -24, max: 3, key: true, vary: 0.15 }, uiBack: { fn: uiBack, n: 1, lv: -24, max: 2, key: true, vary: 0 }, uiDeny: { fn: uiDeny, n: 1, lv: -22, max: 1, vary: 0 }, uiBuy: { fn: uiBuy, n: 1, lv: -18, max: 1, key: true, vary: 0 },
  cheer: { fn: cheer, n: 3, lv: -18, max: 2, rev: -16 }, cowbell: { fn: cowbell, n: 2, lv: -20, max: 2, rev: -16 }, airhorn: { fn: airhorn, n: 1, lv: -18, max: 1, rev: -14 }, pot: { fn: pot, n: 3, lv: -14, max: 3, rev: -16 }, crate: { fn: crate, n: 3, lv: -13.5, max: 3, rev: -16 },
  bird: { fn: bird, n: 2, lv: -22, max: 2, rev: -18 }, balloon: { fn: balloon, n: 1, lv: -18, max: 2, rev: -14 }, ferry: { fn: ferry, n: 1, lv: -17, max: 1, rev: -12 }, meow: { fn: meow, n: 3, lv: -20, max: 2, rev: -18 }, simit: { fn: simit, n: 2, lv: -21, max: 1, rev: -16 },
  firework: { fn: firework, n: 2, lv: -15, max: 3, rev: -12 }, snowPoof: { fn: snowPoof, n: 2, lv: -14.5, max: 3, rev: -20 }, splash: { fn: splash, n: 3, lv: -16, max: 3, rev: -18 },
  puddle: { fn: puddle, n: 4, lv: -21, max: 2, rev: -22, vary: 0.8 }, squelch: { fn: squelch, n: 4, lv: -20.5, max: 2, rev: -26, vary: 0.8 },
  dayiHey: { fn: dayiHey, rate: 32000, n: 3, lv: -13, max: 1, rev: -12, duck: [-3, 0.5, 0.4], vary: 0.5 }, dayiGrumble: { fn: dayiGrumble, rate: 32000, n: 3, lv: -19, max: 1, rev: -20, vary: 0.4 }, dayiYell: { fn: dayiYell, rate: 32000, n: 2, lv: -20, max: 1, rev: -12, vary: 0.4 }, teyzeShout: { fn: teyzeShout, rate: 32000, n: 2, lv: -14, max: 2, rev: -12, duck: [-2.5, 0.5, 0.4], vary: 0.6 },
  terlikThrow: { fn: terlikThrow, n: 2, lv: -19.5, max: 2, rev: -20 }, terlikHit: { fn: terlikHit, n: 2, lv: -12.5, max: 2, rev: -18, vary: 0.4 }, terlikMiss: { fn: terlikMiss, n: 2, lv: -16, max: 2, rev: -16 },
  bark: { fn: bark, rate: 32000, n: 3, lv: -14.5, max: 2, rev: -14, vary: 0.8 }, pant: { fn: pant, rate: 32000, n: 2, lv: -23, max: 1, rev: -26, vary: 0.5 }, teaGlass: { fn: teaGlass, n: 2, lv: -18, max: 2, rev: -18, vary: 0.4 },
  transfer: { fn: transfer, n: 1, lv: -14.5, max: 2, key: true, rev: -14, duck: [-2.5, 0.2, 0.6], vary: 0 }, transferReady: { fn: transferReady, n: 1, lv: -30, max: 1, key: true, vary: 0 },
};
export const HIDDEN = ['landSoft', 'onDirt', 'onRoad', 'onTile', 'onWood', 'onRock', 'onSnow', 'onMetal', 'slowIn', 'slowOut', 'flowUp'];      // building blocks that the engine adds by itself
export const GROUND = { dirt: 'onDirt', grass: 'onDirt', sand: 'onDirt', rock: 'onRock', ice: 'onRock', cobble: 'onRoad', asphalt: 'onRoad', concrete: 'onRoad', stone: 'onRoad', tile: 'onTile', wood: 'onWood', snow: 'onSnow', metal: 'onMetal' };

// Loudness of the loudest 60 ms, K-weighted: how loud a short sound feels
export function loudness(chs, sr) {
  const w = Math.round(0.06 * sr), n = chs[0].length, e = new Float64Array(Math.ceil(n / 64) + 1), c1 = coef('hs', 1680, 0.707, sr, 4), c2 = coef('hp', 38, 0.5, sr);
  for (const x of chs) { let a1 = 0, a2 = 0, b1 = 0, b2 = 0; for (let i = 0; i < n; i++) { const v = x[i], y = c1[0] * v + a1; a1 = c1[1] * v - c1[3] * y + a2; a2 = c1[2] * v - c1[4] * y; const z = c2[0] * y + b1; b1 = c2[1] * y - c2[3] * z + b2; b2 = c2[2] * y - c2[4] * z; e[i >> 6] += z * z; } }
  if (chs.length === 1) for (let i = 0; i < e.length; i++) e[i] *= 2;                                                                     // a mono sound plays on both sides
  const k = Math.max(1, Math.round(w / 64)); let s = 0, m = 0; for (let i = 0; i < e.length; i++) { s += e[i]; if (i >= k) s -= e[i - k]; if (s > m) m = s; } return -0.69 + 10 * Math.log10(m / (k * 64) + 1e-12);
}

// Renders variant v of a sound: [L] or [L, R], brought to its loudness, peaks held below -1 dB.
export function render(name, sr, v, rng) {
  const d = SFX[name], x = d.fn(sr, rng(name + ':' + v), v), chs = Array.isArray(x) ? x : [x]; let g = Math.pow(10, (d.lv - loudness(chs, sr)) / 20), p = 0; for (const c of chs) p = Math.max(p, peak(c));
  for (const c of chs) { mul(c, g); if (p * g > 0.89) for (let i = 0; i < c.length; i++) { const a = Math.abs(c[i]); if (a > 0.6) c[i] = Math.sign(c[i]) * (0.6 + 0.29 * Math.tanh((a - 0.6) / 0.29)); } }
  return chs;
}
