// Bike and ground: everything that happens at one moment while riding. Plain Float32Arrays like sfx.js, which lists these sounds.
// A blow (a contact of some ms, made of many small ones) shakes a body: strongly damped tones that are never twice the same. Around it flies what the blow sets free: air, grit, drops, chain.
// A phone plays nothing below 450 Hz, so every hit has its share between 500 and 1800 Hz; the deep part is for headphones.

import { Hub } from './rideSynth.js';
import { TAU, noise, filt, mul, add, peak, clamp, curve, fades, modal, osc, wander, panTo, fdn } from './dsp.js';

export const buf = (sr, s) => new Float32Array(Math.ceil(sr * s)), duo = (sr, s) => [buf(sr, s), buf(sr, s)];
// To full scale, then a soft limit: the hotter, the denser
function glue(x, hot) { const g = hot / Math.max(1e-6, ...x.map(peak)); for (const c of x) for (let i = 0; i < c.length; i++) c[i] = Math.tanh(c[i] * g); }
export const tailOff = (x, sr, s) => { for (const c of Array.isArray(x) ? x : [x]) fades(c, sr, 0.0003, s); return x; };
// Renders one layer on its own and places it in the stereo field
export function put(L, R, sr, p, at, len, fn) { const o = buf(sr, len); fn(o); fades(o, sr, 0.0002, 0.02); panTo(L, R, o, p, Math.round(at * sr)); }
export function thump(o, sr, at, f0, f1, t60, g = 1, tau = 0.03) { return osc(o, sr, 'sin', (t) => f1 + (f0 - f1) * Math.exp(-t / tau), (t) => g * Math.min(1, t / 0.0015) * Math.exp(-6.9 * t / t60), at, t60 * 1.2, 0.02); }

// ---- building blocks ---------------------------------------------------------------------------------------------------------
// ms: how long two things touch (short = hard and bright), rough: 0 one clean push … 1 many small ones
function blow(sr, r, ms, rough = 0.6) {
  const n = Math.max(4, Math.round(ms * 0.001 * sr)), x = new Float32Array(n); let e = 0; for (let i = 0; i < n; i++) { const u = (i + 0.5) / n; x[i] = (u < 0.15 ? u / 0.15 : Math.pow(1 - (u - 0.15) / 0.85, 1.6)) * (1 - rough + rough * 2 * (r() * 2 - 1)); e += x[i] * x[i]; } return mul(x, 1 / Math.sqrt(e));
}
// The blow x shakes a body [[Hz, ms until it is silent, strength], …], k: its size (higher = smaller), loose: how far the tones wander. Every tone reaches the strength in the table, the blow only decides how it gets there
function strike(o, sr, r, at, x, body, g = 1, k = 1, loose = 0.06) {
  const i0 = Math.round(at * sr), m = x.length; for (const [hz, ms, a] of body) {
    const f = hz * k * r.range(1 - loose, 1 + loose); if (f > sr * 0.45) continue; const T = ms * 0.001 * sr * r.range(0.75, 1.25), w = TAU * f / sr, d = Math.exp(-6.9078 / T), c1 = 2 * d * Math.cos(w), c2 = -d * d, n = Math.min(o.length, i0 + m + Math.ceil(T * 1.1));
    let re = 0, im = 0; for (let j = 0; j < m; j++) { re += x[j] * Math.cos(w * j); im += x[j] * Math.sin(w * j); } const b = a * g * r.range(0.65, 1.35) * (r() < 0.5 ? -1 : 1) * Math.sin(w) / Math.max(0.35, Math.hypot(re, im)); let y1 = 0, y2 = 0;
    for (let i = i0, j = 0; i < n; i++, j++) { const y = c1 * y1 + c2 * y2 + (j < m ? b * x[j] : 0); y2 = y1; y1 = y; o[i] += y; }
  } return o;
}
// The same body shaken for a while by x (something rolls or an engine runs): every tone gets as loud as x times its strength
function sing(o, sr, x, body, g = 1, k = 1) { for (const [hz, ms, a] of body) { const w = TAU * hz * k / sr; if (w > 2.8) continue; const d = Math.exp(-6.9078 / (ms * 0.001 * sr)), c1 = 2 * d * Math.cos(w), c2 = -d * d, b = a * g * Math.sin(w) * Math.sqrt(2 - 2 * d * d), n = Math.min(o.length, x.length); let y1 = 0, y2 = 0; for (let i = 0; i < n; i++) { const y = c1 * y1 + c2 * y2 + b * x[i]; y2 = y1; y1 = y; o[i] += y; } } return o; }
// What shakes a thing that rolls over stones: rate(t) edges a second, none like the other; once in a turn (turn a second) its heavy side comes down
function rolling(sr, r, dur, rate, turn, env, ms) { const x = buf(sr, dur); let ph = r(); for (let t = 0; t < dur - 0.01;) { const f = rate(t); ph += turn / f; add(x, blow(sr, r, ms * r.range(0.6, 1.6), 0.8), Math.round(t * sr), env(t) * (0.6 + 0.4 * Math.sin(TAU * ph)) * (0.25 + 1.5 * Math.pow(r(), 3))); t += r.range(0.55, 1.45) / f; } return x; }
// Noise that grows darker while it dies away, as every slap does: low-pass from f0 down to f1 (time constant tau), hp takes the bottom away
function hush(o, sr, r, at, { f0 = 8000, f1 = 500, tau = 0.015, t60 = 0.06, a = 0.0006, g = 1, hp = 0 } = {}) {
  const i0 = Math.round(at * sr), na = Math.max(1, a * sr), n = Math.min(o.length - i0, Math.ceil(na + t60 * 1.1 * sr)), d = Math.exp(-6.9078 / (t60 * sr)), ch = hp ? 1 - Math.exp(-TAU * hp / sr) : 0; let z1 = 0, z2 = 0, h = 0, c = 0, e = g;
  for (let i = 0; i < n; i++) { if (!(i & 15)) c = 1 - Math.exp(-TAU * (f1 + (f0 - f1) * Math.exp(-i / sr / tau)) / sr); z1 += c * (r() * 2 - 1 - z1); z2 += c * (z1 - z2); h += ch * (z2 - h); if (i > na) e *= d; o[i0 + i] += (z2 - h) * e * (i < na ? i / na : 1); } return o;
}
// Air, oil or cloth: a band of noise that trembles (shake: how fast, Hz; deep: how much)
function breath(o, sr, r, at, dur, f, q, g, env, shake = 40, deep = 0.5) { const n = Math.ceil(dur * sr), x = filt(noise(n, r), 'bp', f, q, sr), w = wander(n, sr, shake, r); for (let i = 0; i < n; i++) x[i] *= env(i / sr) * Math.max(0, 1 + deep * 1.7 * w[i]); return add(o, x, Math.round(at * sr), g); }
// One small piece touches: no tone, only a rough tick of its size (hz)
function grit(o, sr, r, at, hz, t60, a) { const i0 = Math.round(at * sr), w = TAU * Math.min(hz, sr * 0.4) / sr, d = Math.exp(-w / 3.2), c1 = 2 * d * Math.cos(w), c2 = -d * d, e = Math.exp(-6.9 / (t60 * sr)), n = Math.min(o.length - i0, Math.ceil(t60 * 1.3 * sr) + 12); let y1 = 0, y2 = 0, x1 = 0, g = a * (1 - d); for (let i = 0; i < n; i++) { const x = (r() * 2 - 1) * g; g *= e; const y = c1 * y1 + c2 * y2 + x - x1; x1 = x; y2 = y1; y1 = y; o[i0 + i] += y; } }
// Small hard pieces: gravel, shards, splinters. They come in clusters (heap: how many), a few loud ones among many quiet ones, most of them early
function grains(o, sr, r, { at = 0, dur = 0.3, n = 30, f = [1000, 4200], ms = [1, 4], g = 1, heap = 6, early = 2, close = 0.004 } = {}) {
  let c = 0, t = 0; for (let i = 0; i < n; i++) { if (r() < heap / n || !i) { c = Math.pow(r(), early) * dur; t = 0; } else t -= Math.log(1 - r()) * close; const u = (c + t) / dur; if (u > 1) continue; const a = g * Math.pow(1 - u, 1.1) * (0.1 + 0.9 * Math.pow(r(), 3)), hz = f[0] * Math.pow(f[1] / f[0], r()); grit(o, sr, r, at + c + t, hz, r.range(ms[0], ms[1]) * 0.0014, a * 2.6); } return o;
}

// ---- what is struck: [Hz, ms until it is silent, strength] ---------------------------------------------------------------------
// The bike: tyre with the air in it, links of the chain, hollow frame, fork or shock at the end of its travel, rim, handlebar, pedal, brake disc
const TYRE = [[98, 80, 0.9], [164, 66, 1], [243, 54, 1], [352, 44, 1], [487, 38, 1.15], [655, 32, 1.25], [840, 27, 1.05], [1090, 21, 0.75], [1420, 21, 0.26], [1850, 16, 0.18]], CHAIN = [[690, 18, 0.5], [1130, 16, 0.7], [1720, 13, 0.6], [2650, 14, 0.5], [3850, 13, 0.45], [5300, 11, 0.32], [7400, 8, 0.2], [10200, 5, 0.1]],
  FRAME = [[176, 60, 0.8], [262, 55, 0.9], [391, 48, 0.9], [548, 40, 0.8], [786, 30, 0.7], [1130, 22, 0.5], [1640, 15, 0.3]], STOP = [[198, 80, 0.9], [316, 70, 1], [489, 60, 1], [742, 50, 1], [1085, 40, 0.9], [1540, 30, 0.7], [2240, 20, 0.45], [3300, 12, 0.25]],
  RIM = [[402, 43, 0.7], [515, 42, 0.6], [655, 50, 0.85], [820, 41, 0.7], [986, 53, 0.9], [1115, 45, 0.7], [1290, 45, 0.7], [1470, 47, 0.8], [1770, 37, 0.6], [2130, 37, 0.7], [2510, 34, 0.6], [3060, 29, 0.5], [3600, 27, 0.4], [4350, 19, 0.3], [6100, 12, 0.18]], BAR = [[318, 53, 0.6], [396, 48, 0.6], [506, 55, 0.85], [585, 50, 0.7], [668, 46, 0.7], [742, 58, 0.9], [884, 50, 0.8], [1085, 50, 0.95], [1207, 45, 0.8], [1330, 39, 0.7], [1490, 43, 0.8], [1760, 38, 0.7], [2090, 37, 0.7], [2430, 32, 0.6], [2830, 29, 0.5], [3320, 24, 0.4], [3870, 21, 0.35], [5300, 14, 0.22], [7600, 9, 0.12]],
  PEDAL = [[352, 40, 0.5], [540, 38, 0.8], [815, 34, 0.9], [1210, 28, 0.9], [1790, 22, 0.75], [2650, 16, 0.5], [3900, 10, 0.3]], DISC = [[1180, 50, 0.4], [1730, 67, 0.6], [2110, 73, 0.6], [2760, 84, 0.8], [3390, 78, 0.8], [4230, 67, 0.7], [5180, 56, 0.6], [6400, 45, 0.45], [8100, 34, 0.3]];
// The ground: earth, a small stone, paving, rubber on asphalt, a clay tile, the roof under it, a plank
const EARTH = [[128, 60, 0.7], [205, 50, 0.8], [318, 40, 0.8], [470, 32, 0.7], [690, 24, 0.55], [960, 17, 0.35]], PEBBLE = [[820, 13, 1], [1370, 9, 0.8], [2190, 6, 0.5], [3420, 4, 0.3], [5100, 3, 0.15]],
  STONE = [[212, 34, 0.4], [305, 28, 0.6], [430, 23, 0.95], [610, 18, 1], [870, 14, 0.95], [1220, 10, 0.8], [1700, 7, 0.5], [2400, 5, 0.28], [3500, 3.5, 0.14]], PAT = [[298, 40, 0.6], [452, 34, 0.7], [640, 30, 0.85], [880, 25, 1], [1210, 20, 0.95], [1690, 15, 0.7], [2380, 11, 0.4]],
  CLAY = [[640, 34, 0.5], [975, 40, 0.8], [1430, 38, 0.8], [2090, 32, 0.8], [2870, 26, 0.65], [4010, 18, 0.5], [5600, 12, 0.35], [7900, 7, 0.2]], ROOF = [[146, 90, 0.8], [227, 80, 0.9], [342, 60, 0.7], [505, 44, 0.5], [760, 30, 0.35]], PLANK = [[112, 110, 0.6], [186, 95, 0.75], [287, 80, 0.8], [418, 64, 0.9], [610, 50, 1], [885, 38, 0.95], [1290, 26, 0.8], [1900, 17, 0.55], [2800, 11, 0.3]];
// Things on the way: a thin slat, hollow soft plastic, the exhaust of a small engine
const SLAT = [[430, 26, 0.5], [690, 22, 0.8], [1060, 18, 1], [1580, 14, 0.9], [2330, 10, 0.7], [3400, 7, 0.45], [5000, 4, 0.25]], HULL = [[240, 42, 0.6], [379, 37, 0.9], [554, 30, 1], [804, 23, 0.9], [1150, 17, 0.6], [1660, 11, 0.4], [2420, 7, 0.2]], PIPE = [[155, 51, 0.68], [260, 42, 0.9], [397, 34, 0.98], [602, 26, 0.95], [908, 20, 0.7], [1380, 15, 0.4], [2140, 10, 0.21], [3400, 6, 0.1]];
// Sheet metal: very many tones close together, two by two a little apart, so that they shimmer. ms: how long the ones around 300 Hz ring, short: how much sooner the high ones stop, top: Hz up to which all are alike, low: share of the deepest
function tin(r, ms, short, top, low) { const M = []; for (let f = 82; f < 6500; f *= r.range(1.03, 1.09)) { const t = ms * Math.pow(Math.max(f, 300) / 300, -short), a = 0.6 * (f < 300 ? low : f < top ? 1 : Math.pow(top / f, 1.4)) * r.range(0.35, 1.1); M.push([f, t, a], [f * r.range(1.004, 1.016), t * 0.8, a * 0.7]); } return M; }
// The rider: body, shell of the helmet
const BODY = [[92, 80, 0.8], [148, 70, 0.9], [226, 55, 0.8], [335, 44, 0.65], [498, 34, 0.5], [735, 26, 0.4], [1060, 18, 0.28]], SHELL = [[372, 40, 0.6], [521, 44, 1], [688, 40, 0.95], [905, 32, 0.7], [1240, 24, 0.5], [1710, 17, 0.35], [2450, 11, 0.2]];

// ---- parts of the bike ---------------------------------------------------------------------------------------------------------
// The rubber slaps, the carcass gives way, the air inside knocks
function tyre(o, sr, r, at, g, k = 1, ms = 4, snap = 1) { thump(o, sr, at, 190 * k, 70 * k, 0.12, 1.7 * g, 0.02); strike(o, sr, r, at, blow(sr, r, ms, 0.75), TYRE, g, k); hush(o, sr, r, at, { f0: 3300 * k, f1: 760 * k, tau: 0.009, t60: 0.065, hp: 400, a: 0.0012, g: 4 * g * snap }); }
// The chain hits the frame: its links come down one after the other
function chain1(o, sr, r, at, g) { const k = r.range(0.92, 1.1), n = 2 + Math.floor(r() * 4); let t = at; for (let i = 0; i < n; i++) { strike(o, sr, r, t, blow(sr, r, r.range(0.25, 0.6), 0.8), CHAIN, g * (i ? r.range(0.25, 0.7) : 1), k, 0.1); t += r.range(0.0015, 0.006); } }
function chains(o, sr, r, at, n, span, g) { let t = 0; for (let i = 0; i < n; i++) { chain1(o, sr, r, at + t, g * Math.pow(0.72, i) * r.range(0.6, 1.1)); t += span / n * r.range(0.5, 1.5); } }
// A shoe or a hand finds its place: a short dry knock on the pedal
function clack1(o, sr, r, at, g, k = 1) { strike(o, sr, r, at, blow(sr, r, 0.8, 0.7), PEDAL, g, k, 0.08); hush(o, sr, r, at, { f0: 5000, f1: 1300, tau: 0.004, t60: 0.02, hp: 600, g: 1.4 * g }); }
// Oil is pushed through the dampers, on the way in and, slower, on the way out
function oil(o, sr, r, at, g, len = 0.11, back = 0.2) { const k = r.range(0.88, 1.14); breath(o, sr, r, at, len, curve([[0, 2300 * k], [len, 1050 * k]]), 0.9, g, curve([[0, 0], [len * 0.18, 1], [len * 0.6, 0.5], [len, 0]]), 90, 0.35); if (back) breath(o, sr, r, at + len * 0.95, back, curve([[0, 850 * k], [back, 1700 * k]]), 1.1, g * 0.4, curve([[0, 0], [back * 0.3, 1], [back, 0]]), 60, 0.4); }

// ---- landings ----------------------------------------------------------------------------------------------------------------
// Rear and front wheel come down a moment apart (gap). k: pitch, ms: hardness of the contact, snap: slap of the rubber, stroke: dampers, parts: chain and frame, stop: fork and shock at the end of their travel, rim: the tyre goes flat and the rim answers
function down(L, R, sr, r, { gap, k, g = 1, ms, snap, stroke, parts, stop = 0, rim = 0 }) {
  const w = r() < 0.65 ? -0.25 : 0.25, k2 = k * r.range(0.9, 1.12), g2 = g * r.range(0.6, 0.95);
  put(L, R, sr, w, 0, 0.3, (o) => tyre(o, sr, r, 0, g, k, ms, snap)); put(L, R, sr, -w, gap, 0.3, (o) => tyre(o, sr, r, 0, g2, k2, ms * r.range(0.8, 1.3), snap));
  for (const o of [L, R]) oil(o, sr, r, 0.006, 2.2 * stroke, r.range(0.09, 0.14), r.range(0.16, 0.26));
  if (stop) { put(L, R, sr, w * 0.4, r.range(0.022, 0.032), 0.2, (o) => { strike(o, sr, r, 0, blow(sr, r, 1.3, 0.6), STOP, 0.7 * stop, r.range(0.9, 1.05)); hush(o, sr, r, 0, { f0: 8000, f1: 900, tau: 0.006, t60: 0.05, hp: 300, g: 2.6 * stop }); }); put(L, R, sr, -w * 0.4, r.range(0.036, 0.055), 0.2, (o) => strike(o, sr, r, 0, blow(sr, r, 1.8, 0.6), STOP, 0.5 * stop, r.range(0.68, 0.8))); }
  if (rim) put(L, R, sr, w, r.range(0.004, 0.012), 0.2, (o) => strike(o, sr, r, 0, blow(sr, r, 0.5, 0.7), RIM, 0.34 * rim, r.range(0.9, 1.1), 0.1));
  put(L, R, sr, -0.3, gap + 0.02, 0.4, (o) => { strike(o, sr, r, 0, blow(sr, r, 1, 0.7), FRAME, 0.3 * parts, r.range(0.9, 1.1)); chains(o, sr, r, r.range(0.012, 0.04), 1 + Math.round(r() * 2 + parts), r.range(0.07, 0.16), 0.28 * parts); });
}
// The first CLEAN takes are for perfect landings: both wheels at once, nothing rattles. In the others one wheel comes late and the bike complains
export const CLEAN = 3;
export const land = (sr, r, v) => { const [L, R] = duo(sr, 0.55), ok = v < CLEAN; down(L, R, sr, r, { gap: ok ? r.range(0.007, 0.016) : r.range(0.024, 0.062), k: r.range(0.9, 1.15), ms: r.range(3, 5), snap: r.range(0.8, 1.2), stroke: ok ? r.range(0.5, 0.7) : r.range(0.3, 0.5), parts: ok ? r.range(0.2, 0.4) : r.range(0.7, 1.1) }); glue([L, R], 1.1); return tailOff([L, R], sr, 0.1); };
export const landHard = (sr, r, v) => { const [L, R] = duo(sr, 0.75), ok = v < CLEAN; down(L, R, sr, r, { gap: ok ? r.range(0.005, 0.012) : r.range(0.016, 0.045), k: r.range(0.78, 0.94), g: 1.1, ms: r.range(3.5, 6), snap: r.range(1.1, 1.5), stroke: r.range(0.7, 1), parts: ok ? r.range(0.45, 0.7) : r.range(1.1, 1.6), stop: ok ? r.range(0.5, 0.75) : r.range(0.85, 1.2), rim: ok ? 0 : r.range(0.5, 1) }); for (const o of [L, R]) thump(o, sr, 0, 118, 47, 0.26, 0.6, 0.035); glue([L, R], 1.6); return tailOff([L, R], sr, 0.14); };
export const landSoft = (sr, r) => { const [L, R] = duo(sr, 0.4); down(L, R, sr, r, { gap: r.range(0.014, 0.05), k: r.range(1.05, 1.28), g: 0.7, ms: r.range(4, 7), snap: r.range(0.55, 0.8), stroke: r.range(0.3, 0.5), parts: r.range(0.12, 0.3) }); glue([L, R], 0.7); return tailOff([L, R], sr, 0.1); };

// What the ground adds. at/p: when and where the two wheels touch it
const both = (r, lo = 0.012, hi = 0.04) => [[0, r.range(-0.4, -0.2), 1], [r.range(lo, hi), r.range(0.2, 0.4), r.range(0.55, 0.9)]];
// Hard earth gives way with a dull "pof", its loose top flies up: grains in clusters, single stones, dust
export const onDirt = (sr, r) => { const [L, R] = duo(sr, 0.62), k = r.range(0.88, 1.14);
  for (const [at, p, g] of both(r)) put(L, R, sr, p, at, 0.2, (o) => { strike(o, sr, r, 0, blow(sr, r, 7, 0.85), EARTH, 0.7 * g, k, 0.1); hush(o, sr, r, 0, { f0: 1800 * k, f1: 400 * k, tau: 0.026, t60: 0.12, hp: 140, a: 0.003, g: 5 * g }); });
  for (const o of [L, R]) { breath(o, sr, r, 0.006, 0.36, curve([[0, 1900 * k], [0.12, 1500 * k], [0.36, 1100 * k]]), 0.7, 0.6, curve([[0, 0], [0.02, 1], [0.09, 0.45], [0.36, 0]]), 70, 0.7); grains(o, sr, r, { at: 0.004, dur: r.range(0.26, 0.42), n: 60, f: [700, 3300], ms: [1, 3.8], g: 1.2, heap: 9 }); }
  for (let i = 0, n = 2 + Math.floor(r() * 3); i < n; i++) put(L, R, sr, r.range(-0.8, 0.8), 0.09 + r() * 0.34, 0.08, (o) => strike(o, sr, r, 0, blow(sr, r, 0.4), PEBBLE, r.range(0.2, 0.5), r.range(0.8, 1.6), 0.12)); return tailOff([L, R], sr, 0.1); };
// Paving stones: a hard dry "tak", each wheel takes two stones, now and then one rocks in its bed
export const onStone = (sr, r) => { const [L, R] = duo(sr, 0.42), k = r.range(0.86, 1.14);
  for (const [at, p, g] of both(r)) put(L, R, sr, p, at, 0.2, (o) => { for (let i = 0, t = 0; i < 3; i++) { const a = g * (i ? r.range(0.35, 0.8) : 1); strike(o, sr, r, t, blow(sr, r, r.range(1.6, 3), 0.75), STONE, 0.7 * a, k * r.range(0.82, 1.2), 0.1); hush(o, sr, r, t, { f0: 4200, f1: 1100, tau: 0.006, t60: 0.03, hp: 500, a: 0.0008, g: 2.6 * a }); t += r.range(0.007, 0.022); } });
  if (r() < 0.7) { let t = r.range(0.07, 0.1), g = 0.4; put(L, R, sr, r.range(-0.4, 0.4), 0, 0.4, (o) => { for (let i = 0; i < 3; i++) { strike(o, sr, r, t, blow(sr, r, 2.2, 0.5), STONE, g, k * 0.62, 0.05); t += r.range(0.028, 0.045); g *= 0.5; } }); } for (const o of [L, R]) grains(o, sr, r, { at: 0.004, dur: 0.2, n: 14, f: [1300, 4600], ms: [0.8, 2.4], g: 0.35, heap: 4 }); glue([L, R], 1.5); return tailOff([L, R], sr, 0.06); };
// Asphalt and concrete: a flat "pat" of rubber, then a short scrub until the wheels turn as fast as the ground
export const onRoad = (sr, r) => { const [L, R] = duo(sr, 0.34), k = r.range(0.88, 1.14);
  for (const [at, p, g] of both(r)) put(L, R, sr, p, at, 0.2, (o) => { strike(o, sr, r, 0, blow(sr, r, 2.4, 0.8), PAT, 0.7 * g, k, 0.08); hush(o, sr, r, 0, { f0: 4600 * k, f1: 1200 * k, tau: 0.007, t60: 0.042, hp: 450, a: 0.0008, g: 3.4 * g });
    const len = r.range(0.05, 0.09), n = Math.ceil(len * sr), x = noise(n, r), w = wander(n, sr, 210, r), f = r.range(980, 1350); filt(x, 'bp', (t) => f * (1.08 - 0.3 * t / len) * (1 + 0.05 * w[Math.min(n - 1, Math.round(t * sr))]), 9, sr); for (let i = 0; i < n; i++) x[i] *= Math.max(0, 0.5 + w[i]) * Math.min(1, i / (0.006 * sr)) * Math.pow(1 - i / n, 0.7); add(o, x, Math.round(0.008 * sr), 2.2 * g); });
  glue([L, R], 1.5); return tailOff([L, R], sr, 0.05); };
// Clay tiles: some are struck, their neighbours chatter after them, faster and weaker; one may crack
export const onTile = (sr, r) => { const [L, R] = duo(sr, 0.62), tile = (at, g, k, p, ms = 0.35) => put(L, R, sr, p, at, 0.14, (o) => { strike(o, sr, r, 0, blow(sr, r, ms, 0.6), CLAY, g, k, 0.09); });
  for (const [at, p, g] of both(r, 0.018, 0.045)) { put(L, R, sr, p, at, 0.25, (o) => strike(o, sr, r, 0, blow(sr, r, 3, 0.7), ROOF, 0.6 * g)); for (let i = 0; i < 4; i++) tile(at + i * r.range(0.002, 0.008), g * r.range(0.35, 0.8), r.range(0.75, 1.3), p + r.range(-0.3, 0.3)); }
  for (let j = 0; j < 3; j++) { const k = r.range(0.85, 1.5), p = r.range(-0.8, 0.8); let t = r.range(0.04, 0.12), dt = r.range(0.03, 0.06), g = r.range(0.25, 0.5); while (t < 0.5 && g > 0.03) { tile(t, g, k * r.range(0.97, 1.03), p); t += dt; dt *= r.range(0.74, 0.92); g *= 0.72; if (dt < 0.006) break; } }
  for (const o of [L, R]) grains(o, sr, r, { at: 0.01, dur: 0.4, n: 26, f: [2200, 7500], ms: [0.8, 3], g: 0.3, heap: 7 }); return tailOff([L, R], sr, 0.08); };
// Planks: hollow, every plank another pitch, the loose ones knock once more
export const onWood = (sr, r) => { const [L, R] = duo(sr, 0.6);
  for (const [at, p, g] of both(r, 0.016, 0.045)) put(L, R, sr, p, at, 0.4, (o) => { const k = r.range(0.84, 1.2); strike(o, sr, r, 0, blow(sr, r, 2.2, 0.6), PLANK, 0.8 * g, k, 0.05); hush(o, sr, r, 0, { f0: 5000, f1: 900, tau: 0.007, t60: 0.045, hp: 450, g: 3 * g }); });
  let t = r.range(0.06, 0.09), g = 0.42; for (let i = 0; i < 4; i++) { put(L, R, sr, r.range(-0.6, 0.6), t, 0.16, (o) => strike(o, sr, r, 0, blow(sr, r, 1, 0.6), PLANK, g, r.range(1.35, 2.3), 0.09)); t += r.range(0.03, 0.06); g *= 0.62; } return tailOff([L, R], sr, 0.08); };
// Living rock: harder and higher than paving, chips jump away
export const onRock = (sr, r) => { const [L, R] = duo(sr, 0.46), k = r.range(0.9, 1.2);
  for (const [at, p, g] of both(r)) put(L, R, sr, p, at, 0.14, (o) => { strike(o, sr, r, 0, blow(sr, r, 1.6, 0.8), STONE, 0.7 * g, 1.3 * k, 0.12); hush(o, sr, r, 0, { f0: 5200, f1: 1400, tau: 0.005, t60: 0.034, hp: 600, g: 2.6 * g }); });
  for (let i = 0, n = 4 + Math.floor(r() * 5); i < n; i++) { const u = r(), kk = r.range(1, 2.1), p = r.range(-0.8, 0.8); let t = 0.03 + u * 0.22, g = r.range(0.15, 0.45); for (let j = 0; j < 3; j++) { put(L, R, sr, p, t, 0.06, (o) => strike(o, sr, r, 0, blow(sr, r, 0.35), PEBBLE, g, kk, 0.05)); t += r.range(0.025, 0.055); g *= 0.55; } } for (const o of [L, R]) grains(o, sr, r, { at: 0.004, dur: 0.24, n: 22, f: [1500, 5500], ms: [0.8, 2.6], g: 0.5 }); glue([L, R], 1.5); return tailOff([L, R], sr, 0.06); };
// Container roofs and car bodies: sheet metal booms in many tones close together, bends, and rattles in its seams
export const onMetal = (sr, r) => { const [L, R] = duo(sr, 0.95), k = r.range(0.88, 1.14), M = []; for (let i = 0, f = 62; f < 5200; i++) { M.push([f, 900 * Math.pow(f / 62, -0.45), (f < 120 ? 0.75 : f < 1400 ? 0.62 : 0.62 * Math.pow(1400 / f, 0.9)) * r.range(0.35, 1.1)]); f *= r.range(1.06, 1.17); }
  for (const [at, p, g] of both(r, 0.02, 0.05)) put(L, R, sr, p, at, 0.85, (o) => { strike(o, sr, r, 0, blow(sr, r, 1.4, 0.7), M, 0.42 * g, k, 0.02); hush(o, sr, r, 0, { f0: 4200, f1: 1100, tau: 0.006, t60: 0.04, hp: 350, g: 1.3 * g }); });
  for (const o of [L, R]) for (let i = 0, t = 0.05, g = 0.32; i < 7; i++) { strike(o, sr, r, t, blow(sr, r, 1, 0.8), RIM, 0.7 * g, r.range(0.6, 1.1), 0.1); t += r.range(0.018, 0.05); g *= 0.76; } return tailOff([L, R], sr, 0.12); };
// Fresh snow: a deep "fump", then it creaks while it is pressed together
export const onSnow = (sr, r) => { const [L, R] = duo(sr, 0.6), k = r.range(0.9, 1.12); for (const o of [L, R]) { hush(o, sr, r, 0, { f0: 2200 * k, f1: 330, tau: 0.04, t60: 0.17, a: 0.003, g: 3.4 }); breath(o, sr, r, 0.01, 0.5, 3300 * k, 0.5, 0.6, curve([[0, 0], [0.03, 1], [0.12, 0.45], [0.5, 0]]), 40, 0.4); grains(o, sr, r, { at: 0.006, dur: 0.26, n: 70, f: [900, 2600], ms: [1.6, 3.4], g: 0.7, heap: 5, close: 0.0028 }); } return tailOff([L, R], sr, 0.08); };
// Grass and leaves: soft, with a rustle
export const onGrass = (sr, r) => { const [L, R] = duo(sr, 0.5), k = r.range(0.88, 1.14); for (const [at, p, g] of both(r)) put(L, R, sr, p, at, 0.2, (o) => { strike(o, sr, r, 0, blow(sr, r, 9, 0.85), EARTH, 0.7 * g, 0.86 * k, 0.1); hush(o, sr, r, 0, { f0: 1700 * k, f1: 380 * k, tau: 0.02, t60: 0.08, hp: 150, a: 0.003, g: 2.6 * g }); });
  for (const o of [L, R]) { breath(o, sr, r, 0.004, 0.42, curve([[0, 5200 * k], [0.42, 3400 * k]]), 0.7, 0.75, curve([[0, 0], [0.015, 1], [0.08, 0.5], [0.42, 0]]), 120, 0.75); grains(o, sr, r, { at: 0.004, dur: 0.34, n: 60, f: [2600, 8000], ms: [0.5, 1.6], g: 0.5, heap: 9 }); } return tailOff([L, R], sr, 0.08); };

// ---- water and mud -----------------------------------------------------------------------------------------------------------
// A drop that falls into water: a tiny click, then the bubble it leaves behind sings, a little higher while it shrinks
function drop(o, sr, r, at, f, g) {
  const T = clamp(48 / f, 0.01, 0.08) * r.range(0.7, 1.4) * sr, up = r.range(0.04, 0.2), i0 = Math.round(at * sr), n = Math.min(o.length - i0, Math.ceil(T * 1.1)), na = 0.0006 * sr, d = Math.exp(-6.9 / T), p = r() * TAU; let x = g * Math.sin(p), y = g * Math.cos(p), c = 0, s = 0;
  for (let i = 0; i < n; i++) { if (!(i & 31)) { const w = TAU * f * (1 + up * i / T) / sr; c = d * Math.cos(w); s = d * Math.sin(w); } const q = x * c + y * s; y = y * c - x * s; x = q; o[i0 + i] += i < na ? x * i / na : x; }
}
// Many bubbles at once: they make water sound wet. The big ones are deep and rare
function foam(o, sr, r, at, dur, n, f, g, env) { for (let i = 0; i < n; i++) { const u = r() * dur, hz = f[0] * Math.pow(f[1] / f[0], Math.pow(r(), 0.7)); drop(o, sr, r, at + u, hz, g * env(u) * Math.sqrt(f[0] / hz) * (0.15 + 0.85 * Math.pow(r(), 3))); } }
// A curtain of water tears: holes that grow while it flies
const torn = (r, dur) => { const p = [[0, 1]]; for (let t = 0.012; t < dur; t += r.range(0.012, 0.042)) p.push([t, 1 - Math.min(0.8, 0.15 + 0.9 * t / dur) * Math.pow(r(), 1.2)]); return curve(p); };
// Water in the air is no even hiss but hundreds of drops that tear off and land: a crowd of tiny strokes (n) on a thin veil. f: [low, high] Hz; the sound opens within a moment and stays bright while the drops fall
function spray1(o, sr, r, at, dur, n, f, g, env, veil = 0.3) {
  const arc = curve([[0, 0.55], [dur * 0.1, 1.05], [dur, 1]]);
  for (let i = 0; i < n; i++) { const u = r() * dur, a = env(u); if (a < 0.01) continue; const hz = arc(u) * f[0] * Math.pow(f[1] / f[0], r()); modal(o, sr, [hz, hz * r.range(1.3, 1.9)], [g * a * (0.12 + 0.88 * Math.pow(r(), 4)), g * a * 0.2 * r()], r.range(0.0012, 0.004), at + u); }
  if (veil) breath(o, sr, r, at, dur, (t) => arc(t) * Math.sqrt(f[0] * f[1]), 0.6, veil * g, env, 160, 0.8);
}
// A tyre cuts through a puddle: it slaps the water, a sheet opens on both sides, tears, and falls back in handfuls on stones, frame and shoes.
// big: how much water, deep: 0 a film … 1 a hole full of it (bubbles, a gulp), soft: 1 = the edge is only brushed, no slap, more: another puddle right behind it
function wade(L, R, sr, r, { big = 0.7, deep = 0.3, soft = 0, more = null }, at = 0, g = 1) {
  const k = r.range(0.9, 1.14) * (1.14 - 0.32 * deep), side = r() < 0.5 ? 0 : 1, len = (0.09 + 0.2 * big) * r.range(0.85, 1.2), rise = 0.009 + 0.045 * soft, hit = g * (1 - soft);
  if (hit > 0.1) put(L, R, sr, 0.3 * side - 0.15, at, 0.12, (o) => { hush(o, sr, r, 0, { f0: 2100 * k, f1: 480 * k, tau: 0.012, t60: 0.05 + 0.03 * big, hp: 220, a: 0.004, g: (2 + 2 * big) * hit }); strike(o, sr, r, 0.001, blow(sr, r, 5, 0.9), EARTH, (0.14 + 0.16 * deep) * hit, 1.35 * k, 0.12); });
  [L, R].forEach((o, i) => { const q = g * (i === side ? 1 : r.range(0.35, 0.75)), a = at + 0.003 + r.range(0, 0.02), T = len * 2.2, e = curve([[0, 0], [rise, 1], [rise + len * 0.4, r.range(0.4, 0.7)], [len * 1.4, 0.13], [T, 0]]), hole = torn(r, T), env = (t) => e(t) * hole(t);
    spray1(o, sr, r, a, T, Math.round(110 + 230 * big), [1200 * k, 8000 * k], 0.85 * q, env, 0.8); foam(o, sr, r, a + 0.008, len * 1.7, Math.round(40 + 90 * deep), [560 * k, 3800 * k], (0.24 + 0.2 * deep) * q, env); });
  if (deep > 0.5) put(L, R, sr, 0, at + r.range(0.03, 0.06), 0.2, (o) => { for (let i = 0, t = 0; i < 2 + r() * 2; i++) { drop(o, sr, r, t, r.range(300, 640), 0.26 * deep * g * r.range(0.5, 1)); t += r.range(0.018, 0.05); } });
  for (let i = 0, n = Math.round(1.4 + 2.6 * big + r()); i < n; i++) { const u = r(), p = r.range(-0.9, 0.9); let t = at + 0.07 + u * (0.14 + 0.26 * big), a = g * (1 - 0.55 * u) * r.range(0.4, 1); for (let m = 1 + r() * 5; m > 0; m--) { put(L, R, sr, p, t, 0.06, (o) => { if (r() < 0.5) drop(o, sr, r, 0, r.range(1200, 3400), 0.17 * a); else { hush(o, sr, r, 0, { f0: 6000, f1: r.range(900, 2400), tau: 0.003, t60: 0.014, hp: 500, g: 1.1 * a }); strike(o, sr, r, 0, blow(sr, r, 0.7), PEBBLE, 0.08 * a, r.range(0.7, 1.2)); } }); t += r.range(0.006, 0.026); a *= r.range(0.5, 1.1); } }
  if (more) wade(L, R, sr, r, more, at + r.range(0.075, 0.115), g * 0.75);
}
// Every variant is another puddle: right through it, a flat one at speed, a deep hole, a long soft sheet, two in a row; and the small ones
const POOLS = [{ big: 0.75, deep: 0.4 }, { big: 0.55, deep: 0.15 }, { big: 0.8, deep: 1 }, { big: 1, deep: 0.55, soft: 0.7 }, { big: 0.45, more: { big: 0.6, deep: 0.5, soft: 0.3 } }], DABS = [{ big: 0.1, deep: 0, soft: 1 }, { big: 0.12, deep: 0.7 }, { big: 0.25, deep: 0.1, soft: 0.5 }, { big: 0, deep: 0.2, more: { big: 0.05, soft: 0.6 } }];
export const puddle = (sr, r, v) => { const [L, R] = duo(sr, 0.78); wade(L, R, sr, r, POOLS[v]); return tailOff([L, R], sr, 0.12); };
export const puddleS = (sr, r, v) => { const [L, R] = duo(sr, 0.45); wade(L, R, sr, r, DABS[v]); return tailOff([L, R], sr, 0.08); };
// Bike and rider land in it: a flat slap, the hollow in the water closes with a deep gulp, everything that went up comes down again
export const splash = (sr, r) => { const [L, R] = duo(sr, 1.15), k = r.range(0.88, 1.14);
  put(L, R, sr, 0, 0, 0.3, (o) => { thump(o, sr, 0, 140 * k, 66, 0.12, 0.35, 0.02); hush(o, sr, r, 0, { f0: 5200 * k, f1: 620 * k, tau: 0.014, t60: 0.1, hp: 200, a: 0.0015, g: 5 }); for (let i = 0; i < 3; i++) drop(o, sr, r, 0.05 + i * r.range(0.02, 0.045), r.range(330, 720), 0.24); });
  for (const o of [L, R]) { spray1(o, sr, r, r.range(0.002, 0.012), 0.6, 520, [1000 * k, 7600 * k], 0.85, curve([[0, 0], [r.range(0.02, 0.035), 1], [0.14, 0.55], [0.3, 0.2], [0.6, 0]]), 0.9); spray1(o, sr, r, 0.18, 0.85, 130, [1500, 6500], 0.5, curve([[0, 0], [r.range(0.1, 0.2), 1], [0.4, 0.4], [0.85, 0]]), 0.1); }
  for (let i = 0; i < 22; i++) { const u = Math.pow(r(), 1.3); put(L, R, sr, r.range(-0.9, 0.9), 0.1 + u * 0.85, 0.08, (o) => drop(o, sr, r, 0, r.range(700, 3200), 0.2 * (1 - 0.7 * u) * r.range(0.3, 1))); } return tailOff([L, R], sr, 0.15); };
// Wet stones: the film of water is pressed out under the tyres with a bright "çlap", fine spray, some drops
export const onWet = (sr, r) => { const [L, R] = duo(sr, 0.42), k = r.range(0.88, 1.14); for (const [at, p, g] of both(r)) put(L, R, sr, p, at, 0.12, (o) => hush(o, sr, r, 0, { f0: 11000, f1: 1900 * k, tau: 0.012, t60: 0.07, hp: 900, g: 2.6 * g }));
  for (const o of [L, R]) spray1(o, sr, r, 0.004, 0.26, 200, [1900 * k, 9000], 0.75, curve([[0, 0], [0.01, 1], [0.08, 0.4], [0.26, 0]]), 0.5); for (let i = 0; i < 5; i++) put(L, R, sr, r.range(-0.8, 0.8), 0.1 + r() * 0.24, 0.05, (o) => drop(o, sr, r, 0, r.range(1300, 3300), 0.12)); return tailOff([L, R], sr, 0.08); };
// Mud lets go: a pop whose pitch rises while the hole opens
function pop(o, sr, r, at, f, g) { const len = r.range(0.01, 0.026), up = r.range(1.2, 2.2); osc(o, sr, 'sin', (t) => f * (1 + up * Math.min(1, t / len)), (t) => g * Math.min(1, t / (len * 0.35)) * Math.exp(-3.2 * Math.max(0, t / len - 0.35)), at, len * 2, r()); hush(o, sr, r, at + len * 0.3, { f0: 2600, f1: 700, tau: 0.004, t60: 0.02, hp: 300, a: 0.001, g: g * 1.6 }); }
// The mud holds the tyre: a gap opens, air and water are sucked in through it, a wet crackle of hundreds of tiny bubbles (rate per second) in a hollow that sings higher and higher, until it lets go
function suck(o, sr, r, at, f, len, g, rate = 420) {
  const n = Math.ceil(len * sr), x = noise(n, r), f1 = f * r.range(1.5, 2.3), up = curve([[0, f], [len * 0.6, f + (f1 - f) * 0.4], [len, f1]]), e = curve([[0, 0], [len * 0.12, 0.6], [len * 0.5, 0.45], [len * 0.88, 1], [len, 0]]); for (let i = 0; i < n; i++) x[i] = x[i] * 0.05 + (r() < rate / sr ? (r() < 0.5 ? -1 : 1) * (0.15 + 1.6 * Math.pow(r(), 3)) : 0);
  const y = filt(x.slice(), 'bp', (t) => 2.5 * up(t), 3.2, sr), z = filt(x, 'bp', up, 3, sr); for (let i = 0; i < n; i++) z[i] = (z[i] + 0.75 * y[i]) * e(i / sr); add(o, z, Math.round(at * sr), 34 * g); pop(o, sr, r, at + len * 0.86, f1 * 0.75, 0.26 * g);
}
// A tyre goes through mud. big: how deep it sinks in, n: how often it is held and lets go, long: for how long, wet: water stands on it. A dull smack first; at the end lumps fall and hit the frame
function wallow(L, R, sr, r, { big = 0.7, n = 4, long = 0.03, wet = 0 }) {
  const k = r.range(0.86, 1.18); let t = r.range(0.03, 0.055);
  put(L, R, sr, r.range(-0.2, 0.2), 0, 0.2, (o) => { hush(o, sr, r, 0, { f0: 1500 * k, f1: 260 * k, tau: 0.014, t60: 0.07 + 0.05 * big, hp: 110, a: 0.008, g: 2.4 + 2 * big }); strike(o, sr, r, 0, blow(sr, r, 9, 0.9), EARTH, 0.2 + 0.18 * big, 0.9 * k, 0.12); });
  for (let i = 0; i < n; i++) { const len = long * r.range(0.6, 1.6), g = (1 - 0.6 * i / n) * r.range(0.45, 1); put(L, R, sr, r.range(-0.5, 0.5), t, len + 0.08, (o) => suck(o, sr, r, 0, r.range(270, 560) * k * (1 + 0.25 * i / n), len, g)); t += len * r.range(0.7, 1.3) + r.range(0.004, 0.035); }
  for (const o of [L, R]) { const h = torn(r, 0.3), e = curve([[0, 0], [0.02, 1], [0.12, 0.4], [0.3, 0]]); if (wet) spray1(o, sr, r, 0.01, 0.3, 90, [900, 5200], 0.6 * wet, (u) => e(u) * h(u), 0.5); foam(o, sr, r, 0.02, 0.26, Math.round(16 + 24 * big), [320 * k, 2200 * k], 0.4 + 0.2 * wet, e); }
  for (let i = 0, m = Math.round(1 + 4 * big + 2 * r()); i < m; i++) put(L, R, sr, r.range(-0.8, 0.8), 0.13 + Math.pow(r(), 1.2) * (0.16 + 0.26 * big), 0.09, (o) => { const g = r.range(0.2, 0.8); hush(o, sr, r, 0, { f0: r.range(1400, 3200), f1: 380, tau: 0.006, t60: 0.034, hp: 180, a: 0.001, g: 2.4 * g }); strike(o, sr, r, 0, blow(sr, r, 3, 0.8), EARTH, 0.24 * g, r.range(1.3, 2.1), 0.1); });
}
const BOGS = [{ n: 3, long: 0.07 }, { big: 0.9, n: 2, long: 0.13 }, { big: 0.6, n: 2, long: 0.09, wet: 1 }, { big: 0.55, n: 5, long: 0.04 }, { big: 1, n: 3, long: 0.1, wet: 0.4 }], DAUBS = [{ big: 0.2, n: 2, long: 0.035, wet: 0.6 }, { big: 0.1, n: 3, long: 0.04, wet: 0.3 }, { big: 0.05, n: 1, long: 0.09 }, { big: 0.15, n: 2, long: 0.045, wet: 0.5 }];
export const squelch = (sr, r, v) => { const [L, R] = duo(sr, 0.62); wallow(L, R, sr, r, BOGS[v]); glue([L, R], 1.8); return tailOff([L, R], sr, 0.1); };
export const squelchS = (sr, r, v) => { const [L, R] = duo(sr, 0.42); wallow(L, R, sr, r, DAUBS[v]); glue([L, R], 1.8); return tailOff([L, R], sr, 0.08); };

// ---- take-off and tricks -----------------------------------------------------------------------------------------------------
// Cloth in the wind: it cracks when it is pulled tight, then flutters
function cloth(L, R, sr, r, at, dur, g, f = 1) { for (const o of [L, R]) { const k = f * r.range(0.9, 1.12), n = Math.ceil(dur * sr), x = filt(noise(n, r), 'bp', curve([[0, 700 * k], [dur * 0.25, 1500 * k], [dur, 620 * k]]), 0.8, sr); let ph = r(); const rate = r.range(17, 26); for (let i = 0; i < n; i++) { const t = i / n; ph += rate * (1 + 0.5 * t) / sr; const q = 1 - ph % 1; x[i] *= (0.25 + 0.9 * q * q * q) * Math.min(1, t / 0.12) * (1 - t) * (1 - 0.2 * t); } add(o, x, Math.round(at * sr), 2.2 * g); } }
// The tyres let go of the ground: rubber springs back ("fpt"), fork and shock stretch and knock softly at the top, the body pulls, the chain hops once
export const jump = (sr, r) => { const [L, R] = duo(sr, 0.52), k = r.range(0.88, 1.16);
  for (const [at, p, g] of [[0, 0.25, 0.8], [r.range(0.018, 0.045), -0.25, 1]]) put(L, R, sr, p, at, 0.14, (o) => { hush(o, sr, r, 0, { f0: 1500 * k, f1: 4200 * k, tau: 0.02, t60: 0.05, hp: 500, a: 0.004, g: 1.5 * g }); strike(o, sr, r, 0, blow(sr, r, 4, 0.85), TYRE, 0.36 * g, 1.3 * k); });
  put(L, R, sr, 0, r.range(0.05, 0.075), 0.12, (o) => { strike(o, sr, r, 0, blow(sr, r, 2, 0.7), STOP, 0.2, r.range(0.95, 1.2)); strike(o, sr, r, r.range(0.012, 0.025), blow(sr, r, 2, 0.7), FRAME, 0.16, r.range(0.9, 1.2)); });
  for (const o of [L, R]) breath(o, sr, r, 0.005, 0.16, curve([[0, 1100 * k], [0.16, 2300 * k]]), 1, 1.3, curve([[0, 0], [0.03, 1], [0.16, 0]]), 60, 0.5); cloth(L, R, sr, r, r.range(0.04, 0.07), r.range(0.3, 0.42), 0.5); put(L, R, sr, -0.3, r.range(0.06, 0.1), 0.3, (o) => chains(o, sr, r, 0, 1 + Math.floor(r() * 2), 0.09, 0.3)); return tailOff([L, R], sr, 0.08); };
// The rider presses the bike down: oil through the valves, the tyres creak a little, the grips give
export const preload = (sr, r) => { const [L, R] = duo(sr, 0.34), k = r.range(0.88, 1.16), len = r.range(0.17, 0.23);
  for (const o of [L, R]) breath(o, sr, r, 0, len + 0.08, curve([[0, 1250 * k], [len * 0.5, 2100 * k], [len + 0.08, 900 * k]]), 1.0, 1.6, curve([[0, 0], [0.025, 0.7], [len * 0.55, 1], [len + 0.08, 0]]), 130, 0.45);
  put(L, R, sr, 0, 0.02, 0.28, (o) => { let t = 0, dt = r.range(0.011, 0.016); while (t < len) { strike(o, sr, r, t, blow(sr, r, 1.6, 0.8), TYRE, 0.13 * Math.sin(Math.PI * t / len) * r.range(0.4, 1), 1.5 * k, 0.1); t += dt * r.range(0.6, 1.4); } strike(o, sr, r, len * 0.8, blow(sr, r, 4, 0.7), FRAME, 0.14, r.range(0.8, 1)); }); return tailOff([L, R], sr, 0.06); };
// Something big turns through the air: each pass pushes the air once, first rising, then falling, and what sticks out of it flutters. turns: how many times it passes, f: pitch, q: how clearly it sings
function swing(L, R, sr, r, { dur, turns, f, g = 1, dir = 1, q = 1.3, flutter = 0 }) {
  const n = Math.ceil(dur * sr), x = noise(n, r), y = noise(n, r), w = wander(n, sr, 34, r), pass = Array.from({ length: turns }, () => [r.range(0.65, 1), f * r.range(0.85, 1.2)]), A = [], F = [], P = [], at = (t, X) => X[Math.min(X.length - 1, Math.round(t * sr / 32))], k = 1.6 * Math.sqrt(q);
  for (let i = 0; i < n + 32; i += 32) { const u = Math.min(0.9999, i / n), m = Math.floor(u * turns); A.push(Math.pow(Math.sin(Math.PI * Math.pow(u * turns - m, 0.8)), 1.6) * pass[m][0]); F.push(pass[m][1]); P.push((dir * 0.6 * Math.cos(Math.PI * u * turns) + 1) * Math.PI / 4); }
  filt(x, 'bp', (t) => at(t, F) * (0.45 + 1.1 * at(t, A)), q, sr); filt(y, 'bp', (t) => at(t, F) * 2.6 * (0.6 + 0.8 * at(t, A)), 0.9, sr); let a = 0, b = 0, l = 0, z = 0;
  for (let i = 0, j = 0; i < n; i++) { if (!(i & 31)) { const e = g * Math.sin(Math.PI * Math.pow(Math.min(1, (i + 32) / n), 0.7)) * A[++j]; a = i ? b : 0; b = e; l = Math.cos(P[j]); z = Math.sin(P[j]); } const v = (x[i] * k + y[i] * 0.5) * (a + (b - a) * (i & 31) / 32) * Math.max(0.1, 1 + flutter * 1.8 * w[i]); L[i] += v * l; R[i] += v * z; }
}
// Bars or bike are thrown round: air in passes, cables tick against the frame
export const trickSpin = (sr, r) => { const [L, R] = duo(sr, 0.52); swing(L, R, sr, r, { dur: r.range(0.42, 0.5), turns: r.pick([2, 2, 3]), f: r.range(620, 900), dir: r() < 0.5 ? 1 : -1, q: 2, flutter: 0.3 }); put(L, R, sr, 0.1, 0, 0.1, (o) => clack1(o, sr, r, 0.004, 0.22, 1.2)); for (let i = 0; i < 4; i++) put(L, R, sr, r.range(-0.4, 0.4), r.range(0.05, 0.4), 0.05, (o) => strike(o, sr, r, 0, blow(sr, r, 0.4), PEBBLE, r.range(0.04, 0.12), r.range(1.1, 1.7))); cloth(L, R, sr, r, 0.02, 0.3, 0.25); return tailOff([L, R], sr, 0.06); };
// The body stretches: soles leave the pedals, the jersey cracks and flutters
export const trickBody = (sr, r) => { const [L, R] = duo(sr, 0.55); for (let i = 0; i < 2; i++) put(L, R, sr, i ? 0.3 : -0.3, i * r.range(0.015, 0.05), 0.1, (o) => { clack1(o, sr, r, 0, 0.3, r.range(0.85, 1.1)); hush(o, sr, r, 0.004, { f0: 3800, f1: 1300, tau: 0.01, t60: 0.04, hp: 700, g: 0.8 }); }); cloth(L, R, sr, r, 0.03, r.range(0.4, 0.5), 0.9, r.range(0.95, 1.3)); swing(L, R, sr, r, { dur: 0.4, turns: 1, f: r.range(420, 560), g: 0.5 }); return tailOff([L, R], sr, 0.08); };
// The whole world turns: the bike goes round and pushes the air twice, deep and strong, then lighter; the spokes sing in it
export const flip = (sr, r) => { const [L, R] = duo(sr, 0.9), dir = r() < 0.5 ? 1 : -1; swing(L, R, sr, r, { dur: r.range(0.74, 0.86), turns: 2, f: r.range(430, 560), g: 1.1, dir, q: 2.4, flutter: 0.45 }); swing(L, R, sr, r, { dur: 0.8, turns: 2, f: r.range(1500, 1900), g: 0.22, dir: -dir, q: 5, flutter: 0.8 }); cloth(L, R, sr, r, 0.05, 0.6, 0.45, 0.85); return tailOff([L, R], sr, 0.1); };
// Shoes find the pedals, hands the grips: two short dry knocks, rubber on metal
export const grab = (sr, r) => { const o = buf(sr, 0.2), n = r() < 0.6 ? 2 : 3; let t = 0.001; for (let i = 0; i < n; i++) { clack1(o, sr, r, t, r.range(0.5, 1), r.range(0.8, 1.25)); t += r.range(0.022, 0.06); } return tailOff(o, sr, 0.03); };

// ---- falling -----------------------------------------------------------------------------------------------------------------
// One part of the bike meets the ground (w: which one): bars and pedals ring short, grips and ground hold them; a wheel rings with its brake disc, the frame is a hollow box
function part(o, sr, r, at, g, w = r(), k = 1) { const hard = blow(sr, r, r.range(0.3, 0.8), 0.7); if (w < 0.36) strike(o, sr, r, at, hard, BAR, 0.8 * g, k * r.range(0.95, 1.05), 0.1); else if (w < 0.6) strike(o, sr, r, at, hard, PEDAL, 0.9 * g, k * r.range(0.95, 1.05), 0.1); else if (w < 0.82) { strike(o, sr, r, at, hard, RIM, 0.8 * g, k * r.range(0.92, 1.02), 0.1); strike(o, sr, r, at, blow(sr, r, 0.3, 0.7), DISC, 0.3 * g, k * r.range(0.98, 1.02), 0.02); } else strike(o, sr, r, at, blow(sr, r, 1.6, 0.7), FRAME, g, k * r.range(0.95, 1.05), 0.1); hush(o, sr, r, at, { f0: 7500, f1: 1600, tau: 0.003, t60: 0.018, hp: 900, g: 0.8 * g }); }
// The bike falls on its side: the first part hits, the next ones follow, each bounces once or twice, the chain slaps. n parts within span s
function clatter(L, R, sr, r, at, n, span, g) { let t = 0; for (let i = 0; i < n; i++) { const p = r.range(-0.6, 0.6), w = r(), k = r.range(0.82, 1.22); let gg = g * Math.pow(1 - i / (n + 1), 0.8) * r.range(0.55, 1.1), u = at + t, dt = r.range(0.028, 0.075); for (let m = 1 + r() * 2.6; m > 0; m--) { put(L, R, sr, p, u, 0.3, (o) => part(o, sr, r, 0, gg, w, k)); u += dt; dt *= 0.72; gg *= 0.5; } if (!i) put(L, R, sr, p, at, 0.2, (o) => strike(o, sr, r, 0, blow(sr, r, 5, 0.8), EARTH, 0.4 * g, r.range(0.9, 1.3))); t += span / n * r.range(0.4, 1.6); } put(L, R, sr, -0.3, at + span * 0.2, 0.4, (o) => chains(o, sr, r, 0, 3 + Math.floor(r() * 3), 0.2, 0.8 * g)); }
// The first hit: weight, frame and bars at once, then the bike goes on knocking about for half a second while everything skids
export const crash = (sr, r) => { const [L, R] = duo(sr, 0.95); put(L, R, sr, r.range(-0.2, 0.2), 0, 0.3, (o) => { thump(o, sr, 0, 150, 72, 0.09, 0.6, 0.016); strike(o, sr, r, 0, blow(sr, r, 7, 0.8), BODY, 1.1); hush(o, sr, r, 0, { f0: 1700, f1: 480, tau: 0.01, t60: 0.05, hp: 160, a: 0.002, g: 2 }); strike(o, sr, r, 0.004, blow(sr, r, 1.2, 0.7), STOP, 0.8); });
  for (const o of [L, R]) breath(o, sr, r, 0.05, 0.6, curve([[0, 1700], [0.15, 2100], [0.6, 1000]]), 0.6, 0.35, curve([[0, 0], [0.12, 1], [0.3, 0.5], [0.6, 0]]), 22, 0.95);
  clatter(L, R, sr, r, r.range(0.02, 0.04), 8 + Math.floor(r() * 4), r.range(0.5, 0.7), 1.3); glue([L, R], 1.3); return tailOff([L, R], sr, 0.15); };
export const tumble = (sr, r) => { const [L, R] = duo(sr, 0.62); clatter(L, R, sr, r, 0, 3 + Math.floor(r() * 3), r.range(0.14, 0.3), 1); glue([L, R], 1.7); return tailOff([L, R], sr, 0.12); };
// It slides. On stone a pedal and the bar grind: they catch and let go up to a hundred times a second, slower and slower, and lose the ground now and then. In earth it ploughs, with clods and small stones
const drag = (sr, r, hard) => {
  const [L, R] = duo(sr, 0.95), n = L.length, k = r.range(0.86, 1.16), len = r.range(0.7, 0.9) * sr, lift = wander(n, sr, hard ? 9 : 6, r), jit = wander(n, sr, 45, r), E = new Float32Array(n), f = r.range(80, 115) / sr, d = Math.exp(-1 / (0.0035 * sr)); let ph = 1, e = 0;
  for (let i = 0; i < Math.min(n, len); i++) { const u = i / len; ph += f * (1 - 0.6 * u) * Math.max(0.2, 1 + 0.9 * jit[i]); if (ph >= 1) { ph -= 1; e = r.range(0.4, 1); } e *= d; E[i] = (hard ? 0.3 + 1.3 * e : 0.7 + 0.35 * e) * Math.max(0, 0.6 + 0.85 * lift[i]) * Math.min(1, u / 0.12) * (1 - u) * (1 - 0.1 * u); }
  for (const o of [L, R]) {
    const x = noise(n, r), y = x.slice(), t = n / sr; filt(x, 'bp', curve([[0, (hard ? 2300 : 1000) * k], [t, (hard ? 1400 : 640) * k]]), hard ? 0.6 : 0.45, sr); if (hard) for (const [hz, a] of [[790, 1.1], [1480, 1.2], [2350, 0.9], [3350, 0.7]]) add(x, filt(y.slice(), 'bp', hz * k * r.range(0.97, 1.03), 7, sr), 0, a);
    for (let i = 0; i < n; i++) o[i] += x[i] * E[i]; grains(o, sr, r, { dur: len / sr, n: hard ? 26 : 70, f: hard ? [1400, 4600] : [700, 3200], ms: [1, 4], g: hard ? 0.3 : 0.5, early: 1.3 });
  } return tailOff([L, R], sr, 0.1);
};
export const scrape = (sr, r) => drag(sr, r, true), slide = (sr, r) => drag(sr, r, false);
// A body meets the ground: weight, pads, the jersey slides on a little. Arms and legs are light, their caps knock
export const bail = (sr, r) => { const [L, R] = duo(sr, 0.55), k = r.range(0.84, 1.18); put(L, R, sr, r.range(-0.25, 0.25), 0, 0.3, (o) => { thump(o, sr, 0, 128 * k, 70 * k, 0.08, 0.5, 0.016); strike(o, sr, r, 0, blow(sr, r, 11, 0.7), BODY, 1.2, k); hush(o, sr, r, 0, { f0: 1700 * k, f1: 460 * k, tau: 0.016, t60: 0.07, hp: 170, a: 0.004, g: 3.4 }); clack1(o, sr, r, r.range(0.006, 0.03), 0.28, r.range(0.7, 0.95)); });
  for (const o of [L, R]) { breath(o, sr, r, 0.01, 0.42, curve([[0, 1500 * k], [0.42, 760 * k]]), 0.7, 1.3, curve([[0, 0], [0.02, 1], [0.12, 0.45], [0.42, 0]]), 38, 0.9); grains(o, sr, r, { at: 0.01, dur: 0.36, n: 24, f: [900, 3800], ms: [1, 3.5], g: 0.6 }); } glue([L, R], 1); return tailOff([L, R], sr, 0.1); };
export const limb = (sr, r) => { const [L, R] = duo(sr, 0.32), k = r.range(1.15, 1.7); put(L, R, sr, r.range(-0.5, 0.5), 0, 0.2, (o) => { strike(o, sr, r, 0, blow(sr, r, 5, 0.85), BODY, 0.7, k); hush(o, sr, r, 0, { f0: 4200, f1: 800, tau: 0.01, t60: 0.05, hp: 250, a: 0.001, g: 3 }); clack1(o, sr, r, r.range(0.002, 0.012), 0.5, r.range(0.9, 1.35)); }); for (const o of [L, R]) breath(o, sr, r, 0.01, 0.24, 1500 * k, 0.7, 0.7, curve([[0, 0], [0.015, 1], [0.24, 0]]), 45, 0.8); return tailOff([L, R], sr, 0.08); };
// Helmet on stone: a hollow shell with foam inside, "tok", then it scrapes a hand's width
export const helmet = (sr, r) => { const o = buf(sr, 0.34), k = r.range(0.9, 1.12); strike(o, sr, r, 0, blow(sr, r, 1.5, 0.5), SHELL, 1, k, 0.04); hush(o, sr, r, 0, { f0: 5200, f1: 900, tau: 0.004, t60: 0.03, hp: 400, g: 2 }); if (r() < 0.7) strike(o, sr, r, r.range(0.05, 0.09), blow(sr, r, 1.8, 0.5), SHELL, 0.34, k * 1.04, 0.04); breath(o, sr, r, 0.012, 0.26, 1250 * k, 1.4, 0.8, curve([[0, 0], [0.03, 1], [0.26, 0]]), 70, 1); glue([o], 1.6); return tailOff(o, sr, 0.06); };
// Back on the bike: the wheels are set down, the shoes click in
export const back = (sr, r) => { const [L, R] = duo(sr, 0.42); for (const [at, p] of [[0, -0.25], [r.range(0.035, 0.09), 0.25]]) put(L, R, sr, p, at, 0.2, (o) => { strike(o, sr, r, 0, blow(sr, r, 5, 0.8), TYRE, 0.7, r.range(1.1, 1.3)); hush(o, sr, r, 0, { f0: 3600, f1: 800, tau: 0.007, t60: 0.045, hp: 400, g: 1.6 }); }); put(L, R, sr, 0.1, r.range(0.14, 0.2), 0.14, (o) => { clack1(o, sr, r, 0, 0.6, 1); clack1(o, sr, r, r.range(0.03, 0.06), 0.4, 1.15); }); chains(L, sr, r, 0.05, 1, 0.05, 0.25); return tailOff([L, R], sr, 0.05); };

// ---- small things --------------------------------------------------------------------------------------------------------------
// The chain slaps the stay several times and knocks the frame
export const chain = (sr, r) => { const o = buf(sr, 0.4); chains(o, sr, r, 0.001, 3 + Math.floor(r() * 3), r.range(0.13, 0.22), 1); strike(o, sr, r, 0.002, blow(sr, r, 1, 0.7), FRAME, 0.3, r.range(1.1, 1.4)); return tailOff(o, sr, 0.05); };
// A pedal hits a stone: hard metal, short, the crank jerks
export const pedal = (sr, r) => { const o = buf(sr, 0.36); strike(o, sr, r, 0, blow(sr, r, 0.5, 0.7), PEDAL, 1, r.range(0.95, 1.25), 0.08); strike(o, sr, r, 0.001, blow(sr, r, 0.5, 0.7), BAR, 0.4, r.range(1.1, 1.5), 0.1); hush(o, sr, r, 0, { f0: 9000, f1: 1500, tau: 0.004, t60: 0.03, hp: 700, g: 2.4 }); chains(o, sr, r, r.range(0.025, 0.05), 2, 0.09, 0.4); grains(o, sr, r, { at: 0.006, dur: 0.2, n: 14, f: [1500, 5200], ms: [0.8, 2.4], g: 0.5 }); return tailOff(o, sr, 0.05); };
// Small stones thrown up by the tyres land again and skip
export const pebbles = (sr, r) => { const [L, R] = duo(sr, 0.7); for (let i = 0, n = 5 + Math.floor(r() * 5); i < n; i++) { const k = r.range(0.8, 1.9), p = r.range(-0.9, 0.9); let t = 0.005 + r() * 0.36, g = r.range(0.25, 1), dt = r.range(0.035, 0.09); for (let j = 0; j < 4 && t < 0.6; j++) { put(L, R, sr, p, t, 0.06, (o) => strike(o, sr, r, 0, blow(sr, r, 0.4), PEBBLE, g, k, 0.05)); t += dt; dt *= 0.7; g *= 0.5; } } return tailOff([L, R], sr, 0.08); };
// Earth and stones shower down after a hard landing or a skid
export const spray = (sr, r) => { const [L, R] = duo(sr, 0.85), k = r.range(0.88, 1.14); for (const o of [L, R]) { breath(o, sr, r, 0, 0.6, curve([[0, 1300 * k], [0.1, 2400 * k], [0.6, 1200 * k]]), 0.7, 0.8, curve([[0, 0], [0.04, 1], [0.18, 0.4], [0.6, 0]]), 60, 0.7); grains(o, sr, r, { at: 0.03, dur: 0.74, n: 90, f: [900, 4600], ms: [1, 3.6], g: 1, heap: 14, early: 1.25 }); } return tailOff([L, R], sr, 0.1); };

// ---- free hub ------------------------------------------------------------------------------------------------------------------
// A wheel that nobody drives any more: spin in rad/s, the bearing and the air slow it down by a + b · spin per second, the pawls tick until it stands. The hub itself comes from the ride synth.
// tired: the ticks lose strength on the way; rub: at one place of every turn the brake disc brushes its pad
function coast(sr, r, kind, spin, a, b, { tired = 0, rub = 0, more = 0.05 } = {}) {
  const [L, R] = duo(sr, Math.log(1 + spin * b / a) / b + more), h = new Hub(sr, kind), n = 64, hiss = filt(noise(L.length, r), 'bp', 4300, 0.7, sr); let turn = r.range(0.5, 0.8);
  for (let at = 0; at + n <= L.length; at += n) { const w = Math.max(0, (spin + a / b) * Math.exp(-b * at / sr) - a / b) / TAU; h.run(L, R, at, n, w / sr, 1 - tired * at / L.length); for (let i = at; i < at + n; i++) { turn += w / sr; const q = turn % 1 - 0.5, y = hiss[i] * rub * w * (0.12 + Math.exp(-60 * q * q)); L[i] += y; R[i] += 0.7 * y; } }
  return [L, R];
}
// In the stand: a hand pushes the tyre, and the wheel on the screen follows the same law (Game.spinHub), so the last ticks fall together with its last degrees. Around it a small workshop
export const spin = (kind) => (sr, r) => {
  const [L, R] = coast(sr, r, kind, 15, 2, 1.1, { rub: 0.15, more: 0.12 }), o = L.map((x, i) => (x + R[i]) / 2); hush(o, sr, r, 0, { f0: 1500, f1: 420, tau: 0.03, t60: 0.13, hp: 180, a: 0.02, g: 0.8 }); strike(o, sr, r, 0.004, blow(sr, r, 7, 0.8), TYRE, 0.08, 1.3); breath(o, sr, r, 0.01, 0.16, 2100, 0.8, 0.18, curve([[0, 0], [0.05, 1], [0.16, 0]]), 120, 0.7);
  const [l, q] = fdn(o, sr, { t60: 0.58, damp: 5200, size: 0.55, pre: 0.005, lo: 240, tail: 0 }); return tailOff([add(L, l, 0, 0.55), add(R, q, 0, 0.55)], sr, 0.05);
};
// After a fall: it was fast and lies on its side now, so it runs down sooner. It is only noticed when everything else gets quiet. The variant is the kind of hub
export const wheel = (sr, r, kind) => { const [L, R] = coast(sr, r, kind, 24, 7, 0.55, { tired: 0.5, rub: 0.035 }), n = 0.7 * sr; for (let i = 0; i < n; i++) L[i] *= 0.15 + 0.85 * i / n, R[i] *= 0.15 + 0.85 * i / n; return tailOff(mul(add(L, R), 0.5), sr, 0.02); };

// ---- things on the way ---------------------------------------------------------------------------------------------------------
// Thin wood breaks: a dry crack is a handful of tiny breaks within some ms
function crack(o, sr, r, at, g, k = 1) { let t = at; for (let i = 0, n = 3 + Math.floor(r() * 4); i < n; i++) { hush(o, sr, r, t, { f0: 12000, f1: 1800, tau: 0.002, t60: r.range(0.006, 0.016), hp: 900, a: 0.0002, g: g * r.range(1, 3) }); strike(o, sr, r, t, blow(sr, r, 0.4, 0.8), SLAT, 0.4 * g, k * r.range(0.7, 1.4), 0.12); t += r.range(0.001, 0.007); } }
// Something tears along its fibres: n cracks within len seconds, the loud ones first and close together. k: its size (higher = thinner)
function rip(o, sr, r, len, n, g, k) { for (let i = 0; i < n; i++) { const u = Math.pow((i + r()) / n, 1.6); crack(o, sr, r, u * len, g * (1 - 0.8 * u) * r.range(0.3, 1), k); } }
// Wood bursts: the blow, then it tears in three places at once, splinters rain down and the bigger pieces fall after them
function splinter(L, R, sr, r, { k, len, n, thud }) {
  put(L, R, sr, 0, 0, 0.3, (o) => { thump(o, sr, 0, 150 * k, 70 * k, 0.1, 0.25, 0.016); strike(o, sr, r, 0, blow(sr, r, 2.5, 0.8), PLANK, thud, 1.1 * k); hush(o, sr, r, 0, { f0: 6000 * k, f1: 700 * k, tau: 0.012, t60: 0.08, hp: 250, g: 1.6 }); });
  for (const p of [-0.5, 0.1, 0.6]) put(L, R, sr, p, r.range(0, 0.03), len + 0.1, (o) => rip(o, sr, r, len, n, 1.3, 1.1 * Math.sqrt(k))); for (const o of [L, R]) grains(o, sr, r, { at: 0.02, dur: 2.2 * len, n: 60, f: [900 * k, 4200 * k], ms: [1.4, 5], g: 0.6, heap: 14, early: 1.4 });
  for (let i = 0; i < 5; i++) { const u = Math.pow(r(), 1.2); put(L, R, sr, r.range(-0.8, 0.8), 0.06 + 2 * u * len, 0.12, (o) => strike(o, sr, r, 0, blow(sr, r, 0.8, 0.8), SLAT, 0.5 * (1 - 0.7 * u) * r.range(0.2, 1), k * r.range(0.65, 1.6), 0.12)); }
}
// A crate of fruit: slats crack, boards tumble over each other, the fruit drops and rolls away
export const crate = (sr, r) => { const [L, R] = duo(sr, 0.95); splinter(L, R, sr, r, { k: 1.1, len: 0.31, n: 9, thud: 0.5 });
  for (let i = 0; i < 5; i++) { const k = r.range(1.4, 2.4), p = r.range(-0.9, 0.9); let t = r.range(0.2, 0.55), g = r.range(0.06, 0.16), dt = r.range(0.06, 0.1); for (let j = 0; j < 3; j++) { put(L, R, sr, p, t, 0.09, (o) => { strike(o, sr, r, 0, blow(sr, r, 4, 0.7), BODY, g, k, 0.06); hush(o, sr, r, 0, { f0: 2400, f1: 500, tau: 0.004, t60: 0.02, hp: 250, g: 1.2 * g }); }); t += dt; dt *= 0.75; g *= 0.5; } } glue([L, R], 1.85); return tailOff([L, R], sr, 0.12); };
// A tree stump: heavy old wood, bark flies off
export const log = (sr, r) => { const [L, R] = duo(sr, 0.7); splinter(L, R, sr, r, { k: r.range(0.72, 0.84), len: 0.3, n: 10, thud: 0.9 }); glue([L, R], 1.8); return tailOff([L, R], sr, 0.1); };
// Bale of hay: it swallows the blow and rustles
export const hay = (sr, r) => { const [L, R] = duo(sr, 0.75), k = r.range(0.9, 1.12); for (const o of [L, R]) { thump(o, sr, 0, 118 * k, 58, 0.13, 0.35, 0.03); hush(o, sr, r, 0, { f0: 2600 * k, f1: 380, tau: 0.03, t60: 0.14, a: 0.003, hp: 90, g: 3.6 }); breath(o, sr, r, 0.008, 0.66, curve([[0, 1700 * k], [0.2, 2500 * k], [0.66, 2000 * k]]), 0.7, 0.8, curve([[0, 0], [0.03, 1], [0.16, 0.4], [0.66, 0]]), 38, 1); grains(o, sr, r, { at: 0.004, dur: 0.6, n: 130, f: [1100, 4600], ms: [0.6, 2], g: 0.6, heap: 12, early: 1.4 }); } return tailOff([L, R], sr, 0.12); };
// A snowman bursts: a deep soft "fump", lumps drop round about
export const snowPoof = (sr, r) => { const [L, R] = onSnow(sr, r), A = duo(sr, 0.95); add(A[0], L); add(A[1], R); for (let i = 0; i < 7; i++) put(A[0], A[1], sr, r.range(-0.8, 0.8), 0.12 + Math.pow(r(), 1.3) * 0.6, 0.12, (o) => hush(o, sr, r, 0, { f0: r.range(900, 2000), f1: 300, tau: 0.012, t60: 0.06, hp: 110, a: 0.004, g: r.range(0.6, 2) })); return tailOff(A, sr, 0.1); };
// Steel drum: the sheet clangs and rattles, then it falls over and rolls away
export const barrel = (sr, r) => { const [L, R] = duo(sr, 1.3), k = r.range(0.92, 1.1), M = tin(r, 300, 0.16, 1900, 0.8), x = filt(rolling(sr, r, 1.1, (t) => 27 - 13 * t, 2.6, curve([[0, 0], [0.2, 1], [0.6, 0.45], [1.1, 0]]), 1.4), 'lp', 2000, 0.6, sr);
  put(L, R, sr, 0, 0, 1, (o) => { strike(o, sr, r, 0, blow(sr, r, 0.6, 0.8), M, 0.32, k, 0.01); hush(o, sr, r, 0, { f0: 11000, f1: 1800, tau: 0.015, t60: 0.09, hp: 500, g: 3 }); for (let i = 0, t = 0.004; i < 7; i++) { strike(o, sr, r, t, blow(sr, r, 0.6, 0.8), RIM, 0.2 * r.range(0.3, 1), r.range(0.7, 1.4), 0.1); t += r.range(0.004, 0.04); } });
  put(L, R, sr, 0.15, r.range(0.27, 0.34), 0.9, (o) => { strike(o, sr, r, 0, blow(sr, r, 1.1, 0.8), M, 0.1, k, 0.01); sing(o, sr, x, M, 0.1, k); }); glue([L, R], 2); return tailOff([L, R], sr, 0.2); };
// Clay jar or flower pot: it bursts, shards slide over the stones
export const pot = (sr, r) => { const [L, R] = duo(sr, 0.95), k = r.range(0.85, 1.15); put(L, R, sr, 0, 0, 0.3, (o) => { strike(o, sr, r, 0, blow(sr, r, 1.2, 0.6), ROOF, 0.9, 1.5 * k); strike(o, sr, r, 0, blow(sr, r, 0.5, 0.7), CLAY, 0.4, 0.56 * k, 0.1); hush(o, sr, r, 0, { f0: 11000, f1: 1500, tau: 0.013, t60: 0.1, hp: 400, g: 6 }); });
  for (let i = 0; i < 28; i++) { const u = r() * r(), kk = r.range(1.1, 1.5), p = r.range(-0.9, 0.9); let t = 0.004 + u * 0.6, g = 1.2 * (1 - 0.8 * u) * (0.1 + 0.6 * r() * r()), dt = r.range(0.02, 0.09); for (let j = 0; j < 1 + 2.3 * r(); j++) { put(L, R, sr, p, t, 0.09, (o) => strike(o, sr, r, 0, blow(sr, r, 0.3), CLAY, g, kk * r.range(0.92, 1.08), 0.08)); t += dt; dt *= r.range(0.4, 1.1); g *= 0.5; } }
  for (const o of [L, R]) grains(o, sr, r, { at: 0.004, dur: 0.7, n: 110, f: [1500, 5500], ms: [1, 3], g: 1.4, heap: 12, early: 1.6 }); glue([L, R], 1.6); return tailOff([L, R], sr, 0.12); };
// Watermelon: the rind cracks, the wet inside is torn apart, pieces slap down round about and juice drips after them
export const melon = (sr, r) => { const [L, R] = duo(sr, 0.8), k = r.range(0.9, 1.12); put(L, R, sr, 0, 0, 0.3, (o) => { strike(o, sr, r, 0, blow(sr, r, 3.5, 0.75), BODY, 0.9, 1.6 * k); hush(o, sr, r, 0, { f0: 6000 * k, f1: 600 * k, tau: 0.014, t60: 0.075, hp: 200, a: 0.001, g: 2.4 }); });
  for (const p of [-0.3, 0.3]) put(L, R, sr, p, r.range(0, 0.006), 0.2, (o) => rip(o, sr, r, 0.045, 3, 0.8, 0.85)); wallow(L, R, sr, r, { big: 0.83, n: 5, long: 0.07, wet: 1.75 }); for (const o of [L, R]) spray1(o, sr, r, 0.004, 0.5, 250, [1800, 8000], 0.9, curve([[0, 0], [0.015, 1], [0.12, 0.45], [0.5, 0]]), 0.5);
  for (let i = 0; i < 5; i++) { const u = r(), a = 0.8 * (1 - 0.5 * u) * r.range(0.3, 1); put(L, R, sr, r.range(-0.8, 0.8), 0.1 + u * 0.5, 0.1, (o) => { hush(o, sr, r, 0, { f0: r.range(2200, 5000), f1: 500, tau: 0.006, t60: 0.04, hp: 180, a: 0.0008, g: 2 * a }); strike(o, sr, r, 0, blow(sr, r, 3, 0.85), EARTH, 0.2 * a, r.range(1.3, 2), 0.1); }); }
  for (let i = 0; i < 16; i++) { const u = Math.pow(r(), 1.2); put(L, R, sr, r.range(-0.9, 0.9), 0.08 + u * 0.6, 0.08, (o) => drop(o, sr, r, 0, r.range(700, 3000), 0.18 * (1 - 0.6 * u) * r.range(0.3, 1))); } glue([L, R], 1.2); return tailOff([L, R], sr, 0.12); };
// A boulder: stone on metal, it hardly moves, but the small ones on and under it roll away
export const rock = (sr, r) => { const [L, R] = duo(sr, 0.9), k = r.range(0.9, 1.12); put(L, R, sr, 0, 0, 0.3, (o) => { thump(o, sr, 0, 140, 66, 0.1, 0.6, 0.018); strike(o, sr, r, 0, blow(sr, r, 4.6, 0.8), STONE, 1.3, 0.76 * k, 0.1); strike(o, sr, r, r.range(0.004, 0.02), blow(sr, r, 1.4, 0.8), STONE, 0.9, 1.2 * k, 0.1); hush(o, sr, r, 0, { f0: 7000, f1: 900, tau: 0.011, t60: 0.045, hp: 250, g: 2.2 }); });
  for (let i = 0; i < 7; i++) { const u = Math.pow(r(), 1.3), p = r.range(-0.8, 0.8), kk = r.range(0.7, 1.4); let t = 0.03 + u * 0.4, g = 0.76 * (1 - 0.6 * u) * r.range(0.2, 1), dt = r.range(0.03, 0.1); for (let j = 0; j < 3; j++) { put(L, R, sr, p, t, 0.1, (o) => { strike(o, sr, r, 0, blow(sr, r, 1.2, 0.8), STONE, g, kk * 1.6, 0.12); strike(o, sr, r, 0, blow(sr, r, 0.5, 0.8), PEBBLE, 0.6 * g, kk, 0.12); }); t += dt * r.range(0.6, 1.3); dt *= 0.75; g *= 0.55; } }
  for (const o of [L, R]) grains(o, sr, r, { at: 0.004, dur: 0.7, n: 117, f: [800, 5100], ms: [1.4, 3.9], g: 1.4, heap: 12, early: 1.6 }); glue([L, R], 2.2); return tailOff([L, R], sr, 0.12); };
// An old sofa: the cushions swallow the blow, its wooden frame breaks, cloth is dragged along
export const sofa = (sr, r) => { const [L, R] = duo(sr, 0.7), k = r.range(0.9, 1.12); put(L, R, sr, 0, 0, 0.35, (o) => { thump(o, sr, 0, 112 * k, 56, 0.13, 0.7, 0.024); strike(o, sr, r, 0, blow(sr, r, 10, 0.8), BODY, 1.1, 1.15 * k); hush(o, sr, r, 0, { f0: 2600 * k, f1: 640, tau: 0.02, t60: 0.14, hp: 160, a: 0.003, g: 4 }); });
  for (const p of [-0.4, 0.4]) put(L, R, sr, p, r.range(0.004, 0.02), 0.6, (o) => rip(o, sr, r, 0.36, 3, 0.75, 0.85)); for (const o of [L, R]) breath(o, sr, r, 0.01, 0.5, curve([[0, 2400], [0.5, 1450]]), 0.7, 0.6, curve([[0, 0], [0.02, 1], [0.12, 0.45], [0.5, 0]]), 45, 1); glue([L, R], 1.9); return tailOff([L, R], sr, 0.12); };
// Sandbags: dull and heavy, then the sand runs out
export const sandbag = (sr, r) => { const [L, R] = duo(sr, 0.7), k = r.range(0.9, 1.12); put(L, R, sr, 0, 0, 0.35, (o) => { thump(o, sr, 0, 118 * k, 58, 0.11, 0.45, 0.02); strike(o, sr, r, 0, blow(sr, r, 10, 0.85), BODY, 0.9, 1.25 * k); hush(o, sr, r, 0, { f0: 2100 * k, f1: 560, tau: 0.02, t60: 0.09, hp: 160, a: 0.002, g: 4 }); });
  for (const o of [L, R]) { grains(o, sr, r, { at: 0.006, dur: 0.6, n: 130, f: [2400, 6300], ms: [0.5, 1.8], g: 1.3, heap: 20, early: 1.3, close: 0.003 }); breath(o, sr, r, 0.01, 0.55, 1600, 0.7, 0.4, curve([[0, 0], [0.03, 1], [0.2, 0.5], [0.55, 0]]), 70, 0.9); } glue([L, R], 2); return tailOff([L, R], sr, 0.12); };
// Traffic cone: hollow soft plastic, it flips over and hops away
export const cone = (sr, r) => { const o = buf(sr, 0.6), k = r.range(0.88, 1.14); let t = 0, g = 1, dt = r.range(0.11, 0.17); for (let i = 0; i < 5 && t < 0.5; i++) { strike(o, sr, r, t, blow(sr, r, r.range(2, 3.4), 0.7), HULL, g, k * r.range(0.9, 1.12), 0.05); hush(o, sr, r, t, { f0: 3300, f1: 900, tau: 0.006, t60: 0.035, hp: 350, a: 0.001, g: 3.4 * g }); t += dt; dt *= r.range(0.7, 1.05); g *= 0.65; }
  breath(o, sr, r, 0.004, 0.3, 1500 * k, 0.8, 0.6, curve([[0, 0], [0.02, 1], [0.3, 0]]), 26, 1); glue([o], 1.3); return tailOff(o, sr, 0.06); };
// What comes rolling down the street is heard before it is seen. A steel drum: it jumps from stone to stone and clatters
const NEARER = curve([[0, 0], [0.35, 0.8], [1.2, 1], [2.2, 0]]);
export const barrelRoll = (sr, r) => { const o = buf(sr, 2.2), k = r.range(0.92, 1.1), M = tin(r, 163, 0.15, 1200, 0.38), S = M.filter(() => r() < 0.6); sing(o, sr, filt(rolling(sr, r, 2.2, () => 54, 3.4, NEARER, 1.4), 'lp', 2400, 0.6, sr), M, 0.2, k);
  for (let t = 0.05; t < 2; t += r.range(0.4, 1.6) / 24) { const g = NEARER(t) * (0.12 + 0.88 * Math.pow(r(), 1.6)); strike(o, sr, r, t, blow(sr, r, r.range(0.45, 0.95), 0.8), S, 0.3 * g, k, 0.01); hush(o, sr, r, t, { f0: 9000, f1: 1600, tau: 0.008, t60: 0.032, hp: 500, g }); }
  for (let t = r.range(0.15, 0.35); t < 1.9; t += r.range(0.26, 0.44)) strike(o, sr, r, t, blow(sr, r, 0.9, 0.8), M, 0.25 * NEARER(t) * r.range(0.6, 1), k, 0.01); grains(o, sr, r, { at: 0.1, dur: 2, n: 160, f: [900, 4200], ms: [1.4, 4], g: 0.65, heap: 32, early: 1 }); glue([o], 2.1); return tailOff(o, sr, 0.3); };
// A whole load of watermelons: each hops at its own pace, heavy and hollow, and never for long in the same step
export const melonRoll = (sr, r) => { const [L, R] = duo(sr, 2.2), o = buf(sr, 2.2);
  for (let i = 0; i < 5; i++) { const k = r.range(1.5, 2.3), p = r.range(-0.8, 0.8); let t = 0.03 + r() * 0.3, h = r.range(0.5, 1), dt = r.range(0.14, 0.3); while (t < 2) { const g = NEARER(t) * h; put(L, R, sr, p, t, 0.11, (o) => { strike(o, sr, r, 0, blow(sr, r, r.range(4, 7), 0.7), BODY, 0.8 * g, k * r.range(0.95, 1.05), 0.04); hush(o, sr, r, 0, { f0: 3400, f1: 800, tau: 0.006, t60: 0.045, hp: 300, a: 0.0008, g: 3.4 * g }); }); t += dt; dt *= 0.72; h *= 0.72; if (h < 0.2) { h = r.range(0.5, 1); dt = r.range(0.14, 0.3); } } }
  sing(o, sr, filt(rolling(sr, r, 2.2, () => 66, 6, NEARER, 2.5), 'lp', 1900, 0.6, sr), BODY, 0.3, 2); for (const q of [L, R]) { add(q, o); grains(q, sr, r, { at: 0.1, dur: 1.9, n: 110, f: [900, 3400], ms: [1.2, 3.5], g: 0.8, heap: 30, early: 1 }); } glue([L, R], 1.4); return tailOff([L, R], sr, 0.3); };
// The dayı's moped: a small two-stroke, every ignition a knock in a tinny exhaust. He opens the throttle, it screams, coughs and falls back
export const moped = (sr, r) => {
  const o = buf(sr, 1.7), n = o.length, x = buf(sr, 1.7), k = r.range(0.92, 1.08), f = curve([[0, 56 * k], [0.2, 60 * k], [0.75, 164 * k], [1.05, 169 * k], [1.2, 128 * k], [1.7, 66 * k]]), load = curve([[0, 0], [0.12, 0.6], [0.3, 1], [1.05, 1], [1.2, 0.5], [1.7, 0]]), e = new Float32Array(n);
  for (let t = 0.004; t < 1.67;) { const T = 1 / f(t), a = load(t) * r.range(0.75, 1.1) * (r() < 0.07 * (1.3 - load(t)) ? 0.25 : 1), i0 = Math.round(t * sr), d = Math.exp(-3.6 / (T * sr)); add(x, blow(sr, r, r.range(0.55, 0.72), 0.6), i0, a); for (let i = i0, q = a; i < Math.min(n, i0 + T * sr); i++, q *= d) e[i] = q; t += T * r.range(0.96, 1.04); }
  sing(o, sr, x, PIPE); const y = noise(n, r), z = filt(y.slice(), 'bp', 1300, 0.8, sr); for (let i = 0; i < n; i++) o[i] += 1.1 * z[i] * e[i] + 0.047 * y[i] * load(i / sr); glue([o], 1.6); return tailOff(o, sr, 0.15);
};
