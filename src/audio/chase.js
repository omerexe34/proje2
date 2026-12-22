// "Dayı peşinde": davul and zurna for a chase, own tunes, laid over the music of each track in its key, metre and tempo.
//
//   chase(sr, r, id, bar) -> [davul, zurna], a seamless loop of CHASE[id].bars bars, each `bar` seconds long
//
// The two instruments keep a channel each, so the engine can bring in the drum first and the zurna when it gets serious.

import { TAU, mtof, add, burst, modal, osc, coef, fdn, fades } from './dsp.js';

const MINOR = [0, 2, 3, 5, 7, 8, 10], MAJOR = [0, 2, 4, 5, 7, 9, 11], HICAZ = [0, 1, 4, 5, 7, 8, 10], DORIAN = [0, 2, 3, 5, 7, 9, 10];
// Tunes: scale degree (0 = root, 7 = octave, - = breath), length in steps, t = trill, v = long and shaking. One line = one phrase
const FOUR = `4:1 5:1 4:1 3:1 4:2t 3:1 2:1 | 3:1 4:1 3:1 2:1 1:2 2:1 3:1 | 4:1 5:1 4:1 5:1 7:2t 6:1 5:1 | 6:1 5:1 4:1 5:1 4:3v 4:1 |
  7:1 7:1 6:1 5:1 6:2t 5:1 4:1 | 5:1 5:1 4:1 3:1 4:2t 3:1 2:1 | 3:1 2:1 3:1 4:1 3:1 2:1 1:1 2:1 | 1:1 0:1 -1:1 1:1 0:3v 2:1`;
const NINE = `0:1 1:1 2:1 1:1 2:1 3:1 4:3t | 5:1 4:1 3:1 4:1 2:1 3:1 1:3v | 0:1 1:1 2:1 1:1 2:1 4:1 5:3t | 4:1 3:1 2:1 3:1 1:1 2:1 0:3v |
  7:2 5:1 6:1 4:1 5:1 4:3v | 5:2 4:1 3:1 2:1 3:1 4:3t | 4:1 5:1 4:1 3:1 3:1 4:1 3:1 2:1 1:1 | 2:1 1:1 0:1 1:1 0:3v 0:1 1:1`;
const SEVEN = `7:1 4:1 5:1 4:1 7:1 4:1 5:1 | 4:1 3:1 4:1 2:1 4:3t | 6:1 3:1 4:1 3:1 6:1 3:1 4:1 | 3:1 2:1 3:1 1:1 3:3v |
  7:1 4:1 5:1 4:1 8:1 7:1 5:1 | 6:2t 4:2 5:1 4:1 3:1 | 4:1 3:1 2:1 3:1 1:1 2:1 3:1 | 1:1 0:1 -1:1 1:1 0:3v`;
// Davul, one letter a step: D mallet, T stick, t light stick, r two quick strokes of the stick, B both hands, . nothing
const D4 = ['D.tTD.Tt', 'D.tTDtTr', 'D.tTD.Tt', 'DtDTDrTr'], D9 = ['DtTtD.TtT', 'DtTtDtTrT', 'DtTtD.TtT', 'DrTtDtBrB'], D7 = ['D.TtD.T', 'DtT.DrT', 'D.TtD.T', 'DtTrBtB'];
// root: MIDI note of degree 0; bars and steps of one bar, so that a step always lasts 0.14 .. 0.24 s
export const CHASE = {
  balat: { root: 67, scale: MAJOR, tune: NINE, drum: D9, bars: 8, steps: 9 }, uludag: { root: 64, scale: MINOR, tune: FOUR, drum: D4, bars: 8, steps: 8 }, kapadokya: { root: 62, scale: HICAZ, tune: FOUR, drum: D4, bars: 4, steps: 16 },
  kackar: { root: 69, scale: DORIAN, tune: SEVEN, drum: D7, bars: 8, steps: 7 }, erciyes: { root: 71, scale: MINOR, tune: FOUR, drum: D4, bars: 8, steps: 8 }, istanbul: { root: 67, scale: MINOR, tune: FOUR, drum: D4, bars: 4, steps: 16 },
};
const pitch = (C, d) => C.root + 12 * Math.floor(d / 7) + C.scale[((d % 7) + 7) % 7];
// Notes of a tune: [start step, steps, midi, neighbour above, mark]
export function notes(C) { const out = []; let t = 0; for (const tok of C.tune.split(/[\s|]+/)) { const m = /^(-?\d+):(\d+)([tv]?)$/.exec(tok); if (!m) continue; out.push([t, +m[2], pitch(C, +m[1]), pitch(C, +m[1] + 1), m[3]]); t += +m[2]; } return out; }

// Big drum, heard on a phone: skin and shell around 300 Hz speak where the boom is lost
function mallet(sr, r, g) { const o = new Float32Array(Math.ceil(sr * 0.5)), k = r.range(0.98, 1.02); osc(o, sr, 'sin', (t) => k * (64 + 40 * Math.exp(-t / 0.018)), (t) => 0.75 * g * Math.min(1, t / 0.002) * Math.exp(-13 * t), 0, 0.5); modal(o, sr, [131 * k, 186 * k, 268 * k, 372 * k, 540 * k], [0.3, 0.4, 0.75, 0.75, 0.55], [0.2, 0.17, 0.15, 0.115, 0.075], 0, g); burst(o, sr, r, { dur: 0.06, f: 900, q: 0.5, gain: 2.4 * g, t60: 0.036 }); for (let i = 0; i < o.length; i++) o[i] = Math.tanh(1.5 * o[i]) * 0.75; return o; }
function stick(sr, r, g) { const o = new Float32Array(Math.ceil(sr * 0.13)), k = r.range(0.97, 1.03); modal(o, sr, [470, 880, 1460, 2120, 3050, 4300].map((f) => f * k), [0.35, 0.5, 0.6, 0.5, 0.4, 0.3], [0.07, 0.055, 0.045, 0.035, 0.025, 0.02], 0, 0.45 * g); burst(o, sr, r, { dur: 0.02, f: 3600, q: 0.5, gain: 1.1 * g, t60: 0.012 }); return o; }

// Zurna: a hard double reed that never stops for breath. Pulse through the two loud formants of the bore and bell
function zurna(n, sr, r, C, step) {
  const o = new Float32Array(n), N = notes(C), last = N[N.length - 1], w = 3; let k = 0, ph = 0, ph2 = 0.4, m = last[2], g = 0.8, vib = 0, z = 0;
  for (let i = 0; i < n; i++) {
    const t = i / sr; while (k < N.length - 1 && N[k + 1][0] * step <= t) k++; const [at, len, note, up, mark] = N[k], u = t - at * step, d = len * step; let to = note;
    if (mark === 't' && u > 0.03 && u < d * 0.8) to = (u * 11.5) % 1 < 0.45 ? up : note; else if (!mark && u < 0.022 && at % 2 === 0) to = up;                                       // trills, and a flick from above on the strong steps
    m += (to - m) * (1 - Math.exp(-1 / (0.0055 * sr))); vib = mark === 'v' && u > 0.12 ? Math.min(1, (u - 0.12) / 0.12) : 0;
    const f = mtof(m + 0.32 * vib * Math.sin(TAU * 6.1 * t)) * (1 + 0.0016 * Math.sin(TAU * 1.7 * t)), tongue = u < 0.012 ? 0.25 + 0.75 * u / 0.012 : 1, want = tongue * (1 + 0.22 * Math.exp(-u / 0.05)) * (u > d - 0.014 ? 0.55 : 1) * (1 - 0.16 * vib * Math.sin(TAU * 6.1 * t)); g += (want - g) * 0.02;
    const dt = f / sr; ph += dt; if (ph >= 1) ph -= 1; const dt2 = dt * 1.0035; ph2 += dt2; if (ph2 >= 1) ph2 -= 1; z = z * 0.3 + (r() * 2 - 1) * 0.7;
    o[i] = (pulse(ph, dt, 0.16) + 0.45 * pulse(ph2, dt2, 0.2)) * g * 0.4 + z * 0.035 * g;
  }
  const x = new Float32Array(n), q = new Float64Array(5); for (const [f, Q, a] of [[1150, 1.6, 1], [2950, 2.2, 0.95], [5200, 1.6, 0.3], [520, 0.8, 0.4]]) { coef('bp', f, Q, sr, 0, q); let z1 = 0, z2 = 0; for (let j = -Math.min(n, 2000); j < n; j++) { const v = o[(j + n) % n], y = q[0] * v + z1; z1 = q[1] * v - q[3] * y + z2; z2 = q[2] * v - q[4] * y; if (j >= 0) x[j] += y * a; } }
  for (let i = 0; i < n; i++) x[i] = Math.tanh(w * x[i]) / w; return x;
}
const saw = (p, dt) => 2 * p - 1 - (p < dt ? -((1 - p / dt) ** 2) : p > 1 - dt ? (1 + (p - 1) / dt) ** 2 : 0);
function pulse(p, dt, wd) { let q = p + wd; if (q >= 1) q -= 1; return saw(p, dt) - saw(q, dt); }

export function chase(sr, r, id, bar) {
  const C = CHASE[id]; if (!C) return null; const n = Math.round(C.bars * bar * sr), step = bar / C.steps, wrap = (x, len) => { for (let i = n; i < len; i++) x[i % n] += x[i]; return x.slice(0, n); }, room = Math.round(0.6 * sr), d = new Float32Array(n + sr), hit = (x, at, g = 1) => add(d, x, Math.round(at * sr), g);
  const cells = Math.round(C.bars * C.steps / C.drum[0].length); for (let c = 0; c < cells; c++) [...C.drum[c % C.drum.length]].forEach((x, i, all) => { const at = (c * all.length + i) * step + (i || c ? r.range(-0.003, 0.004) : 0), v = r.range(0.88, 1.05);
    if (x === 'D' || x === 'B') hit(mallet(sr, r, (i ? 0.88 : 1) * v), at); if (x === 'T' || x === 'B') hit(stick(sr, r, 0.8 * v), at); if (x === 't') hit(stick(sr, r, 0.36 * v), at); if (x === 'r') { hit(stick(sr, r, 0.34 * v), at); hit(stick(sr, r, 0.5 * v), at + step / 2); } });
  const z = fades(zurna(n, sr, r, C, step), sr, 0.004, 0.006), dry = new Float32Array(n + room); add(dry, z); const [a, b] = fdn(z, sr, { t60: 0.7, damp: 4200, size: 0.9, tail: 0.6 }); for (let i = 0; i < dry.length; i++) dry[i] += (a[i] + b[i]) * 0.16;       // a narrow street
  return [wrap(d, d.length), wrap(dry, dry.length)];
}
