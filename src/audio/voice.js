// Voices, synthesised: a glottal pulse with breath through five moving formants in a row. People who shout after the rider,
// a big dog. Plain Float32Arrays like sfx.js, which lists these sounds.

import { TAU, filt, add, fades, burst, curve, wander, fdn, clamp, shape } from './dsp.js';

const V = { a: [760, 1250, 2550], e: [560, 1850, 2550], 'ı': [420, 1400, 2400], i: [310, 2250, 2950], o: [500, 880, 2500], 'ö': [450, 1500, 2300], u: [340, 820, 2350], 'ü': [310, 1750, 2250], m: [250, 1150, 2200], n: [260, 1600, 2500], l: [360, 1250, 2700], r: [440, 1450, 1950], b: [230, 750, 2100], g: [260, 2000, 2400], h: [600, 1500, 2550] };
const buf = (sr, s) => new Float32Array(Math.ceil(sr * s));

// pts: [seconds, vowel, pitch Hz, voice, breath], everything glides from point to point. k size of the head (woman 1.17),
// open: share of the open glottis (small = pressed, loud), rough: hoarseness, trem: [Hz, depth],
// wide: damping of the formants, bright: dB above 1.6 kHz, which is where a shout carries, push: how far the throat is overdriven
export function say(sr, r, pts, { k = 1, open = 0.5, rough = 0.3, trem = [5.5, 0.012], tail = 0.06, wide = 1, bright = 8, push = 0.8 } = {}) {
  const dur = pts[pts.length - 1][0] + tail, n = Math.ceil(dur * sr), o = new Float32Array(n), wob = wander(n, sr, 9, r), step = 32;
  const f = new Float64Array(5), A = new Float64Array(5), B = new Float64Array(5), C = new Float64Array(5), y1 = new Float64Array(5), y2 = new Float64Array(5), bw = [85, 110, 160, 260, 340];
  const tp = open * 0.7, tn = open * 0.3, end = -Math.PI / (2 * tn); let ph = r(), p = 0, f0 = 100, df = 0, av = 0, dv = 0, ah = 0, dh = 0, amp = 1, per = 1, odd = 0, lp = 0, s1 = 0;
  for (let i = 0; i < n; i++) {
    if (i % step === 0) {
      const t = (i + step) / sr; while (p < pts.length - 2 && pts[p + 1][0] <= t) p++; const a = pts[p], b = pts[p + 1], u = clamp((t - a[0]) / Math.max(1e-4, b[0] - a[0]), 0, 1), s = u * u * (3 - 2 * u), Fa = V[a[1]], Fb = V[b[1]], done = clamp((dur - t) / tail, 0, 1);
      const nf = Math.max(30, a[2] + (b[2] - a[2]) * s) * (1 + trem[1] * Math.sin(TAU * trem[0] * t) + 0.012 * wob[i]); if (!i) f0 = nf; df = (nf - f0) / step; dv = ((a[3] + (b[3] - a[3]) * u) * done - av) / step; dh = ((a[4] + (b[4] - a[4]) * u) * done - ah) / step;
      for (let j = 0; j < 5; j++) { f[j] = j < 3 ? (Fa[j] + (Fb[j] - Fa[j]) * s) * k : [3500, 4500][j - 3] * k; if (!j) f[0] = Math.max(f[0], nf * 0.9); const R = Math.exp(-Math.PI * bw[j] * wide / sr); C[j] = -R * R; B[j] = 2 * R * Math.cos(TAU * f[j] / sr); A[j] = 1 - B[j] - C[j]; }       // a loud voice opens the mouth so far that the first formant follows the pitch
    }
    f0 += df; av += dv; ah += dh; const d = f0 * per / sr; ph += d;
    if (ph >= 1) { ph -= 1; odd ^= 1; amp = 1 + rough * (odd ? -0.45 : 0.1) + rough * 0.35 * r.gauss(); per = 1 + rough * 0.028 * r.gauss(); }                      // no two pulses are alike: hoarse
    let g = ph < tp ? Math.PI / (2 * tp) * Math.sin(Math.PI * ph / tp) : ph < open ? end * Math.sin(Math.PI / 2 * (ph - tp) / tn) : 0;
    let q = ph - open; if (q >= 0 && q < d) { q /= d; g += end * 0.5 * (1 - q) * (1 - q); } else if (q < 0 && q > -d) { q = 1 + q / d; g -= end * 0.5 * q * q; }                                                       // the glottis snaps shut without aliasing
    const w = r() * 2 - 1; lp += 0.55 * (w - lp); let x = g * amp * av * 0.16 + (lp * 0.35 + (w - s1) * 0.35) * ah * (0.55 + 0.45 * (ph < open ? 1 : 0) * Math.min(1, av * 3) + 0.45 * (av < 0.05 ? 1 : 0)); s1 = w;
    for (let j = 0; j < 5; j++) { const v = A[j] * x + B[j] * y1[j] + C[j] * y2[j]; y2[j] = y1[j]; y1[j] = v; x = v; } o[i] = x;
  }
  filt(o, 'hp', 150 * k, 0.7, sr); filt(o, 'hs', 1600, 0.6, sr, bright); let e = 0, m = 0; for (const v of o) { e += v * v; if (v * v > 1e-7) m++; } const q = push / Math.sqrt(e / Math.max(1, m) + 1e-12); for (let i = 0; i < n; i++) o[i] = Math.tanh(o[i] * q * 0.8) * 0.5;
  return fades(o, sr, 0.002, 0.02);
}
// Bursts of the lips (p, b), the tongue (t, r) and the palate (g, k)
const pop = (o, sr, r, at, f, g, t60 = 0.02) => burst(o, sr, r, { at, dur: t60 * 2, f, q: 0.8, gain: g, t60 });
// A voice from far away: the high end is gone, the houses answer
function away(x, sr, { lp = 3000, wet = 0.5, echo = 0.23, back = 0.35, tail = 0.8 }) {
  const n = x.length + Math.round(tail * sr), m = new Float32Array(n); add(m, x); filt(m, 'hp', 330, 0.7, sr); filt(m, 'lp', lp, 0.6, sr); const e = m.slice(0, x.length); filt(e, 'lp', lp * 0.6, 0.7, sr); add(m, e, Math.round(echo * sr), back); add(m, e, Math.round(echo * 2.3 * sr), back * 0.4);
  const [l, q] = fdn(m, sr, { t60: 1.2, damp: lp * 0.8, size: 1.4, pre: 0.02, tail: 0 }); for (let i = 0; i < n; i++) m[i] += (l[i] + q[i]) * 0.5 * wet; return fades(m, sr, 0.001, tail * 0.6);
}

// ---- the uncle ---------------------------------------------------------------------------------------------------------------
const OLD = { k: 0.99, open: 0.4, rough: 0.55, trem: [6.1, 0.018], bright: 11, push: 0.72 };
// "Heeey!", "Hooop!", "Heeyt!"
export const dayiHey = (sr, r, v = 0) => {
  if (v === 1) { const o = say(sr, r, [[0, 'h', 200, 0, 0.7], [0.07, 'o', 215, 0.15, 0.7], [0.12, 'o', 262, 0.95, 0.15], [0.27, 'o', 318, 1, 0.08], [0.46, 'o', 292, 1, 0.08], [0.6, 'o', 236, 0.85, 0.1], [0.635, 'b', 190, 0, 0.05], [0.7, 'b', 180, 0, 0]], OLD); pop(o, sr, r, 0.69, 950, 0.5, 0.03); return o; }
  if (v === 2) { const o = say(sr, r, [[0, 'h', 210, 0, 0.8], [0.06, 'e', 235, 0.2, 0.8], [0.1, 'e', 290, 1, 0.15], [0.24, 'e', 352, 1, 0.08], [0.4, 'e', 338, 1, 0.08], [0.52, 'i', 300, 0.9, 0.08], [0.6, 'i', 262, 0.8, 0.1], [0.625, 'i', 240, 0, 0.05], [0.72, 'i', 230, 0, 0]], OLD); pop(o, sr, r, 0.69, 3600, 0.75, 0.035); pop(o, sr, r, 0.69, 1900, 0.35, 0.02); return o; }
  return say(sr, r, [[0, 'h', 190, 0, 0.7], [0.08, 'e', 200, 0.15, 0.75], [0.13, 'e', 245, 0.95, 0.15], [0.32, 'e', 312, 1, 0.08], [0.58, 'e', 286, 1, 0.08], [0.76, 'i', 238, 0.8, 0.1], [0.92, 'i', 172, 0.25, 0.2], [0.98, 'i', 160, 0, 0]], OLD);
};
// Muttering under the breath, out of breath: a string of short syllables between two gasps
export const dayiGrumble = (sr, r, v = 0) => {
  const plan = [['ım ne ya pı yor', 'öf'], ['bu ne be', 'ah', 'gö rür sün'], ['öf', 'öf', 'ne di yo rum']][v % 3], P = [[0, 'h', 120, 0, 0]]; let t = 0.02, at = [];
  const gasp = (d, g) => { P.push([t + 0.03, 'h', 120, 0, 0.1 * g], [t + d * 0.45, 'a', 125, 0, 0.75 * g], [t + d, 'h', 120, 0, 0.05]); t += d + 0.04; };
  gasp(0.2, 0.55);
  for (const part of plan) { const syl = part.split(' '), top = r.range(158, 182); if (syl.length === 1) { const a = syl[0][0]; P.push([t, a, top * 1.12, 0, 0.3], [t + 0.05, a, top * 1.22, 0.85, 0.35], [t + 0.2, a, top * 0.95, 0.6, 0.45], [t + 0.36, syl[0][1] === 'f' ? 'u' : 'h', top * 0.75, 0, 0.7], [t + 0.48, 'h', 110, 0, 0]); t += 0.5; }
    else for (let i = 0; i < syl.length; i++) { const s = syl[i], d = r.range(0.115, 0.165) * (i === syl.length - 1 ? 1.5 : 1), f = top * (1 - 0.055 * i) * r.range(0.94, 1.07) * (i === 1 ? 1.12 : 1), c = s[0], m = [...s].find((x) => 'aeıioöuü'.includes(x)), nas = 'mnl'.includes(c), last = s.length > 2 || 'mnr'.includes(s[s.length - 1]) ? s[s.length - 1] : m;
      if (c !== m) { const q = nas ? c : 'yr'.includes(c) ? (c === 'y' ? 'i' : 'r') : c === 'g' ? 'g' : 'b'; P.push([t, q, f * 0.97, nas ? 0.4 : c === 'y' ? 0.5 : 0.12, 0.05]); if ('bpgdt'.includes(c)) at.push([t + 0.028, c === 'g' ? 1900 : c === 'd' ? 3000 : 900]); }
      P.push([t + d * 0.3, m, f, 0.8, 0.14], [t + d * 0.72, m, f * 0.98, 0.72, 0.16], [t + d, V[last] ? last : m, f * 0.93, 0.32, 0.1]); t += d; }
    gasp(r.range(0.17, 0.24), 0.75); }
  P.push([t + 0.03, 'h', 110, 0, 0]); const o = say(sr, r, P, { k: 0.97, open: 0.5, rough: 0.7, trem: [6.3, 0.02], tail: 0.05, bright: 10 }); for (const [a, f] of at) pop(o, sr, r, a, f, 0.05, 0.012); filt(o, 'hp', 230, 0.7, sr); filt(o, 'peak', 1500, 0.7, sr, 5); return o;
};
// "Gel buraya!" (and a shorter call), shouted down the whole street: little more than the melody arrives
export const dayiYell = (sr, r, v = 0) => {
  const P = v ? [[0, 'b', 225, 0, 0], [0.04, 'u', 255, 0.9, 0.1], [0.3, 'u', 292, 1, 0.05], [0.4, 'r', 280, 0.5, 0.05], [0.47, 'r', 272, 0, 0.05], [0.6, 'b', 270, 0, 0], [0.64, 'u', 285, 0.9, 0.05], [0.76, 'r', 300, 0.35, 0.05], [0.82, 'a', 345, 1, 0.05], [1.15, 'a', 372, 1, 0.05], [1.5, 'a', 330, 1, 0.05], [1.72, 'a', 262, 0.6, 0.1], [1.84, 'a', 225, 0, 0]]
    : [[0, 'g', 225, 0, 0], [0.04, 'e', 250, 0.95, 0.08], [0.2, 'e', 275, 1, 0.05], [0.32, 'l', 255, 0.55, 0.05], [0.37, 'b', 240, 0.1, 0], [0.42, 'u', 265, 0.95, 0.05], [0.56, 'u', 270, 0.95, 0.05], [0.6, 'r', 275, 0.35, 0.05], [0.65, 'a', 310, 1, 0.05], [0.84, 'a', 325, 1, 0.05], [0.93, 'i', 335, 0.7, 0.05], [1.02, 'a', 378, 1, 0.05], [1.4, 'a', 366, 1, 0.05], [1.75, 'a', 305, 0.9, 0.05], [1.98, 'a', 232, 0.35, 0.1], [2.08, 'a', 215, 0, 0]];
  const o = say(sr, r, P, { ...OLD, rough: 0.45 }); return away(o, sr, {});
};
// ---- the aunt: "Aaa!" goes up in outrage, "Uuu!" falls over the shame of it ----------------------------------------------------
const AUNT = { k: 1.17, open: 0.42, rough: 0.34, trem: [6.8, 0.026], bright: 11, push: 0.66 };
export const teyzeShout = (sr, r, v = 0) => (v ? say(sr, r, [[0, 'u', 420, 0, 0.35], [0.05, 'u', 470, 0.9, 0.12], [0.18, 'u', 585, 1, 0.06], [0.42, 'u', 560, 1, 0.06], [0.7, 'u', 430, 0.85, 0.08], [0.92, 'u', 330, 0.4, 0.15], [1.02, 'u', 300, 0, 0]], AUNT)
  : say(sr, r, [[0, 'a', 380, 0, 0.45], [0.05, 'a', 430, 0.9, 0.15], [0.2, 'a', 545, 1, 0.08], [0.42, 'a', 655, 1, 0.06], [0.62, 'a', 610, 1, 0.06], [0.78, 'a', 470, 0.6, 0.12], [0.88, 'a', 400, 0, 0]], AUNT));

// ---- a big dog ---------------------------------------------------------------------------------------------------------------
function woof(o, sr, r, at, g, p = 1) {
  const f = 176 * p * r.range(0.94, 1.06), len = r.range(0.17, 0.21), x = say(sr, r, [[0, 'u', f * 0.8, 0.2, 0.2], [0.022, 'o', f * 1.5, 1, 0.55], [0.06, 'a', f * 2.1, 1, 0.75], [0.11, 'a', f * 1.75, 0.9, 0.6], [len, 'o', f * 0.9, 0.15, 0.3], [len + 0.04, 'u', f * 0.7, 0, 0]], { k: 0.84, open: 0.36, rough: 1.05, trem: [38, 0.05], tail: 0.04, wide: 1.7, bright: 9 });
  const c = buf(sr, 0.09); burst(c, sr, r, { dur: 0.08, f: 520 * p, q: 1.1, gain: 0.8, a: 0.008, t60: 0.06 }); add(x, c, Math.round(0.012 * sr), 0.25); let m = 0; for (const s of x) m = Math.max(m, Math.abs(s)); for (let i = 0; i < x.length; i++) x[i] = Math.tanh(x[i] / m * 2.4); add(o, x, Math.round(at * sr), g);
}
export const bark = (sr, r, v = 0) => { const hits = [[[0, 1, 1]], [[0, 0.9, 1], [0.27, 1, 1.05]], [[0.24, 1, 0.94], [0.47, 0.8, 1.02], [0.68, 0.92, 0.98]]][v % 3], o = buf(sr, hits[hits.length - 1][0] + 0.34);
  if (v === 2) add(o, shape(say(sr, r, [[0, 'u', 86, 0.2, 0.2], [0.09, 'ö', 98, 0.9, 0.5], [0.22, 'a', 122, 1, 0.5], [0.27, 'o', 120, 0, 0]], { k: 0.86, open: 0.35, rough: 1.1, trem: [27, 0.1], wide: 1.5 }), curve([[0, 0.3], [0.22, 1.1]]), sr), 0, 0.75);       // it growls first
  for (const [t, g, p] of hits) woof(o, sr, r, t, g, p); filt(o, 'hp', 140, 0.7, sr); return fades(o, sr, 0.001, 0.08); };
export const pant = (sr, r) => { const n = 7, iv = r.range(0.115, 0.13), P = [[0, 'h', 100, 0, 0]]; for (let i = 0; i < n * 2; i++) { const out = i % 2 === 0, t = 0.01 + i * iv, g = (out ? 1 : 0.5) * r.range(0.8, 1.1); P.push([t, out ? 'a' : 'ı', 100, 0, 0.05], [t + iv * 0.35, out ? 'a' : 'i', 100, out ? 0.02 : 0, g], [t + iv * 0.85, out ? 'ö' : 'ı', 100, 0, 0.06]); }
  P.push([n * 2 * iv + 0.04, 'h', 100, 0, 0]); return say(sr, r, P, { k: 0.88, rough: 0.6, wide: 2, tail: 0.03, push: 0.6 }); };
