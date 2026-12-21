// Small offline DSP kit for the sound effects: everything works on plain Float32Arrays, so it runs in the browser,
// in a worker and in node (tests) alike. No Web Audio in here.

export const TAU = Math.PI * 2;
export const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
export const db = (d) => Math.pow(10, d / 20);
export const mtof = (m) => 440 * Math.pow(2, (m - 69) / 12);

// Deterministic random numbers (mulberry32) with a few handy shapes.
export function rng(seed) {
  let a = 0; const s = String(seed);
  for (let i = 0; i < s.length; i++) a = (Math.imul(a ^ s.charCodeAt(i), 0x5bd1e995) + 0x9e3779b9) | 0;
  const r = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  r.range = (lo, hi) => lo + (hi - lo) * r();
  r.gauss = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(TAU * r());
  r.pick = (arr) => arr[Math.floor(r() * arr.length)];
  return r;
}

export function noise(n, r) { const y = new Float32Array(n); for (let i = 0; i < n; i++) y[i] = r() * 2 - 1; return y; }

// RBJ biquad coefficients [b0, b1, b2, a1, a2]. type: lp hp bp notch peak ls hs
export function coef(type, f, q, sr, g = 0, out = new Float64Array(5)) {
  const w = TAU * clamp(f, 5, sr * 0.48) / sr, cw = Math.cos(w), al = Math.sin(w) / (2 * q), A = Math.pow(10, g / 40);
  let b0, b1, b2, a0, a1, a2;
  if (type === 'lp') { b1 = 1 - cw; b0 = b2 = b1 / 2; a0 = 1 + al; a1 = -2 * cw; a2 = 1 - al; }
  else if (type === 'hp') { b1 = -1 - cw; b0 = b2 = -b1 / 2; a0 = 1 + al; a1 = -2 * cw; a2 = 1 - al; }
  else if (type === 'bp') { b0 = al; b1 = 0; b2 = -al; a0 = 1 + al; a1 = -2 * cw; a2 = 1 - al; }
  else if (type === 'notch') { b0 = b2 = 1; b1 = -2 * cw; a0 = 1 + al; a1 = b1; a2 = 1 - al; }
  else if (type === 'peak') { b0 = 1 + al * A; b1 = -2 * cw; b2 = 1 - al * A; a0 = 1 + al / A; a1 = b1; a2 = 1 - al / A; }
  else {
    const s = type === 'ls' ? 1 : -1, r = 2 * Math.sqrt(A) * al;
    b0 = A * (A + 1 - s * (A - 1) * cw + r); b1 = s * 2 * A * (A - 1 - s * (A + 1) * cw); b2 = A * (A + 1 - s * (A - 1) * cw - r);
    a0 = A + 1 + s * (A - 1) * cw + r; a1 = -s * 2 * (A - 1 + s * (A + 1) * cw); a2 = A + 1 + s * (A - 1) * cw - r;
  }
  out[0] = b0 / a0; out[1] = b1 / a0; out[2] = b2 / a0; out[3] = a1 / a0; out[4] = a2 / a0;
  return out;
}

// In-place biquad. f and q may be functions of time (seconds); they are re-evaluated every 32 samples.
export function filt(x, type, f, q = 0.7071, sr = 48000, g = 0) {
  const n = x.length, dyn = typeof f === 'function' || typeof q === 'function', c = new Float64Array(5);
  let z1 = 0, z2 = 0;
  const F = typeof f === 'function' ? f : () => f, Q = typeof q === 'function' ? q : () => q;
  coef(type, F(0), Q(0), sr, g, c);
  for (let i = 0; i < n; i++) {
    if (dyn && (i & 31) === 0) coef(type, F(i / sr), Q(i / sr), sr, g, c);
    const v = x[i], y = c[0] * v + z1; z1 = c[1] * v - c[3] * y + z2; z2 = c[2] * v - c[4] * y; x[i] = y;
  }
  return x;
}

export function mul(x, e) { const n = x.length; if (typeof e === 'number') for (let i = 0; i < n; i++) x[i] *= e; else for (let i = 0; i < n; i++) x[i] *= e[i]; return x; }
export function shape(x, fn, sr) { for (let i = 0; i < x.length; i++) x[i] *= fn(i / sr); return x; }
export function add(out, x, at = 0, g = 1) { const n = Math.min(x.length, out.length - at); for (let i = Math.max(0, -at); i < n; i++) out[at + i] += x[i] * g; return out; }
export function drive(x, g = 2) { const k = 1 / Math.tanh(g); for (let i = 0; i < x.length; i++) x[i] = Math.tanh(x[i] * g) * k; return x; }
export function peak(x) { let p = 0; for (let i = 0; i < x.length; i++) { const a = Math.abs(x[i]); if (a > p) p = a; } return p; }
export function norm(x, to = 1) { const p = peak(x); return p > 0 ? mul(x, to / p) : x; }

// Envelopes as functions of time
export const exp60 = (t60, at = 0) => (t) => (t < at ? 0 : Math.exp(-6.9078 * (t - at) / t60));
export const perc = (a, t60) => (t) => (t < a ? t / a : Math.exp(-6.9078 * (t - a) / t60));
export function curve(pts) {                        // [[t, v], ...] linear segments
  return (t) => {
    if (t <= pts[0][0]) return pts[0][1];
    for (let i = 1; i < pts.length; i++) if (t <= pts[i][0]) { const a = pts[i - 1], b = pts[i]; return a[1] + (b[1] - a[1]) * (t - a[0]) / (b[0] - a[0]); }
    return pts[pts.length - 1][1];
  };
}
export function fades(x, sr, a = 0.001, r = 0.01) {
  const n = x.length, na = Math.min(n, Math.max(1, Math.round(a * sr))), nr = Math.min(n, Math.max(1, Math.round(r * sr)));
  for (let i = 0; i < na; i++) x[i] *= 0.5 - 0.5 * Math.cos(Math.PI * i / na);
  for (let i = 0; i < nr; i++) x[n - 1 - i] *= 0.5 - 0.5 * Math.cos(Math.PI * i / nr);
  return x;
}

// Adds decaying sinusoids (resonator recursion, two multiplications per mode and sample).
export function modal(out, sr, freqs, amps, t60s, at = 0, gain = 1, r = null) {
  const i0 = Math.round(at * sr);
  for (let k = 0; k < freqs.length; k++) {
    const f = freqs[k]; if (f > sr * 0.45) continue;
    const t60 = typeof t60s === 'number' ? t60s : t60s[k], a = (typeof amps === 'number' ? amps : amps[k]) * gain, w = TAU * f / sr, d = Math.exp(-6.9078 / (t60 * sr));
    const c1 = 2 * d * Math.cos(w), c2 = -d * d, ph = r ? r() * TAU : 0, n = Math.min(out.length, i0 + Math.ceil(t60 * 1.15 * sr));
    let y1 = Math.sin(ph - w) / d, y2 = Math.sin(ph - 2 * w) / (d * d);
    if (!r) { y1 = Math.sin(-w) / d; y2 = Math.sin(-2 * w) / (d * d); }
    for (let i = Math.max(0, i0); i < n; i++) { const y = c1 * y1 + c2 * y2; y2 = y1; y1 = y; out[i] += y * a; }
  }
  return out;
}

// Oscillator with frequency and gain given as functions of time (evaluated every 16 samples, interpolated). wave: sin, saw, sqr, tri
export function osc(out, sr, wave, freq, gain, at = 0, dur = Infinity, ph = 0) {
  const i0 = Math.round(at * sr), n = Math.min(out.length, i0 + Math.round(Math.min(dur, 1e6) * sr)), F = typeof freq === 'function' ? freq : () => freq, G = typeof gain === 'function' ? gain : () => gain;
  let f = F(0), g = G(0), df = 0, dg = 0;
  for (let i = i0; i < n; i++) {
    const j = i - i0;
    if ((j & 15) === 0) { const t = (j + 16) / sr, f1 = F(t), g1 = G(t); df = (f1 - f) / 16; dg = (g1 - g) / 16; }
    f += df; g += dg; const dt = f / sr; ph += dt; if (ph >= 1) ph -= 1;
    let y;
    if (wave === 'sin') y = Math.sin(TAU * ph);
    else if (wave === 'tri') y = 1 - 4 * Math.abs(ph - 0.5);
    else {
      y = 2 * ph - 1 - blep(ph, dt);
      if (wave === 'sqr') { let q = ph + 0.5; if (q >= 1) q -= 1; y = (y - (2 * q - 1 - blep(q, dt))) ; }
    }
    if (i >= 0) out[i] += y * g;
  }
  return out;
}
function blep(p, dt) { if (p < dt) { p /= dt; return p + p - p * p - 1; } if (p > 1 - dt) { p = (p - 1) / dt; return p * p + p + p + 1; } return 0; }

// Burst of noise through a band-pass, added to out.
export function burst(out, sr, r, { at = 0, dur = 0.1, f = 1000, q = 0.7, type = 'bp', env = null, gain = 1, a = 0.001, t60 = null, hp = 0, lp = 0 } = {}) {
  const n = Math.round(dur * sr), x = noise(n, r); filt(x, type, f, q, sr);
  if (hp) filt(x, 'hp', hp, 0.7071, sr); if (lp) filt(x, 'lp', lp, 0.7071, sr);
  shape(x, env || perc(a, t60 || dur), sr); fades(x, sr, 0.0003, Math.min(0.02, dur * 0.2));
  return add(out, x, Math.round(at * sr), gain);
}

// Slow random curve, roughly -1..1, bandwidth hz.
export function wander(n, sr, hz, r) {
  const y = new Float32Array(n), step = sr / (hz * 2); let a = r.gauss(), b = r.gauss(), c = r.gauss(), d = r.gauss(), p = 0;
  for (let i = 0; i < n; i++) {
    const f = p; y[i] = 0.55 * 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f * f + (3 * b - a - 3 * c + d) * f * f * f);
    p += 1 / step; if (p >= 1) { p -= 1; a = b; b = c; c = d; d = r.gauss(); }
  }
  return y;
}

// Compact stereo reverb for baked tails: 8 delay lines with a Householder matrix and damping. Returns [L, R] (wet only).
export function fdn(x, sr, { t60 = 1.2, damp = 5000, size = 1, pre = 0.01, lo = 180, tail = null } = {}) {
  const base = [0.0297, 0.0371, 0.0411, 0.0437, 0.0533, 0.0617, 0.0683, 0.0797], N = 8, n = x.length + Math.round((tail ?? t60) * sr), L = new Float32Array(n), R = new Float32Array(n);
  const len = base.map((b) => Math.round(b * size * sr)), buf = len.map((l) => new Float32Array(l)), pos = new Int32Array(N), g = len.map((l) => Math.pow(10, -3 * l / (t60 * sr))), lp = new Float64Array(N), hp = new Float64Array(N), c = 1 - Math.exp(-TAU * damp / sr), ch = Math.exp(-TAU * lo / sr), p0 = Math.round(pre * sr), o = new Float64Array(N);
  for (let i = 0; i < n; i++) {
    const inp = i - p0 >= 0 && i - p0 < x.length ? x[i - p0] : 0; let sum = 0;
    for (let k = 0; k < N; k++) { const v = buf[k][pos[k]]; lp[k] += c * (v - lp[k]); hp[k] = ch * hp[k] + (1 - ch) * lp[k]; o[k] = (lp[k] - hp[k]) * g[k]; sum += o[k]; }
    sum *= 2 / N;
    for (let k = 0; k < N; k++) { buf[k][pos[k]] = inp * (k & 1 ? -1 : 1) + o[k] - sum; if (++pos[k] >= len[k]) pos[k] = 0; }
    L[i] = (o[0] - o[2] + o[4] - o[6]) * 0.5; R[i] = (o[1] - o[3] + o[5] - o[7]) * 0.5;
  }
  return [L, R];
}

// Mono + optional reverb -> stereo pair
export function room(x, sr, wet = 0.2, opt = {}) {
  const [l, r] = fdn(x, sr, opt); for (let i = 0; i < l.length; i++) { const d = i < x.length ? x[i] : 0; l[i] = d + l[i] * wet; r[i] = d + r[i] * wet; } return [l, r];
}
export function panTo(L, R, x, p, at = 0, g = 1) { const a = (clamp(p, -1, 1) + 1) * Math.PI / 4; add(L, x, at, g * Math.cos(a) * 1.4142); add(R, x, at, g * Math.sin(a) * 1.4142); }
