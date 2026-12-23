// Small maths helpers shared by game and renderer. No dependencies, so the game logic also runs in Node tests.
export const TAU = Math.PI * 2;
export const DEG = Math.PI / 180;
export const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
export const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
export const lerp = (a, b, t) => a + (b - a) * t;
export const invLerp = (a, b, v) => clamp01((v - a) / (b - a));
export const smoothstep = (a, b, v) => { const t = invLerp(a, b, v); return t * t * (3 - 2 * t); };
export const smooth01 = (t) => { t = clamp01(t); return t * t * (3 - 2 * t); };
// Frame-rate independent exponential approach: covers `1 - e^-rate·dt` of the distance.
export const damp = (a, b, rate, dt) => lerp(a, b, 1 - Math.exp(-rate * dt));
export const approach = (v, target, step) => (v < target ? Math.min(target, v + step) : Math.max(target, v - step));
// Whole numbers as they are written in Turkish: 12.345. (Not with toLocaleString: its first use loads the browser's tables of numbers, 15 ms on a fast computer and several pictures on a phone)
export const dots = (n) => { const s = String(Math.abs(Math.round(n))); let o = ''; for (let i = 0; i < s.length; i++) o += (i && (s.length - i) % 3 === 0 ? '.' : '') + s[i]; return n <= -0.5 ? '-' + o : o; };
export const wrapPi = (a) => { a = (a + Math.PI) % TAU; if (a < 0) a += TAU; return a - Math.PI; };

// Deterministic random numbers (mulberry32) with a few conveniences.
export function rng(seed) {
  let s = (typeof seed === 'string' ? hash(seed) : seed) >>> 0;
  const f = () => { s = (s + 0x6d2b79f5) >>> 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  f.range = (a, b) => a + (b - a) * f();
  f.int = (a, b) => Math.floor(a + (b - a + 1) * f());
  f.pick = (arr) => arr[Math.floor(f() * arr.length)];
  f.sign = () => (f() < 0.5 ? -1 : 1);
  f.gauss = () => Math.sqrt(-2 * Math.log(1 - f())) * Math.cos(TAU * f());
  f.chance = (p) => f() < p;
  return f;
}
export function hash(str) { let h = 2166136261; for (let i = 0; i < str.length; i++) h = Math.imul(h ^ str.charCodeAt(i), 16777619); return h >>> 0; }
export function hash2(x, y) { let h = Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263); h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967296; }

// Smooth value noise in 1D and 2D, range -1..1, and fractal sums of it.
export function noise1(x, seed = 0) { const i = Math.floor(x), f = x - i, u = f * f * f * (f * (f * 6 - 15) + 10); return lerp(hash2(i, seed), hash2(i + 1, seed), u) * 2 - 1; }
export function noise2(x, y, seed = 0) {
  const i = Math.floor(x), j = Math.floor(y), f = x - i, g = y - j, u = f * f * f * (f * (f * 6 - 15) + 10), v = g * g * g * (g * (g * 6 - 15) + 10), k = seed * 7919;
  return lerp(lerp(hash2(i + k, j), hash2(i + 1 + k, j), u), lerp(hash2(i + k, j + 1), hash2(i + 1 + k, j + 1), u), v) * 2 - 1;
}
export function fbm1(x, oct = 4, seed = 0) { let a = 0.5, s = 0, n = 0; for (let o = 0; o < oct; o++) { s += a * noise1(x, seed + o * 17); n += a; x *= 2.03; a *= 0.5; } return s / n; }
export function fbm2(x, y, oct = 4, seed = 0) { let a = 0.5, s = 0, n = 0; for (let o = 0; o < oct; o++) { s += a * noise2(x, y, seed + o * 17); n += a; x = x * 2.03 + 11.3; y = y * 2.03 - 7.7; a *= 0.5; } return s / n; }

export const fmtTime = (t) => { t = Math.max(0, t); const m = Math.floor(t / 60), s = Math.floor(t % 60), c = Math.floor((t * 100) % 100); return `${m}:${String(s).padStart(2, '0')}.${String(c).padStart(2, '0')}`; };
export const fmtInt = (n) => String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, '.');
