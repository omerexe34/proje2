// Small pictures for the wet street of phones: what the shader of the strong devices works out anew for every pixel (waves, clouds in the water, rings of the rain, tyre tracks and lumps of the mud) is
// drawn once here, when the first wet trail is loaded, and only looked up on the way (wetlite.js). All of them go on where they end.
import * as THREE from '../../vendor/three/three.module.min.js';
import { rng } from '../core/math.js';

const TAU = Math.PI * 2, byte = (v) => Math.max(0, Math.min(255, Math.round(v * 255))), sig = (v) => byte(v * 0.5 + 0.5), step = (a, b, x) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
function picture(data, w, h) { const t = new THREE.DataTexture(data, w, h, THREE.RGBAFormat); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.needsUpdate = true; return t; }
const made = new Map(), once = (name, f) => { if (!made.has(name)) made.set(name, f()); return made.get(name); };

// 2 pi metres of water. Red, green: slope of the waves along and across (x 2.8). Blue: clouds, over 2 pi of r.xz / ( r.y + 0.28 ). Alpha: random numbers, read texel by texel
export const pond = (mud) => once(mud ? 'pondMud' : 'pond', () => {
  const N = 256, d = new Uint8Array(N * N * 4), r = rng(4711), { sin } = Math, k = TAU / N;
  for (let j = 0, o = 0; j < N; j++) for (let i = 0; i < N; i++, o += 4) {
    const x = i * k, z = j * k, a = sin(5 * x + 3 * z + 1.3 * sin(2 * z)), b = sin(-7 * x + 10 * z + 1.3 * sin(2 * x)), c = sin(12 * x - 5 * z + 2.2 * b), e = sin(5 * x - 15 * z + 2.2 * a);      // 1.1, 0.5, 0.5 and 0.4 m long: slow and wide, or a pole in the water becomes a crack
    d[o] = sig((0.9 * a - 0.8 * b + 0.7 * c + 0.4 * e) / 2.8); d[o + 1] = sig((0.8 * b + 0.8 * a - 0.8 * e + 0.4 * c) / 2.8);
    d[o + 2] = byte(mud ? step(-0.4, 0.5, sin(7 * x + 1.5 * sin(5 * z + 1)) * sin(8 * z + 1.6 * sin(4 * x + 2)) + 0.3 * sin(15 * x - 11 * z + 1.3 * sin(13 * z))) : step(-0.35, 0.80, sin(4 * x + 1.4 * sin(6 * z)) * sin(5 * z + 1.6 * sin(3 * x + 2) + 1) + 0.36 * sin(9 * x - 7 * z + 1.5 * sin(8 * z + 2 * sin(5 * x)))));
    d[o + 3] = r() * 256;
  }
  return picture(d, N, N);
});

// 8 x 8 drops, each somewhere in its field. Red: distance from its middle in fields (x 1.4), green, blue: the way there, alpha: when it falls
export const drops = () => once('drops', () => {
  const N = 256, C = 8, F = N / C, d = new Uint8Array(N * N * 4), r = rng(815);
  for (let b = 0; b < C; b++) for (let a = 0; a < C; a++) { const cx = 0.36 + 0.28 * r(), cz = 0.36 + 0.28 * r(), n = byte(r()); for (let j = 0; j < F; j++) for (let i = 0; i < F; i++) { const x = (i + 0.5) / F - cx, z = (j + 0.5) / F - cz, l = Math.hypot(x, z) || 1e-4, o = ((b * F + j) * N + a * F + i) * 4; d[o] = byte(l * 1.4); d[o + 1] = sig(x / l); d[o + 2] = sig(z / l); d[o + 3] = n; } }
  return picture(d, N, N);
});

// Mud. lumps: 2 pi metres, red, green: slope along and across (x 0.42), blue: how the water has eaten into the edge. ruts: the tracks of the tyres, 50.265 m along and from RUTS.z0 to z0 + RUTS.w across,
// red: how deep, green: slope across (d q 15, x 0.55), blue: distance from the middle of the nearest track (x 5 / m)
export const RUTS = { z0: -3, w: 4 };
export const lumps = () => once('lumps', () => {
  const N = 256, d = new Uint8Array(N * N * 4), { sin, cos } = Math, k = TAU / N, ax = [11, -6, 17, 3], az = [4, 13, -8, 20], bx = [27, -22, 39, -9], bz = [13, 29, -17, 47], ka = [0.0088, 0.0070, 0.0053, 0.0050], kb = [0.0033, 0.0027, 0.0023, 0.0021], wa = [2, 2, 3, 2];
  for (let j = 0, o = 0; j < N; j++) for (let i = 0; i < N; i++, o += 4) {
    const x = i * k, z = j * k, a = ax.map((q, n) => cos(q * x + az[n] * z + 1.8 * sin((n & 1 ? x : z) * wa[n]))); let u = 0, v = 0; for (let n = 0; n < 4; n++) { const e = cos(bx[n] * x + bz[n] * z + 1.7 * a[(n + 3) & 3]); u += a[n] * ax[n] * ka[n] + e * bx[n] * kb[n]; v += a[n] * az[n] * ka[n] + e * bz[n] * kb[n]; }
    d[o] = sig(u / 0.42); d[o + 1] = sig(v / 0.42); d[o + 2] = sig(sin(6 * x + 2 * sin(5 * z)) * sin(8 * z + 1.75 * sin(5 * x))); d[o + 3] = 255;
  }
  return picture(d, N, N);
});
export const ruts = () => once('ruts', () => {
  const W = 1024, H = 256, d = new Uint8Array(W * H * 4), { sin, exp, abs } = Math, A = [-2.15, -1.25, -0.45, 0.35], B = [0.35, 0.28, 0.42, 0.25], C = [0.375, 0.5, 0.25, 0.625], D = [0, 1.7, 3.1, 4.4], E = [1.5, 1.125, 1.875, 1.25], F = [2, 0.4, 5, 1.1], G = [0.875, 0.625, 0.75, 1], I = [1, 3, 5, 0];
  for (let i = 0; i < W; i++) { const x = (i / W) * 8 * TAU, m = A.map((a, n) => a + B[n] * sin(x * C[n] + D[n]) + 0.07 * sin(x * E[n] + F[n])), s = G.map((g, n) => 0.6 + 0.4 * sin(x * g + I[n])); for (let j = 0; j < H; j++) { const z = RUTS.z0 + ((j + 0.5) / H) * RUTS.w; let q = 0, t = 0, near = 9; for (let n = 0; n < 4; n++) { const e = z - m[n]; near = Math.min(near, abs(e)); if (abs(e) < 0.16) { const p = exp(-e * e * 500) * s[n]; q += p; t += e * p * 15; } } const o = (j * W + i) * 4; d[o] = byte(q); d[o + 1] = sig(t / 0.55); d[o + 2] = byte(near * 5); d[o + 3] = 255; } }
  const t = picture(d, W, H); t.wrapT = THREE.ClampToEdgeWrapping; return t;
});
export const PLAIN = once('plain', () => { const t = new THREE.DataTexture(new Uint8Array([128, 128, 128, 128]), 1, 1); t.needsUpdate = true; return t; });
