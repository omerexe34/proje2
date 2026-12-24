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

// Mud. lumps: 2 pi metres, red, green: slope along and across (x 0.42), blue: hollows in which water stands, alpha: how the edge of the mud is frayed. ruts: the tracks of the tyres, 50.265 m along and from RUTS.z0 to z0 + RUTS.w across,
// red: how deep, green: slope across (d q 15, x 0.55), blue: distance from the middle of the nearest track (x 5 / m)
export const RUTS = { z0: -3, w: 4 };
// (a height field like kneaded earth: clods of many sizes, a little longer along the trail than across, and between them hollows where the water has laid the mud smooth. A few regular waves looked like fish scales)
// Noise without a grid: random numbers, blurred three times with a window of 2 a + 1 by 2 b + 1 points that goes on at the other side; mean 0, spread 1
const cloud = (N, a, b, r) => {
  let A = Float32Array.from({ length: N * N }, () => r() - 0.5), B = new Float32Array(N * N);
  for (let k = 0; k < 6; k++) { const w = k & 1 ? b : a, p = k & 1 ? N : 1, q = k & 1 ? 1 : N; for (let l = 0; l < N; l++) { let t = 0; const o = l * q; for (let i = -w; i <= w; i++) t += A[o + ((i + N) % N) * p]; for (let i = 0; i < N; i++) { B[o + i * p] = t; t += A[o + ((i + w + 1) % N) * p] - A[o + ((i - w + N) % N) * p]; } } [A, B] = [B, A]; }
  let m = 0, v = 0; for (const x of A) m += x; m /= A.length; for (const x of A) v += (x - m) ** 2; v = 1 / Math.sqrt(v / A.length); for (let i = 0; i < A.length; i++) A[i] = (A[i] - m) * v; return A;
};
export const lumps = () => once('lumps', () => {
  const N = 256, n = N * N, d = new Uint8Array(n * 4), r = rng(2207), H = new Float32Array(n), A = cloud(N, 13, 8, r), B = cloud(N, 5, 4, r), C = cloud(N, 2, 2, r), D = cloud(N, 1, 1, r), E = cloud(N, 9, 7, r), m = (2 * TAU) / N, low = (o) => step(0.35, -1.0, A[o] + 0.35 * B[o]);
  for (let o = 0; o < n; o++) H[o] = (0.0170 * A[o] + 0.0105 * B[o] + (0.0052 * C[o] + 0.0022 * D[o]) * (0.5 + 0.5 * step(-1, 1, E[o]))) * (1 - 0.85 * low(o));
  for (let j = 0, o = 0; j < N; j++) for (let i = 0; i < N; i++, o++) { const l = j * N, u = (H[l + ((i + 1) % N)] - H[l + ((i + N - 1) % N)]) / m, v = (H[((j + 1) % N) * N + i] - H[((j + N - 1) % N) * N + i]) / m; d[o * 4] = sig(u / 0.42); d[o * 4 + 1] = sig(v / 0.42); d[o * 4 + 2] = byte(0.5 - 0.22 * (A[o] + 0.35 * B[o])); d[o * 4 + 3] = byte(0.5 + 0.13 * E[o] + 0.075 * B[(o + n / 2) % n] + 0.055 * C[(o + n / 3 | 0) % n]); }
  return picture(d, N, N);
});
export const ruts = () => once('ruts', () => {
  const W = 1024, H = 256, d = new Uint8Array(W * H * 4), { sin, exp, abs } = Math, A = [-2.15, -1.25, -0.45, 0.35], B = [0.35, 0.28, 0.42, 0.25], C = [0.375, 0.5, 0.25, 0.625], D = [0, 1.7, 3.1, 4.4], E = [1.5, 1.125, 1.875, 1.25], F = [2, 0.4, 5, 1.1], G = [0.875, 0.625, 0.75, 1], I = [1, 3, 5, 0];
  for (let i = 0; i < W; i++) { const x = (i / W) * 8 * TAU, m = A.map((a, n) => a + B[n] * sin(x * C[n] + D[n]) + 0.07 * sin(x * E[n] + F[n])), s = G.map((g, n) => 0.6 + 0.4 * sin(x * g + I[n])); for (let j = 0; j < H; j++) { const z = RUTS.z0 + ((j + 0.5) / H) * RUTS.w; let q = 0, t = 0, near = 9; for (let n = 0; n < 4; n++) { const e = z - m[n]; near = Math.min(near, abs(e)); if (abs(e) < 0.16) { const p = exp(-e * e * 500) * s[n]; q += p; t += e * p * 15; } } const o = (j * W + i) * 4; d[o] = byte(q); d[o + 1] = sig(t / 0.55); d[o + 2] = byte(near * 5); d[o + 3] = 255; } }
  const t = picture(d, W, H); t.wrapT = THREE.ClampToEdgeWrapping; return t;
});
export const PLAIN = once('plain', () => { const t = new THREE.DataTexture(new Uint8Array([128, 128, 128, 128]), 1, 1); t.needsUpdate = true; return t; });
