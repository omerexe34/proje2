// What only the map Karadeniz has: running water (stream, waterfall, spray with its rainbow), mist between the hills, hedges of tea that follow the slope,
// broken rock, ropes and things that glide along them. Everything is a finished picture or a few reads of one small noise picture: no light at run time.
import * as THREE from 'three';
import { U, FOG_V, SHADOW_V, SHADOW_F } from '../globals.js';
import { clamp, clamp01, lerp, smoothstep, noise2, hash2, rng } from '../../core/math.js';

const V3 = (...v) => new THREE.Vector3(...v);

// ---- one noise picture for everything that flows ------------------------------------------------------------------------------
// r: soft clouds, g: falling water (heads with long tails behind them), b: lace of foam, a: fine grain. All of it repeats
let NOISE = null;
export function noise() {
  if (NOISE) return NOISE; const n = 256, r = rng(4711), D = new Uint8Array(n * n * 4);
  const lattice = (cx, cy) => { const v = Float32Array.from({ length: cx * cy }, () => r()), o = new Float32Array(n * n); for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const X = x / n * cx, Y = y / n * cy, i = X | 0, j = Y | 0, f = X - i, g = Y - j, u = f * f * (3 - 2 * f), w = g * g * (3 - 2 * g), i1 = (i + 1) % cx, j1 = (j + 1) % cy; o[y * n + x] = lerp(lerp(v[j * cx + i], v[j * cx + i1], u), lerp(v[j1 * cx + i], v[j1 * cx + i1], u), w); } return o; };
  const sum = (L) => { const o = new Float32Array(n * n); for (const [cx, cy, k] of L) { const q = lattice(cx, cy); for (let i = 0; i < o.length; i++) o[i] += q[i] * k; } return o; };
  const put = (A, c, dev) => { let m = 0, s = 0; for (const v of A) m += v / A.length; for (const v of A) s += (v - m) ** 2 / A.length; s = Math.sqrt(s); for (let i = 0; i < A.length; i++) D[i * 4 + c] = clamp(128 + (A[i] - m) / s * dev, 0, 255); };
  put(sum([[4, 4, 1], [8, 8, 0.6], [16, 16, 0.32], [40, 40, 0.16]]), 0, 52); put(sum([[24, 24, 1], [48, 48, 0.8], [110, 110, 0.6]]), 3, 48);
  const g = sum([[20, 5, 1], [44, 10, 0.8], [96, 22, 0.6]]); for (let x = 0; x < n; x++) { let v = 0; for (let k = 2 * n - 1; k >= 0; k--) { const o = (k % n) * n + x; v = Math.max(g[o], v - 0.017); if (k < n) g[o] = lerp(g[o], v, 0.8); } } put(g, 1, 54);
  const c = 13, P = Float32Array.from({ length: c * c * 2 }, () => r()), F = new Float32Array(n * n); for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const X = x / n * c, Y = y / n * c, i = X | 0, j = Y | 0; let a = 9, b = 9; for (let q = -1; q <= 1; q++) for (let p = -1; p <= 1; p++) { const k = (((j + q + c) % c) * c + (i + p + c) % c) * 2, d = Math.hypot(i + p + P[k] - X, j + q + P[k + 1] - Y); if (d < a) { b = a; a = d; } else if (d < b) b = d; } F[y * n + x] = Math.exp(-(b - a) * 7); } put(F, 2, 60);
  NOISE = new THREE.DataTexture(D, n, n, THREE.RGBAFormat); NOISE.wrapS = NOISE.wrapT = THREE.RepeatWrapping; NOISE.minFilter = THREE.LinearMipmapLinearFilter; NOISE.magFilter = THREE.LinearFilter; NOISE.generateMipmaps = true; NOISE.anisotropy = 4; NOISE.name = 'flow'; NOISE.needsUpdate = true; return NOISE;
}

// Things that lie along the trail in many pieces, all in one mesh: of its long list of triangles only the stretch from the first to the last piece in sight is drawn. One drawing call
// L: { a, b (metres along the trail), I, at: { name: [numbers, how many each] } }, sorted. by, from, reach: pieces whose place `by` lies between camera + from and camera + reach
export function along(world, name, material, order, L, { back = 6, behind = 6, reach = 200, from = null, by = null, group = null } = {}) {
  const g = new THREE.BufferGeometry(), n = L.reduce((s, p) => s + p.I.length, 0), I = new Uint32Array(n), R = []; let o = 0, v = 0; const names = Object.keys(L[0].at); for (const p of L) { for (let i = 0; i < p.I.length; i++) I[o + i] = p.I[i] + v; R.push([p.a, p.b, o, p.I.length]); o += p.I.length; const [d, s] = p.at[names[0]]; v += d.length / s; }
  for (const k of names) { const s = L[0].at[k][1], D = new Float32Array(L.reduce((q, p) => q + p.at[k][0].length, 0)); let c = 0; for (const p of L) { D.set(p.at[k][0], c); c += p.at[k][0].length; } g.setAttribute(k, new THREE.BufferAttribute(D, s)); } g.setIndex(new THREE.BufferAttribute(I, 1));
  const m = new THREE.Mesh(g, material); m.name = name; m.matrixAutoUpdate = false; m.frustumCulled = false; m.renderOrder = order; (group || world.scene).add(m);
  world.addUpdater((dt, w) => { const x = w.cam.position.x, b = w._back ? behind : back; let i = 0, j = R.length; while (i < j && R[i][1] < x - b) i++; if (from !== null) while (i < j && by[i] < x + from) i++; while (j > i && (by ? by[j - 1] >= x + reach && from === null : R[j - 1][0] > x + reach)) j--; if (by && from !== null) while (j > i && R[j - 1][0] > x + reach) j--; m.visible = j > i; if (m.visible) g.setDrawRange(R[i][2], R[j - 1][2] + R[j - 1][3] - R[i][2]); });
  m.userData.reach = (a, b) => { let i = 0, j = R.length; while (i < j && R[i][1] < a) i++; while (j > i && R[j - 1][0] > b) j--; return j > i ? [R[i][2], R[j - 1][2] + R[j - 1][3] - R[i][2]] : [0, 0]; }; return m;
}

// ---- what the riding camera sees --------------------------------------------------------------------------------------------------------
// Its picture is upright and narrow: of the ground 40 m beside the trail nothing is in it until it lies 70 m ahead, and yet all of it was drawn. So there is a list of triangles for every stretch
// of STEP metres in which the camera can stand, worked out while loading: only the pieces that can be in the picture from there, those further on with fewer triangles. All lists lie one behind
// the other in the chip, riding only moves the place where it begins to read (the same idea as in hill.js, with the sides cut off as well). For a camera that looks elsewhere (start, finish,
// falls, the free look around) there is the long list of along(), over the whole width. Both use the same points.
const STEP = 20, SIDE = 2.4, NEAR = 12, LANE = [-4.6, 2.6];
// Does the camera look along the trail? Measured on whole rides: to the side its picture reaches 0.33 m for each metre ahead at half its height and 0.54 m in the lower corners, which show nothing but the
// ground close by. SIDE and NEAR hold as long as it stays below 0.40 and 0.60
const along1 = (c) => { const e = c.matrixWorld.elements, v = Math.tan(c.fov * Math.PI / 360), h = v * c.aspect; for (let i = 0; i < 4; i++) { const a = i & 1 ? h : -h, b = i & 2 ? 0 : -v, x = a * e[0] + b * e[4] - e[8], z = Math.abs(a * e[2] + b * e[6] - e[10]); if (!(z < x * (i & 2 ? 0.40 : 0.60))) return false; } return true; };
// L: { a, b (from where to where along the trail), c, d (and across), by (where its stretch begins), lv (1: only nearer than `fine`, 2: only from there on, 0: always), I, less: [[metres, I] …] (from so far on with
// these triangles instead), at: { name: [numbers, how many each] } }. mirror: the simplest shapes of what lies behind the camera are kept ready for the mirror (rear.js). Pieces may share their points: then `at` is the same object
export function sight(world, name, material, order, L, { reach = 200, back = 6, behind = 70, fine = 0, group = null, mirror = false } = {}) {
  L.sort((p, q) => p.by - q.by || p.c - q.c || p.lv - q.lv); const names = Object.keys(L[0].at), A = {}; let n = 0; const V = new Map(); for (const p of L) { if (!V.has(p.at)) { V.set(p.at, n); n += p.at.position[0].length / 3; } p.v = V.get(p.at); }
  for (const k of names) { const s = L[0].at[k][1], D = new Float32Array(n * s); for (const [at, v] of V) D.set(at[k][0], v * s); A[k] = new THREE.BufferAttribute(D, s); } const Int = n < 65536 ? Uint16Array : Uint32Array;
  const mesh = (I) => { const g = new THREE.BufferGeometry(); for (const k of names) g.setAttribute(k, A[k]); g.setIndex(new THREE.BufferAttribute(I, 1)); g.setDrawRange(0, 3); const m = new THREE.Mesh(g, material); m.name = name; m.matrixAutoUpdate = false; m.frustumCulled = false; m.visible = false; m.renderOrder = order; (group || world.scene).add(m); return m; };
  const fill = (jobs) => { let t = 0; for (const J of jobs) for (const [, I] of J) t += I.length; const D = new Int(t), at = []; let o = 0; for (const J of jobs) { const o0 = o; for (const [p, I] of J) for (let i = 0; i < I.length; i++) D[o++] = I[i] + p.v; at.push(o0, o - o0); } return [D, at]; };
  const T = world.track, x0 = T.x0 - 30, n1 = Math.ceil((T.finishX + 70 - x0) / STEP), jobs = [], off = (p) => Math.max(0, p.c - LANE[1], LANE[0] - p.d), less = (p, m) => { let I = p.I; for (const [d, J] of p.less || []) if (m > d) I = J; return I; };
  for (let k = 0; k < n1; k++) { const x = x0 + k * STEP, J = []; for (const p of L) { const m = p.by - x - STEP / 2; if (p.b < x - back || p.b < x + SIDE * off(p) - NEAR || p.a > x + STEP + reach || (p.lv === 1 && m >= fine) || (p.lv === 2 && m < fine)) continue; J.push([p, less(p, m)]); } jobs.push(J); }
  // the mirror looks back, 85 m far and a little to the side, where the one who comes from behind runs
  if (mirror) for (let k = 0; k < n1; k++) { const x = x0 + k * STEP, J = []; for (const p of L) if (p.lv !== 1 && p.b > x - 85 && p.a < x + STEP + 2 && x + STEP - p.a > off(p) * 1.4 - 8) J.push([p, less(p, 60)]); jobs.push(J); }
  const [D, at] = fill(jobs), m = mesh(D), far = []; for (const lv of [0, 1, 2]) { const R = L.filter((p) => p.lv === lv); if (R.length) { const [I, o] = fill(R.map((p) => [[p, p.I]])); far.push({ m: mesh(I), R, o, from: lv === 2 ? fine : -1e9, to: lv === 1 ? fine : 1e9 }); } }
  world.addUpdater((dt, w) => {
    const c = w.cam, x = c.position.x, k = Math.floor((x - x0) / STEP), z = c.position.z, G = m.geometry.drawRange, ok = k >= 0 && k < n1 && z > LANE[0] - 1 && z < LANE[1] + 1 && along1(c); m.visible = false; if (ok) { G.start = at[k * 2]; G.count = at[k * 2 + 1]; m.visible = G.count > 0; }
    for (const q of far) { const { R, o } = q, V = q.m.geometry.drawRange, b = w._back ? behind : back; q.m.visible = false; if (ok) continue; let i = 0, j = R.length; while (i < j && (R[i].b < x - b || R[i].by < x + q.from)) i++; while (j > i && (R[j - 1].a > x + reach || R[j - 1].by >= x + q.to)) j--; if (j > i) { V.start = o[i * 2]; V.count = o[j * 2 - 2] + o[j * 2 - 1] - V.start; q.m.visible = true; } }
  });
  if (mirror) { const out = [0, 0]; m.userData.span = (a, b) => { const k = n1 + clamp(Math.floor((b - 2 - x0) / STEP), 0, n1 - 1); out[0] = at[k * 2]; out[1] = at[k * 2 + 1]; return out; }; } return m;
}

// A stretch of the hillside (hill.js: rows of 14 corners on each side of the trail, in the first three columns a corner at every half step as well) in strips of 12 m, four of them across.
// Further on rows are left out where the ground between them is as good as straight; the choice holds for a whole row, so that no crack opens between two strips
export function strips(m) {
  const n = 14, A = m.geometry.attributes, P = A.position.array, N = (P.length / 3 - 28) / 34, at = Object.fromEntries(Object.entries(A).map(([k, v]) => [k, [v.array, v.itemSize]])), out = [];
  // a face that is steep along the trail has corners of its own: on them the picture of the ground climbs as well (it was drawn out to stripes metres long)
  const more = [], own = new Map(), twin = (q, s) => { if (!s) return q; const k = 2 * q + (s > 0 ? 1 : 0); let r = own.get(k); if (r === undefined) { own.set(k, r = P.length / 3 + more.length); more.push([q, s]); } return r; };
  for (const right of [0, 1]) {
    const base = right * (17 * N + 14), mid = base + (N + 1) * n, D = []; for (let j = 0; j < n; j++) D.push(Math.abs(P[(base + j) * 3 + 2] - P[base * 3 + 2]));
    const rows = (i, e, most, tol, R) => { let bad = e - i > most; for (let q = i + 1; q < e && !bad; q++) for (let j = 0; j < n; j++) { const y = (r) => P[(base + r * n + j) * 3 + 1]; if (Math.abs(lerp(y(i), y(e), (q - i) / (e - i)) - y(q)) > tol * (1 + D[j] / 40)) { bad = true; break; } } if (!bad || e - i < 2) R.push([i, e]); else { const h = (i + e) >> 1; rows(i, h, most, tol, R); rows(h, e, most, tol, R); } return R; };
    for (let i0 = 0; i0 < N; i0 += 8) {
      const i1 = Math.min(N, i0 + 8), half = rows(i0, i1, 2, 0.06, []), few = rows(i0, i1, 4, 0.14, []);
      for (const [j0, j1] of right ? [[0, 6], [6, 8], [8, 10], [10, 13]] : [[0, 6], [6, 9], [9, 11], [11, 13]]) {
        const I = [], tri = (I, a, b, c, s = 0) => { a = twin(a, s); b = twin(b, s); c = twin(c, s); right ? I.push(a, c, b) : I.push(a, b, c); }, lean = (i, j) => { const d = (j) => P[(base + (i + 1) * n + j) * 3 + 1] - P[(base + i * n + j) * 3 + 1], a = d(j), b = d(j + 1), s = Math.abs(a) > Math.abs(b) ? a : b; return Math.abs(s) > 1.8 ? s : 0; }, quads = (I, i, e, a) => { for (let j = a; j < j1; j++) { const q = base + i * n + j, r = base + e * n + j, s = e - i > 1 ? 0 : lean(i, j); tri(I, q, r, q + 1, s); tri(I, r, r + 1, q + 1, s); } }, thin = (R) => { const I = []; for (const [i, e] of R) quads(I, i, e, j0); return I; };
        for (let i = i0; i < i1; i++) { if (!j0) { for (const [a, b] of [[base + i * n, mid + i * 3], [mid + i * 3, base + (i + 1) * n]]) for (let j = 0; j < 2; j++) { const s = lean(i, j); tri(I, a + j, b + j, a + j + 1, s); tri(I, b + j, b + j + 1, a + j + 1, s); } const q = base + i * n + 2, r = q + n, h = mid + i * 3 + 2, s = lean(i, 2); tri(I, q, h, q + 1, s); tri(I, h, r + 1, q + 1, s); tri(I, h, r, r + 1, s); } quads(I, i, i + 1, j0 || 3); }
        const x = (i) => P[(base + i * n) * 3], z = (j) => P[(base + j) * 3 + 2]; out.push({ a: x(i0), b: x(i1), c: Math.min(z(j0), z(j1)), d: Math.max(z(j0), z(j1)), by: x(i0), lv: 0, I, less: [[50, thin(half)], [100, thin(few)]], at });
      }
    }
  }
  if (more.length) for (const k in at) { const [V, c] = at[k], L = new V.constructor(V.length + more.length * c); L.set(V); more.forEach(([q, s], i) => { for (let e = 0; e < c; e++) L[V.length + i * c + e] = V[q * c + e]; if (k === 'uv') L[V.length + i * c] += Math.sign(s) * 0.9 * P[q * 3 + 1]; }); at[k][0] = L; }
  return out;
}

// ---- solid things of our own: rock and tea --------------------------------------------------------------------------------------
// lt: share of the sun, weight of the second picture (tea: age of the leaves), brightness, not used
const SOLID_V = /* glsl */`
attribute vec4 lt; varying vec4 vLt; varying vec2 vUv; varying vec4 vFog;
${FOG_V}
${SHADOW_V}
void main() { vUv = uv; vLt = lt; vFog = fogOf( position - cameraPosition ); vSh = shadowCoord( position ); gl_Position = projectionMatrix * viewMatrix * vec4( position, 1.0 ); }`;
const SOLID_F = /* glsl */`
uniform sampler2D ta, tb; uniform vec2 uS; varying vec4 vLt; varying vec2 vUv; varying vec4 vFog;
${SHADOW_F}
void main() {
  vec4 t = texture2D( ta, vUv * uS.x, - 0.35 );
  #ifdef TEA
    // seen from further away the leaves melt into one: large light and dark spots keep the rows alive
    float big = texture2D( ta, vUv.yx * uS.x * 0.11 ).a; t.rgb *= ( 3.5 * big - 0.75 ) * mix( vec3( 0.86, 0.94, 0.92 ), vec3( 1.20, 1.08, 0.86 ), vLt.y );
  #elif defined( FADE )
    // paved ground: where the weight grows the stones sink one by one into the grass below
    float al = smoothstep( - 0.16, 0.16, 0.5 - vLt.y + ( t.a - 0.5 ) * 0.7 );
  #else
    vec4 b = texture2D( tb, vUv * uS.y, - 0.35 ); t = mix( t, b, smoothstep( - 0.2, 0.2, vLt.y - 0.5 + ( b.a - t.a ) * 0.5 ) );
  #endif
  float lit = heroLit(); vec3 c = t.rgb * mix( uShadowC.rgb * t.a * 2.0, vec3( 1.0 ), vLt.x * lit ) * vLt.z * contact();
  #ifdef FADE
    gl_FragColor = vec4( c * ( 1.0 - vFog.a ) + vFog.rgb, al );
  #else
    gl_FragColor = vec4( c * ( 1.0 - vFog.a ) + vFog.rgb, 1.0 );
  #endif
}`;

// Collects triangles in stretches along the trail: one mesh per stretch, drawn only while it is near. fine: up to this many metres the finer of two forms is shown (lv 1: finer, 2: coarser, 0: one form for both)
const HALF = 100;
export class Heap {
  constructor(world, material, { order = 3, part = 60, name = 'heap', reach = 240, fine = 0, fade = false, mirror = false } = {}) { Object.assign(this, { world, material, order, part, name, reach, fine, fade, mirror }); this.L = new Map(); this.tris = 0; }
  bin(x, lv = 0, z = 0) { const k = Math.floor(x / this.part), key = (k * 64 + Math.round(z / 12) + 32) * 4 + lv; let b = this.L.get(key); if (!b) this.L.set(key, b = { lv, at: k * this.part, P: [], T: [], C: [], I: [], J: [], xa: 1e9, xb: -1e9, za: 1e9, zb: -1e9 }); return b; }
  // P(i, j) → [x, y, z, u, v, sun, weight, light] for a grid of ni × nj corners. half: from HALF metres on only every second row of corners is used
  // split(i, j, k) → null or places in the picture [[u, v] × 3] for the corners of the first (k = 0: (i, j), (i + 1, j), (i, j + 1)) or second triangle (k = 1: (i + 1, j), (i + 1, j + 1), (i, j + 1)) of a cell, which then has corners of its own
  grid(ni, nj, at, x = null, lv = 0, half = false, split = null) {
    const G = []; let xm = 0, zm = 0; for (let i = 0; i < ni; i++) for (let j = 0; j < nj; j++) { const p = at(i, j); G.push(p); xm += p[0] / (ni * nj); zm += p[2] / (ni * nj); } const b = this.bin(x ?? xm, lv, zm), n = b.P.length / 3;
    const corner = (p, u, v) => { if (p.length > 8) (this.ask ||= []).push([b.C, b.C.length, p[8], p[9], p[10]]); b.P.push(p[0], p[1], p[2]); b.T.push(u, v); b.C.push(p[5], p[6], p[7], 0); }, own = new Map(); for (const p of G) { corner(p, p[3], p[4]); b.xa = Math.min(b.xa, p[0]); b.xb = Math.max(b.xb, p[0]); b.za = Math.min(b.za, p[2]); b.zb = Math.max(b.zb, p[2]); }
    if (split) for (let i = 0; i < ni - 1; i++) for (let j = 0; j < nj - 1; j++) { const k = i * nj + j; for (let e = 0; e < 2; e++) { const Q = split(i, j, e); if (!Q) continue; own.set(k * 2 + e, b.P.length / 3); for (const [q, o] of (e ? [k + nj, k + nj + 1, k + 1] : [k, k + nj, k + 1]).entries()) corner(G[o], Q[q][0], Q[q][1]); } }
    const cell = (I, k, a, c) => { const o = own.get(k * 2), p = own.get(k * 2 + 1); if (o === undefined) I.push(a, c, a + 1); else I.push(o, o + 1, o + 2); if (p === undefined) I.push(c, c + 1, a + 1); else I.push(p, p + 1, p + 2); };
    const none = (k) => this.fade && G[k][6] > 0.985; for (let i = 0; i < ni - 1; i++) for (let j = 0; j < nj - 1; j++) { const k = i * nj + j, q = n + k; if (none(k) && none(k + 1) && none(k + nj) && none(k + nj + 1)) continue; cell(b.I, k, q, q + nj); }
    for (let i = 0; i < ni - 1;) { const e = half ? Math.min(ni - 1, i + (ni - 1 - i === 3 ? 1 : 2)) : i + 1; for (let j = 0; j < nj - 1; j++) { const k = i * nj + j, q = n + k, r = n + e * nj + j; if (!half && none(k) && none(k + 1) && none(k + nj) && none(k + nj + 1)) continue; if (half) b.J.push(q, r, q + 1, r, r + 1, q + 1); else cell(b.J, k, q, r); } i = e; } return this;
  }
  // the turf on a rock has the light of the ground it grows from. lit(x, z) → [share of sun, light]
  light(lit) { for (const [C, k, x, z, t] of this.ask || []) { const [a, l] = lit(x, z); C[k] = lerp(C[k], a, t); C[k + 2] = lerp(C[k + 2], l, t); } this.ask = null; return this; }
  build() {
    const L = [...this.L.values()].filter((b) => b.I.length).map((b) => ({ a: b.xa, b: b.xb, c: b.za, d: b.zb, by: b.at, lv: b.lv, I: b.I, less: b.J.length < b.I.length ? [[HALF, b.J]] : null, at: { position: [b.P, 3], uv: [b.T, 2], lt: [b.C, 4] } })); for (const p of L) this.tris += p.I.length / 3;
    if (L.length) sight(this.world, this.name, this.material, this.order, L, { reach: this.reach, fine: this.fine, mirror: this.mirror }); this.L.clear(); return this;
  }
}
export function solid(world, a, b, sa, sb, { fade = false } = {}) {
  const tea = !b && !fade, m = new THREE.ShaderMaterial({ name: 'karadeniz_' + a, vertexShader: SOLID_V, fragmentShader: SOLID_F, ...(fade ? { transparent: true, depthWrite: false } : {}), defines: { ...(tea ? { TEA: 1 } : fade ? { FADE: 1 } : {}), ...(world.q.soft ? { SOFT: 1 } : {}) }, uniforms: { ...U, ta: { value: world.tiles.texture(a) }, tb: { value: world.tiles.texture(b || a) }, uS: { value: new THREE.Vector2(1 / sa, 1 / (sb || sa)) } }, side: THREE.DoubleSide, fog: false, toneMapped: false }); world.tiles.mats.set('karadeniz_' + a, m); return m;
}

// Broken rock: cells with a plane of their own each. → height in metres at (u, v)
const cellOf = (u, v, seed) => { const i = Math.floor(u), j = Math.floor(v); let d = 9, a = 0, b = 0, x = 0, y = 0; for (let q = -1; q <= 1; q++) for (let p = -1; p <= 1; p++) { const I = i + p, J = j + q, X = I + 0.08 + 0.84 * hash2(I + seed * 31, J), Y = J + 0.08 + 0.84 * hash2(I, J + seed * 37), e = (X - u) ** 2 + (Y - v) ** 2; if (e < d) { d = e; a = I; b = J; x = u - X; y = v - Y; } } return [hash2(a + seed * 13, b), hash2(a, b + seed * 17), hash2(a * 3 + seed, b * 5), x, y]; };
export const crag = (u, v, seed = 1) => { const f = (k, s, t, o) => { const [p, q, r, x, y] = cellOf(u / k + s * 0.37, v / k * 1.25, seed + s); return (t * ((p - 0.5) * x + (q - 0.5) * y) + (r - 0.5)) * o; }; return f(3.4, 0, 1.5, 1.7) + f(1.35, 5, 1.6, 0.62); };

// A wall of rock along a path [[x, z] …] on the ground; what is seen lies on its right hand when walking along it. y0, y1: (x, z, s) → foot and top.
// back: how far the top leans back for every metre of height, cap: metres of moss and grass that lie on the top behind the edge, sill(x, z, part): the height where they end (the ground there; part: how far across the row lies that asks, 1 the end)
export function cliff(heap, path, { y0, y1, seed = 1, rough = 0.62, back = 0.16, du = 0.85, dv = 0.8, moss = 0.42, dark = null, bright = 1, soft = 0, cap = 1.4, sill = null, lift = null, lv = 0, lip = 0.3 /* metres by which the upper edge is rounded and grass hangs over it (not where `lift` is 0) */, calm = null /* (x, y, z) → 0 … 1: worn smooth, where water runs over it */ } = {}) {
  const S = [0]; for (let i = 1; i < path.length; i++) S.push(S[i - 1] + Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])); const len = S[S.length - 1], ni = Math.max(2, Math.round(len / du) + 1), sun = heap.world.sun;
  const pos = (s) => { let k = 1; while (k < S.length - 1 && S[k] < s) k++; const f = clamp01((s - S[k - 1]) / (S[k] - S[k - 1])), a = path[k - 1], b = path[k]; return [lerp(a[0], b[0], f), lerp(a[1], b[1], f)]; }, dir = (s) => { const a = pos(Math.max(0, s - 1.6)), b = pos(Math.min(len, s + 1.6)), l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1; return [-(b[1] - a[1]) / l, (b[0] - a[0]) / l]; };
  const col = []; let hmax = 0; for (let i = 0; i < ni; i++) { const s = len * i / (ni - 1), [x, z] = pos(s), [nx, nz] = dir(s), a = y0(x, z, s), b = Math.max(a + 0.4, y1(x, z, s)); hmax = Math.max(hmax, b - a); col.push([s, x, z, nx, nz, a, b]); }
  const nf = Math.max(3, Math.round(hmax / dv) + 1), nj = nf + 3, P = [], D = [], R = []; for (const [s, x, z, nx, nz, a, b] of col) {
    const L = lift ? lift(x, z) : 1, e = L * lip * (1 + 0.8 * noise2(s / 0.9, seed, 6)); let way = a, last = null; for (let j = 0; j < nj; j++) {
      const f = Math.min(1, j / (nf - 1)), c = j < nf ? 0 : [0.22, 0.6, 1][j - nf] * cap, y = lerp(a, b, f), worn = calm ? calm(x, y, z) : 0, k = rough * crag(s, y, seed) * smoothstep(0, 0.10, f + 0.02) * (soft ? smoothstep(1, 1 - soft, f) : 1) * (1 - 0.72 * worn) + 0.22 * worn, o = k * (c ? 1 - c / cap : 1) - back * (y - a) - c - e * (c ? 1 - c / cap : smoothstep(1.5, 0, b - y) ** 2), X = x + nx * o, Z = z + nz * o;
      const q = [X, c ? (j === nj - 1 ? (sill ? sill(X, Z, 1) : b + 0.05) : lerp(b, sill ? sill(x + nx * (-back * (b - a) - cap), z + nz * (-back * (b - a) - cap), c / cap) : b, c / cap) + (0.10 + 0.13 * noise2(s / 1.3, c * 2, seed + 4)) * (lift ? lift(X, Z) : 1)) : y, Z]; if (c) way += Math.hypot(q[0] - last[0], q[1] - last[1], q[2] - last[2]); else way = y + 0.25 * k; last = q; P.push(q); D.push(k); R.push(way);
    } }
  // the picture runs along the rock as it is, not along its path: where a corner opens like a fan the columns stand further apart (there it was drawn out to streaks). The coarser form keeps the places of the finer one
  const W = [[0, 0]]; for (let i = 1; i < ni; i++) { let d = 0; for (let j = 0; j < nf; j++) { const a = P[i * nj + j], b = P[i * nj - nj + j]; d += Math.hypot(a[0] - b[0], a[2] - b[2]) / nf; } W.push([col[i][0], W[i - 1][1] + d]); } if (lv !== 2 || !heap.arc) { heap.arc = W; const E = [[0, 0]]; for (let i = 1; i < ni; i++) { const a = P[i * nj + nf - 1], b = P[i * nj - nj + nf - 1]; E.push([col[i][0], E[i - 1][1] + Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])]); } heap.rim = E; } const arc = (s, Q = heap.arc) => { let k = 1; while (k < Q.length - 1 && Q[k][0] < s) k++; return lerp(Q[k - 1][1], Q[k][1], clamp01((s - Q[k - 1][0]) / (Q[k][0] - Q[k - 1][0]))); };
  const at = (i, j) => P[clamp(i, 0, ni - 1) * nj + clamp(j, 0, nj - 1)], A = V3(), B = V3(), N = V3();
  // Where a piece of the rock juts out, its flank looks along the wall and its ledge upwards. There the picture lay drawn out to stripes: such a face takes it from its own direction, the seam lies in the edge of the rock
  const split = (i, j, k) => {
    // (the turf on top runs along the edge as it falls, not as it would on the map: where the edge goes down steeply the grass hung in stripes)
    if (j >= nf - 1) { const a = P[i * nj + nf - 1], b = P[(i + 1) * nj + nf - 1]; if (Math.abs(a[1] - b[1]) < 0.6 * Math.hypot(a[0] - b[0], a[2] - b[2])) return null; return (k ? [[i + 1, j], [i + 1, j + 1], [i, j + 1]] : [[i, j], [i + 1, j], [i, j + 1]]).map(([e, f]) => [arc(col[e][0], heap.rim), 0.5 * R[e * nj + f] + 0.5 * (R[e * nj + f] - R[e * nj + nf - 1])]); }
    const L = k ? [[i + 1, j], [i + 1, j + 1], [i, j + 1]] : [[i, j], [i + 1, j], [i, j + 1]], [a, b, c] = L.map(([p, q]) => at(p, q)), p = col[i], q = col[i + 1]; let tx = q[1] - p[1], tz = q[2] - p[2]; const l = Math.hypot(tx, tz) || 1; tx /= l; tz /= l; A.set(b[0] - a[0], b[1] - a[1], b[2] - a[2]); B.set(c[0] - a[0], c[1] - a[1], c[2] - a[2]); N.crossVectors(A, B).normalize();
    const t = N.x * tx + N.z * tz, n = Math.abs(-N.x * tz + N.z * tx) * 1.2, y = Math.abs(N.y); if (n >= Math.abs(t) && n >= y) return null; const out = (v, w) => (v[0] - w[1]) * -tz + (v[2] - w[2]) * tx;
    if (Math.abs(t) > y) { const u = arc((p[0] + q[0]) / 2) + (t > 0 ? 0.9 : 0); return L.map(([e, f]) => { const v = at(e, f), w = col[e]; return [u + out(v, w) + 0.3 * Math.min(v[1], w[6]), v[1]]; }); }
    const h = (a[1] + b[1] + c[1]) / 3; return L.map(([e, f]) => [arc(col[e][0]) + 0.3 * h, h + 0.4 - out(at(e, f), col[e])]);
  };
  heap.grid(ni, nj, (i, j) => {
    const p = at(i, j), a = at(i - 1, j), b = at(i + 1, j), c = at(i, j - 1), d = at(i, j + 1), [s, , , nx, nz, y0_] = col[i]; A.set(b[0] - a[0], b[1] - a[1], b[2] - a[2]); B.set(d[0] - c[0], d[1] - c[1], d[2] - c[2]); N.crossVectors(B, A).normalize(); if (N.x * nx + N.z * nz < 0 && Math.abs(N.y) < 0.95) N.negate(); if (N.y < 0 && j >= nf - 1) N.negate();
    const l = N.dot(sun), o = D[i * nj + j], m = (D[Math.max(0, i - 1) * nj + j] + D[Math.min(ni - 1, i + 1) * nj + j] + D[i * nj + Math.max(0, j - 1)] + D[i * nj + Math.min(nj - 1, j + 1)]) / 4, h = p[1] - y0_, top = j >= nf, ao = top ? 1 : clamp(0.92 + 0.8 * (o - m), 0.45, 1.25) * lerp(0.55, 1, smoothstep(0, 2.6, h)), g = top ? 1 : smoothstep(0.30, 0.72, N.y + moss - 0.35 + 0.30 * noise2(s / 1.9, p[1] / 1.5, seed + 9)) * smoothstep(0, 1.5, h) * 0.9 + 0.05, wet = dark ? dark(p[0], p[1], p[2], s) : 0, L = lift ? lift(col[i][1], col[i][2]) : 1, turf = top ? 1 : Math.max(g, lip * 3 * L * smoothstep(0.95, 0.05, col[i][6] - p[1] + 0.5 * noise2(s / 0.7, 2.2, seed + 6))), q = P[i * nj + nj - 1];
    const v = [p[0], p[1], p[2], arc(s) + 0.3 * Math.min(p[1], col[i][6]), R[i * nj + j], smoothstep(-0.10, 0.45, l), clamp01(turf), (0.62 + 0.62 * clamp01(l)) * ao * lerp(bright, 0.92, smoothstep(0.35, 0.75, turf)) * (1 - 0.45 * wet)]; if (top || (L && j === nf - 1)) v.push(q[0] - 0.5 * nx, q[2] - 0.5 * nz, top ? 0.9 : 0.6); return v;
  }, pos(len / 2)[0], lv, false, split); return heap;
}

// A shape for the distance without the smallest pieces of a model (glasses and saucers on a table): what is less than `min` metres long, wide and high.
// wide: how many metres the whole model is long in x (its points may be kept in other units)
export function bare(g, min, wide) {
  const X = g.attributes.position.array, I = g.index.array, same = new Map(), up = new Uint32Array(X.length / 3), f = (a) => { while (up[a] !== a) a = up[a] = up[up[a]]; return a; }, box = new Map(); for (let i = 0; i < up.length; i++) { const k = `${Math.round(X[i * 3] * 1e4)},${Math.round(X[i * 3 + 1] * 1e4)},${Math.round(X[i * 3 + 2] * 1e4)}`, v = same.get(k); up[i] = v ?? i; if (v === undefined) same.set(k, i); }
  for (let i = 0; i < I.length; i += 3) { const a = f(I[i]); up[f(I[i + 1])] = a; up[f(I[i + 2])] = a; } for (const v of I) { const k = f(v); let b = box.get(k); if (!b) box.set(k, b = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9]); for (let q = 0; q < 3; q++) { b[q] = Math.min(b[q], X[v * 3 + q]); b[q + 3] = Math.max(b[q + 3], X[v * 3 + q]); } }
  let lo = 1e9, hi = -1e9; for (const b of box.values()) { lo = Math.min(lo, b[0]); hi = Math.max(hi, b[3]); } min *= (hi - lo) / wide;
  const J = []; for (let i = 0; i < I.length; i += 3) { const b = box.get(f(I[i])); if (Math.max(b[3] - b[0], b[4] - b[1], b[5] - b[2]) >= min) J.push(I[i], I[i + 1], I[i + 2]); } const o = new THREE.BufferGeometry(); for (const k in g.attributes) o.setAttribute(k, g.attributes[k]); o.setIndex(new THREE.BufferAttribute(I.constructor.from(J), 1)); return o;
}

// One stone as a block: its middle (x, y, z), half its length along (dx, dz), half its height and half its thickness; tip, roll: how crooked it lies. Every face shows one whole stone of the picture 'stonewall'
// (its courses are level, light comes from above). LONG: flat stones, for what is seen of a stone from the side, WIDE: large ones, for the top and the ends: [left, right, top, bottom] as shares of the picture
const SW = 2.5, LONG = [[0.213, 0.352, 0.222, 0.283], [0.366, 0.506, 0.222, 0.283], [0.050, 0.157, 0.297, 0.350], [0.253, 0.352, 0.300, 0.350], [0.508, 0.598, 0.516, 0.563], [0.757, 0.884, 0.512, 0.563], [0.905, 0.995, 0.516, 0.563], [0.640, 0.744, 0.415, 0.455], [0.135, 0.292, 0.627, 0.674], [0.852, 0.967, 0.222, 0.285], [0.365, 0.492, 0.086, 0.130], [0.012, 0.104, 0.930, 0.990], [0.285, 0.385, 0.935, 0.995], [0.782, 0.935, 0.036, 0.073]],
  WIDE = [[0.712, 0.866, 0.140, 0.205], [0.318, 0.462, 0.578, 0.672], [0.540, 0.698, 0.576, 0.672], [0.102, 0.222, 0.416, 0.500], [0.598, 0.728, 0.690, 0.755], [0.465, 0.600, 0.006, 0.072], [0.740, 0.845, 0.856, 0.925], [0.845, 0.945, 0.576, 0.660], [0.286, 0.362, 0.418, 0.500], [0.462, 0.540, 0.420, 0.500]];
function stone(heap, lv, q, x, y, z, dx, dz, a, h, c, { tip = 0, roll = 0, moss = 0.3, tone = 1 } = {}) {
  const sun = heap.world.sun, A = V3(dx, tip, dz).normalize(), C_ = V3(-dz, roll, dx).normalize(), U_ = V3().crossVectors(C_, A).normalize(), N = V3(), in_ = 0.90 + 0.06 * q(), P = (i, j, k) => { const s = j > 0 ? in_ : 1, sa = i * (a - (1 - s) * 0.35), sc = k * (c - (1 - s) * 0.45); return [x + A.x * sa + U_.x * j * h + C_.x * sc, y + A.y * sa + U_.y * j * h + C_.y * sc, z + A.z * sa + U_.z * j * h + C_.z * sc]; }; if (U_.y < 0) U_.negate();
  const face = (L, n, at, up) => { const r = L[Math.floor(q() * L.length)], turn = q() < 0.5, d = N.copy(n).dot(sun), lit = (0.92 + 0.46 * clamp01(d)) * tone; heap.grid(2, 2, (i, j) => { const p = at(i * 2 - 1, j * 2 - 1); return [p[0], p[1], p[2], lerp(r[0], r[1], turn ? 1 - i : i) * SW, (1 - lerp(r[3], r[2], j)) * SW, smoothstep(-0.05, 0.5, d), clamp01(up ? moss : moss * 0.55 * j), lit * (up || j ? 1.04 : 0.70)]; }, x, lv); };
  face(LONG, C_, (i, j) => P(i, j, 1)); face(LONG, V3().copy(C_).negate(), (i, j) => P(i, j, -1)); face(WIDE, A, (i, j) => P(1, j, i)); face(WIDE, V3().copy(A).negate(), (i, j) => P(-1, j, i)); face(WIDE, U_, (i, j) => P(i, 1, j), true);
}
// A wall of dry stones along points [[x, z] …], its foot in the ground. h: how high above the ground (or level(x, z): the height of its top), w: how thick, moss: how much grows on its top.
// Its courses lie level: down a slope its top goes down in steps, one course each. On top single flat stones, every one a little different, at both ends large corner stones laid across each other.
// (Close by; from `fine` of the heap on steps without the single stones.)
const COURSES = [0, 0.075, 0.160, 0.240, 0.320, 0.435, 0.490, 0.595, 0.645, 0.715, 0.790, 0.865, 0.920];      // the joints between the courses of the picture, from below
export function wall(heap, path, { ground, h = 0.7, level = null, w = 0.44, seed = 1, moss = 0.6 } = {}) {
  const S = [0]; for (let i = 1; i < path.length; i++) S.push(S[i - 1] + Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])); const len = S[S.length - 1], sun = heap.world.sun, q = rng(Math.round(seed * 97) + 5), CAP = 0.115; if (len < 1.2) return heap;
  const pos = (s) => { let k = 1; while (k < S.length - 1 && S[k] < s) k++; const f = clamp01((s - S[k - 1]) / (S[k] - S[k - 1])); return [lerp(path[k - 1][0], path[k][0], f), lerp(path[k - 1][1], path[k][1], f)]; }, dir = (s) => { const a = pos(Math.max(0, s - 0.5)), b = pos(Math.min(len, s + 0.5)), l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1; return [(b[0] - a[0]) / l, (b[1] - a[1]) / l]; };
  const want = (s) => { const [x, z] = pos(clamp(s, 0, len)); return (level ? level(x, z) : ground(x, z) + h) - CAP; }, joint = (y) => { const k = Math.floor(y / SW), f = y / SW - k; let b = 1; for (const c of COURSES) if (Math.abs(c - f) < Math.abs(b - f)) b = c; return (k + b) * SW; };
  // the steps: [from, to, height of the top]
  const B = []; let a = 0, y = joint(want(0.4)); for (let s = 0.3; s < len; s += 0.15) { const t = joint(want(s + 0.35)); if (t !== y && Math.abs(want(s) - y) > 0.08 && s - a > 0.75 && len - s > 0.75) { B.push([a, s, y]); a = s; y = t; } } B.push([a, len, y]);
  const foot = (s, sd) => { const [x, z] = pos(s), [dx, dz] = dir(s); return ground(x - dz * sd * w / 2, z + dx * sd * w / 2); }, side = (s, sd, yy, g) => { const [x, z] = pos(s), [dx, dz] = dir(s), o = sd * w / 2 * (1.12 - 0.16 * clamp01((yy - g) / 0.9)) + 0.022 * noise2(s / 0.9, yy / 0.5 + seed, 31); return [x - dz * o, z + dx * o]; };
  const put = (P, lv) => heap.grid(P.length, P[0].length, (i, j) => P[i][j], P[0][0][0], lv), N = V3(), u0 = 0.37 * seed, lit = (nx, ny, nz) => { const d = N.set(nx, ny, nz).normalize().dot(sun); return [smoothstep(-0.05, 0.5, d), 0.92 + 0.46 * clamp01(d)]; };
  for (const lv of [1, 2]) for (const [k, [s0, s1, y0]] of B.entries()) {
    const top = lv === 1 ? y0 : y0 + CAP * 0.85, n = Math.max(1, Math.round((s1 - s0) / (lv === 1 ? 1.1 : 2.2))), R = Array.from({ length: n + 1 }, (_, i) => lerp(s0, s1, i / n));
    for (const sd of [-1, 1]) put(R.map((s) => { const [dx, dz] = dir(s), [e, l] = lit(-dz * sd, 0.10, dx * sd), g = Math.min(foot(s, sd), top - 0.05), L = lv === 1 ? [g - 0.25, Math.min(g + 0.16, top - 0.02), top] : [g - 0.25, top], u = s + u0 + (sd > 0 ? 0 : 1.27), nn = noise2(s / 1.4, seed * 2.1 + sd, 35); return L.map((yy, j) => { const [x, z] = side(s, sd, yy, g), last = j === L.length - 1; return [x, yy, z, u, yy, e, clamp01((last ? 0.10 + 0.34 * moss : 0.30) + 0.34 * nn), l * (j ? 1 : 0.5) * (1 + 0.07 * nn)]; }); }), lv);
    put(R.map((s) => { const [e, l] = lit(0, 1, 0), g = foot(s, 1); return [-1, 1].map((sd) => { const [x, z] = side(s, sd, top, g); return [x, top, z, s + u0, 0.9 + sd * w / 2, e, clamp01(0.22 + 0.42 * moss + 0.3 * noise2(s / 1.1, seed + sd, 36)), l * (lv === 1 ? 0.55 : 1)]; }); }), lv);
    // the face of the step to the lower neighbour, and for afar the closed end
    for (const [s, o, y1] of [[s0, -1, k ? B[k - 1][2] : -1e9], [s1, 1, k < B.length - 1 ? B[k + 1][2] : -1e9]]) { if (y1 >= y0) continue; const g = Math.min(foot(s, -1), foot(s, 1)), lo = y1 > -1e8 ? y1 : g - 0.25, [dx, dz] = dir(s), [e, l] = lit(dx * o, 0.05, dz * o); put([-1, 1].map((sd) => [lo, top].map((yy, j) => { const [x, z] = side(s, sd, yy, foot(s, sd)); return [x, yy, z, 0.6 + sd * w / 2, yy, e, 0.2 + 0.2 * j * moss, l * (j ? 1 : 0.62)]; })), lv); }
  }
  // flat stones on top, none like the other; here and there one is missing
  const E = Math.min(0.5, len * 0.2); for (const [k, [s0, s1, y0]] of B.entries()) { const a0 = k ? s0 : E, b0 = k < B.length - 1 ? s1 : len - E, n = Math.max(1, Math.round((b0 - a0) / 0.47)), L = Array.from({ length: n }, () => 0.7 + 0.6 * q()), sum = L.reduce((p, v) => p + v, 0); let s = a0; for (let i = 0; i < n; i++) { const l = L[i] / sum * (b0 - a0), m = s + l / 2, [x, z] = pos(m), [dx, dz] = dir(m), t = 0.045 + 0.035 * q(), yaw = (q() - 0.5) * 0.22; s += l; if (n > 2 && i && i < n - 1 && q() < 0.05) continue; stone(heap, 1, q, x - dz * (q() - 0.5) * 0.05, y0 + t - 0.012, z + dx * (q() - 0.5) * 0.05, dx - dz * yaw, dz + dx * yaw, l / 2 - 0.006 - 0.010 * q(), t, w / 2 * (0.98 + 0.18 * q()) + 0.02, { tip: (q() - 0.5) * 0.12, roll: (q() - 0.5) * 0.14, moss: clamp01(0.05 + 0.75 * moss * q()), tone: 0.88 + 0.26 * q() }); } }
  // the ends: large stones, long and short by turns
  for (const [s, o, y0] of [[0, 1, B[0][2]], [len, -1, B[B.length - 1][2]]]) { const lo = Math.min(foot(s, -1), foot(s, 1)) - 0.12, hi = y0 + CAP * 1.05, n = Math.max(2, Math.round((hi - lo) / 0.25)), [dx, dz] = dir(s), t = (hi - lo) / n / 2; for (let i = 0; i < n; i++) { const a_ = (i % 2 ? 0.19 : 0.29) * (0.94 + 0.12 * q()), m = s + o * (a_ - 0.05 - 0.02 * q()), [x, z] = pos(clamp(m, 0, len)), last = i === n - 1; stone(heap, 1, q, x, lo + t * (2 * i + 1), z, dx, dz, a_, t - 0.004, w / 2 * (i % 2 ? 1.16 : 1.10) + 0.02, { tip: (q() - 0.5) * 0.03, roll: (q() - 0.5) * 0.03, moss: last ? 0.45 * moss : 0.16, tone: 0.92 + 0.2 * q() }); } }
  return heap;
}

// A hedge of tea along points [[x, y, z] …] (its middle, on the ground): bushes grown into one long cushion, uneven on top, trimmed at the sides, round at both ends. ground(x, z) for the feet.
// The picture lies on it by the length of its surface: measured across from above it was drawn out like combed hair on every side that goes down a slope
export function hedge(heap, pts, { w = 1.3, h = 0.72, seed = 1, k = 7, ground = null, age = 0.5, lv = 0, x: where = null /* its place along the trail: the same for the finer and the coarser form */, cap = 2 /* rows of corners that round an end */ } = {}) {
  const m = pts.length; if (m < 2) return; const sun = heap.world.sun, S = [0]; for (let i = 1; i < m; i++) S.push(S[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2])); const L = S[m - 1], e = Math.min(0.85 * w, 0.4 * L), ends = cap > 1 ? [0, 0.14, 0.55] : [0, 0.35];
  const on = (s) => { let i = 1; while (i < m - 1 && S[i] < s) i++; const t = clamp01((s - S[i - 1]) / (S[i] - S[i - 1] || 1)); return [0, 1, 2].map((c) => lerp(pts[i - 1][c], pts[i][c], t)); }, Q = [...ends.map((q) => q * e), ...S.filter((s) => s > 1.3 * e && s < L - 1.3 * e), ...ends.map((q) => L - q * e).reverse()], G = []; let u = 2.4 * ((seed * 0.618) % 1), up = 0;
  for (const [i, s] of Q.entries()) {
    const p = on(s), a = on(s - 0.9), b = on(s + 0.9), dx = b[0] - a[0], dz = b[2] - a[2], l = Math.hypot(dx, dz) || 1, nx = -dz / l, nz = dx / l, E = Math.sqrt(clamp01(1 - (1 - clamp01(Math.min(s, L - s) / e)) ** 2)), out = (1 - E) * (s < L / 2 ? -1 : 1), X = p[0] + 0.83 * p[2] + 31 * seed, high = E ** 0.8, C = [];
    if (i) u += Math.hypot(s - Q[i - 1], h * (high - up)); up = high; const big = noise2(X / 4.6, seed * 1.7, 6), gap = smoothstep(0.50, 0.80, noise2(X / 0.95, seed * 2.3, 9));
    for (let j = 0; j < k; j++) {
      const f = j / (k - 1) * 2 - 1, th = f * 1.62, c = Math.max(0.05, Math.cos(th)), sn = Math.sin(th), lump = noise2(X / 1.15, f * 1.2 + seed * 3.1, 5), foot = Math.abs(f) > 0.99, off = w * 0.5 * Math.sign(sn) * Math.abs(sn) ** 0.80 * (0.97 + 0.10 * big + 0.08 * lump - 0.08 * gap) * E, x = p[0] + nx * off, z = p[2] + nz * off, g = ground && Math.abs(f) > 0.3 ? ground(x, z) : p[1];
      const y = foot ? Math.min(g, p[1]) - 0.15 : lerp(p[1], g, 0.55) + h * c ** 0.60 * (0.93 + 0.15 * lump + 0.11 * big - 0.17 * gap) * high, N = V3(nx * sn * E + dx / l * out, c * 1.25, nz * sn * E + dz / l * out).normalize(), q = N.dot(sun), crown = smoothstep(0.10, 0.80, c), open = clamp01(E * 1.5);
      C.push([x, y, z, u, 0, smoothstep(-0.05, 0.45, q) * smoothstep(-0.05, 0.45, c) * open, clamp01(age + 0.35 * big + 0.22 * lump + 0.30 * (crown - 0.6)), foot ? 0.16 : lerp(0.20, (0.36 + 0.72 * crown) * (0.97 + 0.12 * lump - 0.24 * gap), open)]);
    }
    const V = [0]; for (let j = 1; j < k; j++) V.push(V[j - 1] + Math.hypot(C[j][0] - C[j - 1][0], C[j][1] - C[j - 1][1], C[j][2] - C[j - 1][2])); const mid = (V[(k - 1) >> 1] + V[k >> 1]) / 2 - 2.4 * ((seed * 0.377) % 1); for (let j = 0; j < k; j++) C[j][4] = V[j] - mid; G.push(C);
  }
  heap.grid(G.length, k, (i, j) => G[i][j], where, lv, lv !== 1);
}

// ---- water -------------------------------------------------------------------------------------------------------------------------
const WATER_V = /* glsl */`
attribute vec4 st; varying vec4 vSt; varying vec2 vUv; varying vec4 vFog; varying highp vec3 vP;
${FOG_V}
void main() { vUv = uv; vSt = st; vP = position; vFog = fogOf( position - cameraPosition ); gl_Position = projectionMatrix * viewMatrix * vec4( position, 1.0 ); }`;
// uv.x: metres across, uv.y: how long the water has been on its way, in seconds: where it runs fast the pattern stretches by itself.
// st: place across -1 … 1, foam, light, clear edges (1: the water ends in a soft wet line, up to 2: and it is shallow, one sees the stones; from 2 on it is gone: a bank of wet pebbles and earth, up to 3). The bed of round stones is part of the picture: nothing has to be mixed with what lies below
const STREAM_F = /* glsl */`
uniform sampler2D map, bed; uniform float uTime; uniform vec3 uDeep, uSkyLow, uSkyHigh; varying vec4 vSt; varying vec2 vUv; varying vec4 vFog; varying highp vec3 vP;
void main() {
  highp float t = vUv.y - uTime; float n = texture2D( map, vUv.xy * vec2( 0.11, 0.05 ) ).r - 0.5; vec4 a = texture2D( map, vec2( vUv.x * 0.10 + n * 0.10, t * 0.125 ) ), b = texture2D( map, vec2( vUv.x * 0.24 - n * 0.16 + 0.37, t * 0.25 ) );
  float rip = a.r * 0.55 + b.r * 0.45 - 0.5, s = a.g * 0.55 + b.g * 0.45, side = abs( vSt.x ), flat_ = clamp( vSt.w - 1.0, 0.0, 1.0 ), deep = ( 1.0 - smoothstep( 0.25, 0.95, side + rip * 0.4 ) ) * ( 1.0 - 0.92 * flat_ );
  vec4 q = texture2D( bed, vP.xz * 0.38 + vec2( rip, - rip ) * 0.05 * ( 1.0 - smoothstep( 1.80, 1.98, vSt.w ) ) ); float h = ( q.a - 0.5 ) * 4.0, lev = vSt.w + 0.42 * h * smoothstep( 1.35, 1.85, vSt.w ), dry = smoothstep( 1.91, 2.08, lev );
  vec3 c = q.rgb * mix( mix( vec3( 0.80, 0.84, 0.74 ), vec3( 1.12, 1.01, 0.79 ) * ( 1.0 - 0.26 * smoothstep( 1.55, 2.0, vSt.w ) ), flat_ ), uDeep * 1.9, deep * 0.9 );
  // light that the ripples gather on the bottom: a bright, moving net
  c *= 1.0 + flat_ * 0.20 * smoothstep( 0.35, 0.95, texture2D( map, vP.xz * vec2( 0.13, 0.17 ) + vec2( rip, a.a - 0.5 ) * 0.16 + vec2( - uTime * 0.021, uTime * 0.034 ) ).b );
  highp vec3 v = normalize( vP - cameraPosition ); float up = clamp( - v.y + ( s - 0.5 ) * ( 0.30 + 0.35 * flat_ ) + rip * ( 0.25 + 0.55 * flat_ ), 0.0, 1.0 ), f = 1.0 - up, ff = f * f; f = mix( 0.05 + 0.80 * ff * f, 0.03 + 0.90 * ff * ff * f, flat_ );      // (clear, shallow water mirrors only what it really mirrors: one looks to the ground)
 
  c = mix( c, mix( uSkyLow, uSkyHigh, clamp( up * 1.6, 0.0, 1.0 ) ), clamp( f, 0.0, 0.74 ) );
  // white where it breaks: long threads along the current, closed only where it falls
  float foam = vSt.y * ( 1.0 - 0.40 * flat_ ) + 0.10 * smoothstep( 0.6, 1.0, side ), w = smoothstep( 0.92 - 0.66 * foam, 1.22 - 0.60 * foam, s * 0.80 + 0.26 * b.a + 0.30 * rip ); w = max( w, 0.40 * smoothstep( 0.10, 0.02, abs( mix( vSt.w, lev, 0.3 ) - 1.88 ) ) * smoothstep( 0.42, 0.62, s + 0.5 * rip ) ); c = mix( c, vec3( 0.93, 0.96, 0.955 ) * ( 0.82 + 0.20 * b.a ), w * 0.95 );
  float g = smoothstep( 0.60, 0.95, s + rip ) * ( 1.0 - w ); c += g * 0.16 * f;
  // the bank: pebbles and earth between them, dark where the water has just been. (The backs of the stones that stand out of it are lit, the film between them is not: the other way round it was a yellow sponge with black holes)
  vec3 bank = mix( vec3( 0.235, 0.175, 0.120 ), q.rgb * vec3( 1.03, 0.96, 0.85 ), smoothstep( -0.42, 0.02, h ) ) * mix( 0.56 + 0.38 * smoothstep( -0.20, 0.22, h ), 0.96, smoothstep( 1.95, 2.55, vSt.w + 0.3 * n ) ); c = mix( c, bank, dry ) * vSt.z;
  float e = mix( 1.0, smoothstep( 1.0, 0.80, side + ( b.r - 0.5 ) * 0.34 ), min( vSt.w, 1.0 ) ) * ( 1.0 - smoothstep( 2.42, 2.66, vSt.w - 0.55 * h + 0.9 * n ) );
  gl_FragColor = vec4( c * ( 1.0 - vFog.a ) + vFog.rgb, e );
}`;
// Falling water. st: place across -1 … 1, how closed the sheet is, light, how much it has turned into spray (0 at the lip … 1 at the foot)
const FALL_F = /* glsl */`
uniform sampler2D map; uniform float uTime; varying vec4 vSt; varying vec2 vUv; varying vec4 vFog; varying highp vec3 vP;
void main() {
  highp float t = vUv.y - uTime; float n = texture2D( map, vec2( vUv.x * 0.05, t * 0.0625 ) ).r - 0.5; vec4 a = texture2D( map, vec2( vUv.x * 0.080 + n * 0.07, t * 0.8125 ) ), b = texture2D( map, vec2( vUv.x * 0.21 + 0.37 - n * 0.12, t * 1.5625 ) );      // (water falls in clumps: a pattern that is drawn out over the whole height looks like a barcode)
  float rag = texture2D( map, vec2( vUv.x * 0.05 + 0.6, vP.y * 0.045 ) ).r - 0.5, x = abs( vSt.x ) + rag * 0.55, s = a.g * 0.54 + b.g * 0.46, e = 1.0 - smoothstep( 0.35, 1.0, x ), body = s + 0.55 * vSt.y - 0.62 + 0.55 * e, al = smoothstep( 0.20, 0.78, body ) * smoothstep( 1.0, 0.60, abs( vSt.x ) + rag * 0.30 );
  // thin threads seep out of the rock instead of starting with a straight cut, and at its foot every fall breaks up into spray, each thread at another height
  al *= mix( smoothstep( 0.02, 0.45, vUv.y + rag * 0.40 + 0.25 * ( s - 0.5 ) ), 1.0, smoothstep( 0.46, 0.58, vSt.y ) ) * ( 1.0 - 0.92 * smoothstep( 0.72, 1.0, vSt.w + rag * 0.35 + 0.45 * ( s - 0.5 ) ) );
  float white = smoothstep( 0.22, 0.80, s + 0.24 * vSt.w + 0.18 * e + 0.10 * ( b.a - 0.5 ) ); vec3 c = mix( vec3( 0.54, 0.66, 0.68 ), vec3( 0.965, 0.985, 0.98 ), white ) * vSt.z;
  gl_FragColor = vec4( c * ( 1.0 - vFog.a ) + vFog.rgb, al * mix( 0.95, 0.70, vSt.w ) );
}`;
const ribbon = (R) => { const P = [], T = [], C = [], I = []; for (const { ni, nj, at } of R) { const n = P.length / 3; for (let i = 0; i < ni; i++) for (let j = 0; j < nj; j++) { const p = at(i, j); P.push(p[0], p[1], p[2]); T.push(p[3], p[4]); C.push(p[5], p[6], p[7], p[8]); } for (let i = 0; i < ni - 1; i++) for (let j = 0; j < nj - 1; j++) { const q = n + i * nj + j; I.push(q, q + 1, q + nj, q + nj, q + 1, q + nj + 1); } } let a = 1e9, b = -1e9; for (let i = 0; i < P.length; i += 3) { a = Math.min(a, P[i]); b = Math.max(b, P[i]); } return { a, b, I, at: { position: [P, 3], uv: [T, 2], st: [C, 4] } }; };
export class Water {
  constructor(world, { deep = '#3f6158', low = '#aebfb8' /* flat over the water one sees the wooded slopes in it, not the white sky */, high = '#86a9b4' } = {}) {
    this.world = world; this.tris = 0; const c = (h) => { const n = parseInt(h.slice(1), 16); return { value: V3((n >> 16) / 255, (n >> 8 & 255) / 255, (n & 255) / 255) }; }, map = { value: noise() }, o = { vertexShader: WATER_V, side: THREE.DoubleSide, transparent: true, depthWrite: false, fog: false, toneMapped: false };
    this.stream = new THREE.ShaderMaterial({ ...o, name: 'stream', fragmentShader: STREAM_F, uniforms: { ...U, map, bed: { value: world.tiles.texture('bed') }, uDeep: c(deep), uSkyLow: c(low), uSkyHigh: c(high) } }); this.fall = new THREE.ShaderMaterial({ ...o, name: 'fall', fragmentShader: FALL_F, uniforms: { ...U, map } }); this.items = [];
  }
  _add(R, material, order) { const p = ribbon(R); this.items.push([material, order, p]); this.tris += p.I.length / 3; }
  // (streams in one mesh and falls in one. Where two veils hang one before the other, that with the higher order comes later in the common list)
  build() {
    for (const m of [this.stream, this.fall]) {
      const I = this.items.filter((q) => q[0] === m); if (!I.length) continue; const L = []; for (const [, o, p] of I.sort((p, q) => p[2].a - q[2].a)) { const l = L[L.length - 1]; if (m === this.fall && l && p.a < l.b) { l.b = Math.max(l.b, p.b); l.P.push([o, p]); } else L.push({ a: p.a, b: p.b, P: [[o, p]] }); }
      along(this.world, m.name, m, m === this.fall ? 62 : 60, L.map(({ a, b, P }) => { const at = {}, J = []; let v = 0; P.sort((p, q) => p[0] - q[0]); for (const k in P[0][1].at) at[k] = [P.flatMap(([, p]) => Array.from(p.at[k][0])), P[0][1].at[k][1]]; for (const [, p] of P) { for (const i of p.I) J.push(i + v); v += p.at[Object.keys(p.at)[0]][0].length / p.at[Object.keys(p.at)[0]][1]; } return { a, b, I: J, at }; }), { back: 4, behind: 60, reach: 210 });
    } this.items = []; return this;
  }
  // A stream along points { x, y, z, w (width), v (metres per second), foam, light }. level: 0 = all corners across as high as the middle
  run(pts, { nj = 5, edge = 1, order = 61, u0 = 0, over = null, look = null /* (x, z, place across) → what is added to foam and to shallowness, factor for the light */, ground = null /* (x, z) → height of what lies below: where that is higher the water ends and its bank begins, as far as `dry` metres above the water */, dry = 0.11, deep = 0.22 } = {}) {
    let t = 0; const n = pts.length, L = pts.map((p, i) => { const a = pts[Math.max(0, i - 1)], b = pts[Math.min(n - 1, i + 1)], dx = b.x - a.x, dz = b.z - a.z, l = Math.hypot(dx, dz) || 1; if (i) t += Math.hypot(p.x - a.x, p.y - a.y, p.z - a.z) / (0.5 * (p.v + a.v)); return { ...p, t, nx: -dz / l, nz: dx / l }; });
    return this._add([{ ni: n, nj, at: (i, j) => { const p = L[i], f = j / (nj - 1) * 2 - 1, o = f * p.w / 2, X = p.x + p.nx * o, Z = p.z + p.nz * o, y = ground ? p.y : p.y - 0.05 * f * f; const q = look ? look(X, Z, f) : [0, 1, 0]; let k = edge + Math.max(0, (p.flat ?? 0) + q[2]), Y = over ? Math.max(y, over(X, Z)) : y; if (ground) { const g = ground(X, Z), d = y - g + q[2]; k = d > 0 ? 2 - smoothstep(0, deep, d) : 2 + Math.min(1.4, -d / dry); Y = Math.max(y, g + 0.025); }
      return [X, Y, Z, u0 + o, p.t, p.end ? (f < 0 ? -1.2 : 1.2) : f, (p.foam ?? 0.3) + q[0], (p.light ?? 1) * q[1], k]; } }], this.stream, order);
  }
  // A sheet that falls from the line a → b ([x, y, z] of its ends) for h metres, thrown forward by `out` along the direction n = [x, z]
  drop(a, b, h, { n = [-1, 0], out = 1.6, v0 = 2.0, g = 9.8, close = 0.8, light = 1, wide = 1.12, ni = 14, nj = 9, order = 63, steps = null } = {}) {
    const len = Math.hypot(b[0] - a[0], b[2] - a[2]), T = Math.sqrt(2 * h / g + (v0 / g) ** 2) - v0 / g; return this._add([{ ni, nj, at: (i, j) => {
      const q = i / (ni - 1), y = h * q ** 1.15, t = (Math.sqrt(v0 * v0 + 2 * g * y) - v0) / g, f = j / (nj - 1) * 2 - 1, k = (f + 1) / 2, o = out * Math.sqrt(t / T) + (steps ? steps(y, f) : 0), s = 1 + (wide - 1) * q, m = 0.5 + (k - 0.5) * s; return [lerp(a[0], b[0], m) + n[0] * o, lerp(a[1], b[1], k) - y, lerp(a[2], b[2], m) + n[1] * o, f * len / 2 * s, t, f, close, light, smoothstep(0.35, 1, q)]; } }], this.fall, order);
  }
  // A veil: water that leaves its lip at p = [x, y, z] towards n = [x, z] and falls h metres, w0 wide at the top, w1 at the foot, in one hollow, slightly bent body. nose: [height share, metres it is thrown out there]: a ledge it hits
  veil(p, { n = [-1, 0], h, w0 = 2, w1 = 4, v0 = 1.8, out = 1, seed = 1, close = 0.85, light = 1, bow = 0.10, nose = null, lean = 0, fine = 1, ni = 22, nj = 9, order = 62, g = 9.8 } = {}) {
    const l = Math.hypot(...n), nx = n[0] / l, nz = n[1] / l, ax = -nz, az = nx; return this._add([{ ni, nj, at: (i, j) => {
      const q = i / (ni - 1), y = h * q ** 1.12, t = (Math.sqrt(v0 * v0 + 2 * g * y) - v0) / g, f = j / (nj - 1) * 2 - 1, wide = lerp(w0, w1, smoothstep(0, 1, q) * 0.55 + q * 0.45) * (1 + 0.10 * Math.sin(q * 9 + seed * 2.1)), s = f * wide / 2 + lean * q + 0.10 * wide * noise2(q * 3.1, f * 1.4 + seed * 5, 17) * q, kick = nose ? nose[1] * smoothstep(nose[0] - 0.03, nose[0] + 0.05, q) * (1 - 0.35 * Math.abs(f)) : 0, o = out * v0 * t * 0.62 + kick + bow * wide * (1 - f * f) * (0.35 + 0.65 * q);
      return [p[0] + nx * o + ax * s, p[1] - y, p[2] + nz * o + az * s, s * fine + seed * 3.7, t, f, close, light, smoothstep(0.45, 1, q)]; } }], this.fall, order);
  }
  // A sheet between four corners [x, y, z] (top left, top right, bottom right, bottom left), a little hollow like water that slides over ledges
  sheet(tl, tr, br, bl, { close = 0.8, light = 1, ni = 12, nj = 7, order = 63, bow = 0.25, n = [-1, 0], g = 9.8, v0 = 2.2 } = {}) {
    const h = (tl[1] + tr[1] - br[1] - bl[1]) / 2, len = Math.hypot(tr[0] - tl[0], tr[2] - tl[2]); return this._add([{ ni, nj, at: (i, j) => { const q = i / (ni - 1), f = j / (nj - 1), P = (k) => lerp(lerp(tl[k], tr[k], f), lerp(bl[k], br[k], f), q), o = bow * Math.sin(q * 9.4) * (0.4 + 0.6 * q), t = (Math.sqrt(v0 * v0 + 2 * g * h * q) - v0) / g; return [P(0) + n[0] * o, P(1), P(2) + n[1] * o, (f - 0.5) * len, t, f * 2 - 1, close, light, q]; } }], this.fall, order);
  }
}

// ---- mist and spray ---------------------------------------------------------------------------------------------------------------------
// Soft pictures that face the camera. a: place, b: width, height, density, phase, c: way it drifts during a life (x, y, z), length of a life in seconds (0: always there)
const PUFF_V = /* glsl */`
attribute vec4 a, b, c; uniform float uTime; uniform vec3 uShift; varying vec2 vUv, vTex; varying vec4 vK; varying highp vec3 vRay;
${FOG_V}
void main() {
  float k = b.w, age = c.w > 0.0 ? fract( uTime / c.w + k ) : 0.5, grow = c.w > 0.0 ? 0.55 + 0.75 * age : 1.0; vec3 p = a.xyz + uShift + c.xyz * age; vec3 v = p - cameraPosition; vec2 h = normalize( v.xz ); vec2 q = position.xy; p += vec3( - h.y, 0.0, h.x ) * q.x * b.x * grow; p.y += q.y * b.y * grow; float d = length( v );
  vUv = q * 2.0; vTex = ( q * vec2( b.x, b.y ) ) * a.w + vec2( k * 7.3 + uShift.x * a.w * 0.5 - uTime * ( c.w > 0.0 ? 0.02 : 0.008 ), k * 3.1 - ( c.w > 0.0 ? age * 0.5 : 0.0 ) );
  vec4 f = fogOf( v ); vK = vec4( b.z * ( c.w > 0.0 ? sin( 3.1416 * age ) : 1.0 ) * smoothstep( NEAR, d ) * ( 1.0 - 0.75 * f.a ), d, f.a, 0.0 ); vRay = p - cameraPosition; gl_Position = projectionMatrix * viewMatrix * vec4( p, 1.0 );
}`.replace('smoothstep( NEAR, d )', 'smoothstep( NEAR0, NEAR1, d )');
const PUFF_F = /* glsl */`
uniform sampler2D map; uniform vec3 uFogC, uCol, uBow; varying vec2 vUv, vTex; varying vec4 vK; varying highp vec3 vRay;
void main() {
  float r = dot( vUv, vUv ), e = clamp( 1.0 - r, 0.0, 1.0 ); if( e <= 0.0 ) discard; float n = texture2D( map, vTex ).r * 0.62 + texture2D( map, vTex * 2.3 + 0.31 ).r * 0.38, al = clamp( e * ( 0.35 + e ) * smoothstep( 0.30, 0.78, n + 0.30 * e - 0.05 ) * vK.x, 0.0, 1.0 ); vec3 col = mix( uCol, uFogC, vK.z );
  #ifdef BOW
    // drops throw the sun back at 42 degrees: whoever has the sun behind him sees a rainbow in the spray (uBow: away from the sun, a little higher than it really stands, so that the bow lies at the foot of the fall)
    float g = dot( normalize( vRay ), uBow ), q = ( g - 0.7431 ) * 27.0; vec3 bow = vec3( q + 0.62, q + 0.02, q - 0.60 ) * vec3( 1.12, 1.16, 1.20 ); bow = max( vec3( 0.0 ), 1.0 - bow * bow ); bow.r += 0.40 * max( 0.0, 1.0 - 9.0 * ( q - 1.05 ) * ( q - 1.05 ) ); float m = smoothstep( 0.0, 0.7, max( bow.r, max( bow.g, bow.b ) ) ) * BOW; col *= 0.80 + 0.20 * smoothstep( 0.36, 0.70, n ); col = mix( col, col * 0.62 + bow * vec3( 0.38, 0.35, 0.40 ), 0.55 * m ); al = max( al, 0.36 * m * e * smoothstep( 0.2, 0.7, n + 0.3 * e ) * min( 1.0, 2.2 * vK.x ) );
  #endif
  gl_FragColor = vec4( col, al );
}`;
const bowOf = (s) => { const l = Math.hypot(s.x, s.z) || 1, e = Math.max(0.12, Math.asin(s.y) - 0.30); return V3(-s.x / l * Math.cos(e), -Math.sin(e), -s.z / l * Math.cos(e)); };
export class Puffs {
  // items: { x, y, z, w, h, a (density), k (phase), tex (repeats per metre), way: [x, y, z], life }
  constructor(world, items, { color = '#e6eeef', bow = 0, near = [8, 26], order = 66, reach = 420, name = 'mist', follow = null } = {}) {
    const shift = V3(); this.items = items.sort((p, q) => p.x - q.x); const n = items.length, A = new Float32Array(n * 4), B = new Float32Array(n * 4), C = new Float32Array(n * 4); items.forEach((p, i) => { A.set([p.x, p.y, p.z, p.tex ?? 0.03], i * 4); B.set([p.w, p.h, p.a ?? 0.5, p.k ?? hash2(i, 77)], i * 4); C.set([...(p.way || [0, 0, 0]), p.life || 0], i * 4); });
    const g = this.geo = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]); this.at = [['a', A], ['b', B], ['c', C]].map(([k, v]) => { const t = new THREE.InstancedBufferAttribute(new Float32Array(v.length), 4); t.setUsage(THREE.DynamicDrawUsage); g.setAttribute(k, t); return [t, v]; });
    const h = parseInt(color.slice(1), 16), m = this.mesh = new THREE.Mesh(g, new THREE.ShaderMaterial({ name, vertexShader: PUFF_V, fragmentShader: PUFF_F, defines: { NEAR0: near[0].toFixed(1), NEAR1: near[1].toFixed(1), ...(bow ? { BOW: bow.toFixed(2) } : {}) }, uniforms: { ...U, map: { value: noise() }, uShift: { value: shift }, uBow: { value: bowOf(world.sun) }, uCol: { value: V3((h >> 16) / 255, (h >> 8 & 255) / 255, (h & 255) / 255) } }, transparent: true, depthWrite: false, fog: false, toneMapped: false })); m.name = name; m.frustumCulled = false; m.matrixAutoUpdate = false; m.renderOrder = order; world.scene.add(m);
    // follow(x of the camera) → height: the whole bank of mist keeps its distance to the rider. The places are meant from the camera then
    if (follow) { for (const [t, v] of this.at) { for (let i = n - 1, o = 0; i >= 0; i--, o++) t.array.set(v.subarray(i * 4, i * 4 + 4), o * 4); t.needsUpdate = true; } g.instanceCount = n; world.addUpdater((dt, w) => { const x = w.cam.position.x; shift.set(x, follow(x), 0); m.visible = !w._back; }); return; }
    // from far to near, only what lies ahead
    let key = -1; world.addUpdater((dt, w) => { const x = w.cam.position.x; let i0 = 0, i1 = n; while (i0 < n && this.items[i0].x < x + near[0] * 0.8) i0++; while (i1 > i0 && this.items[i1 - 1].x > x + reach) i1--; const q = i0 * 1000 + i1; m.visible = i1 > i0; if (q === key) return; key = q; for (const [t, v] of this.at) { for (let i = i1 - 1, o = 0; i >= i0; i--, o++) t.array.set(v.subarray(i * 4, i * 4 + 4), o * 4); t.needsUpdate = true; } g.instanceCount = i1 - i0; });
  }
}

// ---- light between the trees ------------------------------------------------------------------------------------------------------------
// Shafts of the sun in the damp air: strips that lie along the light and turn towards the camera. items: { x, y, z (where a shaft meets the ground), r: half its width, l: length, a: strength }
export class Shafts {
  constructor(world, items, { color = '#fff0c8', order = 67, reach = 90, near = [5, 16] } = {}) {
    const P = [], A = [], K = [], I = [], s = world.sun, h = parseInt(color.slice(1), 16); let a = 1e9, b = -1e9; items.sort((p, q) => q.x - p.x).forEach((p, i) => { const n = P.length / 3; for (const t of [0, 1]) for (const f of [-1, 1]) { P.push(p.x + s.x * p.l * t, p.y + s.y * p.l * t, p.z + s.z * p.l * t); A.push(f, t, p.r, p.a); K.push(i * 0.37 % 1); } I.push(n, n + 1, n + 2, n + 2, n + 1, n + 3); a = Math.min(a, p.x); b = Math.max(b, p.x); });
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('a', new THREE.Float32BufferAttribute(A, 4)); g.setAttribute('k', new THREE.Float32BufferAttribute(K, 1)); g.setIndex(I);
    const m = this.mesh = new THREE.Mesh(g, new THREE.ShaderMaterial({ name: 'shafts', vertexShader: `attribute vec4 a; attribute float k; uniform vec3 uSun; uniform float uTime; varying vec3 vK; varying vec2 vT; void main() { vec3 v = position - cameraPosition; vec3 n = normalize( cross( uSun, v ) ); vec3 p = position + n * a.x * a.z * ( 1.0 + 0.5 * a.y ); float d = length( v ); vK = vec3( a.x, a.y, a.w * smoothstep( ${near[0].toFixed(1)}, ${near[1].toFixed(1)}, d ) * ( 1.0 - smoothstep( ${(reach * 0.6).toFixed(1)}, ${reach.toFixed(1)}, d ) ) * ( 0.75 + 0.25 * sin( uTime * 0.6 + k * 40.0 ) ) ); vT = vec2( k * 5.0 + a.x * 0.10, a.y * 0.5 + uTime * 0.01 ); gl_Position = projectionMatrix * viewMatrix * vec4( p, 1.0 ); }`,
      fragmentShader: 'uniform sampler2D map; uniform vec3 uCol; varying vec3 vK; varying vec2 vT; void main() { float e = 1.0 - vK.x * vK.x; float n = texture2D( map, vT ).r; gl_FragColor = vec4( uCol * e * e * smoothstep( 0.0, 0.25, vK.y ) * ( 1.0 - smoothstep( 0.45, 1.0, vK.y ) ) * ( 0.45 + 0.9 * n ) * vK.z, 0.0 ); }', uniforms: { ...U, map: { value: noise() }, uSun: { value: s }, uCol: { value: V3((h >> 16) / 255, (h >> 8 & 255) / 255, (h & 255) / 255) } }, side: THREE.DoubleSide, transparent: true, depthWrite: false, fog: false, toneMapped: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor })); m.name = 'shafts'; m.frustumCulled = false; m.matrixAutoUpdate = false; m.renderOrder = order; world.scene.add(m); world.addUpdater((dt, w) => { const x = w.cam.position.x; m.visible = b > x && a < x + reach && !w._back; });
  }
}

// ---- birds and butterflies: one picture of two wings, everything else is done where the corners are worked out ---------------------------------------
// items: { x, y, z (middle of the circle), r (its radius), v (metres per second, negative: the other way round), size (wing to wing), kind (0: glides … 1: flutters), color, k (phase) }
const BIRD_V = /* glsl */`
attribute vec4 a, b; attribute vec3 c; uniform float uTime; varying vec3 vC; varying vec4 vFog;
${FOG_V}
void main() {
  float r = max( a.w, 0.2 ), t = b.x / r * uTime + b.y * 6.283, k = b.w, ph = b.y * 47.0, way = sign( b.x );
  vec3 o = a.xyz + vec3( cos( t ) * r + k * 0.7 * sin( uTime * 1.9 + ph ), 0.10 * r * sin( t * 2.0 + ph ) + k * ( 0.5 * sin( uTime * 2.3 + ph * 1.7 ) + 0.12 * sin( uTime * 9.0 + ph ) ), sin( t ) * r * 0.7 + k * 0.7 * sin( uTime * 1.3 + ph * 2.0 ) );
  vec2 f = normalize( vec2( - sin( t ), 0.7 * cos( t ) ) * way ), s = vec2( - f.y, f.x );
  float beat = mix( smoothstep( 0.1, 0.7, sin( uTime * 0.55 + ph ) ), 1.0, max( k, b.z < 0.6 ? 0.75 : 0.0 ) ), wing = mix( 0.20, 0.05, k ) + beat * mix( 0.50, 1.15, k ) * sin( uTime * mix( b.z < 0.6 ? 26.0 : 7.5, 21.0, k ) + ph ), q = abs( position.z );
  vec3 p = vec3( position.x, position.y + wing * q * ( 0.5 + 0.5 * q ), position.z * ( 1.0 - 0.22 * wing * wing * q ) ) * b.z * 0.5; float roll = - way * 0.42 * ( 1.0 - k ); p.yz = vec2( p.y * cos( roll ) - p.z * sin( roll ), p.y * sin( roll ) + p.z * cos( roll ) );
  vec3 w = o + vec3( f.x * p.x + s.x * p.z, p.y, f.y * p.x + s.y * p.z ); vC = c * ( 0.72 + 0.34 * clamp( 0.5 + wing * sign( position.z ) * 0.5, 0.0, 1.0 ) + 0.10 * position.y ); vFog = fogOf( w - cameraPosition ); gl_Position = projectionMatrix * viewMatrix * vec4( w, 1.0 );
}`;
export function flock(world, items, { reach = 170, order = 41 } = {}) {
  if (!items.length) return null; const n = items.length, A = new Float32Array(n * 4), B = new Float32Array(n * 4), C = new Float32Array(n * 3); items.sort((p, q) => p.x - q.x).forEach((p, i) => { const h = parseInt(p.color.slice(1), 16); A.set([p.x, p.y, p.z, p.r], i * 4); B.set([p.v, p.k ?? hash2(i, 91), p.size, p.kind], i * 4); C.set([(h >> 16) / 255, (h >> 8 & 255) / 255, (h & 255) / 255], i * 3); });
  // body, tail, and on each side a wing of two pieces, swept back
  const P = [0.62, 0.02, 0, 0.1, 0.09, 0.07, 0.1, 0.09, -0.07, -0.42, 0.02, 0, -0.78, 0.01, 0.16, -0.78, 0.01, -0.16, 0.1, -0.05, 0], I = [0, 1, 2, 1, 3, 2, 0, 6, 1, 0, 2, 6, 6, 3, 1, 6, 2, 3, 3, 4, 5]; for (const s of [1, -1]) { const o = P.length / 3; P.push(0.30, 0.03, 0.04 * s, -0.22, 0.03, 0.04 * s, 0.34, 0.03, 0.48 * s, -0.14, 0.03, 0.46 * s, 0.02, 0.03, 1.0 * s); I.push(o, o + 1, o + 2, o + 2, o + 1, o + 3, o + 2, o + 3, o + 4); }
  const g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setIndex(I); for (const [k, v, s] of [['a', A, 4], ['b', B, 4], ['c', C, 3]]) g.setAttribute(k, new THREE.InstancedBufferAttribute(v, s)); g.instanceCount = n;
  const m = new THREE.Mesh(g, new THREE.ShaderMaterial({ name: 'birds', vertexShader: BIRD_V, fragmentShader: 'varying vec3 vC; varying vec4 vFog; void main() { gl_FragColor = vec4( vC * ( 1.0 - vFog.a ) + vFog.rgb, 1.0 ); }', uniforms: { ...U }, side: THREE.DoubleSide, fog: false, toneMapped: false })); m.name = 'birds'; m.frustumCulled = false; m.matrixAutoUpdate = false; m.renderOrder = order; world.scene.add(m);
  world.addUpdater((dt, w) => { const x = w.cam.position.x; m.visible = !w._back && items.some((p) => p.x + p.r > x && p.x - p.r < x + reach); }); return m;
}

// ---- ropes, and things that move ----------------------------------------------------------------------------------------------------------
// Ropes: ribbons that always face the camera and never get thinner than a pixel; what is thinner than that becomes transparent instead of sparkling
const ROPE_V = /* glsl */`
attribute vec3 way; attribute vec2 side; varying float vA; varying vec4 vFog; uniform float uPix;
${FOG_V}
void main() { vec3 v = position - cameraPosition; float d = length( v ), px = d * uPix, r = max( side.y, px ); vA = min( 1.0, side.y / px ); vec3 n = normalize( cross( way, v ) ); vec3 p = position + n * side.x * r; vFog = fogOf( v ); gl_Position = projectionMatrix * viewMatrix * vec4( p, 1.0 ); }`;
export function ropes(world, lines, { color = '#3a3835', order = 40, reach = 200 } = {}) {
  const P = [], W = [], S = [], I = []; let a = 1e9, b = -1e9; for (const { p, r = 0.018 } of lines) p.forEach((q, i) => { const u = p[Math.max(0, i - 1)], v = p[Math.min(p.length - 1, i + 1)], n = P.length / 3; a = Math.min(a, q[0]); b = Math.max(b, q[0]); for (const s of [-1, 1]) { P.push(...q); W.push(v[0] - u[0], v[1] - u[1], v[2] - u[2]); S.push(s, r); } if (i) I.push(n - 2, n, n - 1, n - 1, n, n + 1); });
  const g = new THREE.BufferGeometry(), h = parseInt(color.slice(1), 16); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('way', new THREE.Float32BufferAttribute(W, 3)); g.setAttribute('side', new THREE.Float32BufferAttribute(S, 2)); g.setIndex(I); const px = { value: 0.0008 };
  const m = new THREE.Mesh(g, new THREE.ShaderMaterial({ name: 'ropes', vertexShader: ROPE_V, fragmentShader: 'varying float vA; varying vec4 vFog; uniform vec3 uCol; void main(){ gl_FragColor = vec4( uCol * ( 1.0 - vFog.a ) + vFog.rgb, vA ); }', uniforms: { ...U, uPix: px, uCol: { value: V3((h >> 16) / 255, (h >> 8 & 255) / 255, (h & 255) / 255) } }, side: THREE.DoubleSide, transparent: true, depthWrite: false, fog: false, toneMapped: false })); m.name = 'ropes'; m.frustumCulled = false; m.matrixAutoUpdate = false; m.renderOrder = order; world.scene.add(m);
  world.addUpdater((dt, w) => { const c = w.cam; px.value = Math.tan(c.fov * Math.PI / 360) / (w.stage.renderer.domElement.height || 900) * 1.1; m.visible = b > c.position.x && a < c.position.x + reach; }); return m;
}
// Copies of a baked model that move: set(i, x, y, z, turn about y, turn about z (swing), turn about x), then commit(n)
export class Movers {
  constructor(world, name, max, { order = 5 } = {}) {
    const M = world.kits.get(name); this.ok = !!M; this.max = max; if (!M) return; this.at = ['iA', 'iB', 'iC', 'iT'].map((k) => { const a = new THREE.InstancedBufferAttribute(new Float32Array(max * 4), 4); a.setUsage(THREE.DynamicDrawUsage); return [k, a]; }); this.at[3][1].array.fill(1).forEach((v, i, a) => { if (i % 4 === 3) a[i] = 0.5; });
    this.meshes = (M.far && !world.q.post ? M.far : M.parts).map((p) => { const g = new THREE.InstancedBufferGeometry(); g.setIndex(p.geometry.index); for (const k in p.geometry.attributes) g.setAttribute(k, p.geometry.attributes[k]); for (const [k, a] of this.at) g.setAttribute(k, a); g.instanceCount = 0; const m = new THREE.Mesh(g, p.material); m.name = name; m.frustumCulled = false; m.matrixAutoUpdate = false; m.renderOrder = order; m.visible = false; world.scene.add(m); return m; });
  }
  set(i, x, y, z, ry = 0, rz = 0, rx = 0, s = 1) {
    const a = Math.cos(ry), b = Math.sin(ry), c = Math.cos(rz), d = Math.sin(rz), e = Math.cos(rx), f = Math.sin(rx), [A, B, C] = this.at.map((q) => q[1].array), o = i * 4;      // Ry · Rz · Rx
    A[o] = a * c * s; A[o + 1] = (-a * d * e + b * f) * s; A[o + 2] = (a * d * f + b * e) * s; A[o + 3] = x; B[o] = d * s; B[o + 1] = c * e * s; B[o + 2] = -c * f * s; B[o + 3] = y; C[o] = -b * c * s; C[o + 1] = (b * d * e + a * f) * s; C[o + 2] = (-b * d * f + a * e) * s; C[o + 3] = z;
  }
  commit(n) { for (const [, a] of this.at) a.needsUpdate = true; for (const m of this.meshes) { m.geometry.instanceCount = n; m.visible = n > 0; } }
}
