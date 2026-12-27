// The mountain beside a trail: hillside on the left (uphill), slope towards the valley on the right, an earth bank where the trail is cut
// into the hill. Two surfaces are mixed by a weight per corner; the shade of trees and huts lies on the corners as well (`shade`), the
// trail itself gets its finer light from the strip like every street (street.js). Few triangles, no light at run time.
//   const g = hill(world, { a: 'forestfloor', b: 'meadow', bank: 'earthwall', up: (x, d) => …, down: (x, d) => …, mix: (x, z) => 0..1, tint })
//   … place trees with world.put (world.H now knows the hill) …; g.shade()
// The ground of the hillside also grows into the outer lanes of the trail (`rim`: their surface, `rimWide`: metres; Street.rim)
import * as THREE from 'three';
import { U, FOG_V, SHADOW_V, SHADOW_F, MOOD, moody } from './globals.js';
import { smoothstep, noise2, lerp, clamp, clamp01 } from '../core/math.js';
import { bank as slope } from './bank.js';

const VS = /* glsl */`
attribute vec4 vl; attribute vec2 vh; varying mediump vec4 vLt; varying mediump vec3 vLc; varying vec2 vUv; varying mediump vec4 vFog;
#ifdef PATCH
  attribute float vp; varying mediump vec2 vPa;      // where it is dry or lush; how much the larger picture shows: from afar the blades melt into one colour, and what is left of a meadow are its tussocks
#endif
${FOG_V}
${SHADOW_V}
void main() {
  #ifdef PATCH
    vPa = vec2( vp, ( 1.0 - vl.w ) * mix( 0.44, 4.4, vl.y * smoothstep( 12.0, 42.0, distance( position, cameraPosition ) ) ) );
  #endif
  vLc = vl.z * vec3( vh.x, ( 1.0 - 0.30 * vh.x - 0.15 * vh.y ) / 0.55, vh.y );      // the light with its colour: red and blue as compared with grey
  vUv = uv; vLt = vl; vFog = fogOf( position - cameraPosition ); vSh = shadowCoord( position ); gl_Position = projectionMatrix * viewMatrix * vec4( position, 1.0 ); }`;
const FS = /* glsl */`
uniform mediump sampler2D ta, tb; uniform vec2 uS; uniform mediump vec3 uTA, uTB, uRA, uRB; varying mediump vec4 vLt; varying mediump vec3 vLc; varying vec2 vUv; varying mediump vec4 vFog;
#ifdef PATCH
  uniform mediump vec3 uPA, uPB; varying mediump vec2 vPa;
#endif
${SHADOW_F}
${MOOD}
void main() {
  mediump vec4 a = texture2D( ta, vUv * uS.x, - 0.35 ), b = texture2D( tb, vUv * uS.y, - 0.35 ); mediump float w = smoothstep( -0.22, 0.22, vLt.y - 0.5 + ( b.a - a.a ) * 0.5 ); a.rgb *= mix( uTA, uRA, vLt.w ); b.rgb *= mix( uTB, uRB, vLt.w );
  // the same picture once more, much larger and turned, breaks up the repetition
  #ifdef PATCH
    #define BIG 0.078
  #else
    #define BIG 0.137
  #endif
  mediump float big = texture2D( ta, vUv.yx * uS.x * BIG ).a; mediump vec4 t = mix( a, b, w );
  #ifndef PATCH
    t.rgb *= mix( 0.78 + 0.44 * big, 1.0, vLt.w );
  #else
    big = ( big - 0.5 ) * vPa.y; t.rgb *= 1.0 + big;
    // a real meadow has many colours: dry islands and lush hollows, with an edge as ragged as the grass
    t.rgb *= mix( mix( uPA, uPB, smoothstep( 0.1, 0.9, vPa.x + ( t.a - 0.5 ) * 3.0 + 2.4 * big ) ), vec3( 1.0 ), vLt.w );
  #endif
  mediump float lit = heroLit(), sun = vLt.x * max( lit, uShade.w );
  mediump vec3 c = t.rgb * mix( uShadowC.rgb * t.a * 2.0, vec3( 1.0 ), sun ) * vLc * mix( vec3( 1.0 ), uShade.rgb, ( 1.0 - lit ) * max( vLt.x, uShade.w ) ) * contact();
  gl_FragColor = vec4( mood( c ) * ( 1.0 - vFog.a ) + vFog.rgb, 1.0 );
}`;
const UP = [0, 0.45, 1.1, 2.1, 3.5, 5.4, 7.8, 11, 15, 20, 27, 36, 48, 64], DOWN = [0, 0.5, 1.3, 2.6, 4.6, 7.5, 11.5, 17, 24, 33, 45, 60, 80, 110];

// rimA, rimB: factors that bring both pictures to the colour the trail has at its border (default: tintA, tintB)
export function hill(world, { a, b, bank = null, up, down, mix = () => 0, zl = -4.6, zr = 2.1, step = 1.5, part = 60, tintA = '#ffffff', tintB = '#ffffff', rimA = null, rimB = null, sizeA = 4, sizeB = 4, sizeBank = 3, tintBank = '#ffffff', turf = b /* what hangs over the brow of the bank: a or b */, beyond = 170, rim: outer = 'trailedge', rimWide = 0.9, patch = null /* colours of dry and of lush grass */, land = null /* (x, z) → height, instead of up and down */, flat = 60 /* metres after the finish on which the hill keeps to the level of the trail */, tail = null, relief = 0 /* how strongly small rises and hollows of the hillside show in its light (0: not at all) */, whole = false /* the ground is one object that knows its triangles between two places, instead of one every `part` metres */, deep = [-0.12, -0.03, 0.17] /* what deep shade beside the trail does to the colour, where light.json does not know it (`edge` without colours) */ } = {}) {
  const T = world.track, x0 = T.x0 - 40, nx = Math.ceil((T.finishX + beyond - x0) / step), hi = new Float32Array(nx + 1), lo = new Float32Array(nx + 1), mid = new Float32Array(nx + 1), S = (x) => T.street(Math.min(Math.max(x, T.x0), T.finishX + flat)) - 0.13 * Math.max(0, x - T.finishX - flat);
  const raw = new Float32Array(nx + 1); for (let i = 0; i <= nx; i++) { const x = x0 + i * step; raw[i] = S(x); let h = -1e9, l = 1e9; for (let q = -step; q <= step + 0.01; q += step / 5) { const y = S(x + q); h = Math.max(h, y); l = Math.min(l, y); } hi[i] = h; lo[i] = l; }
  // on the valley side the grass meets the trail at its own height (lower it would hide its roots behind the edge of the trail). Only where the trail drops between two corners
  // does the straight line between them have to stay below it
  { const F = new Float32Array(nx + 1); for (let i = 0; i < nx; i++) { let f = 0; for (let q = 0.1; q < 0.95; q += 0.1) f = Math.max(f, lerp(raw[i], raw[i + 1], q) - S(x0 + (i + q) * step)); F[i] = Math.max(F[i], f); F[i + 1] = Math.max(F[i + 1], f); } for (let i = 0; i <= nx; i++) lo[i] = Math.max(lo[i], raw[i] - F[i]); }
  // far from the trail the hill follows the trail only roughly
  for (let i = 0, r = Math.round(16 / step); i <= nx; i++) { let s = 0, w = 0; for (let j = -r; j <= r; j++) { const q = i + j, k = 1 - Math.abs(j) / (r + 1), y = q < 0 ? raw[0] - q * 0 : q > nx ? raw[nx] - (q - nx) * step * 0.13 : raw[q]; s += y * k; w += k; } mid[i] = s / w; }
  const at = (A, x) => { const f = Math.max(0, Math.min(nx - 0.001, (x - x0) / step)), i = f | 0; return A[i] + (A[i + 1] - A[i]) * (f - i); };
  // tail: { from, way(x) → [z, half its width, how much of it is left], tile, tint }. The end of the trail: from here on the meadow grows over it, in tongues from both sides, and only a path goes on. (The strip used to
  // end after 68 m in a ruler-straight edge, with a square notch in the hill behind it through which the painted valley showed)
  const bed = (x, z) => { const t = clamp01((z - zl) / (zr - zl)), u = x - tail.from, e = Math.abs(t - 0.5) * 2, k = smoothstep(0, 1, u / 15 + 0.85 * e ** 2.5 * smoothstep(0, 5, u) + 0.18 * noise2(x / 2.3, z / 1.7, 91) * smoothstep(0, 3, u)); return lerp(S(x) - 0.12, lerp(H(x, zl - 1e-4), H(x, zr + 1e-4), t), k); };
  let even = null; const H = (x, z) => { if (z >= zl && z <= zr) return tail && x > tail.from ? bed(x, z) : S(x); if (even && z < zl && z > zl - 1.3) return plain(x, z) + even(x) * smoothstep(1.3, 0, zl - z); return plain(x, z); };
  const plain = (x, z) => { if (land) return land(x, z); const left = z < zl, d = left ? zl - z : z - zr, w = smoothstep(0.5, 13, d); return lerp(at(left ? hi : lo, x), at(mid, x), w) + (left ? up(x, d) : -down(x, d)); };
  // the bank beside the lane keeps about the same height for metres (bank.js): what `up` or `land` wants there within a few steps is evened out, less and less up to 1.3 m from the lane
  if (bank) { const raw = new Float32Array(nx * 3 + 1); for (let i = 0; i < raw.length; i++) { const x = x0 + i * step / 3; raw[i] = H(x, zl - 1e-4) - at(hi, x); } const E = raw.map((v, i) => { let s = 0, w = 0; for (let q = -7; q <= 7; q++) { const o = raw[i + q]; if (o === undefined) continue; if (!(o > 0.02 && o < 1.3)) return 0; s += o * (8 - Math.abs(q)); w += 8 - Math.abs(q); } return clamp(s / w - v, -0.3, 0.3); }); even = (x) => { const q = clamp((x - x0) / step * 3, 0, E.length - 1.001), i = q | 0; return lerp(E[i], E[i + 1], q - i); }; }
  world.H = (x, z = 0) => H(x, z);
  // The ground as it is drawn, flat between the corners of its net (they lie up to a hand off the smooth H where the land bends): what is laid on it neither floats nor sinks
  world.G = (x, z) => {
    if (z >= zl && z <= zr) return H(x, z); const left = z < zl, D = left ? UP : DOWN, d = left ? zl - z : z - zr; let j = 0; while (j < D.length - 2 && D[j + 1] < d) j++;
    const st = j < 2 ? step / 2 : step, f = (x - x0) / st, i = Math.floor(f), u = f - i, v = clamp01((d - D[j]) / (D[j + 1] - D[j])), h = (p, q) => { const k = left ? zl - D[j + q] : zr + D[j + q]; return H(x0 + (i + p) * st, left ? Math.min(k, zl - 1e-4) : Math.max(k, zr + 1e-4)); };
    if (j === 2) { const o = h(0.5, 0), a = 0.5 * (1 - v), b = 0.5 + 0.5 * v; if (u <= a) { const q = h(0, 0); return q + 2 * u * (o - q) + v * (h(0, 1) - q); } if (u >= b) { const r = h(1, 0); return r + 2 * (1 - u) * (o - r) + v * (h(1, 1) - r); } return o * (1 - v) + v * lerp(h(0, 1), h(1, 1), (u - a) / (b - a)); }
    const a = h(1, 0), b = h(0, 1); if (u + v <= 1) { const o = h(0, 0); return o + u * (a - o) + v * (b - o); } const c = h(1, 1); return c + (1 - u) * (b - c) + (1 - v) * (a - c);
  };

  const group = new THREE.Group(), V3 = (...v) => new THREE.Vector3(...v); group.name = 'Hill'; const col = (h) => { if (Array.isArray(h)) return V3(...h); const c = new THREE.Color().setHex(parseInt(h.slice(1), 16), THREE.LinearSRGBColorSpace); return new THREE.Vector3(c.r, c.g, c.b); };
  const mat = (A, B, sa, sb, ca, cb, ra, rb) => new THREE.ShaderMaterial({ name: 'hill_' + A, vertexShader: VS, fragmentShader: FS, defines: { ...(world.q.soft && { SOFT: 1 }), ...(moody.on && { MOOD: 1 }), ...(patch && { PATCH: 1 }) }, uniforms: { ...U, ...(patch && { uPA: { value: V3(...patch[0]) }, uPB: { value: V3(...patch[1]) } }), ta: { value: world.tiles.texture(A) }, tb: { value: world.tiles.texture(B) }, uS: { value: new THREE.Vector2(1 / sa, 1 / sb) }, uTA: { value: col(ca) }, uTB: { value: col(cb) }, uRA: { value: ra ? V3(...ra) : col(ca) }, uRB: { value: rb ? V3(...rb) : col(cb) } }, fog: false, toneMapped: false });
  const ground = mat(a, b, sizeA, sizeB, tintA, tintB, rimA, rimB), wall = bank && mat(bank, turf, sizeBank * 2.2 /* ALONG in bank.js */, turf === a ? sizeA : sizeB, tintBank, turf === a ? tintA : tintB, null, turf === a ? rimA : rimB); world.tiles.mats.set('hill', ground); if (wall) world.tiles.mats.set('hill_bank', wall);
  const meshes = [], per = Math.round(part / step), add = (P, T2, L, I, m, xa, xb) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(T2, 2)); g.setAttribute('vl', new THREE.Float32BufferAttribute(L, 4)); if (patch) { const A = new Float32Array(P.length / 3); for (let i = 0; i < A.length; i++) { const x = P[i * 3], z = P[i * 3 + 2]; A[i] = clamp01(0.5 + 0.75 * noise2(x / 9, z / 7, 31) + 0.45 * noise2(x / 27, z / 21, 32)); } g.setAttribute('vp', new THREE.BufferAttribute(A, 1)); } g.setIndex(I); const o = new THREE.Mesh(g, m); o.name = m.name; o.matrixAutoUpdate = false; o.frustumCulled = false; o.renderOrder = 3; o.userData = { xa, xb }; group.add(o); meshes.push(o); };
  const sunX = world.sun ? world.sun.x / world.sun.y : 0, sunZ = world.sun ? world.sun.z / world.sun.y : 0, means = new Float64Array(64), many = new Float64Array(64);
  for (let i0 = 0; i0 < nx; i0 += per) {
    const i1 = Math.min(nx, i0 + per), P = [], V = [], L = [], I = [], C = [], N = i1 - i0, thin = [[2, []], [4, []]];
    for (const left of [true, false]) {
      const D = left ? UP : DOWN, base = P.length / 3, n = D.length, tri = (a, b, c) => (left ? I.push(a, b, c) : I.push(a, c, b));
      // the first three rows have a corner at every half step as well: the shade of the trail goes on there
      const mid = P.length / 3 + (N + 1) * n, at2 = (i, j) => (i & 1 ? mid + (i >> 1) * 3 + j : base + (i >> 1) * n + j), corner = (x, j) => { const d = D[j], z = left ? zl - d : zr + d, y = H(x, left ? Math.min(z, zl - 1e-4) : Math.max(z, zr + 1e-4)); P.push(x, y, z); V.push(x, -z); L.push(1, mix(x, z), 1, 0); };
      for (let i = i0; i <= i1; i++) for (let j = 0; j < n; j++) corner(x0 + i * step, j); for (let i = i0; i < i1; i++) for (let j = 0; j < 3; j++) corner(x0 + (i + 0.5) * step, j);
      if (relief && whole) {                                               // how much sun a corner gets compared with level ground, from the heights that are there already (the row before and behind this piece is asked for, or a line would show between two pieces)
        const Y = (i, j) => (i < 0 || i > N ? H(x0 + (i0 + i) * step, left ? Math.min(zl - D[j], zl - 1e-4) : Math.max(zr + D[j], zr + 1e-4)) : P[(base + i * n + j) * 3 + 1]), side = left ? 0 : 32;
        for (let i = 0; i <= N; i++) for (let j = 0; j < n; j++) { const a = Math.max(0, j - 1), b = Math.min(n - 1, j + 1), gx = (Y(i + 1, j) - Y(i - 1, j)) / (2 * step), gz = (Y(i, b) - Y(i, a)) / (D[b] - D[a]) * (left ? -1 : 1), q = (1 - gx * sunX - gz * sunZ) / Math.hypot(gx, 1, gz); L[(base + i * n + j) * 4 + 2] = q; C[base + i * n + j] = side + j; means[side + j] += q; many[side + j]++; }
        for (let i = 0; i < N; i++) for (let j = 0; j < 3; j++) { const q = mid + i * 3 + j, a = base + i * n + j; L[q * 4 + 2] = (L[a * 4 + 2] + L[(a + n) * 4 + 2]) / 2; C[q] = side + j; }
      }
      for (let i = 0; i < 2 * N; i++) for (let j = 0; j < 2; j++) { const q = at2(i, j), r = at2(i + 1, j); tri(q, r, q + 1); tri(r, r + 1, q + 1); }
      for (let i = 0; i < N; i++) { const q = base + i * n + 2, r = q + n, h = mid + i * 3 + 2; tri(q, h, q + 1); tri(h, r + 1, q + 1); tri(h, r, r + 1); }
      for (let i = 0; i < N; i++) for (let j = 3; j < n - 1; j++) { const q = base + i * n + j, r = q + n; tri(q, r, q + 1); tri(r, r + 1, q + 1); }
      // for the distance: every second and every fourth row across, all corners along them, so that no crack opens where two versions meet
      if (whole) for (const [k, C] of thin) for (let i = 0; i < N; i += k) for (let j = 0; j < n - 1; j++) { const q = base + i * n + j, r = base + Math.min(N, i + k) * n + j; if (left) C.push(q, r, q + 1, r, r + 1, q + 1); else C.push(q, q + 1, r, r, q + 1, r + 1); }
    }
    add(P, V, L, I, ground, x0 + i0 * step, x0 + i1 * step); Object.assign(meshes[meshes.length - 1].userData, { thin, col: C });
  }
  if (whole) {
    // One object, one call. Its triangles lie ready in the order in which the camera sees them, once for every stretch it can stand in: this one and the next in full, the third with half of the
    // rows, those behind it (100 m away) with a quarter. The mirror takes all of them with half of the rows
    const A = {}, n = meshes.reduce((s, m) => s + m.geometry.attributes.position.count, 0), J = [], K = Math.ceil(((world.biome.reach || 130) + 104) / part) + 1; let k = 0; for (const key in meshes[0].geometry.attributes) A[key] = new Float32Array(n * meshes[0].geometry.attributes[key].itemSize); const R = [];
    for (const m of meshes) { const g = m.geometry; if (relief) { const v = g.attributes.vl.array, C = m.userData.col; for (let i = 0; i < C.length; i++) { const c = C[i], j = c & 31; v[i * 4 + 2] = lerp(1, clamp(1 + relief * (v[i * 4 + 2] - means[c] / many[c]), 0.6, 1.32), smoothstep(0.5, 3, j)); } } for (const key in A) A[key].set(g.attributes[key].array, k * g.attributes[key].itemSize); const off = k, own = (I) => Array.from(I, (i) => i + off); R.push({ xa: m.userData.xa, xb: m.userData.xb, L: [own(g.index.array), own(m.userData.thin[0][1]), own(m.userData.thin[1][1])], m0: 0, m1: 0, at: 0, to: [] }); k += g.attributes.position.count; group.remove(m); g.dispose(); }
    const put = (I) => { for (const i of I) J.push(i); return J.length; }; for (const r of R) { r.m0 = J.length; r.m1 = put(r.L[1]); } R.forEach((r, i) => { r.at = J.length; for (let q = 0; q < K && i + q < R.length; q++) r.to.push(put(R[i + q].L[q < 2 ? 0 : q < 3 ? 1 : 2])); }); for (const r of R) r.L = null;
    const g = new THREE.BufferGeometry(); for (const key in A) g.setAttribute(key, new THREE.BufferAttribute(A[key], A[key].length / n)); g.setIndex(J); const o = new THREE.Mesh(g, ground); o.name = ground.name; o.matrixAutoUpdate = false; o.frustumCulled = false; o.renderOrder = 3; meshes.length = 0; meshes.push(o); group.add(o);
    o.userData.all = () => { const I = []; for (const r of R) for (let k = r.at; k < r.to[0]; k++) I.push(J[k]); return I; };      // every triangle once, for the computation of the light (tools/level.mjs)
    const out = [0, 0]; o.userData.span = (a, b) => { let i = 0, j = R.length; while (i < j && R[i].xb <= a) i++; while (j > i && R[j - 1].xa >= b) j--; if (i >= j) { out[0] = out[1] = 0; return out; } const r = R[i]; if (b - a < 100) { out[0] = r.m0; out[1] = R[j - 1].m1 - r.m0; } else { out[0] = r.at; out[1] = r.to[Math.min(j - i, r.to.length) - 1] - r.at; } return out; };
  }
  if (tail) {
    // the picture of the trail and that of the meadow, mixed by the same shader. Its rows stand where those of the hillside stand, so that no crack opens. (Not in the endless rides: there a tunnel stands here, world.under)
    const m = mat(tail.tile, b, sizeA, sizeB, tail.tint || '#ffffff', tintB, tail.tint || [1, 1, 1], rimB), P = [], V = [], L = [], I = [], X = [], n = 13; m.name = 'hill_tail'; world.tiles.mats.set('hill_tail', m); for (let i = Math.floor((tail.from - x0) / step * 2); i <= nx * 2; i += i < (tail.from - x0 + 36) / step * 2 || i & 1 ? 1 : 2) X.push(x0 + i * step / 2);
    X.forEach((x, i) => { const [zc, half, left = 1] = tail.way(x), u = x - tail.from; for (let j = 0; j < n; j++) { const z = lerp(zl, zr, j / (n - 1)), y = bed(x, z), q = Math.abs(z - zc) / half; P.push(x, y, z); V.push(x, -z); L.push(1, lerp(mix(x, z < (zl + zr) / 2 ? zl - 1 : zr + 1), 0, left * smoothstep(1.25, 0.7, q + 0.22 * noise2(x / 1.9, z / 1.5, 92))) * smoothstep(-1, 3, u), 1, 0); if (i && j) { const a = (i - 1) * n + j - 1, c = i * n + j - 1; I.push(a, a + 1, c, c, a + 1, c + 1); } } });
    add(P, V, L, I, m, tail.from, x0 + nx * step); const len = per * step; meshes[meshes.length - 1].userData.tail = (far) => { const xb = x0 + Math.ceil((far - x0) / len) * len + 0.01; let a = 0, c = X.length; while (a < c) { const k = (a + c) >> 1; if (X[k] <= xb) a = k + 1; else c = k; } return Math.max(0, a - 1) * (n - 1) * 6; };      // (it goes as far as the hillside beside it is drawn: beyond that it hung in the air like a shelf)
  }
  if (wall) {                                                          // the bank between them (bank.js): its upper edge lies on that of the meadow, corner by corner, its foot under the border of the lane; at the end of the trail it sinks below the grass that grows over it
    const h = step / 2, edge = new Float32Array(2 * nx + 1).map((_, i) => H(x0 + i * h, zl - 1e-4) - (tail ? 0.3 * smoothstep(tail.from + 2, tail.from + 8, x0 + i * h) : 0)), C = U.uShadowC.value, B = slope({ S, zl, x0, x1: x0 + nx * step, step, sun: world.sun, shade: clamp(0.3 * C.x + 0.55 * C.y + 0.15 * C.z, 0.2, 0.95), reach: (world.biome.reach || 130) + 104, top: (x) => { const q = clamp((x - x0) / h, 0, 2 * nx - 0.001), i = q | 0; return lerp(edge[i], edge[i + 1], q - i); } });
    add(B.P, B.V, B.L, B.I, wall, -1e9, 1e9); meshes[meshes.length - 1].userData.span = B.span;
  }
  for (const m of meshes) m.geometry.setAttribute('vh', new THREE.BufferAttribute(new Float32Array(m.geometry.attributes.position.count * 2).fill(1), 2));      // (the colour of the light: shade() sets it)
  { const G = ground.uniforms; world.street?.rim(outer, (x, z) => [clamp01(mix(x, z < 0 ? zl : zr)), clamp01(1 - (z < 0 ? z - zl : zr - z) / rimWide)], { ta: G.ta, tb: G.tb, uS: G.uS, uRA: G.uRA, uRB: G.uRB }); }
  world.scene.add(group); world.addUpdater((dt, w) => { const x = w.cam.position.x, far = x + (w.biome.reach || 130) + 90; for (const m of meshes) { const u = m.userData; if (u.span) { const r = u.span(x - 14, far); m.visible = r[1] > 0; m.geometry.setDrawRange(r[0], r[1]); } else { m.visible = u.xb > x - 14 && u.xa < far && !(u.tail && w.under); if (m.visible && u.tail) m.geometry.setDrawRange(0, u.tail(far)); } } });

  // Shade: every corner looks towards the sun; trees are cones, everything else that is high enough is a box. At the border it takes over the
  // finished light of the trail (light.json `edge`, tools/bake/edge.py) and lets go of it within two metres; small plants get the light of their place.
  // middle: the shadow starts at the middle of the model, not at its origin (houses and rocks have it in a corner). dark: less light than this the border does not hand on: right under a rock or in the corner
  // of a wall the strip is nearly black, and the ground a hand further on would be as black as that
  const shade = ({ trees = /^(fir|beech|snag)/, plants = /^(fern|grass|flowers|blueberry|shrub|moss)/, soft = 0.35, floor = 0.0, middle = false, dark = 0 } = {}) => {
    const s = world.sun, sx = s.x / s.y, sz = s.z / s.y, bins = new Map(); for (const [M, L] of world.placer.lists) { if (M.h < 1.6) continue; const tree = trees.test(M.name); for (const e of L) { const h = M.h * e.scale, o = { x: middle ? (e.x0 + e.x1) / 2 : e.x, z: middle ? e.zc : e.z, y: e.y, h, r: (tree ? Math.max(M.w, M.d) * 0.5 : Math.max(M.w, M.d) * 0.45) * e.scale, tree }; const lo2 = Math.min(o.x, o.x - sx * h) - o.r, hi2 = Math.max(o.x, o.x - sx * h) + o.r; for (let k = Math.floor(lo2 / 8); k <= Math.floor(hi2 / 8); k++) { let l = bins.get(k); if (!l) bins.set(k, l = []); l.push(o); } } }
    const lit = (x, y, z) => { let v = 1, ao = 1; for (const o of bins.get(Math.floor(x / 8)) || []) { const dx = o.x - x, dz = o.z - z, t = (dx * sx + dz * sz) / (sx * sx + sz * sz), q = Math.hypot(dx, dz); if (q < o.r * 1.5) ao = Math.min(ao, 0.62 + 0.38 * q / (o.r * 1.5)); if (t < 0) continue; const hy = y + t - o.y; if (hy < 0 || hy > o.h) continue; const w = Math.hypot(dx - t * sx, dz - t * sz), r = o.tree ? o.r * (1.05 - hy / o.h) : o.r; v *= 1 - smoothstep(r + soft, r - soft, w) * (o.tree ? 0.92 : 1); } return [Math.max(floor, v), ao]; };
    const mean = (x, y, z) => { let v = 0, a = 0; for (let i = -2; i <= 2; i++) for (const k of [-0.6, 0.6]) { const q = lit(x + i * 0.9, y, z + k); v += q[0]; a += q[1]; } return [v / 10, a / 10]; };      // (where many young trees stand close together: single corners in the shade look like the teeth of a comb)
    // what grows or lies on the ground leans with it: on a slope its lower side would hang in the air and show its underside
    for (const [M, L] of world.placer.lists) if (/^(fern|grass|flowers|blueberry|shrub|moss|rock_[abc]|boulder|stump|log_[ab]$)/.test(M.name)) for (const e of L) if (!e.slope) { const q = 0.6, m = e.m, X = clamp((H(e.x + q, e.z) - H(e.x - q, e.z)) / (2 * q), -0.6, 0.6), Z = clamp((H(e.x, e.z + q) - H(e.x, e.z - q)) / (2 * q), -0.6, 0.6); m[4] = X * m[0] + Z * m[8]; m[6] = X * m[2] + Z * m[10]; }
    // The finished light of the trail at its border has a colour (light.json `edge`: for every place sun, red, green, blue of the strip as bytes): the ground beside it goes on in the same one, or the border is a line drawn
    // with a ruler. Files from before know sun and brightness only: there half shade is warm and deep shade blue (`deep`). With U.uEarth deep shade is brown, as on the trail (street.js)
    const E = world.shine?.edge, coded = typeof E?.l === 'string', own = (A) => (coded ? Uint8Array.from(atob(A), (c) => c.charCodeAt(0)) : A), left = E && own(E.l), right = E && own(E.r), w = coded ? 4 : 2, earth = U.uEarth.value, grey = (c) => 0.30 * c[0] + 0.55 * c[1] + 0.15 * c[2], none = [0, 1, 1, 1, 1];
    const rim = (x, z, m = 1) => {                // [share of the border light, sun, light, its red and its blue as compared with grey], the mean over 2m + 1 places of 0.25 m
      const d = z < 0 ? zl - z : z - zr, k = E && d < 1.9 ? (1 - smoothstep(0, 1.9, Math.max(0, d))) * (tail ? 1 - smoothstep(tail.from, tail.from + 12, x) : 1) : 0; if (!k) return none; const A = z < 0 ? left : right, f = Math.round((x - E.x0) / E.dx), n = A.length / w - 1; if (f < 0 || f > n) return none;
      const q = [0, 0, 0, 0]; for (let i = -m; i <= m; i++) { const o = w * Math.min(n, Math.max(0, f + i)); for (let c = 0; c < w; c++) q[c] += A[o + c] / (2 * m + 1); } let s, c;
      if (coded) { s = q[0] / 255; c = [q[1] / 127.5, q[2] / 127.5, q[3] / 127.5]; const g = grey(c), e = earth * (1 - s); c = [lerp(c[0], g * 1.12, e), lerp(c[1], g * 1.02, e), lerp(c[2], g * 0.90, e)]; }
      else { s = q[0] / 100; const h = Math.min(1, 4.5 * s * (1 - s)), t = (1 - s) ** 8 * (1 - earth); c = [1 + 0.12 * h + deep[0] * t, 1 + deep[1] * t, 1 - 0.11 * h + deep[2] * t].map((v) => v * q[1] / 100); }
      const g = Math.max(1e-3, grey(c)); return [k, s, Math.max(dark, g), c[0] / g, c[2] / g];
    };
    if (plants) for (const [M, L] of world.placer.lists) if (M.h < 1.6 && plants.test(M.name)) for (const e of L) { const [k, s] = rim(e.x, e.z, 3), v = lit(e.x, e.y + 0.2, e.z); e.sun = smoothstep(0.05, 0.55, lerp(v[0], s, k)); }
    for (const m of meshes) { const p = m.geometry.attributes.position, c = m.geometry.attributes.vl, h = m.geometry.attributes.vh; for (let i = 0; i < p.count; i++) { const x = p.getX(i), y = p.getY(i), z = p.getZ(i); if (m.material === wall) { const [k, s, l, r, b] = rim(x, zl), [v, ao] = k ? [s, l] : lit(x, y + 0.1, zl); c.setX(i, c.getX(i) * v); c.setZ(i, c.getZ(i) * ao); h.setXY(i, r, b); continue; }      // (the light of the lane's border, and in it its own shape)
      const [v, ao] = (tail && x > tail.from ? mean : lit)(x, y + 0.1, z), n = noise2(x / 1.7, z / 1.7, 71), [k, s, l, r, b] = rim(x, z), g = lerp(c.getZ(i) * ao * (1 + 0.08 * noise2(x / 9, z / 9, 72)), l, k), q = k * l / g; c.setX(i, lerp(clamp01(v < 0.98 ? v + 0.35 * Math.max(0, n) : v), s, k)); c.setZ(i, g); h.setXY(i, lerp(1, r, q), lerp(1, b, q)); c.setW(i, k); } c.needsUpdate = h.needsUpdate = true; }
  };
  return { group, H, shade };
}
