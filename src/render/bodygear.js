// Chest protectors, neck brace, knee and elbow guards and the hip pack (assets/models/gear_body.glb, tools/blender/gear_body.py) on a rider.
//   await wearBody(hero, { rider: 'defne', chest: 'yaris', neck: 'karbon', knee: 'sert', elbow: 'hafif', pack: 'kucuk',
//                          colors: { Chest: [c0, c1, c2, c3], Neck: […], Pads: […], Pack: […] } }, 'assets/')
// chest: hafif yaris zirh retro; neck: karbon; knee: hafif sert uzun; elbow: hafif sert; pack: kucuk; nothing = taken off. colors.Knee / colors.Elbow may
// replace Pads for one of the two. The kit holds every item once per rider, fitted to that rider's clothes. One draw call for the chest protector's
// paint, one for each texture of the small items (every vertex knows its slot) and one for the black trim, if any.
// While gear is worn the clothes are pressed flat below it, a braid (rig.tail) stays on top of it and a rider's own knee pads turn into a dark sleeve; all of
// this is undone when the gear comes off. Call it after the PAINT_ materials of the rider have been painted. A newer call overtakes one that is still loading.
import * as THREE from 'three';
import { loadGLB } from '../core/assets.js';
import { applyPaint } from './paint.js';
import { heroShade } from './hero.js';

const DARK = ['#23272c', '#3a4148', '#8b949c', '#f4f4f0'], IVORY = '#ece9df', SLEEVE = ['#1d2024', '#1d2024', '#2a2e33', '#2a2e33'], SLOTS = ['Neck', 'Knee', 'Elbow', 'Pack'];
const V = () => new THREE.Vector3(), _q = new THREE.Quaternion(), _m = new THREE.Matrix4(), ONE = new THREE.Vector3(1, 1, 1);

// A joint half way between the two bones of a bent limb: it turns half as far as the lower bone, so cups stay on the kneecap and do not shrink
class HalfJoint extends THREE.Object3D {
  constructor(upper, lower, R) { super(); this.isBone = true; this.type = 'Bone'; this.lower = lower; this.rest0 = R[upper].q.clone().invert().multiply(R[lower.name].q); }
  updateMatrix() { this.quaternion.copy(this.lower.quaternion).invert().multiply(_q.copy(this.rest0).slerp(this.lower.quaternion, 0.5)); super.updateMatrix(); }
}

function skeletonOf(rig) {                                             // bones in the order of the kit, bound to the rig's rest pose
  const R = rig.rest, half = {};
  for (const s of ['R', 'L']) for (const [n, up, low] of [['knee', 'thigh', 'shin'], ['elbow', 'upperArm', 'foreArm']]) { const b = rig.bones[low + s], h = new HalfJoint(up + s, b, R); h.name = n + s; h.userData.of = low + s; b.add(h); half[n + s] = h; }
  return { half, get: (names) => new THREE.Skeleton(names.map((n) => half[n] || rig.bones[n]), names.map((n) => { const r = R[half[n] ? half[n].userData.of : n]; return _m.compose(r.p, r.q, ONE).invert().clone(); })) };
}

// Fabric (alpha 0 of the mask) and steel (metal channel) keep their own colours; `slots`: the vertices choose one of four palettes
function trim(m, palettes) {
  const prev = m.onBeforeCompile, key = m.customProgramCacheKey?.() || '';
  m.onBeforeCompile = (s, r) => {
    prev?.call(m, s, r); let f = s.fragmentShader;
    if (palettes) { s.uniforms.uPal = { value: palettes }; s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute float slot; varying float vSlot;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvSlot = slot;');
      f = f.replace('uniform vec3 uC0, uC1, uC2, uC3;', 'uniform vec3 uPal[ 16 ]; varying float vSlot;').replace(/uC([0-3])/g, 'uPal[ pal + $1 ]').replace('vec3 paintCol', 'int pal = int( vSlot + 0.5 ) * 4; vec3 paintCol'); }
    f = f.replace('diffuseColor.rgb *= paintCol;', 'float dyed = texture2D( map, vMapUv ).a; diffuseColor.rgb *= mix( vec3( 0.021, 0.022, 0.025 ), paintCol, dyed );');
    s.fragmentShader = f.replace('#include <metalnessmap_fragment>', '#include <metalnessmap_fragment>\n diffuseColor.rgb = mix( diffuseColor.rgb, vec3( 0.62, 0.63, 0.65 ), metalnessFactor );');
  };
  m.customProgramCacheKey = () => key + '|body' + (palettes ? 4 : ''); m.needsUpdate = true;
}

// Joins primitives [{ g: geometry, slot }] into one skinned mesh
// Places are stored as 16 bit numbers within a box (extras of the geometry): metres again, once, for what is worn
function metres(g) {
  const b = g.userData.box, P = g.attributes.position; if (!b || !P.normalized) return g; const M = new Float32Array(P.count * 3);
  for (let i = 0; i < P.count; i++) { M[i * 3] = b[0] + P.getX(i) * b[3]; M[i * 3 + 1] = b[1] + P.getY(i) * b[3]; M[i * 3 + 2] = b[2] + P.getZ(i) * b[3]; }
  g.setAttribute('position', new THREE.BufferAttribute(M, 3)); g.boundingBox = g.boundingSphere = null; return g;
}

// A plate is stiff: its sides stay on the ribs and do not go out with the arm (they stood off like wings and drew the shirt out with them); what belongs to the collar bone too,
// the straps over the shoulder and the cups on it, keeps following the arm
function stiff(g, names) {
  if (g.userData.stiff) return g; g.userData.stiff = true;
  const J = g.attributes.skinIndex, W = g.attributes.skinWeight, arm = names.map((n) => /^(upperArm|foreArm|elbow)/.test(n)), clav = names.map((n) => n.startsWith('clav'));
  for (let i = 0; i < W.count; i++) {
    let a = 0, c = 0, all = 0, top = -1, best = 0, left = 255; for (let k = 0; k < 4; k++) { const j = J.getComponent(i, k), v = W.getComponent(i, k); all += v; if (arm[j]) a += v; else { if (clav[j]) c += v; if (v > best) { best = v; top = k; } } }
    const keep = Math.min(1, c / (0.19 * all)); if (!a || keep === 1 || top < 0) continue; const grow = (all - a * keep) / (all - a);
    for (let k = 0; k < 4; k++) if (k !== top) { const v = Math.round(W.getComponent(i, k) / all * (arm[J.getComponent(i, k)] ? keep : grow) * 255); left -= v; W.setComponent(i, k, v / 255); }
    W.setComponent(i, top, left / 255);
  }
  return g;
}

function join(list, material, skeleton, name) {
  let nv = 0, ni = 0; for (const { g } of list) { nv += g.attributes.position.count; ni += g.index.count; }
  const A = { position: new Float32Array(nv * 3), normal: new Float32Array(nv * 3), uv: new Float32Array(nv * 2), color: new Uint8Array(nv * 4), skinIndex: new Uint8Array(nv * 4), skinWeight: new Uint8Array(nv * 4) }, slot = new Uint8Array(nv), I = new Uint16Array(ni); let v = 0, k = 0;
  for (const { g, slot: s } of list) { for (const n in A) { const a = g.attributes[n]; if (a.isInterleavedBufferAttribute || (a.normalized && A[n] instanceof Float32Array)) for (let i = 0, o = v * a.itemSize; i < a.count; i++) for (let c = 0; c < a.itemSize; c++) A[n][o++] = a.getComponent(i, c); else A[n].set(a.array, v * a.itemSize); } const x = g.index.array; for (let j = 0; j < x.length; j++) I[k++] = x[j] + v; slot.fill(s, v, v += g.attributes.position.count); }
  const G = new THREE.BufferGeometry(); for (const n in A) G.setAttribute(n, new THREE.BufferAttribute(A[n], n === 'uv' ? 2 : n === 'position' || n === 'normal' ? 3 : 4, n === 'color' || n === 'skinWeight')); G.setAttribute('slot', new THREE.BufferAttribute(slot, 1)); G.setIndex(new THREE.BufferAttribute(I, 1));
  const o = new THREE.SkinnedMesh(G, material); o.name = name; o.bind(skeleton, new THREE.Matrix4()); o.castShadow = o.receiveShadow = true; o.frustumCulled = false; return o;
}

// Walls of vents and turned edges (alpha of the vertex colour 0) do not push or lead the clothes: they look along the body, not away from it
const wall = (C, X, i) => C?.itemSize === 4 && Math.min(C.getW(X[i]), C.getW(X[i + 1]), C.getW(X[i + 2])) < 0.5;

// The shirt under a chest protector goes along with the protector: its vertices take over the bone weights of the plate above them (fading out around its
// edge), so no fold can come through the plates in any pose
async function follow(o, vest, names, fixed, go) {
  const A = raw(o).attributes, P = A.position, N = A.normal, J = A.skinIndex, W = A.skinWeight, nb = o.skeleton.bones.length, nn = names.length, neck = o.skeleton.bones.findIndex((b) => b.name === 'neck'), at = names.map((n) => o.skeleton.bones.findIndex((b) => b.name === n)), I = new Uint8Array(P.count * 4), S = new Uint8Array(P.count * 4);
  const C = 0.075, NEAR = 0.065, FAR = 0.058, grid = new Map(), seen = new Set(), T = [], M = [], a = V(), b = V(), c = V(), n = V(), p = V(), key = (x, y, z, s) => (Math.floor(x / s) + 512) * 1048576 + (Math.floor(y / s) + 512) * 1024 + Math.floor(z / s) + 512;
  for (const { g } of vest) { const Q = g.attributes, X = g.index.array, si = Q.skinIndex, sw = Q.skinWeight;                  // samples of the plates, at most one per 13 mm and direction
    for (let i = 0; i < X.length; i += 3) { if (wall(Q.color, X, i)) continue; a.fromBufferAttribute(Q.position, X[i]); b.fromBufferAttribute(Q.position, X[i + 1]); c.fromBufferAttribute(Q.position, X[i + 2]); n.fromBufferAttribute(Q.normal, X[i]).add(p.fromBufferAttribute(Q.normal, X[i + 1])).add(p.fromBufferAttribute(Q.normal, X[i + 2])).normalize(); const k = Math.min(6, Math.max(1, Math.ceil(Math.max(a.distanceTo(b), b.distanceTo(c), c.distanceTo(a)) / 0.014))), dir = Math.round(n.x) * 9 + Math.round(n.y) * 3 + Math.round(n.z) + 13;
      for (let u = 0; u <= k; u++) for (let v = 0; v <= k - u; v++) { p.copy(a).multiplyScalar(1 - (u + v) / k).addScaledVector(b, u / k).addScaledVector(c, v / k); const once = key(p.x, p.y, p.z, 0.013) * 32 + dir; if (seen.has(once)) continue; seen.add(once); const j = T.push(p.x, p.y, p.z, n.x, n.y, n.z) - 6, h = key(p.x, p.y, p.z, C), m = M.length; (grid.get(h) || grid.set(h, []).get(h)).push(j); for (let q = 0; q < nn; q++) M.push(0);
        for (const [e, f] of [[X[i], 1 - (u + v) / k], [X[i + 1], u / k], [X[i + 2], v / k]]) if (f) for (let q = 0; q < 4; q++) M[m + si.getComponent(e, q)] += f * sw.getComponent(e, q); } } }
  const near0 = [], cells = new Set();                                     // the collar stays where it is, and the shirt beside it goes over softly from the one to the other: else it bunches up below the collar
  for (let i = 0; i < P.count; i++) if (fixed(i)) { const h = key(P.getX(i), P.getY(i), P.getZ(i), 0.014); if (!cells.has(h)) { cells.add(h); near0.push(P.getX(i), P.getY(i), P.getZ(i)); } }
  const beside = (x, y, z) => { let d = 1; for (let k = 0; k < near0.length; k += 3) d = Math.min(d, (x - near0[k]) ** 2 + (y - near0[k + 1]) ** 2 + (z - near0[k + 2]) ** 2); return Math.min(1, Math.max(0, (Math.sqrt(d) - 0.012) / 0.040)); };
  const w = new Float32Array(nb), m = new Float32Array(nn), twin = new Map();
  for (let i = 0; i < P.count; i++) { if (!(i & 255) && !(await go())) return null; const place = Math.round(P.getX(i) * 5e3) * 1e9 + Math.round(P.getY(i) * 5e3) * 4e4 + Math.round(P.getZ(i) * 5e3), t = twin.get(place); if (t !== undefined) { I.copyWithin(i * 4, t * 4, t * 4 + 4); S.copyWithin(i * 4, t * 4, t * 4 + 4); continue; } twin.set(place, i);       // the two sides of a seam stay together
    let sum = 0, near = NEAR * NEAR; w.fill(0); m.fill(0); for (let k = 0; k < 4; k++) w[J.getComponent(i, k)] += W.getComponent(i, k); const x0 = P.getX(i), y0 = P.getY(i), z0 = P.getZ(i), nx = N.getX(i), ny = N.getY(i), nz = N.getZ(i);
    if (!fixed(i)) for (let q = -1; q < 2; q++) for (let r = -1; r < 2; r++) for (let s = -1; s < 2; s++) { const L = grid.get(key(x0 + q * C, y0 + r * C, z0 + s * C, C)); if (L) for (const j of L) { const x = x0 - T[j], y = y0 - T[j + 1], z = z0 - T[j + 2], d = x * T[j + 3] + y * T[j + 4] + z * T[j + 5]; if (d > FAR || d < -0.1) continue; const l = x * x + y * y + z * z - d * d; if (l > NEAR * NEAR || T[j + 3] * nx + T[j + 4] * ny + T[j + 5] * nz < (d < -0.012 ? -0.3 : 0.35)) continue;
      const g = 1 / (l + 2e-5) ** 2; near = Math.min(near, l); sum += g; for (let k = 0, e = j / 6 * nn; k < nn; k++) m[k] += g * M[e + k]; } }
    if (sum > 0) { const f = Math.min(1, (NEAR - Math.sqrt(Math.max(near, 0))) / 0.047), e = beside(x0, y0, z0), g = f * f * (3 - 2 * f) * e * e * (3 - 2 * e) * Math.max(0, 1 - 3 * (w[neck] || 0)); let all = 0; for (let k = 0; k < nn; k++) if (at[k] >= 0) all += m[k]; if (all > 0) { for (let k = 0; k < nb; k++) w[k] *= 1 - g; for (let k = 0; k < nn; k++) if (at[k] >= 0) w[at[k]] += m[k] / all * g; } }
    let left = 255, all = 0; const best = []; for (let k = 0; k < 4; k++) { let e = 0; for (let j = 1; j < nb; j++) if (w[j] > w[e]) e = j; best.push(e, Math.max(0, w[e])); all += Math.max(0, w[e]); w[e] = -1; }
    for (let k = 3; k >= 0; k--) { const v = k ? Math.round(best[k * 2 + 1] / all * 255) : left; left -= v; I[i * 4 + k] = best[k * 2]; S[i * 4 + k] = v; } }
  return [I, S];
}

// Loose clothes are pressed flat under the gear: every garment vertex above or just below a piece of gear moves beneath it (rest pose; the garment gets
// its own copy of the positions, the undo functions are returned). When the leg bends, the trousers fold behind the knee and swell in front of it, so they go deeper there
const CELL = 0.03, ROOM = { Jersey: 0.006, Pads: 0.006, Pants: 0.006, Body: 0.011, Arms: 0.011 }, LAYERS = Object.keys(ROOM);
// An arm has long triangles: where its sleeve was pressed flat (short sleeves below a shoulder cup and its strap) the skin would come through beside the pressed place. There the arm gets
// thinner than the lowest cloth around it, seen from the bone
function sleeves(rig, A, D, id, cloth, fixed) {
  const R = rig.rest, ax = V(), p = V(), STEP = 0.014; for (const s of 'LR') for (const [m, n] of [['upperArm', 'foreArm'], ['foreArm', 'hand']]) {
    const a = R?.[m + s]?.p, b = R?.[n + s]?.p; if (!a || !b) continue; ax.copy(b).sub(a); const len = ax.length(), bins = new Map(), done = new Set(); ax.divideScalar(len);
    for (let i = 0; i < cloth.length; i += 3) { p.set(cloth[i], cloth[i + 1], cloth[i + 2]).sub(a); const t = p.dot(ax); if (t < 0.01 || t > len + 0.03) continue; const r = p.addScaledVector(ax, -t).length(); if (r > 0.13 || r < 0.005) continue; const k = Math.floor(t / STEP); (bins.get(k) || bins.set(k, []).get(k)).push(t, r, p.x / r, p.y / r, p.z / r); }
    for (let i = 0; i < A.count; i++) { const u = id[i]; if (done.has(u)) continue; done.add(u); if (fixed(i)) continue; p.set(A.getX(i) - D[u * 3], A.getY(i) - D[u * 3 + 1], A.getZ(i) - D[u * 3 + 2]).sub(a); const t = p.dot(ax); if (t < 0 || t > len + 0.02) continue; const r = p.addScaledVector(ax, -t).length(); if (r > 0.09 || r < 0.015) continue; p.divideScalar(r); let low = 9;
      for (let j = Math.floor(t / STEP) - 2, e = j + 4; j <= e; j++) { const L = bins.get(j); if (L) for (let h = 0; h < L.length; h += 5) if (L[h + 1] < low && Math.abs(L[h] - t) < 0.028 && p.x * L[h + 2] + p.y * L[h + 3] + p.z * L[h + 4] > 0.64) low = L[h + 1]; }
      if (low > r + 0.002) continue; const d = r - Math.max(0.014, low - 0.007); if (d > 0) { D[u * 3] += p.x * d; D[u * 3 + 1] += p.y * d; D[u * 3 + 2] += p.z * d; } } }
}
// Where the cloth looks without its folds: the flank of a deep fold points sideways or down, but it belongs to the front of the shirt all the same and has to go under the plate with it
function broad(N, I, id, m) {
  let F = new Float32Array(m * 3); const one = (F) => { for (let i = 0; i < F.length; i += 3) { const l = Math.hypot(F[i], F[i + 1], F[i + 2]) || 1; F[i] /= l; F[i + 1] /= l; F[i + 2] /= l; } return F; };
  for (let i = 0; i < N.count; i++) { const u = id[i] * 3; F[u] += N.getX(i); F[u + 1] += N.getY(i); F[u + 2] += N.getZ(i); } one(F);
  for (let r = 0; r < 6; r++) { const S = F.slice(); for (let i = 0; i < I.length; i += 3) for (let c = 0; c < 3; c++) { const u = id[I[i + c]] * 3, w = id[I[i + (c + 1) % 3]] * 3; for (let q = 0; q < 3; q++) { S[u + q] += F[w + q]; S[w + q] += F[u + q]; } } F = one(S); }
  return F;
}
// The dent of a strap runs out softly into the shirt: no point stands higher above its neighbour than cloth can bend (slope), else single triangles stand upright beside the strap and
// catch the light like crumpled paper. What a point needs to stay under the gear it keeps. Only shoulders and sleeves: below `low` the shirt hangs free and would be drawn up over the edge of the plates
async function ease(D, I, id, A, m, low, go, slope = 0.36) {
  const X = new Float32Array(m * 3), E = [], Q = D.slice(), up = (y) => { const t = Math.min(1, Math.max(0, (y - low) / 0.06)); return t * t * (3 - 2 * t); }; for (let i = 0; i < A.count; i++) { const u = id[i] * 3; X[u] = A.getX(i); X[u + 1] = A.getY(i); X[u + 2] = A.getZ(i); }
  for (let i = 0; i < I.length; i += 3) { if (!(i % 1536) && !(await go())) return false; for (let c = 0; c < 3; c++) { const u = id[I[i + c]] * 3, w = id[I[i + (c + 1) % 3]] * 3; if (u >= w || Math.max(X[u + 1], X[w + 1]) <= low) continue;       // every edge inside the net comes once in each direction
    E.push(u, w, slope / Math.max(0.1, up(Math.min(X[u + 1], X[w + 1]))) * Math.hypot(X[u] - X[w], X[u + 1] - X[w + 1], X[u + 2] - X[w + 2])); } }
  const len = (u) => Math.hypot(D[u], D[u + 1], D[u + 2]), keep = (u) => { const q = Math.hypot(Q[u], Q[u + 1], Q[u + 2]); if (q < 1e-5) return; const f = q - (D[u] * Q[u] + D[u + 1] * Q[u + 1] + D[u + 2] * Q[u + 2]) / q; if (f > 0) for (let k = 0; k < 3; k++) D[u + k] += Q[u + k] / q * f; };
  for (let r = 0; r < 14; r++) { if (!(await go())) return false; let any = false; for (let j = 0; j < E.length; j += 3) { let u = E[j], w = E[j + 1], a = len(u), b = len(w); if (a > b) { [u, w] = [w, u]; [a, b] = [b, a]; } const t = b - E[j + 2]; if (t <= a + 2e-4) continue; any = true; for (let k = 0; k < 3; k++) D[u + k] = D[w + k] * t / b; keep(u); } if (!any) break; }
  const S = new Float32Array(m * 3), W = new Uint16Array(m); for (let r = 0; r < 5; r++) { if (!(await go())) return false; S.set(D); W.fill(1); for (let j = 0; j < E.length; j += 3) { const u = E[j], w = E[j + 1]; for (let k = 0; k < 3; k++) { S[u + k] += D[w + k]; S[w + k] += D[u + k]; } W[u / 3]++; W[w / 3]++; } for (let u = 0; u < m; u++) { const f = up(X[u * 3 + 1]); if (f <= 0 || W[u] < 2) continue; for (let k = 0; k < 3; k++) D[u * 3 + k] += (S[u * 3 + k] / W[u] - D[u * 3 + k]) * f; keep(u * 3); } }
  return true;
}
// The light follows the dent: every normal turns as far as the cloth around its point has turned
async function turn(N, I, id, A, D, m, go) {
  const G = [new Float32Array(m * 3), new Float32Array(m * 3)], a = V(), b = V(), c = V(), get = (v, o, k) => { const u = id[v] * 3; o.fromBufferAttribute(A, v); if (k) { o.x -= D[u]; o.y -= D[u + 1]; o.z -= D[u + 2]; } }, out = new Float32Array(N.count * 3), hot = new Uint8Array(m), on = (u) => D[u * 3] || D[u * 3 + 1] || D[u * 3 + 2];
  for (let i = 0; i < I.length; i += 3) { const u = id[I[i]], v = id[I[i + 1]], w = id[I[i + 2]]; if (on(u) || on(v) || on(w)) hot[u] = hot[v] = hot[w] = 1; }
  for (let k = 0; k < 2; k++) { const F = G[k]; for (let i = 0; i < I.length; i += 3) { if (!(i % 1536) && !(await go())) return null; if (!hot[id[I[i]]] && !hot[id[I[i + 1]]] && !hot[id[I[i + 2]]]) continue; get(I[i], a, k); get(I[i + 1], b, k); get(I[i + 2], c, k); b.sub(a); c.sub(a); b.cross(c); for (let q = 0; q < 3; q++) { const u = id[I[i + q]] * 3; F[u] += b.x; F[u + 1] += b.y; F[u + 2] += b.z; } } }
  for (let i = 0; i < N.count; i++) { const u = id[i] * 3; if (!hot[id[i]]) { out[i * 3] = N.getX(i); out[i * 3 + 1] = N.getY(i); out[i * 3 + 2] = N.getZ(i); continue; } a.fromArray(G[0], u).normalize(); b.fromArray(G[1], u).normalize(); c.fromBufferAttribute(N, i); const d = a.dot(b); if (d < 0.99999 && d > -0.2) { const e = (c.x * (a.x + b.x) + c.y * (a.y + b.y) + c.z * (a.z + b.z)) / (1 + d), f = 2 * c.dot(a); c.set(c.x - (a.x + b.x) * e + b.x * f, c.y - (a.y + b.y) * e + b.y * f, c.z - (a.z + b.z) * e + b.z * f).normalize(); } c.toArray(out, i * 3); }
  return out;
}
const PRESSED = new Map(), RAW = new WeakMap(), raw = (o) => RAW.get(o.geometry) || o.geometry;                      // the clothes as they were sewn, also while they are pressed
// Gives back a function that puts the pressed clothes on (and gives back the undo functions), or null when go() says that nobody wants them any more
async function press(rig, list, what, vest, names, go) {
  // Worn before: the clothes are laid out as last time, without calculating (another colour, trying things on and off)
  const cloth = []; rig.root.traverse((o) => { if (o.isSkinnedMesh && o.name in ROOM && o.visible) cloth.push(o); }); const mark = `${what}|${cloth.map((o) => raw(o).uuid).join()}`, known = PRESSED.get(mark), memo = new Map(), lay = (M) => () => cloth.filter((o) => M.has(o.name)).map((o) => put(o, M.get(o.name)));
  const put = (o, B) => { const old = o.geometry, G = new THREE.BufferGeometry(); for (const k in old.attributes) G.setAttribute(k, old.attributes[k]); G.setIndex(old.index); G.userData = old.userData; G.setDrawRange(old.drawRange.start, old.drawRange.count); G.morphAttributes = old.morphAttributes; G.morphTargetsRelative = old.morphTargetsRelative; G.setAttribute('position', new THREE.BufferAttribute(B, 3)); if (B.normal) G.setAttribute('normal', new THREE.BufferAttribute(B.normal, 3)); if (B.skin) { G.setAttribute('skinIndex', new THREE.BufferAttribute(B.skin[0], 4)); G.setAttribute('skinWeight', new THREE.BufferAttribute(B.skin[1], 4, true)); } RAW.set(G, old); o.geometry = G; return () => { if (o.geometry === G) o.geometry = old; G.dispose(); }; };
  if (known) { PRESSED.delete(mark); PRESSED.set(mark, known); return lay(known); }
  const seenAt = new Set(), grid = new Map(), T = [], key = (x, y, z) => (Math.floor(x / CELL) + 512) * 1048576 + (Math.floor(y / CELL) + 512) * 1024 + Math.floor(z / CELL) + 512, a = V(), b = V(), c = V(), n = V(), p = V();
  // At most one sample per 5 mm and direction, however fine the triangles of the gear are
  const fine = (q, m) => { const k = ((Math.floor(q.x / 0.005) + 2048) * 16777216 + (Math.floor(q.y / 0.005) + 2048) * 4096 + Math.floor(q.z / 0.005) + 2048) * 32 + Math.round(m.x) * 9 + Math.round(m.y) * 3 + Math.round(m.z) + 13; if (seenAt.has(k)) return true; seenAt.add(k); return false; };
  for (const { g } of list) { if (!(await go())) return null; const P = g.attributes.position, N = g.attributes.normal, I = g.index.array;                // samples: corners and centres of the outward faces
    for (let i = 0; i < I.length; i += 3) { if (i % 1536 === 1533 && !(await go())) return null; if (wall(g.attributes.color, I, i)) continue; a.fromBufferAttribute(P, I[i]); b.fromBufferAttribute(P, I[i + 1]); c.fromBufferAttribute(P, I[i + 2]); n.fromBufferAttribute(N, I[i]).add(p.fromBufferAttribute(N, I[i + 1])).add(p.fromBufferAttribute(N, I[i + 2])).normalize(); const L = Math.max(a.distanceTo(b), b.distanceTo(c), c.distanceTo(a)), k = Math.min(12, Math.ceil(L / 0.012));
      for (let u = 0; u <= k; u++) for (let v = 0; v <= k - u; v++) { p.copy(a).multiplyScalar(1 - (u + v) / k).addScaledVector(b, u / k).addScaledVector(c, v / k); if (fine(p, n)) continue; const j = T.push(p.x, p.y, p.z, n.x, n.y, n.z) - 6, h = key(p.x, p.y, p.z); (grid.get(h) || grid.set(h, []).get(h)).push(j); } } }
  const knee = rig.rest?.shinR?.p, moved = new Map(), garments = [], key3 = (x, y, z) => Math.round(x * 5e3) * 1e9 + Math.round(y * 5e3) * 4e4 + Math.round(z * 5e3);
  rig.root.traverse((o) => { if (o.isSkinnedMesh && o.name in ROOM && o.visible) garments.push(o); });
  for (const o of garments.sort((x, y) => LAYERS.indexOf(x.name) - LAYERS.indexOf(y.name))) { const base = ROOM[o.name], high = { Jersey: 0.036, Pads: 0.032 }[o.name] || 0.022, loose = o.name === 'Jersey' && vest.length ? (rig.rest?.neck?.p.y ?? 0) - 0.16 : -9, reach = { Jersey: 0.026, Pants: 0.02 }[o.name] || 0.013, old = raw(o), A = old.attributes.position, N = old.attributes.normal, id = new Int32Array(A.count), seen = new Map(), J = old.attributes.skinIndex, fixed = (i) => /^(tail|head)/.test(o.skeleton.bones[J.getX(i)].name), skin = o.name === 'Body' || o.name === 'Arms', wide = skin ? 2 : 1; let hit = false;
    for (let i = 0; i < A.count; i++) { const k = key3(A.getX(i), A.getY(i), A.getZ(i)); let j = seen.get(k); if (j === undefined) seen.set(k, j = seen.size); id[i] = j; }        // vertices that share a place move together
    const m = seen.size, D = new Float32Array(m * 3), done = new Uint8Array(m), wideN = loose > -9 ? broad(N, old.index.array.subarray(0, old.userData.lists?.full[1]), id, m) : null;
    for (let i = 0; i < A.count; i++) { if (!(i & 255) && !(await go())) return null; const u = id[i]; if (done[u]) continue; done[u] = 1; if (fixed(i)) continue; p.fromBufferAttribute(A, i); n.fromBufferAttribute(N, i); if (wideN && p.y < loose) n.fromArray(wideN, u * 3); const room = base + (knee && o.name !== 'Jersey' ? 0.024 * Math.max(0, 1 - Math.max(0, Math.abs(p.y - knee.y) - 0.035) / 0.055) : 0); const over = p.y < loose ? 0.058 : high, agree = p.y < loose ? 0.3 : 0.5; let need = 0, dx = 0, dy = 0, dz = 0;      // a wide shirt below the collar bones is pressed in from further out

      for (let q = -1; q < 2; q++) for (let r = -1; r < 2; r++) for (let s = -1; s < 2; s++) { const L = grid.get(key(p.x + q * CELL, p.y + r * CELL, p.z + s * CELL)); if (L) for (const j of L) {
        const nx = T[j + 3], ny = T[j + 4], nz = T[j + 5]; if (nx * n.x + ny * n.y + nz * n.z < agree) continue; const x = p.x - T[j], y = p.y - T[j + 1], z = p.z - T[j + 2], d = x * nx + y * ny + z * nz, l = Math.sqrt(Math.max(0, x * x + y * y + z * z - d * d)); if (l > reach || d > over * (1 - l / reach) + 0.003 || d + room <= 0) continue;
        const w = 1 - l / reach, e = (d + room) * Math.min(1, w * 2.2); if (e > need) need = e; dx += nx * w; dy += ny * w; dz += nz * w; } }
      const f = need / (Math.hypot(dx, dy, dz) || 1); if (need > 0) { hit = true; D[u * 3] = dx * f; D[u * 3 + 1] = dy * f; D[u * 3 + 2] = dz * f; } }
    if (!hit && !moved.size) continue; const I = old.index.array.subarray(0, old.userData.lists?.full[1]);
    for (let r = 0; r < 3; r++) { const S = new Float32Array(m * 3), W = new Uint16Array(m); for (let i = 0; i < I.length; i += 3) for (let c = 0; c < 3; c++) { const u = id[I[i + c]], w = id[I[i + (c + 1) % 3]]; for (let q = 0; q < 3; q++) { S[u * 3 + q] += D[w * 3 + q]; S[w * 3 + q] += D[u * 3 + q]; } W[u]++; W[w]++; }
      for (let u = 0; u < m; u++) { const k = 1 / (W[u] || 1), x = S[u * 3] * k, y = S[u * 3 + 1] * k, z = S[u * 3 + 2] * k; if (x * x + y * y + z * z > D[u * 3] ** 2 + D[u * 3 + 1] ** 2 + D[u * 3 + 2] ** 2) { D[u * 3] = x; D[u * 3 + 1] = y; D[u * 3 + 2] = z; } } }      // soft transition around the gear
    // A long triangle of the shirt lies across a narrow strap although its corners are beside it: the middle of each triangle and of its long edges is pressed in as well
    if (hit && o.name === 'Jersey') { const spot = (v, o) => { const u = id[v] * 3; o.set(A.getX(v) - D[u], A.getY(v) - D[u + 1], A.getZ(v) - D[u + 2]); }, h = CELL / 2, tri = [a, b, c];
      for (let r = 0; r < 2; r++) for (let i = 0; i < I.length; i += 3) { if (i % 384 === 0 && !(await go())) return null; const ia = id[I[i]] * 3, ib = id[I[i + 1]] * 3, ic = id[I[i + 2]] * 3; if (!(D[ia] || D[ia + 1] || D[ia + 2] || D[ib] || D[ib + 1] || D[ib + 2] || D[ic] || D[ic + 1] || D[ic + 2])) continue; spot(I[i], a); spot(I[i + 1], b); spot(I[i + 2], c); n.copy(b).sub(a).cross(p.copy(c).sub(a)).normalize(); p.fromBufferAttribute(N, I[i]); if (n.dot(p) < 0.35) n.copy(p);        // a triangle that folded over would be pressed outwards
        for (let e = 0; e < 4; e++) { if (e < 3) { const v = tri[e], w = tri[(e + 1) % 3]; if (v.distanceToSquared(w) < 2e-4) continue; p.copy(v).add(w).multiplyScalar(0.5); } else p.copy(a).add(b).add(c).multiplyScalar(1 / 3); let need = 0, dx = 0, dy = 0, dz = 0;
          for (let q = 0; q < 8; q++) { const L = grid.get(key(p.x + (q & 1 ? h : -h), p.y + (q & 2 ? h : -h), p.z + (q & 4 ? h : -h))); if (L) for (const j of L) { const nx = T[j + 3], ny = T[j + 4], nz = T[j + 5]; if (nx * n.x + ny * n.y + nz * n.z < 0.5) continue; const x = p.x - T[j], y = p.y - T[j + 1], z = p.z - T[j + 2], d = x * nx + y * ny + z * nz; if (d > high || d + base * 0.5 <= 0) continue; const l = Math.sqrt(Math.max(0, x * x + y * y + z * z - d * d)) / 0.014; if (l > 1) continue; const w = 1 - l, m = (d + base * 0.5) * Math.min(1, w * 2.2); if (m > need) need = m; dx += nx * w; dy += ny * w; dz += nz * w; } }
          if (need > 0) { const f = need / (Math.hypot(dx, dy, dz) || 1); for (let k = 0; k < 3; k++) if (e === 3 || k === e || k === (e + 1) % 3) { const u = k ? k === 1 ? ib : ic : ia, x = D[u] + dx * f, y = D[u + 1] + dy * f, z = D[u + 2] + dz * f; if (x * x + y * y + z * z > 0.0025) continue; D[u] = x; D[u + 1] = y; D[u + 2] = z; } spot(I[i], a); spot(I[i + 1], b); spot(I[i + 2], c); } } } }
    if (hit && o.name === 'Jersey' && !(await ease(D, I, id, A, m, loose, go))) return null;
    for (let i = 0, last = -1; i < A.count; i++) { if (!(i & 255) && !(await go())) return null; const u = id[i]; if (u <= last || !moved.size) continue; last = u; if (fixed(i)) continue; p.fromBufferAttribute(A, i); let best = D[u * 3] ** 2 + D[u * 3 + 1] ** 2 + D[u * 3 + 2] ** 2, at = null, by = 0;      // what lies under a pressed layer goes down with it
      for (let q = -wide; q <= wide; q++) for (let r = -wide; r <= wide; r++) for (let s = -wide; s <= wide; s++) for (const e of moved.get(key(p.x + q * CELL, p.y + r * CELL, p.z + s * CELL)) || []) { const f = Math.min(1, 1.6 - Math.hypot(p.x - e[0], p.y - e[1], p.z - e[2]) / 0.028 / wide) * (wide > 1 ? 1.4 : 1); if (f <= 0) continue; const l = f * f * (e[3] ** 2 + e[4] ** 2 + e[5] ** 2); if (l > best) { best = l; at = e; by = f; } }
      if (at) { if (wide > 1) by = Math.max(by, Math.min(by, 1) * 0.026 / Math.hypot(at[3], at[4], at[5])); D[u * 3] = at[3] * by; D[u * 3 + 1] = at[4] * by; D[u * 3 + 2] = at[5] * by; } }
    if (skin && memo.has('Jersey')) sleeves(rig, A, D, id, memo.get('Jersey'), fixed);
    for (let i = 0, last = -1; i < A.count; i++) { const u = id[i]; if (u <= last) continue; last = u; const x = D[u * 3], y = D[u * 3 + 1], z = D[u * 3 + 2]; if (x * x + y * y + z * z < 1e-7) continue; p.fromBufferAttribute(A, i); const h = key(p.x, p.y, p.z); (moved.get(h) || moved.set(h, []).get(h)).push([p.x, p.y, p.z, x, y, z]); }
    const B = new Float32Array(A.count * 3); for (let i = 0; i < A.count; i++) { const u = id[i]; B[i * 3] = A.getX(i) - D[u * 3]; B[i * 3 + 1] = A.getY(i) - D[u * 3 + 1]; B[i * 3 + 2] = A.getZ(i) - D[u * 3 + 2]; } if (o.name === 'Jersey') { B.normal = await turn(N, I, id, A, D, m, go); if (!B.normal) return null; } if (o.name === 'Jersey' && vest.length) if (!(B.skin = await follow(o, vest, names, fixed, go))) return null; memo.set(o.name, B); }
  PRESSED.set(mark, memo); if (PRESSED.size > 10) PRESSED.delete(PRESSED.keys().next().value); return lay(memo);
}

// A long braid lies on the back plate and the neck brace instead of running through them: before every step of the rider's own tail simulation its points
// are moved out of the gear (profile of the back along the spine, measured in the rest pose, carried by the chest bone)
function guardTail(rig, list) {
  if (!rig.tail?.length || !list.length) return null; const STEP = 0.02, back = [], own = rig.updateTail, chest = rig.bones.chest, rest = rig.rest.chest, inv = new THREE.Matrix4().compose(rest.p, rest.q, ONE).invert(), M = new THREE.Matrix4(), W = new THREE.Matrix4(), p = V(), o = V(), root = V(), H = V(), GAP = 0.033;
  for (const { g } of list) { const P = g.attributes.position; for (let i = 0; i < P.count; i++) { if (Math.abs(P.getZ(i)) > 0.07 || P.getX(i) > rest.p.x) continue; const k = Math.floor(P.getY(i) / STEP); for (const j of [k - 1, k, k + 1]) back[j] = Math.min(back[j] ?? 0, P.getX(i)); } }
  rig.updateTail = function (dt, wind) {
    if (this.tailReady) { chest.updateWorldMatrix(true, false); W.multiplyMatrices(chest.matrixWorld, inv); M.copy(W).invert(); root.setFromMatrixPosition(this.tail[0].matrixWorld);
      for (let k = 0; k < 3; k++) this.tl.forEach((t, i) => { const from = i ? this.tl[i - 1].p : root, L = this.rest[this.tail[i].name].len; if (k) { o.copy(t.p); p.copy(t.p).sub(from).setLength(L).add(from); t.o.add(p).sub(o); t.p.copy(p); }
        p.copy(t.p).applyMatrix4(M); let x = back[Math.floor(p.y / STEP)] ?? 0; if (i) { H.copy(from).applyMatrix4(M); for (const y of [0.3, 0.65]) x = Math.min(x, back[Math.floor((H.y + (p.y - H.y) * y) / STEP)] ?? 0); }
        if (x === 0 || Math.abs(p.z) > 0.15 || p.x < x - GAP) return; p.x = x - GAP; t.p.copy(p.applyMatrix4(W)); t.o.applyMatrix4(M).setX(x - GAP).applyMatrix4(W); }); }
    own.call(this, dt, wind);
  };
  return () => { delete rig.updateTail; };
}

export async function wearBody(hero, { rider = hero.rider || 'kaan', chest, neck, knee, elbow, pack, colors = {} } = {}, base = 'assets/') {
  const rig = hero.rig, turn = hero._bodyTurn = (hero._bodyTurn || 0) + 1, any = chest || neck || knee || elbow || pack, S = hero.world?.stage?.pics && hero.world.stage, kit = any && (await loadGLB(`${base}models/gear_body.glb`, !!S)).scene;
  const find = (item) => kit.getObjectByName(`${item}__${rider}`) || kit.getObjectByName(`${item}__kaan`), want = []; if (chest) want.push(['chest_' + chest, -1]); if (neck) want.push([`neck_${neck}${chest ? '_over' : ''}`, 0]); for (const s of ['R', 'L']) { if (knee) want.push([`knee_${knee}_${s}`, 1]); if (elbow) want.push([`elbow_${elbow}_${s}`, 2]); } if (pack) want.push(['pack_' + pack, 3]);
  if (kit && S) await S.put('hero', want.map((w) => find(w[0])));       // the pictures of what is worn, before anything is taken off
  if (hero._bodyTurn !== turn) return null;                            // another call came in while the file was loading
  const big = [], small = [], black = [], src = {}, take = (item, slot) => { const o = find(item); if (!o) { console.warn('bodygear: no ' + item); return; } o.traverse((m) => { if (!m.isMesh) return; const b = m.material.name === 'M_Black', L = b ? black : slot < 0 ? big : small; L.push({ g: slot < 0 ? stiff(metres(m.geometry), kit.userData.bones) : metres(m.geometry), slot: Math.max(slot, 0), mat: m.material, vest: slot < 0 }); src[b ? 'black' : slot < 0 ? 'big' : 'small'] = m.material; }); };
  for (const w of want) take(...w);
  // The clothes are pressed while the old gear is still on, with a moment for the page every now and then (it is the longest calculation of the game: the workshop stood still for it)
  // A piece of work: 24 ms, or as long as the picture between two pieces takes, so that the new guard is never more than about twice as late
  let at = performance.now(), piece = 24; const go = async () => { const t = performance.now(); if (t - at > piece) { await new Promise((ok) => setTimeout(ok)); at = performance.now(); piece = Math.min(100, Math.max(24, at - t)); } return hero._bodyTurn === turn; };
  const lay = kit && (await press(rig, [...big, ...small, ...black], want.map((w) => w[0]).join(), [...big, ...black.filter((e) => e.vest)], kit.userData.bones, go)); if (kit && !lay) return null;
  hero._bodyGear?.(); hero._bodyGear = null;
  const shirt = []; rig.root.traverse((o) => { if (o.name === 'Jersey') shirt.push({ g: o.geometry }); });       // measured before the clothes are pressed flat
  if (!kit) { hero._bodyGear = guardTail(rig, shirt); return null; }
  // a rider whose own knee guards are part of the leg keeps them as a dark sleeve, pressed flat under the new ones
  const back = [];
  if (knee) rig.root.traverse((o) => { if (!o.isMesh || o.name !== 'Pads' || o.material.name !== 'PAINT_Pads') return; const u = applyPaint(o.material).userData.paint, was = SLEEVE.map((_, i) => u['c' + i].value.clone()), dark = new THREE.Color(SLEEVE[0]);
    applyPaint(o.material, SLEEVE); back.push(() => { if (u.c0.value.equals(dark)) applyPaint(o.material, was); }); });

  // Shells and straps show their inside where they stand off the leg (seen from behind one looks into the top of a guard on a bent knee); their shadow stays the same
  const J = skeletonOf(rig), skeleton = J.get(kit.userData.bones), out = [], own = (m, name) => { const c = m.clone(); c.name = name; c.userData = {}; c.side = THREE.DoubleSide; c.shadowSide = THREE.BackSide; return c; }, col = (n) => colors[n] || (n === 'Knee' || n === 'Elbow' ? colors.Pads : null) || DARK;
  if (big.length) { const c = col('Chest'), m = own(src.big, 'PAINT_Chest'); applyPaint(m, chest === 'retro' ? [IVORY, c[0], c[1], c[2]] : c); trim(m, null); out.push(join(big, m, skeleton, 'ChestGear')); }
  const pal = SLOTS.flatMap((n) => col(n).map((c) => new THREE.Color(c))), kinds = new Map(); for (const e of small) (kinds.get(e.mat) || kinds.set(e.mat, []).get(e.mat)).push(e);
  for (const [k, L] of kinds) { const m = own(k, 'M_BodyGear'); applyPaint(m); m.userData.pal = pal; trim(m, pal); out.push(join(L, m, skeleton, 'BodyGear')); }
  if (black.length) out.push(join(black, own(src.black, 'M_Black'), skeleton, 'BodyTrim'));
  const holder = new THREE.Group(); holder.name = 'Bodygear'; holder.add(...out); rig.root.add(holder); heroShade(holder); back.push(...lay());
  back.push(guardTail(rig, [...shirt, ...big, ...(neck ? small.filter((e) => e.slot === 0) : [])]) || (() => {}));
  hero._bodyGear = () => { holder.removeFromParent(); for (const o of out) { o.geometry.dispose(); setTimeout(() => o.material.dispose(), 1500); /* later: the next gear takes over the finished shaders */ } skeleton.dispose(); for (const h of Object.values(J.half)) h.removeFromParent(); back.forEach((f) => f()); }; return holder;
}
