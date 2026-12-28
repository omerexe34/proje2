// Chest protectors, neck brace, knee and elbow guards and the hip pack (assets/models/gear_body.glb, tools/blender/gear_body.py) on a rider.
//   await wearBody(hero, { rider: 'defne', chest: 'yaris', neck: 'karbon', knee: 'sert', elbow: 'hafif', pack: 'kucuk',
//                          colors: { Chest: [c0, c1, c2, c3], Neck: […], Pads: […], Pack: […] } }, 'assets/')
// chest: hafif yaris zirh retro; neck: karbon; knee: hafif sert uzun; elbow: hafif sert; pack: kucuk; nothing = taken off. colors.Knee / colors.Elbow may
// replace Pads for one of the two. The kit holds every item once per rider, fitted to that rider's clothes. One draw call for the chest protector's
// paint, one for each texture of the small items (every vertex knows its slot) and one for the black trim, if any.
// While gear is worn the clothes are pressed flat below plates and end inside the rims of knee and elbow guards, a braid (rig.tail) stays on top of it and a rider's own knee pads are taken off; all
// of this is undone when the gear comes off. Call it after the PAINT_ materials of the rider have been painted. A newer call overtakes one that is still loading.
import * as THREE from 'three';
import { loadGLB } from '../core/assets.js';
import { applyPaint } from './paint.js';
import { heroShade } from './hero.js';

const DARK = ['#23272c', '#3a4148', '#8b949c', '#f4f4f0'], IVORY = '#ece9df', SLOTS = ['Neck', 'Knee', 'Elbow', 'Pack'];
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

function join(list, material, skeleton, name) {
  let nv = 0, ni = 0; for (const { g } of list) { nv += g.attributes.position.count; ni += g.index.count; }
  const A = { position: new Float32Array(nv * 3), normal: new Float32Array(nv * 3), uv: new Float32Array(nv * 2), color: new Uint8Array(nv * 4), skinIndex: new Uint8Array(nv * 4), skinWeight: new Uint8Array(nv * 4) }, slot = new Uint8Array(nv), I = new Uint16Array(ni); let v = 0, k = 0;
  for (const { g, slot: s } of list) { for (const n in A) { const a = g.attributes[n]; if (a.isInterleavedBufferAttribute || (a.normalized && A[n] instanceof Float32Array)) for (let i = 0, o = v * a.itemSize; i < a.count; i++) for (let c = 0; c < a.itemSize; c++) A[n][o++] = a.getComponent(i, c); else A[n].set(a.array, v * a.itemSize); } const x = g.index.array; for (let j = 0; j < x.length; j++) I[k++] = x[j] + v; slot.fill(s, v, v += g.attributes.position.count); }
  const G = new THREE.BufferGeometry(); if (list.some((e) => e.was)) { const as = { position: new Float32Array(nv * 3), normal: new Float32Array(nv * 3) }; let o = 0; for (const e of list) { const g = e.was || e.g, n = g.attributes.position.count; for (const k in as) { const a = g.attributes[k]; for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) as[k][(o + i) * 3 + c] = a.getComponent(i, c); } o += n; } G.userData.lighter = { as: { position: new THREE.BufferAttribute(as.position, 3), normal: new THREE.BufferAttribute(as.normal, 3) } }; }      // (lists.js: the light version is worked out from the bands as they were made, so it is the same for all clothes and ready in simple.bin)
  for (const n in A) G.setAttribute(n, new THREE.BufferAttribute(A[n], n === 'uv' ? 2 : n === 'position' || n === 'normal' ? 3 : 4, n === 'color' || n === 'skinWeight')); G.setAttribute('slot', new THREE.BufferAttribute(slot, 1)); G.setIndex(new THREE.BufferAttribute(I, 1));
  const o = new THREE.SkinnedMesh(G, material); o.name = name; o.bind(skeleton, new THREE.Matrix4()); o.castShadow = o.receiveShadow = true; o.frustumCulled = false; return o;
}

// Walls of vents and turned edges (alpha of the vertex colour 0) do not push or lead the clothes: they look along the body, not away from it
const wall = (C, X, i) => C?.itemSize === 4 && Math.min(C.getW(X[i]), C.getW(X[i + 1]), C.getW(X[i + 2])) < 0.5;

// The shirt under a chest protector goes along with the protector: its vertices take over the bone weights of the plate above them (fading out around its
// edge), so no fold can come through the plates in any pose
async function follow(o, vest, names, fixed, go, band, D, id) {
  const A = raw(o).attributes, P = A.position, N = A.normal, J = A.skinIndex, W = A.skinWeight, nb = o.skeleton.bones.length, nn = names.length, neck = o.skeleton.bones.findIndex((b) => b.name === 'neck'), at = names.map((n) => o.skeleton.bones.findIndex((b) => b.name === n)), I = new Uint8Array(P.count * 4), S = new Uint8Array(P.count * 4);
  const NEAR = 0.11, C = NEAR, grid = new Map(), seen = new Set(), T = [], M = [], a = V(), b = V(), c = V(), n = V(), p = V(), key = (x, y, z, s) => (Math.floor(x / s) + 512) * 1048576 + (Math.floor(y / s) + 512) * 1024 + Math.floor(z / s) + 512;
  for (const { g } of vest) { const own = band?.get(g), Q = g.attributes, X = g.index.array, si = Q.skinIndex, sw = Q.skinWeight;                  // samples of the plates, at most one per 13 mm and direction
    for (let i = 0; i < X.length; i += 3) { if (own?.[X[i]] || wall(Q.color, X, i)) continue; a.fromBufferAttribute(Q.position, X[i]); b.fromBufferAttribute(Q.position, X[i + 1]); c.fromBufferAttribute(Q.position, X[i + 2]); n.fromBufferAttribute(Q.normal, X[i]).add(p.fromBufferAttribute(Q.normal, X[i + 1])).add(p.fromBufferAttribute(Q.normal, X[i + 2])).normalize(); const k = Math.min(6, Math.max(1, Math.ceil(Math.max(a.distanceTo(b), b.distanceTo(c), c.distanceTo(a)) / 0.014))), dir = Math.round(n.x) * 9 + Math.round(n.y) * 3 + Math.round(n.z) + 13;
      for (let u = 0; u <= k; u++) for (let v = 0; v <= k - u; v++) { p.copy(a).multiplyScalar(1 - (u + v) / k).addScaledVector(b, u / k).addScaledVector(c, v / k); const once = key(p.x, p.y, p.z, 0.013) * 32 + dir; if (seen.has(once)) continue; seen.add(once); const j = T.push(p.x, p.y, p.z, n.x, n.y, n.z) - 6, h = key(p.x, p.y, p.z, C), m = M.length; (grid.get(h) || grid.set(h, []).get(h)).push(j); for (let q = 0; q < nn; q++) M.push(0);
        for (const [e, f] of [[X[i], 1 - (u + v) / k], [X[i + 1], u / k], [X[i + 2], v / k]]) if (f) for (let q = 0; q < 4; q++) M[m + si.getComponent(e, q)] += f * sw.getComponent(e, q); } } }
  if (!(await go())) return null; const near0 = [], cells = new Set();                                     // the collar stays where it is, and the shirt beside it goes over softly from the one to the other: else it bunches up below the collar
  for (let i = 0; i < P.count; i++) if (fixed(i)) { const h = key(P.getX(i), P.getY(i), P.getZ(i), 0.014); if (!cells.has(h)) { cells.add(h); near0.push(P.getX(i), P.getY(i), P.getZ(i)); } }
  const beside = (x, y, z) => { let d = 1; for (let k = 0; k < near0.length; k += 3) d = Math.min(d, (x - near0[k]) ** 2 + (y - near0[k + 1]) ** 2 + (z - near0[k + 2]) ** 2); return Math.min(1, Math.max(0, (Math.sqrt(d) - 0.012) / 0.040)); };
  const w = new Float32Array(nb), m = new Float32Array(nn), one = new Int32Array(P.count), all4 = new Float32Array(P.count * nb), led = new Float32Array(P.count), twin = new Map(), limb = o.skeleton.bones.map((b) => /^(upperArm|foreArm|hand)/.test(b.name)), own = names.map((n) => /^(upperArm|foreArm|hand)/.test(n));      // (a shoulder cup sits on the arm: there the sleeve goes with it)
  for (let i = 0; i < P.count; i++) { if (!(i & 63) && !(await go())) return null; const place = Math.round(P.getX(i) * 5e3) * 1e9 + Math.round(P.getY(i) * 5e3) * 4e4 + Math.round(P.getZ(i) * 5e3), t = twin.get(place); one[i] = t ?? i; if (t !== undefined) continue; twin.set(place, i);       // the two sides of a seam stay together
    let sum = 0, near = NEAR * NEAR, best = -1; w.fill(0); m.fill(0); for (let k = 0; k < 4; k++) w[J.getComponent(i, k)] += W.getComponent(i, k); const u = id[i] * 3, x0 = P.getX(i) - D[u], y0 = P.getY(i) - D[u + 1], z0 = P.getZ(i) - D[u + 2]; let arm = 0; for (let k = 0; k < nb; k++) if (limb[k]) arm += w[k];
    if (!fixed(i)) for (let q = -1; q < 2; q++) for (let r = -1; r < 2; r++) for (let s = -1; s < 2; s++) { const L = grid.get(key(x0 + q * C, y0 + r * C, z0 + s * C, C)); if (L) for (const j of L) { const x = x0 - T[j], y = y0 - T[j + 1], z = z0 - T[j + 2], l = x * x + y * y + z * z; if (l > NEAR * NEAR) continue;
      const g = 1 / (l + 2e-5) ** 2; if (l < near) { near = l; best = j; } sum += g; for (let k = 0, e = j / 6 * nn; k < nn; k++) m[k] += g * M[e + k]; } }
    if (sum > 0) { let cup = 0; for (let k = 0, e = best / 6 * nn; k < nn; k++) if (own[k]) cup += M[e + k]; const deep = (x0 - T[best]) * T[best + 3] + (y0 - T[best + 1]) * T[best + 4] + (z0 - T[best + 2]) * T[best + 5], o = Math.sqrt(near), f = Math.min(1, (NEAR - o) / 0.085), e = beside(x0, y0, z0), g = f * f * (3 - 2 * f) * e * e * (3 - 2 * e) * Math.max(0, 1 - 3 * (w[neck] || 0)) * (1 - arm * (1 - Math.min(1, cup * 1.5)) * (1 - Math.min(1, Math.max(0, (0.032 - o) / 0.020)) * (1 - Math.min(1, Math.max(0, deep) / 0.010)))); let all = 0; for (let k = 0; k < nn; k++) if (at[k] >= 0) all += m[k]; if (all > 0) { led[i] = g; for (let k = 0; k < nb; k++) w[k] *= 1 - g; for (let k = 0; k < nn; k++) if (at[k] >= 0) w[at[k]] += m[k] / all * g; } }
    all4.set(w, i * nb); }
  // Of two neighbours at a seam one lies in its groove and one on its edge: the one went along with the plate and the other did not, and the seam of the shoulder stood in small teeth. Around the edge of
  // the plates the shares are evened out among neighbours; what lies right below a plate keeps the bones of the plate
  const X = raw(o).index.array, end = raw(o).userData.lists?.full[1] ?? X.length, near4 = [], hot = new Uint8Array(P.count); for (let i = 0; i < end; i += 3) { if (!(i % 3072) && !(await go())) return null; const T = [one[X[i]], one[X[i + 1]], one[X[i + 2]]]; if (!T.some((v) => led[v] > 0.02) || !T.some((v) => led[v] < 0.97)) continue; for (let c = 0; c < 3; c++) { const a = T[c], b = T[(c + 1) % 3]; if ((P.getX(a) - P.getX(b)) ** 2 + (P.getY(a) - P.getY(b)) ** 2 + (P.getZ(a) - P.getZ(b)) ** 2 < 4e-4) near4.push(a, b); if (led[T[c]] < 0.97 && !fixed(T[c])) hot[T[c]] = 1; } }
  for (let r = 0; r < 4; r++) { if (!(await go())) return null; const sum = new Map(); for (let j = 0; j < near4.length; j += 2) for (const [a, b] of [[near4[j], near4[j + 1]], [near4[j + 1], near4[j]]]) { if (!hot[a]) continue; let q = sum.get(a); if (!q) sum.set(a, q = new Float32Array(nb + 1)); q[nb]++; for (let k = 0; k < nb; k++) q[k] += all4[b * nb + k]; } for (const [a, q] of sum) for (let k = 0; k < nb; k++) all4[a * nb + k] += (q[k] / q[nb] - all4[a * nb + k]) * 0.6; }
  for (let i = 0; i < P.count; i++) { if (!(i & 1023) && !(await go())) return null; const t = one[i]; if (t === i) pack4(all4.slice(i * nb, i * nb + nb), I, S, i); else { I.copyWithin(i * 4, t * 4, t * 4 + 4); S.copyWithin(i * 4, t * 4, t * 4 + 4); } }
  return [I, S];
}

// Loose clothes are pressed flat under the gear: every garment vertex above or just below a piece of gear moves beneath it (rest pose; the garment gets
// its own copy of the positions, the undo functions are returned)
const CELL = 0.03, ROOM = { Jersey: 0.006, Pads: 0.006, Pants: 0.006, Body: 0.011, Arms: 0.011 }, LAYERS = Object.keys(ROOM);
// An arm has long triangles: where its sleeve was pressed flat (short sleeves below a shoulder cup and its strap) the skin would come through beside the pressed place. There the arm gets
// thinner than the lowest cloth around it, seen from the bone; only there (the rest of the sleeve hangs as it was sewn, and the arm fills it), and it runs out softly along the arm: through the wide opening
// of a short sleeve one saw it end in a broken step
function sleeves(rig, A, D, id, I, cloth, was, fixed) {
  const R = rig.rest, ax = V(), p = V(), STEP = 0.014, thin = new Map(); for (const s of 'LR') for (const [m, n] of [['upperArm', 'foreArm'], ['foreArm', 'hand']]) {
    const a = R?.[m + s]?.p, b = R?.[n + s]?.p; if (!a || !b) continue; ax.copy(b).sub(a); const len = ax.length(), bins = new Map(), done = new Set(); ax.divideScalar(len);
    for (let i = 0; i < cloth.length; i += 3) { if (Math.abs(cloth[i] - was.getX(i / 3)) + Math.abs(cloth[i + 1] - was.getY(i / 3)) + Math.abs(cloth[i + 2] - was.getZ(i / 3)) < 0.002) continue; p.set(cloth[i], cloth[i + 1], cloth[i + 2]).sub(a); const t = p.dot(ax); if (t < 0.01 || t > len + 0.03) continue; const r = p.addScaledVector(ax, -t).length(); if (r > 0.13 || r < 0.005) continue; const k = Math.floor(t / STEP); (bins.get(k) || bins.set(k, []).get(k)).push(t, r, p.x / r, p.y / r, p.z / r); }
    for (let i = 0; i < A.count; i++) { const u = id[i]; if (done.has(u)) continue; done.add(u); if (fixed(i)) continue; p.set(A.getX(i) - D[u * 3], A.getY(i) - D[u * 3 + 1], A.getZ(i) - D[u * 3 + 2]).sub(a); const t = p.dot(ax); if (t < 0 || t > len + 0.02) continue; const r = p.addScaledVector(ax, -t).length(); if (r > 0.09 || r < 0.015) continue; p.divideScalar(r); let low = 9;
      for (let j = Math.floor(t / STEP) - 2, e = j + 4; j <= e; j++) { const L = bins.get(j); if (L) for (let h = 0; h < L.length; h += 5) if (L[h + 1] < low && Math.abs(L[h] - t) < 0.028 && p.x * L[h + 2] + p.y * L[h + 3] + p.z * L[h + 4] > 0.64) low = L[h + 1]; }
      thin.set(u, [low > r + 0.002 ? 0 : Math.max(0, r - Math.max(0.014, low - 0.007)), p.x, p.y, p.z, r, i]); } }
  const E = []; for (let i = 0; i < I.length; i += 3) for (let c = 0; c < 3; c++) { const v = I[i + c], w = I[i + (c + 1) % 3], x = thin.get(id[v]), y = thin.get(id[w]); if (x && y && x !== y) E.push([x, y, 0.32 * Math.hypot(A.getX(v) - A.getX(w), A.getY(v) - A.getY(w), A.getZ(v) - A.getZ(w))]); }
  for (let r = 0; r < 16; r++) { let any = false; for (const [x, y, s] of E) { const t = Math.max(x[0], y[0]) - s, o = x[0] < y[0] ? x : y; if (t > o[0] + 2e-4 && o[4] - t > 0.013) { o[0] = t; any = true; } } if (!any) break; }
  for (const [u, [d, x, y, z]] of thin) if (d > 0) { D[u * 3] += x * d; D[u * 3 + 1] += y * d; D[u * 3 + 2] += z * d; }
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
async function ease(D, I, id, A, m, low, go, M, slope = 0.36) {
  const X = new Float32Array(m * 3), E = [], Q = D.slice(), up = (y) => { const t = Math.min(1, Math.max(0, (y - low) / 0.06)); return t * t * (3 - 2 * t); }; for (let i = 0; i < A.count; i++) { const u = id[i] * 3; X[u] = A.getX(i); X[u + 1] = A.getY(i); X[u + 2] = A.getZ(i); }
  for (let i = 0; i < I.length; i += 3) { if (!(i % 1536) && !(await go())) return false; for (let c = 0; c < 3; c++) { const u = id[I[i + c]] * 3, w = id[I[i + (c + 1) % 3]] * 3; if (u >= w || Math.max(X[u + 1], X[w + 1]) <= low) continue;       // every edge inside the net comes once in each direction
    E.push(u, w, slope / Math.max(0.1, up(Math.min(X[u + 1], X[w + 1]))) * Math.hypot(X[u] - X[w], X[u + 1] - X[w + 1], X[u + 2] - X[w + 2])); } }
  const len = (u) => Math.hypot(D[u], D[u + 1], D[u + 2]), keep = (u) => { const q = Math.hypot(Q[u], Q[u + 1], Q[u + 2]); if (q < 1e-5) return; const f = q - (D[u] * Q[u] + D[u + 1] * Q[u + 1] + D[u + 2] * Q[u + 2]) / q; if (f > 0) for (let k = 0; k < 3; k++) D[u + k] += Q[u + k] / q * f; }, roof = (u) => { const t = M[u / 3], l = len(u); if (t >= 0 && l > t) { const f = Math.max(t, Math.min(l, Math.hypot(Q[u], Q[u + 1], Q[u + 2]))) / l; for (let k = 0; k < 3; k++) D[u + k] *= f; } };
  for (let r = 0; r < 14; r++) { if (!(await go())) return false; let any = false; for (let j = 0; j < E.length; j += 3) { let u = E[j], w = E[j + 1], a = len(u), b = len(w); if (a > b) { [u, w] = [w, u]; [a, b] = [b, a]; } const t = b - E[j + 2]; if (t <= a + 2e-4) continue; any = true; if (M[u / 3] >= 0 && t > M[u / 3] && a >= M[u / 3] - 1e-4) continue; for (let k = 0; k < 3; k++) D[u + k] = D[w + k] * t / b; keep(u); roof(u); } if (!any) break; }
  const S = new Float32Array(m * 3), W = new Uint16Array(m); for (let r = 0; r < 5; r++) { if (!(await go())) return false; S.set(D); W.fill(1); for (let j = 0; j < E.length; j += 3) { const u = E[j], w = E[j + 1]; for (let k = 0; k < 3; k++) { S[u + k] += D[w + k]; S[w + k] += D[u + k]; } W[u / 3]++; W[w / 3]++; } for (let u = 0; u < m; u++) { const f = up(X[u * 3 + 1]); if (f <= 0 || W[u] < 2) continue; for (let k = 0; k < 3; k++) D[u * 3 + k] += (S[u * 3 + k] / W[u] - D[u * 3 + k]) * f; keep(u * 3); roof(u * 3); } }
  return true;
}
// Below the plates the shirt hangs on from what is pressed under them: a wide shirt goes in by 5 cm under the lower edge, and its hem, a hand further down, did not go with it: it stood off the belly in torn
// points. The way in runs out softly down to the hem, level (the turned edge of a plate would draw the hem up), and never further than the trousers below leave room for
async function hang(D, I, id, A, m, low, under, go, slope = 0.30) {
  const X = new Float32Array(m * 3), E = [], H = new Float32Array(m), top = new Float32Array(m).fill(-1), C = 0.03, grid = new Map(), key = (x, y, z) => (Math.floor(x / C) + 512) * 1048576 + (Math.floor(y / C) + 512) * 1024 + Math.floor(z / C) + 512; for (let i = 0; i < A.count; i++) { const u = id[i] * 3; X[u] = A.getX(i); X[u + 1] = A.getY(i); X[u + 2] = A.getZ(i); }
  for (const P of under) for (let i = 0; i < P.count; i++) { const y = P.getY(i); if (y > low + 0.06) continue; const h = key(P.getX(i), y, P.getZ(i)); (grid.get(h) || grid.set(h, []).get(h)).push(P.getX(i), y, P.getZ(i)); }
  const most = (u) => { if (top[u] >= 0) return top[u]; const x = X[u * 3], y = X[u * 3 + 1], z = X[u * 3 + 2], n = Math.floor(0.09 / C); let d = 0.09 * 0.09; for (let q = -n; q <= n; q++) for (let r = -1; r < 2; r++) for (let s = -n; s <= n; s++) { const L = grid.get(key(x + q * C, y + r * C, z + s * C)); if (L) for (let k = 0; k < L.length; k += 3) d = Math.min(d, (x - L[k]) ** 2 + (y - L[k + 1]) ** 2 + (z - L[k + 2]) ** 2); } return top[u] = Math.max(0, Math.sqrt(d) - 0.012); };
  for (let i = 0; i < I.length; i += 3) for (let c = 0; c < 3; c++) { const u = id[I[i + c]], w = id[I[i + (c + 1) % 3]], a = u * 3, b = w * 3; if (u !== w && Math.min(X[a + 1], X[b + 1]) < low) E.push(u, w, slope * Math.hypot(X[a] - X[b], X[a + 1] - X[b + 1], X[a + 2] - X[b + 2])); } if (!(await go())) return false;
  for (let u = 0; u < m; u++) H[u] = Math.hypot(D[u * 3], D[u * 3 + 2]);
  for (let r = 0; r < 24; r++) { if (!(await go())) return false; let any = false; for (let j = 0; j < E.length; j += 3) { let u = E[j], w = E[j + 1]; if (H[u] > H[w]) [u, w] = [w, u]; let t = H[w] - E[j + 2]; if (t <= H[u] + 3e-4 || X[u * 3 + 1] >= low) continue; t = Math.min(t, most(u)); if (t <= H[u] + 3e-4) continue; any = true; const f = t / H[w]; D[u * 3] = D[w * 3] * f; D[u * 3 + 2] = D[w * 3 + 2] * f; H[u] = t; } if (!any) break; }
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
// Knee and elbow guards are sleeves pulled over the limb: what lies between their two rims nobody sees. So cloth and skin are not pressed flat below them (the dent ran on beyond the rims, the guard
// stood open like a bucket and the arm above it shrank to a stick) but end inside them: every point in there goes to the nearer rim, 3 mm into it and just below its edge, and takes over the bones of
// the rim, so that both move as one in every pose; triangles that lie wholly inside are left out. Outside, wide cloth comes down to the rim in a soft bulge and skin is squeezed a little.
const RING = 48, LIMB = { 1: ['thigh', 'shin', 'foot'], 2: ['upperArm', 'foreArm', 'hand'] };
// The two ends of a guard: the bone they sit on (u) and all round it how far from the joint they are (v), how wide (r) and which bones carry them (w)
function rims(rig, { g, slot, side }, names) {
  const [far, mid, end] = LIMB[slot].map((n) => rig.rest[n + side].p), P = g.attributes.position, C = g.attributes.color, J = g.attributes.skinIndex, W = g.attributes.skinWeight, q = V(), nb = names.length, turn = Math.PI * 2;
  const ends = [far, end].map((p) => {
    const u = V().copy(p).sub(mid).normalize(), e = V().set(1, 0, 0), f = V(); e.addScaledVector(u, -e.dot(u)).normalize(); f.crossVectors(u, e); const all = []; let top = -9;
    for (let i = 0; i < P.count; i++) { if (C && C.getW(i) < 0.5) continue; q.fromBufferAttribute(P, i).sub(mid); const v = q.dot(u); if (v < 0) continue; top = Math.max(top, v); q.addScaledVector(u, -v); all.push([(Math.atan2(q.dot(f), q.dot(e)) + turn) % turn, v, q.length(), i]); }
    const best = []; for (const a of all) if (a[1] > top - 0.008) { const k = Math.floor(a[0] / turn * RING) % RING, b = best[k]; if (!b || a[1] > b[1] + 0.004 || (a[1] > b[1] - 0.004 && a[2] > b[2])) best[k] = a; }
    const L = best.filter(Boolean), v = new Float32Array(RING), r = new Float32Array(RING), w = new Float32Array(RING * nb); if (L.length < 6) return null;
    for (let k = 0; k < RING; k++) {
      const a = k / RING * turn; let j = L.findIndex((x) => x[0] > a); const n = L.length, y = L[j < 0 ? 0 : j], x = L[j < 0 ? n - 1 : (j + n - 1) % n], gap = (y[0] - x[0] + turn) % turn || turn, t = ((a - x[0] + turn) % turn) / gap; v[k] = x[1] + (y[1] - x[1]) * t; r[k] = x[2] + (y[2] - x[2]) * t;
      for (const [z, s] of [[x, 1 - t], [y, t]]) for (let c = 0; c < 4; c++) { const b = names[J.getComponent(z[3], c)], h = W.getComponent(z[3], c) * s, m = /^(knee|elbow)/.test(b) ? [LIMB[slot][0] + side, LIMB[slot][1] + side] : [b]; for (const o of m) { const i = names.indexOf(o); if (i >= 0) w[k * nb + i] += h / m.length; } }
    }
    for (let k = 0; k < RING; k++) { let all = 0; for (let i = 0; i < nb; i++) all += w[k * nb + i]; for (let i = 0; i < nb; i++) w[k * nb + i] /= all || 1; }
    return { u, e, f, v, r, w };
  });
  return ends[0] && ends[1] ? { slot, side, at: mid, ends, bones: LIMB[slot].map((n) => n + side) } : null;
}
// Lays one garment into the guards: changes D (what is taken away from the places A), gives back which points are inside and which rim they go along with
function tuck(o, guards, A, id, m, D, J, W) {
  const bones = o.skeleton.bones.map((b) => b.name), cloth = o.name === 'Pants' || o.name === 'Jersey', T = { inside: new Uint8Array(m), rim: new Uint8Array(m), at: new Float32Array(m), by: new Float32Array(m), end: new Uint8Array(m), over: new Float32Array(m), deep: new Float32Array(m), ends: [null, ...guards.flatMap((G) => G.ends)], any: false }, q = V(), n = V(), done = new Uint8Array(m), near = [];
  for (const G of guards) { const own = bones.map((b) => G.bones.includes(b)), first = 1 + 2 * guards.indexOf(G); done.fill(0);
    for (let i = 0; i < A.count; i++) {
      const u = id[i]; if (done[u]) continue; done[u] = 1; q.set(A.getX(i) - D[u * 3], A.getY(i) - D[u * 3 + 1], A.getZ(i) - D[u * 3 + 2]).sub(G.at); if (q.lengthSq() > 0.25) continue; let s = 0; for (let k = 0; k < 4; k++) if (own[J.getComponent(i, k)]) s += W.getComponent(i, k); if (s < 0.4) continue;
      const a = q.dot(G.ends[0].u), b = q.dot(G.ends[1].u), E = G.ends[a > b ? 0 : 1], O = G.ends[a > b ? 1 : 0], v = Math.max(a, b); T.end[u] = first + (a > b ? 0 : 1); T.over[u] = (Math.atan2(q.dot(O.f), q.dot(O.e)) / (Math.PI * 2) + 1) % 1 * RING; n.copy(q).addScaledVector(E.u, -v); const r = n.length(); if (r > 0.2 || r < 1e-4) continue; const c = (Math.atan2(n.dot(E.f), n.dot(E.e)) / (Math.PI * 2) + 1) % 1 * RING, k = Math.floor(c) % RING, l = (k + 1) % RING, t = c - Math.floor(c), end = E.v[k] + (E.v[l] - E.v[k]) * t, x = v - end;
      if (x < 0.13) near.push([u, E, c, r, x, E.r[k] + (E.r[l] - E.r[k]) * t, v, n.x / r, n.y / r, n.z / r]); } }
  // a short sleeve that ends above the guard stays as it hangs; one that reaches into it is cloth like any other, and the skin lies deeper there
  if (o.name === 'Jersey') for (const G of guards) for (const E of G.ends) { const hit = new Set(); for (const p of near) if (p[1] === E && p[4] < -0.008) hit.add(Math.floor(p[2] / 4)); E.sleeve = hit.size > 7; }
  for (const [u, E, c, r, x, R, v, nx, ny, nz] of near) {
    if (o.name === 'Jersey' && !E.sleeve) { const d = r - (R - 0.0012); if (x < 0.003 && d > 0) { D[u * 3] += nx * d; D[u * 3 + 1] += ny * d; D[u * 3 + 2] += nz * d; T.any = true; } continue; }
    const deep = cloth ? 0.002 : o.name === 'Shoes' ? 0.006 : E.sleeve ? 0.006 : 0.0026, to = R - deep; if (o.name === 'Shoes' && x > 0) continue; let go = 0, up = 0;
    if (x < 0.002) { T.inside[u] = 1; T.deep[u] = -x; go = r - to; up = -0.003 - x; T.by[u] = 1; }
    else { const wide = Math.abs(r - to), X = cloth ? Math.min(0.1, 0.034 + 1.25 * wide) : 0.024; if (x < X) go = (r - to) * (1 - x / X) ** (cloth ? 2.1 : 1.8); const t = Math.min(1, x / (cloth ? 0.075 : 0.04)); T.by[u] = Math.max(T.by[u], 1 - t * t * (3 - 2 * t)); }
    if (!T.by[u] && !go) continue; T.any = true; T.rim[u] = T.end[u]; T.at[u] = c; D[u * 3] += nx * go - E.u.x * up; D[u * 3 + 1] += ny * go - E.u.y * up; D[u * 3 + 2] += nz * go - E.u.z * up;
  }
  return T.any ? T : null;
}
// The index without what is hidden inside the guards, for every list of the garment (lists.js), and the bones of the points at the rims. The long triangles of the light lists reach over half a guard:
// a corner outside the upper rim, the others gathered at the lower one. Drawn like that they cut straight through the crook of a bent arm (Deniz: a strip of skin on the pad, a splinter beside it), so
// such a triangle ends at the rim on its own side: its other corners become points that were gathered there, at the same place of the ring; one with corners outside both rims ends at each of them.
function cutOut(old, id, T) {
  const X = old.index.array, U = old.attributes.uv, L = old.userData.lists, part = L ? Object.entries(L) : [['full', [0, X.length]]], out = [], to = {}, rings = [], known = new Map();
  const side = (u, w) => T.end[u] || 1 + 2 * ((T.end[w] - 1) >> 1);                                       // a point whose bones belong to the trunk lies beyond the end next to the trunk
  const gathered = (i, e) => {                                                                             // the point at the rim e that takes the place of the corner i
    const u = id[i]; if (T.inside[u] && T.rim[u] === e) return i; const key = i * 16 + e; if (known.has(key)) return known.get(key);
    if (!rings[e]) { rings[e] = []; for (let k = 0; k < id.length; k++) if (T.inside[id[k]] && T.rim[id[k]] === e) rings[e].push(k); }
    let best = -1, low = 1e9; for (const k of rings[e]) { const v = id[k], a = Math.abs(T.at[v] - T.over[u]), c = Math.min(a, RING - a) + T.deep[v] * 40 + (U && Math.hypot(U.getX(k) - U.getX(i), U.getY(k) - U.getY(i)) > 0.2 ? 6 : 0); if (c < low) { low = c; best = k; } }
    known.set(key, best); return best; };
  for (const [name, [s, c]] of part) { const from = out.length;
    for (let i = s; i < s + c; i += 3) { const p = [X[i], X[i + 1], X[i + 2]], u = p.map((k) => id[k]), free = u.filter((k) => !T.inside[k]); if (!free.length) continue; const some = u.find((k) => T.end[k]); if (some === undefined) { out.push(...p); continue; }
      const ends = new Set(free.map((k) => side(k, some))); if (free.length === 3 && (ends.size < 2 || !free.every((k) => T.end[k]) || new Set(free.map((k) => (T.end[k] - 1) >> 1)).size > 1)) { out.push(...p); continue; }
      for (const e of ends) { const t = p.map((k, j) => (!T.inside[u[j]] && side(u[j], some) === e ? k : gathered(k, e))); if (!t.includes(-1) && t[0] !== t[1] && t[1] !== t[2] && t[2] !== t[0]) out.push(...t); } }
    to[name] = [from, out.length - from]; }
  return { index: X.constructor.from(out), lists: L ? to : null, full: to.full };
}
function carried(o, names, id, T, J, W, nv) {
  const bones = o.skeleton.bones.map((b) => b.name), at = names.map((n) => bones.indexOf(n)), nn = names.length, I = new Uint8Array(nv * 4), S = new Uint8Array(nv * 4), w = new Float32Array(bones.length);
  for (let i = 0; i < nv; i++) { const u = id[i], g = T.by[u]; if (!g) { let left = 255, top = 0; for (let k = 0; k < 4; k++) { const v = Math.round(W.getComponent(i, k) * 255); I[i * 4 + k] = J.getComponent(i, k); S[i * 4 + k] = v; left -= v; if (v > S[i * 4 + top]) top = k; } S[i * 4 + top] += left; continue; }      // (together exactly 1: with 254/255 a point stays 1.2 m behind the rider at 300 m)
    w.fill(0); for (let k = 0; k < 4; k++) w[J.getComponent(i, k)] += W.getComponent(i, k) * (1 - g); const E = T.ends[T.rim[u]], c = T.at[u], a = Math.floor(c) % RING, b = (a + 1) % RING, t = c - Math.floor(c); for (let k = 0; k < nn; k++) if (at[k] >= 0) w[at[k]] += (E.w[a * nn + k] * (1 - t) + E.w[b * nn + k] * t) * g;
    let left = 255, all = 0; const best = []; for (let k = 0; k < 4; k++) { let e = 0; for (let j = 1; j < w.length; j++) if (w[j] > w[e]) e = j; best.push(e, Math.max(0, w[e])); all += Math.max(0, w[e]); w[e] = -1; } for (let k = 3; k >= 0; k--) { const v = k ? Math.round(best[k * 2 + 1] / all * 255) : left; left -= v; I[i * 4 + k] = best[k * 2]; S[i * 4 + k] = v; } }
  return [I, S];
}
// A belt and the elastic straps over the ribs are bands, no plates: they lie on the shirt as it hangs under the plates, all the way round, draw it in a little and move with it. The kit cannot know
// that shirt (it is pressed only here, and the clothes change), so a band stood off the ribs like a hoop and the belt dived into the front of the shirt and ended there in a cut-off tip. Around the
// upright axis of the trunk, in steps of 3 degrees and for the lower and the upper half of the band: where is its outside now (`was`), where should it be (`now`), between which heights does it lie (`y`)
const TURN = 120, STEP3 = Math.PI * 2 / TURN, soft = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const angle = (x, z) => ((Math.atan2(z, x) / STEP3) + TURN) % TURN, turned = (a, b) => { const d = Math.abs(a - b) % TURN; return Math.min(d, TURN - d); };
function bandsOf(list) {
  const out = []; for (const e of list) { const belt = e.slot === 3 && !e.vest; if (!(belt || e.vest) || e.mat.name === 'M_Black') continue;
    const P = e.g.attributes.position, X = e.g.index.array, n = P.count, at = new Int32Array(n), seen = new Map(), top = (i) => { while (at[i] !== i) i = at[i] = at[at[i]]; return i; }, box = new Map();
    for (let i = 0; i < n; i++) { const k = Math.round(P.getX(i) * 2e4) * 1e10 + Math.round(P.getY(i) * 2e4) * 3e5 + Math.round(P.getZ(i) * 2e4), q = seen.get(k); at[i] = q ?? i; if (q === undefined) seen.set(k, i); }
    for (let i = 0; i < X.length; i += 3) { const a = top(X[i]); at[top(X[i + 1])] = a; at[top(X[i + 2])] = a; }
    for (let i = 0; i < n; i++) { const r = top(i); let b = box.get(r); if (!b) box.set(r, b = { pts: [], lo: [9, 9, 9], hi: [-9, -9, -9] }); b.pts.push(i); for (let c = 0; c < 3; c++) { const v = P.getComponent(i, c); if (v < b.lo[c]) b.lo[c] = v; if (v > b.hi[c]) b.hi[c] = v; } }
    const L = [...box.values()], long = ({ lo, hi }) => (belt ? lo[0] < -0.1 && hi[0] > 0.1 && lo[2] < -0.1 && hi[2] > 0.1 && hi[1] - lo[1] < 0.17 : lo[2] * hi[2] > 0 && Math.min(Math.abs(lo[2]), Math.abs(hi[2])) > 0.085 && hi[0] - lo[0] > 0.12 && hi[1] - lo[1] < 0.075);
    for (const b of L) if (long(b)) { const mask = new Uint8Array(n); for (const i of b.pts) mask[i] = 1;                  // what hangs on the band goes with it: the ladder of a strap; pouch and bottle of the belt
      out.push({ e, belt, mask, pts: b.pts, more: L.filter((q) => q !== b && (belt || (q.pts.length < 200 && q.lo[2] * b.lo[2] > 0 && q.lo[1] > b.lo[1] - 0.012 && q.hi[1] < b.hi[1] + 0.012 && q.lo[0] > b.lo[0] && q.hi[0] < b.hi[0]))) }); } }
  return out;
}
// Fills the gaps of a ring of numbers and smooths it
function evened(v, has, rounds) {
  for (let row = 0; row < 2; row++) for (let k = 0; k < TURN; k++) if (!has[k * 2 + row]) { let a = 1, b = 1; while (a < TURN && !has[((k + TURN - a) % TURN) * 2 + row]) a++; while (b < TURN && !has[((k + b) % TURN) * 2 + row]) b++; if (a >= TURN) continue; const x = v[((k + TURN - a) % TURN) * 2 + row], y = v[((k + b) % TURN) * 2 + row]; v[k * 2 + row] = (x * b + y * a) / (a + b); }
  for (let r = 0; r < rounds; r++) { const o = v.slice(); for (let i = 0; i < v.length; i++) v[i] = o[i] / 2 + (o[(i + 2) % v.length] + o[(i + v.length - 2) % v.length]) / 4; } return v;
}
const armShare = (o, g) => { const limb = o.skeleton.bones.map((q) => /^(upperArm|foreArm|hand)/.test(q.name)), J = g.attributes.skinIndex, Q = g.attributes.skinWeight, arm = new Float32Array(J.count); for (let i = 0; i < J.count; i++) for (let k = 0; k < 4; k++) if (limb[J.getComponent(i, k)]) arm[i] += Q.getComponent(i, k); return arm; };
const HOLD = 0.0045, THICK = 0.0032;                                      // so far a band is pressed into the folds of the shirt; so thick it is
function layBand(b, A, D, id, X, arm) {
  const P = b.e.g.attributes.position, N = b.e.g.attributes.normal, F = b.e.g.index.array, rows = TURN * 2, bin = Array.from({ length: TURN }, () => []), lo = new Float32Array(TURN).fill(9), hi = new Float32Array(TURN).fill(-9), at = (i) => { const x = P.getX(i), z = P.getZ(i); return [angle(x, z), P.getY(i), Math.hypot(x, z), (N.getX(i) * x + N.getZ(i) * z) / (Math.hypot(x, z) || 1)]; };
  const span = [TURN, 0], first = angle(P.getX(b.pts[0]), P.getZ(b.pts[0])), from = (a) => ((a - first + TURN * 1.5) % TURN) - TURN / 2; for (const i of b.pts) { const t = from(at(i)[0]); span[0] = Math.min(span[0], t); span[1] = Math.max(span[1], t); }
  // every triangle of the band that looks the way its place of the band looks (not its turned edges): the mean of its distance in four rows; of the cloth, without sleeves, the outermost place in the same rows
  const face = [], look = new Float32Array(TURN * 2); for (let i = 0; i < F.length; i += 3) { if (!b.mask[F[i]]) continue; const p = [at(F[i]), at(F[i + 1]), at(F[i + 2])], q0 = V().fromBufferAttribute(P, F[i]), q1 = V().fromBufferAttribute(P, F[i + 1]).sub(q0), q2 = V().fromBufferAttribute(P, F[i + 2]).sub(q0), m = q1.cross(q2).normalize(), out = (m.x * q0.x + m.z * q0.z) / (p[0][2] || 1), up = m.y; if (out < 0.4) continue; const w = Math.abs((from(p[1][0]) - from(p[0][0])) * (p[2][1] - p[0][1]) - (from(p[2][0]) - from(p[0][0])) * (p[1][1] - p[0][1])), k = Math.floor(p[0][0]); if (!(w < 9)) continue; look[k * 2] += out * w; look[k * 2 + 1] += up * w; face.push([p, out, up, k]); }
  const near = (t, t0) => (t - t0 > TURN / 2 ? t - TURN : t0 - t > TURN / 2 ? t + TURN : t), rowsOf = (add) => (p, n) => { for (let u = 0; u <= n; u++) for (let v = 0; v <= n - u; v++) { const f = [1 - (u + v) / n, u / n, v / n], t0 = p[0][0]; add(Math.floor((t0 * f[0] + near(p[1][0], t0) * f[1] + near(p[2][0], t0) * f[2] + TURN) % TURN), p[0][1] * f[0] + p[1][1] * f[1] + p[2][1] * f[2], p[0][2] * f[0] + p[1][2] * f[1] + p[2][2] * f[2]); } };
  const put = rowsOf((k, h, r) => { lo[k] = Math.min(lo[k], h); hi[k] = Math.max(hi[k], h); bin[k].push(h, r); }); for (const [p, out, up, k] of face) { let x = 0, z = 0; for (let d = -3; d <= 3; d++) { const q = ((k + d + TURN) % TURN) * 2; x += look[q]; z += look[q + 1]; } if ((out * x + up * z) / (Math.hypot(x, z) * Math.hypot(out, up) || 1) < 0.93) continue; const t0 = p[0][0]; put(p, Math.min(24, Math.ceil(Math.max(Math.abs(near(p[1][0], t0) - t0), Math.abs(near(p[2][0], t0) - t0), 1) * 3))); }
  const was = new Float32Array(rows), now = new Float32Array(rows), y = new Float32Array(rows), has = new Uint8Array(rows), got = new Uint8Array(rows);
  const fit = (V, C, k, to, ok, most) => { let n = 0, a = 0, x = 0, xx = 0, ax = 0; for (let q = 0; q < 4; q++) if (C[k * 4 + q]) { const f = q / 4 + 0.125, v = V[k * 4 + q]; n++; a += v; x += f; xx += f * f; ax += v * f; } if (n < 3) return; const m = (n * ax - a * x) / (n * xx - x * x), c = (a - m * x) / n - (most ? Math.abs(m) * 0.1 : 0); to[k * 2] = c + m / 4; to[k * 2 + 1] = c + m * 0.75; ok[k * 2] = ok[k * 2 + 1] = 1; };
  { const V = new Float32Array(TURN * 4), C = new Float32Array(TURN * 4); for (let k = 0; k < TURN; k++) { const S = bin[k], g = turned(k + 0.5, 0); if (hi[k] - lo[k] < 0.012 || (b.belt && (g < 4.4 || (g > 6.6 && g < 10)))) continue; for (let i = 0; i < S.length; i += 2) { const q = k * 4 + Math.min(3, Math.floor((S[i] - lo[k]) / (hi[k] - lo[k]) * 4)); C[q]++; V[q] += S[i + 1]; } for (let q = k * 4; q < k * 4 + 4; q++) V[q] /= C[q] || 1; fit(V, C, k, was, has); if (has[k * 2]) { y[k * 2] = lo[k]; y[k * 2 + 1] = hi[k]; } } }      // (buckle and keepers of the belt stand higher than the webbing)
  if (!has.some(Boolean)) return null; evened(was, has, 3); evened(y, has, 3); let low = 9, high = -9; for (let k = 0; k < rows; k++) { low = Math.min(low, y[k]); high = Math.max(high, y[k]); }
  const spot = (v) => { const u = id[v] * 3, x = A.getX(v) - D[u], z = A.getZ(v) - D[u + 2]; return [angle(x, z), A.getY(v) - D[u + 1], Math.hypot(x, z)]; }, most4 = new Float32Array(TURN * 4), seen4 = new Uint8Array(TURN * 4);
  const most = rowsOf((k, h, r) => { const q = Math.floor((h - y[k * 2]) / (y[k * 2 + 1] - y[k * 2]) * 4); if (q < 0 || q > 3) return; if (r > most4[k * 4 + q]) { most4[k * 4 + q] = r; seen4[k * 4 + q] = 1; } });
  for (let i = 0; i < X.length; i += 3) { if (arm[X[i]] > 0.5 || arm[X[i + 1]] > 0.5 || arm[X[i + 2]] > 0.5) continue; const p = [spot(X[i]), spot(X[i + 1]), spot(X[i + 2])]; if (Math.max(p[0][1], p[1][1], p[2][1]) < low || Math.min(p[0][1], p[1][1], p[2][1]) > high) continue; if (Math.abs(near(p[1][0], p[0][0]) - p[0][0]) < 9 && Math.abs(near(p[2][0], p[0][0]) - p[0][0]) < 9) most(p, 4); }
  for (let k = 0; k < TURN; k++) fit(most4, seen4, k, now, got, true); if (!got.some(Boolean)) return null; evened(now, got, 6);
  const ends = b.belt ? null : span, on = (a) => { if (!ends) return 1; const t = from(a), e = 0.028 / 0.19 / STEP3; return soft(ends[0] + 1, ends[0] + 1 + e, t) * soft(ends[1] - 1, ends[1] - 1 - e, t); };      // a strap is sewn to the plates: there it stays as it is
  const line = (v, a, h, wide) => { const k = Math.floor(a), t = a - k, l = ((k + TURN - (t < 0.5 ? 1 : 0)) % TURN) * 2, m = ((l / 2 + 1) % TURN) * 2, f = t < 0.5 ? t + 0.5 : t - 0.5, c = (o) => v[l + o] * (1 - f) + v[m + o] * f, y0 = y[l] * (1 - f) + y[m] * f, y1 = y[l + 1] * (1 - f) + y[m + 1] * f, g = (Math.min(y1 + wide, Math.max(y0 - wide, h)) - y0) / Math.max(0.01, y1 - y0); return c(0) + (c(1) - c(0)) * Math.min(1.6, Math.max(-0.6, (g - 0.25) * 2)); };
  const stiff = (a) => { const g = turned(a, 0); return !b.belt || g >= 7 ? a : ((a < TURN / 2 ? 1 : -1) * Math.max(0, g - 3.4) * 7 / 3.6 + TURN) % TURN; }, shift = (a, h) => { const e = stiff(a); return Math.min(0.05, Math.max(-0.03, line(now, e, h, 0.004) - HOLD + THICK - line(was, e, h, 0.004))) * on(a); };
  return { on, span, at, stiff, shift, low, high, edges: (a) => { const k = Math.floor(a) % TURN, w = b.wing[k]; return [Math.min(y[k * 2], w[0]), Math.max(y[k * 2 + 1], w[1])]; }, below: (a, h) => line(was, a, h, 0.004) + shift(a, h) - THICK - (b.belt ? 0.0035 : 0.0065) };      // (the light version of a strap is cut straight across the round of the ribs, up to 6 mm deep; its turned edges reach further down than that)
}
// The shirt under a band lies right below it, folds and hollows alike, and runs out softly beside it
async function drawIn(L, A, N, D, id, arm, fixed, go) {
  const done = new Set(), out = new Map(); for (let i = 0; i < A.count; i++) { if (!(i & 511) && !(await go())) return null; const u = id[i]; if (done.has(u)) continue; done.add(u); if (arm[i] > 0.5 || fixed(i)) continue; const x = A.getX(i) - D[u * 3], h = A.getY(i) - D[u * 3 + 1], z = A.getZ(i) - D[u * 3 + 2], r = Math.hypot(x, z); if (r < 0.05 || r > 0.4) continue; const a = angle(x, z);
    for (const l of L) { const [y0, y1] = l.edges(a), e = Math.max(y0 - h, h - y1, 0), w = l.on(a); if (e > 0.08 || !w) continue; const to = l.below(a, h), outer = (N.getX(i) * x + N.getZ(i) * z) / r > 0.05, d = r - to; if (d < -0.03 || d > 0.08) continue;
      const share = w * (1 - soft(l.b.belt ? 0.016 : 0.011, l.b.belt ? 0.072 : 0.058, e)); if (share > (out.get(u)?.[1] || 0)) out.set(u, [l, share, a]); const by = outer && d > -0.013 ? d : Math.max(0, d + 0.001); if (!by) continue; const f = w * (1 - soft(0.007, 0.03 + 1.5 * Math.abs(by), e)); if (!f) continue; D[u * 3] += x / r * by * f; D[u * 3 + 2] += z / r * by * f; } }
  return out;
}
const pack4 = (w, I, S, i) => { let left = 255, all = 0; const best = []; for (let k = 0; k < 4; k++) { let e = 0; for (let j = 1; j < w.length; j++) if (w[j] > w[e]) e = j; best.push(e, Math.max(0, w[e])); all += Math.max(0, w[e]); w[e] = -1; } for (let k = 3; k >= 0; k--) { const v = k ? Math.round(best[k * 2 + 1] / (all || 1) * 255) : left; left -= v; I[i * 4 + k] = best[k * 2]; S[i * 4 + k] = v; } };
// The long triangles of the shirt's light version (lists.js) lie across a band although their corners are beside it: these corners go in as far as the middle needs it
async function level(L, A, D, id, X, arm, go) {
  for (let round = 0; round < 2; round++) { const need = new Map(); for (let i = 0; i < X.length; i += 3) { if (!(i % 768) && !(await go())) return false; const T = [X[i], X[i + 1], X[i + 2]]; if (T.some((v) => arm[v] > 0.5)) continue; const p = T.map((v) => { const u = id[v] * 3; return [A.getX(v) - D[u], A.getY(v) - D[u + 1], A.getZ(v) - D[u + 2]]; });
      for (const l of L) { if (Math.max(p[0][1], p[1][1], p[2][1]) < l.low || Math.min(p[0][1], p[1][1], p[2][1]) > l.high) continue; for (let u = 0; u < 6; u++) for (let v = 0; v < 6 - u; v++) { const f = [1 - (u + v) / 5, u / 5, v / 5], [x, h, z] = [0, 1, 2].map((c) => p[0][c] * f[0] + p[1][c] * f[1] + p[2][c] * f[2]), a = angle(x, z), [y0, y1] = l.edges(a); if (h < y0 - 0.002 || h > y1 + 0.002 || l.on(a) < 0.5) continue; const d = Math.hypot(x, z) - l.below(a, h) - 0.0015; if (d <= 0 || d > 0.03) continue; for (let c = 0; c < 3; c++) if (f[c] > 0.15) need.set(id[T[c]], [Math.max(need.get(id[T[c]])?.[0] || 0, d), T[c]]); } } }
    for (const [u, [d, v]] of need) { const x = A.getX(v) - D[u * 3], z = A.getZ(v) - D[u * 3 + 2], g = Math.min(d, 0.016) / (Math.hypot(x, z) || 1); D[u * 3] += x * g; D[u * 3 + 2] += z * g; } if (!need.size) break; }
  return true;
}
// Both get the same shares of the bones: what the shirt has on the average all round the band. So they stay together in every pose. Changes the shares of the shirt, gives back the fitted gear
const WING = (t) => soft(11, 16, turned(t, TURN / 2)), hung = (l, q, i) => { const c = [0, 1, 2].map((k) => (q.lo[k] + q.hi[k]) / 2), a = angle(c[0], c[2]), [t, h] = l.at(i), belt = l.b.belt && turned(a, TURN / 2) < 9; return belt ? [t, h, WING(t), null, WING(t)] : [a, c[1], l.on(a), [c[0], c[2]], 1]; };      // the pouch lies on the back as it was made, its wings go over to the belt; bottle and ladder are stiff and keep to the place where they hang: angle, height, share of the band's bones, direction, share of its way
function slid(l, i, a, h, way, part = 1) { const P = l.b.e.g.attributes.position, x = way ? way[0] : P.getX(i), z = way ? way[1] : P.getZ(i), s = l.shift(a, h) * part, e = l.stiff(a); if (e !== a) return [Math.cos(e * STEP3) * s, Math.sin(e * STEP3) * s]; const r = s / (Math.hypot(x, z) || 1); return [x * r, z * r]; }
async function bindBands(o, L, over, id, skin, names, go) {
  const bones = o.skeleton.bones.map((b) => b.name), nb = bones.length, to = names.map((n) => bones.indexOf(n)), [I, S] = skin, w = new Float32Array(nb), made = new Map(), count = I.length / 4, limb = bones.map((b) => /^(upperArm|foreArm|hand)/.test(b));
  for (const l of L) { l.w = new Float32Array(TURN * nb); l.sum = new Float32Array(TURN); }
  for (let i = 0; i < count; i++) { const q = over.get(id[i]); if (!q || q[1] < 0.9) continue; const k = Math.floor(q[2]), l = q[0]; l.sum[k]++; for (let c = 0; c < 4; c++) if (l.b.belt || !limb[I[i * 4 + c]]) l.w[k * nb + I[i * 4 + c]] += S[i * 4 + c] / 255; }      // (a strap over the ribs stays there when the arm goes up, and holds the shirt)
  for (const l of L) { const v = new Float32Array(TURN * nb); for (let k = 0; k < TURN; k++) { let all = 0; const wide = l.b.belt ? 50 : 14; for (let d = -14; d <= 14; d++) { const j = (k + d + TURN) % TURN, g = Math.exp(-d * d / wide); if (!l.sum[j]) continue; all += g; for (let c = 0; c < nb; c++) v[k * nb + c] += l.w[j * nb + c] / l.sum[j] * g; } l.sum[k] = -all; all = 0; for (let c = 0; c < nb; c++) all += v[k * nb + c]; for (let c = 0; c < nb; c++) v[k * nb + c] /= all || 1; } l.w = v; l.ok = (k) => l.sum[k] < 0; if (!(await go())) return null; }
  const share = (l, a, c) => { const k = Math.floor(a), t = a - k, x = (k + TURN - (t < 0.5 ? 1 : 0)) % TURN, y = (x + 1) % TURN, f = t < 0.5 ? t + 0.5 : t - 0.5; return l.ok(x) ? (l.ok(y) ? l.w[x * nb + c] * (1 - f) + l.w[y * nb + c] * f : l.w[x * nb + c]) : l.w[y * nb + c]; }, there = (l, a) => { const k = Math.floor(a), t = a - k, x = (k + TURN - (t < 0.5 ? 1 : 0)) % TURN; return l.ok(x) || l.ok((x + 1) % TURN); };
  for (let i = 0; i < count; i++) { if (!(i & 1023) && !(await go())) return null; const q = over.get(id[i]); if (!q || !there(q[0], q[2])) continue; w.fill(0); for (let c = 0; c < 4; c++) w[I[i * 4 + c]] += S[i * 4 + c] / 255 * (1 - q[1]); for (let c = 0, e = q[0].stiff(q[2]); c < nb; c++) w[c] += share(q[0], e, c) * q[1]; pack4(w, I, S, i); }
  for (const l of L) { if (!(await go())) return null; const { b } = l, g = b.e.g, P = g.attributes.position, si = g.attributes.skinIndex, sw = g.attributes.skinWeight, n = P.count; let M = made.get(g); if (!M) { made.set(g, M = { P: new Float32Array(n * 3), D: new Float32Array(n * 3), J: new Uint8Array(n * 4), W: new Uint8Array(n * 4) }); for (let i = 0; i < n; i++) { for (let c = 0; c < 3; c++) M.P[i * 3 + c] = P.getComponent(i, c); for (let c = 0; c < 4; c++) { M.J[i * 4 + c] = si.getComponent(i, c); M.W[i * 4 + c] = Math.round(sw.getComponent(i, c) * 255); } } }
    const m = new Float32Array(names.length), set = (i, a, h, k, way, part) => { const [x, z] = slid(l, i, a, h, way, part); M.D[i * 3] = -x; M.D[i * 3 + 2] = -z; M.P[i * 3] = P.getX(i) + x; M.P[i * 3 + 2] = P.getZ(i) + z; if (!k || !there(l, a)) return; m.fill(0); for (let c = 0; c < 4; c++) m[si.getComponent(i, c)] += sw.getComponent(i, c) * (1 - k); for (let c = 0; c < m.length; c++) if (to[c] >= 0) m[c] += share(l, l.stiff(a), to[c]) * k; pack4(m, M.J, M.W, i); };
    for (const i of b.pts) { const [a, h] = l.at(i); set(i, a, h, l.on(a)); } for (const q of b.more) for (const i of q.pts) set(i, ...hung(l, q, i)); }
  for (const [g, M] of made) { const n = g.attributes.position.count, seen = new Map(), same = new Int32Array(n), P = g.attributes.position; for (let i = 0; i < n; i++) { const k = Math.round(P.getX(i) * 2e4) * 1e10 + Math.round(P.getY(i) * 2e4) * 3e5 + Math.round(P.getZ(i) * 2e4); let j = seen.get(k); if (j === undefined) seen.set(k, j = seen.size); same[i] = j; }
    const D = new Float32Array(seen.size * 3); for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) D[same[i] * 3 + c] = M.D[i * 3 + c]; const N = await turn(g.attributes.normal, g.index.array, same, P, D, seen.size, go); if (!N) return null;
    const G = new THREE.BufferGeometry(); for (const k in g.attributes) G.setAttribute(k, g.attributes[k]); G.setAttribute('position', new THREE.BufferAttribute(M.P, 3)); G.setAttribute('normal', new THREE.BufferAttribute(N, 3)); G.setAttribute('skinIndex', new THREE.BufferAttribute(M.J, 4)); G.setAttribute('skinWeight', new THREE.BufferAttribute(M.W, 4, true)); G.setIndex(g.index); made.set(g, G); }
  return made;
}
const PRESSED = new Map(), RAW = new WeakMap(), raw = (o) => RAW.get(o.geometry) || o.geometry;                      // the clothes as they were sewn, also while they are pressed
// Gives back a function that puts the pressed clothes on (and gives back the undo functions), or null when go() says that nobody wants them any more
async function press(rig, list, limbs, what, vest, names, go) {
  // Worn before: the clothes are laid out as last time, without calculating (another colour, trying things on and off)
  const cloth = []; rig.root.traverse((o) => { if (o.isSkinnedMesh && (o.name in ROOM || o.name === 'Shoes') && o.visible) cloth.push(o); }); const guards = limbs.map((e) => rims(rig, e, names)).filter(Boolean), knees = guards.some((G) => G.slot === 1); const mark = `${what}|${cloth.map((o) => raw(o).uuid).join()}`, known = PRESSED.get(mark), memo = new Map(), lay = (M) => Object.assign(() => cloth.filter((o) => M.has(o.name)).map((o) => put(o, M.get(o.name))), { bands: M.bands });
  const put = (o, B) => { const old = o.geometry, G = new THREE.BufferGeometry(); for (const k in old.attributes) G.setAttribute(k, old.attributes[k]); G.setIndex(old.index); G.userData = old.userData; G.setDrawRange(old.drawRange.start, old.drawRange.count); G.morphAttributes = old.morphAttributes; G.morphTargetsRelative = old.morphTargetsRelative; G.setAttribute('position', new THREE.BufferAttribute(B, 3)); if (B.normal) G.setAttribute('normal', new THREE.BufferAttribute(B.normal, 3)); if (B.skin) { G.setAttribute('skinIndex', new THREE.BufferAttribute(B.skin[0], 4)); G.setAttribute('skinWeight', new THREE.BufferAttribute(B.skin[1], 4, true)); } if (B.cut) { G.setIndex(new THREE.BufferAttribute(B.cut.index, 1)); if (B.cut.lists) G.userData = { ...old.userData, lists: B.cut.lists }; G.setDrawRange(...(B.cut.lists?.[o.userData.list || 'full'] || B.cut.full)); } RAW.set(G, old); o.geometry = G; return () => { if (o.geometry === G) o.geometry = old; G.dispose(); }; };
  if (known) { PRESSED.delete(mark); PRESSED.set(mark, known); return lay(known); }
  const bands = bandsOf(list), band = new Map(); for (const b of bands) { let m = band.get(b.e.g); if (!m) band.set(b.e.g, m = new Uint8Array(b.mask.length)); for (const i of b.pts) m[i] = 1; const P = b.e.g.attributes.position; b.wing = Array.from({ length: TURN }, () => [9, -9]); if (b.belt) for (const q of b.more) if (q.pts.length > 600) for (const i of q.pts) { const t = angle(P.getX(i), P.getZ(i)); if (turned(t, TURN / 2) < 12.5) continue; m[i] = 1; for (let d = -4; d <= 4; d++) { const w = b.wing[(Math.floor(t) + d + TURN) % TURN]; w[0] = Math.min(w[0], P.getY(i)); w[1] = Math.max(w[1], P.getY(i)); } } }
  const seenAt = new Set(), grid = new Map(), T = [], key = (x, y, z) => (Math.floor(x / CELL) + 512) * 1048576 + (Math.floor(y / CELL) + 512) * 1024 + Math.floor(z / CELL) + 512, a = V(), b = V(), c = V(), n = V(), p = V();
  // At most one sample per 5 mm and direction, however fine the triangles of the gear are
  const fine = (q, m) => { const k = ((Math.floor(q.x / 0.005) + 2048) * 16777216 + (Math.floor(q.y / 0.005) + 2048) * 4096 + Math.floor(q.z / 0.005) + 2048) * 32 + Math.round(m.x) * 9 + Math.round(m.y) * 3 + Math.round(m.z) + 13; if (seenAt.has(k)) return true; seenAt.add(k); return false; };
  for (const { g } of list) { if (!(await go())) return null; const P = g.attributes.position, N = g.attributes.normal, I = g.index.array, own = band.get(g);                // samples: corners and centres of the outward faces
    for (let i = 0; i < I.length; i += 3) { if (i % 1536 === 1533 && !(await go())) return null; if ((own?.[I[i]] && own[I[i + 1]] && own[I[i + 2]]) || wall(g.attributes.color, I, i)) continue; a.fromBufferAttribute(P, I[i]); b.fromBufferAttribute(P, I[i + 1]); c.fromBufferAttribute(P, I[i + 2]); n.fromBufferAttribute(N, I[i]).add(p.fromBufferAttribute(N, I[i + 1])).add(p.fromBufferAttribute(N, I[i + 2])).normalize(); const L = Math.max(a.distanceTo(b), b.distanceTo(c), c.distanceTo(a)), k = Math.min(12, Math.ceil(L / 0.012));
      for (let u = 0; u <= k; u++) for (let v = 0; v <= k - u; v++) { p.copy(a).multiplyScalar(1 - (u + v) / k).addScaledVector(b, u / k).addScaledVector(c, v / k); if (fine(p, n)) continue; const j = T.push(p.x, p.y, p.z, n.x, n.y, n.z) - 6, h = key(p.x, p.y, p.z); (grid.get(h) || grid.set(h, []).get(h)).push(j); } } }
  const moved = new Map(), garments = [], key3 = (x, y, z) => Math.round(x * 5e3) * 1e9 + Math.round(y * 5e3) * 4e4 + Math.round(z * 5e3);
  garments.push(...cloth.filter((o) => !(knees && o.name === 'Pads')));
  for (const o of garments.sort((x, y) => LAYERS.indexOf(x.name) - LAYERS.indexOf(y.name))) { if (o.name === 'Shoes' && !knees) continue; const base = ROOM[o.name] ?? 0.006, high = { Jersey: 0.036, Pads: 0.032 }[o.name] || 0.022, loose = o.name === 'Jersey' && vest.length ? (rig.rest?.neck?.p.y ?? 0) - 0.16 : -9, reach = { Jersey: 0.026, Pants: 0.02 }[o.name] || 0.013, old = raw(o), A = old.attributes.position, N = old.attributes.normal, id = new Int32Array(A.count), seen = new Map(), J = old.attributes.skinIndex, fixed = (i) => /^(tail|head)/.test(o.skeleton.bones[J.getX(i)].name), skin = o.name === 'Body' || o.name === 'Arms', wide = skin ? 2 : 1, roof = o.name === 'Jersey' && vest.length; let hit = false;
    for (let i = 0; i < A.count; i++) { const k = key3(A.getX(i), A.getY(i), A.getZ(i)); let j = seen.get(k); if (j === undefined) seen.set(k, j = seen.size); id[i] = j; }        // vertices that share a place move together
    const m = seen.size, D = new Float32Array(m * 3), M = new Float32Array(m).fill(roof ? -1 : 9) /* the shirt right below a strap or a plate stays there: at most so deep (-1 = nothing above it) */, done = new Uint8Array(m), wideN = loose > -9 ? broad(N, old.index.array.subarray(0, old.userData.lists?.full[1]), id, m) : null;
    for (let i = 0; i < A.count; i++) { if (!(i & 255) && !(await go())) return null; const u = id[i]; if (done[u]) continue; done[u] = 1; if (fixed(i)) continue; p.fromBufferAttribute(A, i); n.fromBufferAttribute(N, i); if (wideN && p.y < loose) n.fromArray(wideN, u * 3); if (!T.length) continue; const room = base, over = p.y < loose ? 0.066 : high, agree = p.y < loose ? 0.3 : 0.5; let need = 0, dx = 0, dy = 0, dz = 0;      // a wide shirt below the collar bones is pressed in from further out

      for (let q = -1; q < 2; q++) for (let r = -1; r < 2; r++) for (let s = -1; s < 2; s++) { const L = grid.get(key(p.x + q * CELL, p.y + r * CELL, p.z + s * CELL)); if (L) for (const j of L) {
        const nx = T[j + 3], ny = T[j + 4], nz = T[j + 5]; if (nx * n.x + ny * n.y + nz * n.z < agree) continue; const x = p.x - T[j], y = p.y - T[j + 1], z = p.z - T[j + 2], d = x * nx + y * ny + z * nz, l = Math.sqrt(Math.max(0, x * x + y * y + z * z - d * d)); if (roof && l < 0.009 && d > -0.03) M[u] = Math.max(M[u], d + room + 0.002, 0); if (l > reach || d > over * (1 - l / reach) + 0.003 || d + room <= 0) continue;
        const w = 1 - l / reach, e = (d + room) * Math.min(1, w * 2.2); if (e > need) need = e; dx += nx * w; dy += ny * w; dz += nz * w; } }
      const f = need / (Math.hypot(dx, dy, dz) || 1); if (need > 0) { hit = true; D[u * 3] = dx * f; D[u * 3 + 1] = dy * f; D[u * 3 + 2] = dz * f; } }
    const laid = o.name === 'Jersey' && bands.length; if (!hit && !moved.size && !guards.length && !laid) continue; const I = old.index.array.subarray(0, old.userData.lists?.full[1]);
    for (let r = 0; r < (hit ? 3 : 0); r++) { const S = new Float32Array(m * 3), W = new Uint16Array(m); for (let i = 0; i < I.length; i += 3) for (let c = 0; c < 3; c++) { const u = id[I[i + c]], w = id[I[i + (c + 1) % 3]]; for (let q = 0; q < 3; q++) { S[u * 3 + q] += D[w * 3 + q]; S[w * 3 + q] += D[u * 3 + q]; } W[u]++; W[w]++; }
      for (let u = 0; u < m; u++) { const k = 1 / (W[u] || 1), x = S[u * 3] * k, y = S[u * 3 + 1] * k, z = S[u * 3 + 2] * k; if ((M[u] < 0 || x * x + y * y + z * z < M[u] ** 2) && x * x + y * y + z * z > D[u * 3] ** 2 + D[u * 3 + 1] ** 2 + D[u * 3 + 2] ** 2) { D[u * 3] = x; D[u * 3 + 1] = y; D[u * 3 + 2] = z; } } }      // soft transition around the gear
    // Between two plates the first push goes half way only (every plate draws in its own direction): each point is looked at again where it lies now. And a long triangle of the shirt lies across a narrow strap
    // although its corners are beside it: the middle of each triangle and of its long edges is pressed in as well
    if (hit && o.name === 'Jersey') { const spot = (v, o) => { const u = id[v] * 3; o.set(A.getX(v) - D[u], A.getY(v) - D[u + 1], A.getZ(v) - D[u + 2]); }, h = CELL / 2, tri = [a, b, c], one = new Int32Array(m); let need = 0, dx = 0, dy = 0, dz = 0, lim = high; for (let i = A.count - 1; i >= 0; i--) one[id[i]] = i;
      const dig = () => { need = dx = dy = dz = 0; for (let q = 0; q < 8; q++) { const L = grid.get(key(p.x + (q & 1 ? h : -h), p.y + (q & 2 ? h : -h), p.z + (q & 4 ? h : -h))); if (L) for (const j of L) { const nx = T[j + 3], ny = T[j + 4], nz = T[j + 5]; if (nx * n.x + ny * n.y + nz * n.z < 0.5) continue; const x = p.x - T[j], y = p.y - T[j + 1], z = p.z - T[j + 2], d = x * nx + y * ny + z * nz; if (d > lim || d + base <= 0) continue; const l = Math.sqrt(Math.max(0, x * x + y * y + z * z - d * d)) / 0.014; if (l > 1) continue; const w = 1 - l, e = (d + base) * Math.min(1, w * 2.2); if (e > need) need = e; dx += nx * w; dy += ny * w; dz += nz * w; } } return need > 0 ? need / (Math.hypot(dx, dy, dz) || 1) : 0; };
      for (let r = 0; r < 5; r++) { lim = r < 2 ? high : 0.012;
        if (r === 2 && !(await ease(D, I, id, A, m, vest.length ? (rig.rest?.spine1?.p.y ?? 0) - 0.02 : loose, go, M))) return null;       // the soft slope around every dent draws the cloth along with it, sometimes out from under a plate: therefore more looks after it, for small ways only
        for (let u = 0; u < m; u++) { if (!(u & 255) && !(await go())) return null; if (!(D[u * 3] || D[u * 3 + 1] || D[u * 3 + 2]) || fixed(one[u])) continue; spot(one[u], p); if (wideN && p.y < loose) n.fromArray(wideN, u * 3); else n.fromBufferAttribute(N, one[u]); const f = dig(); if (f) { D[u * 3] += dx * f; D[u * 3 + 1] += dy * f; D[u * 3 + 2] += dz * f; } }
        for (let i = 0; i < I.length; i += 3) { if (i % 384 === 0 && !(await go())) return null; const ia = id[I[i]] * 3, ib = id[I[i + 1]] * 3, ic = id[I[i + 2]] * 3; if (!(D[ia] || D[ia + 1] || D[ia + 2] || D[ib] || D[ib + 1] || D[ib + 2] || D[ic] || D[ic + 1] || D[ic + 2])) continue; spot(I[i], a); spot(I[i + 1], b); spot(I[i + 2], c); n.copy(b).sub(a).cross(p.copy(c).sub(a)).normalize(); p.fromBufferAttribute(N, I[i]); if (n.dot(p) < 0.35) n.copy(p);        // a triangle that folded over would be pressed outwards
        for (let e = 0; e < 4; e++) { if (e < 3) { const v = tri[e], w = tri[(e + 1) % 3]; if (v.distanceToSquared(w) < 2e-4) continue; p.copy(v).add(w).multiplyScalar(0.5); } else p.copy(a).add(b).add(c).multiplyScalar(1 / 3);
          const f = dig(); if (f) { for (let k = 0; k < 3; k++) if (e === 3 || k === e || k === (e + 1) % 3) { const u = k ? k === 1 ? ib : ic : ia, x = D[u] + dx * f, y = D[u + 1] + dy * f, z = D[u + 2] + dz * f; if (x * x + y * y + z * z > 0.0049) continue; D[u] = x; D[u + 1] = y; D[u + 2] = z; } spot(I[i], a); spot(I[i + 1], b); spot(I[i + 2], c); } } } } }
    if (hit && loose > -9 && !(await hang(D, I, id, A, m, (rig.rest?.spine1?.p.y ?? 0) + 0.06, garments.filter((q) => q.name === 'Pants').map((q) => raw(q).attributes.position), go))) return null;
    const bare = skin ? armShare(o, old) : null; for (let i = 0, last = -1; i < A.count; i++) { if (!(i & 255) && !(await go())) return null; const u = id[i]; if (u <= last || !moved.size) continue; last = u; if (fixed(i)) continue; p.fromBufferAttribute(A, i); let best = D[u * 3] ** 2 + D[u * 3 + 1] ** 2 + D[u * 3 + 2] ** 2, at = null, by = 0;      // what lies under a pressed layer goes down with it
      for (let q = -wide; q <= wide; q++) for (let r = -wide; r <= wide; r++) for (let s = -wide; s <= wide; s++) for (const e of moved.get(key(p.x + q * CELL, p.y + r * CELL, p.z + s * CELL)) || []) { const f = Math.min(1, 1.6 - Math.hypot(p.x - e[0], p.y - e[1], p.z - e[2]) / 0.028 / wide) * (wide > 1 ? 1.4 : 1); if (f <= 0) continue; const l = f * f * (e[3] ** 2 + e[4] ** 2 + e[5] ** 2); if (l > best) { best = l; at = e; by = f; } }
      if (at) { if (wide > 1) by = Math.max(by, Math.min(by, 1) * 0.026 / Math.hypot(at[3], at[4], at[5])) * (1 - soft(0.2, 0.7, bare[i]) /* an arm only where its sleeve is pressed: sleeves() */); D[u * 3] = at[3] * by; D[u * 3 + 1] = at[4] * by; D[u * 3 + 2] = at[5] * by; } }
    let L = null, over = null; if (laid) { const arm = armShare(o, old); L = []; for (const q of bands) { if (!(await go())) return null; const l = layBand(q, A, D, id, I, arm); if (l) { l.b = q; L.push(l); } } over = await drawIn(L, A, N, D, id, arm, fixed, go); if (!over) return null; for (const q of ['ride', 'shadow']) { const r = old.userData.lists?.[q]; if (r && !(await level(L, A, D, id, old.index.array.subarray(r[0], r[0] + r[1]), arm, go))) return null; } if (!L.length) L = null; }
    if (skin && memo.has('Jersey')) sleeves(rig, A, D, id, I, memo.get('Jersey'), raw(cloth.find((q) => q.name === 'Jersey')).attributes.position, fixed);
    for (let i = 0, last = -1; i < A.count; i++) { const u = id[i]; if (u <= last) continue; last = u; const x = D[u * 3], y = D[u * 3 + 1], z = D[u * 3 + 2]; if (x * x + y * y + z * z < 1e-7) continue; p.fromBufferAttribute(A, i); const h = key(p.x, p.y, p.z); (moved.get(h) || moved.set(h, []).get(h)).push([p.x, p.y, p.z, x, y, z]); }
    const G = guards.length ? tuck(o, guards, A, id, m, D, J, old.attributes.skinWeight) : null, cut = G && cutOut(old, id, G); if (!G && !hit && !moved.size && !L) continue; if (!(await go())) return null;
    const B = new Float32Array(A.count * 3); for (let i = 0; i < A.count; i++) { const u = id[i]; B[i * 3] = A.getX(i) - D[u * 3]; B[i * 3 + 1] = A.getY(i) - D[u * 3 + 1]; B[i * 3 + 2] = A.getZ(i) - D[u * 3 + 2]; } if (o.name === 'Jersey' || G) { B.normal = await turn(N, cut ? cut.index.subarray(cut.full[0], cut.full[0] + cut.full[1]) : I, id, A, D, m, go); if (!B.normal) return null; } if (o.name === 'Jersey' && vest.length) if (!(B.skin = await follow(o, vest, names, fixed, go, band, D, id))) return null;
    if (G) { B.cut = cut; const S = B.skin && [new THREE.BufferAttribute(B.skin[0], 4), new THREE.BufferAttribute(B.skin[1], 4, true)]; B.skin = carried(o, names, id, G, S ? S[0] : J, S ? S[1] : old.attributes.skinWeight, A.count); }
    if (L) { if (!B.skin) { const Q = old.attributes.skinWeight, w = new Float32Array(o.skeleton.bones.length); B.skin = [new Uint8Array(A.count * 4), new Uint8Array(A.count * 4)]; for (let i = 0; i < A.count; i++) { w.fill(0); for (let k = 0; k < 4; k++) w[J.getComponent(i, k)] += Q.getComponent(i, k); pack4(w, ...B.skin, i); } } if (!(memo.bands = await bindBands(o, L, over, id, B.skin, names, go))) return null; }
    memo.set(o.name, B); }
  PRESSED.set(mark, memo); if (PRESSED.size > 10) PRESSED.delete(PRESSED.keys().next().value); return lay(memo);
}

// The struts of the neck brace lie on the plates in front and behind: every protector is of another height there, and a strut that runs into its plate looks cut
// off. Row by row (4 mm along the body) it is lifted until its whole width stands 4.5 mm over the plate, running out gently on both sides. Gives the lifted copy
const ROWS = 640, WIDE = 8;
function heights(list, s) {
  const F = new Float32Array(ROWS * (2 * WIDE + 1)).fill(-9), C = 0.004;
  for (const g of list) { const P = g.attributes.position, X = g.index.array; for (let t = 0; t < X.length; t += 3) { const a = X[t], b = X[t + 1], c = X[t + 2], xa = P.getX(a) * s, ya = P.getY(a), za = P.getZ(a); if (xa < 0.03 || Math.abs(za) > 0.12) continue; const xb = P.getX(b) * s - xa, yb = P.getY(b) - ya, zb = P.getZ(b) - za, xc = P.getX(c) * s - xa, yc = P.getY(c) - ya, zc = P.getZ(c) - za, m = Math.min(24, Math.ceil(Math.max(Math.hypot(yb, zb), Math.hypot(yc, zc)) / 0.0025) || 1); for (let i = 0; i <= m; i++) for (let j = 0; j <= m - i; j++) { const u = i / m, v = j / m, q = Math.round((za + zb * u + zc * v) / C) + WIDE, r = Math.round((ya + yb * u + yc * v) / C); if (q < 0 || q > 2 * WIDE || r < 0 || r >= ROWS) continue; const h = xa + xb * u + xc * v, k = r * (2 * WIDE + 1) + q; if (h > F[k]) F[k] = h; } } }
  return F;
}
// The points of the piece that reaches down farthest: the soft foot under the long strut (its hidden part must not look through the strut)
function lowest(g) {
  const P = g.attributes.position, n = P.count, I = g.index.array, at = new Map(), f = new Uint16Array(n), root = (i) => { while (f[i] !== i) i = f[i] = f[f[i]]; return i; }; let low = 9, one = 0;
  for (let i = 0; i < n; i++) { const k = `${Math.round(P.getX(i) * 1e4)},${Math.round(P.getY(i) * 1e4)},${Math.round(P.getZ(i) * 1e4)}`, j = at.get(k); f[i] = j ?? i; if (j === undefined) at.set(k, i); if (P.getY(i) < low) { low = P.getY(i); one = i; } }
  for (let t = 0; t < I.length; t += 3) { const a = root(I[t]); f[root(I[t + 1])] = a; f[root(I[t + 2])] = a; } const it = root(one); return Uint8Array.from({ length: n }, (_, i) => (root(i) === it ? 1 : 0));
}
function perch(g, plates) {
  const n = 2 * WIDE + 1, up = [-1, 1].map((s) => { const B = heights([g], s), H = heights(plates, s), L = new Float32Array(ROWS); for (let r = 0; r < ROWS; r++) for (let q = 0, k = r * n; q < n; q++, k++) if (B[k] > 0 && H[k] > 0) L[r] = Math.max(L[r], Math.min(0.02, H[k] + 0.0045 - B[k])); for (let r = 1; r < ROWS; r++) L[r] = Math.max(L[r], L[r - 1] - 0.0008); for (let r = ROWS - 2; r >= 0; r--) L[r] = Math.max(L[r], L[r + 1] - 0.0008); return L; });
  const P = g.attributes.position, X = new Float32Array(P.count * 3), G = new THREE.BufferGeometry(), foot = lowest(g), top = heights([{ attributes: g.attributes, index: { array: g.index.array.filter((_, k, I) => !foot[I[k - k % 3]]) } }], -1); for (const k in g.attributes) G.setAttribute(k, g.attributes[k]); G.setIndex(g.index); G.userData = g.userData;
  for (let i = 0; i < P.count; i++) { let x = P.getX(i); const y = P.getY(i), r = Math.max(0, Math.min(ROWS - 1.001, y / 0.004)), k = r | 0, L = up[x < 0 ? 0 : 1], h = (L[k] + (L[k + 1] - L[k]) * (r - k)) * soft(0.02, 0.07, Math.abs(x)); if (foot[i] && x < 0) { const q = Math.round(P.getZ(i) / 0.004), c = Math.abs(q) < WIDE ? Math.round(y / 0.004) * n + q + WIDE : -1, t = c < 0 ? 0 : Math.min(top[c - 1], top[c], top[c + 1]); if (t > 0) x = Math.max(x, 0.005 - t); } X[i * 3] = x + (x < 0 ? -h : h); X[i * 3 + 1] = y; X[i * 3 + 2] = P.getZ(i); }
  G.setAttribute('position', new THREE.BufferAttribute(X, 3)); return G;
}

// A long braid lies on the back plate and the neck brace instead of running through them: before every step of the rider's own tail simulation its points
// are moved out of the gear (profile of the back along the spine, measured in the rest pose, carried by the chest bone)
const ALONG = [1, 0.35, 0.7], OFF = [0.045, 0.08, 0.2, 0.4], ASIDE = [0.02, 0.05, 0.10, 0.16], BACK = [16, 9, 2, 0];      // how far its points may stand off the back and to the side (m), how fast they come back to it (1/s): the upper part lies, the lower third swings
function guardTail(rig, list) {
  if (!rig.tail?.length || !list.length) return null; const STEP = 0.01, back = [], chest = rig.bones.chest, rest = rig.rest.chest, inv = new THREE.Matrix4().compose(rest.p, rest.q, ONE).invert(), M = new THREE.Matrix4(), W = new THREE.Matrix4(), M0 = new THREE.Matrix4(), W0 = new THREE.Matrix4(), r = V();
  for (const { g } of list) { const P = g.attributes.position; for (let i = 0; i < P.count; i++) { if (Math.abs(P.getZ(i)) > 0.07 || P.getX(i) > rest.p.x) continue; const k = Math.floor(P.getY(i) / STEP); back[k] = Math.min(back[k] ?? 0, P.getX(i)); } }
  for (let k = 1; k < back.length - 1; k++) back[k] ??= Math.min(back[k - 1] ?? 0, back[k + 1] ?? 0);
  if (!back.length) return null; let lo = 0; while (lo < back.length - 1 && !back[lo]) lo++; const at = (y) => back[Math.max(lo, Math.min(back.length - 1, Math.floor(y / STEP)))], go = V(), o0 = V();
  // The braid lies on the plate and does not stand off it: every joint half as far from it as the braid is thick, with some air; the middle of a piece may touch, and what is missing there is shared by both of its ends.
  // Where it lies it rubs: the upper part goes with the back, the lower third swings.  (T: the points of the braid, root: where it leaves the head, k: which round of the step this is, last: the last one)
  rig.tailGuard = (T, root, k, last, dt) => {
    if (!k) { M0.copy(M); W0.copy(W); chest.updateWorldMatrix(true, false); W.multiplyMatrices(chest.matrixWorld, inv); M.copy(W).invert(); const a = W.elements, b = W0.elements; if (Math.abs(a[12] - b[12]) + Math.abs(a[13] - b[13]) > 1) { M0.copy(M); W0.copy(W); } } r.copy(root).applyMatrix4(M); for (const t of T) { t.p.applyMatrix4(M); if (!k) t.on = false; }
    for (let i = 0; i < T.length; i++) { const t = T[i], p = t.p, q = i ? T[i - 1].p : r, j = Math.min(i, 3);
      if (!k && BACK[j]) { const w = 1 - Math.exp(-BACK[j] * dt); go.set((at(p.y) - 0.019 - p.x) * w, (q.y - 0.95 * t.r.len - p.y) * w, (r.z - p.z) * w); p.add(go); t.o.add(go.applyMatrix4(W).sub(o0.setFromMatrixPosition(W))); }
      p.x = Math.max(p.x, at(p.y) - OFF[j]); p.z = Math.max(r.z - ASIDE[j], Math.min(r.z + ASIDE[j], p.z)); if (i < 2) p.y = Math.min(p.y, q.y - 0.5 * t.r.len); }
    for (let i = 0; i < T.length; i++) { const p = T[i].p, u = i > 0, q = u ? T[i - 1].p : r; if (Math.abs(p.z) > 0.15) continue;
      for (const s of ALONG) { const x = back[Math.floor((q.y + (p.y - q.y) * s) / STEP)]; if (!x) continue; const out = x - (s < 1 ? 0.013 : 0.019) - q.x - (p.x - q.x) * s; if (out >= 0) continue; T[i].on = true;
        if (s === 1) p.x += out; else if (u) { const w = out / (s * s + (1 - s) * (1 - s)); p.x += w * s; q.x += w * (1 - s); } else p.x += out / Math.max(s, 0.6); } }
    for (let i = 0; i < T.length; i++) { const t = T[i], h = i < 2 ? 0.3 : 0.08; if (last && t.on) { t.o.applyMatrix4(M0); t.o.x = t.p.x; t.o.y += (t.p.y - t.o.y) * h; t.o.z += (t.p.z - t.o.z) * h; t.o.applyMatrix4(W0); } t.p.applyMatrix4(W); }
  };
  return () => { rig.tailGuard = null; };
}

export async function wearBody(hero, { rider = hero.rider || 'kaan', chest, neck, knee, elbow, pack, colors = {} } = {}, base = 'assets/') {
  const rig = hero.rig, turn = hero._bodyTurn = (hero._bodyTurn || 0) + 1, any = chest || neck || knee || elbow || pack, S = hero.world?.stage?.pics && hero.world.stage, kit = any && (await loadGLB(`${base}models/gear_body.glb`, !!S)).scene;
  const find = (item) => kit.getObjectByName(`${item}__${rider}`) || kit.getObjectByName(`${item}__kaan`), want = []; if (chest) want.push(['chest_' + chest, -1]); if (neck) want.push([`neck_${neck}${chest ? '_over' : ''}`, 0]); for (const s of ['R', 'L']) { if (knee) want.push([`knee_${knee}_${s}`, 1]); if (elbow) want.push([`elbow_${elbow}_${s}`, 2]); } if (pack) want.push(['pack_' + pack, 3]);
  if (kit && S) await S.put('hero', want.map((w) => find(w[0])));       // the pictures of what is worn, before anything is taken off
  if (hero._bodyTurn !== turn) return null;                            // another call came in while the file was loading
  const big = [], small = [], black = [], src = {}, take = (item, slot) => { const o = find(item); if (!o) { console.warn('bodygear: no ' + item); return; } o.traverse((m) => { if (!m.isMesh) return; const b = m.material.name === 'M_Black', L = b ? black : slot < 0 ? big : small; L.push({ g: metres(m.geometry), slot: Math.max(slot, 0), mat: m.material, vest: slot < 0, side: /_([RL])$/.exec(item)?.[1] }); src[b ? 'black' : slot < 0 ? 'big' : 'small'] = m.material; }); };
  for (const w of want) take(...w);
  // The clothes are pressed while the old gear is still on, with a moment for the page every now and then (it is the longest calculation of the game: the workshop stood still for it)
  // A piece of work: 24 ms, or as long as the picture between two pieces takes, so that the new guard is never more than about twice as late
  let at = performance.now(), piece = 24; const go = async () => { const t = performance.now(); if (t - at > piece) { await new Promise((ok) => setTimeout(ok)); at = performance.now(); piece = Math.min(100, Math.max(24, at - t)); } return hero._bodyTurn === turn; };
  const lay = kit && (await press(rig, [...big, ...small, ...black].filter((e) => !LIMB[e.slot]), small.filter((e) => LIMB[e.slot]), want.map((w) => w[0]).join(), [...big, ...black.filter((e) => e.vest)], kit.userData.bones, go)); if (kit && !lay) return null;
  for (const L of [big, small, black]) for (const e of L) { const G = lay?.bands?.get(e.g); if (G) { e.was = e.g; e.g = G; } }
  if (neck) for (const e of small) if (e.slot === 0) { const G = perch(e.g, big.map((b) => b.g)); e.was ||= e.g; e.g = G; }
  hero._bodyGear?.(); hero._bodyGear = null;
  const shirt = []; rig.root.traverse((o) => { if (o.name === 'Jersey') shirt.push({ g: o.geometry }); });       // measured before the clothes are pressed flat
  if (!kit) { hero._bodyGear = guardTail(rig, shirt); return null; }
  // a rider's own knee guards make room for the new ones, which take hold of the trousers
  const back = [];
  if (knee) rig.root.traverse((o) => { if (o.isMesh && o.name === 'Pads' && o.visible) { o.visible = false; back.push(() => { o.visible = true; }); } });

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
