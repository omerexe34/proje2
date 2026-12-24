// Rider and bike have up to 100,000 triangles for the garage. While riding they are a hand high on the screen, and their shadow is a small picture. So every
// mesh gets two more index lists behind its own one: `ride` (nothing moves by more than 2.5 mm) and `shadow` (small parts left out, 9 mm). The points stay
// the same, so bones, folds and paint fit all three. Without the helper (very old browsers) everything stays as it is.
//   await lists(root); show(root, 'full' | 'ride')
import * as THREE from 'three';
import { simplifier, breath } from './kits.js';

const NONE = THREE.Object3D.prototype.onBeforeShadow, range = (g, n) => { const r = g.userData.lists?.[n]; if (r) g.setDrawRange(r[0], r[1]); };
export function show(root, name) { root.traverse((o) => { if (!o.isMesh || !o.geometry?.userData.lists) return; o.userData.list = name; range(o.geometry, name); }); }

// The new geometry takes over the points of the old one; what the chip has made for the old one besides (its index, the layouts) is given back. The old one may well be shown again: then it is sent anew
const release = (g) => { const A = g.attributes; g.attributes = {}; g.dispose(); g.attributes = A; };
// Connected pieces: → piece of every point and the size of every piece. at: points that share a place (and a bone)
function pieces(I, p, k) {
  const at = new Int32Array(k), seen = new Map(); for (let i = 0; i < k; i++) { const h = Math.round(p[i * 3] * 2e4) * 1e10 + Math.round(p[i * 3 + 1] * 2e4) * 3e5 + Math.round(p[i * 3 + 2] * 2e4), q = seen.get(h); if (q === undefined) { seen.set(h, i); at[i] = i; } else at[i] = q; }
  const find = (i) => { while (at[i] !== i) i = at[i] = at[at[i]]; return i; }; for (let j = 0; j < I.length; j += 3) { const a = find(I[j]), b = find(I[j + 1]), c = find(I[j + 2]); at[b] = a; at[find(c)] = find(a); }
  const box = new Map(), id = new Int32Array(k); for (const i of I) { const r = (id[i] = find(i)); let b = box.get(r); if (!b) box.set(r, b = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9]); for (let c = 0; c < 3; c++) { const v = p[i * 3 + c]; if (v < b[c]) b[c] = v; if (v > b[c + 3]) b[c + 3] = v; } }
  return { id, size: new Map([...box].map(([r, b]) => [r, Math.hypot(b[3] - b[0], b[4] - b[1], b[5] - b[2])])) };
}
// Points where the picture of the bike is cut or another of its materials begins (bikeOne.js), (2 = stays on its cut): otherwise a piece from another corner of the picture is drawn across names and colours
function cuts(p, U, k, C) {
  const slot = (i) => (C && C.itemSize > 3 ? C.getW(i) : 0), L = new Uint8Array(k), seen = new Map(); for (let i = 0; i < k; i++) { const h = Math.round(p[i * 3] * 2e4) * 1e10 + Math.round(p[i * 3 + 1] * 2e4) * 3e5 + Math.round(p[i * 3 + 2] * 2e4), q = seen.get(h); if (q === undefined) seen.set(h, i); else if (Math.abs(U.getX(i) - U.getX(q)) + Math.abs(U.getY(i) - U.getY(q)) > 1e-3 || slot(i) !== slot(q)) L[i] = L[q] = 2; } return L;
}
// Pieces of few triangles stay as they are: there is nothing to save, and a badge of 9 mm would be gone
function whole(I, p, k, least) { const { id } = pieces(I, p, k), n = new Uint32Array(k), L = new Uint8Array(k); for (const i of I) n[id[i]]++; for (const i of I) if (n[id[i]] <= least * 3) L[i] = 1; return L; }
// The welded bike in portions of whole parts, about 8000 triangles each: one step for all of it would stop a phone for a second
function portions(I, B, most = 24000) {
  if (!B || I.length <= most) return [I]; const by = new Map(); for (let j = 0; j < I.length; j += 3) { const b = B.getX(I[j]); let l = by.get(b); if (!l) by.set(b, l = []); l.push(I[j], I[j + 1], I[j + 2]); }
  const out = []; let l = []; for (const q of [...by.values()].sort((a, b) => b.length - a.length)) { if (l.length && l.length + q.length > most) { out.push(l); l = []; } for (const i of q) l.push(i); } if (l.length) out.push(l); return out.map((q) => new Uint32Array(q));
}
export async function lists(root, { ride = 0.0025, shadow = 0.009, small = 0.05 } = {}) {
  const S = await simplifier(); if (!S) return; S.useExperimentalFeatures = true; const jobs = []; root.traverse((o) => { const g = o.geometry; if (o.isMesh && (!o.isInstancedMesh || o.name === 'Chain') && g?.index && g.index.count >= 300 && g.attributes.normal && g.groups.length < 2 && !g.userData.lists && g.attributes.position.usage !== THREE.DynamicDrawUsage) jobs.push(o); });
  for (const o of jobs) {
    await breath();
    const g = o.geometry; if (g.userData.lists) continue; const X = g.index.array, I = new Uint32Array(X), own = g.userData.lighter || {}, P = own.as?.position || g.attributes.position, N = own.as?.normal || g.attributes.normal, U = g.attributes.uv, B = o.name.startsWith('weld_') && g.attributes.skinIndex, k = P.count, p = new Float32Array(k * 3), a = new Float32Array(k * 5);
    for (let i = 0; i < k; i++) { const b = B ? B.getX(i) : 0; p[i * 3] = P.getX(i) + (b % 3) * 1.5; p[i * 3 + 1] = P.getY(i) + ((b / 3 | 0) % 3) * 1.5; p[i * 3 + 2] = P.getZ(i) + (b / 9 | 0) * 1.5; a[i * 5] = N.getX(i); a[i * 5 + 1] = N.getY(i); a[i * 5 + 2] = N.getZ(i); if (U) { a[i * 5 + 3] = U.getX(i); a[i * 5 + 4] = U.getY(i); } }      // parts of the bike lie in their own places, close together: the helper counts in 1 / 10,000,000 of the whole size, and over 100 m that is too rough for a tyre
    const uw = own.uv || 0.05, nw = own.form || 0.002, near = ride * (own.err || 1);      // what a model asks for itself (`own`, from headgear.js): as = the shape to work it out from (a strap is fitted to each head afterwards), err = share of the usual distance, form = how firmly the shading (normals) keeps to the true form, uv = how firmly the picture keeps its place, least = there is no print on it, so the cuts of its picture need not stay, but pieces of up to so many triangles do (screws, badges)
    const all_ = portions(I, B), L = own.least ? whole(I, p, k, own.least) : B && U ? cuts(p, U, k, g.attributes.color) : null, got = [], flags = all_.length > 1 ? ['ErrorAbsolute', 'Permissive', 'Sparse'] : ['ErrorAbsolute', 'Permissive'];
    for (const J of all_) { await breath(); got.push(S.simplifyWithAttributes(J, p, 3, a, 5, [nw, nw, nw, uw, uw], L, 0, near, flags)[0]); }
    let R = got[0]; if (got.length > 1) { R = new Uint32Array(got.reduce((n, q) => n + q.length, 0)); let at = 0; for (const q of got) { R.set(q, at); at += q.length; } await breath(); }
    if (g.userData.order) R = g.userData.order(R);      // (the bike: from the rear wheel to the front wheel, bikeOne.js)
    if (R.length > I.length * 0.9) R = I;
    const Q = pieces(R, p, k), big = []; for (let j = 0; j < R.length; j += 3) if (Q.size.get(Q.id[R[j]]) > small) big.push(R[j], R[j + 1], R[j + 2]); const [D] = big.length ? S.simplify(new Uint32Array(big), p, 3, 0, shadow, ['ErrorAbsolute', 'Permissive', 'Prune']) : [o.isInstancedMesh ? R : []]; /* a link of the chain is small, the chain is not: it keeps its shadow */
    const r0 = R === I ? 0 : I.length, d0 = r0 + R.length, all = new X.constructor(d0 + D.length); all.set(X); if (r0) all.set(R, r0); all.set(D, d0); const G = new THREE.BufferGeometry(); for (const n in g.attributes) G.setAttribute(n, g.attributes[n]); G.morphAttributes = g.morphAttributes; G.morphTargetsRelative = g.morphTargetsRelative; G.setIndex(new THREE.BufferAttribute(all, 1));
    G.userData = { ...g.userData, lists: { full: [0, I.length], ride: [r0, R.length], shadow: [d0, D.length] } }; o.geometry = G; release(g); o.userData.own = true; range(G, 'full'); if (D.length < 300 && !/Stanchion/.test(o.name) && !o.isInstancedMesh) o.castShadow = false; /* brake discs, spokes, soles: they lie inside the shadow of the big parts */ if (o.onBeforeShadow === NONE) { o.onBeforeShadow = () => range(o.geometry, 'shadow'); o.onAfterShadow = () => range(o.geometry, o.userData.list || 'full'); }
  }
}
