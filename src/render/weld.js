// Fewer draw calls for a model made of many rigid moving parts (the bike): all parts with the same material become one skinned mesh in
// which every part is moved by its own "bone", the old part itself. The rig keeps turning the parts as before and notices nothing.
import * as THREE from 'three';

const NONE = new THREE.BufferGeometry();
export function weld(root) {
  root.updateMatrixWorld(true); const inv = new THREE.Matrix4().copy(root.matrixWorld).invert(), m = new THREE.Matrix4(), parts = [], groups = new Map();
  root.traverse((o) => { if (!o.isMesh || o.isSkinnedMesh || o.isInstancedMesh || Array.isArray(o.material) || o.geometry.attributes.position.usage === THREE.DynamicDrawUsage) return; const i = parts.push(o) - 1; m.multiplyMatrices(inv, o.matrixWorld); const L = groups.get(o.material) || []; L.push({ g: o.geometry, i, s: m.getMaxScaleOnAxis() }); groups.set(o.material, L); });
  if (parts.length < 2) return []; const skeleton = new THREE.Skeleton(parts, parts.map(() => new THREE.Matrix4())), out = [];
  for (const [material, L] of groups) {
    const nv = L.reduce((a, p) => a + p.g.attributes.position.count, 0), ni = L.reduce((a, p) => a + (p.g.index ? p.g.index.count : p.g.attributes.position.count), 0), has = (k) => L.some((p) => p.g.attributes[k]);
    const P = new Float32Array(nv * 3), N = new Float32Array(nv * 3), T = has('uv') ? new Float32Array(nv * 2) : null, C = has('color') ? new Uint8Array(nv * 4).fill(255) : null, SI = new Uint8Array(nv * 4), SW = new Uint8Array(nv * 4), I = nv > 65535 ? new Uint32Array(ni) : new Uint16Array(ni); let v = 0, k = 0;
    for (const { g, i, s } of L) {
      const p = g.attributes.position, n = g.attributes.normal, t = g.attributes.uv, c = g.attributes.color;
      if (g.index) for (let j = 0; j < g.index.count; j++) I[k++] = g.index.getX(j) + v; else for (let j = 0; j < p.count; j++) I[k++] = j + v;
      for (let j = 0; j < p.count; j++, v++) { P[v * 3] = p.getX(j); P[v * 3 + 1] = p.getY(j); P[v * 3 + 2] = p.getZ(j); N[v * 3] = n.getX(j) / s; N[v * 3 + 1] = n.getY(j) / s; N[v * 3 + 2] = n.getZ(j) / s; if (t) { T[v * 2] = t.getX(j); T[v * 2 + 1] = t.getY(j); } if (c) { C[v * 4] = c.getX(j) * 255; C[v * 4 + 1] = c.getY(j) * 255; C[v * 4 + 2] = c.getZ(j) * 255; } SI[v * 4] = i; SI[v * 4 + 1] = c?.itemSize > 3 && c.getW(j) < 0.998 ? 1 : 0; /* a mark for lists.js, without weight */ SW[v * 4] = 255; }
    }
    const G = new THREE.BufferGeometry(); G.setAttribute('position', new THREE.BufferAttribute(P, 3)); G.setAttribute('normal', new THREE.BufferAttribute(N, 3)); if (T) G.setAttribute('uv', new THREE.BufferAttribute(T, 2)); if (C) G.setAttribute('color', new THREE.BufferAttribute(C, 4, true)); G.setAttribute('skinIndex', new THREE.BufferAttribute(SI, 4)); G.setAttribute('skinWeight', new THREE.BufferAttribute(SW, 4, true)); G.setIndex(new THREE.BufferAttribute(I, 1));
    const o = new THREE.SkinnedMesh(G, material); o.name = 'weld_' + material.name; o.bind(skeleton, new THREE.Matrix4()); o.castShadow = o.receiveShadow = true; o.frustumCulled = false; root.add(o); out.push(o);
  }
  for (const o of parts) { o.isMesh = false; o.geometry = NONE; } return out;
}
