// Vegetation, rocks and all other repeated props, drawn instanced. The camera only slides along the trail, so the level of
// detail follows from the distance to the riding plane: each rule is split into depth bands and each band into cells along x.
import * as THREE from 'three';
import { rng, hash2, lerp, clamp } from '../core/math.js';

const _m = new THREE.Matrix4(), _q = new THREE.Quaternion(), _q2 = new THREE.Quaternion(), _p = new THREE.Vector3(), _s = new THREE.Vector3(), _n = new THREE.Vector3(), _up = new THREE.Vector3(0, 1, 0), _c = new THREE.Color(), _ca = new THREE.Color(), _cb = new THREE.Color();

// A drawable part list for a prop: [{geometry, material}], from a GLB node
export function partsOf(node) { const out = []; node.updateMatrixWorld(true); const inv = node.matrixWorld.clone().invert(); node.traverse((o) => { if (!o.isMesh) return; let g = o.geometry; _m.copy(inv).multiply(o.matrixWorld); if (!isIdentity(_m)) { g = g.clone(); g.applyMatrix4(_m); } if (Array.isArray(o.material)) for (const gr of g.groups) { const q = g.clone(); q.clearGroups(); const idx = g.index.array.slice(gr.start, gr.start + gr.count); q.setIndex(new THREE.BufferAttribute(idx, 1)); out.push({ geometry: q, material: o.material[gr.materialIndex] }); } else out.push({ geometry: g, material: o.material }); }); return out; }
const isIdentity = (m) => m.elements.every((v, i) => Math.abs(v - (i % 5 === 0 ? 1 : 0)) < 1e-5);

class Batch {                                                       // one prop at one level of detail
  constructor(parts, cap, group, cast, receive) { this.cap = 0; this.parts = parts; this.group = group; this.cast = cast; this.receive = receive; this.meshes = []; this.n = 0; this.grow(cap); }
  grow(cap) {
    this.cap = cap; const m = new THREE.InstancedBufferAttribute(new Float32Array(cap * 16), 16), c = new THREE.InstancedBufferAttribute(new Float32Array(cap * 3), 3); m.setUsage(THREE.DynamicDrawUsage); c.setUsage(THREE.DynamicDrawUsage);
    if (this.m) { m.array.set(this.m.array); c.array.set(this.c.array); } this.m = m; this.c = c; for (const o of this.meshes) { this.group.remove(o); o.dispose(); }
    this.meshes = this.parts.map((p) => { const o = new THREE.InstancedMesh(p.geometry, p.material, 1); o.instanceMatrix = m; o.instanceColor = c; o.count = 0; o.frustumCulled = false; o.castShadow = this.cast; o.receiveShadow = this.receive; o.matrixAutoUpdate = false; this.group.add(o); return o; });
  }
  begin() { this.n = 0; }
  push(cell) { const k = cell.n; if (!k) return; if (this.n + k > this.cap) this.grow(Math.ceil((this.n + k) * 1.4)); this.m.array.set(cell.m, this.n * 16); this.c.array.set(cell.c, this.n * 3); this.n += k; }
  end() { this.m.clearUpdateRanges(); this.c.clearUpdateRanges(); this.m.addUpdateRange(0, this.n * 16); this.c.addUpdateRange(0, this.n * 3); this.m.needsUpdate = this.c.needsUpdate = true; for (const o of this.meshes) { o.count = this.n; o.visible = this.n > 0; } }
}

export class Scatter {
  constructor(world) { this.w = world; this.layers = []; this.group = new THREE.Group(); this.group.name = 'Scatter'; }

  // rule: { kit, props: ['fir_a', ['fir_b', weight]], density (per m²), z: [zFar, zNear], scale: [a, b], mask(x, z, y) → 0..1, sink, tilt (rad, random lean), align (0..1 follow the slope),
  //   rot: 'any' | 'front' (façade to the camera, ± wobble), tint: [colorA, colorB], lod: [d1, d2] distances from the camera where _lod1 / _lod2 begin, cast, receive, clear (min |z| distance kept free), seed, y(x, z) }
  add(rule) {
    const r = { density: 0.02, z: [-60, -4], scale: [0.85, 1.2], sink: 0.05, tilt: 0.04, align: 0, rot: 'any', cast: true, receive: true, seed: this.layers.length * 101 + 7, lod: [26, 62], ...rule };
    const [za, zb] = r.z, cz = this.w.camZ, cuts = [zb]; for (const d of r.lod || []) { const z = cz - d; if (z < cuts[cuts.length - 1] && z > za) cuts.push(z); } cuts.push(za);
    // depth bands: every LOD zone, long ones split so that the visible x range fits tighter
    for (let i = 0; i < cuts.length - 1; i++) {
      const hi = cuts[i], lo = cuts[i + 1], lod = r.lod ? r.lod.filter((d) => cz - (hi + lo) / 2 > d).length : 0, parts = Math.max(1, Math.min(3, Math.round(Math.log2((cz - lo) / Math.max(4, cz - hi)))));
      for (let k = 0; k < parts; k++) { const b0 = cz - (cz - hi) * ((cz - lo) / (cz - hi)) ** (k / parts), b1 = cz - (cz - hi) * ((cz - lo) / (cz - hi)) ** ((k + 1) / parts); this._layer(r, b1, b0, lod); }
    }
    return this;
  }
  _layer(r, z0, z1, lod) {
    const list = r.props.map((p) => (Array.isArray(p) ? { name: p[0], w: p[1] } : { name: p, w: 1 })), sum = list.reduce((a, p) => a + p.w, 0), dist = this.w.camZ - z0;
    const L = { r, z0, z1, lod, cell: clamp(dist * 0.35, 6, 24), cells: new Map(), a: 1, b: 0, batches: [], pick: [] }; let acc = 0; const area = (z1 - z0) * dist * 1.9, est = Math.ceil(area * r.density / list.length * 1.3) + 8;
    for (const p of list) { acc += p.w / sum; L.pick.push(acc); const node = this.w.prop(r.kit, p.name, lod); L.batches.push(node ? new Batch(node, est, this.group, r.cast && dist < 40, r.receive) : null); }
    if (L.batches.some(Boolean)) this.layers.push(L);
  }
  // Explicit instances: items = [{ prop, x, z, y?, rot?, scale?, color? }]
  items(kit, items, { cast = true, receive = true, lod = 0, cell = 20 } = {}) {
    const by = new Map(); for (const o of items) { if (!by.has(o.prop)) by.set(o.prop, []); by.get(o.prop).push(o); }
    for (const [name, list] of by) { const node = this.w.prop(kit, name, lod); if (!node) continue; let z0 = 1e9, z1 = -1e9; for (const o of list) { z0 = Math.min(z0, o.z); z1 = Math.max(z1, o.z); }
      const L = { r: { sink: 0 }, z0, z1, lod, cell, cells: new Map(), a: 1, b: 0, batches: [new Batch(node, Math.min(list.length, 64), this.group, cast, receive)], pick: [1], fixed: new Map() };
      for (const o of list) { const c = Math.floor(o.x / cell); if (!L.fixed.has(c)) L.fixed.set(c, []); L.fixed.get(c).push(o); } this.layers.push(L); }
    return this;
  }
  _cell(L, ci) {
    const W = this.w, r = L.r, out = L.batches.map(() => ({ m: [], c: [], n: 0 }));
    if (L.fixed) { for (const o of L.fixed.get(ci) || []) { _p.set(o.x, o.y ?? W.H(o.x, o.z), o.z); if (o.quat) _q.copy(o.quat); else { _q.setFromAxisAngle(_up, o.rot || 0); if (o.tilt) _q.premultiply(_q2.setFromAxisAngle(_n.set(0, 0, 1), o.tilt)); } _s.setScalar(o.scale ?? 1); if (o.stretch) _s.y *= o.stretch; _m.compose(_p, _q, _s).toArray(out[0].m, out[0].n * 16); _c.set(o.color || '#ffffff'); out[0].c.push(_c.r, _c.g, _c.b); out[0].n++; } }
    else {
      const x0 = ci * L.cell, dz = L.z1 - L.z0, q = W.density(r), want = L.cell * dz * r.density * q, R = rng((hash2(ci, r.seed + L.z1 * 97) * 4294967296) >>> 0), n = Math.floor(want + R());
      // jittered strata along x and z keep the distribution even without looking like a grid
      const nx = Math.max(1, Math.round(Math.sqrt(n * L.cell / dz))), nz = Math.max(1, Math.ceil(n / nx)), ta = r.tint && _ca.set(r.tint[0]), tb = r.tint && _cb.set(r.tint[1] || r.tint[0]);
      for (let i = 0; i < n; i++) {
        const x = x0 + ((i % nx) + R.range(-0.15, 1.15)) / nx * L.cell, z = L.z0 + (Math.floor(i / nx) + R()) / nz * dz, u = R(), sc = lerp(r.scale[0], r.scale[1], R() ** (r.bias || 1)), a = R(), t1 = R(), t2 = R(), v = R();
        if (z > L.z1 || z < L.z0 || (r.clear && Math.abs(z) < r.clear)) continue; const y = r.y ? r.y(x, z) : W.H(x, z); if (r.mask && v > r.mask(x, z, y)) continue; if (W.blocked(x, z, r)) continue;
        let k = 0; while (k < L.pick.length - 1 && u > L.pick[k]) k++; const o = out[k];
        _p.set(x, y - r.sink * sc, z); _q.setFromAxisAngle(_up, r.rot === 'front' ? (a - 0.5) * (r.wobble ?? 0.7) : a * 6.2832); if (r.tilt) _q.premultiply(_q2.setFromAxisAngle(_n.set(Math.cos(t1 * 6.28), 0, Math.sin(t1 * 6.28)), t2 * r.tilt)); if (r.align) { W.ground.normal(x, z, _n, 0.4); _q2.setFromUnitVectors(_up, _n); _q.premultiply(_q2.slerp(new THREE.Quaternion(), 1 - r.align)); }
        _s.setScalar(sc); if (r.stretch) _s.y *= lerp(r.stretch[0], r.stretch[1], t2); _m.compose(_p, _q, _s).toArray(o.m, o.n * 16);
        if (r.tint) _c.copy(ta).lerp(tb, t1); else _c.setRGB(1, 1, 1); const sh = r.vary ? 1 + (t2 - 0.5) * r.vary : 1; o.c.push(_c.r * sh, _c.g * sh, _c.b * sh); o.n++;
      }
    }
    for (const o of out) { o.m = new Float32Array(o.m); o.c = new Float32Array(o.c); } return out;
  }
  // xr(z) → [xMin, xMax] visible at that depth
  update(xr) {
    for (const L of this.layers) {
      const [xa, xb] = xr(L.z0), [xc, xd] = xr(L.z1), a = Math.floor((Math.min(xa, xc) - 2) / L.cell), b = Math.floor((Math.max(xb, xd) + 2) / L.cell);
      if (a === L.a && b === L.b) { if (!L.cells.has(b + 1) && this.ahead) { L.cells.set(b + 1, this._cell(L, b + 1)); this.ahead = false; } continue; }
      L.a = a; L.b = b; L.batches.forEach((x) => x?.begin()); for (let i = a; i <= b; i++) { let c = L.cells.get(i); if (!c) L.cells.set(i, c = this._cell(L, i)); L.batches.forEach((x, k) => x?.push(c[k])); } L.batches.forEach((x) => x?.end());
      if (L.cells.size > 40) for (const i of L.cells.keys()) if (i < a - 6 || i > b + 8) L.cells.delete(i);
    }
    this.ahead = true;
  }
  dispose() { for (const L of this.layers) for (const b of L.batches) for (const o of b?.meshes || []) o.dispose(); this.layers.length = 0; this.group.clear(); }
}
