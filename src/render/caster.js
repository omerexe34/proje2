// One shadow instead of sixteen: into the shadow map of the town rider and bike are drawn as a single skinned mesh, made of the shadow lists (lists.js) of all their parts. Only the sun of the
// town sees it (layer CAST; whoever else throws a shadow there has to be in that layer, too). In the workshop, where one looks closely, every part throws its own shadow as before.
import * as THREE from 'three';

export const CAST = 5;
const ONE = new THREE.Matrix4(), _v = new THREE.Vector3(), keyOf = (o) => `${o.geometry.uuid}.${o.geometry.attributes.position.version ?? 0}.${o.skeleton?.uuid || o.uuid}`;
// Everything of rider and bike that throws a shadow. A part that is hidden does not; nor does the disc of the smeared spokes (bikeRig.js): light passes between them
function parts(o, disc, out = []) { for (const c of o.children) if (c.visible && !c.userData.cast) { if (c.isMesh && c.castShadow && c.material !== disc && c.geometry.attributes.position?.count) out.push(c); parts(c, disc, out); } return out; }

const own = (hero) => Object.prototype.hasOwnProperty.call(hero, 'cast');      // (the stand-in that brings another bike, hero.js other(), only borrows the shadow of the real one)
export function uncast(hero) { if (!own(hero)) return; for (const o of hero.cast?.all || []) { o.removeFromParent(); o.geometry.dispose(); } hero.cast?.skeleton.dispose(); hero.cast = null; }
// Has to be called whenever a ride begins; does nothing when he still wears the same
export function cast(hero) {
  const L = parts(hero.group, hero.bike?.spin?.D), key = L.map(keyOf).join(); if (hero.cast?.key === key && hero.cast.all.every((o) => o.parent === hero.group)) return; uncast(hero); if (!L.length) return;
  const bones = [], inverses = [], known = new Map(), kinds = new Map(), bone = (b, m, k) => { let i = known.get(k); if (i === undefined) { known.set(k, i = bones.push(b) - 1); inverses.push(m); } return i; };
  for (const o of L) {
    const g = o.geometry, X = g.index, r = g.userData.lists?.shadow || [0, X ? X.count : g.attributes.position.count], m = Array.isArray(o.material) ? o.material[0] : o.material, side = m.shadowSide ?? [THREE.BackSide, THREE.FrontSide, THREE.DoubleSide][m.side];
    let K = kinds.get(side); if (!K) kinds.set(side, K = { m, P: [], B: [], W: [], I: [], at: new Map() });
    if (o.isSkinnedMesh && !K.s) { K.s = true; K.m = m; }      // (a material that is drawn on bones already: no program has to be built for this mesh)
    const s = o.isSkinnedMesh && o.skeleton, bi = o.bindMatrix, si = g.attributes.skinIndex, sw = g.attributes.skinWeight, own = new Map(), num = s && `${s.uuid}${bi.elements.map((q) => q.toFixed(4)).join()}`;
    for (let j = r[0]; j < r[0] + r[1]; j++) {
      const i = X ? X.getX(j) : j; let to = own.get(i);
      if (to === undefined) {
        _v.fromBufferAttribute(g.attributes.position, i); const b = [0, 0, 0, 0], w = [0, 0, 0, 0];
        if (s) for (let c = 0; c < 4; c++) { const q = sw.getComponent(i, c); if (q > 0) { const n = si.getComponent(i, c); b[c] = bone(s.bones[n], new THREE.Matrix4().multiplyMatrices(s.boneInverses[n], bi), `${num}.${n}`); w[c] = q; } } else { b[0] = bone(o, ONE, o.uuid); w[0] = 1; }
        const k = `${_v.x.toFixed(4)},${_v.y.toFixed(4)},${_v.z.toFixed(4)},${b},${w.map((q) => q.toFixed(3))}`; to = K.at.get(k); if (to === undefined) { K.at.set(k, to = K.P.length / 3); K.P.push(_v.x, _v.y, _v.z); K.B.push(...b); K.W.push(...w); } own.set(i, to);
      }
      K.I.push(to);
    }
  }
  const skeleton = new THREE.Skeleton(bones, inverses), all = [];
  for (const K of kinds.values()) {
    const G = new THREE.BufferGeometry(), A = (n, X, T, k) => G.setAttribute(n, new THREE.BufferAttribute(new T(X), k)); A('position', K.P, Float32Array, 3); A('skinIndex', K.B, bones.length > 255 ? Uint16Array : Uint8Array, 4); A('skinWeight', K.W, Float32Array, 4); G.setIndex(new THREE.BufferAttribute(new Uint16Array(K.I), 1));
    const o = new THREE.SkinnedMesh(G, K.m); o.name = 'Cast'; o.bindMode = THREE.DetachedBindMode; o.bind(skeleton, ONE); o.matrixAutoUpdate = o.matrixWorldAutoUpdate = false; o.frustumCulled = false; o.castShadow = true; o.userData.cast = true; o.layers.set(CAST); hero.group.add(o); all.push(o);
  }
  hero.cast = { key, all, skeleton };
}
