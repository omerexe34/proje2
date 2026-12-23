// The list of what is drawn. For every picture three.js goes through the whole tree of things (groups, bones, what is switched off), works out for each how far away it is and sorts them all: a quarter of a
// millisecond on a fast computer, a whole one on a phone, and from one picture to the next hardly anything is different. Here the tree is written down as a list in the order of drawing, and anew only
// when something has been added or taken away. three.js is shown an almost empty town: it sets up light, shadow and picture as always, and when it is about to draw, a hook calls back and the list is drawn.
//   new Walk(quick).render(scene, camera, roots?): one pass. roots: only these branches (the mirror, rear.js)
// What three.js still has to see is whatever has new points: it sends them to the chip while it goes through its own list. Everything else (which things, in which order, with which numbers) is the same
// as before, to the last point of the picture: tools/try/same.mjs
import * as THREE from 'three';

const P = THREE.Object3D.prototype, NONE = P.onBeforeRender, AFTER = P.onAfterRender, PLAIN = THREE.Material.prototype.onBeforeRender, _v = new THREE.Vector4(), _m = new THREE.Matrix4(); let tree = 1, now = 0, count = 0;
for (const k of ['add', 'remove', 'attach']) { const f = P[k]; P[k] = function (...a) { tree++; return f.apply(this, a); }; }
// the order of three.js with the one of lean.js: first by group, then shader by shader
const order = (a, b) => a.go - b.go || a.ro - b.ro || a.p - b.p || a.m - b.m || a.id - b.id, back = (a, b) => a.go - b.go || a.ro - b.ro || b.z - a.z || a.id - b.id;
// Bones are worked out once for each picture, whoever asks (mirror, shadow, picture)
function bones(s) { if (!s._once) { s._once = true; const f = s.update; s.update = function () { if (now !== 0 && this._at === now) return; this._at = now; f.call(this); }; } s.update(); }

export class Walk {
  constructor(quick) {
    Object.assign(this, { q: quick, r: quick.r, F: new THREE.Frustum(), A: [], B: [], few: [], cast: [], busy: false, whole: false, cam: null, scene: null, item: null });
    const h = this.hook = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial()), M = this.r.shadowMap, shadow = M.render, me = this; h.name = 'Hook'; h.isHook = true; h.frustumCulled = false; h.matrixAutoUpdate = false; h.onBeforeRender = () => this._paint();
    // three.js has sent what is new and is about to draw the shadow: now its list is emptied except for the hook
    M.render = function (lights, scene, cam) {
      if (!me.busy || scene !== me.scene) return shadow.call(M, lights, scene, cam); const L = me.r.renderLists.get(scene, 0), O = L.opaque, few = scene.children; for (let i = 0; i < O.length; i++) if (O[i].object === h) me.item = O[i]; O.length = 0; O.push(me.item); L.transmissive.length = L.transparent.length = 0;
      scene.children = me.whole ? me.full : me.cast; try { shadow.call(M, lights, scene, cam); } finally { scene.children = few; }
    };
  }
  // The branch below o as a list: only what is drawn or shines, and what stands above it. N: things, E: where the next branch begins, G: what is known about each thing that is drawn
  _list(o) {
    const had = o._list; if (had && had.tree === tree && had.age === this.q.age) return had; const N = [], E = [], G = [], O = [];
    const go = (c, g) => {
      const i = N.length, draws = c.isMesh || c.isLine || c.isPoints || c.isSprite, light = c.isLight; if (c.isGroup) g = c.renderOrder; N.push(c); E.push(0); let e = null, any = !!(draws || light);
      if (draws) { const m = Array.isArray(c.material) ? null : c.material; e = { o: c, go: g, ro: c.renderOrder, mat: c.material, p: m?._p || 0, m: m?.id ?? 0, tr: m ? m.transparent === true : false, id: c.id, z: 0, on: 0, geo: null, names: [], at: [], src: [], ver: [], age: -1, odd: !m || c.isSprite || c.onAfterRender !== AFTER || (m && m.onBeforeRender !== PLAIN), kids: false }; O.push(e); }
      G.push(e); for (const k of c.children) if (go(k, g)) { any = true; if (e) e.kids = true; } if (!any) { N.length = E.length = G.length = i; return false; } E[i] = N.length; return true;
    }; go(o, 0); return (o._list = { tree, age: this.q.age, N, E, G, O: O.filter((e) => !e.tr).sort(order), order: N.map((c) => c.renderOrder) });
  }
  // Does three.js have to look at the points of a thing? (new ones, other ones, changed ones, or everything is asked again)
  _new(e, o) {
    const g = o.geometry, A = g.attributes; let d = e.age !== this.q.age || g !== e.geo; if (!d) { const N = e.names, L = e.at; for (let i = 0; i < N.length; i++) if (A[N[i]] !== L[i]) { d = true; break; } }
    if (d) { e.age = this.q.age; e.geo = g; e.names = Object.keys(A); e.at = e.names.map((k) => A[k]); e.src = [...new Set([...e.at.map((a) => (a.isInterleavedBufferAttribute ? a.data : a)), o.instanceMatrix, o.instanceColor].filter(Boolean))]; e.ver = e.src.map((s) => s.version); return true; }
    const S = e.src, V = e.ver; for (let i = 0; i < S.length; i++) if (S[i].version !== V[i]) { V[i] = S[i].version; d = true; } return d;
  }
  // What is in view in this branch. → false: something is not as it was written down
  _look(T, mask) {
    const { N, E, G, order: R } = T, n = N.length, { few, cast, F } = this; for (let i = 0; i < n;) {
      const o = N[i], e = G[i]; if (o.visible === false) { i = E[i]; continue; } if (o.renderOrder !== R[i]) return false; i++;
      if (e === null) { if (o.isLight && (o.layers.mask & mask) !== 0) few.push(o); continue; } if (o.castShadow) { cast.push(o); if (e.kids) this.whole = true; } if ((o.layers.mask & mask) === 0) continue; const m = o.material; if (m !== e.mat || (m.transparent === true) !== e.tr) return false; if (m.visible === false || (o.frustumCulled && !o.intersectsFrustum(F))) continue;
      e.on = this.n; if (this._new(e, o)) few.push(o); if (o.isSkinnedMesh) bones(o.skeleton);
      if (e.tr) { const s = o.boundingSphere !== undefined ? o.boundingSphere || (o.computeBoundingSphere(), o.boundingSphere) : o.geometry.boundingSphere || (o.geometry.computeBoundingSphere(), o.geometry.boundingSphere); e.z = _v.set(s.center.x, s.center.y, s.center.z, 1).applyMatrix4(o.matrixWorld).applyMatrix4(_m).z; this.B.push(e); } else if (this.many) this.A.push(e);
    } return true;
  }
  render(scene, cam, roots = null) {
    const r = this.r, keep = scene.children, auto = scene.matrixWorldAutoUpdate, Q = this.q; if (auto) scene.updateMatrixWorld(); if (cam.parent === null && cam.matrixWorldAutoUpdate) cam.updateMatrixWorld(); _m.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse); this.F.setFromProjectionMatrix(_m, THREE.WebGLCoordinateSystem, cam.reversedDepth);
    this.many = !!roots; now = Q.picture || ++count; const top = roots || [scene]; let ok = false; for (let k = 0; k < 3 && !ok; k++) { this.n = ++count; this.A.length = this.B.length = this.few.length = this.cast.length = 0; this.whole = false; ok = true; for (const o of top) { const T = this._list(o); if (!this._look(T, cam.layers.mask)) { ok = false; tree++; break; } if (!roots) { const O = T.O; for (let i = 0; i < O.length; i++) if (O[i].on === this.n) this.A.push(O[i]); } } }
    Q.begin(cam, scene); try {
      if (ok) { if (roots) this.A.sort(order); if (this.B.length > 1) this.B.sort(back); this.few.push(this.hook); this.scene = scene; this.cam = cam; this.full = roots || keep; this.busy = true; } scene.children = ok ? this.few : roots || keep; scene.matrixWorldAutoUpdate = false; r.render(scene, cam);
    } finally { scene.children = keep; scene.matrixWorldAutoUpdate = auto; this.busy = false; this.scene = this.cam = this.full = null; now = 0; Q.end(); }
  }
  _paint() { if (!this.busy) return; const { A, B } = this; for (let i = 0; i < A.length; i++) this._item(A[i]); for (let i = 0; i < B.length; i++) this._item(B[i]); }
  _item(e) {
    const { r, q: Q, cam, scene } = this, o = e.o, m = o.material; if (o.onBeforeRender !== NONE) o.onBeforeRender(r, scene, cam, o.geometry, m, null); const geo = o.geometry;
    if (!e.odd) { const k = o._q; if (k !== undefined && k.mat === m && k.geo === geo && k.age === Q.age) { const C = k.R.cam; if (C[6] || C[7]) { o.modelViewMatrix.multiplyMatrices(cam.matrixWorldInverse, o.matrixWorld); if (C[7]) o.normalMatrix.getNormalMatrix(o.modelViewMatrix); } if (Q.draw(k, o, geo, m, cam)) return; } }
    // three.js's own way, word for word
    o.modelViewMatrix.multiplyMatrices(cam.matrixWorldInverse, o.matrixWorld); o.normalMatrix.getNormalMatrix(o.modelViewMatrix); const L = Array.isArray(m) ? geo.groups.map((g) => [m[g.materialIndex], g]) : [[m, null]];
    for (const [t, g] of L) {
      if (!t || !t.visible) continue; t.onBeforeRender(r, scene, cam, geo, o, g); if (t.transparent === true && t.side === THREE.DoubleSide && t.forceSinglePass === false) { t.side = THREE.BackSide; t.needsUpdate = true; Q.take(cam, scene, geo, t, o, g); t.side = THREE.FrontSide; t.needsUpdate = true; Q.take(cam, scene, geo, t, o, g); t.side = THREE.DoubleSide; } else Q.take(cam, scene, geo, t, o, g);
    } o.onAfterRender(r, scene, cam, geo, m, null);
  }
}
