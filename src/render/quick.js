// The short way from a thing to the graphics chip. three.js asks for every single thing in every picture: has its shader changed, its light, its fog, its points, its thirty numbers? For ninety things that is
// more than half of the time a phone's page has for a picture, and the answer is always no. Here everything is asked once, when a thing has been drawn on three's own way; from then on only what can really
// be another one is looked at: its pictures, its own numbers, where it stands, how much of it is drawn. The commands to the chip are the same, so the picture is the same to the last point (tools/try/same.mjs, twice.mjs).
//   render(scene, camera, roots?): a pass that is drawn this way (the picture of the ride with its shadow, the mirror), what and in which order: walk.js. fresh(): everything is asked again (another level, a new trail)
// Numbers that many things have in common (camera apart: light, haze, time, wind, mud) are looked at once for each pass and get a stamp when they have changed; a shader that has the stamp has the number.
// Whatever is not plain (its shader is being built, its points have been exchanged, something is new) goes three's way for this once and is noted again.
import { Walk } from './walk.js';

const T2 = 0x8b5e, CUBE = 0x8b60, SHADE = 0x8b62, NUM = new Set([0x1404, 0x1406, 0x8b50, 0x8b51, 0x8b52, 0x8b53, 0x8b54, 0x8b55, 0x8b56, 0x8b5a, 0x8b5b, 0x8b5c]), CAM = ['projectionMatrix', 'viewMatrix', 'cameraPosition', 'isOrthographic', 'toneMappingExposure', 'receiveShadow', 'modelViewMatrix', 'normalMatrix', 'modelMatrix', 'bindMatrix', 'bindMatrixInverse', 'boneTexture', 'directionalShadowMap'];
const MORPH = ['morphTargetsTexture', 'morphTargetsTextureSize', 'morphTargetBaseInfluence', 'morphTargetInfluences'], OWN = new Set([...CAM, ...MORPH]);      // what three.js sends by itself, not from the list of the material
const plain = (u) => (u.seq ? u.seq.every(plain) : NUM.has(u.type));
// What three.js reads from a material of its own each time (colours, how rough, how shiny, pictures): a number that has changed since is seen here
const LOOK = ['alphaTest', 'emissiveIntensity', 'metalness', 'roughness', 'envMapIntensity', 'clearcoat', 'clearcoatRoughness', 'sheen', 'map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'emissiveMap', 'alphaMap', 'envMap', 'lightMap', 'bumpMap'], look = (m, L, put) => { let i = 0, ok = true; const is = (v) => { if (put) L[i] = v; else if (L[i] !== v) ok = false; i++; }; for (const k of LOOK) is(m[k]); for (const c of [m.color, m.emissive]) if (c) { is(c.r); is(c.g); is(c.b); } if (m.normalScale) { is(m.normalScale.x); is(m.normalScale.y); } return ok; };
const L_ = (L, U) => { for (const u of L) if (!U[u.id]) return false; return true; };
// Some values come from the light or from the points of a mesh and not from the material: from now on they are kept where they can be found (u.now)
const tell = (u) => { if (!u || u.told) return true; u.told = true; const f = u.setValue; u.setValue = (g, v, T) => { u.now = v; f.call(u, g, v, T); }; return false; };
export const listen = (p) => { const m = p.getUniforms().map; tell(m.directionalShadowMap); tell(m.morphTargetsTexture); tell(m.morphTargetsTextureSize); };
// Puts the numbers of a value one after the other into c and notices whether one of them has changed
let at = 0, other = false; const put = (c, x) => { if (c[at] !== x) { c[at] = x; other = true; } at++; };
function read(v, c) {
  if (typeof v === 'number' || typeof v === 'boolean') put(c, +v); else if (!v) return; else if (v.isVector4) { put(c, v.x); put(c, v.y); put(c, v.z); put(c, v.w); } else if (v.isVector3) { put(c, v.x); put(c, v.y); put(c, v.z); } else if (v.isColor) { put(c, v.r); put(c, v.g); put(c, v.b); } else if (v.isVector2) { put(c, v.x); put(c, v.y); }
  else if (v.elements) { const e = v.elements; for (let i = 0; i < e.length; i++) put(c, e[i]); } else if (Array.isArray(v) || ArrayBuffer.isView(v)) for (let i = 0; i < v.length; i++) read(v[i], c); else for (const k in v) read(v[k], c);
}
export class Quick {
  constructor(r) {
    Object.assign(this, { r, g: r.getContext(), P: r.properties, st: r.state, info: r.info, on: true, way: false, T: null, main: null, cam: null, eye: null, pass: 0, age: 0, mine: false, vao: null, bound: null, prog: null, mat: null, haze: 0, air: [], recs: new Map(), n: 0, seen: new WeakSet(), known: new Map(), watch: [], stamp: 0, asked: -1, picture: 0 });
    this.slow = r.renderBufferDirect; const me = this;
    r.renderBufferDirect = function (cam, scene, geo, mat, o, group) {
      if (o.isHook === true) return;      // (walk.js has drawn everything already)
      if (me.way && group === null) { const main = cam === me.main; if (main || (scene === null && mat.isMeshDepthMaterial === true)) { const k = main ? o._q : o._qs; if (k !== undefined && k.mat === mat && k.geo === geo && k.age === me.age && me.draw(k, o, geo, mat, cam)) return; me.take(cam, scene, geo, mat, o, group, main); return; } }
      me._long(cam, scene, geo, mat, o, group);
    };
    this.walk = new Walk(this);
    r.domElement.addEventListener('webglcontextrestored', () => { this.T = null; this.fresh(); });
  }
  // One pass. on = false (tools): as three.js does it
  render(scene, cam, roots = null) { if (this.on) { this.walk.render(scene, cam, roots); return; } const keep = scene.children; if (roots) scene.children = roots; try { this.r.render(scene, cam); } finally { scene.children = keep; } }
  begin(cam, scene) {
    const f = scene.fog, h = this.air; if (f && (h[0] !== f || h[1] !== f.color.r || h[2] !== f.color.g || h[3] !== f.color.b || h[4] !== (f.near ?? f.density) || h[5] !== f.far)) { h[0] = f; h[1] = f.color.r; h[2] = f.color.g; h[3] = f.color.b; h[4] = f.near ?? f.density; h[5] = f.far; this.haze++; }
    this.way = this.on; this.main = cam; this.scene = scene; this._turn(cam);
  }
  // From here on it is this camera that looks: first the sun for the shadow, then the one of the picture
  _turn(cam) { this.cam = cam; this.pass++; this.prog = this.mat = null; (this.eye ||= cam.position.clone()).setFromMatrixPosition(cam.matrixWorld); }
  end() { if (this.mine) this._back(null); this.way = false; }
  fresh() { const r = this.r; this.age++; this.recs.clear(); this.known.clear(); this.watch.length = 0; this.P = r.properties; this.st = r.state; this.info = r.info; }
  // Three's own way. Whatever it sends to a shader is not known here: that shader gets all its numbers again
  _long(cam, scene, geo, mat, o, group) { if (this.mine) this._back(mat); this.slow(cam, scene, geo, mat, o, group); const p = this.P.get(mat).currentProgram, R = p && this.recs.get(p); if (R) { R.pass = -1; R.have.fill(0); R.inf = null; } }
  take(cam, scene, geo, mat, o, group, main = true) { if (cam !== this.cam) this._turn(cam); this._long(cam, scene, geo, mat, o, group); if (group === null) this._note(o, geo, mat, main); }
  // Back to three's way: its points are bound again, and when it is about to use the shader used here last, it has to send all numbers again
  _back(mat) { this.mine = false; this.g.bindVertexArray(this.vao); const p = mat && this.P.get(mat).currentProgram; if (p && p.program === this.prog) this.st.useProgram(null); this.prog = this.mat = null; }
  // A value that belongs to more than one material is watched
  _share(v, mat) { let s = this.known.get(v); if (!s) this.known.set(v, (s = { v, mat, n: 0, c: null })); else if (s.n === 0 && s.mat !== mat) { s.n = ++this.stamp; s.c = []; at = 0; read(v.value, s.c); this.watch.push(s); } return s; }
  _ask1() { this.asked = this.pass; for (const s of this.watch) { at = 0; other = false; read(s.v.value, s.c); if (other) s.n = ++this.stamp; } }
  // A thing has just been drawn on three's way: what will be needed for it
  _note(o, geo, mat, main) {
    const M = this.P.get(mat), p = M.currentProgram, no = () => { if (main) o._no = this.age; else o._nos = this.age; }; if ((main ? o._no : o._nos) === this.age || !p?.lean) return; const own = mat.isMeshStandardMaterial === true, deep = mat.isMeshDepthMaterial === true;
    if (!o.isMesh || !(mat.isShaderMaterial || own || deep) || mat.wireframe || mat.uniformsGroups?.length || mat.transmission > 0 || o.isBatchedMesh || (o.isInstancedMesh && o.morphTexture)) return no();
    const seq = p.getUniforms().seq, m = p.getUniforms().map, U = M.uniforms, A = geo.morphAttributes, mo = !!(A.position || A.normal || A.color); if (!this.T) { this._ask(p, U, seq); return; } if (![m.directionalShadowMap, m.morphTargetsTexture, m.morphTargetsTextureSize].every(tell)) return; if (mo && (!m.morphTargetsTexture || !o.morphTargetInfluences)) return no();
    let R = this.recs.get(p); if (!R) {
      const L = seq.filter((u) => !OWN.has(u.id)), D = m.directionalShadowMap; let n = (D ? D.size || 1 : 0) + (m.boneTexture ? 1 : 0) + (m.morphTargetsTexture ? 1 : 0);
      R = { p, program: p.program, pass: -1, U: L.filter(plain), S: L.filter((u) => !plain(u)), last: [], have: null, inf: null, cam: CAM.map((k) => m[k]), mo: MORPH.map((k) => m[k]), bone: D ? D.size || 1 : 0 }; R.pose = R.bone + (m.boneTexture ? 1 : 0); R.have = new Float64Array(R.U.length); R.at = R.S.map((u) => { const k = n; n += u.size || 1; return k; }); R.ok = R.S.every((u) => !u.seq && u.cache && (u.type === T2 || u.type === SHADE || u.type === CUBE)); this.recs.set(p, R);
    }
    if (!R.ok || !L_(R.U, U) || !L_(R.S, U)) return no();
    const I = geo.index, a = p.getAttributes(), names = Object.keys(a).filter((k) => geo.attributes[k]), g = this.g, V = R.U.map((u) => U[u.id]); for (const x of [geo, mat]) if (!this.seen.has(x)) { this.seen.add(x); x.addEventListener('dispose', () => { this.age++; this.seen.delete(x); }); }
    const k = { mat, geo, R, age: this.age, ver: mat.version, V, H: V.map((v) => this._share(v, mat)), W: R.S.map((u) => U[u.id]), I, iv: I ? I.version : 0, type: I ? (I.array.BYTES_PER_ELEMENT === 4 ? g.UNSIGNED_INT : I.array.BYTES_PER_ELEMENT === 2 ? g.UNSIGNED_SHORT : g.UNSIGNED_BYTE) : 0, size: I ? I.array.BYTES_PER_ELEMENT : 0, names, A: names.map((q) => geo.attributes[q]), im: o.instanceMatrix, ic: o.instanceColor, look: own ? [] : null, clear: own || deep ? U.opacity || null : null, fog: mat.fog && this.scene.fog ? this.haze : -1, bones: !!(o.isSkinnedMesh && R.cam[11]), env: own && mat.envMap === null && this.scene.environment ? U.envMapIntensity : null, vao: g.getParameter(g.VERTEX_ARRAY_BINDING), deep, mo: mo ? { tex: R.mo[0].now, size: R.mo[1]?.now, rel: geo.morphTargetsRelative } : null };
    if (own) look(mat, k.look, true); if (main) o._q = k; else o._qs = k;
  }
  // The part of three.js that binds pictures shows itself only to the functions that send a number: one of them asks
  _ask(p, U, seq) { const u = seq.find((u) => NUM.has(u.type) && U[u.id]); if (!u || u.asked) return; u.asked = true; const f = u.setValue; u.setValue = (g, v, T) => { if (T?.setTexture2D) { this.T = T; u.setValue = f; } return f.call(u, g, v, T); }; }
  draw(k, o, geo, mat, cam) {
    const { g, st, T } = this, R = k.R, I = geo.index, A = k.A, N = k.names, at = geo.attributes; if (mat.version !== k.ver || mat.uniformsNeedUpdate || I !== k.I || (I && I.version !== k.iv) || o.instanceMatrix !== k.im || o.instanceColor !== k.ic || (k.fog !== -1 && k.fog !== this.haze) || (k.look !== null && !look(mat, k.look, false))) return false; for (let i = 0; i < A.length; i++) if (at[N[i]] !== A[i]) return false;
    const E = geo.drawRange, a = Math.max(E.start, 0), n = Math.min(E.start + E.count, I ? I.count : at.position.count) - a, c = o.isInstancedMesh ? o.count : geo.isInstancedBufferGeometry ? Math.min(geo.instanceCount, geo._maxInstanceCount ?? Infinity) : 1; if (!(n > 0) || !(c > 0) || c === Infinity) return n <= 0 || c <= 0;
    if (cam !== this.cam) this._turn(cam); if (!this.mine) { this.mine = true; this.vao = g.getParameter(g.VERTEX_ARRAY_BINDING); this.bound = null; } if (this.asked !== this.pass) this._ask1();
    if (this.prog !== R.program) { st.useProgram(R.program); this.prog = R.program; } const C = R.cam;
    if (R.pass !== this.pass) { R.pass = this.pass; R.last.length = 0; const c = this.cam; C[0]?.setValue(g, c.projectionMatrix); C[1]?.setValue(g, c.matrixWorldInverse); C[2]?.setValue(g, this.eye); C[3]?.setValue(g, c.isOrthographicCamera === true); C[4]?.setValue(g, this.r.toneMappingExposure); }
    const D = C[12]; if (D) { T.setTextureUnits(0); D.setValue(g, D.now, T); } if (k.env) k.env.value = this.scene.environmentIntensity; if (k.clear !== null) k.clear.value = mat.opacity;
    const U = R.U, V = k.V, H = k.H, X = R.have, L = R.last; for (let i = 0; i < U.length; i++) { const s = H[i].n; if (s !== 0) { if (X[i] !== s) { X[i] = s; L[i] = null; U[i].setValue(g, V[i].value, T); } } else { const v = V[i].value; if (L[i] !== v) { L[i] = v; X[i] = 0; U[i].setValue(g, v, T); } } }
    if (k.bones) { const s = o.skeleton, u = C[11]; if (s.boneTexture === null) s.computeBoneTexture(); C[9]?.setValue(g, o.bindMatrix); C[10]?.setValue(g, o.bindMatrixInverse); const n = R.bone; if (u.cache[0] !== n) { g.uniform1i(u.addr, n); u.cache[0] = n; } T.setTexture2D(s.boneTexture, n); }
    if (k.mo !== null) this._pose(k.mo, R, o.morphTargetInfluences);
    const W = k.W, Q = R.S, P = R.at; for (let i = 0; i < W.length; i++) { const t = W[i].value, u = Q[i], n = P[i]; if (!t || !t.isTexture) { T.setTextureUnits(n); u.setValue(g, t, T); continue; } if (u.cache[0] !== n) { g.uniform1i(u.addr, n); u.cache[0] = n; } if (t.isExternalTexture) st.bindTexture(3553, t.sourceTexture || null, 33984 + n); else if (u.type === CUBE) T.setTextureCube(t, n); else T.setTexture2D(t, n); }
    if (C[5]) C[5].setValue(g, o.receiveShadow); if (C[6]) C[6].setValue(g, o.modelViewMatrix); if (C[7]) C[7].setValue(g, o.normalMatrix); if (C[8]) C[8].setValue(g, o.matrixWorld);
    if (this.mat !== mat || k.deep) { this.mat = mat; st.setMaterial(mat, o.matrixWorld.determinant() < 0); }      // (all shadows are drawn with one material, whose side changes from thing to thing)
    if (this.bound !== k.vao) { this.bound = k.vao; g.bindVertexArray(k.vao); }
    if (geo.isInstancedBufferGeometry || o.isInstancedMesh) { if (I) g.drawElementsInstanced(4, n, k.type, a * k.size, c); else g.drawArraysInstanced(4, a, n, c); } else if (I) g.drawElements(4, n, k.type, a * k.size); else g.drawArrays(4, a, n);
    this.info.update(n, 4, c); this.n++; return true;
  }
  // Faces that blink and talk, hands that close: the picture with the other shapes of a mesh, and how much of each
  _pose(m, R, I) {
    const g = this.g, [t, size, base, all] = R.mo, n = R.pose; let s = 0; for (let i = 0; i < I.length; i++) s += I[i]; base?.setValue(g, m.rel ? 1 : 1 - s); let F = R.inf, same = F !== null && F.length === I.length; for (let i = 0; same && i < I.length; i++) same = F[i] === I[i];
    if (!same) { if (F === null || F.length !== I.length) F = R.inf = new Float64Array(I.length); for (let i = 0; i < I.length; i++) F[i] = I[i]; all?.setValue(g, I); } if (t.cache[0] !== n) { g.uniform1i(t.addr, n); t.cache[0] = n; } this.T.setTexture2DArray(m.tex, n); if (size) size.setValue(g, m.size);
  }
}
