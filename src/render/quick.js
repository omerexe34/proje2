// The short way from a thing to the graphics chip. three.js asks for every single thing in every picture: has its shader changed, its light, its fog, its points, its thirty numbers? For ninety things that is
// more than half of the time a phone's page has for a picture, and the answer is always no. Here everything is asked once, when a thing has been drawn on three's own way; from then on only what can really
// be another one is looked at: its pictures, its own numbers, where it stands, how much of it is drawn. The commands to the chip are the same, so the picture is the same to the last point (tools/try/same.mjs).
//   begin(camera) … end(): the pass that is drawn this way (the picture of the ride itself; mirror and shadow go three's way). fresh(): everything is asked again (another level, a new trail)
// Whatever is not plain (its shader is being built, its points have been exchanged, something is new) goes three's way for this once and is noted again.
const T2 = 0x8b5e, CUBE = 0x8b60, SHADE = 0x8b62, NUM = new Set([0x1404, 0x1406, 0x8b50, 0x8b51, 0x8b52, 0x8b53, 0x8b54, 0x8b55, 0x8b56, 0x8b5a, 0x8b5b, 0x8b5c]), CAM = ['projectionMatrix', 'viewMatrix', 'cameraPosition', 'isOrthographic', 'toneMappingExposure', 'receiveShadow', 'modelViewMatrix', 'normalMatrix', 'modelMatrix', 'bindMatrix', 'bindMatrixInverse', 'boneTexture', 'directionalShadowMap'];
const plain = (u) => (u.seq ? u.seq.every(plain) : NUM.has(u.type));
// What three.js reads from a material of its own each time (colours, how rough, how shiny, pictures): a number that has changed since is seen here
const LOOK = ['opacity', 'alphaTest', 'emissiveIntensity', 'metalness', 'roughness', 'envMapIntensity', 'clearcoat', 'clearcoatRoughness', 'sheen', 'map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'emissiveMap', 'alphaMap', 'envMap', 'lightMap', 'bumpMap'], look = (m, L, put) => { let i = 0, ok = true; const is = (v) => { if (put) L[i] = v; else if (L[i] !== v) ok = false; i++; }; for (const k of LOOK) is(m[k]); for (const c of [m.color, m.emissive]) if (c) { is(c.r); is(c.g); is(c.b); } if (m.normalScale) { is(m.normalScale.x); is(m.normalScale.y); } return ok; };
const L_ = (L, U) => { for (const u of L) if (!U[u.id]) return false; return true; };
export class Quick {
  constructor(r) {
    Object.assign(this, { r, g: r.getContext(), P: r.properties, st: r.state, info: r.info, on: true, way: false, T: null, cam: null, eye: null, pass: 0, age: 0, mine: false, vao: null, bound: null, prog: null, mat: null, haze: 0, air: [], recs: new Map(), n: 0, seen: new WeakSet() });
    const slow = r.renderBufferDirect, me = this;
    r.renderBufferDirect = function (cam, scene, geo, mat, o, group) {
      const mine = me.way && group === null && cam === me.cam; if (mine) { const k = o._q; if (k && k.mat === mat && k.geo === geo && k.age === me.age && me._draw(k, o, geo, mat)) return; }
      if (me.mine) me._back(mat); slow(cam, scene, geo, mat, o, group); if (mine) me._note(o, geo, mat, scene);
    };
    r.domElement.addEventListener('webglcontextrestored', () => { this.T = null; this.fresh(); });
  }
  begin(cam, scene) {
    const f = scene.fog, h = this.air; if (f && (h[0] !== f || h[1] !== f.color.r || h[2] !== f.color.g || h[3] !== f.color.b || h[4] !== (f.near ?? f.density) || h[5] !== f.far)) { h[0] = f; h[1] = f.color.r; h[2] = f.color.g; h[3] = f.color.b; h[4] = f.near ?? f.density; h[5] = f.far; this.haze++; }
    this.way = this.on; this.cam = cam; this.scene = scene; this.pass++; this.prog = this.mat = null; (this.eye ||= cam.position.clone()).setFromMatrixPosition(cam.matrixWorld);
  }
  end() { if (this.mine) this._back(null); this.way = false; }
  fresh() { const r = this.r; this.age++; this.recs.clear(); this.P = r.properties; this.st = r.state; this.info = r.info; }
  // Back to three's way: its points are bound again, and when it is about to use the shader used here last, it has to send all numbers again
  _back(mat) { this.mine = false; this.g.bindVertexArray(this.vao); const p = mat && this.P.get(mat).currentProgram; if (p) { const R = this.recs.get(p); if (R) R.pass = -1; if (p.program === this.prog) this.st.useProgram(null); } this.prog = this.mat = null; }
  // A thing has just been drawn on three's way: what will be needed for it
  _note(o, geo, mat, scene) {
    const M = this.P.get(mat), p = M.currentProgram, R0 = this.recs.get(p); if (R0) R0.pass = -1; if (o._no === this.age || !p?.lean) return; const own = mat.isMeshStandardMaterial, no = () => { o._no = this.age; };
    if (!o.isMesh || !(mat.isShaderMaterial || own) || mat.wireframe || mat.uniformsGroups?.length || mat.transmission > 0 || o.isBatchedMesh || o.morphTargetInfluences?.length || geo.morphAttributes.position) return no();
    const seq = p.getUniforms().seq, U = M.uniforms; if (!this.T) { this._ask(p, U, seq); return; }
    let R = R0; if (!R) { const m = p.getUniforms().map, L = seq.filter((u) => !CAM.includes(u.id)); const D = m.directionalShadowMap; let at = (D ? D.size || 1 : 0) + (m.boneTexture ? 1 : 0); if (D && !D.told) { D.told = true; const f = D.setValue; D.setValue = (g, v, T) => { D.now = v; f.call(D, g, v, T); }; this.age++; return; }      // (its picture comes from the light, not from the material: from now on it is kept where it can be found)
      R = { p, program: p.program, pass: -1, U: L.filter(plain), S: L.filter((u) => !plain(u)), last: [], cam: CAM.map((k) => m[k]) }; R.at = R.S.map((u) => { const k = at; at += u.size || 1; return k; }); R.ok = R.S.every((u) => !u.seq && u.cache && (u.type === T2 || u.type === SHADE || u.type === CUBE)); R.bone = D ? D.size || 1 : 0; this.recs.set(p, R); }
    if (!R.ok || !L_(R.U, U) || !L_(R.S, U)) return no();
    const I = geo.index, a = p.getAttributes(), names = Object.keys(a).filter((k) => geo.attributes[k]), g = this.g; for (const x of [geo, mat]) if (!this.seen.has(x)) { this.seen.add(x); x.addEventListener('dispose', () => { this.age++; this.seen.delete(x); }); }
    const k = o._q = { mat, geo, R, age: this.age, ver: mat.version, V: R.U.map((u) => U[u.id]), W: R.S.map((u) => U[u.id]), I, iv: I ? I.version : 0, type: I ? (I.array.BYTES_PER_ELEMENT === 4 ? g.UNSIGNED_INT : I.array.BYTES_PER_ELEMENT === 2 ? g.UNSIGNED_SHORT : g.UNSIGNED_BYTE) : 0, size: I ? I.array.BYTES_PER_ELEMENT : 0, names, A: names.map((k) => geo.attributes[k]), im: o.instanceMatrix, ic: o.instanceColor, look: own ? [] : null, fog: mat.fog && scene.fog ? this.haze : -1, bones: !!(o.isSkinnedMesh && R.cam[11]), env: own && mat.envMap === null && scene.environment ? U.envMapIntensity : null, vao: g.getParameter(g.VERTEX_ARRAY_BINDING) };
    if (own) look(mat, k.look, true);
  }
  // The part of three.js that binds pictures shows itself only to the functions that send a number: one of them asks
  _ask(p, U, seq) { const u = seq.find((u) => NUM.has(u.type) && U[u.id]); if (!u || u.asked) return; u.asked = true; const f = u.setValue; u.setValue = (g, v, T) => { if (T?.setTexture2D) { this.T = T; u.setValue = f; } return f.call(u, g, v, T); }; }
  _draw(k, o, geo, mat) {
    const { g, st, T } = this, R = k.R, I = geo.index, A = k.A, N = k.names, at = geo.attributes; if (mat.version !== k.ver || mat.uniformsNeedUpdate || I !== k.I || (I && I.version !== k.iv) || o.instanceMatrix !== k.im || o.instanceColor !== k.ic || (k.fog !== -1 && k.fog !== this.haze) || (k.look !== null && !look(mat, k.look, false))) return false; for (let i = 0; i < A.length; i++) if (at[N[i]] !== A[i]) return false;
    const E = geo.drawRange, a = Math.max(E.start, 0), n = Math.min(E.start + E.count, I ? I.count : at.position.count) - a, c = o.isInstancedMesh ? o.count : geo.isInstancedBufferGeometry ? Math.min(geo.instanceCount, geo._maxInstanceCount ?? Infinity) : 1; if (!(n > 0) || !(c > 0) || c === Infinity) return n <= 0 || c <= 0;
    if (!this.mine) { this.mine = true; this.vao = g.getParameter(g.VERTEX_ARRAY_BINDING); this.bound = null; }
    if (this.prog !== R.program) { st.useProgram(R.program); this.prog = R.program; } const C = R.cam;
    if (R.pass !== this.pass) { R.pass = this.pass; R.last.length = 0; const c = this.cam; C[0]?.setValue(g, c.projectionMatrix); C[1]?.setValue(g, c.matrixWorldInverse); C[2]?.setValue(g, this.eye); C[3]?.setValue(g, c.isOrthographicCamera === true); C[4]?.setValue(g, this.r.toneMappingExposure); }
    const D = C[12]; if (D) { T.setTextureUnits(0); D.setValue(g, D.now, T); } if (k.env) k.env.value = this.scene.environmentIntensity;
    const U = R.U, V = k.V, L = R.last; for (let i = 0; i < U.length; i++) { const v = V[i].value; if (L[i] !== v) { L[i] = v; U[i].setValue(g, v, T); } }
    if (k.bones) { const s = o.skeleton, u = C[11]; if (s.boneTexture === null) s.computeBoneTexture(); C[9]?.setValue(g, o.bindMatrix); C[10]?.setValue(g, o.bindMatrixInverse); const n = R.bone; if (u.cache[0] !== n) { g.uniform1i(u.addr, n); u.cache[0] = n; } T.setTexture2D(s.boneTexture, n); }
    const W = k.W, Q = R.S, P = R.at; for (let i = 0; i < W.length; i++) { const t = W[i].value, u = Q[i], n = P[i]; if (!t || !t.isTexture) { T.setTextureUnits(n); u.setValue(g, t, T); continue; } if (u.cache[0] !== n) { g.uniform1i(u.addr, n); u.cache[0] = n; } if (t.isExternalTexture) st.bindTexture(3553, t.sourceTexture || null, 33984 + n); else if (u.type === CUBE) T.setTextureCube(t, n); else T.setTexture2D(t, n); }
    if (C[5]) C[5].setValue(g, o.receiveShadow); if (C[6]) C[6].setValue(g, o.modelViewMatrix); if (C[7]) C[7].setValue(g, o.normalMatrix); if (C[8]) C[8].setValue(g, o.matrixWorld);
    if (this.mat !== mat) { this.mat = mat; st.setMaterial(mat, o.matrixWorld.determinant() < 0); }
    if (this.bound !== k.vao) { this.bound = k.vao; g.bindVertexArray(k.vao); }
    if (geo.isInstancedBufferGeometry || o.isInstancedMesh) { if (I) g.drawElementsInstanced(4, n, k.type, a * k.size, c); else g.drawArraysInstanced(4, a, n, c); } else if (I) g.drawElements(4, n, k.type, a * k.size); else g.drawArrays(4, a, n);
    this.info.update(n, 4, c); this.n++; return true;
  }
}
