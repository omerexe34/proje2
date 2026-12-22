// Scenery models with light baked into their pictures: loading, drawing, and thousands of placed copies.
// Material names from the baker: BK_* solid (alpha = paint mask: 1 as baked … 0.5 freely colourable), BA_* cut-out, BE_* glows at night.
import * as THREE from 'three';
import { U, FOG_V, SHADOW_V, SHADOW_F, WHITE } from './globals.js';
import { loadGLB, dropGLB } from '../core/assets.js';

const VS = /* glsl */`
#ifdef MOVE
  attribute vec4 color; uniform float uTime; uniform vec4 uWind; uniform float uCheer;
#endif
attribute vec4 iA, iB, iC, iT;
varying vec2 vUv; varying vec4 vFog; varying vec3 vTint;
${FOG_V}
#ifdef SHADOW
${SHADOW_V}
#endif
void main() {
  vec4 p = vec4( position, 1.0 ); vec3 w = vec3( dot( iA, p ), dot( iB, p ), dot( iC, p ) );
  #ifdef MOVE
    float ph = iT.w * 6.283 + dot( w.xz, vec2( 0.13, 0.21 ) ), g = 0.6 + 0.4 * sin( uTime * 1.1 + ph * 1.3 ) + 0.25 * sin( uTime * 2.7 + ph * 3.1 );
    w.xz += uWind.xy * uWind.z * color.r * ( 0.16 * g + 0.05 * sin( uTime * 5.3 + w.y * 2.1 + ph * 5.0 ) ); w.y -= color.r * color.r * 0.03 * g;
    w.y += color.g * uCheer * 0.30 * abs( sin( uTime * ( 5.2 + 1.6 * iT.w ) + ph ) ); w.x += color.b * ( 0.35 + 0.65 * uCheer ) * 0.17 * sin( uTime * ( 7.0 + 2.0 * iT.w ) + ph * 2.0 );
  #endif
  vUv = uv; vTint = iT.rgb; vFog = fogOf( w - cameraPosition );
  #ifdef SHADOW
    vSh = shadowCoord( w );
  #endif
  gl_Position = projectionMatrix * viewMatrix * vec4( w, 1.0 );
}`;
const FS = /* glsl */`
uniform sampler2D map; uniform vec4 uMix; varying vec2 vUv; varying vec4 vFog; varying vec3 vTint;
#ifdef SHADOW
${SHADOW_F}
#endif
void main() {
  vec4 t = texture2D( map, vUv ); float a = 1.0;
  #ifdef CUT
    #ifdef A2C
      a = clamp( ( t.a - 0.5 ) / max( fwidth( t.a ), 1e-4 ) + 0.5, 0.0, 1.0 ); if( a < 0.02 ) discard;
    #else
      if( t.a < 0.5 ) discard;
    #endif
  #else
    t.rgb *= mix( vec3( 1.0 ), vTint, clamp( ( 1.0 - t.a ) * 2.0, 0.0, 1.0 ) );
  #endif
  #ifdef DIM
    t.rgb *= DIM;
  #endif
  #ifdef SHADOW
    t.rgb *= heroShadow( uMix.x );
  #endif
  gl_FragColor = vec4( t.rgb * uMix.y * ( 1.0 - vFog.a ) + vFog.rgb, a );
}`;
export const cheer = { value: 0.25 };

export function bakedMaterial(map, { cut = false, move = false, shadow = true, soft = true, a2c = true, glow = 1, dim = null } = {}) {
  const defines = {}; if (dim) defines.DIM = `vec3( ${dim.map((q) => q.toFixed(3)).join(', ')} )`; if (cut) { defines.CUT = 1; if (a2c) defines.A2C = 1; } if (move) defines.MOVE = 1; if (shadow) defines.SHADOW = 1; if (soft) defines.SOFT = 1;
  const m = new THREE.ShaderMaterial({ vertexShader: VS, fragmentShader: FS, defines, uniforms: { ...U, map: { value: map || WHITE }, uMix: { value: new THREE.Vector4(1, glow, 0, 0) }, uCheer: cheer }, fog: false, toneMapped: false, side: cut ? THREE.DoubleSide : THREE.FrontSide }); m.alphaToCoverage = cut && a2c; return m;
}

// Simpler versions for the distance: same points and pictures, fewer triangles. Without the helper (very old browsers) everything stays as it is.
let simp = null; const simplifier = () => simp || (simp = import('three/addons/libs/meshopt_simplifier.module.js').then(async (m) => { await m.MeshoptSimplifier.ready; return m.MeshoptSimplifier.supported ? m.MeshoptSimplifier : null; }).catch(() => null));
function simpler(S, g, err, uvw = 1.5) {
  const I = g.index.array, P = g.attributes.position.array, U = g.attributes.uv; if (!U || I.length < 900) return null; const n = P.length / 3, uv = new Float32Array(n * 2); for (let i = 0; i < n * 2; i++) uv[i] = U.array[i] / 65535;
  const [J] = S.simplifyWithAttributes(new Uint32Array(I), P, 3, uv, 2, [uvw, uvw], null, 0, err, ['ErrorAbsolute', 'Prune']); if (J.length > I.length * 0.8) return null; const r = new THREE.BufferGeometry(); for (const k in g.attributes) r.setAttribute(k, g.attributes[k]); r.setIndex(new THREE.BufferAttribute(n < 65536 ? new Uint16Array(J) : J, 1)); return r;
}

// Fewer triangles for a model that is always near (the bike): err in metres, so small that nobody sees it. Works on the meshes below root.
export async function slim(root, err) {
  const S = await simplifier(); if (!S) return 0; let n = 0; root.traverse((o) => {
    const g = o.geometry, I = g?.index?.array, P = g?.attributes.position, N = g?.attributes.normal, U = g?.attributes.uv; if (!o.isMesh || o.isSkinnedMesh || !I || I.length < 450 || !N) return;
    const k = P.count, p = new Float32Array(k * 3), a = new Float32Array(k * 5); for (let i = 0; i < k; i++) { p[i * 3] = P.getX(i); p[i * 3 + 1] = P.getY(i); p[i * 3 + 2] = P.getZ(i); a[i * 5] = N.getX(i); a[i * 5 + 1] = N.getY(i); a[i * 5 + 2] = N.getZ(i); if (U) { a[i * 5 + 3] = U.getX(i); a[i * 5 + 4] = U.getY(i); } }
    const [J] = S.simplifyWithAttributes(new Uint32Array(I), p, 3, a, 5, [0.004, 0.004, 0.004, 0.08, 0.08], null, 0, err, ['ErrorAbsolute']); n += (I.length - J.length) / 3; if (J.length < I.length * 0.95) { o.geometry = g.clone(); o.geometry.setIndex(new THREE.BufferAttribute(k < 65536 ? new Uint16Array(J) : J, 1)); }
  }); return n;
}

// The shadow of a detailed model needs only its outline: a second, much coarser index list behind the first one is used while the shadow is drawn
export async function slimShadow(root, err = 0.006) {
  const S = await simplifier(); if (!S) return 0; let n = 0; root.traverse((o) => {
    const g = o.geometry, I = g?.index?.array, P = g?.attributes.position; if (!o.isMesh || !o.castShadow || !I || I.length < 3000 || g.groups.length > 1 || o.onBeforeShadow !== THREE.Object3D.prototype.onBeforeShadow) return;
    const k = P.count, p = new Float32Array(k * 3); for (let i = 0; i < k; i++) { p[i * 3] = P.getX(i); p[i * 3 + 1] = P.getY(i); p[i * 3 + 2] = P.getZ(i); }
    const [J] = S.simplify(new Uint32Array(I), p, 3, 0, err, ['ErrorAbsolute', 'Prune']); if (J.length > I.length * 0.7) return; n += (I.length - J.length) / 3; const all = new I.constructor(I.length + J.length); all.set(I); all.set(J, I.length);
    const G = o.geometry = g.clone(); G.setIndex(new THREE.BufferAttribute(all, 1)); G.setDrawRange(0, I.length); o.onBeforeShadow = () => G.setDrawRange(I.length, J.length); o.onAfterShadow = () => G.setDrawRange(0, I.length);
  }); return n;
}

// Weak phones get the pictures at half size: a quarter of the memory
async function half(t) { const i = t.image; if (!i?.close || !self.createImageBitmap || i.width < 512) return; try { t.image = await createImageBitmap(i, { resizeWidth: i.width >> 1, resizeHeight: i.height >> 1, resizeQuality: 'medium', premultiplyAlpha: 'none', colorSpaceConversion: 'none' }); i.close(); t.needsUpdate = true; } catch { /* keeps the large one */ } }

// One model of a kit: { name, parts: [{ geometry, material }], w, h, d, x0, … extras }
export class Kits {
  constructor(stage, { base = 'assets/models/', dim = {}, err = 0.07 } = {}) { this.stage = stage; this.dim = dim; this.err = err; this.base = base; this.models = new Map(); this.mats = new Map(); this.missing = new Set(); }
  async load(name) {
    let g; try { g = await loadGLB(name.includes('/') ? name : `${this.base}kit_${name}.glb`); } catch (e) { console.warn(`kit ${name}: ${e.message}`); (this.failed = this.failed || []).push(name); return false; } const q = this.stage.q, jobs = []; g.scene.updateMatrixWorld(true);
    g.scene.traverse((o) => {
      if (!o.isMesh) return; const src = o.material, cut = src.name.startsWith('BA_'), move = !!o.geometry.attributes.color, key = src.uuid + (move ? 'm' : '');
      if (!this.mats.has(key)) { const t = src.map; if (t) { if (q.lod <= 0.5) jobs.push(half(t)); t.colorSpace = THREE.NoColorSpace; t.anisotropy = q.aniso; t.needsUpdate = true; } this.mats.set(key, bakedMaterial(t, { cut, move, soft: q.soft, a2c: q.a2c, dim: this.dim[name] })); }
      const geo = plain(o); let id = o; while (id.parent && id.parent !== g.scene) id = id.parent; let M = this.models.get(id.name); if (!M || M.src !== g.scene) { const u = id.userData, b = new THREE.Box3().setFromBufferAttribute(geo.attributes.position); M = { name: id.name, kit: name, src: g.scene, parts: [], ...u, w: u.w ?? b.max.x - b.min.x, h: u.h ?? b.max.y, d: u.d ?? b.max.z - b.min.z, x0: u.x0 ?? b.min.x, box: b }; this.models.set(id.name, M); } else { geo.computeBoundingBox(); M.box.union(geo.boundingBox); }
      M.parts.push({ geometry: geo, material: this.mats.get(key) });
    });
    (this.files = this.files || []).push(name.includes('/') ? name : `${this.base}kit_${name}.glb`); await Promise.all(jobs); const t0 = performance.now(), S = await simplifier(); if (S) for (const M of this.models.values()) if (M.src === g.scene) { const far = M.parts.map((p) => ({ geometry: simpler(S, p.geometry, this.err), material: p.material })); if (far.some((p) => p.geometry)) M.far = far.map((p, i) => (p.geometry ? p : M.parts[i])); if (M.top || M.surf || M.lip) continue; /* what is ridden on must not lose its boards */ const base = M.far || M.parts, mini = base.map((p) => ({ geometry: p.material.defines.CUT ? null : simpler(S, p.geometry, Math.max(0.35, Math.min(0.5, M.h * 0.055)), 0.22), material: p.material })); if (mini.some((p) => p.geometry)) M.mini = mini.map((p, i) => (p.geometry ? p : base[i])); }
    Kits.ms = (Kits.ms || 0) + performance.now() - t0; return true;
  }
  // Far trees as two crossed pictures of themselves, taken once while loading: 4 triangles instead of 2000. `at`: from how far on (× near)
  cards(names, at = 1.5) {
    const L = names.map((n) => this.models.get(n)).filter(Boolean), R = this.stage.renderer; if (!L.length) return; const cw = this.stage.q.tex > 600 ? 256 : 128, ch = cw * 2, cols = 8, rows = Math.ceil(L.length * 2 / cols), W = cols * cw, H = rows * ch, big = Math.max(...L.map((M) => M.h));
    const rt = this.rtCards = new THREE.WebGLRenderTarget(W, H, { generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, depthBuffer: true }); rt.texture.colorSpace = THREE.NoColorSpace; rt.texture.anisotropy = this.stage.q.aniso;
    const old = R.getRenderTarget(), col = R.getClearColor(new THREE.Color()), al = R.getClearAlpha(), auto = R.autoClear, sc = new THREE.Scene(), cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 60), one = (v) => new THREE.InstancedBufferAttribute(new Float32Array(v), 4), mats = [];
    R.autoClear = false; R.setRenderTarget(rt); R.setClearColor(0x16301c, 0); R.clear(); const material = bakedMaterial(rt.texture, { cut: true, soft: this.stage.q.soft, a2c: this.stage.q.a2c });
    L.forEach((M, i) => {
      const b = M.box, hw = Math.max(-b.min.x, b.max.x, -b.min.z, b.max.z) * 1.02, y0 = Math.min(0, b.min.y), y1 = b.max.y * 1.01; sc.clear(); for (const p of M.parts) { const u = p.material.uniforms, m = bakedMaterial(u.map.value, { cut: !!p.material.defines.CUT, shadow: false, a2c: false }); mats.push(m); const g = new THREE.InstancedBufferGeometry(); g.index = p.geometry.index; for (const k in p.geometry.attributes) g.setAttribute(k, p.geometry.attributes[k]); g.instanceCount = 1; g.setAttribute('iA', one([1, 0, 0, 0])); g.setAttribute('iB', one([0, 1, 0, 0])); g.setAttribute('iC', one([0, 0, 1, 0])); g.setAttribute('iT', one([1, 1, 1, 0])); const o = new THREE.Mesh(g, m); o.frustumCulled = false; sc.add(o); }
      cam.left = -hw; cam.right = hw; cam.top = y1; cam.bottom = y0; cam.updateProjectionMatrix(); const P = [], U = [], I = [];
      for (const [k, d] of [[0, -1], [1, 1]]) {                       // 0: seen from behind (−X), 1: from the right side (+Z)
        const c = (i * 2 + k) % cols, w = Math.floor((i * 2 + k) / cols), v = P.length / 3; if (k) cam.position.set(0, 0, d * 20); else cam.position.set(d * 20, 0, 0); cam.up.set(0, 1, 0); cam.lookAt(0, 0, 0); cam.updateMatrixWorld(); rt.viewport.set(c * cw, w * ch, cw, ch); R.setRenderTarget(rt); R.render(sc, cam);
        const u0 = (c * cw + 1) / W, u1 = ((c + 1) * cw - 1) / W, v0 = (w * ch + 1) / H, v1 = ((w + 1) * ch - 1) / H; for (const [a, y] of [[-1, 0], [1, 0], [1, 1], [-1, 1]]) { const q = a * hw; P.push(...(k ? [q, y ? y1 : y0, 0] : [0, y ? y1 : y0, q])); U.push(a < 0 ? u0 : u1, y ? v1 : v0); } I.push(v, v + 1, v + 2, v, v + 2, v + 3);
      }
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(P), 3)); g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(U), 2)); g.setIndex(I); M.far = M.far || M.parts; M.mini = [{ geometry: g, material }]; M.card = at;
    });
    rt.viewport.set(0, 0, W, H); R.setRenderTarget(rt); R.setRenderTarget(old); R.setClearColor(col, al); R.autoClear = auto; for (const m of mats) m.dispose();
  }
  get(name) { const m = this.models.get(name); if (!m) this.missing.add(name); return m; }
  has(name) { return this.models.has(name); }
  // All names that start with one of the given beginnings
  like(...p) { return [...this.models.keys()].filter((k) => p.some((q) => k.startsWith(q))); }
  // Once every picture is on the graphics chip, the unpacked copies in the main memory are let go (about 120 MB for one city)
  release() { if (window.__plain) return; const P = this.stage.renderer.properties; for (const m of this.mats.values()) { const t = m.uniforms.map.value; if (t?.image?.close && P.get(t).__webglTexture) t.image.close(); } for (const f of this.files || []) dropGLB(f); this.files = []; }
  dispose() { this.rtCards?.dispose(); for (const f of this.files || []) dropGLB(f); for (const m of this.mats.values()) { if (m.uniforms.map.value?.isTexture) m.uniforms.map.value.dispose(); m.dispose(); } for (const M of this.models.values()) for (const p of M.parts) p.geometry.dispose(); this.models.clear(); this.mats.clear(); }
}
// Geometry in metres, without the scaling the file format uses to save space
function plain(o) {
  const g = o.geometry, P = g.attributes.position, n = P.count, a = new Float32Array(n * 3), v = new THREE.Vector3(), r = new THREE.BufferGeometry(); for (let i = 0; i < n; i++) { v.fromBufferAttribute(P, i).applyMatrix4(o.matrixWorld); a[i * 3] = v.x; a[i * 3 + 1] = v.y; a[i * 3 + 2] = v.z; }
  r.setAttribute('position', new THREE.BufferAttribute(a, 3)); const T = g.attributes.uv; if (T) { const u = new Uint16Array(n * 2); for (let i = 0; i < n; i++) { u[i * 2] = Math.round(Math.min(1, Math.max(0, T.getX(i))) * 65535); u[i * 2 + 1] = Math.round(Math.min(1, Math.max(0, T.getY(i))) * 65535); } r.setAttribute('uv', new THREE.BufferAttribute(u, 2, true)); }
  const C = g.attributes.color; if (C) { const c = new Uint8Array(n * 4); for (let i = 0; i < n; i++) { c[i * 4] = C.getX(i) * 255; c[i * 4 + 1] = C.getY(i) * 255; c[i * 4 + 2] = C.getZ(i) * 255; c[i * 4 + 3] = 255; } r.setAttribute('color', new THREE.BufferAttribute(c, 4, true)); } r.setIndex(g.index); return r;
}

// Placed copies. Every model keeps its copies sorted along the trail; only those in view are handed to the graphics chip.
export class Placer {
  constructor(scene) { this.scene = scene; this.lists = new Map(); this.batches = []; this.n = 0; this.low = true; this.x = 0; this.near = 26; }
  // slope: the model is sheared so that it follows a street that rises (+) or falls (-) by that much per metre
  add(model, { x = 0, y = 0, z = 0, rot = 0, scale = 1, sy = 1, slope = 0, tint = null, order = 0 } = {}) {
    if (!model) return null; let L = this.lists.get(model); if (!L) this.lists.set(model, L = []); const c = Math.cos(rot) * scale, s = Math.sin(rot) * scale, b = model.box, e = { x, y, z, rot, scale, slope, tint, order, model, on: true }; e.m = [c, 0, s, x, slope * c, scale * sy, slope * s, y, -s, 0, c, z];
    let lo = 1e9, hi = -1e9; for (const px of [b.min.x, b.max.x]) for (const pz of [b.min.z, b.max.z]) { const q = c * px + s * pz + x; lo = Math.min(lo, q); hi = Math.max(hi, q); } e.x0 = lo; e.x1 = hi; e.zc = z + (-s * (b.min.x + b.max.x) + c * (b.min.z + b.max.z)) / 2; e.zr = Math.max(b.max.x - b.min.x, b.max.z - b.min.z) * scale / 2; e.k = Math.random(); L.push(e); this.n++; return e;
  }
  build() {
    for (const [model, L] of this.lists) { const big = model.card || model.far && model.parts.reduce((n, p) => n + p.geometry.index.count, 0) > 4500; for (const far of big ? (model.mini ? [0, 1, 2] : [0, 1]) : [null]) { if (!L.length) continue; L.sort((a, b) => a.x0 - b.x0); const max = Math.min(L.length, this.max || 40), order = L[0].order;
      const at = ['iA', 'iB', 'iC', 'iT'].map(() => { const a = new THREE.InstancedBufferAttribute(new Float32Array(max * 4), 4); a.setUsage(THREE.DynamicDrawUsage); return a; }), meshes = (far === 2 ? model.mini : far ? model.far : model.parts).map((p) => { const g = new THREE.InstancedBufferGeometry(); g.setIndex(p.geometry.index); for (const k in p.geometry.attributes) g.setAttribute(k, p.geometry.attributes[k]); ['iA', 'iB', 'iC', 'iT'].forEach((k, i) => g.setAttribute(k, at[i])); g.instanceCount = 0; const m = new THREE.Mesh(g, p.material); m.frustumCulled = false; m.matrixAutoUpdate = false; m.renderOrder = order; m.visible = false; m.name = model.name; this.scene.add(m); return m; });
      this.batches.push({ model, far, L, at, meshes, max, wide: Math.max(...L.map((e) => e.x1 - e.x0)), key: -1, n: 0 }); } }
    return this;
  }
  // Every place where a model stands
  all(name) { for (const [m, L] of this.lists) if (m.name === name) return L; return []; }
  // 0 close, 1 a little simpler, 2 far away
  _lod(e, m) { const d = e.x0 - this.x, back = e.low || e.plain; return d > (back ? this.near * 1.3 : this.near * (m.card || 2.6)) && m.mini ? 2 : d > this.near || back ? 1 : 0; }
  // xr(z) → visible range [x0, x1] at that depth
  update(xr) {
    for (const B of this.batches) {
      let key = 0, n = 0; const V = B.vis || (B.vis = []), L = B.L; const zmin = B.zmin ?? (B.zmin = Math.min(...L.map((e) => e.zc - e.zr))), zmax = B.zmax ?? (B.zmax = Math.max(...L.map((e) => e.zc + e.zr))), a = xr(zmin), b = xr(zmax), lo = Math.min(a[0], b[0]) - B.wide, hi = Math.max(a[1], b[1]);
      let i = B.i || 0; while (i > 0 && L[i - 1].x0 >= lo) i--; while (i < L.length && L[i].x0 < lo) i++; B.i = i;
      for (; i < L.length && L[i].x0 <= hi && n < B.max; i++) { const e = L[i]; if (!e.on || ((e.low || e.front) && !this.low)) continue; if (B.far !== null && this._lod(e, B.model) !== B.far) continue; const p = xr(e.zc - e.zr), q = xr(e.zc + e.zr); if (B.model.until && e.x0 - this.x > B.model.until) continue; if (e.x1 < Math.min(p[0], q[0]) || e.x0 > Math.max(p[1], q[1])) continue; V[n++] = e; key = (key * 31 + i + 1) | 0; }
      if (key === B.key && n === B.n) continue; B.key = key; B.n = n;
      for (let j = 0; j < n; j++) { const e = V[j], m = e.m, o = j * 4; for (let r = 0; r < 3; r++) { const A = B.at[r].array; A[o] = m[r * 4]; A[o + 1] = m[r * 4 + 1]; A[o + 2] = m[r * 4 + 2]; A[o + 3] = m[r * 4 + 3]; } const T = B.at[3].array, t = e.tint; T[o] = t ? t[0] : 1; T[o + 1] = t ? t[1] : 1; T[o + 2] = t ? t[2] : 1; T[o + 3] = e.k; }
      for (const a of B.at) { a.clearUpdateRanges(); a.addUpdateRange(0, n * 4); a.needsUpdate = true; } for (const m of B.meshes) { m.geometry.instanceCount = n; m.visible = n > 0; }
    }
  }
  dirty() { for (const B of this.batches) B.key = -1; }
  dispose() { for (const B of this.batches) for (const m of B.meshes) { this.scene.remove(m); m.geometry.dispose(); } this.batches = []; this.lists.clear(); }
}
