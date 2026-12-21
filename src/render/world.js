// Everything around the rider for one trail: terrain, sky, light, vegetation, wooden features, scenery and weather.
import * as THREE from 'three';
import { U, foliage } from './globals.js';
import { MaterialLib } from './materials.js';
import { Sky, Backdrop, makeCookie } from './sky.js';
import { Ground, Terrain, groundTextures, groundMaterial } from './terrain.js';
import { Scatter, partsOf } from './scatter.js';
import { buildDeck } from './decks.js';
import { Smash } from './smash.js';
import { fallbackProp } from './fallback.js';
import { loadGLB } from '../core/assets.js';
import { DEG, clamp, damp, lerp, rng } from '../core/math.js';

const KITS = { trees: 'assets/models/kit_trees.glb', plants: 'assets/models/kit_plants.glb', rocks: 'assets/models/kit_rocks.glb', trail: 'assets/models/kit_trail.glb' };
export const dirFrom = (az, el) => new THREE.Vector3(Math.sin(az * DEG) * Math.cos(el * DEG), Math.sin(el * DEG), -Math.cos(az * DEG) * Math.cos(el * DEG));

export class World {
  constructor(stage, track, biome, { assets = 'assets/' } = {}) {
    Object.assign(this, { stage, track, biome, base: assets, q: stage.q, camZ: 10.6 }); this.scene = new THREE.Scene(); this.scene.fog = new THREE.Fog('#ffffff', 1, 1e5);
    this.ground = new Ground(track, biome.shape); this.lib = new MaterialLib({ base: assets + 'textures/', anisotropy: this.q.aniso }); this.kits = {}; this.propCache = new Map(); this.statics = []; this.updaters = []; this.keep = new Map(); this.time = 0; this.r = rng(track.seed * 31 + 5); this.missing = new Set();
    this.scatter = new Scatter(this); this.scene.add(this.scatter.group);
  }
  H(x, z) { return this.ground.H(x, z); }
  // Highest thing to stand on at (x, z): ground or a deck when |z| lies on it
  floor(x, z, y = Infinity) { let h = this.H(x, z); for (const d of this.track.decksAt(x)) if (Math.abs(z) <= d.halfWidth) { const v = this.track.deckHeight(d, x); if (v > h && v <= y) h = v; } return h; }

  async load(onProgress = () => {}) {
    const B = this.biome, jobs = [], q = this.q; let done = 0; const add = (p) => jobs.push(Promise.resolve(p).then((v) => { onProgress(++done / jobs.length); return v; }));
    for (const [k, url] of Object.entries({ ...KITS, ...(B.kits || {}) })) add(loadGLB(this.base.replace('assets/', '') + url).then((g) => { this.kits[k] = this._prepare(g.scene, k); }).catch(() => { this.kits[k] = null; }));
    this.sun = dirFrom(B.sun.az, B.sun.el); this.sky = new Sky(this.stage, B.sky, this.sun, B.sun.glow || B.sun.color); add(this.sky.load(this.base + 'sky/')); this.backdrop = new Backdrop(B.backdrop, this.base + 'backdrop/'); add(this.backdrop.ready());
    let tex; add(groundTextures(B.ground.layers, { base: this.base + 'textures/', size: q.tex, aniso: q.aniso }).then((t) => { tex = t; }));
    if (B.preload) add(B.preload(this)); await Promise.all(jobs);
    this.terrain = new Terrain(this.ground, groundMaterial(tex, B.ground), B.ground.paint, { cast: !!B.shape?.cast }); this.tex = tex;
    this.scene.add(this.sky.mesh, this.backdrop.group, this.terrain.group); this._light();
    this.track.decks.forEach((d, i) => { const o = buildDeck(this, d, i); if (o) this.addStatic(o, d.x0 - 2, d.x1 + 2); this.block(d.x0 - 0.5, d.x1 + 0.5, -d.halfWidth - 0.4, d.halfWidth + 0.4); });
    B.build?.(this); try { const { furnish } = await import('./furniture.js'); furnish(this); } catch (e) { if (!/import|fetch|load/i.test(e.message)) console.warn('furniture: ' + e.message); }
    this.smash = new Smash(this); for (const r of B.scatter || []) this.scatter.add(r); await this.lib.ready(); this.applyAtmosphere();
  }
  // Game events for scenery that reacts: 'land' {scored, grade, x, y}, 'crash', 'gear', 'smash' {kind, x, y}, 'checkpoint' {index, x}, 'crazy', 'crazyEnd', 'finish', 'restart'
  on(type, fn) { const h = this.handlers || (this.handlers = {}); (h[type] || (h[type] = [])).push(fn); return this; }
  emit(type, data = {}) { for (const f of this.handlers?.[type] || []) f(data, this); }
  // ---- models ------------------------------------------------------------------------------------------------------------
  _prepare(root, kit) {
    this.lib.apply(root); const seen = new Set(); root.traverse((o) => { if (!o.isMesh) return; for (const m of Array.isArray(o.material) ? o.material : [o.material]) this.material(m, kit, seen); }); const map = new Map(); for (const c of root.children) map.set(c.name, c); return map;
  }
  material(m, kit, seen = new Set()) {
    if (seen.has(m) || m.userData.ready) return m; seen.add(m); m.userData.ready = true;
    if (m.name.startsWith('LEAF_')) {
      m.side = THREE.DoubleSide; m.alphaTest = m.name.includes('impostor') ? 0.4 : 0.42; m.transparent = false; m.alphaToCoverage = this.q.samples > 0; m.roughness = Math.max(m.roughness, 0.75); m.metalness = 0; if (m.map) { m.map.anisotropy = this.q.aniso; }
      const grass = kit === 'plants', L = this.biome.leaf || {}; foliage(m, { sway: grass ? 0.11 : 0.05, flutter: grass ? 0.018 : 0.014, bend: grass, translucency: L.translucency ?? 0.6, normalUp: grass ? 0.55 : 0 });
    }
    this.biome.material?.(m, kit, this); return m;
  }
  // Parts of a prop at a level of detail, or a simple stand-in while a kit is missing
  prop(kit, name, lod = 0) {
    const key = `${kit}/${name}/${lod}`; if (this.propCache.has(key)) return this.propCache.get(key); const K = this.kits[kit]; let node = null; for (let l = lod; l >= 0 && !node; l--) node = K?.get(l ? `${name}_lod${l}` : name);
    let parts = node ? partsOf(node) : null; if (!parts) { this.missing.add(`${kit}/${name}`); parts = fallbackProp(name, lod, this); } this.propCache.set(key, parts); return parts;
  }
  // A single placed copy (not instanced)
  place(kit, name, { x, z, y, rot = 0, scale = 1, cast = true, r = 6, parent = null } = {}) { const g = new THREE.Group(); for (const p of this.prop(kit, name) || []) { const m = new THREE.Mesh(p.geometry, p.material); m.castShadow = cast; m.receiveShadow = true; g.add(m); } g.position.set(x, y ?? this.H(x, z), z); g.rotation.y = rot; g.scale.setScalar(scale); if (parent) parent.add(g); else this.addStatic(g, x - r, x + r); return g; }
  // Objects that are only drawn while the camera is near x0..x1
  addStatic(o, x0, x1) { o.updateMatrixWorld(true); this.scene.add(o); this.statics.push({ o, x0, x1 }); return o; }
  addUpdater(f) { this.updaters.push(f); return f; }
  // Areas where nothing grows
  block(x0, x1, z0, z1) { for (let c = Math.floor(x0 / 10); c <= Math.floor(x1 / 10); c++) { if (!this.keep.has(c)) this.keep.set(c, []); this.keep.get(c).push([x0, x1, z0, z1]); } }
  blocked(x, z) { for (const b of this.keep.get(Math.floor(x / 10)) || []) if (x > b[0] && x < b[1] && z > b[2] && z < b[3]) return true; return false; }
  density(rule) { return rule.quality === 'grass' ? this.q.grass : rule.quality === 'trees' ? this.q.trees : 1; }

  // ---- light and air -----------------------------------------------------------------------------------------------------
  _light() {
    const B = this.biome, s = B.sun, l = this.light = new THREE.DirectionalLight(s.color, s.intensity ?? 3.2), n = this.q.shadow; l.castShadow = true; l.shadow.mapSize.set(n, n); const e = this.shadowSize = 21, c = l.shadow.camera; c.left = c.bottom = -e; c.right = c.top = e; c.near = 1; c.far = 160; l.shadow.bias = -0.0004; l.shadow.normalBias = 0.035; l.shadow.radius = s.soft ?? 1.6; l.shadow.intensity = s.shadow ?? 1;
    this.scene.add(l, l.target); this.scene.environment = this.sky.bakeEnv(); this.scene.environmentIntensity = B.ambient ?? 1; if (B.fill) { const f = this.fill = new THREE.DirectionalLight(B.fill.color, B.fill.intensity); f.position.copy(dirFrom(B.fill.az ?? 170, B.fill.el ?? 30)); this.scene.add(f, f.target); }
    if (B.cookie) { U.uCookie.value = makeCookie(B.cookie.kind); this.cookie = U.uCookie.value; }
  }
  applyAtmosphere() {
    const B = this.biome, F = B.fog || {}, G = B.grade || {}, fx = this.stage.fx; this.scene.fog.color.set(F.color || '#c8d4de'); U.uFogSun.value.copy(this.sun); U.uFogSunCol.value.set(F.sun || B.sun.color).multiplyScalar(F.sunGain ?? 1); this.fogBase = [F.density ?? 0.004, F.falloff ?? 0.02, F.base ?? 0, F.max ?? 1]; U.uFogQ.value.set(F.sunExp ?? 8, F.sunAmount ?? 0.6, 0, 0);
    const C = B.cookie; U.uCookieP.value.set(C ? C.strength ?? 0.8 : 0, C?.scale ?? 0.05, C?.wind ?? 0.6, 60); if (!C) U.uCookie.value = U.uCookie.value || null; const w = B.wind || {}; U.uWind.value.set(w.x ?? 1, w.z ?? 0.25, w.strength ?? 1, 0);
    fx.exposure = G.exposure ?? 1; fx.bloom = G.bloom ?? 0.55; fx.shafts = G.shafts ?? 0; fx.sat = G.sat ?? 1.05; fx.contrast = G.contrast ?? 1.06; fx.vignette = G.vignette ?? 0.3; fx.gain.set(G.gain || '#ffffff'); fx.lift.set(G.lift || '#000000');
  }
  // After a change of the quality level: shadow size and plant density follow without reloading
  applyQuality() { const q = this.q = this.stage.q, l = this.light; l.shadow.mapSize.set(q.shadow, q.shadow); l.shadow.map?.dispose(); l.shadow.map = null; for (const L of this.scatter.layers) { L.cells.clear(); L.a = 1; L.b = 0; } }
  // Visible x range at depth z for the current camera
  xr = (z) => { const c = this.cam, d = Math.max(0.5, c.position.z - z); return [c.position.x + d * this._ta, c.position.x + d * this._tb]; };

  update(dt, cam, hero = { x: cam.position.x + 4, y: cam.position.y - 2, speed: 0 }) {
    this.time += dt; U.uTime.value += dt; this.cam = cam; const e = cam.matrixWorld.elements, yaw = Math.atan2(-e[8], e[10]), hf = Math.atan(Math.tan(cam.fov * DEG / 2) * cam.aspect); this._ta = Math.tan(clamp(yaw - hf - 0.03, -1.35, 1.35)); this._tb = Math.tan(clamp(yaw + hf + 0.03, -1.35, 1.35));
    U.uHero.value.set(hero.x, hero.y, hero.z || 0, hero.speed || 0);
    const [n0, n1] = this.xr(4), [f0, f1] = this.xr(-100); this.terrain.update(Math.min(n0, f0) - 6, Math.max(n1, f1) + 4); this.scatter.update(this.xr);
    for (const s of this.statics) s.o.visible = s.x1 > Math.min(n0, f0) - 6 && s.x0 < Math.max(n1, f1) + 6;
    // shadow box follows the rider, snapped to texels so that edges do not crawl
    const l = this.light, tx = hero.x + 6, ty = hero.y, k = 2 * this.shadowSize / l.shadow.mapSize.x, R = this._r || (this._r = new THREE.Vector3()), Up = this._u || (this._u = new THREE.Vector3()), P = this._pv || (this._pv = new THREE.Vector3()); R.set(0, 1, 0).cross(this.sun).normalize(); Up.crossVectors(this.sun, R); P.set(tx, ty, -4); const a = P.dot(R), b = P.dot(Up); P.addScaledVector(R, Math.round(a / k) * k - a).addScaledVector(Up, Math.round(b / k) * k - b); l.target.position.copy(P); l.position.copy(P).addScaledVector(this.sun, 80); l.target.updateMatrixWorld();
    const [fd, ff, fb, fm] = this.fogBase, base = this.ground.smooth(clamp(cam.position.x, this.track.x0, this.track.finishX + 60)); this.fogY = this.fogY === undefined ? base : damp(this.fogY, base, 0.6, dt); U.uFogP.value.set(fd, ff, this.fogY + fb, fm);
    this.backdrop.update(cam.position, this.scene.fog.color, 0); this.sky.mesh.position.copy(cam.position); for (const f of this.updaters) f(dt, this, hero);
  }
  get sunDir() { return this.sun; }
  dispose() { this.disposed = true; this.terrain?.clear(); this.scatter.dispose(); this.sky?.dispose(); this.backdrop?.dispose(); this.tex?.a.dispose(); this.tex?.b.dispose(); this.cookie?.dispose(); this.light?.shadow.map?.dispose(); this.biome.dispose?.(this); this.scene.traverse((o) => { if (o.isMesh && !o.isInstancedMesh && !o.userData.shared && this.statics.some((s) => s.o === o)) o.geometry.dispose(); }); }
}
void lerp;
