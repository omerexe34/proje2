// A map in the city: street, houses, rideable objects and far scenery with light baked into their pictures. Only the rider, the bike and
// their shadow are lit while playing.
import * as THREE from 'three';
import { U } from './globals.js';
import { Look, loadLooks } from './look.js';
import { Kits, Placer, cheer } from './kits.js';
import { Street, Tiles } from './street.js';
import { SkyDome, Layers, loadPicture } from './skyline.js';
import { DEG, clamp, damp, lerp, rng } from '../core/math.js';

const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
export class CityWorld {
  constructor(stage, track, biome, { assets = 'assets/' } = {}) {
    Object.assign(this, { stage, track, biome, base: assets, q: stage.q, time: 0 }); this.scene = new THREE.Scene(); this.scene.fog = new THREE.Fog('#ffffff', 1, 1e5); this.scene.matrixWorldAutoUpdate = true;
    this.kits = new Kits(stage, { base: biome.kitBase || assets + 'models/', dim: biome.dim, err: biome.err }); this.placer = new Placer(this.scene); this._near(); this.r = rng(track.seed * 31 + 5); this.updaters = []; this.statics = []; this.missing = this.kits.missing; this.glow = [];
  }
  // Height of the street at x; in front of it everything drops away
  H(x, z = 0) { const h = this.track.street(x); return z > 2.1 ? h - 9 : h; }
  floor(x, z, y = Infinity) { let h = Math.abs(z) < 1.6 ? this.track.height(x) : this.H(x, z); for (const d of this.track.decksAt(x)) if (Math.abs(z) <= d.halfWidth) { const v = this.track.deckHeight(d, x); if (v > h && v <= y) h = v; } return h; }

  async load(onProgress = () => {}) {
    const B = this.biome, jobs = []; B.prepare?.(this.track); let done = 0; const add = (p) => jobs.push(Promise.resolve(p).then((v) => { onProgress(++done / jobs.length * 0.9); return v; }));
    const L = this.look = new Look((await loadLooks())[B.look], B.look); L.apply(); this.sun = L.dir; const lv = `${this.base}levels/${B.id}/`;
    for (const k of B.kits || []) add(this.kits.load(k)); let sky, strip; add(loadPicture(`${this.base}sky/${B.look}.webp`, { mips: false }).then((t) => { sky = t; })); this.far = new Layers(B.far || [], lv, this.q.aniso); add(this.far.ready()); add(loadPicture(lv + 'strip.webp', { aniso: this.q.aniso }).then((t) => { strip = t; })); add(fetch(lv + 'light.json').then((r) => (r.ok ? r.json() : null)).then((j) => { this.shine = j; }).catch(() => {}));
    this.tiles = new Tiles(this.stage, B.look, this.base + 'tiles/'); for (const n of B.tiles || []) this.tiles.texture(n); await Promise.all(jobs);
    this.sky = new SkyDome(L, sky, B.skyArea); this.street = new Street(this, B.street); this.scene.add(this.street.group, this.sky.mesh, this.far.group); if (strip) this.tiles.setStrip(strip); this._light();
    for (const o of this.track.objects || []) this.put(o.model, { x: o.x, y: o.y, z: o.z, slope: o.slope, tint: o.tint, order: 1 });
    B.build?.(this); this._park(); const { Smash } = await import('./smash.js'); this.smash = new Smash(this); await this.tiles.ready(); this.atmosphere(); onProgress(1);
  }
  on(type, fn) { const h = this.handlers || (this.handlers = {}); (h[type] || (h[type] = [])).push(fn); return this; }
  emit(type, data = {}) { for (const f of this.handlers?.[type] || []) f(data, this); }
  addUpdater(f) { this.updaters.push(f); return f; }
  addStatic(o) { o.updateMatrixWorld(true); this.scene.add(o); return o; }

  // ---- placing things ------------------------------------------------------------------------------------------------------
  // y: height above the street (or `abs` for a height in the world); names may be a list to choose from
  put(name, { x = 0, y, dy = 0, z = 0, tint = null, order = 4, ...o } = {}) {
    if (Array.isArray(name)) { name = name.filter((n) => this.kits.has(n)); name = name[Math.floor(this.r() * name.length)]; } const m = name && this.kits.get(name); if (!m) return null; const t = typeof tint === 'string' ? hex(tint) : tint; return this.placer.add(m, { x, y: (y ?? this.H(x, z)) + dy, z, tint: t, order: z < -5 ? 6 : z > 2 ? 0 : order, ...o });
  }
  // Cars parked half on the pavement, placed when everything else stands. busy(x): keep that place free. They always face the same way: the models have
  // no back, because the camera never sees it.
  parked(...a) { (this._cars = this._cars || []).push(a); }
  _park() { for (const a of this._rows || []) this._crowdRow(...a); for (const a of this._cars || []) this._parkRow(...a); }
  // People who watch, from x0 to x1, between whatever stands there already. near: on the right of the trail (they look the other way). thin: gaps in metres
  crowd(x0, x1, { z = -5.42, dy = 0.13, near = false, thin = 0.25 } = {}) { (this._rows = this._rows || []).push([x0, x1, z, dy, near, thin]); }
  _crowdRow(x0, x1, z, dy, near, thin) {
    const s = near ? '_r' : '', list = CROWD.filter((n) => this.kits.has(n + s) && !(near && n.startsWith('banner'))); let k = this._people || 0, x = x0, a = null; if (!list.length) return;
    while (x < x1) {
      let put = 0; for (let t = 0; t < 4 && !put; t++) { const n = list[(k + t) % list.length], m = this.kits.get(n + s), zz = n === 'person_h' && !near ? z + 0.33 : z, q = x + m.w / 2; if (q + m.w / 2 > x1 + 0.6 || !this._free(m, q, zz, 0.12, BESIDE)) continue; const e = this.put(n + s, { x: q, z: zz, dy, order: 1 }); if (near) e.front = true; put = m.w + thin * (0.6 + 0.8 * this._some(k)); k += t + 1; }
      if (put) a = a ?? x; x += put || 0.6;
    }
    this._people = k; if (a !== null) (this.spots = this.spots || []).push([a, x]);
  }
  _some(k) { const v = Math.sin(k * 12.9898 + this.track.seed) * 43758.5453; return v - Math.floor(v); }
  // Are people standing around x?
  crowdAt(x, before = 14, after = 5) { return !!this.spots?.some(([a, b]) => x > a - before && x < b + after); }
  // Is something standing (lamps, benches, crates …) or lying where a model of this size would come?
  _free(m, x, z, pad = 0.3, skip = null) {
    const a = x + m.box.min.x - pad, b = x + m.box.max.x + pad, c = z + m.box.min.z, d = z + m.box.max.z; for (const [q, L] of this.placer.lists) { if (OPEN.has(q.kind) || skip?.(q) || q.box.min.y > 1.7 || q.box.max.y < 0.12) continue; const tr = q.kind === 'tree'; for (const e of L) if (!e.low && (tr ? e.x + 0.4 : e.x1) > a && (tr ? e.x - 0.4 : e.x0) < b && (tr ? e.z + 0.4 : e.zc + e.zr) > c && (tr ? e.z - 0.4 : e.zc - e.zr) < d) return false; } return true;
  }
  _parkRow(list, { step = 24, busy = () => false, z = -5.0 } = {}) {
    const T = this.track, r = () => this.r(), names = list.filter((n) => this.kits.has(n)); let last = ''; if (!names.length) return;
    for (let x = T.x0 + 22; x < T.finishX - 6; x += step * (1 + r())) { if ([-5, -2.5, 0, 2.5, 5].some((d) => busy(x + d))) continue; const l = names.filter((n) => n !== last); const n = l[Math.floor(r() * l.length)] || names[0], q = [0, 1.5, -1.5, 3, -3, 4.5, -4.5, 6].map((d) => x + d).find((q) => ![-3, 0, 3].some((d) => busy(q + d)) && this._free(this.kits.get(n), q, z)); if (q === undefined) continue; last = n; this.put(n, { x: q, z, dy: 0.1, slope: (this.H(q + 1.6, z) - this.H(q - 1.6, z)) / 3.2 }); }
  }
  // Washing, garlands and flags from house to house, high above the street
  across(list, { step = 30, busy = () => false } = {}) { const T = this.track, r = () => this.r(), names = list.filter((n) => this.kits.has(n)); let last = ''; for (let x = T.x0 + 30; names.length && x < T.finishX; x += step * (1 + 0.9 * r())) if (![-3, 0, 3].some((d) => busy(x + d))) { const l = names.filter((n) => n !== last); last = l[Math.floor(r() * l.length)] || names[0]; this.put(last, { x, z: 0 }); } }
  // Width of a house without cornices and sills, so that neighbours touch
  span(name) { const m = this.kits.get(name); return m.wall ?? m.w + 2 * Math.min(0, m.x0 || -0.08); }
  // A closed row of houses between x0 and x1. list: names to use in turn (shuffled), tints: wall colours, z: line of the fronts
  row(x0, x1, { list, tints = [], z = -6, gap = 0, step = 0, fit = true } = {}) {
    let x = x0, last = null; const bag = [], T = []; const out = [], names = list.filter((n) => this.kits.has(n)); if (!names.length) return out;
    while (x < x1 - 2) {
      if (!bag.length) { bag.push(...names); for (let i = bag.length - 1; i > 0; i--) { const j = Math.floor(this.r() * (i + 1)); [bag[i], bag[j]] = [bag[j], bag[i]]; } if (bag.length > 1 && bag[bag.length - 1] === last) bag.unshift(bag.pop()); }
      let k = bag.length - 1; if (fit) while (k >= 0 && x + this.span(bag[k]) > x1 + 0.4) k--; if (k < 0) { const s = [...names].sort((a, b) => this.span(a) - this.span(b))[0]; if (x + this.span(s) > x1 + 0.4) break; bag.push(s); k = bag.length - 1; }
      const n = bag.splice(k, 1)[0], m = this.kits.get(n); if (!T.length && tints.length) { T.push(...tints); for (let i = T.length - 1; i > 0; i--) { const j = Math.floor(this.r() * (i + 1)); [T[i], T[j]] = [T[j], T[i]]; } }
      const dx = m.door ?? m.w * 0.5, e = this.put(n, { x, y: this.H(x + dx, z) + step, z, tint: T.pop() || null, order: 6 }); if (e) out.push(e); last = n; x += this.span(n) + gap;
    } this.rowEnd = x; return out;
  }
  // Rows of houses below the street on the camera's side, facing the valley: roofs and backs. Hidden in the side view, where they would stand in front.
  lower(rows, { list, tints = [] } = {}) {
    const T = this.track, names = list.filter((n) => this.kits.has(n)); if (!names.length) return;
    rows.forEach(([z, down], k) => { let x = T.x0 - 6 + k * 5; while (x < T.finishX + 110) { const n = names[Math.floor(this.r() * names.length)], m = this.kits.get(n), wide = this.span(n), base = Math.min(T.street(x), T.street(x + wide)); const e = this.put(n, { x: x + wide, y: base + down - m.h + 1.5 + this.r() * 1.6, z: z - (m.d || 9), rot: Math.PI, tint: tints.length ? tints[Math.floor(this.r() * tints.length)] : null, order: 7 }); if (e) { e.low = true; e.noshade = true; } x += wide + (this.r() < 0.3 ? 3 + this.r() * 5 : 0.1); } });
  }
  // The same small thing every `step` metres. f(x, i) → options or null
  every(x0, x1, step, name, f = () => ({})) { let i = 0; for (let x = x0; x <= x1; x += step, i++) { const o = f(x, i); if (o) this.put(o.name || name, { x: x + (o.dx || 0), ...o }); } }

  // ---- light and air -------------------------------------------------------------------------------------------------------
  _light() {
    const L = this.look, n = this.q.shadow, l = this.light = new THREE.DirectionalLight(L.sun, L.power); l.castShadow = true; l.shadow.mapSize.set(n, n); const e = this.box = 2.3, c = l.shadow.camera; c.left = c.bottom = -e; c.right = c.top = e; c.near = 0.5; c.far = 46; l.shadow.bias = -0.0006; l.shadow.normalBias = 0.012; l.shadow.radius = 1.5; this.scene.add(l, l.target);
    this.envRT = L.env(this.stage.renderer); this.scene.environment = this.envRT.texture; this.scene.environmentIntensity = 1; U.uShadowT.value = null;
  }
  atmosphere() { this.look.apply(); const B = this.biome, w = B.wind || {}, fx = this.stage.fx, G = B.grade || {}; U.uWind.value.set(w.x ?? 1, w.z ?? 0.3, w.strength ?? 1, 0); fx.bloom = G.bloom ?? 0.4; fx.threshold = G.threshold ?? 0.9; fx.shafts = G.shafts ?? 0; fx.sat = G.sat ?? 1; fx.contrast = G.contrast ?? 1; fx.vignette = G.vignette ?? 0.2; }
  // How far the full models reach: less on weak phones
  _near() { this.placer.near = (this.biome.near || 26) * { 0.5: 0.5, 0.8: 0.8 }[this.stage.q.lod] || this.biome.near || 26; }
  // calm: while riding nothing is done that needs new shader programs (that would stop the picture for a moment)
  applyQuality(calm = false) { const q = this.q = this.stage.q, l = this.light; this._near(); l.shadow.mapSize.set(q.shadow, q.shadow); l.shadow.map?.depthTexture?.dispose(); l.shadow.map?.dispose(); l.shadow.map = null; U.uShadowT.value = null; if ((this.softLate = calm)) return; for (const m of [...this.kits.mats.values(), ...this.tiles.mats.values()]) { if (!!m.defines.SOFT !== q.soft) { if (q.soft) m.defines.SOFT = 1; else delete m.defines.SOFT; m.needsUpdate = true; } } }
  // Visible range of x at depth z, never further than `reach` ahead (behind that the haze has swallowed everything)
  xr = (z) => { const c = this.cam; if (this._back) return [c.position.x - 60, c.position.x + 60]; const d = Math.max(0.5, c.position.z - z), far = c.position.x + (this.biome.reach || 130); return [c.position.x + d * this._ta, this._tb === null ? far : Math.min(far, c.position.x + d * this._tb)]; };

  update(dt, cam, hero = { x: cam.position.x + 4, y: cam.position.y - 2, speed: 0 }) {
    this.time += dt; U.uTime.value += dt; this.cam = cam; const e = cam.matrixWorld.elements, yaw = Math.atan2(-e[8], e[10]), hf = Math.atan(Math.tan(cam.fov * DEG / 2) * cam.aspect * 1.04); this._ta = Math.tan(clamp(yaw - hf - 0.02, -1.4, 1.4)); this._tb = yaw + hf > 1.45 ? null : Math.tan(yaw + hf + 0.02);
    this._back = Math.abs(yaw) > 1.62 || yaw - hf < -1.42; this.placer.low = yaw > 0.6 || yaw < -1.9; this.far.group.visible = yaw < 0.75; this.placer.x = cam.position.x; for (const e of this._arch || (this._arch = this.placer.all('finish_arch'))) { const d = e.x - cam.position.x; e.on = !(this.placer.low && d < 5 && d > -3); }     // the leg of the arch would fill the picture when the camera follows through it
    U.uHero.value.set(hero.x, hero.y, hero.z || 0, hero.speed || 0); this.placer.update(this.xr);
    // the shadow box holds just the hero: sharp shadows from a small map
    const l = this.light, sun = this.sunAt(hero.x); l.intensity = this.look.power * (0.10 + 0.90 * sun); const R = this._r || (this._r = V()), Up = this._u || (this._u = V()), P = this._p || (this._p = V()), k = 2 * this.box / l.shadow.mapSize.x; P.set(hero.x, hero.y + 0.45, hero.z || 0); R.set(0, 1, 0).cross(this.sun).normalize(); Up.crossVectors(this.sun, R); const a = P.dot(R), b = P.dot(Up); P.addScaledVector(R, Math.round(a / k) * k - a).addScaledVector(Up, Math.round(b / k) * k - b); l.target.position.copy(P); l.position.copy(P).addScaledVector(this.sun, 6); l.target.updateMatrixWorld(); l.updateMatrixWorld(); l.shadow.updateMatrices(l); U.uShadowM.value.copy(l.shadow.matrix); if (l.shadow.map) U.uShadowT.value = l.shadow.map.depthTexture;
    const s = hero.run?.sim; if (s) { const f = U.uFeet.value; f.set(s.rw.x, s.rw.y - 0.35, s.fw.x, s.fw.y - 0.35); }
    const base = this.track.street(clamp(cam.position.x + 6, this.track.x0, this.track.finishX + 60)); this.gy = this.gy === undefined || Math.abs(this.gy - base) > 30 ? base : damp(this.gy, base, 0.7, dt); U.uFogP.value.set(this.look.fog[0], this.look.fog[1], this.gy, this.look.fog[3]); this.far.update(cam, this.gy);
    if (this.crowdAt(hero.x)) this.excite = Math.max(this.excite || 0, 0.9); cheer.value = damp(cheer.value, this.excite || 0.25, 3, dt); if (this.excite) this.excite = Math.max(0, this.excite - dt * 0.35); for (const f of this.updaters) f(dt, this, hero);
  }
  // Share of the sun that reaches the rider at x (shadows of houses, trees and awnings, computed by tools/bake/level.py)
  sunAt(x) { const S = this.shine; if (!S) return 1; const f = clamp((x - S.x0) / S.dx, 0, S.sun.length - 1.001), i = f | 0; return lerp(S.sun[i], S.sun[i + 1], f - i); }
  get sunDir() { return this.sun; }
  dispose() { this.disposed = true; this.placer.dispose(); this.street?.dispose(); this.tiles?.dispose(); this.kits.dispose(); this.sky?.dispose(); this.far?.dispose(); this.envRT?.dispose(); this.light?.shadow.map?.dispose(); U.uShadowT.value = null; this.biome.dispose?.(this); }
}
const OPEN = new Set(['house', 'wall', 'far', 'cross', 'hang', 'hanging', 'retaining']);      // what a parked car may stand in front of or below
const BESIDE = (m) => m.kind === 'crowd' || /^(crowd_barrier|tape_post)/.test(m.name) || (m.kind === 'plant' && m.h < 0.6), CROWD = ['crowd_a', 'banner_a', 'crowd_b', 'person_h', 'crowd_c', 'banner_b', 'person_c', 'person_b', 'banner_c', 'person_d', 'person_f', 'person_g', 'person_e', 'person_a'];
export const hex = (h) => { const n = parseInt(h.slice(1), 16); return [(n >> 16) / 255, (n >> 8 & 255) / 255, (n & 255) / 255]; };
