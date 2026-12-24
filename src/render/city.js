// A map in the city: street, houses, rideable objects and far scenery with light baked into their pictures. Only the rider, the bike and
// their shadow are lit while playing.
import * as THREE from 'three';
import { U } from './globals.js';
import { Look, loadLooks, dirFrom } from './look.js';
import { StreetMirror } from './shine.js';
import { Kits, Placer, breath, cheer } from './kits.js';
import { CAST } from './caster.js';
import { Street, Tiles } from './street.js';
import { contact, road, soles } from './contact.js';
import { Wet } from './wet.js';
import { Rain } from './rain.js';
import { SkyDome, Layers, loadPicture } from './skyline.js';
import { Sun } from './sun.js';
import { QUALITY } from './stage.js';
import { DEG, clamp, damp, lerp, rng } from '../core/math.js';
import { loadGLB } from '../core/assets.js';

const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
// Both kits hold gates, arches and hay bales of the same names, and the one read last counts: on the mountain the wooden ones, not whichever file the network happens to bring last
const AFTER = { uludag: 'street_uludag' };
// Things at the kerb: further off they are drawn together with all others that share their picture (kits.js, Placer.build), instead of each kind in a step of its own
const KERB = ['lamp_double', 'bench_iron', 'bench_blue', 'cafe_set', 'stools_tavla', 'hydrant', 'letter_box', 'notice_board', 'trash_bags', 'cat_house', 'gas_bottles', 'cobbler_box', 'broom_bucket', 'chestnut_cart', 'book_boxes', 'hand_cart', 'bicycle_city', 'bicycle_old', 'scooter', 'moped_crate', 'car_saloon', 'car_taxi', 'car_city', 'van_delivery', 'pickup_loaded', 'minibus', 'crate_orange', 'crate_tomato', 'crate_lemon', 'veg_stack', 'simit_cart', 'flower_stand'];
// Paint of things that no map gives a colour: every car, scooter, bench has its own (chosen by its place, so it never changes)
const HUES = { car_saloon: ['#b5342c', '#7fa3b8', '#e6dcc0', '#5f7f63', '#d9a13c', '#f2efe6', '#39506b', '#8a9a9c'], car_city: ['#7fb7b4', '#e9dfc4', '#c4483a', '#9db879', '#f0ede4', '#e0b04a'], van_delivery: ['#f2efe6', '#a9c4bd', '#e6d3a2'], pickup_loaded: ['#7d9cad', '#c9b68c', '#b5483a', '#7f957a'], minibus: ['#f0ece0', '#a7c0cc', '#e3c27a'], scooter: ['#a8cfc8', '#e9dfc4', '#c23b30', '#f0ede4', '#8fa9bd'], bench_blue: ['#4f8fa8', '#6a9a78', '#d8c79c'] };

// A tree with only every n-th of its twigs (loose cards of one or two triangles), `grow` times as large; the wood stays
function thin(g, n, grow) {
  const I = g.index.array, P = g.attributes.position, up = new Int32Array(P.count).map((_, i) => i), root = (a) => { while (up[a] !== a) a = up[a] = up[up[a]]; return a; }, parts = new Map(), ix = [], to = new Float32Array(P.count * 3); let k = 0;
  for (let i = 0; i < I.length; i += 3) { const a = root(I[i]); up[root(I[i + 1])] = a; up[root(I[i + 2])] = a; } for (let i = 0; i < I.length; i += 3) { const a = root(I[i]); if (!parts.has(a)) parts.set(a, []); parts.get(a).push(I[i], I[i + 1], I[i + 2]); }
  for (let i = 0; i < P.count; i++) for (let a = 0; a < 3; a++) to[i * 3 + a] = P.getComponent(i, a);
  for (const L of parts.values()) { if (L.length > 6) { ix.push(...L); continue; } if (k++ % n) continue; ix.push(...L); const C = [...new Set(L)]; for (let a = 0; a < 3; a++) { const m = C.reduce((q, i) => q + to[i * 3 + a], 0) / C.length; for (const i of C) to[i * 3 + a] = m + (to[i * 3 + a] - m) * grow; } }
  const q = new THREE.BufferGeometry(); for (const a in g.attributes) q.setAttribute(a, a === 'position' ? new THREE.BufferAttribute(to, 3) : g.attributes[a]); q.setIndex(ix); return q;
}

export class CityWorld {
  constructor(stage, track, biome, { assets = 'assets/' } = {}) {
    Object.assign(this, { stage, track, biome, base: assets, q: stage.q, time: 0 }); this.scene = new THREE.Scene(); this.scene.fog = new THREE.Fog('#ffffff', 1, 1e5); this.scene.matrixWorldAutoUpdate = true;
    this.kits = new Kits(stage, { base: biome.kitBase || assets + 'models/', dim: biome.dim, err: biome.err, coarse: biome.coarse, near: biome.near }); this.placer = new Placer(this.scene, stage.q); this.placer.yards = biome.yards; this._near(); this.r = rng(track.seed * 31 + 5); this.updaters = []; this.statics = []; this.missing = this.kits.missing; this.glow = [];
  }
  // Height of the street at x; in front of it everything drops away
  H(x, z = 0) { const h = this.track.street(x); return z > 2.1 ? h - 9 : h; }
  floor(x, z, y = Infinity) { let h = Math.abs(z) < 1.6 ? this.track.height(x) : this.H(x, z); for (const d of this.track.decksAt(x)) if (z >= d.z0 && z <= d.z1) { const v = this.track.deckHeight(d, x); if (v > h && v <= y) h = v; } return h; }

  async load(onProgress = () => {}) {
    const B = this.biome, jobs = []; B.prepare?.(this.track); let done = 0; const add = (p) => jobs.push(Promise.resolve(p).then((v) => { onProgress(++done / jobs.length * 0.9); return v; }));
    const L = this.look = new Look((await loadLooks())[B.look], B.look); L.apply(); this.sun = L.dir; const lv = `${this.base}levels/${B.lv || B.id}/`; this.rain = B.rain ? new Rain(this, B.rain) : null; this.wet = B.wet ? new Wet(this, B.wet) : null; if (this.wet) add(this.wet.load(lv));
    { const s = (await loadLooks())[L.base].sun; this.kits.sun = dirFrom(s.az, s.el); }      // (the light in the baked pictures: that of the map they were made for)
    this.tiles = new Tiles(this.stage, L.base, this.base + 'tiles/', this.wet); this.kits.pave = (n) => (B.pave?.[n] ? { tile: this.tiles.texture(B.pave[n][0]), y: B.pave[n][1] } : null); { const L = B.kits || [], P = {}, late = L.filter((k) => L.includes(AFTER[k])); for (const k of L) if (!late.includes(k)) add(P[k] = this.kits.load(k)); for (const k of late) { loadGLB(`${this.kits.base}kit_${k}.glb`, true).catch(() => {}); /* on its way already */ add(P[AFTER[k]].then(() => this.kits.load(k))); } } let sky, strip; add(loadPicture(`${this.base}sky/${B.look}.webp`, { mips: false }).then((t) => { sky = t; })); this.far = new Layers(B.far || [], lv, this.q.aniso); add(this.far.ready()); add(loadPicture(lv + 'strip.webp', { aniso: this.q.aniso }).then((t) => { strip = t; })); add(fetch(lv + 'light.json').then((r) => (r.ok ? r.json() : null)).then((j) => { this.shine = j; this.kits.dapple(B.dapple ? j : null, this.sun); }).catch(() => {}));
    for (const n of B.tiles || []) this.tiles.texture(n); await Promise.all(jobs); const go = async () => { await breath(); return !this.disposed; };      // (go: a moment for the page between two pieces of work; false: another map has been chosen)
    this.sky = new SkyDome(L, sky, B.skyArea); this.wet?._shared(); this.wet?.level(this.q, []); if (!(await go())) return; this.street = new Street(this, B.street); if (!(await go())) return; this.flare = new Sun(this, B.flare); this.scene.add(this.street.group, this.sky.mesh, this.far.group, this.flare.group); if (strip) this.tiles.setStrip(strip); this._light(); if (!(await go())) return;
    for (const o of this.track.objects || []) this.put(o.model, { x: o.x - (o.lap || 0), y: o.y, z: o.z, slope: o.slope, tint: o.tint, order: 1 });
    if (!(await go())) return; B.build?.(this); if (!(await go())) return;
    { const flat = this._trees(); if (!this.q.post && !this.kits.rtCards) this.kits.cards(flat, 50 / this.placer.near); }
    this.kits.boxes([...this.placer.lists.keys()].filter((m) => (m.kind === 'house' || m.kind === 'low' || m.allround) && m.far), 60, this.placer.near, B.boxAt || 0);      // phones: trees further than 50 m are pictures of themselves
    if (!(await go())) return; this._park(); this.rain?.build(); const { Smash } = await import('./smash.js'); if (!(await go())) return; this.smash = new Smash(this); this._spare(); await this.tiles.ready(); this.atmosphere(); await this.pictures((k) => onProgress(0.9 + 0.1 * k)); this.kits.paint(); this.ready = true; onProgress(1);
  }
  // Trees that have lighter versions of their own (<name>_far, <name>_mini: tools/bake/fartree.py) never become flat pictures: the rider looks down on the lower quarter, and there two crossed boards were brush
  // strokes in a hard outline. Up to 55 m the first, then the second, from 95 m on the second with every third twig only, that much larger. Gives back the names of the others
  _trees() {
    const K = this.kits.models, own = (M) => K.has(M.name + '_far') && K.has(M.name + '_mini'), T = [...this.placer.lists.keys()].filter((M) => M.kind === 'tree');
    for (const M of T) if (own(M)) { M.far = M.skin1 = K.get(M.name + '_far').parts; M.mini = K.get(M.name + '_mini').parts; M.step = 55 / this.placer.near; /* (step, not card: only one of the two may lie in a pool with others, kits.js) */ M.boxed = M.mini.map((p) => ({ geometry: thin(p.geometry, 3, 1.6), material: p.material })); M.boxAt = M.boxLow = 95; }
    return T.filter((M) => !own(M)).map((M) => M.name);
  }
  // Brings the pictures of the map to the graphics chip, in the size that fits the quality level (also when the level has changed)
  async pictures(on) {
    const { stage: S, tiles: T, far, sky } = this, set = { strip: [T.strip.value], sky: [sky.picture], tile: [...T.tex?.values() || []], far: far.items.map((i) => i.o.material.uniforms.map.value), mirror: this.wet?.mirror && this.q.lod > 0.5 ? [this.wet.mirror] : [] }, own = new Set(Object.values(set).flat()); set.kit = [...S.pics.find([...this.scene.children.filter((o) => o.name !== 'Hero'), ...this.kits.sources || []], true).keys()].filter((t) => !own.has(t));
    const n = Object.values(set).reduce((a, L) => a + L.length, 0); let k = 0; for (const kind in set) { const m = set[kind].length; await S.put(kind, set[kind], { stop: () => this.disposed, on: (p) => on?.((k + p * m) / n) }); k += m; }
  }
  on(type, fn) { const h = this.handlers || (this.handlers = {}); (h[type] || (h[type] = [])).push(fn); return this; }
  emit(type, data = {}) { for (const f of this.handlers?.[type] || []) f(data, this); }
  addUpdater(f) { this.updaters.push(f); return f; }
  addStatic(o) { o.updateMatrixWorld(true); this.scene.add(o); return o; }

  // ---- placing things ------------------------------------------------------------------------------------------------------
  // y: height above the street (or `abs` for a height in the world); names may be a list to choose from
  put(name, { x = 0, y, dy = 0, z = 0, tint = null, order = 4, ...o } = {}) {
    if (Array.isArray(name)) { name = name.filter((n) => this.kits.has(n)); name = name[Math.floor(this.r() * name.length)]; } const m = name && this.kits.get(name); if (!m) return null; if (z > 1.3 && z < 6 && name.includes('lamp') && this.track.sides.some((d) => d.z0 > 2 && x > d.x0 - 13 && x < d.x1 + 1)) return null;      // the way through the air to a roof stays free
    tint = tint ?? HUES[name]?.[Math.floor(this._some(Math.round(x * 7)) * HUES[name].length)] ?? null; const t = typeof tint === 'string' ? hex(tint) : tint; return this.placer.add(m, { x, y: (y ?? this.H(x, z)) + dy, z, tint: t, order: z < -5 ? 6 : z > 2 ? 0 : order, ...o });
  }
  // Cars parked half on the pavement, placed when everything else stands. busy(x): keep that place free. They always face the same way: the models have
  // no back, because the camera never sees it.
  parked(...a) { (this._cars = this._cars || []).push(a); }
  _park() { for (const n of KERB) { const M = this.kits.get(n); if (!M) continue; M.kerb = true; if (M.far) M.far = M.far.map((p) => ({ geometry: p.geometry, material: this.kits.solid(p.material) })); } for (const a of this._rows || []) this._crowdRow(...a); for (const a of this._cars || []) this._parkRow(...a); const B = this.biome, s = this.sun, dry = !B.rain?.at && !B.rain && s?.y > 0.15; contact(this, B.contact ? [...this._stood || [], ...this.placer.all('roof_kicker').map((e) => ({ e, y: () => e.y }))] : [], this._folk || [], (dry || B.shade) ? [-s.x / s.y, -s.z / s.y] : null, (x) => this.sunAt(x)); }
  // People who watch, from x0 to x1, between whatever stands there already. near: on the right of the trail (they look the other way). thin: gaps in metres
  // e: somebody or a post on open ground, `dy` above the way: gets a dark spot under the shoes and, where the sun shines, a shadow (contact.js)
  stand(e, dy = 0) { if (!e) return e; const y = (x, z) => (this.G || this.H).call(this, x, z) + dy; if (this.G && !e.slope) e.y = e.m[7] = y(e.x, e.z); (this._folk = this._folk || []).push({ e, y }); return e; }
  // Number i of n posts in a row: each has the tape to the next one with it, the last one stands alone (its tape ended in the air)
  tape(i, n, o) { if (i === n - 1) this.kits.without('tape_post', 'tape_post_z', (x) => x > -1.15); return this.stand(this.put(i === n - 1 ? 'tape_post_z' : 'tape_post', o), o.dy); }
  crowd(x0, x1, { z = -5.42, dy = 0.13, near = false, thin = 0.25 } = {}) { (this._rows = this._rows || []).push([x0, x1, z, dy, near, thin]); }
  _crowdRow(x0, x1, z, dy, near, thin) {
    const s = near ? '_r' : '', list = CROWD.filter((n) => this.kits.has(n + s) && !(near && n.startsWith('banner'))); let k = this._people || 0, x = x0, a = null, full = 0; if (!list.length) return;
    // (where terraces and stalls leave no room for more than half a row, it goes on behind its end for up to six metres)
    const end = () => (full < (x1 - x0) * 0.55 ? x1 + 6 : x1); while (x < end()) {
      let put = 0; for (let t = 0; t < 4 && !put; t++) { const n = list[(k + t) % list.length], m = this.kits.get(n + s), zz = n === 'person_h' && !near ? z + 0.33 : z, q = x + m.w / 2; if (q + m.w / 2 > end() + 0.6 || !this._free(m, q, zz, 0.12, BESIDE)) continue;
        const out = near ? 0 : Math.max(0, this._into(m, q, zz, dy)); if (out > (n === 'person_h' ? 0.05 : 0.42)) continue; const e = this.put(n + s, { x: q, z: zz + out, dy, order: 1 }); this.stand(e, dy); if (near) e.front = true; put = m.w + thin * (0.6 + 0.8 * this._some(k)); k += t + 1; }
      if (put) a = a ?? x; full += put; x += put || 0.6;
    }
    this._people = k; if (a !== null) (this.spots = this.spots || []).push([a, x]);
  }
  // How far a house or wall comes over the backs of people at x (steps, terraces, counters), in metres. A terrace is level and the street falls beside it: below its upper end somebody
  // stood in the stone up to the neck. They step forward by this much, or stand somewhere else (a card held high does not go through an awning either)
  _into(m, x, z, dy) {
    const a = x + m.box.min.x + 0.03, b = x + m.box.max.x - 0.03, back = z + m.box.min.z, tall = m.box.max.y - 0.08; let most = -1;
    for (const [q, L] of this.placer.lists) if (q.kind === 'house' || q.kind === 'wall') for (const e of L) if (!e.low && !e.rot && e.z < z && e.x1 > a && e.x0 < b) {
      const R = this._steps(q), o = e.x + q.box.min.x; for (let i = Math.max(0, Math.floor((a - o) * 4)); i <= (b - o) * 4 && i * 52 < R.length; i++) {
        const X = o + (i + 0.5) / 4, up = this.H(X, z) + dy - e.y - e.slope * (X - e.x) + 3; for (let h = Math.max(0, Math.floor((up + 0.08) * 8)); h < 52 && h / 8 < up + tall; h++) if (e.z + R[i * 52 + h] - back > most) most = e.z + R[i * 52 + h] - back;
      }
    }
    return most;
  }
  // … read from the model once: the foremost point for every 25 cm along the front and 12.5 cm of height, from 3 m below its floor to 3.5 m above
  _steps(M) {
    if (M.steps) return M.steps; const x0 = M.box.min.x, n = Math.ceil((M.box.max.x - x0) * 4) + 1, R = new Float32Array(n * 52).fill(-1e3);
    for (const p of M.parts) { const a = p.geometry.attributes.position, I = p.geometry.index; for (let t = 0; t < I.count; t += 3) {
      let lo = 1e9, hi = -1e9, y0 = 1e9, y1 = -1e9, z = -1e9; for (let k = 0; k < 3; k++) { const v = I.getX(t + k), x = a.getX(v), y = a.getY(v); lo = Math.min(lo, x); hi = Math.max(hi, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); z = Math.max(z, a.getZ(v)); }
      if (z < 0.1 || y1 < -3 || y0 > 3.5) continue; const i1 = Math.min(n - 1, Math.floor((hi - x0) * 4)), h1 = Math.min(51, Math.floor((y1 + 3) * 8)); for (let i = Math.max(0, Math.floor((lo - x0) * 4)); i <= i1; i++) for (let h = Math.max(0, Math.floor((y0 + 3) * 8)); h <= h1; h++) if (z > R[i * 52 + h]) R[i * 52 + h] = z; } }
    return (M.steps = R);
  }
  _some(k) { const v = Math.sin(k * 12.9898 + this.track.seed) * 43758.5453; return v - Math.floor(v); }
  // Are people standing around x?
  crowdAt(x, before = 14, after = 5) { return !!this.spots?.some(([a, b]) => x > a - before && x < b + after); }
  // Is something standing (lamps, benches, crates …) or lying where a model of this size would come?
  _free(m, x, z, pad = 0.3, skip = null) {
    const a = x + m.box.min.x - pad, b = x + m.box.max.x + pad, c = z + m.box.min.z, d = z + m.box.max.z; for (const [q, L] of this.placer.lists) { if (OPEN.has(q.kind) || skip?.(q) || q.box.min.y > 1.7 || q.box.max.y < 0.12) continue; const tr = q.kind === 'tree'; for (const e of L) if (!e.low && !e.deep && (tr ? e.x + 0.4 : e.x1) > a && (tr ? e.x - 0.4 : e.x0) < b && (tr ? e.z + 0.4 : e.zc + e.zr) > c && (tr ? e.z - 0.4 : e.zc - e.zr) < d) return false; } return true;
  }
  _parkRow(list, { step = 24, busy = () => false, z = -5.0 } = {}) {
    const T = this.track, r = () => this.r(), names = list.filter((n) => this.kits.has(n)); let last = ''; if (!names.length) return;
    for (let x = T.x0 + 22; x < T.finishX - 6; x += step * (1 + r())) { if ([-5, -2.5, 0, 2.5, 5].some((d) => busy(x + d))) continue; const l = names.filter((n) => n !== last); const n = l[Math.floor(r() * l.length)] || names[0], q = [0, 1.5, -1.5, 3, -3, 4.5, -4.5, 6].map((d) => x + d).find((q) => ![-3, 0, 3].some((d) => busy(q + d)) && this._free(this.kits.get(n), q, z)); if (q === undefined) continue; last = n; this._kerbed(this.put(n, { x: q, z, slope: (this.H(q + 1.6, z) - this.H(q - 1.6, z)) / 3.2 })); }
  }
  // A parked car: its wheels at the houses stand on the pavement (0.13 m up), the others on the road beside the kerb, so it leans a little towards the street
  _kerbed(e) {
    if (!e) return; const m = e.m, S = soles(e.model), H = this._road = this._road || road(this.track), y0 = H(e.x + S.a), a = Math.asin(0.065 / S.z), z = Math.max(e.z, -4.24 - S.z); e.slope = m[4] = (H(e.x + S.b) - y0) / (S.b - S.a); e.zc += z - e.z; e.z = m[11] = z; e.y = m[7] = y0 - e.slope * S.a + 0.065; m[5] = m[10] = Math.cos(a); m[6] = -(m[9] = Math.sin(a)); (this._stood = this._stood || []).push({ e, y: H, wheels: true });
  }
  // How far a house or garden wall reaches out over the pavement (steps, shelves, tables, awnings), for every quarter of a metre along its front and of its height up to 3.5 m
  _reach(M) {
    if (M.reach) return M.reach; const x0 = M.box.min.x, n = Math.ceil((M.box.max.x - x0) * 4) + 1, R = new Float32Array(n * 14).fill(-1e3);
    for (const p of M.parts) { const a = p.geometry.attributes.position, I = p.geometry.index; for (let t = 0; t < I.count; t += 3) {
      let lo = 1e9, hi = -1e9, y0 = 1e9, y1 = -1e9, z = -1e9; for (let k = 0; k < 3; k++) { const v = I.getX(t + k), x = a.getX(v), y = a.getY(v); lo = Math.min(lo, x); hi = Math.max(hi, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); z = Math.max(z, a.getZ(v)); }
      if (y1 < 0) continue; const i1 = Math.min(n - 1, Math.floor((hi - x0) * 4)), h1 = Math.min(13, Math.floor(y1 * 4)); for (let i = Math.max(0, Math.floor((lo - x0) * 4)); i <= i1; i++) for (let h = Math.max(0, Math.floor(y0 * 4)); h <= h1; h++) if (z > R[i * 14 + h]) R[i * 14 + h] = z; } }
    return (M.reach = R);
  }
  // Room for a car: a step may go under its far side, which nobody sees (0.42 m), nothing may reach its windows or roof. The street falls, so a house may stand lower or higher than the car
  _front(m, x, z) {
    const a = x + m.box.min.x, b = x + m.box.max.x, back = z + m.box.min.z, tall = m.box.max.y - 0.08;
    for (const [q, L] of this.placer.lists) if (q.kind === 'house' || q.kind === 'wall') for (const e of L) if (!e.low && !e.rot && e.z < z && e.x1 > a && e.x0 < b) {
      const R = this._reach(q), o = e.x + q.box.min.x; for (let i = Math.max(0, Math.floor((a - o) * 4)); i <= (b - o) * 4 && i * 14 < R.length; i++) { const X = o + (i + 0.5) / 4, up = this.H(X, z) - e.y - e.slope * (X - e.x); for (let h = Math.max(0, Math.floor((up + 0.25) * 4)); h < 14 && h / 4 < up + tall; h++) if (e.z + R[i * 14 + h] > back + (h / 4 + 0.25 < up + 0.95 ? 0.42 : 0.14)) return false; }
    }
    return true;
  }
  // Bays for parked cars, taken before the small things are put down: about every `step` metres one car of the list, in its order, where the street is free and nobody watches the race.
  // → (x, margin) => does a car stand here?
  bays(list, { step = 34, first = 17, busy = () => false, z = -5.0 } = {}) {
    const T = this.track, names = list.filter((n) => this.kits.has(n)), taken = [], full = (q) => busy(q) || this._rows?.some(([a, b]) => q > a - 1 && q < b + 1); let k = 3;
    for (let x = T.x0 + first; names.length && x < T.finishX - 4; x += step * (0.75 + 0.5 * this._some(k)), k += 2) {
      // the first metre from here on where one of the next three kinds fits
      let n, m, h, q; for (let t = 0; t < 3 && q === undefined; t++) { n = names[(taken.length + t) % names.length]; m = this.kits.get(n); h = m.w / 2 + 0.4; for (let p = x; p < x + step * 0.75 && p < T.finishX - 4; p++) if (![-1, -0.5, 0, 0.5, 1].some((d) => full(p + d * h)) && this._free(m, p, z, 0.35) && this._front(m, p, z)) { q = p; break; } } if (q === undefined) continue;
      taken.push([q - h, q + h]); this._kerbed(this.put(n, { x: q, z, slope: (this.H(q + 1.6, z) - this.H(q - 1.6, z)) / 3.2 }));
    }
    return (x, m = 0) => taken.some(([a, b]) => x > a - m && x < b + m);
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
  // Where the ground ends, some 68 m behind the finish
  get groundEnd() { const L = this.track.line; return L ? L.x[L.n] : this.track.finishX + 68; }
  lower(rows, { list, tints = [], ground = [], green = [], yard = [] } = {}) {
    const end = this.groundEnd;      // (nothing stands beyond it: two rows of houses ran on over the water like piers. The numbers are drawn all the same, the light on the ground was baked for these places)
    const T = this.track, names = list.filter((n) => this.kits.has(n)); if (!names.length) return; const below = (e) => { if (e) { e.deep = e.noshade = true; e[this.kits.has(e.model.name + '_far') ? 'front' : 'low'] = true; } };      // (low: from 27 m on a flat picture; a tree with lighter versions of its own stays a tree)
    rows.forEach(([z, down], k) => { let x = T.x0 - 6 + k * 5, i = 0; const trees = green.filter((n) => this.kits.has(n)); while (x < T.finishX + 110) { const n = names[Math.floor(this.r() * names.length)], m = this.kits.get(n), wide = this.span(n), base = Math.min(T.street(x), T.street(x + wide)); const own = m.kind === 'low', /* made for this place: seen from above, unturned, so that the baked sun is right */ h = this.r() * 1.6, tint = tints.length ? tints[Math.floor(this.r() * tints.length)] : null, e = x + wide > end ? null : this.put(n, { x: own ? x : x + wide, y: base + down - (m.ridge ?? m.h) + 1.5 + h, z: own ? z - 0.4 : z - (m.d || 9), rot: own ? 0 : Math.PI, tint, order: 7 }); if (e) { e.low = true; e.noshade = true; e.flat = own && z > 20; } const gap = this.r() < 0.3 ? 3 + this.r() * 5 : 0.1;
      // a tree in each gap: no view through to the end of the ground
      for (let q = 1, m = trees.length && gap > 1 ? Math.round(gap / 3.4) : 0; q <= m; q++) { const u = x + wide + gap * (q - 0.5) / m, k2 = i++, t = u > end - 3.5 ? null : this.put(trees[k2 % trees.length], { x: u, y: T.street(u) + ground[k], z: z - 4.5 - (i % 3) * 1.3, scale: 0.8 + (i * 7 % 5) * 0.08, rot: i * 2.4, order: 7 }); below(t); if (!k) this._bed(t); }
      if (!k && gap > 2.8 && x + wide + gap / 2 < end - 3) { const u = x + wide + gap / 2; this._below('yard_set', { x: u, y: T.street(u) + ground[0], z: z - 8.3, rot: Math.PI }); }      // the corner of the yard that one sees from above
      x += wide + gap; } });
    // the strip of ground at the foot of the wall: trees and things of the people who live there. Own numbers: the light bake counts on the order of r()
    const r = rng(T.seed * 17 + 3), L = [green, yard || []].map((l) => l.filter((n) => this.kits.has(n))); let last = ''; if (L[0].length && (L[1].length || !yard)) for (let x = T.x0 + 2, i = 0; x < T.finishX + 100; x += 2.8 + r() * 2.2, i++) { const tree = i % 3 === 0; if (!tree && !yard) continue; /* only the trees: the edge of the street hides what stands there */ const l = L[tree ? 0 : 1].filter((n) => n !== last), n = l[Math.floor(r() * l.length)] || L[1][0], m = this.kits.get(n), y = Math.min(T.street(x - m.w / 2), T.street(x + m.w / 2)); if ((T.sides || []).some((d) => d.z0 > 2 && x > d.x0 - 7 && x < d.x1 + 3)) continue; /* a roof to jump onto stands there */ if (Math.abs(T.street(x + 2) - T.street(x - 2)) > 1.4 && !tree) continue; last = n; const at = { x, y: y + ground[0], z: tree ? 2.9 + r() * 0.3 /* free of the eaves and bays, which begin at 3.7 */ : 4.0 + r() * 0.6, scale: tree ? 0.66 + r() * 0.16 : 1, rot: tree ? r() * 6 : Math.PI * (r() < 0.5 ? 0 : 1), order: 7 }; if (x < end - 3) { const e = this.put(n, at); below(e); if (tree) this._bed(e); } }
  }
  // The soil a tree of the lower quarter grows in, with a ring of stones and a lantern (only kits that have one)
  _bed(t) { if (t) this._below('tree_bed', { x: t.x, y: t.y, z: t.z, rot: Math.round(this._some(t.x) * 13) * Math.PI / 7 + 2.6 }); }
  _below(name, o) { const e = this.put(name, { order: 7, ...o }); if (e) e.deep = e.low = e.noshade = true; return e; }
  // Behind the finish the camera moves out over the right edge of the street and stays there (camera.js): a wall, flower pots or a lamp under its nose would fill the last picture
  lens(x, w = 0) { const X = this.track.finishX; return x + w > X - 2 && x - w < X + 34; }
  // The edge of the street above the lower quarter: railings, low walls and plants in runs with gaps between them. Own numbers (the light bake counts on the order of r()). Nothing on the way
  // through the air down to a roof, where the street bends or breaks off, or where something else stands; and nothing where somebody chases the rider: there the mirror needs the drawing calls.
  // Two kinds on every 60 m, whole up to 31 m, from there on all together in one call
  brink(list, { z = 1.97, run = [2, 4], gap = [4, 11], hunts = this.track.hunts || [] } = {}) {
    const T = this.track, r = rng(T.seed * 31 + 7), names = list.filter((n) => this.kits.has(n)), roofs = (T.sides || []).filter((d) => d.z0 > 2); let two = names, left = 0, until = -1e9, last = ''; if (!names.length) return; for (const n of names) this.kits.get(n).light = true;
    for (let x = T.x0 + 3; x < T.finishX + 40;) {
      if (left < 1) { x += gap[0] + r() * (gap[1] - gap[0]); left = run[0] + Math.floor(r() * (run[1] - run[0] + 1)); }
      if (this.lens(x, 2.5)) { x += 1.2; continue; }
      if (x > until) { const k = Math.floor(r() * names.length), q = names.length > 1 ? 1 + Math.floor(r() * (names.length - 1)) : 0; two = [names[k], names[(k + q) % names.length]]; until = x + 60; }
      const n = two.find((q) => q !== last) || two[0], m = this.kits.get(n), w = m.wall, a = T.street(x), s = (T.street(x + w) - a) / w;
      if ([0.25, 0.5, 0.75].some((k) => Math.abs(T.street(x + w * k) - a - s * w * k) > 0.05) || roofs.some((d) => x + w > d.x0 - 15 && x < d.x1 + 8) || hunts.some((h) => x + w > h.x && x < h.x1 + 50) || !this._free(m, x, z, 0.25, (q) => q.kind === 'edge')) { x += 1.2; continue; }
      const e = this.put(n, { x, z, y: a + 0.015, slope: s, order: 1 }); if (e) e.front = true; last = n; left--; x += w + 0.04;
    }
  }
  // Garden walls between two houses: from x0 on, as many as there is room for; they follow the slope of the street
  fence(x0, x1, list, { z = -6.05, tints = [] } = {}) {
    const T = this.track, r = rng(Math.round(x0 * 8) + 11), names = list.filter((n) => this.kits.has(n)); let x = x0 + 0.05, last = '';
    for (;;) { const l = names.filter((n) => x + this.kits.get(n).wall < x1 + 0.1), n = l.find((q) => q !== last && r() < 0.6) || l[0]; if (!n) return; const m = this.kits.get(n), w = m.wall, s = (this.H(x + w, z + 0.2) - this.H(x, z + 0.2)) / w; if (Math.abs(s) < 0.3) this.put(n, { x, z, y: this.H(x, z + 0.2), slope: s, tint: tints.length ? tints[Math.floor(r() * tints.length)] : null, order: 6 }); last = n; x += w + 0.02; }
  }
  // Where the street ends, below the run-out: the race has closed it with barriers and straw, trees and a wall stand behind them, and the houses (list, tints; from x on) go on to the last metre. Seen from far
  // above, the bare end of the road seemed to float over the town. Numbers of its own and no shadows: the light bake counts on the order of r() and knows nothing of these things
  // across: [model, left edge (z), metres above the street]: houses that stand across the end, where the lane turns off. Without them the street ends as a bare plate with a cut edge
  closing(x, { list, tints, trees, wall, up = 0, across = null }) {
    const T = this.track, X = T.finishX, was = this.r, turn = -Math.PI / 2, L = []; this.r = rng(T.seed * 23 + 5);
    // (turned towards the riders who come down: what is left and right of a model lies across the street then)
    const face = (name, dx, z, o = {}) => { const n = [].concat(name).find((k) => this.kits.has(k)), b = n && this.kits.get(n).box; if (b) L.push(this.put(n, { x: X + dx, z: z - (b.min.x + b.max.x) / 2, rot: turn, order: 1, ...o })); };
    L.push(...this.row(x, X + 67, { list, tints }));
    for (let i = 0; i < 3; i++) face(i === 1 ? ['crowd_barrier_b', 'crowd_barrier'] : 'crowd_barrier', 49 + (i % 2) * 0.3, -4.55 + i * 2.6);
    face('hay_stack', 47.2, -2.7); face('tyre_wall', 47.4, 0.6); if (!across) face(wall, 66, -1.3, { dy: up });
    (across || []).forEach(([n, z, h = 0], i) => { const b = this.kits.get(n)?.box; if (!b) return; face(n, this.groundEnd - X - 0.5, z + (b.max.x - b.min.x) / 2, { y: T.street(X + 60) + h, dy: 0, tint: tints[(i * 3 + 1) % tints.length] }); if (L.at(-1)) L.at(-1).across = true; });
    const t = trees.filter((n) => this.kits.has(n)); (across ? [[56, -4.9, 0.95], [60, 0.6, 0.85]] : [[57, -4.9, 0.95], [62, 0.9, 0.9], [64.5, -3.4, 0.8]]).forEach(([dx, z, scale], i) => { if (t.length) L.push(this.put(t[i % t.length], { x: X + dx, z, scale, rot: 1.1 + i * 2.3, order: 1 })); });
    for (const e of L) if (e) e.noshade = true; this.r = was;
  }
  // The same small thing every `step` metres. f(x, i) → options or null
  every(x0, x1, step, name, f = () => ({})) { let i = 0; for (let x = x0; x <= x1; x += step, i++) { const o = f(x, i); if (o) this.put(o.name || name, { x: x + (o.dx || 0), ...o }); } }

  // ---- light and air -------------------------------------------------------------------------------------------------------
  _light() {
    const L = this.look, n = this.q.shadow, l = this.light = new THREE.DirectionalLight(L.sun, L.power); l.castShadow = true; l.shadow.mapSize.set(n * (this.wide || 1), n); const e = this.box = 2.3, c = l.shadow.camera; c.left = c.bottom = -e; c.right = e * (this.wide === 2 ? 3 : 1); c.top = e; c.near = 0.5; c.far = 46; l.shadow.bias = -0.0006; l.shadow.normalBias = 0.012; l.shadow.radius = 1.5; this.scene.add(l, l.target);
    c.layers.set(CAST);      // the shadow map sees only this layer: one mesh for rider and bike (caster.js) and the people near him (folk.js)
    this.envRT = L.env(this.stage.renderer); this.scene.environment = this.envRT.texture; this.scene.environmentIntensity = 1; this.mirror = new StreetMirror(this.stage.renderer, L).use(); U.uShadowT.value = null;
  }
  atmosphere() { this.look.apply(); const B = this.biome, w = B.wind || {}, fx = this.stage.fx, G = B.grade || {}; U.uWind.value.set(w.x ?? 1, w.z ?? 0.3, w.strength ?? 1, 0); fx.bloom = G.bloom ?? 0.4; fx.threshold = G.threshold ?? 0.9; fx.shafts = G.shafts ?? 0; fx.sat = G.sat ?? 1; fx.contrast = G.contrast ?? 1; fx.vignette = G.vignette ?? 0.2; }
  // Only the stretch of street in view is handed to the chip. Open ground beside it ends where houses and trees end (xr): further on it would be an empty plate in front of the painted town
  _yards() {
    const c = this.cam.position.x, o = this._ya || (this._ya = [0, 0]), l = Math.min(this.xr(-5.6, o)[0], this.xr(2.1, o)[0]) - 4, far = c + 400, end = Math.min(far, c + (this.biome.yards || 1e6));
    for (const p of this._parts || (this._parts = [...this.street.parts.values()].filter((q) => q.mesh))) { const P = p.P, n = P.length / 12, to = p.open ? end : far; let i = p.end < n ? p.end : n, j = p.from < n ? p.from : p.from === undefined ? 0 : n; while (i > 0 && P[i * 12 - 12] > to) i--; while (i < n && P[i * 12] <= to) i++; while (j > 0 && P[j * 12 - 9] >= l) j--; while (j < i && P[j * 12 + 3] < l) j++; p.end = i; p.from = j; p.mesh.geometry.setDrawRange(j * 6, (i - j) * 6); }
  }
  // How far the full models reach: less on weak phones
  _nearOf(q) { return (this.biome.near || 26) * { 0.5: 0.5, 0.8: 0.8 }[q.lod] || this.biome.near || 26; }
  _near() { this.placer.near = this._nearOf(this.stage.q); this.placer.skin(this.stage.q.lod > 0.5); }
  // From medium to low a hot phone goes in the middle of a ride: what the far scenery needs for it lies ready (the other steps wait for the next stop, or change nothing in those lists)
  _spare() { const q = this.stage.q === QUALITY.medium ? QUALITY.low : null; this.placer.spare(q, q && this._nearOf(q)); }
  // calm: while riding nothing is done that needs new shader programs (that would stop the picture for a moment)
  applyQuality(calm = false) { const q = this.q = this.stage.q, l = this.light; this._near(); this.rain?.quality(q); this.placer.q = q; this.placer.calm = calm; this.placer.dirty(); if ((this.softLate = calm)) return; this._spare(); this._shade(); this.wet?.level(q, this.tiles.mats.values()); for (const m of [...this.kits.mats.values(), ...this.tiles.mats.values()]) { if (!!m.defines.SOFT !== q.soft) { if (q.soft) m.defines.SOFT = 1; else delete m.defines.SOFT; m.needsUpdate = true; } } }
  // A second window beside that of the hero in the shadow map, for the folk (render/folk.js). To be called while the level loads: the map is made anew
  // The picture of the shadows, in the size of the level: a new buffer, so never while somebody rides
  _shade() { const q = this.stage.q, s = this.light?.shadow; if (!s) return; s.mapSize.set(q.shadow * (this.wide || 1), q.shadow); s.map?.depthTexture?.dispose(); s.map?.dispose(); s.map = null; U.uShadowT.value = null; }
  folkShadow(on) { const l = this.light, c = l?.shadow.camera; this.wide = on ? 2 : 1; U.uFolkK.value.set(1 / this.wide, 0, 0, 0); if (!l) return; c.right = this.box * (on ? 3 : 1); c.updateProjectionMatrix(); this._shade(); }
  // Visible range of x at depth z, never further than `reach` ahead (behind that the haze has swallowed everything)
  xr = (z, o) => { const c = this.cam; if (this._back) { o[0] = c.position.x - 60; o[1] = c.position.x + 60; return o; } const d = Math.max(0.5, c.position.z - z), far = c.position.x + (this.biome.reach || 130); o[0] = c.position.x + d * this._ta; o[1] = this._tb === null ? far : Math.min(far, c.position.x + d * this._tb); return o; };
  // The same for a list of placed things (kits.js); low: from there on in any case
  sight(P, low) { const c = this.cam.position; P.view(c.x, c.z, this._ta, this._tb === null ? Infinity : this._tb, c.x + (this.biome.reach || 130), this._back ? 60 : 0, low, c.x + (this.biome.deep || this.biome.reach || 130), this._tc); P.update(); }

  update(dt, cam, hero = { x: cam.position.x + 4, y: cam.position.y - 2, speed: 0 }) {
    this.time += dt; U.uTime.value += dt; this.cam = cam; const e = cam.matrixWorld.elements, yaw = Math.atan2(-e[8], e[10]), hf = Math.atan(Math.tan(cam.fov * DEG / 2) * cam.aspect * 1.04); this._ta = Math.tan(clamp(yaw - hf - 0.02, -1.4, 1.4)); this._tb = yaw + hf > 1.45 ? null : Math.tan(yaw + hf + 0.02);
    // The picture ends on the right as well (towards the valley): so many metres ahead a thing there has to stand for every metre beside the camera. By the four corners of the picture, so that
    // it holds for a camera that looks down or leans. Without it every house of the lower quarter beside and in front of the camera was drawn, up to 30 000 triangles that nobody ever saw
    { const t = Math.tan(cam.fov * DEG / 2), h = t * cam.aspect * 1.04; let s = 0; for (let i = 0; i < 4; i++) { const a = i & 1 ? h : -h, b = i & 2 ? t : -t, x = a * e[0] + b * e[4] - e[8], z = a * e[2] + b * e[6] - e[10]; if (!(x > 0.05)) s = Infinity; else if (z / x > s) s = z / x; } this._tc = s < 50 ? 1 / (Math.max(0, s) + 0.04) : -1e6; }      // (s < 0: the camera looks to the left, nothing right of it is in the picture)
    this._back = Math.abs(yaw) > 1.62 || yaw - hf < -1.42; this.placer.low = yaw > 0.6 || yaw < -1.9; this.far.group.visible = yaw < 0.75; this.placer.x = cam.position.x; this.placer.eye = cam.position;
    // gates, washing lines and posts between the camera and the rider: he is seen through a soft window in them (kits.js, PEEK)
    { const Q = this._pk || (this._pk = V()), P = U.uPeek.value, f = cam.projectionMatrix.elements; Q.set(hero.x, hero.y + 0.4, hero.z || 0).applyMatrix4(cam.matrixWorldInverse); const d = -Q.z; U.uPeekD.value = Math.max(0, d - 0.75 - (hero.hold || 0) /* from high above him, before the start, the gate is nearer to the camera than he is, although it still lies ahead of him */); if (d > 0.5) P.set(Q.x * f[0] / d - f[8], Q.y * f[5] / d - f[9], d / (f[0] * 0.75), d / (f[5] * 1.2)); }
    U.uHero.value.set(hero.x, hero.y, hero.z || 0, hero.speed || 0);
    // which of the thousand things are in view: asked for every second picture, at once after a jump of the camera or a turn
    { const p = cam.position, w = this._was || (this._was = { x: 1e9, yaw: 0, n: 0 }); if (w.n || Math.abs(p.x - w.x) > 0.8 || Math.abs(yaw - w.yaw) > 0.03 || !(dt > 0)) { w.x = p.x; w.yaw = yaw; w.n = 0; this.sight(this.placer); } else w.n = 1; }
    this._yards(); this.wet?.update(cam);
    // the shadow box holds just the hero: sharp shadows from a small map
    const l = this.light, sun = this.sunAt(hero.x); l.intensity = this.look.power * (0.10 + 0.90 * sun); const R = this._r || (this._r = V()), Up = this._u || (this._u = V()), P = this._p || (this._p = V()), k = 2 * this.box / l.shadow.mapSize.y; P.set(hero.x, hero.y + 0.45, hero.z || 0); R.set(0, 1, 0).cross(this.sun).normalize(); Up.crossVectors(this.sun, R); const a = P.dot(R), b = P.dot(Up); P.addScaledVector(R, Math.round(a / k) * k - a).addScaledVector(Up, Math.round(b / k) * k - b); l.target.position.copy(P); l.position.copy(P).addScaledVector(this.sun, 6); l.target.updateMatrixWorld(); l.updateMatrixWorld(); l.shadow.updateMatrices(l); { const M = U.uShadowM.value.copy(l.shadow.matrix).elements; if (this.wide === 2) for (let i = 0; i < 16; i += 4) M[i] *= 2; } if (l.shadow.map) U.uShadowT.value = l.shadow.map.depthTexture;
    U.uHeroC.value.w = this.look.night ? 1 : sun; this._feet(hero); this.wet?.body(hero, this.look.night ? 0.55 : 0.72 + 0.28 * sun);
    const base = this.track.street(clamp(cam.position.x + 6, this.track.x0, this.track.finishX + 60)); this.gy = this.gy === undefined || Math.abs(this.gy - base) > 30 ? base : damp(this.gy, base, 0.7, dt); this.rain?.update(dt, cam, hero); U.uFogP.value.set(this.look.fog[0] * (1 + 0.7 * (this.rain?.now || 0)), this.look.fog[1], this.gy, this.look.fog[3]); this.far.update(cam, this.gy); this.flare.update(dt, cam);
    if (this.crowdAt(hero.x)) this.excite = Math.max(this.excite || 0, 0.9); cheer.value = damp(cheer.value, this.excite || 0.25, 3, dt); if (this.excite) this.excite = Math.max(0, this.excite - dt * 0.35); for (const f of this.updaters) f(dt, this, hero);
  }
  // Lowest point of a tyre (0 rear, 1 front) as it is drawn: in the plane of the wheel, towards the ground → v; returns the height of the ground there
  foot(bike, i, v) {
    const T = this.track, o = i ? bike.anchors.frontAxle : bike.anchors.rearAxle, m = o.matrixWorld.elements, l = Math.hypot(m[8], m[9], m[10]) || 1, ax = m[8] / l, ay = m[9] / l, az = m[10] / l; v.setFromMatrixPosition(o.matrixWorld);
    let s = (T.topBelow(v.x + 0.15, v.y) - T.topBelow(v.x - 0.15, v.y)) / 0.3; if (Math.abs(s) > 1.5) s = 0; const n = 1 / Math.hypot(1, s), d = (ay - s * ax) * n, x = -s * n - d * ax, y = n - d * ay, z = -d * az, k = 0.36 / Math.max(0.2, Math.hypot(x, y, z)); v.x -= x * k; v.y -= y * k; v.z -= z * k; return T.topBelow(v.x, v.y + 0.3);
  }
  // Contact shadows: on the ground below both wheels, wider and fainter the higher the bike flies, crisp only while a tyre presses down. In a crash
  // rider and bike lie apart: then one large soft spot below each of them
  _feet(hero) {
    const run = hero.run, A = hero.bike?.anchors, F = U.uFeet.value, K = U.uFeetK.value, T = this.track, v = this._fv || (this._fv = V()); if (!run || !A) return; const L = run.loose;
    if (run.state === 'crash' && L.active) { F[0].set(hero.x, 0, hero.z, 0.62); F[1].set(L.x, 0, L.z, 0.5); for (const [i, y] of [[0, hero.y], [1, L.y]]) { const f = F[i], h = Math.max(0, y - (f.y = T.topBelow(f.x, y + 0.5)) - 0.25); f.w /= 1 + 2.5 * h * h; } K.set(5, 9, 0, 0); return; }
    let up = 0; for (let i = 0; i < 2; i++) { const g = this.foot(hero.bike, i, v), h = Math.max(0, v.y - g); up = Math.max(up, h); F[i].set(v.x, g, v.z, (this.look.night ? 0.8 / (1 + 0.35 * h) : 0.55 / (1 + 0.5 * h)) * clamp((7 - h) * 0.5, 0, 1)); K.setComponent(2 + i, 0.62 * clamp(1 - h / 0.05, 0, 1)); }
    const w = 1 / (1 + 0.7 * up) ** 2; K.x = 9 * w; K.y = 34 * w;
  }
  // Share of the sun that reaches the rider at x (shadows of houses, trees and awnings, computed by tools/bake/level.py)
  sunAt(x) { const S = this.shine, open = 1 - (this.under?.(x) || 0); if (!S || !open) return open; const f = clamp((x - S.x0) / S.dx, 0, S.sun.length - 1.001), i = f | 0; return open * lerp(S.sun[i], S.sun[i + 1], f - i); }
  get sunDir() { return this.sun; }
  dispose() { this.disposed = true; this.placer.dispose(); this.street?.dispose(); this.tiles?.dispose(); this.wet?.dispose(); this.rain?.dispose(); this.kits.dispose(); this.sky?.dispose(); this.flare?.dispose(); this.far?.dispose(); this.envRT?.dispose(); this.mirror?.dispose(); this.light?.shadow.map?.dispose(); U.uShadowT.value = null; this.biome.dispose?.(this); }
}
const OPEN = new Set(['house', 'wall', 'far', 'cross', 'hang', 'hanging', 'retaining']);      // what a parked car may stand in front of or below
const BESIDE = (m) => m.kind === 'crowd' || /^(crowd_barrier|tape_post)/.test(m.name) || (m.kind === 'plant' && m.h < 0.6), CROWD = ['crowd_a', 'banner_a', 'crowd_b', 'person_h', 'crowd_c', 'banner_b', 'person_c', 'person_b', 'banner_c', 'person_d', 'person_f', 'person_g', 'person_e', 'person_a'];
export const hex = (h) => { const n = parseInt(h.slice(1), 16); return [(n >> 16) / 255, (n >> 8 & 255) / 255, (n & 255) / 255]; };
