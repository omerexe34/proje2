// What the rides without an end need besides the trail: the tunnel that joins the end of the street with its beginning, the things that stand and roll in
// the way (game/hazards.js says where) and the flag at the place where the best ride ended.
// The rider goes into the tunnel behind the finish (A), is moved to the same place in the tunnel before the start (B) 20 m before its end, and comes out at x = 0. Both look
// alike from there on, and the way out is a white glare until he is nearly there, so nobody can see the change.
// Models, baked in the light of each map (tools/bake/kit_gate.py, kit_play.py): kit_gate_<look>.glb with `mouth` (front, looks towards −X, and the first 9.2 m inside) and `vault`
// (4.6 m, lamp in the middle), kit_play_<look>.glb with everything of HAZARDS, the moped and `flag`. Inside: z −4.6 … 2.4, 6.2 m high in the middle, floor 2 cm above the street.
import * as THREE from 'three';
import { U, FOG_V, WHITE } from './globals.js';
import { Placer, bakedMaterial } from './kits.js';
import { HAZARDS } from '../game/hazards.js';
import { MOPED } from './folk.js';
import { clamp, smooth01 } from '../core/math.js';

const RING = 4.6, DEEP = 9.2, Z0 = -4.6, Z1 = 2.4, HIGH = 6.2, MID = (Z0 + Z1) / 2;
// name: what is said when it bursts; colors: pieces that fly; sound, puff: see fx.js and audio.js; roll: sound when it comes rolling
const LOOK = {
  barrier: { colors: ['#d8452a', '#f3efe6', '#b98a55'], sound: 'crate' }, crates: { colors: ['#b98a55', '#8a6238', '#d9b27c'], sound: 'crate' }, sofa: { colors: ['#8c4a3a', '#d8c9a8', '#6f3a2e'], sound: 'crate', puff: 'dirt' },
  simit_cart: { colors: ['#c98a3c', '#e8c27a', '#b8342a'], sound: 'crate' }, melon_cart: { colors: ['#3f7a3a', '#d8433a', '#8a6238'], sound: 'pot' }, hay: { colors: ['#d9b45a', '#c39a3f', '#ecd08a'], sound: 'crate', puff: 'grass' }, rock: { colors: ['#8d8a82', '#a9a59b', '#6f6c66'], sound: 'pot', puff: 'dirt' },
  log: { colors: ['#7a5a3a', '#a27b4f', '#5f452c'], sound: 'crate' }, sandbags: { colors: ['#cdb98c', '#b7a273', '#e0d2ab'], sound: 'crate', puff: 'dirt' }, cone: { colors: ['#f0641e', '#ffffff'], sound: 'crate' }, stools: { colors: ['#b98a55', '#8a6238', '#d8c08a'], sound: 'crate' },
  barrel: { colors: ['#3a6a8c', '#8d8a82'], sound: 'crate', roll: 'whoosh' }, melon: { name: 'Karpuz', colors: ['#d8433a', '#3f7a3a', '#f0665c', '#1f1a16'], sound: 'pot', roll: 'whoosh' },
};

export class Playset {
  static async create(world, { wild = false } = {}) { const P = new Playset(world, wild); await P._load(); return P; }
  constructor(world, wild) { this.w = world; this.wild = wild; this.L = world.track.loop; this.on = false; this.run = null; this.group = new THREE.Group(); this.group.name = 'Playset'; world.scene.add(this.group); this.hole = new THREE.Group(); this.group.add(this.hole); this.placer = new Placer(world.scene, world.q); this.placer.low = true; this.hid = []; }

  async _load() {
    const w = this.w, K = w.kits, bad = K.failed, look = w.look.base; w.biome.pave = { ...w.biome.pave, ...this._floors() };
    for (const k of [`gate_${look}`, `play_${look}`]) if (await exists(`${K.base}kit_${k}.glb`)) await K.load(k); K.failed = bad;
    this._tunnel(); this._things(); this._flag(); this._moped(); this.placer.build(); this._hide(); w.kits.release(); await w.pictures(); this.show(null);
  }
  // The floor of the tunnel shows the stones of the street before it
  _floors() { const s = this.w.biome.street, l = s?.section?.(this.w.track.sf?.[0], 1, {})?.lanes?.find((q) => q.feet) || s?.section?.('street', 1, {})?.lanes?.find((q) => q.feet); return l ? { mouth: [l.tile, 0.02], vault: [l.tile, 0.02] } : {}; }
  model(name) { return this.w.kits.has(name) ? this.w.kits.get(name) : (this.own || (this.own = {}))[name] || (this.own[name] = simple(name)); }

  // ---- the tunnel ----------------------------------------------------------------------------------------------------------
  _tunnel() {
    const L = this.L, T = this.w.track, M = this.model('mouth'), V = this.model('vault'), y = (x) => T.street(clamp(x, T.x0, L.end)), put = (m, x, rot = 0) => this.placer.add(m, { x, y: y(x), z: rot ? 2 * MID : 0, rot, order: 1 });
    // (turned round about its middle: the inside is as wide on the right as on the left of z = MID)
    put(M, L.in); for (let x = L.in + DEEP; x < L.end - DEEP - 0.1; x += RING) put(V, x); put(M, L.end, Math.PI);
    for (let x = -L.tube; x < -DEEP - 0.1; x += RING) put(V, x); put(M, 0, Math.PI);
    // the light at the end: white, thinner when the rider comes near; around it a glow over everything
    const flat = new THREE.PlaneGeometry(1, 1).rotateY(-Math.PI / 2), glare = (x, k) => { const m = new THREE.Mesh(flat, new THREE.ShaderMaterial({ uniforms: { a: { value: 1 }, c: { value: this._bright() } }, transparent: true, depthWrite: false, depthTest: !k, fog: false, vertexShader: 'varying vec2 vU; void main() { vU = uv * 2.0 - 1.0; gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 ); }', fragmentShader: k ? 'varying vec2 vU; uniform float a; uniform vec3 c; void main() { float d = length( vU ); gl_FragColor = vec4( c, a * 0.5 * pow( max( 0.0, 1.0 - d ), 2.2 ) ); }' : 'uniform float a; uniform vec3 c; void main() { gl_FragColor = vec4( c, a ); }' })); m.position.set(x - (k ? 0.6 : 0.12), y(x) + (k ? 2.9 : HIGH / 2 + 0.1), MID); m.scale.set(1, k ? 13 : HIGH + 0.6, k ? 13 : Z1 - Z0 + 0.6); m.renderOrder = k ? 69 : 68 /* after the sea */; m.frustumCulled = false; this.hole.add(m); return m; };
    // (seen only while the ride goes through the tunnel)
    this.ends = [[glare(L.end, 0), glare(L.end, 1), L.end], [glare(0, 0), glare(0, 1), 0]];
    const back = new THREE.Mesh(flat, new THREE.MeshBasicMaterial({ color: 0x000000, fog: false, toneMapped: false, side: THREE.DoubleSide })); back.position.set(-L.tube + 0.05, y(-L.tube) + HIGH / 2, MID); back.scale.set(1, HIGH + 1, Z1 - Z0 + 1); this.hole.add(back);
  }
  _bright() { const c = U.uFogSunC.value; return new THREE.Vector3(1, 1, 1).lerp(c, this.w.look.night ? 0.62 : 0.12); }
  // Nothing of the map stands inside the tunnel or in its front
  _hide() {
    const L = this.L, T = this.w.track, inside = (e, a, b) => { const m = e.model.box, y = e.y - T.street(clamp(e.x, T.x0, L.end)); return e.x1 > a && e.x0 < b && e.zc + e.zr > Z0 - 0.3 && e.zc - e.zr < Z1 + 0.3 && y + m.min.y * e.scale < HIGH + 0.8 && y + m.max.y * e.scale > 0.02; };
    for (const [m, list] of this.w.placer.lists) if (m.kind !== 'house') for (const e of list) if (inside(e, L.in - 0.6, L.end + 30) || inside(e, -L.tube - 30, 0.4)) this.hid.push(e);
  }

  // ---- things in the way ---------------------------------------------------------------------------------------------------
  _things() {
    this.sets = new Map(); const kinds = Object.keys(HAZARDS); for (const k of kinds) { const m = this.model(k), n = k === 'melon' ? 16 : 10; this.sets.set(k, new Batch(this.group, m, n)); }
    // a soft shadow under each
    const m = new THREE.ShaderMaterial({ uniforms: U, transparent: true, depthWrite: false, fog: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4, vertexShader: FOG_V + 'varying vec2 vU; varying float vF; void main(){ vU = uv * 2.0 - 1.0; vec4 w = instanceMatrix * vec4( position, 1.0 ); vF = fogOf( w.xyz - cameraPosition ).a; gl_Position = projectionMatrix * viewMatrix * w; }', fragmentShader: 'varying vec2 vU; varying float vF; void main(){ float a = smoothstep( 1.0, 0.25, length( vU ) ); gl_FragColor = vec4( 0.05, 0.06, 0.10, a * 0.62 * ( 1.0 - vF ) ); }' });
    this.blob = new THREE.InstancedMesh(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), m, 40); this.blob.frustumCulled = false; this.blob.renderOrder = 1; this.blob.count = 0; this.group.add(this.blob);
  }
  _draw(cam) {
    const H = this.mode?.hazards, T = this.w.track, x = cam.position.x; for (const s of this.sets.values()) s.n = 0; let b = 0, move = false; if (H) for (const o of H.list) {
      if (!o.on || o.x < x - 3 || o.x > x + 120) continue; const s = this.sets.get(o.kind), K = o.K, roll = K.roll; if (roll && !o.wait) move = true; const up = (T.street(o.x + 0.5) - T.street(o.x - 0.5)); s.put(o.x, o.y - (roll ? 0 : 0.01), o.z, roll ? -o.a : 0, o.yaw, roll ? 0 : clamp(up, -0.6, 0.6));
      if (b < 40) { const B = s.model.box, l = (B.max.x - B.min.x) * 1.35, d = (B.max.z - B.min.z) * 1.25, h = roll ? clamp(1 - (o.y - K.r - T.street(o.x)) * 0.8, 0.2, 1) : 1; _q.setFromAxisAngle(_z, Math.atan(up)); _p.set(o.x + 0.05, T.street(o.x) + 0.014, o.z - 0.03); _s.set(l * h, 1, d * h); this.blob.setMatrixAt(b++, _m.compose(_p, _q, _s)); }
    }
    for (const s of this.sets.values()) s.done(); if (b || this.blob.count) { this.blob.count = b; this.blob.instanceMatrix.needsUpdate = true; } this.blob.visible = b > 0; void move;
  }
  _flag() { this.flags = new Batch(this.group, this.model('flag'), 2); this.chalk = new THREE.Mesh(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), new THREE.ShaderMaterial({ transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4, vertexShader: 'varying vec2 vU; void main() { vU = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 ); }', fragmentShader: 'varying vec2 vU; void main() { float c = mod( floor( vU.x * 3.0 ) + floor( vU.y * 24.0 ), 2.0 ), e = smoothstep( 0.0, 0.08, vU.x ) * smoothstep( 1.0, 0.92, vU.x ); gl_FragColor = vec4( mix( vec3( 0.10 ), vec3( 0.95 ), c ), 0.82 * e ); }' })); this.chalk.renderOrder = 1; this.group.add(this.chalk); }
  _mark() {
    const x = this.mode?.flag ?? null, T = this.w.track, F = this.flags; F.n = 0; this.chalk.visible = x !== null; if (x !== null) { const y = T.street(x), a = Math.atan2(T.street(x + 0.5) - T.street(x - 0.5), 1); F.put(x, T.street(x), -3.55, 0, 0, 0); F.put(x, T.street(x), 1.75, 0, 0, 0); this.chalk.position.set(x, y + 0.016, -0.95); this.chalk.rotation.set(0, 0, a); this.chalk.scale.set(0.9, 1, 5.1); } F.done();
  }

  // The dayı's moped: frame, fork (turns about the steering head), two wheels. He himself is drawn by folk.js at the same place
  _moped() { this.mop = ['moped', 'moped_fork', 'moped_wheel'].map((n) => new Batch(this.group, this.model(n), n === 'moped_wheel' ? 2 : 1)); }
  _drive(h) {
    const [B, F, W] = this.mop, M = MOPED; B.n = F.n = W.n = 0; if (h?.mode === 'ride') {
      const st = -clamp(h.steer * 0.16, -0.35, 0.35), R = _m2.compose(_p.set(h.x, h.y, h.z), _q.setFromEuler(_e.set(h.lean || 0, h.yaw || 0, h.pitch || 0)), _s.set(1, 1, 1)); B.at4(R); const ax = _p.set(-Math.sin(M.rake), Math.cos(M.rake), 0).normalize(); _q.setFromAxisAngle(ax, st); _m3.makeRotationFromQuaternion(_q); _m3.setPosition(M.head[0], M.head[1], 0); F.at4(_m4.multiplyMatrices(R, _m3));
      const spin = _m5.makeRotationZ(-(h.spin || 0) % (Math.PI * 2)); W.at4(_m4.copy(R).multiply(_m3.makeTranslation(M.rear, M.r, 0)).multiply(spin)); _q.setFromAxisAngle(ax, st); _m3.makeRotationFromQuaternion(_q); _p.set(M.front - M.head[0], M.r - M.head[1], 0).applyQuaternion(_q); _m3.setPosition(M.head[0] + _p.x, M.head[1] + _p.y, _p.z); W.at4(_m4.multiplyMatrices(R, _m3).multiply(spin));
    } B.done(); F.done(); W.done();
  }

  // For the mirror (rear.js): what moves here, and the tunnel. k: how deep in the dark is x?
  get moving() { return this.mop.flatMap((b) => b.meshes); }
  get tunnel() { return { k: (x) => (this.open ? this._under(x) : 0), meshes: this.placer.batches.flatMap((B) => B.meshes) }; }

  // ---- in the game ---------------------------------------------------------------------------------------------------------
  // run: the ride that begins now, through the tunnel when its way of playing has no end; null: everything as in the ordinary race
  show(run, mode = null) {
    const on = !!run, hole = on && !!mode?.loop, w = this.w; this.run = run; this.mode = mode; this.on = on; this.group.visible = on; if (hole !== this.open) { this.open = this.hole.visible = hole; for (const e of this.hid) e.off = hole; w.placer.dirty(); for (const B of this.placer.batches) for (const m of B.meshes) m.visible = false; this.placer.dirty(); w.under = hole ? (x) => this._under(x) : null; if (!hole) this._dark(0); }
  }
  // How deep in the dark (0 … 1) is somebody at x?
  _under(x) { const L = this.L, d = x < 0.5 ? Math.min(x + L.tube + 40, 0.5 - x) : x > L.in - 0.5 ? x - L.in + 0.5 : 0; return smooth01(d / 6); }
  // Highest place for the camera
  roof(x, z) { const k = this._under(x); if (k <= 0) return 1e9; const R = (Z1 - Z0) / 2 - 0.35, d = Math.min(Math.abs(z - MID), R - 0.2); return this.w.track.street(clamp(x, this.w.track.x0, this.L.end)) + HIGH - R + Math.sqrt(R * R - d * d) - 0.5 + (1 - k) * 6; }
  _dark(k) { const s = this.w.scene; if (this._k === k) return; this._k = k; s.environmentIntensity = 1 - 0.62 * k; }
  update(dt, cam, mode) {
    this.mode = mode; if (!this.on) return; this._draw(cam); this._mark(); this._drive(mode?.H); if (!this.open) return; const r = this.run, x = r ? r.sim.x : cam.position.x; this.placer.x = cam.position.x; this.placer.eye = cam.position; this.placer.low = this.w.placer.low; this.placer.update(mode?.id === 'chase' ? this._long || (this._long = (z, o) => { this.w.xr(z, o); o[0] = Math.min(o[0], this.placer.x - 34); return o; }) : this.w.xr);      // (the dayı behind the camera is seen in the mirror)
    // lamps pass over rider and bike
    const k = this._under(x), lamp = 0.5 + 0.5 * Math.cos((x - RING / 2) / RING * Math.PI * 2); this._dark(Math.round(k * (1 - 0.35 * lamp * lamp) * 60) / 60);
    for (const [a, b, e] of this.ends) { const d = e - x, on = d > -2 && d < 75, q = smooth01((d - 2) / 17); a.visible = b.visible = on && q > 0.004; a.material.uniforms.a.value = q; b.material.uniforms.a.value = q * clamp(1.4 - d / 60, 0.3, 1); }
  }
  look(kind) { return LOOK[kind] || LOOK.crates; }
  dispose() { this.show(null); this.placer.dispose(); this.group.removeFromParent(); this.group.traverse((o) => { o.geometry?.dispose(); for (const m of [].concat(o.material || [])) if (!this.w.kits.mats || ![...this.w.kits.mats.values()].includes(m)) m.dispose(); }); this.hid = []; }
}

const _m2 = new THREE.Matrix4(), _m3 = new THREE.Matrix4(), _m4 = new THREE.Matrix4(), _m5 = new THREE.Matrix4(), _e = new THREE.Euler(0, 0, 0, 'YZX'), _m = new THREE.Matrix4(), _q = new THREE.Quaternion(), _q2 = new THREE.Quaternion(), _p = new THREE.Vector3(), _s = new THREE.Vector3(), _z = new THREE.Vector3(0, 0, 1), _y = new THREE.Vector3(0, 1, 0);
// Copies of one model that are placed anew in every picture
class Batch {
  constructor(group, model, max) {
    this.model = model; this.max = max; this.n = 0; const at = this.at = ['iA', 'iB', 'iC', 'iT'].map(() => { const a = new THREE.InstancedBufferAttribute(new Float32Array(max * 4), 4); a.setUsage(THREE.DynamicDrawUsage); return a; }); for (let i = 0; i < max; i++) at[3].array.set([1, 1, 1, 0.3], i * 4);
    this.meshes = model.parts.map((p) => { const g = new THREE.InstancedBufferGeometry(); g.setIndex(p.geometry.index); for (const k in p.geometry.attributes) g.setAttribute(k, p.geometry.attributes[k]); ['iA', 'iB', 'iC', 'iT'].forEach((k, i) => g.setAttribute(k, at[i])); g.instanceCount = 0; const m = new THREE.Mesh(g, p.material); m.frustumCulled = false; m.matrixAutoUpdate = false; m.visible = false; m.name = model.name; m.renderOrder = 1; group.add(m); return m; });
  }
  // roll: turned about the axle, yaw: about the vertical; slope: sheared to follow the street
  put(x, y, z, roll, yaw, slope) { if (this.n >= this.max) return; const o = this.n++ * 4, [A, B, C] = this.at; _q.setFromAxisAngle(_y, yaw); if (roll) _q.multiply(_q2.setFromAxisAngle(_z, roll)); const e = _m.makeRotationFromQuaternion(_q).elements; A.array.set([e[0], e[4], e[8], x], o); B.array.set([e[1] + slope * e[0], e[5] + slope * e[4], e[9] + slope * e[8], y], o); C.array.set([e[2], e[6], e[10], z], o); }
  at4(m) { if (this.n >= this.max) return; const o = this.n++ * 4, e = m.elements, [A, B, C] = this.at; A.array.set([e[0], e[4], e[8], e[12]], o); B.array.set([e[1], e[5], e[9], e[13]], o); C.array.set([e[2], e[6], e[10], e[14]], o); }
  done() { const n = this.n; if (n) for (let i = 0; i < 3; i++) { this.at[i].clearUpdateRanges(); this.at[i].addUpdateRange(0, n * 4); this.at[i].needsUpdate = true; } for (const m of this.meshes) { m.geometry.instanceCount = n; m.visible = n > 0; } }
}

// Is there such a file? (the kits are made one after the other; without one a plain shape stands in)
const known = new Map(); async function exists(url) { if (!known.has(url)) known.set(url, fetch(url, { method: 'HEAD' }).then((r) => r.ok).catch(() => false)); return known.get(url); }
// ---- plain shapes, only seen while a kit is missing --------------------------------------------------------------------------
const mats = new Map(), paint = (hex) => { if (!mats.has(hex)) { const n = parseInt(hex.slice(1), 16), t = new THREE.DataTexture(new Uint8Array([n >> 16, n >> 8 & 255, n & 255, 255]), 1, 1); t.needsUpdate = true; mats.set(hex, bakedMaterial(t)); } return mats.get(hex); };
function part(g, hex) { g = g.index ? g : g; const n = g.attributes.position.count; g.deleteAttribute('normal'); if (!g.attributes.uv) g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(n * 2), 2)); return { geometry: g, material: paint(hex) }; }
function simple(name) {
  const box = (l, h, d, hex, x = 0, y = 0, z = 0) => part(new THREE.BoxGeometry(l, h, d).translate(x, y + h / 2, z), hex), P = []; const K = HAZARDS[name];
  if (name === 'vault' || name === 'mouth') {
    const len = name === 'vault' ? RING : DEEP, R = (Z1 - Z0) / 2, H = HIGH - R, V = [], I = [], ring = (x) => { const o = [[x, -0.3, Z0], [x, H, Z0]]; for (let i = 1; i < 12; i++) { const a = Math.PI * i / 12; o.push([x, H + R * Math.sin(a), MID - R * Math.cos(a)]); } o.push([x, H, Z1], [x, -0.3, Z1]); return o; };
    const a = ring(0), b = ring(len), n = a.length; V.push(...a.flat(), ...b.flat()); for (let i = 0; i < n - 1; i++) I.push(i, i + 1, n + i, i + 1, n + i + 1, n + i); const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(V), 3)); g.setIndex(I); P.push(part(g, name === 'vault' ? '#4c463e' : '#857a6a')); P.push(box(len, 0.02, Z1 - Z0, '#5a554c', len / 2, 0, MID)); P.push(box(0.5, 0.12, 0.3, '#ffe9b0', len / 2, HIGH - 0.2, MID));
    if (name === 'mouth') { P.push(box(0.8, 9.6, -4.6 + 10, '#a89878', 0.4, -0.5, (-10 - 4.6) / 2), box(0.8, 9.6, 8 - 2.4, '#a89878', 0.4, -0.5, 5.2), box(0.8, 3.0, 7.2, '#a89878', 0.4, HIGH - 0.1, MID)); }
  } else if (name === 'moped') P.push(box(0.70, 0.16, 0.22, '#2f6f8f', -0.24, 0.62), box(0.62, 0.10, 0.24, '#1d1c1a', -0.24, 0.72), box(0.10, 0.40, 0.10, '#2f6f8f', 0.36, 0.45), box(0.52, 0.10, 0.30, '#2f6f8f', 0.12, 0.22), box(0.34, 0.26, 0.24, '#55524c', -0.05, 0.26), box(0.34, 0.26, 0.40, '#b98a55', -0.66, 0.80)); else if (name === 'moped_fork') P.push(box(0.05, 0.62, 0.16, '#8d8a82', 0.09, -0.55), box(0.04, 0.04, 0.62, '#3b3a38', -0.15, 0.15), box(0.14, 0.16, 0.18, '#e8e6df', 0.10, 0.02)); else if (name === 'moped_wheel') P.push(part(new THREE.TorusGeometry(0.245, 0.035, 8, 24), '#1d1c1a'), part(new THREE.CylinderGeometry(0.21, 0.21, 0.02, 20).rotateX(Math.PI / 2), '#8d8a82'));
  else if (name === 'flag') P.push(box(0.05, 2.6, 0.05, '#e8e6df'), box(0.7, 0.45, 0.03, '#ff4b1f', 0.36, 2.1, 0)); else if (K?.roll) P.push(part(new THREE.IcosahedronGeometry(K.r, 2).toNonIndexed(), name === 'melon' ? '#3f7a3a' : '#3a6a8c')); else P.push(box(K.len, K.h, K.half * 2, LOOK[name].colors[0]), box(K.len + 0.04, K.h * 0.2, K.half * 2 + 0.04, LOOK[name].colors[1], 0, K.h * 0.55));
  const b = new THREE.Box3(); for (const p of P) { p.geometry.index || p.geometry.setIndex([...Array(p.geometry.attributes.position.count).keys()]); p.geometry.computeBoundingBox(); b.union(p.geometry.boundingBox); } return { name, kind: 'thing', parts: P, box: b, w: b.max.x - b.min.x, h: b.max.y, d: b.max.z - b.min.z, x0: b.min.x };
}
void WHITE;
