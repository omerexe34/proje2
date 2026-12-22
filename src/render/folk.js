// Folk who run after the rider: Dayı who was drinking his tea, Teyze with her slipper, the shepherd dog. The game only says who is where and what he does,
// this module gives them life. Files: assets/models/folk_*.glb (tools/bake/folk.py): bones without rest rotation, so every turn below is a turn in the game's axes.
//
//   const folk = await Folk.create(world, ['dayi', 'teyze', 'kopek'])        // or { dayi: 1, teyze: 2 }: how many of a kind can be seen at once
//   folk.update(dt, run, camera)                                             // once per picture, before world.update()
//   folk.dispose()                                                           // before the world goes
//
// run.hunter { kind, x, y, z, v, mode, t }, run.folk [{ id, kind, x, y, z, yaw, mode, t }], run.shots [{ id, kind: 'terlik', x, y, z, a }]. A figure is one skinned
// mesh, one picture call and one in the shadow map; the slippers in the air are one more. Poses are lists of numbers (P below), so they can be mixed.
import * as THREE from 'three';
import { loadGLB } from '../core/assets.js';
import { patch, U } from './globals.js';
import { heroShade } from './hero.js';
import { lists, show } from './lists.js';

const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z), Q = () => new THREE.Quaternion(), clamp = (x, a, b) => (x < a ? a : x > b ? b : x), lerp = (a, b, t) => a + (b - a) * t, PI = Math.PI, TAU = PI * 2, RAD = PI / 180;
const S01 = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }, hill = (a, b, c, d, x) => S01(a, b, x) * (1 - S01(c, d, x)), frac = (x) => x - Math.floor(x), damp = (a, b, k, dt) => lerp(a, b, 1 - Math.exp(-k * dt));
const back = (a, b, x, o = 1.9) => { const t = clamp((x - a) / (b - a), 0, 1) - 1; return 1 + (o + 1) * t * t * t + o * t * t; };                                  // arrives with a little too much swing
const _v = V(), _a = V(), _b = V(), _c = V(), _d = V(), _e = V(), _q = Q(), _r = Q(), _m = new THREE.Matrix4();
export const RELEASE = 0.62;                                                      // seconds after the start of 'throw' at which the slipper leaves the hand
const FILE = { dayi: 'folk_dayi', teyze: 'folk_teyze', kopek: 'folk_kopek' }, FAR = V(9, 9, 9);

// yaw about Y, pitch: forwards is positive, roll about X
function turn(q, pitch, yaw, roll) { return q.setFromAxisAngle(_v.set(0, 1, 0), yaw).multiply(_r.setFromAxisAngle(_v.set(0, 0, 1), -pitch)).multiply(_r.setFromAxisAngle(_v.set(1, 0, 0), roll)); }
// A limb as a frame: along the bone, axis of the joint
function frame(q, u, n) { _c.crossVectors(u, n); return q.setFromRotationMatrix(_m.makeBasis(u, n, _c)); }

// ---------------------------------------------------------------------------------------------------- material
function dress(mesh, u) {
  const m = mesh.material = mesh.material.clone(); m.name = 'M_Body'; m.normalScale?.set(1.15, 1.15); m.side = m.shadowSide = THREE.DoubleSide; mesh.castShadow = mesh.receiveShadow = true; mesh.frustumCulled = false; heroShade(mesh); m.name = 'M_Folk';
  patch(m, (s) => { Object.assign(s.uniforms, u);
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute float _rough; varying float vRo; uniform vec3 uOff;').replace('#include <shadowmap_vertex>', '#include <shadowmap_vertex>\nvRo = _rough;\n#if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 0\n  vDirectionalShadowCoord[ 0 ].xyz += uOff;\n#endif');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nvarying float vRo; uniform float uSunK;').replace('#include <roughnessmap_fragment>', 'float roughnessFactor = vRo; if ( ! gl_FrontFacing ) diffuseColor.rgb *= 0.38;').replace('#include <lights_fragment_begin>', THREE.ShaderChunk.lights_fragment_begin.replace(/getDirectionalLightInfo\([^;]*;/g, '$& directLight.color *= uSunK;')); }, 'folk');
  // the shadow of the folk lies in the right half of the shadow map: the same light, moved aside
  const d = mesh.customDepthMaterial = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking }); patch(d, (s) => { Object.assign(s.uniforms, u); s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nuniform vec3 uOff;').replace('#include <project_vertex>', '#include <project_vertex>\ngl_Position.xyz += uOff * 2.0;'); }, 'folkD');
  return m;
}

// ---------------------------------------------------------------------------------------------------- bones
class Figure {
  constructor(kind, src) {
    this.kind = kind; this.root = src.clone(); this.root.name = 'Folk_' + kind; this.uni = { uOff: { value: FAR.clone() }, uSunK: { value: 1 } }; this.at = {}; this.bone = {}; this.G = {}; this.P = {}; this.names = []; this.par = {};
    const scan = (o, p) => { for (const c of o.children) if (c.isBone || (c.type === 'Object3D' && c.name !== 'Folk')) { this.names.push(c.name); this.par[c.name] = p; this.bone[c.name] = c; this.at[c.name] = c.position.clone().add(p ? this.at[p] : FAR.clone().set(0, 0, 0)); this.G[c.name] = Q(); this.P[c.name] = V(); scan(c, c.name); } };
    scan(this.root, null); this.off = {}; for (const n of this.names) this.off[n] = this.bone[n].position.clone(); this.root.traverse((o) => { if (o.isSkinnedMesh) this.mesh = o; }); dress(this.mesh, this.uni); this.x = src.userData; this.root.visible = false; this.id = null; this.mode = null; this.springs = {}; this.time = Math.random() * 9; this.py = 0; this.feet = [V(0, -99), V(0, -99)]; this.dark = [0, 0]; this.focus = V();
    this.root.matrixAutoUpdate = true; this.init();
  }
  // Damped spring: follows `to`, is pushed by `push`
  spring(n, to, push, hz, damping, dt) { const s = this.springs[n] || (this.springs[n] = [to, 0]), w = TAU * hz; let k = Math.min(6, Math.ceil(dt * 120)); const h = Math.min(dt, 0.05) / k; while (k-- > 0) { s[1] += (-(s[0] - to) * w * w - 2 * damping * w * s[1] + push) * h; s[0] += s[1] * h; } return s[0]; }
  // place of a bone in the figure's space from its parent; turns are set beforehand
  place(n) { const p = this.par[n]; return p ? this.P[n].copy(this.off[n]).applyQuaternion(this.G[p]).add(this.P[p]) : this.P[n]; }
  write() { for (const n of this.names) { const b = this.bone[n], p = this.par[n]; if (p) { b.quaternion.copy(_q.copy(this.G[p]).invert()).multiply(this.G[n]); if (this.free && this.free[n]) b.position.copy(this.P[n]).sub(this.P[p]).applyQuaternion(_q); } else { b.quaternion.copy(this.G[n]); b.position.copy(this.P[n]); } } }
  dispose() { this.root.removeFromParent(); this.mesh.material.dispose(); this.mesh.customDepthMaterial.dispose(); this.mesh.skeleton?.dispose?.(); }
}

// ---------------------------------------------------------------------------------------------------- people
// The pose: places in metres in the figure's space (+X forwards, +Y up, +Z right), angles in radians. Side L comes first, R at +12 / +16.
const HX = 0, HP = 3, SP = 6, HD = 9, FT = 12, HA = 24, JAW = 56, BROW = 57, SQ = 58, SH = 59, BELLY = 61, N = 64;      // FT: x y z pitch yaw toe · HA: x y z space, pole x y z, turn, finger dir x y z, back dir x y z, fist, –
const L = 0, R = 1;
class Person extends Figure {
  init() {
    const A = this.at; this.p = new Float32Array(N); this.old = new Float32Array(N); this.mix = 1; this.h0 = A.hips.y; this.ank = A.footL.y; this.limb = {};
    for (const s of 'LR') for (const [a, b, c, m] of [['thigh', 'shin', 'foot', 0], ['upperArm', 'foreArm', 'hand', 1]]) {
      const p0 = A[a + s], p1 = A[b + s], p2 = A[c + s], d = p2.clone().sub(p0).normalize(), k = p1.clone().sub(p0); k.addScaledVector(d, -k.dot(d)).normalize(); const n = k.clone().cross(d).normalize(), u1 = p1.clone().sub(p0), u2 = p2.clone().sub(p1), o = { a: a + s, b: b + s, c: c + s, l1: u1.length(), l2: u2.length() };
      o.i1 = frame(Q(), u1.normalize(), n).invert(); o.i2 = frame(Q(), u2.normalize(), n).invert(); this.limb[(m ? 'A' : 'F') + s] = o;
    }
    const g = this.x.grip; this.grip = {}; for (const s of 'LR') this.grip[s] = [V(...g[s][0]), V(...g[s][2])]; this.gripI = {}; for (const s of 'LR') this.gripI[s] = frame(Q(), this.grip[s][0], this.grip[s][1]).invert();
    this.ball = A.toeL.x - A.footL.x; this.step = 0; this.free = {}; for (const n of ['hips', 'slipL', 'slipR', 'stool', 'glass', 'belly', 'chest', 'clavL', 'clavR']) if (this.bone[n]) this.free[n] = 1;
    this.has = [1, 1]; this.held = -1; this.root.scale.setScalar(this.size = 1.06); this.ground = [0, 0]; this.wrist = [Q(), Q()]; this.hold = V(); this.stoolAt = new THREE.Matrix4(); this.prop = V(); this.propV = V();
  }
  // Two bones from a to a wanted place, the joint towards `pole`
  reach(o, to, pole) {
    const a = this.P[o.a], d = _a.copy(to).sub(a); let D = d.length(); const m = (o.l1 + o.l2) * 0.9985; if (D > m) { d.multiplyScalar(m / D); D = m; } D = Math.max(D, Math.abs(o.l1 - o.l2) + 0.03); d.normalize(); const k = _b.copy(pole).addScaledVector(d, -pole.dot(d)).normalize(), x = (o.l1 * o.l1 - o.l2 * o.l2 + D * D) / (2 * D), h = Math.sqrt(Math.max(0, o.l1 * o.l1 - x * x));
    const n = _d.crossVectors(k, d); this.P[o.b].copy(a).addScaledVector(d, x).addScaledVector(k, h); this.P[o.c].copy(a).addScaledVector(d, D); frame(this.G[o.a], _e.copy(this.P[o.b]).sub(a).normalize(), n).multiply(o.i1); frame(this.G[o.b], _e.copy(this.P[o.c]).sub(this.P[o.b]).normalize(), n).multiply(o.i2);
  }
  foot(p, s, x, y, z, pitch = 0, yaw = 0, toe = 0) { const i = FT + s * 6; p[i] = x; p[i + 1] = y; p[i + 2] = (s ? 1 : -1) * z; p[i + 3] = pitch; p[i + 4] = (s ? -1 : 1) * yaw; p[i + 5] = toe; }
  // space 0: from the shoulder, turning with the chest; 1: from the point between the feet
  hand(p, s, x, y, z, space, px, py, pz, fist = 0.3) { const i = HA + s * 16, m = s ? 1 : -1; p[i] = x; p[i + 1] = y; p[i + 2] = m * z; p[i + 3] = space; p[i + 4] = px; p[i + 5] = py; p[i + 6] = m * pz; p[i + 7] = 0; p[i + 14] = fist; }
  palm(p, s, fx, fy, fz, bx, by, bz, k = 1) { const i = HA + s * 16, m = s ? 1 : -1; p[i + 7] = k; p[i + 8] = fx; p[i + 9] = fy; p[i + 10] = m * fz; p[i + 11] = bx; p[i + 12] = by; p[i + 13] = m * bz; }
  set(p, i, a, b, c) { p[i] = a; p[i + 1] = b; p[i + 2] = c; }

  // Standing, relaxed: what every other pose starts from
  rest(p, w = 0.13) { p.fill(0); this.lying = false; const b = Math.sin(this.time * 1.7) * 0.5 + 0.5; this.set(p, HX, 0, this.h0 - 0.012 - 0.006 * b, 0); this.foot(p, L, -0.02, this.ank, w, 0, 0.16); this.foot(p, R, -0.02, this.ank, w, 0, 0.16); for (const s of [L, R]) this.hand(p, s, 0.06, -0.43, 0.13, 0, -1, 0, 0.35); p[SQ] = 0.006 * b; p[SP] = 0.01 * b; }

  // Running: dist = way so far, v = speed. Feet stand still on the ground while they carry him.
  run(p, v, ph, k = 1) {
    const reach = Math.min(0.40 + 0.055 * v, 0.72) * k, per = 1 / this.cadence(v), duty = clamp(reach / Math.max(0.4, v * per), 0.24, 0.62), rest = this.h0 - 0.055 - 0.02 * S01(3, 9, v), fast = S01(2, 8, v), lean = 0.10 + 0.16 * fast, c = Math.cos(TAU * ph), s1 = Math.sin(TAU * ph);
    p.fill(0); this.lying = false; const bob = 0.030 + 0.016 * fast; this.set(p, HX, 0.02, rest - bob * Math.cos(2 * TAU * (ph - duty / 2)) + 0.02 * fast, 0.018 * Math.cos(TAU * (ph - duty / 2)) * -1); this.set(p, HP, lean * 0.55, 0.24 * c, 0.075 * Math.cos(TAU * (ph - duty / 2))); this.set(p, SP, lean * 0.75, -0.46 * c, -0.10 * Math.cos(TAU * (ph - duty / 2)));
    for (const s of [L, R]) { const q = frac(ph + s * 0.5); this._step(p, s, q, duty, reach, fast); const a = Math.cos(TAU * (q - 0.02)), f = 0.5 - 0.5 * a, x = lerp(-0.20, 0.31, f), y = lerp(-0.27, -0.06, f * f) - 0.09 * Math.sin(PI * f), z = lerp(0.20, 0.02, f); this.hand(p, s, x, y, z, 0, lerp(-0.7, -0.45, f), lerp(0.15, -0.9, f), lerp(0.75, 0.55, f), 0.92); }
    this.set(p, HD, 0.02 - 0.04 * Math.cos(2 * TAU * (ph - duty / 2)), -0.05 * c, 0.05 * s1); p[SQ] = 0.016 * Math.cos(2 * TAU * (ph - duty / 2 - 0.25)); p[JAW] = 0.35 + 0.35 * Math.sin(2 * TAU * ph); p[BROW] = 1; p[SH] = p[SH + 1] = 0.02 * Math.cos(2 * TAU * (ph - duty / 2));
  }
  cadence(v) { return 1.55 + 0.27 * v - 0.004 * v * v; }
  _step(p, s, q, duty, d, fast) {
    const i = FT + s * 6, w = 0.085, off = -0.03; let x, y, a, toe = 0;
    if (q < duty) { const u = q / duty; x = d * (0.5 - u); a = -0.24 * (1 - S01(0, 0.22, u)) + 0.95 * S01(0.55, 1, u); y = 0; toe = -0.55 * S01(0.55, 1, u); }
    else { const u = (q - duty) / (1 - duty), m = d * (1 - duty) / duty * 0.5, u2 = u * u, u3 = u2 * u; x = -d / 2 * (2 * u3 - 3 * u2 + 1) + d / 2 * (3 * u2 - 2 * u3) - m * (u3 - 2 * u2 + u) - m * (u3 - u2); a = lerp(0.95, -0.24, S01(0.45, 1, u)) + 0.75 * hill(0, 0.3, 0.3, 0.8, u); y = (0.20 + 0.15 * fast) * Math.sin(PI * Math.pow(u, 0.72)); toe = -0.55 * (1 - S01(0, 0.3, u)); }
    p[i] = x + off - this.ball * (1 - Math.cos(a)) * (a > 0 ? -1 : 0); p[i + 1] = this.ank + y + (a > 0 ? this.ball * Math.sin(a) * 0.92 : -0.3 * this.ball * Math.sin(a)); p[i + 2] = (s ? 1 : -1) * w; p[i + 3] = a; p[i + 4] = (s ? -1 : 1) * 0.12; p[i + 5] = toe; this.ground[s] = q < duty ? 1 : 1 - Math.min(1, y * 4);
  }
  // A fist shaken at the rider with arm s; k: how far it is up
  shake(p, s, t, k, reach = 1) { const w = Math.sin(t * 15), i = HA + s * 16, x = 0.24 * reach + 0.05 * w, y = 0.27 + 0.045 * w, z = 0.07; const b = [x, y, (s ? 1 : -1) * z, 0, -0.1, -0.7, (s ? 1 : -1) * 0.8]; for (let j = 0; j < 7; j++) p[i + j] = lerp(p[i + j], b[j], k); p[i + 14] = lerp(p[i + 14], 1, k); p[SH + s] = lerp(p[SH + s], 0.045, k); }

  update(dt, o, world, lead) {
    const t = o.t, mode = o.mode, p = this.p; this.time += dt; if (mode !== this.mode || (this.lt !== undefined && t < this.lt - 0.2)) { this.enter(mode, o); this.mode = mode; } this.lt = t;
    const v = o.v || 0; this.step = frac(this.step + dt * this.cadence(clamp(v, 1.2, 13)));
    this[MODES.has(mode) && this[mode] ? mode : 'idle'](p, t, v, dt, o);
    if (this.mix < 1) { this.mix = Math.min(1, this.mix + dt / this.fade); const k = S01(0, 1, this.mix), q = this.old; for (let i = 0; i < N; i++) p[i] = lerp(q[i], p[i], k); }
    this.solve(p, dt, o, world); this.last = this.last || new Float32Array(N); this.last.set(p);
  }
  enter(mode, o) {
    if (this.last && this.mode) { this.old.set(this.last); this.mix = 0; this.fade = FADE[mode] ?? 0.16; } else this.mix = 1;
    if (mode === 'sit' || mode === 'start' || mode === 'idle' || (!this.mode && mode !== 'throw')) { this.has[0] = this.has[1] = 1; }
    if (mode === 'throw') { this.held = this.has[1] ? 1 : this.has[0] ? 0 : 1; if (!this.has[this.held]) this.has[0] = this.has[1] = 1; } else if (this.mode === 'throw') { this.has[this.held] = 0; this.held = -1; }
    if (mode === 'sit' || (mode === 'start' && this.mode !== 'sit')) { this.stool = 1; this.anchor(o); } this.prop.set(NaN, 0, 0);
  }
  // Which way: hunters turn into their way, on the stool towards the street; standing people look at the rider who comes
  facing(o, dt) { if (o.yaw !== undefined && this.id !== 'hunter') return o.yaw + (this.front || 0); const v = o.v || 0, vz = this.pz === undefined || dt <= 0 ? 0 : clamp((o.z - this.pz) / dt, -4, 4); this.pz = o.z; const to = o.mode === 'sit' ? (o.z > 0 ? 0.9 : -0.9) : v > 1 ? -Math.atan2(vz, v) * 0.8 : 0; return (this.fy = this.seen ? damp(this.fy ?? to, to, 9, dt) : to); }
  anchor(o) { this.sx = o.x; this.sy = o.y; this.sz = o.z; this.syaw = o.mode === 'sit' || this.id === 'hunter' ? (o.z > 0 ? 0.9 : -0.9) : (o.yaw || 0) + (this.front || 0); }

  // From the list of numbers to bones
  solve(p, dt, o, world) {
    const { G, P } = this, T = world.track, sc = this.size, yaw = this.yaw = this.facing(o, dt), cy = Math.cos(yaw), sy = Math.sin(yaw);
    // the way down stairs: the body glides, the feet find the steps
    const fresh = !this.seen; this.seen = true; if (fresh || Math.abs(o.y - this.py) > 0.8) this.py = o.y; this.py = damp(this.py, o.y, 16, dt); const drop = (this.py - o.y) / sc; const air = this.air || 0; const F = [0, 0];
    // lying or sitting on a slope or on stairs: the whole figure turns with the ground
    const lk = this.lk = this.lying ? damp(this.lk || 0, 1, 14, dt) : fresh ? 0 : damp(this.lk || 0, 0, 14, dt); let gy = 0; if (lk > 0.01 && T) { const g1 = clamp(T.topBelow(o.x + 0.7 * cy, o.y + 0.5) - o.y, -0.7, 0.7), g0 = clamp(T.topBelow(o.x - 0.7 * cy, o.y + 0.9) - o.y, -0.7, 0.7); this.tilt = damp(this.tilt || 0, Math.atan2(g1 - g0, 1.4), 12, dt); gy = (g0 + g1) * 0.5 * lk; }
    for (let s = 0; s < 2; s++) { const i = FT + s * 6, x = p[i], z = p[i + 2], wx = o.x + (x * cy + z * sy) * sc; const g = this.flat || !T ? 0 : clamp(T.topBelow(wx, o.y + 0.5) - o.y, -0.42, 0.42) / sc; this.fg = this.fg || [0, 0]; this.fg[s] = fresh ? g : damp(this.fg[s], g, this.ground[s] > 0.9 ? 60 : 14, dt); F[s] = this.fg[s] * (1 - lk); }
    const low = Math.min(F[0], F[1], 0) * 0.55; G.hips; turn(G.hips, p[HP], p[HP + 1], p[HP + 2]); P.hips.set(p[HX], p[HX + 1] + drop + (this.lying ? 0 : low), p[HX + 2]);
    for (const [n, k] of SPINE) { turn(_q, p[SP] * k, p[SP + 1] * k, p[SP + 2] * k); G[n].copy(G.hips).multiply(_q); this.place(n); } P.chest.y += p[SQ]; turn(G.head, p[HD], p[HD + 1], p[HD + 2]); G.neck.copy(G.chest).slerp(G.head, 0.5); this.place('neck'); this.place('head');
    // belly, cap and cloths follow late
    const hy = P.hips.y, ay = this.hy === undefined || dt <= 0 ? 0 : clamp(((hy - this.hy) / dt - (this.hv || 0)) / dt, -60, 60); if (dt > 0) { this.hv = this.hy === undefined ? 0 : (hy - this.hy) / dt; this.hy = hy; } const v = o.v || 0;
    const by = clamp(this.spring('belly', 0, -ay * 0.55, 3.4, 0.16, dt), -0.045, 0.045), cap = clamp(this.spring('cap', 0, -ay * 0.5, 5, 0.25, dt), -0.02, 0.022) + (this.capUp || 0);
    G.belly.copy(G.spine1).multiply(turn(_q, -by * 2.6 + p[BELLY], 0, p[HP + 1] * -0.25)); this.place('belly'); P.belly.y += by; P.belly.x += Math.abs(by) * 0.2; G.cap.copy(G.head).multiply(turn(_q, -cap * 4, 0, 0)); this.place('cap'); if (this.free.cap === undefined) this.free.cap = 1; P.cap.addScaledVector(_v.set(0, 1, 0).applyQuaternion(G.head), Math.max(0, cap)); G.jaw.copy(G.head).multiply(turn(_q, 0.20 * p[JAW] - 0.10, 0, 0)); this.place('jaw');
    for (let s = 0; s < 2; s++) { const n = 'brow' + 'LR'[s]; G[n].copy(G.head).multiply(turn(_q, 0, 0, (s ? -1 : 1) * 0.16 * p[BROW])); this.place(n); P[n].y -= 0.006 * p[BROW]; this.free[n] = 1; }
    if (this.bone.cloth) { const wind = -clamp(v * 0.055, 0, 0.5), f = v > 1 ? Math.sin(this.time * 17) * 0.10 : 0, a = this.spring('cloth', wind + f, -ay * 0.10, 2.2, 0.22, dt), b = this.spring('cloth2', a * 1.25 + f * 1.6, 0, 3.0, 0.2, dt), sw = p[HP + 1] * 0.6; turn(G.cloth, -a * -1, sw, 0); this.place('cloth'); turn(G.cloth2, b, sw * 1.4, 0); this.place('cloth2'); }
    // arms
    for (let s = 0; s < 2; s++) {
      const c = 'LR'[s], i = HA + s * 16, m = s ? 1 : -1, A = this.limb['A' + c], w = p[i + 3]; const up = clamp(p[i + 1] + 0.1, 0, 0.4) * (1 - w); G['clav' + c].copy(G.chest).multiply(turn(_q, 0, -m * 0.2 * clamp(p[i], -0.3, 0.4) * (1 - w) * -1, -m * (up * 1.1 + p[SH + s] * 4))); this.place('clav' + c); this.place(A.a); G[A.a].copy(G.chest);
      const to = _c.set(p[i], p[i + 1], p[i + 2]).applyQuaternion(G.chest).add(P[A.a]); to.lerp(_d.set(p[i], p[i + 1], p[i + 2]), w); const pole = _e.set(p[i + 4], p[i + 5], p[i + 6]).applyQuaternion(G.chest); this.reach(A, this.hold.copy(to), this.propV.copy(pole));
      const h = G['hand' + c], k = p[i + 7]; h.copy(G[A.b]); if (k > 0.01) { _a.set(p[i + 8], p[i + 9], p[i + 10]).normalize(); _b.set(p[i + 11], p[i + 12], p[i + 13]); _b.addScaledVector(_a, -_a.dot(_b)).normalize(); frame(this.wrist[s], _a, _b).multiply(this.gripI[c]); h.slerp(this.wrist[s], k); }
      const f = p[i + 14], ax = _a.copy(this.grip[c][0]).cross(this.grip[c][1]).normalize().applyQuaternion(h); _q.setFromAxisAngle(ax, -(f * 1.45 - 0.18)); G['fin' + c].copy(_q).multiply(h); this.place('fin' + c); _q.setFromAxisAngle(ax, -(f * 2.9 - 0.25)); G['tip' + c].copy(_q).multiply(h); this.place('tip' + c); _b.copy(this.grip[c][0]).applyQuaternion(h); _q.setFromAxisAngle(_b, -m * 0.75 * f); G['thumb' + c].copy(_q).multiply(h); this.place('thumb' + c);
    }
    // legs
    for (let s = 0; s < 2; s++) {
      const c = 'LR'[s], i = FT + s * 6, F_ = this.limb['F' + c]; this.place(F_.a); turn(G['foot' + c], p[i + 3], p[i + 4], 0); _c.set(1, p[62] || 0, 0).applyQuaternion(turn(_q, 0, p[i + 4] + p[HP + 1] * 0.5 + (s ? -1 : 1) * (p[63] || 0), 0)); this.reach(F_, this.hold.set(p[i], p[i + 1] + F[s] + 0, p[i + 2]), this.propV.copy(_c)); G['toe' + c].copy(G['foot' + c]).multiply(turn(_q, p[i + 5], 0, 0)); this.place('toe' + c); G['flap' + c].copy(G['shin' + c]).multiply(turn(_q, this.spring('flap' + c, 0, 0, 3, 0.2, dt), 0, 0)); this.place('flap' + c);
      const sl = 'slip' + c, fl = p[i + 3] > 0.2 && this.ground[s] < 0.95 ? 1 : 0, a = this.spring(sl, fl * 0.34, 0, 6, 0.3, dt); G[sl].copy(G['foot' + c]).multiply(turn(_q, a, 0, 0)); this.place(sl); const k = this.has[s] || this.held === s ? 1 : 0.0001; this.bone[sl].scale.setScalar(k);
      // contact: darkness below each foot
      const wx = o.x + (P['foot' + c].x * cy + P['foot' + c].z * sy + 0.05) * sc, wz = o.z + (P['foot' + c].z * cy - P['foot' + c].x * sy) * sc, hgt = Math.max(0, (P['foot' + c].y - F[s] - this.ank) * sc); this.feet[s].set(wx, o.y + F[s] * sc, wz); this.dark[s] = 0.62 / (1 + 14 * hgt);
    }
    this.props(p, o, dt, yaw); this.root.position.set(o.x, o.y + gy, o.z); this.root.rotation.set(0, yaw, (this.tilt || 0) * lk); this.write(); this.focus.set(P.spine1.x, P.spine1.y * 0.9, P.spine1.z).multiplyScalar(sc).applyAxisAngle(_v.set(0, 1, 0), yaw).add(this.root.position); this.root.updateMatrixWorld(true);
  }
  // Slipper in the hand, stool and tea glass
  props(p, o, dt, yaw) {
    const { P, G } = this, t = o.t; if (this.held >= 0) {
      const s = this.held, n = 'slip' + 'LR'[s], pick = this.pick ?? 0.30; if (t >= pick) { const k = S01(pick, pick + 0.05, t), h = 'hand' + 'LR'[this.arm ?? 1], g = this.grip['LR'[this.arm ?? 1]]; _a.copy(g[0]).applyQuaternion(G[h]); _b.copy(g[1]).applyQuaternion(G[h]); _c.crossVectors(_a, _b).multiplyScalar((this.arm ?? 1) ? 1 : -1);      // held by the heel, the sole towards the target
        this.hold.copy(P[h]).addScaledVector(_a, 0.095).addScaledVector(_b, -0.035).addScaledVector(_c, 0.13); P[n].lerp(this.hold, k); frame(_q, _d.copy(_c), _e.copy(_a)); frame(_r, _v.set(1, 0, 0), _a.set(0, 1, 0)); _q.multiply(_r.invert()); G[n].slerp(_q, k); }
      if (t >= RELEASE) { this.bone[n].scale.setScalar(0.0001); this.has[s] = 0; }
    }
    if (!this.bone.stool) return; const st = this.stool, i = 1 / this.size; if (st && Math.abs(o.x - this.sx) > 14) this.stool = 0; const on = this.stool ? 1 : 0.0001; this.bone.stool.scale.setScalar(on); let tip = 0; if (this.mode !== 'sit') { this.fall = Math.min(1, (this.fall || 0) + dt / 0.42); const f = this.fall; tip = f < 1 ? 1.571 * f * f : 1.571; } else this.fall = 0;
    _d.set(this.sx - o.x, this.sy - o.y, this.sz - o.z).applyAxisAngle(_v.set(0, 1, 0), -yaw).multiplyScalar(i); const e = 0.165; turn(G.stool, -tip, this.syaw - yaw, 0); P.stool.copy(_d); P.stool.x += -e + e * Math.cos(tip) - 0.10 * S01(0, 1, tip); P.stool.y += e * Math.sin(tip);
    const b = this.bone.glass; if (this.mode === 'sit') { b.scale.setScalar(1); const h = 'handR', g = this.grip.R; this.sip = S01(0.55, 0.8, p[HA + 16 + 15]); _a.copy(g[0]).applyQuaternion(G[h]); _b.copy(g[1]).applyQuaternion(G[h]); P.glass.copy(P[h]).addScaledVector(_a, 0.075).addScaledVector(_b, -0.055); P.glass.y += 0.012; turn(G.glass, -0.75 * this.sip, 0, 0); this.prop.set(NaN, 0, 0); this.gx = o.x; this.gy = 0; }
    else if (this.stool && !this.gone) { if (Number.isNaN(this.prop.x)) { this.prop.copy(P.glass); this.wx = o.x; this.vel = this.vel || V(); this.vel.set(1.0, 3.4, 1.3); this.spinG = 0; } this.vel.y -= 9.8 * dt; this.prop.addScaledVector(this.vel, dt); if (this.prop.y < 0.05) { this.prop.y = 0.05; if (this.vel.y < -1) this.vel.set(this.vel.x * 0.3, -this.vel.y * 0.28, this.vel.z * 0.3); else this.vel.set(0, 0, 0); } else this.spinG += dt * 9; P.glass.copy(this.prop); P.glass.x += (this.wx - o.x) * i; turn(G.glass, -Math.min(this.spinG, 1.5), 0.4, 0); b.scale.setScalar(1); } else b.scale.setScalar(0.0001);
  }
}
const MODES = new Set(['sit', 'start', 'run', 'throw', 'trip', 'stop', 'catch', 'idle', 'fist']);
const SPINE = [['spine1', 0.34], ['spine2', 0.68], ['chest', 1]], FADE = { start: 0.12, run: 0.16, throw: 0.10, trip: 0.10, stop: 0.22, catch: 0.14, fist: 0.18, idle: 0.25, sit: 0.2 };

// ---------------------------------------------------------------------------------------------------- Dayı
class Dayi extends Person {
  // On his stool, a glass of tea in the hand: sips, looks after the people, taps with a foot
  sit(p, t) {
    const T = this.time, b = Math.sin(T * 1.6), c = frac(T / 7.5), sip = hill(0.50, 0.60, 0.70, 0.80, c), look = Math.sin(T * 0.55) * 0.35 + 0.18 * Math.sin(T * 1.3), tap = Math.max(0, Math.sin(T * 7)) * hill(0.02, 0.06, 0.34, 0.40, c);
    p.fill(0); this.stool = 1; this.gone = 0; this.set(p, HX, 0.0, 0.49 + 0.002 * b, 0); this.set(p, HP, -0.10, 0, 0); this.set(p, SP, 0.14 + 0.012 * b - 0.10 * sip, 0.06 * look, 0); this.set(p, HD, 0.02 - 0.22 * sip, look * (1 - sip), 0.04 * Math.sin(T * 0.7)); this.foot(p, L, 0.36, this.ank, 0.17, 0, 0.30); this.foot(p, R, 0.33, this.ank + 0.02 * tap, 0.18, -0.28 * tap, 0.30); p[63] = 0.30;
    this.hand(p, L, 0.27, 0.565, 0.20, 1, -0.8, 0.1, 0.9, 0.22); this.palm(p, L, 0.75, -0.62, 0.05, 0.62, 0.78, 0.1, 0.9);
    const y = lerp(0.74, 0.985, sip), x = lerp(0.36, 0.265, sip), z = lerp(0.12, 0.10, sip); this.hand(p, R, x, y, z, 1, -0.4, -0.5, 0.9, 0.72); this.palm(p, R, 0.55, 0.10 + 0.25 * sip, -0.82, 0.8, 0.0, 0.55, 1); p[HA + 16 + 15] = sip; p[SQ] = 0.004 * b; p[JAW] = 0.35; p[BROW] = -0.3 * sip;
  }
  // Sees the rider: jumps off the stool, both arms up, lands and shakes his fist
  start(p, t) {
    const c = hill(0, 0.10, 0.12, 0.22, t), up = Math.sin(PI * clamp((t - 0.16) / 0.34, 0, 1)), fly = hill(0.14, 0.22, 0.42, 0.52, t), land = hill(0.48, 0.55, 0.58, 0.74, t), an = S01(0.50, 0.70, t);
    this.rest(p, 0.15); this.gone = 0; p[HX + 1] = lerp(0.49, this.h0 - 0.03, S01(0.10, 0.24, t)) - 0.05 * c - 0.13 * land + 0.30 * up; p[HX] = 0.16 * S01(0.1, 0.4, t); p[HP] = 0.25 * c + 0.05 * fly + 0.16 * an; p[SP] = 0.35 * c - 0.18 * fly + 0.12 * an + 0.18 * land; p[HD] = -0.12 * fly + 0.02; p[SQ] = 0.03 * up - 0.03 * land; p[JAW] = 1; p[BROW] = 1.2;
    for (const s of [L, R]) { const x = lerp(0.34, 0.20 + (s ? -0.10 : 0.14), S01(0.12, 0.45, t)); this.foot(p, s, x, this.ank + 0.30 * up + (s ? 0.05 : 0.13) * fly, 0.16, 0.65 * fly * up, 0.25, 0); const i = HA + s * 16; this.hand(p, s, lerp(0.22, 0.10, fly), lerp(-0.25, 0.40, fly), lerp(0.10, 0.20, fly), 0, -0.5, -0.4, 0.9, 0.15); }
    p[63] = 0.35 * fly; this.ground[0] = this.ground[1] = up > 0.05 ? 0 : 1; if (an > 0) { const w = this.rate = t; this.shake(p, R, t, an); const q = this._hip || (this._hip = [0, 0, 0]); this.hand(p, L, lerp(0.10, 0.05, an), lerp(0.2, -0.30, an), 0.18, 0, -0.6, 0.0, 1, 0.7); }
  }
  // Now and then a fist goes up while he runs
  run(p, t, v) { super.run(p, v, this.step); const c = frac(t / 4.6), k = hill(0.40, 0.47, 0.68, 0.76, c); if (k > 0) { this.shake(p, R, t, k); p[SP + 1] *= 1 - 0.4 * k; p[JAW] = lerp(p[JAW], 1, k); } }
  // Off with the slipper on the run: hop on the left foot, the right heel comes to the hand, swing, throw
  throw(p, t, v) {
    const s = this.held < 0 ? 1 : this.held, o = 1 - s, m = 1; super.run(p, v, this.step); const lift = hill(0.02, 0.18, 0.30, 0.42, t), wind = S01(0.32, 0.50, t), go = S01(0.52, RELEASE + 0.03, t), done = S01(0.72, 0.98, t), i = FT + s * 6;
    const hop = [-0.24, this.ank + 0.36, (s ? 1 : -1) * 0.07, 1.55, 0, 0]; for (let j = 0; j < 6; j++) p[i + j] = lerp(p[i + j], hop[j], lift); p[HP] += 0.16 * lift; p[SP] += 0.10 * lift; p[SP + 1] = lerp(p[SP + 1], 0, Math.max(lift, wind) * (1 - done)); p[SP + 2] += 0.22 * lift * (s ? 1 : -1);
    const j = HA + 16, A = _hand, mixTo = (x, y, z, sp, px, py, pz, k) => { A[0] = x; A[1] = y; A[2] = z; A[3] = sp; A[4] = px; A[5] = py; A[6] = pz; for (let q = 0; q < 7; q++) p[j + q] = lerp(p[j + q], A[q], k); };
    if (lift > 0) mixTo(hop[0] + 0.03, hop[1] + 0.04 + p[HX + 1] - this.h0 + 0.05, 0.13, 1, -0.6, 0.6, 0.7, S01(0.02, 0.2, t) * (1 - wind)); if (wind > 0 && done < 1) { mixTo(lerp(-0.20, 0.46, go), lerp(0.36, 0.10, go) + 0.20 * Math.sin(PI * go), lerp(0.27, 0.04, go), 0, lerp(-0.2, -0.3, go), lerp(0.5, -0.3, go), 1, wind * (1 - done)); p[SP] += (-0.24 * (1 - go) + 0.26 * go) * wind * (1 - done); p[SP + 1] += (-0.55 * (1 - go) + 0.55 * go) * wind * (1 - done); p[HP + 1] *= 0.4; this.hand(p, L, lerp(0.38, -0.02, go), lerp(0.10, -0.25, go), 0.12, 0, -0.3, -0.9, 0.5, 0.2); }
    p[j + 14] = 0.85; p[SH + 1] += 0.03 * wind * (1 - done); p[JAW] = 0.3 + 0.7 * go; p[BROW] = 1.3; this.pick = 0.24;
  }
  // Catches his foot, sails through the air, lands on his belly, slides, sits up and shakes his fist
  trip(p, t, v) {
    const st = S01(0, 0.14, t), fly = S01(0.12, 0.42, t), land = S01(0.60, 0.68, t), sit = S01(1.25, 1.85, t), pop = Math.sin(PI * clamp((t - 0.68) / 0.24, 0, 1)), pop2 = Math.sin(PI * clamp((t - 0.92) / 0.16, 0, 1)), arc = Math.sin(PI * clamp((t - 0.16) / 0.50, 0, 1)), mill = t * 17, H0 = this.h0;
    this.rest(p, 0.12); this.lying = t > 0.4; this.capUp = 0.085 * Math.sin(PI * clamp((t - 0.62) / 0.42, 0, 1)); const down = fly * (1 - sit), lieY = 0.165; p[HX] = 0.30 * fly - 0.05 * sit; p[HX + 1] = lerp(lerp(H0 - 0.07 * st, lieY, S01(0.30, 0.64, t)) + 0.16 * arc, 0.165, sit) + 0.10 * pop + 0.03 * pop2 + 0.10 * hill(1.3, 1.5, 1.55, 1.75, t); p[HP] = lerp(0.35 * st + (1.50 - 0.35) * fly - 0.10 * land, -0.30, sit); p[SP] = lerp(-0.42 * fly + 0.12 * land, 0.40, sit) - 0.12 * pop; p[HD] = lerp(0.55 * fly - 0.10 * land + 0.30 * pop, 0.0, sit); p[HP + 1] = 0.5 * hill(1.25, 1.5, 1.6, 1.85, t); p[SQ] = -0.03 * hill(0.62, 0.68, 0.70, 0.80, t); p[BELLY] = 0.25 * pop;
    const kick = Math.sin(t * 22) * 0.10 * hill(0.15, 0.3, 0.55, 0.66, t);
    for (const s of [L, R]) { const m = s ? 1 : -1, wave = 0.05 * Math.sin(t * 9 + s * 2) * hill(0.75, 0.9, 1.1, 1.25, t); let x = lerp((s ? 0.18 : -0.22) * st, -0.36, fly), y = lerp(this.ank + (s ? 0.10 : 0.02) * st, lieY + 0.06 + 0.26 * arc + 0.02 * land + 0.22 * pop + wave, fly) + m * kick; x = lerp(x, 0.80 + 0.05 * s, sit); y = lerp(y, 0.09 + 0.02 * Math.sin(t * 7 + s), sit); const pi = lerp(lerp(0.2 * st, 2.35, fly), -1.05, sit); this.foot(p, s, x, y, lerp(0.13, 0.20, sit), pi, 0.30, 0);
      // arms: windmills, then stretched forwards, then up on one hand
      const a = mill + s * PI, wm = hill(0, 0.08, 0.30, 0.5, t), fw = S01(0.30, 0.50, t); this.hand(p, s, lerp(lerp(0.05, 0.34 * Math.cos(a), wm), 0.20, fw), lerp(lerp(-0.4, 0.12 + 0.34 * Math.sin(a), wm), 0.38, fw), 0.20, 0, -0.4, -0.2, 1, 0.1); }
    if (t > 1.2) { const i = HA, q = [-0.20, 0.075, -0.27, 1, -1, 0.3, -0.5]; for (let j = 0; j < 7; j++) p[i + j] = lerp(p[i + j], q[j], S01(1.2, 1.6, t)); this.palm(p, L, -0.7, -0.35, 0.5, -0.4, 0.9, 0, S01(1.3, 1.6, t)); this.shake(p, R, t, S01(1.65, 1.95, t)); if (t < 1.95) p[HA + 16] *= 1 - 0.3 * hill(1.2, 1.5, 1.6, 1.9, t); }
    p[62] = 0; p[63] = 0.45 * sit; p[JAW] = 0.9; p[BROW] = lerp(-0.8, 1.2, sit); this.ground[0] = this.ground[1] = 0;
    // a last shake of the head
    p[HD + 1] = 0.35 * Math.sin((t - 0.95) * 16) * hill(0.95, 1.0, 1.15, 1.3, t);
  }
  // Out of breath: hands on the knees, heaving; then straight again, one hand on the hip, and the fist
  stop(p, t, v) {
    if (v > 1.2) { super.run(p, v, this.step, 0.8); p[HP] -= 0.25 * S01(0, 0.3, t); return; }
    const c = t < 3.0 ? 0 : S01(3.0, 3.5, t) * 1, b = S01(0.05, 0.42, t) * (1 - c), h = Math.sin(t * 8.4), h2 = 0.5 + 0.5 * h; this.rest(p, 0.17);
    if (b > 0) { p[HX] = -0.13 * b; p[HX + 1] -= (0.085 - 0.012 * h2) * b; p[HP] = 0.62 * b; p[SP] = (0.52 - 0.13 * h2) * b; p[HD] = (0.62 - 0.24 * h2 - 0.5 * hill(1.3, 1.5, 2.0, 2.3, t)) * b; p[SQ] = (0.018 * h) * b; p[SH] = p[SH + 1] = 0.025 * h2 * b; p[63] = 0.25 * b; p[JAW] = 0.4 + 0.6 * h2; p[BROW] = -0.9 * b;
      for (const s of [L, R]) { const i = HA + s * 16, m = s ? 1 : -1, q = [0.165, 0.505, m * 0.175, 1, -0.6, 0.35, m * 1.0]; for (let j = 0; j < 7; j++) p[i + j] = lerp(p[i + j], q[j], b); this.palm(p, s, 0.45, -0.80, -0.35, 0.80, 0.40, 0.25, b); p[i + 14] = lerp(p[i + 14], 0.25, b); } }
    if (c > 0) { p[HP] = -0.04 * c; p[SP] = 0.10 * c + 0.03 * Math.sin(t * 15) * c; p[SP + 1] = 0.14 * c; p[HD] = -0.04; p[BROW] = 1.1 * c; p[JAW] = 0.55 + 0.45 * Math.sin(t * 9); this.shake(p, R, t, c); this.akimbo(p, L, c); }
  }
  akimbo(p, s, k) { const i = HA + s * 16, m = s ? 1 : -1, q = [0.06, this.h0 + 0.13, m * 0.235, 1, -0.45, 0.05, m * 1.0]; for (let j = 0; j < 7; j++) p[i + j] = lerp(p[i + j], q[j], k); this.palm(p, s, 0.45, -0.25, -0.75, -0.15, 0.8, 0.6, 0.85 * k); }
  // Got him: both hands on the wheel or the jersey, heels in the ground, leaning back
  catch(p, t, v, dt, o) {
    const g = S01(0, 0.16, t), h = S01(0.16, 0.40, t), pull = Math.sin(t * 13) * 0.02 + Math.sin(t * 5) * 0.03; this.rest(p, 0.15); p[HX] = 0.10 * g * (1 - h) - 0.10 * h + pull; p[HX + 1] -= 0.05 * g + 0.10 * h; p[HP] = 0.40 * g * (1 - h) - 0.34 * h; p[SP] = 0.25 * g * (1 - h) - 0.10 * h + pull; p[HD] = -0.02 - 0.12 * h; p[JAW] = 1; p[BROW] = 1.3;
    for (const s of [L, R]) { const m = s ? 1 : -1; this.foot(p, s, lerp(s ? 0.30 : -0.25, s ? 0.36 : 0.22, h) + 0.02 * Math.sin(t * 19 + s * 2), this.ank + 0.02 * h, 0.16, -0.38 * h, 0.16); const i = HA + s * 16; if (o.gx !== undefined) this.hand(p, s, (o.gx - o.x) / this.size, (o.gy - o.y) / this.size, 0.08 + m * (o.gz - o.z) / this.size, 1, -0.4, -1, 0.7, 1); else this.hand(p, s, lerp(0.40, 0.44, g), lerp(0.05, -0.04 - 0.05 * h, g), -0.06, 0, -0.3, -0.9, 0.6, S01(0.05, 0.2, t)); }
    this.ground[0] = this.ground[1] = 1;
  }
  idle(p, t) { this.rest(p); this.akimbo(p, L, 1); this.akimbo(p, R, 1); p[HD + 1] = 0.3 * Math.sin(this.time * 0.6); }
}
const _hand = new Float32Array(7), KIND = { dayi: Dayi };

// ---------------------------------------------------------------------------------------------------- all of them
export class Folk {
  static async create(world, kinds = ['dayi']) {
    const f = new Folk(world), want = Array.isArray(kinds) ? Object.fromEntries(kinds.map((k) => [k, k === 'teyze' ? 2 : 1])) : kinds, S = world.stage?.pics && world.stage, low = (S?.q?.lod ?? 1) <= 0.5, { clone } = await import('three/addons/utils/SkeletonUtils.js');
    for (const k in want) try { const g = await loadGLB(`${world.base || 'assets/'}models/${FILE[k]}.glb`, !!S), src = clone(g.scene); src.userData = g.scene.children[0]?.userData?.grip || g.scene.children[0]?.userData?.dog ? g.scene.children[0].userData : g.scene.userData; if (low) await lists(src, { ride: 0.006, shadow: 0.012, small: 0.03 }); else await lists(src, { ride: 0.003, shadow: 0.010, small: 0.05 });
      f.pool[k] = []; for (let i = 0; i < want[k]; i++) { const o = new KIND[k](k, { clone: () => clone(src), userData: src.userData }); if (low) show(o.root, 'ride'); f.pool[k].push(o); f.group.add(o.root); } if (k !== 'kopek') f._shots(f.pool[k][0], k); } catch (e) { delete f.pool[k]; console.warn('folk ' + k + ': ' + e.message); }
    if (S) await S.put('hero', [f.group]); if (world.disposed) { f.dispose(); return f; } world.scene.add(f.group); world.folkShadow?.(true); f.hook = world.addUpdater(() => f._light()); return f;
  }
  constructor(world) { this.world = world; this.group = new THREE.Group(); this.group.name = 'Folk'; this.pool = {}; this.shots = {}; this.off = V(); this.active = []; }

  // The flying slipper: cut out of the figure, everything that hangs on the bone of its right slipper
  _shots(fig, k) {
    const g = fig.mesh.geometry, b = fig.mesh.skeleton.bones.findIndex((o) => o.name === 'slipR'), J = g.attributes.skinIndex, W = g.attributes.skinWeight, map = new Map(), idx = [], n = g.userData.lists?.full?.[1] ?? g.index.count, I = g.index.array; for (let i = 0; i < n; i += 3) { if (J.getX(I[i]) !== b || J.getX(I[i + 1]) !== b || J.getX(I[i + 2]) !== b) continue; for (let j = 0; j < 3; j++) { const q = I[i + j]; if (!map.has(q)) map.set(q, map.size); idx.push(map.get(q)); } }
    const G = new THREE.BufferGeometry(), m = map.size, P = new Float32Array(m * 3), Nn = new Float32Array(m * 3), T = new Float32Array(m * 2), Ro = new Float32Array(m), M = fig.mesh.skeleton.boneInverses[b], v = V(); for (const [q, i] of map) { v.fromBufferAttribute(g.attributes.position, q).applyMatrix4(M).toArray(P, i * 3); Nn[i * 3] = g.attributes.normal.getX(q); Nn[i * 3 + 1] = g.attributes.normal.getY(q); Nn[i * 3 + 2] = g.attributes.normal.getZ(q); T[i * 2] = g.attributes.uv.getX(q); T[i * 2 + 1] = g.attributes.uv.getY(q); Ro[i] = g.attributes._rough.getX(q); }
    G.setAttribute('position', new THREE.BufferAttribute(P, 3)); G.setAttribute('normal', new THREE.BufferAttribute(Nn, 3)); G.setAttribute('uv', new THREE.BufferAttribute(T, 2)); G.setAttribute('_rough', new THREE.BufferAttribute(Ro, 1)); G.setIndex(idx);
    const o = new THREE.InstancedMesh(G, fig.mesh.material, 8); o.count = 0; o.frustumCulled = false; o.castShadow = false; o.receiveShadow = false; o.visible = false; o.name = 'Terlik'; this.shots[k] = o; this.group.add(o);
  }

  update(dt, run, camera) {
    dt = Math.min(dt, 0.1); const A = this.active, h = run.hunter, F = run.folk; for (const k in this.pool) for (const o of this.pool[k]) o.busy = false; A.length = 0;
    if (h && this.pool[h.kind]) { const o = this.pool[h.kind][0]; if (o.id !== 'hunter') { o.id = 'hunter'; o.seen = false; o.mode = null; o.last = null; } o.busy = true; this._one(o, h, dt); A.push(o); }
    // of the others the nearest ones; who has a figure keeps it
    if (F) { const cx = camera ? camera.position.x : h?.x ?? 0, near = (q) => q.x > cx - 3 && q.x < cx + 60; for (let r = 0; r < 2; r++) for (const q of F) { if (!near(q)) continue; const L = this.pool[q.kind]; if (!L) continue; let o = null; for (const e of L) if (e.id === q.id) o = e; if (r === 0) { if (o && !o.busy) { o.busy = true; this._one(o, q, dt); A.push(o); } continue; } if (o) continue; for (const e of L) if (!e.busy) { o = e; break; } if (!o) continue; o.id = q.id; o.seen = false; o.mode = null; o.last = null; o.busy = true; this._one(o, q, dt); A.push(o); } }
    for (const k in this.pool) for (const o of this.pool[k]) { if (!o.busy) o.id = null; o.root.visible = o.busy; }
    const s = run.shots; for (const k in this.shots) { const o = this.shots[k]; let n = 0; if (s) for (const q of s) { if (n >= 8) break; const from = this.shots[q.from] ? q.from : this.shots.dayi ? 'dayi' : 'teyze'; if (from !== k) continue; turn(_q, 0, 0.25 * Math.sin(q.a), PI / 2 * 0.8); _r.setFromAxisAngle(_v.set(0, 0, 1), -q.a); _q.premultiply(_r); _m.compose(_a.set(q.x, q.y, q.z), _q, _b.setScalar(1.25)); o.setMatrixAt(n++, _m); } o.visible = n > 0; if (o.count !== n || n) { o.count = n; o.instanceMatrix.needsUpdate = true; } }
  }
  _one(o, q, dt) { o.update(dt, q, this.world, q); }

  // After the light of the hero has found its place: a second window of the shadow map for the figure that counts most, dark spots below its feet
  _light() {
    const w = this.world, l = w.light, A = this.active, K = U.uFolkK.value; if (!l || !K) return; let m = null; const hx = U.uHero.value.x; for (const o of A) if (!m || (m.id !== 'hunter' && (o.id === 'hunter' || Math.abs(o.root.position.x - hx) < Math.abs(m.root.position.x - hx)))) m = o; const wide = w.wide === 2; K.y = m && wide ? 1 : 0; const F = U.uFolkFeet.value; if (!m) { F[0].w = F[1].w = F[2].w = 0; return; }
    if (wide) { const v = _a.copy(m.focus).applyMatrix4(l.shadow.matrix), n = l.shadow.mapSize.y, O = this.off; O.set(Math.round((0.75 - v.x) * 2 * n) / (2 * n), Math.round((0.5 - v.y) * n) / n, 0.13 - v.z); U.uFolkS.value.set(2 * (O.x - 0.5), O.y, O.z); }
    const sun = (x) => 0.10 + 0.90 * w.sunAt(x), s0 = sun(hx); let other = null; for (const o of A) { const near = wide && o.focus.distanceTo(m.focus) < 1.3; o.uni.uOff.value.copy(near ? this.off : FAR); o.mesh.castShadow = near; o.uni.uSunK.value = clamp(sun(o.root.position.x) / s0, 0, 8); if (o !== m && !near) other = o; }
    F[0].set(m.feet[0].x, m.feet[0].y, m.feet[0].z, m.dark[0]); F[1].set(m.feet[1].x, m.feet[1].y, m.feet[1].z, m.dark[1]); if (other) F[2].set(other.root.position.x, other.root.position.y, other.root.position.z, 0.55); else F[2].w = 0;
  }
  // For test pages: one figure in a mode, without a game. Returns the hunter object, the page moves it and counts its t
  preview(kind, mode) { const L = this.pool[kind]; if (!L) return null; const h = { kind, mode, t: 0, x: 0, y: 0, z: 0, v: mode === 'run' || mode === 'throw' ? 7 : 0 }; return h; }
  dispose() { const w = this.world; if (this.hook) { const i = w.updaters?.indexOf(this.hook) ?? -1; if (i >= 0) w.updaters.splice(i, 1); this.hook = null; } if (U.uFolkK) { U.uFolkK.value.y = 0; for (const f of U.uFolkFeet.value) f.w = 0; } if (!w.disposed) w.folkShadow?.(false); this.group.removeFromParent(); for (const k in this.pool) for (const o of this.pool[k]) o.dispose(); for (const k in this.shots) { this.shots[k].geometry.dispose(); this.shots[k].dispose(); } this.pool = {}; this.shots = {}; this.active.length = 0; }
}
