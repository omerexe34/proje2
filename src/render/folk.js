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
import { simplifier, breath } from './kits.js';
import { CAST } from './caster.js';

const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z), Q = () => new THREE.Quaternion(), clamp = (x, a, b) => (x < a ? a : x > b ? b : x), lerp = (a, b, t) => a + (b - a) * t, PI = Math.PI, TAU = PI * 2, RAD = PI / 180;
const S01 = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }, hill = (a, b, c, d, x) => S01(a, b, x) * (1 - S01(c, d, x)), frac = (x) => x - Math.floor(x), damp = (a, b, k, dt) => lerp(a, b, 1 - Math.exp(-k * dt));
const back = (a, b, x, o = 1.9) => { const t = clamp((x - a) / (b - a), 0, 1) - 1; return 1 + (o + 1) * t * t * t + o * t * t; };                                  // arrives with a little too much swing
const _v = V(), _a = V(), _b = V(), _c = V(), _d = V(), _e = V(), _q = Q(), _r = Q(), _m = new THREE.Matrix4();
export const RELEASE = 0.62;                                                      // seconds after the start of 'throw' at which the slipper leaves the hand
// The dayı's moped (tools/bake/kit_play.py: moped, moped_fork, moped_wheel), metres from the point on the street between its wheels: where he sits, holds on and puts his feet
// Fist of the dayı on the right grip of his moped: the tube sweeps back and out, the wrist lies behind and above it (measured from the head tube), a: where the fingers point (the grip lies a little askew in the fist, or the wrist would be broken outwards), b: the back of the hand
const FIST = (() => { const d = V(-0.722, -0.069, 0.688).normalize(), h = V(0.690, 0, 0.724), u = h.clone().cross(d).negate().normalize(), n = 0.36, a = h.clone().multiplyScalar(Math.cos(n)).addScaledVector(u, -Math.sin(n)).normalize().multiplyScalar(Math.cos(0.32)).addScaledVector(d, -Math.sin(0.32)), b = h.clone().multiplyScalar(Math.sin(n)).addScaledVector(u, Math.cos(n)).normalize(); return { a, b, w: V(0.287 - 0.40, 1.030 - 0.86, 0.273).addScaledVector(a, -0.052).addScaledVector(b, 0.042) }; })(), AXLE = V(-Math.sin(0.36), Math.cos(0.36), 0);
export const MOPED = { r: 0.28, rear: -0.50, front: 0.64, seat: [-0.20, 0.76], grip: [0.30, 1.03, 0.29], peg: [0.17, 0.29, 0.19], head: [0.40, 0.86], rake: 0.36 };
const FILE = { dayi: 'folk_dayi', teyze: 'folk_teyze', kopek: 'folk_kopek' }, FAR = V(9, 9, 9);

// yaw about Y, pitch: forwards is positive, roll about X
function turn(q, pitch, yaw, roll) { return q.setFromAxisAngle(_v.set(0, 1, 0), yaw).multiply(_r.setFromAxisAngle(_v.set(0, 0, 1), -pitch)).multiply(_r.setFromAxisAngle(_v.set(1, 0, 0), roll)); }
// Seven numbers of a hand (place, space, pole) or six of a foot, mixed into the pose
function mix7(p, i, k, a, b, c, d, e, f, g) { p[i] = lerp(p[i], a, k); p[i + 1] = lerp(p[i + 1], b, k); p[i + 2] = lerp(p[i + 2], c, k); p[i + 3] = lerp(p[i + 3], d, k); p[i + 4] = lerp(p[i + 4], e, k); p[i + 5] = lerp(p[i + 5], f, k); if (g !== undefined) p[i + 6] = lerp(p[i + 6], g, k); }
// A limb as a frame: along the bone, axis of the joint
function frame(q, u, n) { _c.crossVectors(u, n); return q.setFromRotationMatrix(_m.makeBasis(u, n, _c)); }

// A sole that rolls over heel and ball. S: joint of the slipper seen from the ankle, then heel, end of the flat part and tip seen from that joint. a: pitch of the foot, b: of the
// slipper against the foot. RL.x: how far the ankle is in front of where it is when the foot stands flat on the same spot, RL.y: its height when the lowest point touches the ground
const RL = { x: 0, y: 0 };
function roll(S, a, b) {
  const ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(a + b), sb = Math.sin(a + b), y0 = -S[0] * sa + S[1] * ca, x0 = S[0] * ca + S[1] * sa; let lo = 9;
  for (let i = 2; i < 8; i += 2) { const y = y0 - S[i] * sb + S[i + 1] * cb; if (y < lo) { lo = y; RL.x = S[0] + S[i] - x0 - S[i] * cb - S[i + 1] * sb; } } RL.y = -lo; return RL;
}

// The socks reach up into the trousers, and a bent knee would push them through the cloth: above the hem they grow thin. inner: the foot in the shoe is drawn that much (× 6 cm) further back, so that it never comes through the hollow of the sole. Once per file
function taper(src, from = 0.93, thin = 0.62, inner = 0) {
  let m = null; src.traverse((o) => { if (o.isSkinnedMesh) m = o; }); const g = m?.geometry; if (!g || g.userData.taper) return; g.userData.taper = true;
  const B = m.skeleton.bones, J = g.attributes.skinIndex, W = g.attributes.skinWeight, P = g.attributes.position, I = g.index.array, n = P.count, up = new Int32Array(n), at = new Map(), low = B.map((b) => /^(shin|foot|toe)/.test(b.name)), root = (a) => { while (up[a] !== a) a = up[a] = up[up[a]]; return a; };
  for (let i = 0; i < n; i++) { up[i] = i; if (!low[J.getX(i)]) continue; const k = P.getX(i) + ' ' + P.getY(i) + ' ' + P.getZ(i), o = at.get(k); if (o === undefined) at.set(k, i); else up[i] = root(o); }
  for (let i = 0; i < I.length; i += 3) { const a = I[i], b = I[i + 1], c = I[i + 2]; if (low[J.getX(a)] && low[J.getX(b)] && low[J.getX(c)]) { up[root(a)] = root(b); up[root(b)] = root(c); } }
  const foot = new Set(); for (let i = 0; i < n; i++) if (B[J.getX(i)].name.startsWith('foot')) foot.add(root(i));
  for (const s of 'LR') { const b = B.findIndex((o) => o.name === 'shin' + s), a = B.find((o) => o.name === 'foot' + s); if (b < 0 || !a) continue; const M = m.skeleton.boneInverses[b], N = M.clone().invert(), u = a.position.clone(), len = u.length(); u.divideScalar(len); for (let i = 0; i < n; i++) { if (J.getX(i) !== b || W.getX(i) < 0.5 || !foot.has(root(i))) continue; _a.fromBufferAttribute(P, i).applyMatrix4(M); const t = _a.dot(u), k = 1 - 0.72 * S01(from, thin, t / len); _b.copy(u).multiplyScalar(t); _a.sub(_b).multiplyScalar(k).add(_b).applyMatrix4(N); P.setXYZ(i, _a.x, _a.y, _a.z); } }
  const R = g.attributes._rough; if (inner && R) for (let i = 0; i < n; i++) if (/^(foot|toe)/.test(B[J.getX(i)].name) && foot.has(root(i))) R.setY(i, Math.max(R.getY(i), inner));
}

// ---------------------------------------------------------------------------------------------------- material
// Skin (third number of _rough): light creeps round the edge of the lit side, red the furthest, and the shaded side stays warm; cloth in the shade takes less of the blue of the sky (the calf of a running
// man looked like a blue piece of its own below his grey thigh); the inside of the mouth (fourth number
// below 1) gets neither sky nor gleam
const SKIN = `
  if ( vSk.x > 0.0 ) {
    #if NUM_DIR_LIGHTS > 0
      float ln = dot( geometryNormal, directLight.direction ); vec3 wr = vSk.x * vec3( 0.31, 0.27, 0.24 );
      reflectedLight.directDiffuse += ( clamp( ( ln + wr ) / ( 1.0 + wr ), 0.0, 1.0 ) - clamp( ln, 0.0, 1.0 ) ) * directLight.color * BRDF_Lambert( material.diffuseColor );
    #endif
  }
`;
function dress(mesh, u) {
  const m = mesh.material = mesh.material.clone(); m.name = 'M_Body'; m.normalScale?.set(1.15, 1.15); m.side = m.shadowSide = THREE.DoubleSide; mesh.castShadow = mesh.receiveShadow = true; mesh.layers.enable(CAST); mesh.frustumCulled = false; heroShade(mesh, false); m.name = 'M_Folk';
  patch(m, (s) => { Object.assign(s.uniforms, u);
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute vec4 _rough; varying float vRo; varying vec2 vSk; uniform vec3 uOff;').replace('#include <project_vertex>', '#include <project_vertex>\nfloat deep = 0.06 * _rough.y; gl_Position.z = ( projectionMatrix[ 2 ][ 2 ] * ( mvPosition.z - deep ) + projectionMatrix[ 3 ][ 2 ] ) / ( deep - mvPosition.z ) * gl_Position.w;').replace('#include <shadowmap_vertex>', '#include <shadowmap_vertex>\nvRo = _rough.x; vSk = _rough.zw;\n#if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 0\n  vDirectionalShadowCoord[ 0 ] += directionalShadowMatrix[ 0 ] * vec4( shadowWorldNormal * ( 0.016 + 0.014 * _rough.z ), 0.0 ); vDirectionalShadowCoord[ 0 ].xyz += uOff;\n#endif');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nvarying float vRo; varying vec2 vSk; uniform float uSunK;').replace('#include <roughnessmap_fragment>', 'float roughnessFactor = vRo; float uFace = dot( vNormal, vViewPosition ) > - 0.16 * vViewPosition.z ? 1.0 : - 1.0; if ( uFace < 0.0 ) diffuseColor.rgb *= 0.55;').replace('#include <normal_fragment_begin>', THREE.ShaderChunk.normal_fragment_begin.replace('gl_FrontFacing ? 1.0 : - 1.0', 'uFace')).replace('#include <lights_fragment_begin>', THREE.ShaderChunk.lights_fragment_begin.replace(/getDirectionalLightInfo\([^;]*;/g, '$& directLight.color *= uSunK;') + SKIN).replace('* uRimP.x * ( 0.25 + 0.75 * diffuseColor.rgb )', '* uRimP.x * mix( 0.45 * ( 0.04 + 0.96 * diffuseColor.rgb ), 0.25 + 0.75 * diffuseColor.rgb, vSk.x )').replace('#include <opaque_fragment>', 'outgoingLight += reflectedLight.indirectDiffuse * mix( vec3( 0.30, 0.05, - 0.50 ) * ( 1.0 - diffuseColor.b ), vec3( 0.25, 0.17, 0.11 ), vSk.x ); float uIn = step( vSk.y, 0.2 ), uCv = dot( mix( totalDiffuse, 1.9 * reflectedLight.indirectDiffuse + 0.15 * totalDiffuse, uIn ), vec3( 0.3, 0.5, 0.2 ) ) / max( dot( diffuseColor.rgb, vec3( 0.3, 0.5, 0.2 ) ), 0.004 ); outgoingLight = mix( diffuseColor.rgb * uCv * mix( vec3( 0.80, 0.62, 0.50 ), vec3( 0.95, 0.86, 0.76 ), uIn ), outgoingLight, vSk.y );\n#include <opaque_fragment>'); }, 'folk');
  // uFace: which side of the cloth one sees is told by its normal and not by the turn of the triangle: along every outline there are slivers that turn over in the grid of the picture, dark dots at nose, mouth and scarf
  // the shadow of the folk lies in the right half of the shadow map: the same light, moved aside; what lies under other cloth stands behind it for the sun as well
  const d = mesh.customDepthMaterial = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking }); patch(d, (s) => { Object.assign(s.uniforms, u); s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nuniform vec3 uOff; attribute vec4 _rough;').replace('#include <project_vertex>', '#include <project_vertex>\ngl_Position.xyz += uOff * 2.0; gl_Position.z -= projectionMatrix[ 2 ][ 2 ] * 0.06 * _rough.y;'); }, 'folkD');
  return m;
}

// ---------------------------------------------------------------------------------------------------- bones
class Figure {
  constructor(kind, src) {
    this.kind = kind; this.root = src.clone(); this.root.name = 'Folk_' + kind; this.uni = { uOff: { value: FAR.clone() }, uSunK: { value: 1 } }; this.at = {}; this.bone = {}; this.G = {}; this.P = {}; this.names = []; this.par = {};
    const scan = (o, p) => { for (const c of o.children) if (c.isBone || (c.type === 'Object3D' && c.name !== 'Folk')) { this.names.push(c.name); this.par[c.name] = p; this.bone[c.name] = c; this.at[c.name] = c.position.clone().add(p ? this.at[p] : FAR.clone().set(0, 0, 0)); this.G[c.name] = Q(); this.P[c.name] = V(); scan(c, c.name); } };
    scan(this.root, null); this.off = {}; for (const n of this.names) this.off[n] = this.bone[n].position.clone(); this.root.traverse((o) => { if (o.isSkinnedMesh) this.mesh = o; }); this.lists(); dress(this.mesh, this.uni); this.x = src.userData; this.root.visible = false; this.id = null; this.mode = null; this.springs = {}; this.time = Math.random() * 9; this.py = 0; this.feet = [V(0, -99), V(0, -99)]; this.dark = [0, 0]; this.focus = V();
    this.root.matrixAutoUpdate = true; this.init();
  }
  // Its own range over the shared points: two of a kind may wear different lists, and the shadow takes the lightest one
  lists() { const m = this.mesh, a = m.geometry, g = m.geometry = new THREE.BufferGeometry(); for (const n in a.attributes) g.setAttribute(n, a.attributes[n]); g.setIndex(a.index); g.morphAttributes = a.morphAttributes; g.morphTargetsRelative = a.morphTargetsRelative; g.userData = a.userData; g.boundingSphere = a.boundingSphere; const to = (n) => { const r = g.userData.lists?.[n]; if (r) g.setDrawRange(r[0], r[1]); }; to(m.userData.list = 'full'); m.onBeforeShadow = () => to('shadow'); m.onAfterShadow = () => to(m.userData.list); }
  // Height of the ground at x: the street and its stairs, never the walls the rider may be on (the hunter: roofs and bridges that leave no other way, track.js `drive`); standing people keep their pavement or door step
  floor(T, x, o) {
    if (this.id !== 'hunter') return T.street(x) + o.y - T.street(o.x); const g = T.drive(x), d = o.y - g, m = lerp(0.45, 0.10, o.up || 0); if (d <= m) return g;
    return o.y - lerp(m, Math.min(m, 0.06), S01(m, m + 0.5, d));                    // no foot reaches down over the edge of a wall: it goes out level and the hips with it, and in a leap the legs stay below the body
  }
  // Damped spring: follows `to`, is pushed by `push`
  spring(n, to, push, hz, damping, dt) { const s = this.springs[n] || (this.springs[n] = [to, 0]), w = TAU * hz; let k = Math.min(6, Math.ceil(dt * 120)); const h = Math.min(dt, 0.05) / k; while (k-- > 0) { s[1] += (-(s[0] - to) * w * w - 2 * damping * w * s[1] + push) * h; s[0] += s[1] * h; } return s[0]; }
  // Two bones from a to a wanted place, the joint towards `pole`
  reach(o, to, pole) {
    const a = this.P[o.a], d = _a.copy(to).sub(a); let D = d.length(); const m = (o.l1 + o.l2) * 0.9985; if (D > m) { d.multiplyScalar(m / D); D = m; } D = Math.max(D, Math.abs(o.l1 - o.l2) + 0.03); d.normalize(); const k = _b.copy(pole).addScaledVector(d, -pole.dot(d)).normalize(), x = (o.l1 * o.l1 - o.l2 * o.l2 + D * D) / (2 * D), h = Math.sqrt(Math.max(0, o.l1 * o.l1 - x * x));
    const n = _d.crossVectors(k, d); this.P[o.b].copy(a).addScaledVector(d, x).addScaledVector(k, h); this.P[o.c].copy(a).addScaledVector(d, D); frame(this.G[o.a], _e.copy(this.P[o.b]).sub(a).normalize(), n).multiply(o.i1); frame(this.G[o.b], _e.copy(this.P[o.c]).sub(this.P[o.b]).normalize(), n).multiply(o.i2);
  }
  // An elbow swings round the arm no faster than a shoulder can turn. Where the hand passes near the direction in which the elbow is to point, that side flips over from one picture to the next: the joint then
  // goes round the arm instead of through it, and the less clearly the side is said, the slower. to: where the hand goes; pole is changed; o.k: where the elbow pointed last
  steady(o, to, pole, dt) {
    const d = _a.copy(to).sub(this.P[o.a]).normalize(), w = _b.copy(pole).normalize(); w.addScaledVector(d, -w.dot(d)); const h = w.length(), k = o.k || (o.k = V()); if (h < 1e-4) { if (k.lengthSq() > 0.5) pole.copy(k); return; } w.divideScalar(h);
    k.addScaledVector(d, -k.dot(d)); if (!(dt > 0) || dt > 0.05 || o.fresh !== this.root.visible || k.lengthSq() < 1e-3) k.copy(w); else { k.normalize(); const a = Math.acos(clamp(k.dot(w), -1, 1)), by = Math.min(a, (5 + 17 * S01(0.12, 0.6, h)) * dt); if (a > 1e-4) { _c.crossVectors(k, w); if (_c.lengthSq() < 1e-8) _c.copy(d); k.applyAxisAngle(_c.normalize(), by); } } o.fresh = this.root.visible; pole.copy(k);
  }
  // The heel comes up to the seat at the most, and the knee points to the front of the leg however high the foot swings behind (a fixed direction would flip over there)
  fold(o, to, pole) {
    const a = this.P[o.a], R = 0.42 * (o.l1 + o.l2), x = to.x - a.x, z = to.z - a.z, top = a.y - Math.max(Math.sqrt(Math.max(0, R * R - x * x - z * z)), 0.55 * R), d = top - to.y; if (d < 0.05) to.y = top - 0.05 * Math.exp((d - 0.05) / 0.05);
    const y = a.y - to.y; pole.set(y * pole.x, x * pole.x + z * pole.z, y * pole.z);
  }
  // Which way a hunter runs: along the street and across it
  way(o) { if (o.mode === 'ride') return o.yaw || 0; return -Math.atan2(o.vz || 0, Math.max(o.v || 0, 0.01)) * S01(0.4, 2.0, this.sp); }      // (who hardly moves looks down the street)
  // What stands stays: the place of a foot in the street is kept as long as it is `on` the ground. A foot in the air glides back into the pose, and who stands with a foot
  // in the wrong place takes a small step, one foot after the other. x, z: where the pose wants the foot, in the figure's space; the answer is in K.fx, K.fz, K.up
  plant(K, x, z, on, o, cy, sy, dt) {
    const sc = this.size, wx = o.x + (x * cy + z * sy) * sc, wz = o.z + (z * cy - x * sy) * sc; let X, Z; K.up = 0;
    if (K.st > 0) { K.st = Math.min(1, K.st + dt / K.T); const k = S01(0, 1, K.st); X = lerp(K.x, wx, k); Z = lerp(K.z, wz, k); K.up = K.h * Math.sin(PI * K.st); if (K.st >= 1 || !on) { K.ex = X - wx; K.ez = Z - wz; K.st = 0; K.on = false; this.stepper = null; } }
    else if (on) {
      if (!K.on) { K.on = true; K.x = wx + K.ex; K.z = wz + K.ez; if (K.sn && this.sp <= 0.7 && Math.abs(K.lx - K.x) + Math.abs(K.lz - K.z) < 0.25) { K.x = K.lx; K.z = K.lz; } } const dx = wx - K.x, dz = wz - K.z, d = Math.hypot(dx, dz), max = this.sp > 0.7 ? 0.32 : 0.55;
      if (d > max) { const f = 1 - max / d; K.x += dx * f; K.z += dz * f; } if (this.sp <= 0.7 && d > 0.06 && !this.stepper && this.mix > 0.4) { K.st = 1e-3; K.T = 0.19 + 0.12 * Math.min(1, d * 2); K.h = 0.035 + 0.12 * Math.min(0.5, d); this.stepper = K; } X = K.x; Z = K.z;
    } else { if (K.on) { K.on = false; K.ex = K.x - wx; K.ez = K.z - wz; } const q = Math.exp(-13 * dt); K.ex *= q; K.ez *= q; X = wx + K.ex; Z = wz + K.ez; }
    K.lx = X; K.lz = Z; K.sn = true; X = (X - o.x) / sc; Z = (Z - o.z) / sc; K.fx = X * cy - Z * sy; K.fz = X * sy + Z * cy; return K;
  }
  // Follows the height f of the ground below x: a slope at once, a step smoothly. K remembers how much of the step is still to come
  level(K, x, f, rate, dt, fresh) { const d = fresh ? 0 : f - K.f, m = 0.5 * Math.abs(x - K.at), r = fresh ? 0 : (K.r + d - clamp(d, -m, m)) * Math.exp(-rate * dt); K.f = f; K.at = x; K.r = Math.abs(r) > 3 ? 0 : r; return f - K.r; }
  lift(n) { this.stepper = null; const F = this.pl || (this.pl = Array.from({ length: n }, () => ({ on: false, x: 0, z: 0, ex: 0, ez: 0, st: 0, T: 0.2, h: 0, fx: 0, fz: 0, rx: 0, up: 0, f: 0, at: 0, r: 0, sl: 0, lx: 0, lz: 0, sn: false }))); this.gr ||= { f: 0, at: 0, r: 0 }; for (const K of F) { K.on = K.sn = false; K.ex = K.ez = K.st = 0; } }
  // The pose changes its kind in the middle of a mode: mix from what was shown last
  turnTo(kind, T) { if (this.kindOf === kind) return; const first = this.kindOf === undefined; this.kindOf = kind; if (first || !this.last) return; this.from(T); }
  from(T) { this.old.set(this.last); if (this.vel) this.go.set(this.vel); this.mix = 0; this.fade = T; this.gaitOld = this.gaitLast; }
  // a, b: the numbers of the legs. Legs that go on running with the same step are not mixed
  // What moved before runs out and does not stop dead: the old pose goes on a little with the speed it had (not the legs: those have the ground)
  blend(dt, n, a, b) { const p = this.p, q = this.old, w = this.vel || (this.go = new Float32Array(p.length), this.vel = new Float32Array(p.length)), was = this.last;
    if (this.mix < 1) { const g = (1 - this.mix) * (1 - this.mix) * dt; for (let i = 0; i < n; i++) if (i < a || i >= b) q[i] += this.go[i] * g; this.mix = Math.min(1, this.mix + dt / this.fade); const k = S01(0, 1, this.mix), same = this.gait > 0 && this.gait === this.gaitOld; for (let i = 0; i < n; i++) if (!same || i < a || i >= b) p[i] = lerp(q[i], p[i], k); }
    if (was && dt > 1e-4 && dt < 0.05) for (let i = 0; i < n; i++) w[i] = clamp((p[i] - was[i]) / dt, -12, 12); else w.fill(0); this.gaitLast = this.gait; }
  // Turns towards `to`, never faster than a body can
  veer(at, to, dt, max) { return at + clamp((to - at) * (1 - Math.exp(-9 * dt)), -max * dt, max * dt); }
  // place of a bone in the figure's space from its parent; turns are set beforehand
  place(n) { const p = this.par[n]; return p ? this.P[n].copy(this.off[n]).applyQuaternion(this.G[p]).add(this.P[p]) : this.P[n]; }
  write() { for (const n of this.names) { const b = this.bone[n], p = this.par[n]; if (p) { b.quaternion.copy(_q.copy(this.G[p]).invert()).multiply(this.G[n]); if (this.free && this.free[n]) b.position.copy(this.P[n]).sub(this.P[p]).applyQuaternion(_q); } else { b.quaternion.copy(this.G[n]); b.position.copy(this.P[n]); } } }
  dispose() { this.root.removeFromParent(); this.mesh.geometry.dispose(); this.mesh.material.dispose(); this.mesh.customDepthMaterial.dispose(); this.mesh.skeleton?.dispose?.(); }
}

// ---------------------------------------------------------------------------------------------------- people
// The pose: places in metres in the figure's space (+X forwards, +Y up, +Z right), angles in radians. Side L comes first, R at +12 / +16.
const HX = 0, HP = 3, SP = 6, HD = 9, FT = 12, HA = 24, JAW = 56, BROW = 57, SQ = 58, SH = 59, BELLY = 61, GLAD = 64, N = 65;      // GLAD: 0 … 1, how much of what the mouth does is laughter · FT: x y z pitch yaw toe · HA: x y z space, pole x y z, turn, finger dir x y z, back dir x y z, fist, –
const L = 0, R = 1;
class Person extends Figure {
  init() {
    const A = this.at; this.p = new Float32Array(N); this.old = new Float32Array(N); this.mix = 1; this.h0 = A.hips.y; this.ank = A.footL.y; this.limb = {};
    for (const s of 'LR') for (const [a, b, c, m] of [['thigh', 'shin', 'foot', 0], ['upperArm', 'foreArm', 'hand', 1]]) {
      const p0 = A[a + s], p1 = A[b + s], p2 = A[c + s], d = p2.clone().sub(p0).normalize(), k = p1.clone().sub(p0); k.addScaledVector(d, -k.dot(d)).normalize(); const n = k.clone().cross(d).normalize(), u1 = p1.clone().sub(p0), u2 = p2.clone().sub(p1), o = { a: a + s, b: b + s, c: c + s, l1: u1.length(), l2: u2.length() };
      o.dir = u1.normalize(); o.i1 = frame(Q(), u1, n).invert(); o.i2 = frame(Q(), u2.normalize(), n).invert(); this.limb[(m ? 'A' : 'F') + s] = o;
    }
    const g = this.x.grip; this.grip = {}; for (const s of 'LR') this.grip[s] = [V(...g[s][0]), V(...g[s][2])]; this.gripI = {}; for (const s of 'LR') this.gripI[s] = frame(Q(), this.grip[s][0], this.grip[s][1]).invert();
    this.line = {}; for (const s of 'LR') this.line[s] = Q().slerp(Q().setFromUnitVectors(this.grip[s][0], A['hand' + s].clone().sub(A['foreArm' + s]).normalize()), 0.8);      // the figures are made with hanging hands: this turn brings a hand into line with its forearm
    this.eyes = { x: 0, y: 0, tx: 0, ty: 0, next: 0, lid: 9, wink: 1 + 2 * Math.random() }; [this.mimic, this.fists] = [['shout', 'laugh', 'frown', 'lift', 'blink'], ['gripL', 'gripR']].map((a) => a.map((n) => this.mesh.morphTargetDictionary?.[n] ?? -1));
    this.sole = this._sole(); this.step = 0; this.sp = 0; this.lift(2); this.free = {}; for (const n of ['hips', 'slipL', 'slipR', 'stool', 'glass', 'belly', 'chest', 'clavL', 'clavR']) if (this.bone[n]) this.free[n] = 1;
    this.has = [1, 1]; this.held = -1; this.root.scale.setScalar(this.size = 1.06); this.ground = [0, 0]; this.min = [0, 0]; this.wrist = [Q(), Q()]; this.hold = V(); this.stoolAt = new THREE.Matrix4(); this.prop = V(); this.propV = V();
  }
  // Heel, end of the flat part and tip of the slipper, from its points
  _sole() {
    const g = this.mesh.geometry.attributes, b = this.mesh.skeleton.bones.indexOf(this.bone.slipR), M = this.mesh.skeleton.boneInverses[b], J = g.skinIndex, W = g.skinWeight, A = this.at, S = [A.slipR.x - A.footR.x, A.slipR.y - A.footR.y, 9, 0, -9, 0, -9, 0]; let lo = 9;
    for (let r = 0; r < 2; r++) for (let i = 0; i < J.count; i++) { if (J.getX(i) !== b || W.getX(i) < 0.9) continue; _a.fromBufferAttribute(g.position, i).applyMatrix4(M); if (!r) { lo = Math.min(lo, _a.y); continue; } if (_a.y < lo + 0.0035) { S[2] = Math.min(S[2], _a.x); S[4] = Math.max(S[4], _a.x); } S[6] = Math.max(S[6], _a.x); }
    S[3] = S[5] = lo; S[7] = 9; for (let i = 0; i < J.count; i++) if (J.getX(i) === b && W.getX(i) >= 0.9 && _a.fromBufferAttribute(g.position, i).applyMatrix4(M).x > S[6] - 0.012) S[7] = Math.min(S[7], _a.y); S[1] = -this.ank - lo; return S;
  }
  foot(p, s, x, y, z, pitch = 0, yaw = 0, toe = 0) { const i = FT + s * 6; p[i] = x; p[i + 1] = y; p[i + 2] = (s ? 1 : -1) * z; p[i + 3] = pitch; p[i + 4] = (s ? -1 : 1) * yaw; p[i + 5] = toe; }
  // space 0: from the shoulder, turning with the chest; 1: from the point between the feet
  hand(p, s, x, y, z, space, px, py, pz, fist = 0.3) { const i = HA + s * 16, m = s ? 1 : -1; p[i] = x; p[i + 1] = y; p[i + 2] = m * z; p[i + 3] = space; p[i + 4] = px; p[i + 5] = py; p[i + 6] = m * pz; p[i + 7] = 0; p[i + 14] = fist; }
  palm(p, s, fx, fy, fz, bx, by, bz, k = 1) { const i = HA + s * 16, m = s ? 1 : -1; p[i + 7] = k; p[i + 8] = fx; p[i + 9] = fy; p[i + 10] = m * fz; p[i + 11] = bx; p[i + 12] = by; p[i + 13] = m * bz; }
  set(p, i, a, b, c) { p[i] = a; p[i + 1] = b; p[i + 2] = c; }

  // Standing, relaxed: what every other pose starts from
  rest(p, w = 0.13) { p.fill(0); this.lying = false; this.ground[0] = this.ground[1] = 1; const b = Math.sin(this.time * 1.7) * 0.5 + 0.5; this.set(p, HX, 0, this.h0 - 0.012 - 0.006 * b, 0); this.foot(p, L, -0.02, this.ank, w, 0, 0.16); this.foot(p, R, -0.02, this.ank, w, 0, 0.16); for (const s of [L, R]) this.hand(p, s, 0.06, -0.43, 0.13, 0, -1, 0, 0.35); p[SQ] = 0.006 * b; p[SP] = 0.01 * b; }

  // Running: dist = way so far, v = speed. Feet stand still on the ground while they carry him.
  run(p, v, ph, k = 1) {
    const per = 1 / this.cadence(v), way = v * per / this.size, duty = clamp(Math.min(0.40 + 0.055 * v, 0.72) * k / Math.max(0.4, way), 0.24, 0.62), reach = duty * way; if (!this.gaitLast) { const back = this.pl[0].fx <= this.pl[1].fx ? 0 : 0.5; ph = this.step = frac(duty * 0.5 + back); } const rest = this.h0 - 0.055 - 0.02 * S01(3, 9, v), fast = S01(2, 8, v), lean = 0.10 + 0.16 * fast, c = Math.cos(TAU * ph), s1 = Math.sin(TAU * ph);
    p.fill(0); this.lying = false; this.gait = 1; const bob = 0.030 + 0.016 * fast; this.set(p, HX, 0.02, rest - bob * Math.cos(2 * TAU * (ph - duty / 2)) + 0.02 * fast, 0.018 * Math.cos(TAU * (ph - duty / 2)) * -1); this.set(p, HP, lean * 0.55, 0.24 * c, 0.075 * Math.cos(TAU * (ph - duty / 2))); this.set(p, SP, lean * 0.75, -0.46 * c, -0.10 * Math.cos(TAU * (ph - duty / 2)));
    for (const s of [L, R]) { const q = frac(ph + s * 0.5); this._step(p, s, q, duty, reach, fast); const a = Math.cos(TAU * (q - 0.02)), f = 0.5 - 0.5 * a, [x, y, z, px, py, pz] = this.swing(f); this.hand(p, s, x, y, z, 0, px, py, pz, 0.92); }
    this.set(p, HD, 0.02 - 0.04 * Math.cos(2 * TAU * (ph - duty / 2)), -0.05 * c, 0.05 * s1); p[SQ] = 0.016 * Math.cos(2 * TAU * (ph - duty / 2 - 0.25)); p[JAW] = 0.35 + 0.35 * Math.sin(2 * TAU * ph); p[BROW] = 1; p[SH] = p[SH + 1] = 0.02 * Math.cos(2 * TAU * (ph - duty / 2));
  }
  // An arm on its way from behind (f = 0) to the front (1): the hand from the shoulder, and where the elbow points
  swing(f) { return [lerp(-0.20, 0.31, f), lerp(-0.27, -0.06, f * f) - 0.09 * Math.sin(PI * f), lerp(0.20, 0.02, f), lerp(-0.7, -0.45, f), lerp(0.15, -0.9, f), lerp(0.75, 0.55, f)]; }
  cadence(v) { return 1.55 + 0.27 * v - 0.004 * v * v; }
  // One foot: heel first, flat, off over the toes; then it swings forwards and comes down as fast as the ground runs backwards
  _step(p, s, q, duty, d, fast) {
    const i = FT + s * 6, w = 0.085, off = -0.055, A0 = -0.24, A1 = 0.95, T1 = -0.52, S = this.sole; let x, y, a, toe;
    if (q < duty) { const u = q / duty; a = A0 * (1 - S01(0, 0.22, u)) + A1 * S01(0.55, 1, u); toe = T1 * S01(0.55, 1, u); roll(S, a, toe); x = off + d * (0.5 - u) + RL.x; y = RL.y; }
    else {
      const u = (q - duty) / (1 - duty), m = d * (1 - duty) / duty * 0.72, u2 = u * u, u3 = u2 * u; roll(S, A1, T1); const x1 = off - d / 2 + RL.x, y1 = RL.y; roll(S, A0, 0); const x0 = off + d / 2 + RL.x, y0 = RL.y;
      x = x1 * (2 * u3 - 3 * u2 + 1) + x0 * (3 * u2 - 2 * u3) - m * (0.6 * (u3 - 2 * u2 + u) + u3 - u2); a = lerp(A1, A0, S01(0.45, 1, u)) + 0.75 * hill(0, 0.3, 0.3, 0.8, u); y = lerp(y1, y0, u) + (0.19 + 0.15 * fast) * Math.sin(PI * Math.pow(u, 0.74)); toe = lerp(T1, -0.24, S01(0, 0.3, u)) * (1 - S01(0.72, 0.98, u));
    }
    p[i] = x; p[i + 1] = y; p[i + 2] = (s ? 1 : -1) * w; p[i + 3] = a; p[i + 4] = (s ? -1 : 1) * 0.12; p[i + 5] = toe; this.ground[s] = q < duty ? 1 : 0;
  }
  // A fist shaken at the rider with arm s; k: how far it is up
  shake(p, s, t, k, reach = 1, up = 0.27) { const w = Math.sin(t * 15), i = HA + s * 16, x = 0.24 * reach + 0.05 * w, y = up + 0.045 * w, z = 0.205; mix7(p, i, k, x, y, (s ? 1 : -1) * z, 0, -0.1, -0.7, (s ? 1 : -1) * 0.8); p[i + 14] = lerp(p[i + 14], 1, k); p[SH + s] = lerp(p[SH + s], 0.045, k); }

  update(dt, o, world, lead) {
    const t = o.t, mode = o.mode, p = this.p; this.time += dt; if (mode !== this.mode || (this.lt !== undefined && t < this.lt - 0.2)) { this.enter(mode, o); this.mode = mode; } this.lt = t;
    const v = this.sp = Math.hypot(o.v || 0, o.vz || 0); this.capUp = 0; this.step = frac(this.step + dt * this.cadence(Math.max(v, 0.6)));
    this.gait = 0; this[MODES.has(mode) && this[mode] ? mode : 'idle'](p, t, v, dt, o); this.blend(dt, N, FT, HA);
    this.solve(p, dt, o, world); this.last = this.last || new Float32Array(N); this.last.set(p);
  }
  enter(mode, o) {
    this.kindOf = undefined; if (this.last && this.mode) this.from(FADE[mode] ?? 0.16); else this.mix = 1;
    if (mode === 'sit' || mode === 'start' || mode === 'idle' || (!this.mode && mode !== 'throw')) { this.has[0] = this.has[1] = 1; }
    if (mode === 'throw') { this.held = this.has[1] ? 1 : this.has[0] ? 0 : 1; if (!this.has[this.held]) this.has[0] = this.has[1] = 1; } else if (this.mode === 'throw') { this.has[this.held] = 0; this.held = -1; }
    if (mode === 'sit' || (mode === 'start' && this.mode !== 'sit')) { this.stool = 1; this.anchor(o); } this.prop.set(NaN, 0, 0);
  }
  // Which way: hunters turn into their way, on the stool towards the street; standing people look at the rider who comes
  facing(o, dt) { if (o.mode === 'ride') return (this.fy = o.yaw || 0); if (o.yaw !== undefined && this.id !== 'hunter') return o.yaw + (this.front || 0); const w = this.way(o), to = o.mode === 'sit' ? (o.z > 0 ? 0.9 : -0.9) : w; return (this.fy = this.seen ? this.veer(this.fy ?? to, to, dt, 7) : to); }
  anchor(o) { this.sx = o.x; this.sy = o.y; this.sz = o.z; this.syaw = o.mode === 'sit' || this.id === 'hunter' ? (o.z > 0 ? 0.9 : -0.9) : (o.yaw || 0) + (this.front || 0); }

  // No arm goes through the clothes of the body. The trunk is a row of ovals from the hips to the shoulders (girth: b its bone, h height above the hips, w half width, x middle and a half depth);
  // elbow, forearm, wrist and fingers that would lie inside are pushed out of it, softly. out(): the way out for the point X of radius r
  out(X, r, to) {
    const R = this.girth, n = R.length - 1; let j = 0, t = 0; to.set(0, 0, 0); for (; j < n; j++) { _s1.copy(R[j + 1].c).sub(R[j].c); t = _s0.copy(X).sub(R[j].c).dot(_s1) / _s1.lengthSq(); if (t < 1 || j === n - 1) break; }
    const A = R[j], B = R[j + 1], k = (j ? 1 : S01(-0.7, -0.3, t)) * (j < n - 1 ? 1 : S01(1.3, 1, t)); if (k <= 0) return to; const f = clamp(t, 0, 1), q = _r.copy(this.G.hips).slerp(this.G.chest, clamp((lerp(A.h, B.h, f) - R[0].h) / (R[n].h - R[0].h), 0, 1)); _s0.copy(X).sub(_s2.copy(A.c).lerp(B.c, t));
    _s1.set(1, 0, 0).applyQuaternion(q); _s2.set(0, 0, 1).applyQuaternion(q); const x = _s0.dot(_s1) - lerp(A.x, B.x, f), z = _s0.dot(_s2), e = Math.hypot(x / (lerp(A.a, B.a, f) + r), z / (lerp(A.w, B.w, f) + r)); if (e > 1.12 || e < 0.05) return to;
    const g = k * ((e < 0.88 ? 1 : 1 + (e - 0.88) ** 2 / 0.48) / e - 1); return to.addScaledVector(_s1, x * g).addScaledVector(_s2, z * g);
  }
  aside(A, to, pole, s, p, i) {
    const P = this.P, w = _t0, e = _t1, x = _t2, g = this.grip['LR'[s]], open = 1 - S01(0.30, 0.72, p[i + 14]), more = (r, k = 1) => { if (this.out(x, r, e).multiplyScalar(k).lengthSq() > w.lengthSq()) w.copy(e); }; for (let n = 0; n < 5; n++) {
      const a = P[A.a], b = P[A.b], c = P[A.c], h = this.palmOf(_r2, s, p, i, this.G[A.b]); w.set(0, 0, 0); x.copy(c); more(0.045); x.copy(b).lerp(c, 0.55); more(0.056, 1.25); x.copy(g[0]).multiplyScalar(0.075).addScaledVector(g[1], -0.022).applyQuaternion(h).add(c); more(0.052); if (open > 0) { x.copy(g[0]).multiplyScalar(0.155).addScaledVector(g[1], -0.03).applyQuaternion(h).add(c); more(0.030, open); }
      this.out(b, 0.070, e); if (w.lengthSq() + e.lengthSq() < 3e-6) return; to.add(w).addScaledVector(e, 0.5); pole.copy(b).add(e).addScaledVector(w, 0.5).sub(a); this.reach(A, to, pole); }
  }
  // How a hand is turned: in line with the forearm f, or as palm() wants it
  palmOf(h, s, p, i, f) { const c = 'LR'[s], k = p[i + 7]; h.copy(f).multiply(this.line[c]); if (k > 0.01) { _a.set(p[i + 8], p[i + 9], p[i + 10]).normalize(); _b.set(p[i + 11], p[i + 12], p[i + 13]); _b.addScaledVector(_a, -_a.dot(_b)).normalize(); frame(this.wrist[s], _a, _b).multiply(this.gripI[c]); h.slerp(this.wrist[s], k); } return h; }

  // From the list of numbers to bones
  solve(p, dt, o, world) {
    const { G, P } = this, T = world.track, sc = this.size, yaw = this.yaw = this.facing(o, dt), cy = Math.cos(yaw), sy = Math.sin(yaw);
    // the way down stairs: the body glides, the feet find the steps
    const fresh = !this.seen; this.seen = true; if (fresh) { this.springs = {}; this.hy = undefined; this.askew = 0; this.lift(2); } const ride = o.mode === 'ride'; if (!ride) this.flat = false; const drop = (this.level(this.gr, o.x, o.y, 14, dt, fresh || ride) - o.y) / sc; const F = this.FG || (this.FG = [0, 0]);
    // lying or sitting on a slope or on stairs: the whole figure turns with the ground
    const lk = this.lk = this.lying ? damp(this.lk || 0, 1, 14, dt) : fresh ? 0 : damp(this.lk || 0, 0, 14, dt); let gy = 0; if (lk > 0.01 && T) { const g1 = clamp(this.floor(T, o.x + 0.7 * cy, o) - o.y, -0.7, 0.7), g0 = clamp(this.floor(T, o.x - 0.7 * cy, o) - o.y, -0.7, 0.7); this.tilt = damp(this.tilt || 0, Math.atan2(g1 - g0, 1.4), 12, dt); gy = (g0 + g1) * 0.5 * lk; }
    for (let s = 0; s < 2; s++) { const i = FT + s * 6; roll(this.sole, p[i + 3], p[i + 5]); const K = this.plant(this.pl[s], p[i] - RL.x, p[i + 2], !this.lying && !this.flat && this.ground[s] > 0.985, o, cy, sy, dt); K.rx = RL.x; this.min[s] = RL.y; const x = K.fx, z = K.fz, wx = o.x + (x * cy + z * sy) * sc; if (T && !this.flat) { const e = this.fy0 = cy * Math.cos(p[i + 4]) - sy * Math.sin(p[i + 4]), f0 = this.floor(T, wx, o), f1 = (this.floor(T, wx + 0.13 * e, o) - f0) / 0.13, f2 = (f0 - this.floor(T, wx - 0.09 * e, o)) / 0.09, to = Math.abs(f1 - f2) < 0.12 ? clamp(Math.atan(f1), -0.45, 0.45) : 0; K.sl = fresh ? to : damp(K.sl || 0, to, 22, dt); } const g = this.flat || !T ? 0 : clamp(this.level(K, wx, this.floor(T, wx, o), K.on ? 40 : 14, dt, fresh) - o.y, -0.42, 0.42) / sc; F[s] = g * (1 - lk); }
    const low = Math.min(F[0], F[1], 0) * 0.55; G.hips; turn(G.hips, p[HP], p[HP + 1], p[HP + 2]); P.hips.set(p[HX], p[HX + 1] + drop + (this.lying ? 0 : low), p[HX + 2]);
    for (const [n, k] of SPINE) { turn(_q, p[SP] * k, p[SP + 1] * k, p[SP + 2] * k); G[n].copy(G.hips).multiply(_q); this.place(n); } P.chest.y += p[SQ]; turn(G.head, p[HD], p[HD + 1], p[HD + 2]); G.neck.copy(G.chest).slerp(G.head, 0.5); this.place('neck'); this.place('head');
    // belly, cap and cloths follow late
    const hy = P.hips.y, ay = this.hy === undefined || dt <= 0 ? 0 : clamp(((hy - this.hy) / dt - (this.hv || 0)) / dt, -60, 60); if (dt > 0) { this.hv = this.hy === undefined ? 0 : (hy - this.hy) / dt; this.hy = hy; } const v = o.v || 0;
    let cap; const by = clamp(this.spring('belly', 0, -ay * 0.55, 3.4, 0.16, dt), -0.045, 0.045); cap = clamp(this.spring('cap', 0, -ay * 0.5, 5, 0.25, dt), -0.02, 0.022) + (this.capUp || 0) * 1; if (this.noCap) cap = 0;
    G.belly.copy(G.spine1).multiply(turn(_q, -by * 2.6 + p[BELLY], 0, p[HP + 1] * -0.25)); this.place('belly'); P.belly.y += by; P.belly.x += Math.abs(by) * 0.2; this.askew = damp(this.askew || 0, this.slid || 0, 18, dt); this.slid = 0; G.cap.copy(G.head).multiply(turn(_q, -cap * 4 + 0.10 * this.askew, 0.25 * this.askew, 0.20 * this.askew)); this.place('cap'); if (this.free.cap === undefined) this.free.cap = 1; P.cap.addScaledVector(_v.set(0, 1, 0).applyQuaternion(G.head), Math.max(0, cap)); G.jaw.copy(G.head).multiply(turn(_q, 0.20 * p[JAW] - 0.10, 0, 0)); this.place('jaw');
    for (let s = 0; s < 2; s++) { const n = 'brow' + 'LR'[s]; G[n].copy(G.head).multiply(turn(_q, 0, 0, (s ? -1 : 1) * 0.16 * p[BROW])); this.place(n); P[n].y -= 0.006 * p[BROW]; this.free[n] = 1; }
    this.face(p, dt);
    if (this.bone.cloth) { const wind = -clamp(v * 0.055, 0, 0.5), f = v > 1 ? Math.sin(this.time * 17) * 0.10 : 0, a = this.spring('cloth', wind + f, -ay * 0.10, 2.2, 0.22, dt), b = this.spring('cloth2', a * 1.25 + f * 1.6, 0, 3.0, 0.2, dt), sw = p[HP + 1] * 0.6; turn(G.cloth, -a * -1, sw, 0); this.place('cloth'); turn(G.cloth2, b, sw * 1.4, 0); this.place('cloth2'); }
    // arms
    if (this.girth) for (const r of this.girth) r.c.copy(r.o).applyQuaternion(G[r.b]).add(P[r.b]);
    for (let s = 0; s < 2; s++) {
      const c = 'LR'[s], i = HA + s * 16, m = s ? 1 : -1, A = this.limb['A' + c], w = p[i + 3]; const up = clamp(p[i + 1] + 0.1, 0, 0.4) * (1 - w); G['clav' + c].copy(G.chest).multiply(turn(_q, 0, -m * 0.2 * clamp(p[i], -0.3, 0.4) * (1 - w) * -1, -m * (up * 1.1 + p[SH + s] * 4))); this.place('clav' + c); this.place(A.a); G[A.a].copy(G.chest);
      const to = _c.set(p[i], p[i + 1], p[i + 2]).applyQuaternion(G.chest).add(P[A.a]); to.lerp(_d.set(p[i], p[i + 1], p[i + 2]), w); const pole = _e.set(p[i + 4], p[i + 5], p[i + 6]).applyQuaternion(G.chest); this.hold.copy(to); this.steady(A, this.hold, this.propV.copy(pole), fresh ? 0 : dt); this.reach(A, this.hold, this.propV); if (this.girth) this.aside(A, this.hold, this.propV, s, p, i);
      // The shoulder of the shirt: half the swing of the arm at the seam, then the whole; the turn of the arm about itself comes in little by little down to the elbow (all at the shoulder it wrings the cloth)
      if (G['shol' + c]) { _q.copy(G.chest).invert(); _a.copy(P[A.b]).sub(P[A.a]).normalize().applyQuaternion(_q); _r.setFromUnitVectors(A.dir, _a); G['arm' + c].copy(G.chest).multiply(_r); G['shol' + c].copy(G.chest).slerp(G['arm' + c], 0.5); G['turn' + c].copy(G['arm' + c]).slerp(G[A.a], 0.5); for (const n of ['shol', 'arm', 'turn']) this.place(n + c); }
      const h = this.palmOf(G['hand' + c], s, p, i, G[A.b]);
      // Fingers: two bones close them half way, then the shape of a real fist takes over
      const F = this.fists[s], fist = F < 0 ? 0 : S01(0.30, 0.72, p[i + 14]), e = 1 - fist; if (F >= 0) this.mesh.morphTargetInfluences[F] = fist;
      const f = p[i + 14], ax = _a.copy(this.grip[c][0]).cross(this.grip[c][1]).normalize().applyQuaternion(h); _q.setFromAxisAngle(ax, -(f * 1.45 - 0.18) * e); G['fin' + c].copy(_q).multiply(h); this.place('fin' + c); _q.setFromAxisAngle(ax, -(f * 2.9 - 0.25) * e); G['tip' + c].copy(_q).multiply(h); this.place('tip' + c); _b.copy(this.grip[c][0]).applyQuaternion(h); _q.setFromAxisAngle(_b, -m * 0.75 * f * e); G['thumb' + c].copy(_q).multiply(h); this.place('thumb' + c);
    }
    // legs
    for (let s = 0; s < 2; s++) {
      const c = 'LR'[s], i = FT + s * 6, F_ = this.limb['F' + c]; this.place(F_.a); turn(G['foot' + c], p[i + 3] - (this.pl[s].sl || 0) * (1 - lk), p[i + 4], 0); _c.set(1, p[62] || 0, 0).applyQuaternion(turn(_q, 0, p[i + 4] + p[HP + 1] * 0.5 + (s ? -1 : 1) * (p[63] || 0), 0)); const K = this.pl[s]; const hh = Math.max(p[i + 1] + K.up, this.min[s]), sl_ = (K.sl || 0) * (1 - lk); this.hold.set(K.fx + K.rx - hh * Math.sin(sl_), hh * Math.cos(sl_) + K.rx * Math.sin(sl_) + F[s], K.fz); if (!p[62] && !this.lying && o.mode !== 'trip') this.fold(F_, this.hold, _c); this.reach(F_, this.hold, this.propV.copy(_c)); G['toe' + c].copy(G['foot' + c]).multiply(turn(_q, p[i + 5] * 1.6, 0, 0)); this.place('toe' + c); G['flap' + c].copy(G['shin' + c]).multiply(turn(_q, this.spring('flap' + c, 0, 0, 3, 0.2, dt), 0, 0)); this.place('flap' + c);
      const sl = 'slip' + c; G[sl].copy(G['foot' + c]).multiply(turn(_q, p[i + 5], 0, 0)); this.place(sl); const k = this.has[s] || this.held === s ? 1 : 0.0001; this.bone[sl].scale.setScalar(k);
      // contact: darkness below each foot
      const fx = P['foot' + c].x + 0.05 /* the middle of the sole, before the ankle */, wx = o.x + (fx * cy + P['foot' + c].z * sy) * sc, wz = o.z + (P['foot' + c].z * cy - fx * sy) * sc, hgt = Math.max(0, (P['foot' + c].y - F[s] - this.ank) * sc); this.feet[s].set(wx, o.y + F[s] * sc, wz); this.dark[s] = 0.62 / (1 + 14 * hgt);
    }
    this.props(p, o, dt, yaw); this.root.position.set(o.x, o.y + gy, o.z); if (o.mode === 'ride') this.root.rotation.set(o.lean || 0, yaw, o.pitch || 0, 'YZX'); else this.root.rotation.set(0, yaw, (this.tilt || 0) * lk, 'YZX'); this.write(); this.focus.set(P.spine1.x, P.spine1.y * 0.9, P.spine1.z).multiplyScalar(sc).applyAxisAngle(_v.set(0, 1, 0), yaw).add(this.root.position); this.root.updateMatrixWorld(true);
  }
  // The face: five faces lie in the file (shout, laugh, frown, brows up, lids closed) and are mixed from what mouth and brows do. Nobody stares: the eyes jump to something else now and then
  // and hold it while the head goes on, and the lids fall for a blink
  face(p, dt) {
    const E = this.eyes, F = this.mimic, I = this.mesh.morphTargetInfluences, G = this.G, T = this.time, j = clamp(p[JAW], 0, 1), g = clamp(p[GLAD], 0, 1), b = p[BROW], dn = clamp(b, 0, 1.3) * 0.8 * (1 - 0.6 * g);
    if (T > E.next || E.next > T + 4) { E.next = T + 0.5 + 1.9 * Math.random(); E.tx = (Math.random() - 0.5) * (Math.random() < 0.25 ? 0.44 : 0.12); E.ty = (Math.random() - 0.5) * 0.18; if (Math.random() < 0.3) E.wink = 0; }
    E.wink -= dt; if (E.wink <= 0) { E.wink = 1.8 + 3 * Math.random(); E.lid = 0; } E.lid += dt; const lid = E.lid < 0.06 ? E.lid / 0.06 : Math.max(0, 1 - (E.lid - 0.06) / 0.12), k = dt > 0 ? 1 - Math.exp(-45 * dt) : 1; E.x += (E.tx - E.x) * k; E.y += (E.ty - E.y) * k;
    if (G.eyeL) { turn(_q, E.y, E.x, 0); G.eyeL.copy(G.head).multiply(_q); G.eyeR.copy(G.eyeL); this.place('eyeL'); this.place('eyeR'); }
    if (!I || F[0] < 0) return; I[F[0]] = j * (1 - g); I[F[1]] = g * (0.40 + 0.60 * j); I[F[2]] = dn; I[F[3]] = clamp(-b, 0, 1) + 0.30 * j * (1 - Math.min(1, dn)); I[F[4]] = lid * (1 - 0.35 * g);
  }
  // Slipper in the hand, stool and tea glass
  props(p, o, dt, yaw) {
    const { P, G } = this, t = o.t; if (this.held >= 0) {
      const s = this.held, n = 'slip' + 'LR'[s], pick = this.pick ?? 0.30; if (t >= pick) { const k = S01(pick, pick + 0.05, t), h = 'hand' + 'LR'[this.arm ?? 1], g = this.grip['LR'[this.arm ?? 1]]; _a.copy(g[0]).applyQuaternion(G[h]); _b.copy(g[1]).applyQuaternion(G[h]); _c.crossVectors(_a, _b).multiplyScalar((this.arm ?? 1) ? 1 : -1);      // held by the heel, the sole towards the target
        this.hold.copy(P[h]).addScaledVector(_a, 0.095).addScaledVector(_b, -0.035).addScaledVector(_c, 0.13); P[n].lerp(this.hold, k); frame(_q, _d.copy(_c), _e.copy(_a)); frame(_r, _v.set(1, 0, 0), _a.set(0, 1, 0)); _q.multiply(_r.invert()); G[n].slerp(_q, k); }
      if (t >= RELEASE && this.mode === 'throw') { this.bone[n].scale.setScalar(0.0001); this.has[s] = 0; }
    }
    if (!this.bone.stool) return; const st = this.stool, i = 1 / this.size; if (st && Math.abs(o.x - this.sx) > 14) this.stool = 0; const on = this.stool ? 1 : 0.0001; this.bone.stool.scale.setScalar(on); let tip = 0; if (this.mode !== 'sit') { this.fall = Math.min(1, (this.fall || 0) + dt / 0.42); const f = this.fall; tip = f < 1 ? 1.571 * f * f : 1.571; } else this.fall = 0;
    _d.set(this.sx - o.x, this.sy - o.y, this.sz - o.z).applyAxisAngle(_v.set(0, 1, 0), -yaw).multiplyScalar(i); const e = 0.165; turn(G.stool, -tip, this.syaw - yaw, 0); P.stool.copy(_d); const kick = -0.62 * S01(0, 1.571, tip), dy = this.syaw - yaw; P.stool.x += -e + e * Math.cos(tip) + kick * Math.cos(dy); P.stool.z -= kick * Math.sin(dy); P.stool.y += e * Math.sin(tip);
    const b = this.bone.glass; if (this.mode === 'sit') { b.scale.setScalar(1); const h = 'handR', g = this.grip.R; this.sip = S01(0.55, 0.8, p[HA + 16 + 15]); _a.copy(g[0]).applyQuaternion(G[h]); _b.copy(g[1]).applyQuaternion(G[h]); P.glass.copy(P[h]).addScaledVector(_a, 0.075).addScaledVector(_b, -0.055); P.glass.y += 0.012; turn(G.glass, -0.75 * this.sip, 0, 0); this.prop.set(NaN, 0, 0); this.gx = o.x; this.gy = 0; }
    else if (this.stool && !this.gone) { if (Number.isNaN(this.prop.x)) { this.prop.copy(P.glass); this.wx = o.x; this.vel = this.vel || V(); this.vel.set(1.7, 2.9, 1.5); this.spinG = 0; } this.vel.y -= 9.8 * dt; this.prop.addScaledVector(this.vel, dt); if (this.prop.y < 0.05) { this.prop.y = 0.05; if (this.vel.y < -1) this.vel.set(this.vel.x * 0.3, -this.vel.y * 0.28, this.vel.z * 0.3); else this.vel.set(0, 0, 0); } else this.spinG += dt * 9; P.glass.copy(this.prop); P.glass.x += (this.wx - o.x) * i; turn(G.glass, -Math.min(this.spinG, 1.5), 0.4, 0); b.scale.setScalar(1); } else b.scale.setScalar(0.0001);
  }
}
const MODES = new Set(['sit', 'start', 'run', 'throw', 'trip', 'stop', 'catch', 'idle', 'fist', 'ride']);
const SPINE = [['spine1', 0.34], ['spine2', 0.68], ['chest', 1]], FADE = { start: 0.12, run: 0.16, throw: 0.10, trip: 0.10, stop: 0.22, catch: 0.14, fist: 0.18, idle: 0.25, sit: 0.2 };

// ---------------------------------------------------------------------------------------------------- Dayı
class Dayi extends Person {
  init() { super.init(); const A = this.at; this.girth = [['hips', -0.05, 0.224, 0.050, 0.216], ['spine1', 0.10, 0.226, 0.083, 0.224], ['spine2', 0.24, 0.214, 0.068, 0.182], ['chest', 0.38, 0.172, 0.042, 0.150]].map(([b, h, w, x, a]) => ({ b, h, w, x, a, c: V(), o: V(A.hips.x - A[b].x, A.hips.y + h - A[b].y, 0) })); }
  // His elbows go wide: there is a belly between them
  swing(f) { return [lerp(-0.17, 0.27, f), lerp(-0.23, -0.07, f * f) - 0.07 * Math.sin(PI * f), lerp(0.21, 0.09, f), lerp(-0.7, -0.35, f), lerp(0.10, -0.55, f), 1.0]; }
  // On his stool, a glass of tea in the hand: sips, looks after the people, taps with a foot
  sit(p, t) {
    const T = this.time, b = Math.sin(T * 1.6), c = frac(T / 7.5), sip = hill(0.50, 0.60, 0.70, 0.80, c), look = Math.sin(T * 0.55) * 0.35 + 0.18 * Math.sin(T * 1.3), tap = Math.max(0, Math.sin(T * 7)) * hill(0.02, 0.06, 0.34, 0.40, c);
    p.fill(0); this.stool = 1; this.gone = 0; this.ground[0] = this.ground[1] = 1; this.set(p, HX, 0.0, 0.49 + 0.002 * b, 0); this.set(p, HP, -0.10, 0, 0); this.set(p, SP, 0.14 + 0.012 * b - 0.10 * sip, 0.06 * look, 0); this.set(p, HD, 0.02 - 0.22 * sip, look * (1 - sip), 0.04 * Math.sin(T * 0.7)); this.foot(p, L, 0.36, this.ank, 0.17, 0, 0.30); this.foot(p, R, 0.33, this.ank + 0.02 * tap, 0.18, -0.28 * tap, 0.30); p[63] = 0.30;
    this.hand(p, L, 0.27, 0.565, 0.20, 1, -0.8, 0.1, 0.9, 0.22); this.palm(p, L, 0.75, -0.62, 0.05, 0.62, 0.78, 0.1, 0.9);
    const y = lerp(0.74, 0.985, sip), x = lerp(0.36, 0.265, sip), z = lerp(0.12, 0.10, sip); this.hand(p, R, x, y, z, 1, -0.4, -0.5, 0.9, 0.72); this.palm(p, R, 0.55, 0.10 + 0.25 * sip, -0.82, 0.8, 0.0, 0.55, 1); p[HA + 16 + 15] = sip; const ha = hill(0.84, 0.88, 0.95, 1.0, c); p[SQ] = 0.004 * b + 0.005 * ha * Math.sin(T * 21); p[GLAD] = (0.45 + 0.55 * ha) * (1 - sip); p[JAW] = 0.75 * ha * (0.7 + 0.3 * Math.sin(T * 21)); p[HD] -= 0.10 * ha; p[BROW] = -0.3 * sip - 0.4 * ha;
  }
  // Sees the rider: jumps off the stool, both arms up, lands and shakes his fist
  start(p, t, v) {
    const cross = t > 0.67 && v > 0.8; this.turnTo(cross ? 1 : 2, 0.16);
    const c = hill(0, 0.13, 0.15, 0.27, t), u = clamp((t - 0.22) / 0.44, 0, 1), up = 4 * u * (1 - u), fly = hill(0.15, 0.36, 0.52, 0.70, t), land = hill(0.64, 0.71, 0.74, 0.94, t), an = S01(0.66, 0.90, t), air = u > 0.02 && u < 0.98;
    this.rest(p, 0.15); this.gone = 0; p[HX + 1] = lerp(0.49, this.h0 - 0.03, S01(0.11, 0.31, t)) - 0.05 * c - 0.12 * land + 0.25 * up; p[HX] = 0.16 * S01(0.1, 0.5, t); p[HP] = 0.28 * c + 0.05 * fly + 0.16 * an; p[SP] = 0.35 * c - 0.18 * fly + 0.12 * an + 0.18 * land; p[HD] = -0.12 * fly + 0.02; p[SQ] = 0.03 * up - 0.03 * land; p[JAW] = 1; p[BROW] = 1.2;
    for (const s of [L, R]) { const x = lerp(0.34, 0.20 + (s ? -0.10 : 0.14), S01(0.18, 0.60, t)); this.foot(p, s, x, this.ank + 0.25 * up + (s ? 0.05 : 0.13) * fly * up, 0.16, 0.65 * fly * up, 0.25, -0.3 * up); const i = HA + s * 16; this.hand(p, s, lerp(0.22, 0.10, fly), lerp(-0.25, 0.40, fly), lerp(0.10, 0.20, fly), 0, -0.5, -0.4, 0.9, 0.15); }
    p[63] = 0.35 * fly; this.ground[0] = this.ground[1] = air ? 0 : 1; if (an > 0) { this.shake(p, R, t, an); mix7(p, HA, an, 0.05, -0.30, -0.18, 0, -0.6, 0.0, -1); p[HA + 14] = lerp(p[HA + 14], 0.7, an); }
    if (cross) { this.old.set(p); this.go?.fill(0); super.run(p, v, this.step, 0.9); this.shake(p, R, t, 1); p[JAW] = 1; p[BROW] = 1.2; }      // off at once: the knees still take the landing while the legs begin to run
  }
  // Now and then the left fist swings above his head, now and then the right one goes up in front of him while he runs
  run(p, t, v) { super.run(p, v, this.step); const c = frac(t / 4.6), k = hill(0.40, 0.47, 0.68, 0.76, c), h = hill(0.10, 0.16, 0.27, 0.34, c) * (v > 5 ? 1 : 0); if (h > 0) this.wave(p, L, t, h);
    if (k > 0) { this.shake(p, R, t, k); p[SP + 1] *= 1 - 0.4 * k; p[JAW] = lerp(p[JAW], 1, k); } }
  // The fist high up behind the head, clear of the cap, the wrist straight
  wave(p, s, t, k) { const w = Math.sin(t * 13), i = HA + s * 16, m = s ? 1 : -1; mix7(p, i, k, -0.04 + 0.07 * w, 0.40 - 0.02 * w, m * 0.20, 0, -0.35, -0.25, m); p[i + 14] = lerp(p[i + 14], 1, k); p[SH + s] = lerp(p[SH + s], 0.05, k); p[SP + 1] *= 1 - 0.5 * k; p[SP + 2] -= m * 0.05 * k; p[JAW] = lerp(p[JAW], 1, 0.6 * k); }
  // Off with the slipper on the run: hop on the left foot, the right heel comes to the hand, out and up beside the head, throw; the open hand points after it
  throw(p, t, v) {
    const s = this.held < 0 ? 1 : this.held, o = 1 - s; super.run(p, v, this.step); const lift = hill(0.02, 0.17, 0.22, 0.36, t), wind = S01(0.21, 0.42, t), go = S01(0.50, RELEASE + 0.03, t), done = S01(0.92, 1.10, t), i = FT + s * 6, e = wind * (1 - done), open = S01(RELEASE, RELEASE + 0.07, t) * (1 - done);
    if (lift > 0) this.ground[s] = 0; const hy = this.ank + 0.36; mix7(p, i, lift, -0.24, hy, (s ? 1 : -1) * 0.17, 1.55, 0, 0); p[HP] += 0.16 * lift; p[SP] += 0.10 * lift; p[SP + 1] = lerp(p[SP + 1], 0, Math.max(lift, wind) * (1 - done)); p[SP + 2] += 0.22 * lift * (s ? 1 : -1);
    const j = HA + 16, out = Math.sin(PI * wind);
    if (lift > 0) mix7(p, j, S01(0.02, 0.17, t) * (1 - wind), -0.19, hy + 0.09 + p[HX + 1] - this.h0, 0.29, 1, -0.6, 0.6, 0.9);
    if (e > 0) { mix7(p, j, e, lerp(-0.10, 0.43, go), lerp(0.36, 0.22, go) + 0.16 * Math.sin(PI * go), lerp(0.24, 0.15, go), 0, lerp(-0.3, -0.3, go), lerp(-0.1, -0.5, go), 1); p[j + 2] += 0.13 * out; p[SP] += (-0.20 * (1 - go) + 0.22 * go) * e; p[SP + 1] += (-0.50 * (1 - go) + 0.42 * go) * e; p[HP + 1] *= 1 - 0.6 * e; mix7(p, HA, e, lerp(0.34, -0.06, go), lerp(0.02, -0.24, go), -0.15, 0, -0.4, -0.7, -0.8); p[HA + 14] = lerp(p[HA + 14], 0.35, e); }
    p[j + 14] = lerp(0.88, 0.06, open); if (open > 0) this.palm(p, R, 0.96, 0.10, -0.12, 0.05, 0.75, 0.66, open); p[SH + 1] += 0.03 * e; p[JAW] = 0.3 + 0.7 * go; p[BROW] = 1.3; this.pick = 0.19;
  }
  // Catches his foot, sails through the air, lands on his belly, slides, sits up and shakes his fist
  trip(p, t, v) {
    const st = S01(0, 0.14, t), fly = S01(0.12, 0.42, t), land = S01(0.60, 0.68, t), sit = S01(1.25, 1.85, t), pop = Math.sin(PI * clamp((t - 0.68) / 0.24, 0, 1)), pop2 = Math.sin(PI * clamp((t - 0.92) / 0.16, 0, 1)), arc = Math.sin(PI * clamp((t - 0.16) / 0.50, 0, 1)), mill = t * 17, H0 = this.h0;
    this.rest(p, 0.12); this.lying = t > 0.4; this.slid = S01(0.62, 0.72, t); this.capUp = 0.085 * Math.sin(PI * clamp((t - 0.62) / 0.42, 0, 1)); const down = fly * (1 - sit), lieY = 0.165; p[HX] = 0.30 * fly - 0.05 * sit; p[HX + 1] = lerp(lerp(H0 - 0.07 * st, lieY, S01(0.30, 0.64, t)) + 0.16 * arc, 0.165, sit) + 0.10 * pop + 0.03 * pop2 + 0.10 * hill(1.3, 1.5, 1.55, 1.75, t); p[HP] = lerp(0.35 * st + (1.50 - 0.35) * fly - 0.10 * land, -0.30, sit); p[SP] = lerp(-0.42 * fly + 0.12 * land, 0.40, sit) - 0.12 * pop; p[HD] = lerp(0.55 * fly - 0.10 * land + 0.30 * pop, 0.0, sit); p[HP + 1] = 0.5 * hill(1.25, 1.5, 1.6, 1.85, t); p[SQ] = -0.03 * hill(0.62, 0.68, 0.70, 0.80, t); p[BELLY] = 0.25 * pop;
    const kick = Math.sin(t * 22) * 0.10 * hill(0.15, 0.3, 0.55, 0.66, t);
    for (const s of [L, R]) { const m = s ? 1 : -1, wave = 0.05 * Math.sin(t * 9 + s * 2) * hill(0.75, 0.9, 1.1, 1.25, t); let x = lerp((s ? 0.18 : -0.22) * st, -0.36, fly), y = lerp(this.ank + (s ? 0.10 : 0.02) * st, lieY + 0.06 + 0.26 * arc + 0.02 * land + 0.22 * pop + wave, fly) + m * kick; x = lerp(x, 0.80 + 0.05 * s, sit); y = lerp(y, 0.09 + 0.02 * Math.sin(t * 7 + s), sit); const pi = lerp(lerp(0.2 * st, 2.35, fly), -1.05, sit); this.foot(p, s, x, y, lerp(0.13, 0.20, sit), pi, 0.30, 0);
      // arms: windmills, then stretched forwards, then up on one hand
      const a = mill + s * PI, wm = hill(0, 0.08, 0.30, 0.5, t), fw = S01(0.30, 0.50, t); this.hand(p, s, lerp(lerp(0.05, 0.34 * Math.cos(a), wm), 0.20, fw), lerp(lerp(-0.4, 0.12 + 0.34 * Math.sin(a), wm), 0.38, fw), 0.20, 0, -0.4, -0.2, 1, 0.1); }
    if (t > 1.2) { const i = HA, k = S01(1.2, 1.6, t); mix7(p, i, k, -0.20, 0.075, -0.27, 1, -1, 0.3, -0.5); this.palm(p, L, -0.7, -0.35, 0.5, -0.4, 0.9, 0, S01(1.3, 1.6, t)); this.shake(p, R, t, S01(1.65, 1.95, t)); if (t < 1.95) p[HA + 16] *= 1 - 0.3 * hill(1.2, 1.5, 1.6, 1.9, t); }
    p[62] = 0; p[63] = 0.45 * sit; p[JAW] = 0.9; p[BROW] = lerp(-0.8, 1.2, sit); this.ground[0] = this.ground[1] = 0;
    if (sit > 0.5) { const w = Math.sin(t * 15) * (sit * 2 - 1); p[SP] += 0.045 * w; p[HX + 1] += 0.012 * Math.max(0, w); p[HD] -= 0.06 * w; p[JAW] = 0.55 + 0.45 * Math.sin(t * 9); }                 // scolds with the whole body, the cap over one ear
    // a last shake of the head
    p[HD + 1] = 0.35 * Math.sin((t - 0.95) * 16) * hill(0.95, 1.0, 1.15, 1.3, t);
  }
  // Out of breath: hands on the knees, heaving; then straight again, one hand on the hip, and the fist
  stop(p, t, v) {
    const go = v > 1.1; this.turnTo(go ? 1 : 2, 0.30); if (go) { super.run(p, v, this.step, 0.8); p[HP] -= 0.25 * S01(0, 0.3, t); return; }
    const c = t < 3.0 ? 0 : S01(3.0, 3.5, t) * 1, b = S01(0.05, 0.42, t) * (1 - c), h = Math.sin(t * 8.4), h2 = 0.5 + 0.5 * h; this.rest(p, 0.17);
    if (b > 0) { p[HX] = -0.13 * b; p[HX + 1] -= (0.125 - 0.014 * h2) * b; p[HP] = 0.62 * b; p[SP] = (0.52 - 0.13 * h2) * b; p[HD] = (0.62 - 0.24 * h2 - 0.5 * hill(1.3, 1.5, 2.0, 2.3, t)) * b; p[SQ] = (0.018 * h) * b; p[SH] = p[SH + 1] = 0.025 * h2 * b; p[63] = 0.25 * b; p[JAW] = 0.4 + 0.6 * h2; p[BROW] = -0.9 * b;
      for (const s of [L, R]) { const i = HA + s * 16, m = s ? 1 : -1, k = b; mix7(p, i, k, 0.178, 0.475, m * 0.192, 1, -0.6, 0.35, m); this.palm(p, s, 0.50, -0.78, -0.38, 0.72, 0.62, 0.10, b); p[i + 14] = lerp(p[i + 14], 0.25, b); } }
    if (c > 0) { p[HP] = -0.04 * c; p[SP] = 0.10 * c + 0.03 * Math.sin(t * 15) * c; p[SP + 1] = 0.14 * c; p[HD] = -0.04; p[BROW] = 1.1 * c; p[JAW] = 0.55 + 0.45 * Math.sin(t * 9); this.shake(p, R, t, c); this.akimbo(p, L, c); }
  }

  akimbo(p, s, k) { const i = HA + s * 16, m = s ? 1 : -1, h = this.h0 + 0.11; mix7(p, i, k, -0.02, h, m * 0.262, 1, -0.55, 0.05, m); this.palm(p, s, 0.80, -0.45, -0.30, 0.20, 0.25, 0.95, 0.9 * k); p[i + 14] = lerp(p[i + 14], 0.9, k); }
  // Got him: both hands on the wheel or the jersey, heels in the ground, leaning back
  catch(p, t, v, dt, o) {
    const g = S01(0, 0.16, t), h = S01(0.16, 0.40, t), T = Math.sin(t * 12.5), tug = h * T, pull = 0.035 * h * T + 0.02 * Math.sin(t * 5); this.rest(p, 0.15); p[HX] = 0.10 * g * (1 - h) - 0.10 * h + pull; p[HX + 1] -= 0.05 * g + 0.10 * h; p[HP] = 0.40 * g * (1 - h) - 0.34 * h; p[HP] -= 0.07 * tug; p[SP] = 0.25 * g * (1 - h) + 0.02 * h - 0.10 * tug; p[SP + 1] = 0.16 * h * Math.sin(t * 6.2); p[HX + 1] -= 0.018 * tug; p[HD] = -0.02 - 0.10 * h + 0.10 * tug; p[HD + 1] = -0.2 * h * Math.sin(t * 6.2); const joy = S01(1.1, 1.6, t) * (0.70 + 0.30 * Math.sin(t * 2.1)); p[JAW] = 1 - 0.35 * joy * (0.5 + 0.5 * Math.sin(t * 19)); p[GLAD] = joy; p[BROW] = lerp(1.3, -0.3, joy);      // first he scolds, then he cannot help laughing
    for (const s of [L, R]) { const m = s ? 1 : -1; this.foot(p, s, lerp(s ? 0.30 : -0.25, s ? 0.36 : 0.22, h) + 0.02 * Math.sin(t * 19 + s * 2), this.ank + 0.02 * h, 0.16, -0.38 * h, 0.16); const i = HA + s * 16; if (o.gx !== undefined) this.hand(p, s, (o.gx - o.x) / this.size, (o.gy - o.y) / this.size, 0.08 + m * (o.gz - o.z) / this.size, 1, -0.3, -0.7, 1.1, 1); else this.hand(p, s, lerp(0.40, 0.44, g), lerp(0.05, -0.04 - 0.05 * h, g), -0.06, 0, -0.3, -0.9, 0.6, S01(0.05, 0.2, t)); }
    this.ground[0] = this.ground[1] = 1;
  }
  idle(p, t) { this.rest(p); this.akimbo(p, L, 1); this.akimbo(p, R, 1); p[HD + 1] = 0.3 * Math.sin(this.time * 0.6); }
  // On his moped: bent over the bars, both hands on the grips (they turn with the wheel), every bump goes through seat, belly and cap. Near his prey one fist goes up.
  // o: steer (to the side, m/s), lean and pitch come from him who drives it (game/modes.js); the moped itself is drawn by render/playset.js
  ride(p, t, v, dt, o) {
    const M = MOPED, k = 1 / this.size, vy = this.oy === undefined || dt <= 0 ? 0 : clamp((o.y - this.oy) / dt, -9, 9), ay = this.oy === undefined || dt <= 0 ? 0 : clamp((vy - (this.ov || 0)) / dt, -90, 90); this.oy = o.y; this.ov = vy; const seat = clamp(this.spring('seat', 0, -ay * 0.26, 2.6, 0.36, dt), -0.045, 0.065), T = this.time, near = clamp(1 - ((o.gap ?? 20) - 2) / 9, 0, 1), tip = this.tip = this.tip === undefined || dt <= 0 ? clamp(o.pitch || 0, -0.6, 0.4) : damp(this.tip, clamp(o.pitch || 0, -0.6, 0.4), 7, dt), st = clamp((o.steer || 0) * 0.16, -0.35, 0.35), hum = 0.0025 * Math.sin(T * 61);
    p.fill(0); this.lying = false; this.flat = true; this.stool = 0; this.gone = 1; this.held = -1; this.has[0] = this.has[1] = 1; this.ground[0] = this.ground[1] = 1;
    this.set(p, HX, M.seat[0] * k, (M.seat[1] + 0.085) * k + seat + hum, 0); this.set(p, HP, -0.02, 0, 0); this.set(p, SP, 0.40 + 0.16 * near + seat * 1.4 + 0.55 * tip, -st * 0.5, 0.10 * st); this.set(p, HD, -0.02 + 0.08 * near + 0.03 * Math.sin(T * 2.3) + 0.75 * tip, 0.10 * Math.sin(T * 0.9) * (1 - near), -0.25 * st); p[SQ] = seat * 0.25; p[JAW] = 0.35 * near + (0.3 + 0.35 * near) * Math.max(0, Math.sin(T * 8.5)); p[GLAD] = 0.55 * (1 - near); p[BROW] = 1.0 + 0.3 * near; p[SH] = p[SH + 1] = 0.012 + seat * 0.2; p[BELLY] = 0.10;
    _q.setFromAxisAngle(AXLE, -st); for (const s of [L, R]) { const m = s ? 1 : -1, w = _a.copy(FIST.w), a = _b.copy(FIST.a), b = _c.copy(FIST.b); w.z *= m; a.z *= m; b.z *= m; w.applyQuaternion(_q); a.applyQuaternion(_q); b.applyQuaternion(_q); this.foot(p, s, (M.peg[0] - 0.05) * k, M.peg[1] * k + this.ank, M.peg[2] * k, 0.02, 0.14); this.hand(p, s, (M.head[0] + w.x) * k, (M.head[1] + w.y) * k, m * w.z * k, 1, -0.60, -0.80, 0.22, 0.76); this.palm(p, s, a.x, a.y, m * a.z, b.x, b.y, m * b.z, 1); } p[63] = 0.42;
    const c = frac(t / 3.6), up = near * hill(0.42, 0.50, 0.80, 0.90, c); if (up > 0) { const i = HA + 16; this.shake(p, R, t, up, 1.05, 0.30); p[i + 7] = lerp(p[i + 7], 0, up); p[SP + 1] += 0.16 * up; p[JAW] = lerp(p[JAW], 1, up); }
    if (o.halt > 0) this.scold(p, o.halt, o);
  }
  // He stands across in front of the bike (o.halt 0 … 1, o.look: where its rider is, o.since: seconds): foot on the ground, sits up, turns round to him, shakes his fist, then holds out the open hand: give it to me
  scold(p, k, o) {
    const T = this.time, M = MOPED, u = 1 / this.size, w = clamp(o.look || 0, -2.3, 2.3), s = w < 0 ? R : L, m = s ? 1 : -1, c = o.since || 0, ask = hill(1.25, 1.6, 90, 91, c), fist = 1 - ask, bob = Math.sin(T * 15) * fist, beck = 0.5 + 0.5 * Math.sin(T * 9), i = HA + s * 16, f = FT + s * 6;
    p[HX + 1] += 0.012 * bob * k; p[HP + 1] = lerp(p[HP + 1], 0.20 * w, k); p[SP] = lerp(p[SP], 0.10 + 0.05 * bob + 0.10 * ask, k); p[SP + 1] = lerp(p[SP + 1], 0.46 * w, k); p[SP + 2] = lerp(p[SP + 2], 0, k); p[HD] = lerp(p[HD], 0.05 + 0.06 * Math.sin(T * 8.3), k); p[HD + 1] = lerp(p[HD + 1], clamp(w, -1.65, 1.65), k); p[HD + 2] = lerp(p[HD + 2], 0.05 * Math.sin(T * 3.1), k); p[JAW] = lerp(p[JAW], 0.40 + 0.60 * Math.abs(Math.sin(T * 7.4)) * hill(0, 0.1, 2.3, 2.6, c), k); p[BROW] = lerp(p[BROW], 1.3, k);
    p[f] = lerp(p[f], (M.peg[0] - 0.16) * u, k); p[f + 1] = lerp(p[f + 1], this.ank + (o.step || 0) * u, k) + 0.10 * Math.sin(Math.PI * k); p[f + 2] = lerp(p[f + 2], m * 0.40 * u, k); p[f + 3] = lerp(p[f + 3], 0, k); p[f + 4] = lerp(p[f + 4], -m * 0.45, k); p[f + 5] = lerp(p[f + 5], 0, k);
    const at = p[i + 7]; this.shake(p, s, T, k, 1.15, 0.30); p[i + 7] = lerp(at, 0, k); if (ask > 0) { mix7(p, i, ask, 0.46, -0.10 + 0.03 * beck, m * 0.02, 0, -0.2, -0.9, m * 0.5); this.palm(p, s, Math.cos(w), 0.10 + 0.25 * beck, -m * Math.sin(w), 0.1, -1, 0, ask * k); p[i + 14] = lerp(p[i + 14], 0.05 + 0.55 * beck, ask); }
  }
}

// ---------------------------------------------------------------------------------------------------- Teyze
class Teyze extends Person {
  init() { super.init(); this.front = -2.30; this.noCap = 1; this.size = 1.05; this.root.scale.setScalar(this.size); }                 // without a yaw she looks at the rider who comes down the street
  enter(mode, o) { super.enter(mode, o); if (mode === 'idle') { this.has[0] = this.has[1] = 1; this.held = 1; this.pick = -1; } else if (mode === 'throw') { this.held = 1; this.has[1] = 1; this.pick = -1; } else { this.held = -1; this.has[1] = 0; } }
  // The hand of arm s on the hip, outside on the cardigan: the wrist at her side, the fingers in front of the hip, the elbow out. It goes round with the hips and never into the body
  hipHand(p, s, k) { const i = HA + s * 16, m = s ? 1 : -1, a = p[HP + 1] + 0.3 * p[SP + 1], c = Math.cos(a), n = Math.sin(a), x = 0.045, z = m * 0.292; mix7(p, i, k, p[HX] + x * c + z * n, p[HX + 1] + 0.12, p[HX + 2] + z * c - x * n, 1, -0.45, 0.05, m); p[i + 14] = lerp(p[i + 14], 0.24, k); this.aim(p, s, a, 0.80, -0.30, -0.52, 0.50, 0.34, 0.80, k); }
  // Fingers and back of a hand, given for a body that looks straight ahead and turned with it by a
  aim(p, s, a, fx, fy, fz, bx, by, bz, k) { const m = s ? 1 : -1, c = Math.cos(a), n = Math.sin(a) * m; this.palm(p, s, fx * c + fz * n, fy, fz * c - fx * n, bx * c + bz * n, by, bz * c - bx * n, k); }
  // The open hand shaken at him, five fingers, beside her face and never in front of it
  scold(p, t, k) { const i = HA + 16, w = Math.sin(t * 13), a = p[HP + 1] + p[SP + 1]; mix7(p, i, k, 0.20 + 0.06 * w, 0.16 + 0.03 * w, 0.27, 0, -0.2, -0.8, 0.9); this.aim(p, R, a, 0.28 + 0.36 * w, 0.92, 0.16, -0.92, 0.28 + 0.36 * w, 0.22, 0.92 * k); p[i + 14] = lerp(p[i + 14], 0.10, k); p[SH + 1] = lerp(p[SH + 1], 0.03, k); }
  // Both feet flat on the ground, a little apart and turned out: two slippers to be seen
  stand(p, w = 0.15) { this.rest(p, w); this.foot(p, L, 0.01, this.ank, w, 0, 0.30); this.foot(p, R, -0.03, this.ank, w, 0, 0.30); }
  // Her head follows the rider
  look(o) { const H = U.uHero.value, dx = H.x - o.x, dz = H.z - o.z; let a = Math.atan2(-dz, dx) - this.yaw; a = Math.atan2(Math.sin(a), Math.cos(a)); return clamp(a, -1.1, 1.1) * clamp(2.2 - Math.abs(a) * 0.5, 0, 1); }
  // One hand on the hip, in the other the slipper, held up beside her head and shaken: come here if you dare
  idle(p, t, v, dt, o) { const T = this.time, sw = Math.sin(T * 1.1), tap = Math.max(0, Math.sin(T * 5.2)); this.stand(p); p[HX + 2] = 0.022 * sw; p[HP + 2] = 0.04 * sw; p[SP + 2] = -0.05 * sw; const l = this.yaw === undefined ? 0 : this.look(o); p[SP + 1] = l * 0.25; p[HD + 1] = l * 0.8; p[HD] = 0.03; p[HD + 2] = 0.05 * Math.sin(T * 0.8); this.hipHand(p, L, 1); this.hand(p, R, 0.19 + 0.05 * tap, this.h0 + 0.44 + 0.02 * tap, 0.29, 1, -0.3, -0.7, 1.2, 0.9); this.palm(p, R, 0.18, 0.62, -0.78, -1, 0.10 + 0.55 * tap, -0.2, 0.9); p[BROW] = 0.6; p[JAW] = 0; this.ground[0] = this.ground[1] = 1; }
  // Swings back on the hind foot, throws with her whole weight and stands on one leg for a moment
  throw(p, t, v, dt, o) {
    const w = S01(0, 0.34, t), go = S01(0.44, RELEASE + 0.04, t), end = S01(0.80, 1.10, t), b = w * (1 - go), fo = go * (1 - end), l = this.look(o); this.stand(p, 0.155);
    p[HX] = -0.10 * b + 0.15 * fo; p[HX + 1] -= 0.05 * b + 0.02 * fo; p[HP] = -0.12 * b + 0.26 * fo; p[HP + 1] = -0.45 * b + 0.45 * fo + l * 0.5; p[SP] = -0.26 * b + 0.34 * fo; p[SP + 1] = -0.45 * b + 0.45 * fo; p[HD] = 0.05 * b + 0.05 + 0.27 * fo; p[HD + 1] = l; p[JAW] = go * (1 - 0.35 * end * (1 + Math.sin(t * 10))); p[BROW] = 1.3; p[SQ] = 0.02 * b - 0.01 * fo;
    const f1 = hill(0.12, 0.26, 0.34, 0.48, t), k = hill(0.60, 0.74, 0.84, 1.05, t), a1 = 0.45 * go * (1 - end); this.foot(p, L, lerp(-0.02, 0.24, S01(0.14, 0.47, t)), this.ank + 0.13 * f1, 0.145, -0.3 * f1, 0.22); this.foot(p, R, -0.02 - 0.22 * k, this.ank + 0.24 * k, 0.145, a1 + 0.9 * k, 0.28, -0.5 * a1);
    const i = HA + 16; this.hand(p, R, 0.10, -0.38, 0.14, 0, -1, 0, 0.5, 0.9); mix7(p, i, w * (1 - end), lerp(-0.16, 0.46, go), lerp(0.36, 0.06, go) + 0.20 * Math.sin(PI * go), lerp(0.24, -0.02, go), 0, -0.3, lerp(0.4, -0.4, go), 1); this.hand(p, L, lerp(0.05, lerp(0.36, -0.10, go), w), lerp(-0.4, lerp(0.10, -0.22, go), w), 0.16, 0, -0.4, -0.8, 0.7, 0.15); p[i + 14] = lerp(p[i + 14], 0.12, S01(RELEASE, RELEASE + 0.09, t)); if (end > 0) { this.scold(p, t, end); this.hipHand(p, L, end); } this.ground[0] = 1 - f1; this.ground[1] = 1 - k;
  }
  // Shakes her hand at him and stamps with the bare foot
  fist(p, t, v, dt, o) { const l = this.look(o), st = Math.max(0, Math.sin(t * 7.5)) * S01(0.55, 0.75, t), a = Math.sin(t * 13); this.stand(p); p[HX + 1] += 0.01 * a; p[HP + 1] = l * 0.55; p[SP] = 0.12 + 0.03 * a; p[SP + 1] = l * 0.3; p[HD] = 0.02; p[HD + 1] = l; p[HD + 2] = 0.05 * a; p[JAW] = 0.5 + 0.5 * Math.sin(t * 10); p[BROW] = 1.2; this.scold(p, t, 1); this.hipHand(p, L, 1); this.foot(p, R, 0.04 + 0.03 * st, this.ank + 0.10 * st, 0.15, -0.2 * st, 0.28); this.ground[1] = 1 - st; }
  run(p, t, v) { super.run(p, v, this.step); }
  stop(p, t, v, dt, o) { this.fist(p, t, v, dt, o); }
}

// ---------------------------------------------------------------------------------------------------- the dog
// Pose: middle of the body x y z, pitch yaw roll, bend of the back, turn of the back, head pitch yaw roll, jaw, ears, tail stretched (0 = curled over the back), wag, tongue, then per leg (front L R, back L R) place of the toes x y z, pitch of the foot, of the toes
const BP = 3, FX = 6, DH = 8, DJ = 11, EA = 12, TU = 13, WG = 14, KN = 15, LG = 16, DN = 36, FOOT = ['FL', 'FR', 'BL', 'BR'];
class Kopek extends Figure {
  init() {
    const A = this.at; this.p = new Float32Array(DN); this.old = new Float32Array(DN); this.last = null; this.mix = 1; this.step = 0; this.free = { hips: 1 }; this.legs = FOOT.map((f) => {
      const [a, b, c, d] = ['up', 'low', 'paw', 'toe'].map((n) => A[n + f]), u = c.clone().sub(a).normalize(), k = b.clone().sub(a); k.addScaledVector(u, -k.dot(u)).normalize(); const n = k.cross(u).normalize().clone(), u1 = b.clone().sub(a), u2 = c.clone().sub(b), o = { a: 'up' + f, b: 'low' + f, c: 'paw' + f, d: 'toe' + f, l1: u1.length(), l2: u2.length(), up: c.clone().sub(d), rest: d.clone(), u3: d.clone().sub(c).normalize() };
      o.i1 = frame(Q(), u1.normalize(), n).invert(); o.i2 = frame(Q(), u2.normalize(), n).invert(); o.pole = V(f[0] === 'F' ? -1 : 1, 0, 0); return o; }); this.root.scale.setScalar(this.size = 1.12); this.sp = 0; this.lift(4); this.mid = V(0, A.hips.y, 0); this.fg = [0, 0, 0, 0]; this.hold = V(); this.pv = V(); this.up = [1, 1, 1, 1]; this.jt = 9;
  }
  leg(p, k, x, y, z, a = 0, toe = 0) { const i = LG + k * 5, r = this.legs[k].rest; p[i] = r.x + x; p[i + 1] = r.y + y; p[i + 2] = r.z + (k & 1 ? 1 : -1) * z; p[i + 3] = a; p[i + 4] = toe; }
  stand(p) { const b = Math.sin(this.time * 9.5); p.fill(0); p[1] = -0.012 + 0.002 * b; for (let k = 0; k < 4; k++) { this.leg(p, k, 0, 0, 0); this.up[k] = 0; } p[DH] = 0.05; p[DJ] = 0.5 + 0.22 * b; p[TU] = 0.2; p[WG] = 0.35 * Math.sin(this.time * 9); this.lying = 0; }
  // One leg: carries, pushes off, folds, reaches forwards
  stride(p, k, q, duty, d, lift) {
    let x, y, a, toe; const front = k < 2, end = front ? 0.62 : 0.88; if (q < duty) { const u = q / duty; x = d * (0.5 - u); y = 0; a = -0.10 * (1 - S01(0, 0.25, u)) + end * S01(front ? 0.5 : 0.3, 1, u); toe = -0.45 * S01(0.55, 1, u); this.up[k] = 0; }
    else { const u = (q - duty) / (1 - duty), m = d * (1 - duty) / duty * 0.5, u2 = u * u, u3 = u2 * u; x = -d / 2 * (2 * u3 - 3 * u2 + 1) + d / 2 * (3 * u2 - 2 * u3) - m * (0.7 * (u3 - 2 * u2 + u) + (front || this.trot ? 1.3 : 0.5) * (u3 - u2)); y = lift * Math.sin(PI * Math.pow(u, 0.8)); a = lerp(end, -0.10, S01(0.5, 1, u)) + (front ? 1.25 : 0.55) * hill(0, 0.35, 0.40, 0.85, u); toe = lerp(-0.45, 0.35, S01(0, 0.35, u)) * (1 - S01(0.7, 1, u)); this.up[k] = 1; }
    this.leg(p, k, x + (front ? 0.02 : this.trot ? 0.05 : 0.11), y + (a > 0 ? 0.03 * Math.sin(Math.min(a, 1.5)) : 0), front ? -0.02 : -0.03, a, toe);
  }
  cadence(v) { return v < 3.4 ? 1.5 + 0.32 * v : 1.75 + 0.135 * v; }
  run(p, t, v) {
    let ph = this.step; const trot = this.trot = v < (this.trot ? 3.7 : 3.0) ? 1 : 0; this.turnTo(trot ? 3 : 4, 0.18); this.gait = trot ? 2 : 1; const per = 1 / this.cadence(v), way = v * per / this.size, duty = clamp(Math.min(0.30 + 0.062 * v, 0.80) / Math.max(0.4, way), 0.20, 0.58), d = duty * way; if (!this.gaitLast) ph = this.step = duty * 0.5; const c = Math.cos(TAU * (ph + 0.04)), n = Math.sin(TAU * ph); p.fill(0); this.lying = 0;
    if (trot) { for (let k = 0; k < 4; k++) this.stride(p, k, frac(ph + (k === 0 || k === 3 ? 0 : 0.5)), duty, d, 0.12); p[1] = -0.03 - 0.014 * Math.cos(2 * TAU * (ph - duty / 2)); p[BP + 2] = 0.02 * n; p[FX + 1] = 0.05 * n; p[DH] = 0.05; p[TU] = 0.1; }
    else {
      const O = GALLOP; for (let k = 0; k < 4; k++) { const h = k > 1 ? 0.60 : 1; this.stride(p, k, frac(ph - O[k]), duty * h, d * h, k > 1 ? 0.13 : 0.19); } const f = 0.28;
      p[1] = -0.014 + 0.020 * Math.cos(2 * TAU * (ph - 0.88)) + 0.045 * c - 0.030 * Math.cos(TAU * (ph - 0.36)); p[BP] = 0.01 - f * 0.30 * c - 0.03 * Math.cos(TAU * (ph - 0.05)); p[FX] = f * c; p[0] = 0.03 * n; p[BP + 2] = 0.03 * n; p[DH] = 0.10 - 0.10 * Math.cos(TAU * (ph - 0.35)); p[TU] = 0.42 + 0.22 * n; p[EA] = 0.9;
    }
    p[DJ] = 0.75 + 0.15 * n; p[WG] = 0.12 * n; const b = frac(t / 2.3); if (b > 0.80) { const k = hill(0.80, 0.84, 0.86, 0.90, b) + hill(0.90, 0.94, 0.96, 1.0, b); p[DH] -= 0.28 * k; p[DJ] = lerp(0.1, 1.25, k); }           // two barks
  }
  throw(p, t, v) { this.run(p, t, v); }
  // Lies on the pavement, head up, pants, the tail brushes the ground
  sit(p) {
    const T = this.time, b = Math.sin(T * 9.5), look = 0.55 * Math.sin(T * 0.6); p.fill(0); this.lying = 1; p[1] = -0.372 + 0.003 * b; p[BP] = -0.10; p[FX] = -0.04; p[DH] = 0.02; p[DH + 1] = look; p[DH + 2] = 0.12 * Math.sin(T * 0.9); p[DJ] = 0.45 + 0.25 * b; p[TU] = 1.15; p[WG] = 0.45 * Math.sin(T * 3.1) * hill(0.1, 0.2, 0.5, 0.6, frac(T / 5)); p[KN] = 0.42;
    this.leg(p, 0, 0.27, 0, 0.00, -1.15, 1.15); this.leg(p, 1, 0.23, 0, 0.01, -1.15, 1.15); this.leg(p, 2, 0.186, 0, 0.060, -1.42, 1.42); this.leg(p, 3, 0.178, 0, 0.055, -1.42, 1.42); for (let k = 0; k < 4; k++) this.up[k] = 0;
  }
  // Up with a hop, front low like an invitation to play, and barks
  start(p, t, v) {
    if (t > 0.46 && v > 0.8) { this.run(p, t, v); return; } this.turnTo(2, 0.16);
    const up = S01(0.02, 0.20, t), hop = Math.sin(PI * clamp((t - 0.14) / 0.28, 0, 1)), bow = hill(0.42, 0.54, 0.80, 0.95, t), bark = hill(0.50, 0.55, 0.58, 0.64, t) + hill(0.70, 0.75, 0.78, 0.84, t); this.stand(p); p[1] = lerp(-0.36, -0.02, up) + 0.20 * hop - 0.10 * bow; p[BP] = -0.12 * hop + 0.30 * bow; p[FX] = 0.10 * hop - 0.15 * bow; p[0] = -0.06 * bow; p[DH] = -0.10 - 0.25 * bark; p[DJ] = 0.3 + 1.0 * bark; p[EA] = 0.5 * hop; p[TU] = 0.35; p[WG] = 0.5 * Math.sin(t * 24);
    for (let k = 0; k < 4; k++) { const fr = k < 2; this.leg(p, k, (fr ? 0.10 * hop + 0.20 * bow : 0), 0.20 * hop * (fr ? 1.2 : 0.8), fr ? 0.04 * bow : 0.02, 0.8 * hop, 0); this.up[k] = hop; }
  }
  // Paws slip away: belly down with four legs in four directions, slides, gets up, shakes his ears
  trip(p, t) {
    const f = S01(0, 0.22, t), up = S01(1.15, 1.55, t), dn = f * (1 - up), bump = 0.07 * Math.sin(PI * clamp((t - 0.24) / 0.22, 0, 1)), sh = hill(1.55, 1.7, 2.2, 2.4, t), w = Math.sin(t * 38) * sh; this.stand(p); this.lying = dn > 0.5 ? 1 : 0; p[1] = lerp(-0.02, -0.405, dn) + bump; p[BP] = 0.22 * hill(0, 0.12, 0.2, 0.35, t); p[DH] = -0.32 * dn + 0.05; p[DJ] = 0.3 + 0.5 * dn; p[EA] = 0.8 * dn; p[TU] = 0.4 * dn; p[BP + 2] = 0.14 * w; p[DH + 2] = 0.55 * w; p[WG] = 0.5 * Math.sin(t * 16) * up; if (dn > 0) for (let k = 0; k < 4; k++) { const fr = k < 2; this.up[k] = 1; this.leg(p, k, (fr ? 0.20 : -0.22) * dn + 0.02 * Math.sin(t * 21 + k * 2) * dn, 0.01 * dn, (fr ? 0.27 : 0.22) * dn, (fr ? 0.75 : 1.0) * dn, -0.75 * dn); }
  }
  // Had enough: trots out, stands panting with a wagging tail, then sits down and watches him go
  stop(p, t, v) {
    if (v > 0.9) { this.run(p, t, v); return; } this.turnTo(2, 0.24); this.stand(p); const s = S01(1.6, 2.1, t), T = this.time; p[DH + 2] = 0.22 * Math.sin(T * 1.1) * (1 - s * 0.5); p[WG] = 0.55 * Math.sin(t * 13); p[TU] = 0.35 + 0.7 * s; if (s > 0) { p[1] = lerp(p[1], -0.16, s); p[BP] = -0.62 * s; p[0] = -0.05 * s; p[FX] = -0.10 * s; p[DH] = -0.02; this.leg(p, 0, -0.10 * s, 0, 0); this.leg(p, 1, -0.10 * s, 0, 0); this.leg(p, 2, 0.24 * s, -0.01 * s, 0.05 * s, -0.95 * s, 0.95 * s); this.leg(p, 3, 0.24 * s, -0.01 * s, 0.05 * s, -0.95 * s, 0.95 * s); }
  }
  idle(p, t) { this.stop(p, 9, 0); void t; }
  // Teeth in the trousers' leg: braces himself and tugs
  catch(p, t) { const g = S01(0, 0.16, t), tug = Math.sin(t * 15) * g, h = S01(0.12, 0.35, t); this.stand(p); p[0] = 0.08 * g - 0.12 * h + 0.025 * tug; p[1] = -0.09 * h; p[BP] = 0.12 * h; p[FX] = 0.12 * h; p[DH] = -0.05 + 0.10 * tug; p[DH + 1] = 0.30 * Math.sin(t * 15 + 1) * h; p[DH + 2] = 0.22 * tug; p[DJ] = lerp(1.2, 0.02, S01(0.08, 0.16, t)); p[WG] = 0.6 * Math.sin(t * 22); p[TU] = 0.4; this.leg(p, 0, 0.16 * h, 0, 0.05, 0, 0); this.leg(p, 1, 0.12 * h, 0, 0.05, 0, 0); this.leg(p, 2, 0.12 * h, 0, 0.04, 0, 0); this.leg(p, 3, 0.05 * h, 0, 0.04, 0, 0); }

  update(dt, o, world) {
    const t = o.t, mode = o.mode, p = this.p, v = this.sp = Math.hypot(o.v || 0, o.vz || 0); this.time += dt; if (mode !== this.mode || t < (this.lt ?? 0) - 0.2) { this.kindOf = undefined; if (this.last && this.mode) this.from(0.15); else this.mix = 1; this.mode = mode; } this.lt = t; this.step = frac(this.step + dt * this.cadence(Math.max(v, 0.6)));
    this.gait = 0; this[MODES.has(mode) && this[mode] ? mode : 'idle'](p, t, v, dt, o); this.blend(dt, DN, LG, DN); this.solve(p, dt, o, world); (this.last ||= new Float32Array(DN)).set(p);
  }
  // A dog's leg: the knee always points to the front of the hind leg (s = 1), the elbow to the back of the front leg (s = -1), wherever the paw swings. While it swings free in a run (w: 1, a paw
  // that stands or lies stays where it is: 0) it passes well below its joint, and neither knee nor elbow rises out of the body: at the most a little above the joint, seen from the back B. lift: how high the step carries it; it gives up half of that at the most
  crook(o, to, s, B, w, lift, out = 0) {
    const a = this.P[o.a], K = this.P[o.b], L = o.l1 + o.l2, x = (to.x - a.x) / L, low = to.y - 0.5 * Math.max(0, lift); if (w > 0 && Math.abs(x) < 1) { const lo = a.y - 0.55 * L * (1 - x * x) ** 2, over = to.y - lo + 0.03; if (over > 0) to.y = Math.max(low, to.y - w * (over < 0.06 ? over * over / 0.12 : over - 0.03)); }
    this.pv.set(s * (a.y - to.y), s * (to.x - a.x), 0); if (out) this.pv.normalize().z = out; this.reach(o, to, this.pv); if (!(w > 0)) return; const up = _s0.set(0, 1, 0).applyQuaternion(B), f = _s1.copy(K).sub(a).divideScalar(o.l1), e = f.dot(up), m = s < 0 ? -0.12 : -0.22, r = 0.30; if (e <= m - r) return;
    const q = lerp(e, m - r * Math.exp((m - r - e) / r), w); f.addScaledVector(up, -e); if (f.x * s < 0.05) f.set(s, 0, 0).addScaledVector(up, -s * up.x); f.normalize().multiplyScalar(Math.sqrt(1 - q * q)).addScaledVector(up, q); const k = _s2.copy(a).addScaledVector(f, o.l1); to.sub(k); if (to.lengthSq() < 1e-4) to.copy(up).negate(); to.setLength(o.l2).add(k); if (to.y < low) to.y = low; this.reach(o, to, this.pv.copy(f));
  }
  solve(p, dt, o, world) {
    const { G, P } = this, T = world.track, sc = this.size, fresh = !this.seen; this.seen = true; if (fresh) { this.springs = {}; this.hy = undefined; this.lift(4); } const hunt = this.id === 'hunter' || o.yaw === undefined, to = hunt ? (o.mode === 'sit' ? (o.z > 0 ? 0.7 : -0.7) : this.way(o)) : o.yaw; this.yaw = fresh ? to : this.veer(this.yaw, to, dt, 5.5); const yaw = this.yaw, cy = Math.cos(yaw), sy = Math.sin(yaw); const drop = (this.level(this.gr, o.x, o.y, 13, dt, fresh) - o.y) / sc;
    // the back follows the slope below the four feet
    const H = (x, z) => (T ? clamp(this.floor(T, o.x + (x * cy + z * sy) * sc, o) - o.y, -0.6, 0.6) / sc : 0); for (let k = 0; k < 4; k++) { const i = LG + k * 5, K = this.plant(this.pl[k], p[i], p[i + 2], !this.lying && this.up[k] < 0.02, o, cy, sy, dt), wx = o.x + (K.fx * cy + K.fz * sy) * sc; this.fg[k] = T ? clamp(this.level(K, wx, this.floor(T, wx, o), K.on ? 40 : 14, dt, fresh) - o.y, -0.6, 0.6) / sc : 0; } const s0 = Math.atan2(H(0.45, 0) - H(-0.45, 0), 0.9); this.slope = fresh ? s0 : damp(this.slope || 0, s0, 9, dt); const low = this.lying ? 0 : Math.min(0, Math.min(this.fg[0], this.fg[1], this.fg[2], this.fg[3]) * 0.4), sl = this.slope;
    turn(G.hips, p[BP] - sl, p[BP + 1], p[BP + 2]); P.hips.copy(this.off.hips).sub(this.mid).applyQuaternion(G.hips).add(this.mid); P.hips.x += p[0]; P.hips.y += p[1] + drop + (this.lying ? (H(0.45, 0) + H(-0.45, 0)) / 2 : low); P.hips.z += p[2]; G.spine.copy(G.hips).multiply(turn(_q, p[FX] * 0.5, p[FX + 1] * 0.5, 0)); this.place('spine'); G.chest.copy(G.hips).multiply(turn(_q, p[FX], p[FX + 1], 0)); this.place('chest'); turn(G.head, p[DH] - sl * 0.5, p[DH + 1], p[DH + 2]); G.neck.copy(G.chest).slerp(G.head, 0.55); this.place('neck'); this.place('head');
    const hy = P.head.y, vy = this.hy === undefined || dt <= 0 ? 0 : (hy - this.hy) / dt, ay = dt > 0 ? clamp((vy - (this.vy || 0)) / dt, -60, 60) : 0; if (dt > 0) { this.hy = hy; this.vy = vy; }
    G.jaw.copy(G.head).multiply(turn(_q, 0.30 * (p[DJ] - 0.62), 0, 0)); this.place('jaw'); const wind = clamp((o.v || 0) * 0.045, 0, 0.55), tg = this.spring('tg', wind, ay * 0.05, 3.2, 0.2, dt), shut = clamp(1 - p[DJ] * 3, 0, 1); G.tongue.copy(G.jaw).multiply(turn(_q, -tg * 0.7, 0, 0.1 * p[DH + 2])); this.place('tongue'); G.tongue2.copy(G.tongue).multiply(turn(_q, tg * 1.5, 0, 0)); this.place('tongue2'); this.bone.tongue.scale.setScalar(Math.max(0.05, 1 - shut));
    for (let s = 0; s < 2; s++) { const n = 'ear' + 'LR'[s], a = this.spring(n, p[EA] * 0.55, -ay * 0.45, 3.6, 0.17, dt); G[n].copy(G.head).multiply(turn(_q, -clamp(a, -0.2, 1.2) * 0.75, 0, (s ? -1 : 1) * clamp(a, -0.15, 1.0) * 0.55)); this.place(n); }
    let par = G.hips; const w = this.spring('wag', p[WG], 0, 3.5, 0.35, dt), go = this.spring('sway', this.gait ? 1 : 0, 0, 2.2, 1, dt), at = TAU * this.step; for (let i = 0; i < 5; i++) { const n = 'tail' + i, a = this.spring(n, p[TU] * -0.42, -ay * 0.02 * (i + 1), 3.4 - 0.3 * i, 0.25, dt), so = 0.9 * i; G[n].copy(par).multiply(turn(_q, a * (i ? 1 : 1.5) * (i > 2 ? 0.6 : 1) + 0.13 * go * Math.sin(at - so), w * (i ? 0.35 : 0.8) + 0.15 * go * Math.sin(at + 1.2 - so), 0)); this.place(n); par = G[n]; }
    for (let k = 0; k < 4; k++) {
      const L_ = this.legs[k], i = LG + k * 5, K = this.pl[k]; this.place(L_.a); turn(_r2, p[i + 3], 0, 0); const h = this.hold.copy(L_.up).applyQuaternion(_r2); h.x += K.fx; h.y += p[i + 1] + K.up + this.fg[k]; h.z += K.fz; this.crook(L_, h, k < 2 ? -1 : 1, k < 2 ? G.chest : G.hips, this.gait ? this.up[k] : 0, p[i + 1] - L_.rest.y, k > 1 ? (k & 1 ? 1 : -1) * p[KN] : 0); G[L_.c].copy(_r2); this.place(L_.d); G[L_.d].copy(_r2).multiply(turn(_q, p[i + 4], 0, 0));
    }
    for (let s = 0; s < 2; s++) { const a = P[this.legs[s * 2].d], b = P[this.legs[s * 2 + 1].d], x = (a.x + b.x) / 2, g = (this.fg[s * 2] + this.fg[s * 2 + 1]) / 2, hgt = Math.max(0, Math.min(a.y - this.fg[s * 2], b.y - this.fg[s * 2 + 1]) - 0.052) * sc; this.feet[s].set(o.x + x * cy * sc, o.y + g * sc, o.z - x * sy * sc); this.dark[s] = 0.6 / (1 + 10 * hgt); }
    this.root.position.set(o.x, o.y, o.z); this.root.rotation.set(0, yaw, 0); this.write(); this.root.updateMatrixWorld(true); this.focus.set(0.1, 0.5, 0).multiplyScalar(sc).applyAxisAngle(_v.set(0, 1, 0), yaw).add(this.root.position);
  }
}
const _r2 = Q(), _s0 = V(), _s1 = V(), _s2 = V(), _t0 = V(), _t1 = V(), _t2 = V(), GALLOP = [0.46, 0.58, 0, 0.17], KIND = { dayi: Dayi, teyze: Teyze, kopek: Kopek };
// The light list of a figure: 4000 to 5000 triangles instead of 20 000, a second index over the same points, so bones, faces and fists fit it as well. The main picture takes it from 8 m on (see
// _one), the small mirror always. [how far (m) a surface may move, how many times finer the face is, and the chest]: brows, moustache, eyes and mouth are what one knows
// them by, and where one garment lies close over the other the lower one would come through
const LIGHT = { dayi: [0.006, 2.7, 2], teyze: [0.0078, 2.7, 1.8], kopek: [0.0055, 2, 1] }, FACE = /^(head|jaw|eye[LR]|brow[LR])$/, CHEST = /^(chest|neck|clav[LR]|shol[LR])$/;
async function light(src, [err, fine, chest]) {
  const S = await simplifier(), all = []; if (!S) return; S.useExperimentalFeatures = true; src.traverse((o) => { if (o.isSkinnedMesh && o.geometry.userData.lists) all.push(o); });
  for (const m of all) {
    await breath(); const g = m.geometry, T = g.userData.lists, X = g.index.array, { position: P, normal: N, uv: U, skinIndex: J, skinWeight: W } = g.attributes, k = P.count, D = ['shout', 'laugh', 'gripL', 'gripR'].map((n) => g.morphAttributes.position?.[m.morphTargetDictionary?.[n]]).filter(Boolean), w = 5 + D.length * 3, p = new Float32Array(k * 3), a = new Float32Array(k * w), cut = new Uint8Array(k), f = new Float32Array(k), face = m.skeleton.bones.map((b) => FACE.test(b.name)), more = m.skeleton.bones.map((b) => (FACE.test(b.name) ? fine : CHEST.test(b.name) ? chest : 1) - 1), c = [0, 0, 0], seen = new Map(); let sum = 1e-9;
    for (let i = 0; i < k; i++) {
      const x = p[i * 3] = P.getX(i), y = p[i * 3 + 1] = P.getY(i), z = p[i * 3 + 2] = P.getZ(i), u = a[i * w + 3] = U.getX(i), v = a[i * w + 4] = U.getY(i); a[i * w] = N.getX(i); a[i * w + 1] = N.getY(i); a[i * w + 2] = N.getZ(i); for (let q = 0; q < 4; q++) { const b = J.getComponent(i, q), t = W.getComponent(i, q); f[i] += t * more[b]; if (face[b]) { sum += t; c[0] += t * x; c[1] += t * y; c[2] += t * z; } }
      for (let d = 0; d < D.length; d++) for (let q = 0; q < 3; q++) a[i * w + 5 + d * 3 + q] = D[d].getComponent(i, q) * (1 + f[i]);          // where the point goes when he shouts, laughs, makes a fist: the light skin has to fit that as well
      /* where the picture is cut the points stay on the cut (2), or a patch of shirt is drawn round an eye */ const h = Math.round(x * 2e4) * 1e10 + Math.round(y * 2e4) * 3e5 + Math.round(z * 2e4), o = seen.get(h); if (o === undefined) seen.set(h, i); else if (Math.abs(u - U.getX(o)) + Math.abs(v - U.getY(o)) > 1e-3) cut[i] = cut[o] = 2;
    }
    const raw = p.slice(), F = new Uint32Array(X.subarray(0, T.full[1])), mouth = ['shout', 'laugh'].map((n) => g.morphAttributes.position?.[m.morphTargetDictionary?.[n]]).filter(Boolean);
    for (let i = 0; i < k * 3; i++) p[i] += (p[i] - c[i % 3] / sum) * f[i / 3 | 0];          // (the simplifier is shown a larger head and chest: the same error is a smaller one there)
    await breath(); const [skin, hair] = locks(F, raw, a, w, k), [Q] = S.simplifyWithAttributes(skin, p, 3, a, w, [0.002, 0.002, 0.002, 0.5, 0.5, ...D.flatMap(() => [1, 1, 1])], cut, 0, err, ['ErrorAbsolute', 'Permissive']); if (!Q.length) continue;
    await breath(); let R = mouth.length ? mend(F, Q, raw, a, w, mouth, g.attributes._rough) : Q; if (hair.length) { const q = new Uint32Array(R.length + hair.length); q.set(R); q.set(hair, R.length); R = q; } const I = new X.constructor(X.length + R.length); I.set(X); I.set(R, X.length); g.setIndex(new THREE.BufferAttribute(I, 1)); T.ride = [X.length, R.length];
  }
}
// The dog's locks of hair (folk_coat.py: three triangles on five points of their own, all with the normal of the skin they grow on). The simplifier can leave out no piece and
// would keep every one: the light list has every second lock, as one triangle from its root to its tip. → [the rest, the light locks]
function locks(F, p, a, w, k) {
  const up = new Uint32Array(k), top = (i) => { while (up[i] !== i) i = up[i] = up[up[i]]; return i; }, by = new Map(), far = (i, j) => Math.hypot(p[i * 3] - p[j * 3], p[i * 3 + 1] - p[j * 3 + 1], p[i * 3 + 2] - p[j * 3 + 2]), skin = [], hair = []; let c = 0; for (let i = 0; i < k; i++) up[i] = i;
  for (let t = 0; t < F.length; t += 3) for (let q = 1; q < 3; q++) { const i = top(F[t]), j = top(F[t + q]); if (i !== j) up[j] = i; }
  for (let t = 0; t < F.length; t += 3) { const r = top(F[t]), l = by.get(r); if (l) l.push(t); else by.set(r, [t]); }
  for (const l of by.values()) {
    const n = new Map(); if (l.length === 3) for (const t of l) for (let q = 0; q < 3; q++) n.set(F[t + q], (n.get(F[t + q]) || 0) + 1); const all = [...n.keys()], mid = all.find((i) => n.get(i) === 3), ends = all.filter((i) => n.get(i) === 1);
    if (all.length !== 5 || mid === undefined || ends.length !== 2 || !all.every((i) => [0, 1, 2].every((q) => a[i * w + q] === a[mid * w + q]))) { for (const t of l) skin.push(F[t], F[t + 1], F[t + 2]); continue; }
    if (c++ % 2) continue; const own = ends.map((e) => { const t = l.find((u) => F[u] === e || F[u + 1] === e || F[u + 2] === e), o = [F[t], F[t + 1], F[t + 2]]; return [o, far(e, o.find((i) => i !== e && i !== mid))]; }), root = own[0][1] < own[1][1] ? 0 : 1; for (const i of own[root][0]) hair.push(i === mid ? ends[1 - root] : i);          // (the root is the short side)
  }
  return hair.length ? [new Uint32Array(skin), hair] : [F, hair];
}
// A light triangle of the face that lies well at rest can turn its back when the mouth opens, and the dark of the mouth is seen through the
// cheek: at such places the full triangles of the skin are drawn as well
function mend(F, R, p, a, w, poses, rough) {
  if (!rough || rough.itemSize < 4) return R; const add = new Set(), skin = (i) => rough.getZ(i) > 0.5 && rough.getW(i) >= 0.2, at = (i, q, d) => p[i * 3 + q] + (d ? d.getComponent(i, q) : 0);
  for (let t = 0; t < R.length; t += 3) {
    const A = R[t], B = R[t + 1], C = R[t + 2]; if (!skin(A) || !skin(B) || !skin(C)) continue;
    const back = (d) => { let s = 0; for (let q = 0; q < 3; q++) { const y = (q + 1) % 3, z = (q + 2) % 3; s += ((at(B, y, d) - at(A, y, d)) * (at(C, z, d) - at(A, z, d)) - (at(B, z, d) - at(A, z, d)) * (at(C, y, d) - at(A, y, d))) * (a[A * w + q] + a[B * w + q] + a[C * w + q]); } return s < 0; }; if (!poses.some((d) => [A, B, C].some((i) => Math.abs(d.getX(i)) + Math.abs(d.getY(i)) + Math.abs(d.getZ(i)) > 0.002)) || !(back(null) || poses.some(back))) continue;          // (only what moves with the mouth)
    const x = (p[A * 3] + p[B * 3] + p[C * 3]) / 3, y = (p[A * 3 + 1] + p[B * 3 + 1] + p[C * 3 + 1]) / 3, z = (p[A * 3 + 2] + p[B * 3 + 2] + p[C * 3 + 2]) / 3, r = Math.max(...[A, B, C].map((i) => Math.hypot(p[i * 3] - x, p[i * 3 + 1] - y, p[i * 3 + 2] - z)));
    for (let u = 0; u < F.length; u += 3) { const i = F[u] * 3, j = F[u + 1] * 3, l = F[u + 2] * 3; if (Math.hypot((p[i] + p[j] + p[l]) / 3 - x, (p[i + 1] + p[j + 1] + p[l + 1]) / 3 - y, (p[i + 2] + p[j + 2] + p[l + 2]) / 3 - z) < r * 1.9 && skin(F[u])) add.add(u); }
  }
  const O = new Uint32Array(R.length + add.size * 3); O.set(R); let n = R.length; for (const u of add) for (let q = 0; q < 3; q++) O[n++] = F[u + q]; return O;
}
// The mirror (rear.js) draws the light list of a mesh, every other picture the one that show() has chosen
export function mirrored(m, world) { m.onBeforeRender = (r, sc, cam) => { const g = m.geometry, L = g.userData.lists, R = world.stage?.rear, l = L && L[R && cam === R.cam ? 'ride' : m.userData.list || 'full']; if (l) g.setDrawRange(l[0], l[1]); }; }
// The same for a mesh that has no such lists yet (the moped, playset.js). err: metres
export async function lighter(m, world, err) {
  const S = await simplifier(), g = m.geometry, U = g.attributes.uv; if (!S || !g.index || !U || g.userData.lists) return; await breath(); S.useExperimentalFeatures = true;
  const X = g.index.array, n = X.length, P = g.attributes.position, k = P.count, p = new Float32Array(k * 3), uv = new Float32Array(k * 2), q = U.array instanceof Uint16Array ? 1 / 65535 : 1; for (let i = 0; i < k; i++) { p[i * 3] = P.getX(i); p[i * 3 + 1] = P.getY(i); p[i * 3 + 2] = P.getZ(i); } for (let i = 0; i < k * 2; i++) uv[i] = U.array[i] * q;
  const [R] = S.simplifyWithAttributes(new Uint32Array(X), p, 3, uv, 2, [0.3, 0.3], null, 0, err, ['ErrorAbsolute', 'Permissive']); if (!R.length || R.length > n * 0.8) return;
  const all = new X.constructor(n + R.length); all.set(X); all.set(R, n); g.setIndex(new THREE.BufferAttribute(all, 1)); g.setDrawRange(0, n); g.userData = { ...g.userData, lists: { full: [0, n], ride: [n, R.length], shadow: [n, R.length] } }; mirrored(m, world);
}

// ---------------------------------------------------------------------------------------------------- all of them
export class Folk {
  static async create(world, kinds = ['dayi']) {
    const f = new Folk(world), want = Array.isArray(kinds) ? Object.fromEntries(kinds.map((k) => [k, k === 'teyze' ? 2 : 1])) : kinds, S = world.stage?.pics && world.stage, low = (S?.q?.lod ?? 1) <= 0.5, { clone } = await import('three/addons/utils/SkeletonUtils.js');
    for (const k in want) try { const g = await loadGLB(`${world.base || 'assets/'}models/${FILE[k]}.glb`, !!S), src = clone(g.scene); taper(src, ...({ teyze: [0.74, 0.58], dayi: [0.78, 0.50, 0.3] }[k] || [])); src.userData = g.scene.children[0]?.userData?.grip || g.scene.children[0]?.userData?.dog ? g.scene.children[0].userData : g.scene.userData; await lists(src, { ride: 0, shadow: low ? 0.012 : k === 'teyze' ? 0.006 : 0.010, small: low ? 0.03 : 0.05 }); await light(src, LIGHT[k]);
      f.pool[k] = []; for (let i = 0; i < want[k]; i++) { const o = new KIND[k](k, { clone: () => clone(src), userData: src.userData }); f.pool[k].push(o); f.group.add(o.root); o.root.traverse((m) => { if (m.isMesh) mirrored(m, world); }); } if (k !== 'kopek') f._shots(f.pool[k][0], k); } catch (e) { delete f.pool[k]; console.warn('folk ' + k + ': ' + e.message); }
    if (S) await S.put('hero', [f.group]); if (world.disposed) { f.dispose(); return f; } world.scene.add(f.group); world.folkShadow?.(true); f.hook = world.addUpdater(() => f._light()); return f;
  }
  constructor(world) { this.world = world; this.low = (world.stage?.q?.lod ?? 1) <= 0.5; this.group = new THREE.Group(); this.group.name = 'Folk'; this.group.updateMatrixWorld = function (force) { for (const c of this.children) if (c.visible) c.updateMatrixWorld(force); };      // (whoever is not there costs nothing: 40 bones each)
    this.pool = {}; this.shots = {}; this.off = V(); this.active = []; }

  // The flying slipper: cut out of the figure, everything that hangs on the bone of its right slipper
  _shots(fig, k) {
    const g = fig.mesh.geometry, b = fig.mesh.skeleton.bones.findIndex((o) => o.name === 'slipR'), J = g.attributes.skinIndex, W = g.attributes.skinWeight, map = new Map(), idx = [], n = g.userData.lists?.full?.[1] ?? g.index.count, I = g.index.array; for (let i = 0; i < n; i += 3) { if (J.getX(I[i]) !== b || J.getX(I[i + 1]) !== b || J.getX(I[i + 2]) !== b) continue; for (let j = 0; j < 3; j++) { const q = I[i + j]; if (!map.has(q)) map.set(q, map.size); idx.push(map.get(q)); } }
    const G = new THREE.BufferGeometry(), m = map.size, P = new Float32Array(m * 3), Nn = new Float32Array(m * 3), T = new Float32Array(m * 2), Ro = new Float32Array(m), M = fig.mesh.skeleton.boneInverses[b], v = V(); for (const [q, i] of map) { v.fromBufferAttribute(g.attributes.position, q).applyMatrix4(M).toArray(P, i * 3); Nn[i * 3] = g.attributes.normal.getX(q); Nn[i * 3 + 1] = g.attributes.normal.getY(q); Nn[i * 3 + 2] = g.attributes.normal.getZ(q); T[i * 2] = g.attributes.uv.getX(q); T[i * 2 + 1] = g.attributes.uv.getY(q); Ro[i] = g.attributes._rough.getX(q); }
    G.setAttribute('position', new THREE.BufferAttribute(P, 3)); G.setAttribute('normal', new THREE.BufferAttribute(Nn, 3)); G.setAttribute('uv', new THREE.BufferAttribute(T, 2)); G.setAttribute('_rough', new THREE.BufferAttribute(Ro, 1)); G.setIndex(idx);
    const o = new THREE.InstancedMesh(G, fig.mesh.material, 8); o.count = 0; o.frustumCulled = false; o.castShadow = false; o.receiveShadow = false; o.visible = false; o.name = 'Terlik'; o.userData.size = k === 'dayi' ? fig.size : 1.25; this.shots[k] = o; this.group.add(o);
  }

  update(dt, run, camera) {
    dt = Math.min(dt, 0.1); this.eye = camera?.position; const A = this.active, h = run.hunter, F = run.folk; for (const k in this.pool) for (const o of this.pool[k]) o.busy = false; A.length = 0;
    if (h && this.pool[h.kind]) { const o = this.pool[h.kind][0]; if (o.id !== 'hunter') { o.id = 'hunter'; o.seen = false; o.mode = null; o.last = null; } o.busy = true; this._one(o, h, dt); A.push(o); }
    // of the others the nearest ones; who has a figure keeps it
    if (F) { const cx = camera ? camera.position.x : h?.x ?? 0, near = (q) => q.x > cx - 3 && q.x < cx + 60; for (let r = 0; r < 2; r++) for (const q of F) { if (!near(q)) continue; const L = this.pool[q.kind]; if (!L) continue; let o = null; for (const e of L) if (e.id === q.id) o = e; if (r === 0) { if (o && !o.busy) { o.busy = true; this._one(o, q, dt); A.push(o); } continue; } if (o) continue; for (const e of L) if (!e.busy) { o = e; break; } if (!o) continue; o.id = q.id; o.seen = false; o.mode = null; o.last = null; o.busy = true; this._one(o, q, dt); A.push(o); } }
    for (const k in this.pool) for (const o of this.pool[k]) { if (!o.busy) o.id = null; o.root.visible = o.busy; }
    const s = run.shots; for (const k in this.shots) { const o = this.shots[k]; let n = 0; if (s) for (const q of s) { if (n >= 8) break; const from = this.shots[q.from] ? q.from : this.shots.dayi ? 'dayi' : 'teyze'; if (from !== k) continue; const w = this._leave(q, h); turn(_q, 0, 0.25 * Math.sin(q.a), PI / 2 * 0.8); _r.setFromAxisAngle(_v.set(0, 0, 1), -q.a); _q.premultiply(_r); _m.compose(_a.set(q.x + w.x, q.y + w.y, q.z + w.z), _q, _b.setScalar(o.userData.size || 1)); o.setMatrixAt(n++, _m); } o.visible = n > 0; if (o.count !== n || n) { o.count = n; o.instanceMatrix.needsUpdate = true; } }
  }
  // The game counts a shot from a place near the thrower; it is drawn from the hand that lets it go and comes onto that way in its first half, in a flat bow; one that has missed or bounced off falls back past the hunter: not through him but beside him. → how far beside its place
  _leave(q, h) {
    const M = this.left || (this.left = new WeakMap()), f = q.behind && this.pool[q.from]?.[0]; let w = M.get(q); if (!w) { M.set(q, w = V()); if (f && f.busy && f.mode === 'throw' && f.held >= 0 && q.t < 0.12) w.copy(f.P['slip' + 'LR'[f.held]]).applyMatrix4(f.root.matrixWorld).sub(_a.set(q.x, q.y, q.z)); }
    const k = clamp(q.t / (q.T || 1), 0, 1), r = 1 - S01(0, 0.6, k); _e.copy(w).multiplyScalar(r).setY(w.y * r - (q.behind ? 0.32 * Math.sin(PI * k) : 0));
    if (h && k >= 1) { const d = q.z - h.z; _e.z += (d < 0 ? -1 : 1) * Math.max(0, 1.08 - Math.abs(d)) * (1 - S01(1.0, 2.8, Math.abs(q.x - h.x))); } return _e;
  }
  // The game lets a hunter run from one moment to the next and moves him sideways at a steady pace; what is shown has a weight: it speeds up, slows down and swings across
  _body(o, q, dt) {
    const S = o.see || (o.see = { kind: '', mode: '', t: 0, x: 0, y: 0, z: 0, v: 0, vz: 0, yaw: undefined, gx: undefined, gy: 0, gz: 0 }); S.kind = q.kind; S.mode = q.mode; S.t = q.t; S.yaw = q.yaw; S.gx = q.gx; S.gy = q.gy; S.gz = q.gz;
    if (q.mode === 'ride') { S.x = q.x; S.y = q.y; S.z = q.z; S.v = q.v || 0; S.vz = 0; o.qz = q.z; return q; }      // on the moped he is where the moped is, and leans and pitches with it
    if (o.id !== 'hunter' || !o.seen || q.mode === 'sit' || Math.abs(q.x - S.x) > 3.5) { if (o.seen && Math.abs(q.x - S.x) > 3.5) { o.seen = false; o.last = null; } S.x = q.x; S.y = q.y; S.z = q.z; S.v = q.v || 0; S.vz = 0; S.air = false; S.up = S.dip = S.dv = 0; o.qz = q.z; return S; }
    if (dt > 0) { const vz = (q.z - o.qz) / dt, w = 9, n = dt > 0.02 ? Math.ceil(dt / 0.017) : 1, h = dt / n; o.qz = q.z; let x = S.x - q.x + (q.v || 0) * dt, z = S.z - q.z + vz * dt; for (let i = 0; i < n; i++) { S.v += clamp(-x * w * w + ((q.v || 0) - S.v) * 2 * w, -45, 28) * h; S.vz += clamp(-z * w * w + (vz - S.vz) * 2 * w, -16, 16) * h; x += (S.v - (q.v || 0)) * h; z += (S.vz - vz) * h; } S.x = q.x + Math.min(x, 0.2); S.z = q.z + z; if (S.v < 0) S.v = 0; if (!q.v && S.v < 0.05) S.v = 0; if (Math.abs(S.vz) < 0.02) S.vz = 0; }
    // Down a wall he leaps: up a little, an arc, and the knees take the landing
    const T = this.world.track, g = T ? T.drive(S.x) : q.y; if (T && dt > 0) {
      const down = (at) => S.v * (T.drive(S.x + at) - T.drive(S.x + at + 2)) / 2;      // how fast the street falls away under him
      if (!S.air && S.y - g > 0.1 && T.drive(S.x - 0.4) - T.drive(S.x + 0.35) > 0.8) { S.air = true; S.vy = 0.9 - 0.75 * Math.max(0, down(0.4)); }
      if (S.air) { S.y += S.vy * dt; S.vy -= 20 * dt; if (S.y <= g) { S.air = false; S.dv = Math.min(0, S.vy + Math.max(0, down(-1))) * 0.45; S.dip = 0; } }
      S.up = damp(S.up || 0, (S.air && S.y - g > 0.25) || T.leaps(S.x) ? 1 : 0, 16, dt); if (S.dv || S.dip) { let n = Math.ceil(dt * 240); const h = Math.min(dt, 0.05) / n; while (n-- > 0) { S.dv += (-S.dip * 196 - S.dv * 21) * h; S.dip += S.dv * h; } if (Math.abs(S.dip) < 1e-3 && Math.abs(S.dv) < 1e-2) S.dip = S.dv = 0; }
    } if (!S.air) S.y = g + (S.dip || 0); return S;
  }
  // Who is further away than 8 m (and everybody at low quality) wears the lighter list
  _one(o, q, dt) { q = this._body(o, q, dt); o.update(dt, q, this.world, q); const c = this.eye, d = c ? Math.hypot(q.x - c.x, q.y + 1 - c.y, q.z - c.z) : 0, far = (this.low && o.kind !== 'teyze') || d > (o.far ? 7.5 : 8.2); if (far !== o.far) { o.far = far; show(o.root, far ? 'ride' : 'full'); } }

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
