// Downhill bike rig: drives every joint of a bike file (assets/models/bike_dh.glb, bike_v.glb) from a handful of numbers (contract, section 4).
//   const bike = new BikeRig(gltf.scene.clone(true)); scene.add(bike.root); bike.set({ rear: 0.08, front: 0.05, crank: a });
// Pivots, chain and hose data come from the extras that tools/blender/bike.py and bike_v.py write into the GLB, so model and rig cannot drift apart.
// extras.rig.kind picks the rear suspension: none = one high pivot with link and rocker (bike_dh), 'vpp' = the part that carries the wheel hangs on two links. Lower link
// L1-L2 (node Link), upper link U1-U2 (node Rocker), swingarm between L2 and U2; the eye K of the shock sits on the lower link (bike_v) or, with eye: 'upper', on the upper one.
// A Horst link is the same thing: L1 main pivot, L2 pivot in front of the axle (Link = chainstay), Swingarm = seat stay with the axle, Rocker = rocker on the seat tube.
// set() allocates nothing and skips every part whose inputs did not change.
import * as THREE from 'three';
import { applyPaint } from './paint.js';
import { FINISH } from './shine.js';
import { patch } from './globals.js';

const PI = Math.PI, TAU = PI * 2, wrap = (a) => a - TAU * Math.round(a / TAU), mod = (a, m) => ((a % m) + m) % m;
const _q = new THREE.Quaternion(), _w = new THREE.Quaternion(), _v = new THREE.Vector3();

// Ready-made colourways. A slot is [main, second, accent, lettering]; slots that are missing are derived from Frame (see setPaint).
export const LIVERIES = {
  takim:  { Frame: ['#12a5a8', '#10202b', '#ff5a1f', '#f6f3ea'] },                                                                        // factory team
  kirmizi:{ Frame: ['#c81e2b', '#15161a', '#f4f1ea', '#f4f1ea'], Fork: ['#15161a', '#c81e2b', '#f4f1ea', '#f4f1ea'], Accent: ['#d9a441'], Spring: ['#c81e2b'] },
  gece:   { Frame: ['#22252b', '#0d0e11', '#c9f227', '#eef0f2'], Accent: ['#c9f227'], Spring: ['#c9f227'] },
  kar:    { Frame: ['#eef1f3', '#7fb4dc', '#e8442e', '#12161d'], Fork: ['#eef1f3', '#7fb4dc', '#e8442e', '#12161d'], Rim: ['#17191c', '#7fb4dc', '#e8442e', '#eef1f3'], Accent: ['#2f6fb5'], Spring: ['#e8442e'] },
  mor:    { Frame: ['#5b2ea6', '#1a1030', '#ffb52e', '#fff6e2'], Accent: ['#ffb52e'], Spring: ['#ffb52e'] },
  kum:    { Frame: ['#c9a26b', '#2b2a24', '#d1452b', '#f7efdf'], Accent: ['#3a3b3d'], Spring: ['#d1452b'] },
};
const slots = (s) => {                                                    // completes a scheme
  const F = s.Frame || s['*']; if (!F) return s; const [a, b, c, d] = F, A = s.Accent || [c];
  return { ...s, Frame: F, Fork: s.Fork || [b, a, c, d], Rim: s.Rim || ['#101113', '#101113', c, '#101113'], Tyre: s.Tyre || [d], Accent: A, Spring: s.Spring || A, Stanchion: s.Stanchion || ['#dca044'], Plate: s.Plate || ['#f4f4f0', c, '#111316'] };
};
// Tyres: [lettering, side wall (none: black rubber)]. The red channel of the ORM picture says where they are (Art.o in tools/blender/bike.py: 1 nothing, 0.5 side wall, 0 lettering); the rubber below keeps its grain and its shade, so the colours are given as multiples of TYRE_WALL
const WALL = new THREE.Color('#26272a'), over = (v, c) => (c ? v.set(c).setRGB(v.r / WALL.r, v.g / WALL.g, v.b / WALL.b, THREE.LinearSRGBColorSpace) : v.setRGB(1, 1, 1, THREE.LinearSRGBColorSpace));
// Finish of the four colours of a slot (names from FINISH): given by the scheme in `fin`, otherwise glossy frame and fork, satin rims
const FINS = { Rim: ['saten', 'parlak', 'parlak', 'parlak'] }, finOf = (s, slot, bare) => { const f = [].concat(s?.fin?.[slot] || FINS[slot] || 'parlak'); return [0, 1, 2, 3].map((i) => { const n = f[i] || f[0], q = FINISH[n] || FINISH.parlak; return bare && q[3] > 0 ? FINISH[q[1] ? 'saten_metal' : 'metalik'] : q; }); };
// Metres per unit of the pictures of a paint: the weave of the carbon and the flakes have a true size
function metres(g) { const P = g.attributes.position, T = g.attributes.uv, I = g.index, n = (I ? I.count : P.count) / 3, i = (t) => (I ? I.getX(t) : t); let p = 0, u = 0; for (let k = 0; k < n; k += Math.ceil(n / 600)) { const a = i(k * 3), b = i(k * 3 + 1), l = Math.hypot(T.getX(a) - T.getX(b), T.getY(a) - T.getY(b)); if (l < 1e-4) continue; u += l; p += Math.hypot(P.getX(a) - P.getX(b), P.getY(a) - P.getY(b), P.getZ(a) - P.getZ(b)); } return u ? p / u : 1; }

// Fork, wheels, cranks, bar … are the same on every bike and live once, in assets/models/bike_parts.glb. fit() hangs them into the nodes of a frame file (assets/models/bike_<id>.glb).
export function fit(frame, parts) {
  const at = {}; frame.traverse((o) => { if (o.name && !at[o.name]) at[o.name] = o; }); for (const o of [...(parts.getObjectByName('BikeParts')?.children || [])]) if (at[o.name]) at[o.name].add(...(o.isMesh ? [o] : o.children));
  let rig; frame.traverse((o) => { rig ||= o.userData.rig; }); if (rig) (parts.getObjectByName('BikeParts')?.userData.hoses || []).forEach(({ p, c }, i) => { const h = rig.hoses[i]; if (h) [...p, ...(c ? [c[h.p[3][2] > 0 ? 0 : 1]] : [])].forEach((q, j) => { h.p[j] = q; }); });   // where the hoses start at the levers and how they pass the fork is known by the shared file
  return frame;
}

// The given triangles of a geometry with only the corners they need
function part(g, I) {
  const map = new Map(), J = I.map((i) => { let k = map.get(i); if (k === undefined) map.set(i, k = map.size); return k; }), r = new THREE.BufferGeometry(); for (const k in g.attributes) { const a = g.attributes[k], n = a.itemSize, A = new (a.array.constructor)(map.size * n), b = new THREE.BufferAttribute(A, n, a.normalized); for (const [i, j] of map) for (let c = 0; c < n; c++) b.setComponent(j, c, a.getComponent(i, c)); r.setAttribute(k, b); } r.setIndex(J); return r;
}
// Two shallow cones from the hub flanges (z = hi, lo) to the rim, and a skin right over the knobs of the tyre; about 700 triangles
const SKIN = [[0.3436, -0.0333], [0.3516, -0.0282], [0.3580, -0.0188], [0.3607, -0.0075], [0.3607, 0.0075], [0.3580, 0.0188], [0.3516, 0.0282], [0.3436, 0.0333]];
function wheelDisc(hi, lo) {
  const P = [], N = [], T = [], I = [], add = (prof, seg, v0, v1) => {
    const b = P.length / 3, m = prof.length; for (let i = 0; i <= seg; i++) for (let j = 0; j < m; j++) { const a = -i / seg * TAU, [r0, z] = prof[j], r = r0 / Math.cos(Math.PI / seg), p = prof[Math.max(0, j - 1)], q = prof[Math.min(m - 1, j + 1)], l = Math.hypot(q[0] - p[0], q[1] - p[1]), nr = (q[1] - p[1]) / l, nz = -(q[0] - p[0]) / l; P.push(r * Math.cos(a), r * Math.sin(a), z); N.push(nr * Math.cos(a), nr * Math.sin(a), nz); T.push(i / seg, v0 + (v1 - v0) * j / (m - 1)); }
    for (let i = 0; i < seg; i++) for (let j = 0; j < m - 1; j++) { const q = b + i * m + j; I.push(q, q + 1, q + m, q + 1, q + m + 1, q + m); }
  };
  add([[0.277, 0.003], [0.15, hi * 0.52], [0.034, hi]], 32, 0.49, 0.01); add([[0.034, lo], [0.15, lo * 0.52], [0.277, -0.003]], 32, 0.01, 0.49); add(SKIN, 48, 0.51, 0.99);
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(T, 2)); g.setIndex(I); return g;
}
// Its picture, u around the wheel. Lower half: spokes, dense at the hub (v 0), thin at the rim (0.5); upper half: tread from side to side
let smearT = null;
function smear() {
  if (smearT) return smearT; const W = 512, H = 64, c = document.createElement('canvas'); c.width = W; c.height = H; const g = c.getContext('2d'), im = g.createImageData(W, H), h = (n) => { const x = Math.sin(n * 12.9898) * 43758.5453; return x - Math.floor(x); }, known = new Map(), wave = (x, n, k) => { const q = k * 1024 + Math.round(x * W); let s = known.get(q); if (s !== undefined) return s; s = 0; for (let j = 1; j <= n; j++) s += Math.sin(x * TAU * Math.round(3 + 40 * h(j + k)) + 9 * h(j + k + 50)); known.set(q, s /= Math.sqrt(n)); return s; };      // (the same all the way down a column: worked out once)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const o = (y * W + x) * 4, u = x / W, low = y < H / 2, v = low ? (y + 0.5) / (H / 2) : (y + 0.5 - H / 2) / (H / 2); let r, a;
    if (low) { const R = 0.034 + 0.25 * v; a = Math.min(0.6, 0.028 / R) * (1 + 0.42 * wave(u, 6, 3)); r = 74 + 22 * wave(u, 5, 9); }
    else { const z = Math.abs(v * 2 - 1), lane = z < 0.04 ? 0 : z < 0.42 ? 1 : z < 0.47 ? 0.15 : z < 0.72 ? 0.72 : z < 0.77 ? 0.2 : 0.95; r = 26 + 26 * lane + 5 * wave(u, 6, 20 + Math.floor(z * 7)); a = 0.8 * Math.min(1, (1 - z) * 9); }
    im.data[o] = r; im.data[o + 1] = r + 1; im.data[o + 2] = r + 4; im.data[o + 3] = 255 * Math.max(0, Math.min(1, a));
  }
  g.putImageData(im, 0, 0); const t = smearT = new THREE.CanvasTexture(c); t.flipY = false; t.wrapS = THREE.RepeatWrapping; t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4; return t;
}

// Coil spring that stands along y: radius of its wire and distance of its windings (from the skin of the wire: 2 pi r times its length)
function wire(node) {
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(); let lo = 1, hi = 0, y0 = 1, y1 = -1, skin = 0;
  node.traverse((o) => {
    const g = o.isMesh && o.geometry, P = g && g.attributes.position; if (!P) return; for (let i = 0; i < P.count; i++) { const r = Math.hypot(P.getX(i), P.getZ(i)), y = P.getY(i); lo = Math.min(lo, r); hi = Math.max(hi, r); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    for (let i = 0; g.index && i < g.index.count; i += 3) { a.fromBufferAttribute(P, g.index.getX(i)); b.fromBufferAttribute(P, g.index.getX(i + 1)).sub(a); c.fromBufferAttribute(P, g.index.getX(i + 2)).sub(a); skin += b.cross(c).length() / 2; }
  });
  const r = hi > lo ? Math.min(0.008, (hi - lo) / 2) : 0; return { r, pitch: skin ? (y1 - y0) / (skin / (TAU * TAU * r * (lo + hi) / 2)) : 1 };
}

export class BikeRig {
  constructor(scene) {
    let bike = null; scene.traverse((o) => { if (o.userData.rig) bike = o; }); if (!bike) throw new Error('BikeRig: not a bike made by tools/blender/bike.py or bike_v.py'); const G = bike.userData.rig;
    const n = (this.nodes = {}); bike.traverse((o) => { if (o.name && !n[o.name]) n[o.name] = o; });
    // root › Bike (frame and everything on it, turns with `whip`) + Steer (bar, fork, front wheel) + Hoses (bridge between the two)
    this.coil ||= { value: new THREE.Vector2(0, 1) }; this.root = new THREE.Group(); this.root.name = 'BikeRig'; this.G = G; this.bike = bike; this.root.add(bike, n.Steer, n.Hoses);
    this.axis = new THREE.Vector3(...G.SU, 0).normalize(); this.head = new THREE.Vector3(...G.HT, 0); this.lever = G.lever && n.LeverR && n.LeverL ? new THREE.Vector3(...G.lever) : null; this.mats = new Map();
    this.root.traverse((o) => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; o.material = Array.isArray(o.material) ? o.material.map((m) => this._own(m)) : this._own(o.material); const u = o.material.userData?.paint?.m; if (u && u.value === 1 && o.geometry.attributes.uv) u.value = metres(o.geometry); } });
    this._spin();
    const at = (name, parent, x = 0, y = 0, z = 0) => { const o = new THREE.Object3D(); o.name = name; o.position.set(x, y, z); parent.add(o); return o; };
    this.anchors = {
      gripR: n.gripR, gripL: n.gripL, saddle: n.saddle, plate: n.plate, pedalR: at('topR', n.PedalR, 0, 0.010), pedalL: at('topL', n.PedalL, 0, 0.010),
      rearAxle: at('axleR', bike, ...G.A), frontAxle: at('axleF', n.ForkLower),
    };
    this._initLinkage(); this._initChain(); this._initHoses(); this.low0 = n.ForkLower.position.clone(); this.last = { rear: NaN, crank: NaN, front: NaN, steer: NaN, whip: NaN };
    this.scheme = null; this.number = '16'; this._plate(); this.set({});
  }

  // --- pose ----------------------------------------------------------------------------------------------------------
  set({ rear = 0, front = 0, steer = 0, crank = 0, rearSpin = 0, frontSpin = 0, whip = 0, pedalR = 0, pedalL = 0, brake = 0 }) {
    const n = this.nodes, L = this.last; rear = Math.min(0.2, Math.max(0, rear)); front = Math.min(0.2, Math.max(0, front));
    if (rear !== L.rear) this._rear(rear);
    if (rear !== L.rear || crank !== L.crank) this._chain(rear, crank);
    if (brake !== L.brake && this.lever) { n.LeverR.quaternion.setFromAxisAngle(this.lever, -0.24 * brake); n.LeverL.quaternion.setFromAxisAngle(this.lever, 0.24 * brake); L.brake = brake; }      // 18 mm at the tip
    n.Crank.rotation.z = -crank; n.PedalR.rotation.z = crank + pedalR; n.PedalL.rotation.z = crank + pedalL;
    n.RearWheel.rotation.z = -rearSpin - this.sw; n.FrontWheel.rotation.z = -frontSpin; if (this.spin) this._blur(rearSpin, frontSpin);
    if (whip !== L.whip || steer !== L.steer) { const x = Math.min(1, Math.max(0, (Math.abs(wrap(steer - whip)) - 0.8) / 0.55)); n.NumberPlate.rotation.z = 1.66 * x * x * (3 - 2 * x); }      // folds up over the bar before it meets the frame
    if (whip !== L.whip) { _w.setFromAxisAngle(this.axis, whip); this.bike.quaternion.copy(_w); this.bike.position.copy(this.head).applyQuaternion(_w).negate().add(this.head); }
    if (steer !== L.steer) n.Steer.quaternion.setFromAxisAngle(this.axis, steer);
    if (front !== L.front) n.ForkLower.position.copy(this.low0).addScaledVector(this.axis, front);
    if (whip !== L.whip || steer !== L.steer || front !== L.front) this._hoses(steer, whip, front);
    L.rear = rear; L.crank = crank; L.front = front; L.steer = steer; L.whip = whip;
  }

  // --- turning wheels --------------------------------------------------------------------------------------------------
  // A fast wheel turns up to 40 degrees from picture to picture: spokes would flicker. They get a material of their own that fades out, and a thin
  // disc of smeared spokes and a sleeve of smeared knobs over the tread fade in; the stripes of the rim run together in the shader.
  _spin() {
    const n = this.nodes, v = _v, m4 = new THREE.Matrix4(); let parts = null; n.RearWheel?.traverse((o) => { if (o.isMesh && o.material.name === 'Parts') parts = o.material; }); if (!parts || !n.FrontWheel || typeof document === 'undefined') return;
    const S = parts.clone(); S.name = 'Spokes'; S.transparent = true; const D = new THREE.MeshStandardMaterial({ name: 'SpinDisc', map: smear(), transparent: true, depthWrite: false, roughness: 0.75, metalness: 0 }), uk = { value: 0 }; let found = 0;
    for (const w of [n.RearWheel, n.FrontWheel]) {
      w.updateMatrixWorld(true); let hi = 0, lo = 0; const list = []; w.traverse((o) => { if (o.isMesh && o.material === parts) list.push(o); });
      for (const o of list) {
        const g = o.geometry, P = g.attributes.position, I = g.index, N = I ? I.count : P.count, X = new Float32Array(P.count * 3), a = [], b = []; m4.copy(w.matrixWorld).invert().multiply(o.matrixWorld); for (let i = 0; i < P.count; i++) { v.fromBufferAttribute(P, i).applyMatrix4(m4); X[i * 3] = v.x; X[i * 3 + 1] = v.y; X[i * 3 + 2] = v.z; }
        for (let t = 0; t < N; t += 3) {                                      // spokes: the only triangles longer than 15 cm; nipples and valve: right below the rim
          const q = [0, 1, 2].map((j) => (I ? I.getX(t + j) : t + j)), e = q.map((i, j) => { const k = q[(j + 1) % 3]; return Math.hypot(X[i * 3] - X[k * 3], X[i * 3 + 1] - X[k * 3 + 1], X[i * 3 + 2] - X[k * 3 + 2]); }), R = q.map((i) => Math.hypot(X[i * 3], X[i * 3 + 1]));
          const long = Math.max(...e) > 0.15, on = long || (Math.min(...R) > 0.235 && Math.max(...R) < 0.29 && q.every((i) => Math.abs(X[i * 3 + 2]) < 0.012)); (on ? b : a).push(...q); if (long) for (const i of q) { hi = Math.max(hi, X[i * 3 + 2]); lo = Math.min(lo, X[i * 3 + 2]); }
        }
        if (!b.length) continue; found++; o.geometry = part(g, a); const c = new THREE.Mesh(part(g, b), S); c.name = w.name + 'Spokes'; c.position.copy(o.position); c.quaternion.copy(o.quaternion); c.scale.copy(o.scale); if (o === w) { c.position.set(0, 0, 0); c.quaternion.identity(); c.scale.set(1, 1, 1); w.add(c); } else o.parent.add(c);
      }
      const d = new THREE.Mesh(wheelDisc(hi || 0.034, lo || -0.034), D); d.name = 'Spin' + w.name; d.position.copy(w.position); w.parent.add(d); n[d.name] = d;
    }
    for (const m of this.mats.values()) if (m.name === 'PAINT_Rim' && m.map) patch(m, (s) => { s.uniforms.uSpin = uk; s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nuniform float uSpin;').replace('vec3 paintMask = texture2D( map, vMapUv ).rgb;', `vec3 paintMask = vec3( 0.0 );
          if( uSpin > 0.01 ){ for( int i = 0; i < 6; i ++ ) paintMask += texture2D( map, vMapUv + vec2( ( float( i ) - 2.5 ) / 6.0 * uSpin, 0.0 ), uSpin * 2.0 ).rgb; paintMask *= vec3( vec2( 1.0 - 0.7 * uSpin ), 1.0 ) / 6.0; } else paintMask = texture2D( map, vMapUv ).rgb;`); }, 'rimspin');
    this.mats.set(S, S); this.mats.set(D, D); S.userData = {}; D.visible = false; this.spin = found ? { S, D, uk, k: 0, rear: 0 } : null;
  }
  // How much smears depends on the turn between two pictures, so slow motion shows the spokes again
  _blur(rear, front) {
    const q = this.spin, n = this.nodes, d = Math.abs(rear - q.rear), x = d > 3 ? q.k : Math.min(1, Math.max(0, (d - 0.14) / 0.24)); q.rear = rear; q.k += (x * x * (3 - 2 * x) - q.k) * 0.3; if (q.k < 0.004) q.k = 0; const k = q.k, o = Math.min(1, Math.max(0, (0.95 - k) / 0.6));
    q.S.opacity = o; q.S.visible = o > 0.02; q.D.opacity = k; q.D.visible = k > 0.02; q.uk.value = k; n.SpinRearWheel.rotation.z = -rear * 0.15 - this.sw; n.SpinFrontWheel.rotation.z = -front * 0.15;
    if (q.D.visible && !q.air) { q.air = true; this.root.traverse((m) => { if (m.material === q.D) m.castShadow = false; }); }      // light passes between the spokes
  }

  // --- rear suspension -------------------------------------------------------------------------------------------------
  // arm: pose of the swingarm in the frame. Its pivot rests at (px, py), is now at (x, y), and the arm has turned by th.
  _initLinkage() {
    const G = this.G, k = (this.k = {}), at = (a, b) => Math.atan2(b[1] - a[1], b[0] - a[0]), d = (a, b) => Math.hypot(b[0] - a[0], b[1] - a[1]); this.vpp = G.kind === 'vpp'; const [px, py] = this.vpp ? G.L2 : G.P, [top, low] = this.vpp ? [G.M, G.K] : [G.U, G.M];
    this.arm = { px, py, x: px, y: py, th: 0 }; k.aU = at(top, low); k.s0 = G.spring[0]; k.s1 = d(top, low) - G.spring[1]; k.len = d(top, low) - k.s0 - k.s1; k.wire = wire(this.nodes.ShockSpring);
    if (this.vpp) this._initVpp(at, d); else { const { P, T, S, R, A } = G; k.L = d(P, A); k.a0 = PI - Math.asin((A[1] - P[1]) / k.L); k.r2 = d(R, S) ** 2; k.l2 = d(T, S) ** 2; k.aS = at(R, S); k.aL = at(T, S); k.side = Math.sign((T[0] - R[0]) * (S[1] - R[1]) - (T[1] - R[1]) * (S[0] - R[0])); }
  }
  // Pose of the swingarm when the rear axle has risen by `rear`
  _arm(rear) {
    const { P, A } = this.G, k = this.k, q = this.arm; if (this.vpp) this._vppAt(this._vppAngle(rear)); else q.th = PI - Math.asin((A[1] + rear - P[1]) / k.L) - k.a0; this.sw = q.th; return q;
  }
  _rear(rear) {
    const G = this.G, { A } = G, k = this.k, n = this.nodes, q = this._arm(rear), c = Math.cos(q.th), s = Math.sin(q.th), at = (x, y) => (_v.set(q.x + c * (x - q.px) - s * (y - q.py), q.y + s * (x - q.px) + c * (y - q.py), 0), _v); let tx, ty, bx, by;
    if (this.vpp) { n.Link.rotation.z = k.a; n.Rocker.rotation.z = k.up; n.ShockShaft.position.set(k.kx, k.ky, 0); [tx, ty] = G.M; bx = k.kx; by = k.ky; }      // links about their frame pivots, shock from the frame to the lower link
    else {                                                                 // swingarm P-A carries the link pin T; link T-S turns the rocker about R; rocker end U squeezes the shock against M
      const { T, R, U, M } = G, { x, y } = at(T[0], T[1]), dx = x - R[0], dy = y - R[1], d = Math.hypot(dx, dy), a = (d * d + k.r2 - k.l2) / (2 * d), h = k.side * Math.sqrt(Math.max(0, k.r2 - a * a));
      const sx = (a * dx - h * dy) / d, sy = (a * dy + h * dx) / d, ro = wrap(Math.atan2(sy, sx) - k.aS), cr = Math.cos(ro), sr = Math.sin(ro); tx = R[0] + cr * (U[0] - R[0]) - sr * (U[1] - R[1]); ty = R[1] + sr * (U[0] - R[0]) + cr * (U[1] - R[1]); bx = M[0]; by = M[1];
      n.Rocker.rotation.z = ro; n.Link.position.set(x, y, 0); n.Link.rotation.z = wrap(Math.atan2(R[1] + sy - y, R[0] + sx - x) - k.aL);
    }
    n.Swingarm.position.set(q.x, q.y, 0); n.Swingarm.rotation.z = q.th; const sh = wrap(Math.atan2(by - ty, bx - tx) - k.aU); this.shock = Math.hypot(bx - tx, by - ty);
    n.ShockBody.position.set(tx, ty, 0); n.ShockBody.rotation.z = n.ShockShaft.rotation.z = sh; const co = n.ShockSpring.scale.y = (this.shock - k.s0 - k.s1) / k.len; this.coil.value.set(Math.min(k.wire.r, 0.49 * k.wire.pitch * co) / co - k.wire.r, co); this.anchors.rearAxle.position.copy(at(A[0], A[1]));
  }
  // Virtual pivot: lower link L1-L2 (it also carries the eye K of the shock), upper link U1-U2, the swingarm between L2 and U2. The angle of the lower link
  // is the free one; which angle lifts the axle by `rear` is looked up in a table and made exact with a few secant steps.
  _initVpp(at, d) {
    const { L1, L2, U1, U2, A } = this.G, k = this.k, K = (k.n = 40); k.d2 = d(L2, U2) ** 2; k.u2 = d(U1, U2) ** 2; k.aD = at(L2, U2); k.aUp = at(U1, U2); k.side = Math.sign((U1[0] - L2[0]) * (U2[1] - L2[1]) - (U1[1] - L2[1]) * (U2[0] - L2[0])); k.tab = new Float64Array(K + 1);
    let a = 0, y = 0; const step = -0.0025; for (let i = 1; i <= K; i++) { const want = (0.2 * i) / K; for (let j = 0; j < 4000 && y < want; j++) { a += step; const z = this._vppAt(a) - A[1]; if (!(z > y)) throw new Error('BikeRig: rear suspension locks up'); if (z >= want) { k.tab[i] = a - (step * (z - want)) / (z - y); } y = z; } if (!k.tab[i]) k.tab[i] = a; }
  }
  // Lower link turned by a (radians, negative = upwards at the back): sets arm and links, returns the height of the axle
  _vppAt(a) {
    const { L1, L2, U1, K, A } = this.G, k = this.k, q = this.arm, c = Math.cos(a), s = Math.sin(a), x = L1[0] + c * (L2[0] - L1[0]) - s * (L2[1] - L1[1]), y = L1[1] + s * (L2[0] - L1[0]) + c * (L2[1] - L1[1]);
    const dx = U1[0] - x, dy = U1[1] - y, d = Math.hypot(dx, dy), e = (d * d + k.d2 - k.u2) / (2 * d), h = k.side * Math.sqrt(Math.max(0, k.d2 - e * e)), ux = x + (e * dx - h * dy) / d, uy = y + (e * dy + h * dx) / d;
    q.x = x; q.y = y; q.th = wrap(Math.atan2(uy - y, ux - x) - k.aD); k.a = a; k.up = wrap(Math.atan2(uy - U1[1], ux - U1[0]) - k.aUp); const high = this.G.eye === 'upper', O = high ? U1 : L1, ce = high ? Math.cos(k.up) : c, se = high ? Math.sin(k.up) : s; k.kx = O[0] + ce * (K[0] - O[0]) - se * (K[1] - O[1]); k.ky = O[1] + se * (K[0] - O[0]) + ce * (K[1] - O[1]);
    return y + Math.sin(q.th) * (A[0] - L2[0]) + Math.cos(q.th) * (A[1] - L2[1]);
  }
  _vppAngle(rear) {
    const k = this.k, want = this.G.A[1] + rear, f = (rear / 0.2) * k.n, i = Math.min(k.n - 1, Math.floor(f)); let a = k.tab[i] + (k.tab[i + 1] - k.tab[i]) * (f - i), b = a - 1e-4, ya = this._vppAt(a) - want; if (Math.abs(ya) < 1e-9) return a;
    for (let j = 0; j < 6; j++) { const yb = this._vppAt(b) - want; if (Math.abs(yb) < 1e-9 || yb === ya) return b; const t = b - (yb * (b - a)) / (yb - ya); a = b; ya = yb; b = t; } return b;
  }

  // --- chain ---------------------------------------------------------------------------------------------------------
  // Closed belt round chainring › tension jockey › guide jockey › cog (› idler, if the bike has one). The derailleur cage swings so that the length never changes.
  _initChain() {
    const C = this.G.chain, r = (t) => (t * C.pitch) / TAU, n = (this.cn = C.idler ? 5 : 4), c = (this.c = { r: [r(C.ring), r(C.jockey), r(C.jockey), r(C.cog), r(C.idler || 1)], s: [1, 1, -1, 1, 1], x: new Float64Array(5), y: new Float64Array(5), a0: new Float64Array(5), len: new Float64Array(10), px: new Float64Array(5), py: new Float64Array(5), qx: new Float64Array(5), qy: new Float64Array(5), out: new Float64Array(5) });
    const K = (this.K = 40), rest = C.cage[1], goal = C.links * C.pitch, f = (t) => this._path(t.cage) - goal; for (const q of ['cage', 'cog', 'idl', 'jt', 'jg']) c[q] = new Float64Array(K + 1);
    this._arm(0); this._path(rest); c.off = mod((c.a0[0] - 3 * PI / C.ring) * c.r[0], 2 * C.pitch);
    for (let i = 0, a = rest; i <= K; i++) {                                // cage angle and tooth phases over the travel
      this._arm((0.2 * i) / K); for (let j = 0; j < 30; j++) { const e = f({ cage: a }), g = (f({ cage: a + 1e-5 }) - e) / 1e-5, d = Math.max(-0.1, Math.min(0.1, -e / g)); a += d; if (Math.abs(d) < 1e-9) break; }
      c.cage[i] = a; this._path(a);
      const phase = (k, t, prev) => { let s = 0; for (let j = 0; j < 2 * k; j++) s += c.len[j]; const p = TAU / t, u = mod((s + c.len[2 * k] / 2 - c.off) / C.pitch, 1), z = c.a0[k] + c.s[k] * ((u - 0.5) * p - c.len[2 * k] / 2 / c.r[k]); return i ? z - p * Math.round((z - prev) / p) : z - p * Math.round(z / p); };
      c.cog[i] = phase(3, C.cog, c.cog[i - 1]); if (n > 4) c.idl[i] = phase(4, C.idler, c.idl[i - 1]); c.jt[i] = phase(1, C.jockey, c.jt[i - 1]); c.jg[i] = phase(2, C.jockey, c.jg[i - 1]);
    }
    const m = this.nodes.Chain; m.frustumCulled = false; m.instanceMatrix.setUsage(THREE.DynamicDrawUsage); this.teeth = C.ring;
  }
  // Tangents and arcs of the belt for the present pose of the swingarm and cage angle cage; returns its length.
  _path(cage) {
    const { P, A, chain: C } = this.G, c = this.c, { x, y, r, s, len } = c, q = this.arm, n = this.cn, co = Math.cos(q.th), si = Math.sin(q.th), gx = C.guide[0] - q.px, gy = C.guide[1] - q.py, ax = A[0] - q.px, ay = A[1] - q.py;
    x[0] = y[0] = 0; x[2] = q.x + co * gx - si * gy; y[2] = q.y + si * gx + co * gy; x[1] = x[2] + C.cage[0] * Math.cos(cage); y[1] = y[2] + C.cage[0] * Math.sin(cage); x[3] = q.x + co * ax - si * ay; y[3] = q.y + si * ax + co * ay; if (n > 4) { x[4] = P[0]; y[4] = P[1]; }
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n, dx = x[j] - x[i], dy = y[j] - y[i], t = Math.atan2(dy, dx) + Math.asin((s[j] * r[j] - s[i] * r[i]) / Math.hypot(dx, dy)), nx = Math.sin(t), ny = -Math.cos(t);
      c.px[i] = x[i] - s[i] * r[i] * nx; c.py[i] = y[i] - s[i] * r[i] * ny; c.qx[i] = x[j] - s[j] * r[j] * nx; c.qy[i] = y[j] - s[j] * r[j] * ny;
      c.out[i] = Math.atan2(-s[i] * ny, -s[i] * nx); c.a0[j] = Math.atan2(-s[j] * ny, -s[j] * nx); len[2 * i + 1] = Math.hypot(c.qx[i] - c.px[i], c.qy[i] - c.py[i]);
    }
    let L = 0; for (let i = 0; i < n; i++) { len[2 * i] = mod((c.a0[i] - c.out[i]) * s[i], TAU) * r[i]; L += len[2 * i] + len[2 * i + 1]; }
    return L;
  }
  _chain(rear, crank) {
    const C = this.G.chain, c = this.c, n = this.nodes, K = this.K, f = (rear / 0.2) * K, i0 = Math.min(K - 1, Math.floor(f)), u = f - i0, mix = (a) => a[i0] + (a[i0 + 1] - a[i0]) * u;
    const cage = mix(c.cage), L = this._path(cage), M = n.Chain.instanceMatrix, m = M.array, N = C.links, zs = C.inner[0];
    const roll = crank * C.ring, tilt = cage - C.cage[1]; n.JockeyT.rotation.z = mix(c.jt) - roll / C.jockey - tilt; n.JockeyG.rotation.z = mix(c.jg) + roll / C.jockey - tilt;
    n.DerCage.rotation.z = tilt - this.sw; n.Cassette.rotation.z = mix(c.cog) - roll / C.cog - this.sw; if (n.Idler) n.Idler.rotation.z = mix(c.idl) - roll / C.idler;
    // walk along the belt; links alternate, so the offset only has to run over two pitches
    let s = mod(c.off + (crank / TAU) * C.ring * C.pitch, 2 * C.pitch), g = 0, base = 0, X = 0, Y = 0; const step = L / N, last = 2 * this.cn - 1;
    for (let i = 0; i <= N; i++, s += step) {
      let q = s; if (q >= L) q -= L; if (q < base) { g = 0; base = 0; } while (g < last && q > base + c.len[g]) base += c.len[g++];
      const e = g >> 1, t = q - base; let px, py;
      if (g & 1) { const v = t / c.len[g]; px = c.px[e] + (c.qx[e] - c.px[e]) * v; py = c.py[e] + (c.qy[e] - c.py[e]) * v; } else { const a = c.a0[e] - (c.s[e] * t) / c.r[e]; px = c.x[e] + c.r[e] * Math.cos(a); py = c.y[e] + c.r[e] * Math.sin(a); }
      if (i) { const o = (i - 1) * 16, dx = px - X, dy = py - Y, d = 1 / Math.sqrt(dx * dx + dy * dy); m[o] = dx * d; m[o + 1] = dy * d; m[o + 4] = -dy * d; m[o + 5] = dx * d; m[o + 10] = i & 1 ? 1 : zs; m[o + 12] = X; m[o + 13] = Y; m[o + 14] = C.z; }
      X = px; Y = py;
    }
    M.needsUpdate = true;
  }

  // --- hoses ---------------------------------------------------------------------------------------------------------
  // Bezier hoses between bar, fork and frame. In a barspin or tailwhip the frame ends let go and rest on the fork crown.
  _initHoses() {
    const H = (this.H = this.G.hoses.map((h) => ({ ...h, p: h.p.map((q) => new THREE.Vector3(...q).sub(this.head)) }))), n = (this.hn = 20), k = (this.hk = 6), nv = H.length * n * k, src = this.nodes.Hoses.geometry, g = new THREE.BufferGeometry(), idx = [];
    this.rest = this.G.rest.map((q) => new THREE.Vector3(...q).sub(this.head)); this.hp = [0, 1, 2, 3].map(() => new THREE.Vector3());
    for (let h = 0; h < H.length; h++) for (let i = 0; i < n - 1; i++) for (let j = 0; j < k; j++) { const o = (h * n + i) * k, a = o + j, b = o + ((j + 1) % k), c = a + k, d = b + k; idx.push(a, b, d, a, d, c); }
    g.setIndex(idx); for (const [name, size] of [['position', 3], ['normal', 3]]) g.setAttribute(name, new THREE.BufferAttribute(new Float32Array(nv * size), size).setUsage(THREE.DynamicDrawUsage));
    for (const name of ['uv', 'color']) { const a = src.attributes[name]; if (!a) continue; const A = new Float32Array(nv * a.itemSize); for (let i = 0; i < nv; i++) for (let j = 0; j < a.itemSize; j++) A[i * a.itemSize + j] = a.getComponent(0, j); g.setAttribute(name, new THREE.BufferAttribute(A, a.itemSize)); }
    this.ring = Array.from({ length: k }, (_, j) => [Math.cos((j / k) * TAU), Math.sin((j / k) * TAU)]); this.nodes.Hoses.geometry = g; this.nodes.Hoses.frustumCulled = false;
  }
  _hoses(steer, whip, front) {
    const g = this.nodes.Hoses.geometry, P = g.attributes.position.array, N = g.attributes.normal.array, n = this.hn, k = this.hk, [a, b, c, d] = this.hp, x = Math.min(1, Math.max(0, (Math.abs(wrap(steer - whip)) - 1.0) / 0.9)), loose = x * x * (3 - 2 * x); let o = 0;
    _q.setFromAxisAngle(this.axis, steer); _w.setFromAxisAngle(this.axis, whip);
    for (const h of this.H) {
      for (let i = 0; i < 4; i++) {
        const p = this.hp[i].copy(h.p[i]), node = i < 2 ? h.a : h.b;
        if (node === 'Frame') { p.applyQuaternion(_w); if (loose) p.lerp(_v.copy(this.rest[i - 2]).applyQuaternion(_q), loose); } else { if (node === 'ForkLower') p.addScaledVector(this.axis, front); p.applyQuaternion(_q); }
        p.add(this.head);
      }
      let nx = 0, ny = 0, nz = 1;                                            // parallel transport keeps the tube from twisting
      for (let i = 0; i < n; i++) {
        const t = i / (n - 1), u = 1 - t, A = u * u * u, B = 3 * u * u * t, C = 3 * u * t * t, D = t * t * t, E = 3 * u * u, F = 6 * u * t, I = 3 * t * t;
        const px = A * a.x + B * b.x + C * c.x + D * d.x, py = A * a.y + B * b.y + C * c.y + D * d.y, pz = A * a.z + B * b.z + C * c.z + D * d.z;
        let tx = E * (b.x - a.x) + F * (c.x - b.x) + I * (d.x - c.x), ty = E * (b.y - a.y) + F * (c.y - b.y) + I * (d.y - c.y), tz = E * (b.z - a.z) + F * (c.z - b.z) + I * (d.z - c.z), l = 1 / (Math.sqrt(tx * tx + ty * ty + tz * tz) || 1); tx *= l; ty *= l; tz *= l;
        if (!i && Math.abs(tz) > 0.9) { nx = 0; ny = 1; nz = 0; }
        l = nx * tx + ny * ty + nz * tz; nx -= l * tx; ny -= l * ty; nz -= l * tz; l = 1 / (Math.sqrt(nx * nx + ny * ny + nz * nz) || 1); nx *= l; ny *= l; nz *= l; const bx = ty * nz - tz * ny, by = tz * nx - tx * nz, bz = tx * ny - ty * nx;
        for (let j = 0; j < k; j++, o += 3) { const e = this.ring[j], qx = e[0] * nx + e[1] * bx, qy = e[0] * ny + e[1] * by, qz = e[0] * nz + e[1] * bz; N[o] = qx; N[o + 1] = qy; N[o + 2] = qz; P[o] = px + h.r * qx; P[o + 1] = py + h.r * qy; P[o + 2] = pz + h.r * qz; }
      }
    }
    g.attributes.position.needsUpdate = g.attributes.normal.needsUpdate = true;
  }

  // --- looks ---------------------------------------------------------------------------------------------------------
  // Every rig owns its materials, so two bikes can wear different colours. Colours that were applied before are kept.
  _own(m) {
    if (this.mats.has(m)) return this.mats.get(m); const c = m.clone(), p = m.userData.paint; c.userData = {}; this.mats.set(m, c); for (const t of [c.map, c.normalMap, c.roughnessMap]) if (t) t.anisotropy = 4;
    if (c.name === 'Parts' && c.roughnessMap) this._tyre(c); if (c.name === 'PAINT_Spring') this._coil(c); if (c.name.startsWith('PAINT_')) applyPaint(c, p?.c0?.value?.isColor ? [p.c0.value, p.c1.value, p.c2.value, p.c3.value] : pad(slots(LIVERIES.takim)[c.name.slice(6)]), finOf(null, c.name.slice(6)));
    return c;
  }
  _tyre(m) {
    const u = (this.tyre ||= [{ value: new THREE.Color(1, 1, 1) }, { value: new THREE.Color(1, 1, 1) }]);
    patch(m, (s) => { s.uniforms.uTyL = u[0]; s.uniforms.uTyW = u[1]; s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nuniform vec3 uTyL, uTyW;').replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\n{ float q = 2.0 - 2.0 * texelRoughness.r; diffuseColor.rgb *= mix( mix( vec3( 1.0 ), uTyW, min( q, 1.0 ) ), uTyL, max( q - 1.0, 0.0 ) ); }'); }, 'tyre');
  }
  // A pressed spring brings its windings together, but its wire stays round: the scale of the node is taken back across the wire
  _coil(m) {
    const u = (this.coil ||= { value: new THREE.Vector2(0, 1) }); patch(m, (s) => { s.uniforms.uCoil = u; s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nuniform vec2 uCoil;').replace('#include <beginnormal_vertex>', `#include <beginnormal_vertex>
#ifdef USE_SKINNING
  objectNormal.y /= uCoil.y;
#else
  objectNormal.y *= uCoil.y;
#endif`).replace('#include <begin_vertex>', '#include <begin_vertex>\ntransformed.y += normal.y * uCoil.x;'); }, 'coil');
  }
  // scheme: { Frame, Fork, Rim, Accent, Spring: [main, second, accent, lettering], Tyre: [lettering, side wall], Plate: [field, band, digits], fin: { Frame: [finish of every colour], … } }; only Frame (or '*') is needed.
  setPaint(scheme) {
    const s = (this.scheme = slots(scheme || LIVERIES.takim)); for (const m of this.mats.values()) if (m.name.startsWith('PAINT_')) applyPaint(m, pad(s[m.name.slice(6)] || s['*']), finOf(s, m.name.slice(6), m.name === 'PAINT_Frame' && this.G.bare));
    if (this.tyre) this.tyre.forEach((u, i) => over(u.value, s.Tyre?.[i])); this._plate(); return this;
  }
  setNumber(text) { this.number = String(text ?? ''); this._plate(); return this; }

  _plate() {
    const m = [...this.mats.values()].find((q) => q.name === 'Plate'); if (!m || typeof document === 'undefined') return;
    if (!this.pl) { const c = document.createElement('canvas'); c.width = 512; c.height = 436; const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.flipY = false; t.anisotropy = 4; this.pl = { g: c.getContext('2d'), t, over: m.map?.image }; m.map = t; m.color.set('#ffffff'); m.needsUpdate = true; }
    const { g, t, over } = this.pl, W = 512, H = 436, [field, band, ink] = this.scheme?.Plate || slots(LIVERIES.takim).Plate; g.setTransform(1, 0, 0, 1, 0, 0);
    const poly = (c, ...q) => { g.fillStyle = c; g.beginPath(); for (let i = 0; i < q.length; i += 2) g.lineTo(q[i], q[i + 1]); g.fill(); };
    g.fillStyle = field; g.fillRect(0, 0, W, H);                             // field, slanted head panel, one slash at the foot
    poly(ink, 0, 0, W, 0, W, 46, 300, 62, 286, 84, 0, 84); poly(band, 0, 0, W, 0, W, 34, 288, 50, 274, 72, 0, 72); poly(field, 306, 0, 326, 0, 300, 40, 280, 42); poly(field, 340, 0, 348, 0, 324, 36, 316, 37);
    poly(band, W, H, W, 372, 214, 410, 196, H); poly(ink, 60, H, 186, H, 202, 412, 150, 418);
    if (over) { g.save(); g.filter = 'none'; g.drawImage(over, 0, 0, W, H); g.restore(); }
    number(g, this.number, W / 2, 108, 250, 430, ink); t.needsUpdate = true;
  }
  dispose() { for (const m of this.mats.values()) m.dispose(); this.pl?.t.dispose(); this.nodes.Hoses.geometry.dispose(); this.nodes.Chain.dispose(); this.root.removeFromParent(); }
}
const pad = (c) => c && [c[0], c[1] ?? c[0], c[2] ?? c[0], c[3] ?? c[0]];

// Race digits drawn as thick strokes, so the plate looks the same with or without fonts. Box .56 × 1, y down.
const W2 = 512, l = 0.1, r = 0.46, u = 0.1, b = 0.9, k = 0.12, D = {
  0: [[l + k, u, r - k, u, r, u + k, r, b - k, r - k, b, l + k, b, l, b - k, l, u + k, 1]],
  1: [[0.08, 0.274, 0.33, 0.079], [0.33, 0, 0.33, 1]],
  2: [[l, 0.33, l, u + k, l + k, u, r - k, u, r, u + k, r, 0.40, l, 0.76, l, b, r + 0.1, b]],
  3: [[l, 0.30, l, u + k, l + k, u, r - k, u, r, u + k, r, 0.41, r - 0.08, 0.49, r, 0.57, r, b - k, r - k, b, l + k, b, l, b - k, l, 0.70], [0.21, 0.49, r - 0.05, 0.49]],
  4: [[0.30, -0.1, 0.075, 0.68, 0.56, 0.68], [0.40, 0.36, 0.40, 1]],
  5: [[r + 0.08, u, l, u, l, 0.44, r - k, 0.44, r, 0.44 + k, r, b - k, r - k, b, l + k, b, l, b - k, l, 0.70]],
  6: [[r, 0.30, r, u + k, r - k, u, l + k, u, l, u + k, l, b - k, l + k, b, r - k, b, r, b - k, r, 0.45 + k, r - k, 0.45, l, 0.45]],
  7: [[0, u, r, u, r, 0.24, 0.165, 1.1]],
  8: [[l + k, u, r - k, u, r, u + k, r, 0.41, r - 0.08, 0.49, r, 0.57, r, b - k, r - k, b, l + k, b, l, b - k, l, 0.57, l + 0.08, 0.49, l, 0.41, l, u + k, 1], [0.18, 0.49, 0.38, 0.49]],
  9: [[l, 0.70, l, b - k, l + k, b, r - k, b, r, b - k, r, u + k, r - k, u, l + k, u, l, u + k, l, 0.55 - k, l + k, 0.55, r, 0.55]],
};
function number(g, text, cx, top, h, max, ink) {
  if (!text) return; const n = text.length, adv = 0.655, w = (n * adv - (adv - 0.56)) * h, sx = Math.min(1, max / (w + 0.10 * h)); g.save(); g.strokeStyle = g.fillStyle = ink; g.lineJoin = 'miter'; g.miterLimit = 3;
  g.translate(cx + 0.05 * h, top); g.transform(sx, 0, -0.10, 1, 0, 0);
  g.beginPath(); g.rect(-W2, 0, 2 * W2, h); g.clip();                       // cuts slanted stroke ends level
  for (let i = 0; i < n; i++) {
    const x = (i * adv) * h - w / 2, s = D[text[i]]; if (!s) { g.font = `900 ${h * 1.32}px "Arial Narrow", Impact, "Helvetica Neue", Arial, sans-serif`; g.textAlign = 'center'; g.fillText(text[i], x + 0.28 * h, h * 0.98, 0.56 * h); continue; }
    g.lineWidth = 0.2 * h; for (const p of s) { g.beginPath(); for (let j = 0; j + 1 < p.length; j += 2) g[j ? 'lineTo' : 'moveTo'](x + p[j] * h, p[j + 1] * h); if (p.length & 1) g.closePath(); g.stroke(); }
  }
  g.restore();
}
