// Turns gameplay state into a full-body pose: base riding stance + spring dynamics + trick poses.
// Everything happens in rider space (origin = bottom bracket, +X forward, +Y up, +Z rider's right).
import * as THREE from 'three';
import { newPose, rot } from './riderRig.js';

export const BIKE = {
  grip: new THREE.Vector3(0.455, 0.700, 0.335), headTop: new THREE.Vector3(0.459, 0.620, 0), axis: new THREE.Vector3(-0.4462, 0.8949, 0).normalize(),
  crank: 0.165, pedalZ: 0.150, pedalTop: 0.012, saddle: new THREE.Vector3(-0.215, 0.521, 0),
  rear: new THREE.Vector3(-0.440, 0.010, 0), front: new THREE.Vector3(0.815, 0.010, 0),
};
const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
const lerp = (a, b, t) => a + (b - a) * t, clamp = (v, a, b) => (v < a ? a : v > b ? b : v), wrap = (a) => a - 2 * Math.PI * Math.round(a / (2 * Math.PI));
const smooth = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };
const _q = new THREE.Quaternion(), _q2 = new THREE.Quaternion(), _q3 = new THREE.Quaternion(), _v = V(), _w = V(), _foot = V(), _from = V();
export const IDLE = -0.55;                                    // angle of the cranks while he waits: right pedal in front and up
const SEAT = -0.095, LEAN = [0.085, 0.09, 0.945, 2.2];      // who waits: hip joint on the saddle (x) · how far he leans the bike to the side of his foot, at most how much more with short legs, the length he may stretch the leg to, and from a gap of how much
const SIDES = [{ hand: 'handR', foot: 'footR', elbow: 'elbowR', knee: 'kneeR', open: 'openR', sg: 1 }, { hand: 'handL', foot: 'footL', elbow: 'elbowL', knee: 'kneeL', open: 'openL', sg: -1 }];

export function newState() {
  return {
    crouch: 0, lean: 0, air: 0, pedal: 0, crank: 0, brake: 0, steer: 0, speed: 0, look: 0, roll: 0,
    lateral: 0, whip: 0,                 // lean of rider and bike into a curve (rad, + = right), swing of the rear in the air
    hipX: 0, hipY: 0,                    // spring offset of the body relative to the bike (metres)
    rear: 0.05,                          // travel of the shock: how high the rear tyre comes up behind the saddle
    arms: 0,                             // how far the arms are pressed together beyond what the legs do (metres): the chest goes down to the bar
    trick: null, e: 0, u: 0,             // trick pose id, extension 0..1, progress 0..1 for spinning tricks
    seat: 0,                             // superman: he lets go altogether, arms spread like wings
    back: 0,                             // how far he hangs back on long arms, at the start of a back flip
    style: 0,                            // how far the bike lies across in a flip: + in a back flip, - in a front flip
    eye: V(1, 0, 0), top: V(0, 1, 0), see: 0,      // the player's line of sight and what is up in his picture, in the space of the bike; see 1: the arms are held for him (hero.js), 0: nobody in particular looks (viewers, menu)
    view: 0.30, show: 1, over: 0, tuck: 0, tilt: 0,                    // knees to the chest in the middle of a flip; slope of the bike (rad, + = nose up): the body stays more upright than the frame
    hold: 0,                             // seconds a held pose is fully out
    flip: 0,                             // -1 front flip … +1 back flip (head leads, body tucks)
    idle: 0, cheer: 0, sad: 0, time: 0,
    ground: -0.350,                      // height of the ground under the standing foot (bike space; the suspension sags)
  };
}

// Slow at first, fast in the middle, caught a moment before the end: how something thrown goes round (0 … 1)
// Comes and goes within t of the way at both ends
const bell = (u, t) => smooth(u / t) * (1 - smooth((u - 1 + t) / t));
// A way from 0 to 1 with an even middle: gathers speed over the part a of the time and gives it away over the part b, without a corner anywhere
export const glide = (t, a, b) => { t = clamp(t, 0, 1); const n = 1 - (a + b) / 2, r = (s) => s * s * s * (1 - s / 2); return (t < a ? a * r(t / a) : t > 1 - b ? 1 - a / 2 - b / 2 - b * r((1 - t) / b) : t - a / 2) / n; };
// A whole turn: a little back first, then round, evenly in the middle, and into the hands (or under the feet)
const throwIt = (u) => Math.PI * 2 * glide((u - 0.09) / 0.85, 0.30, 0.40) - 0.18 * there(u, 0, 0.30);
// There and back within the time from a to b (0 … 1 … 0), at rest at both ends: winding up, giving way
const there = (u, a, b) => { const s = Math.sin(clamp((u - a) / (b - a), 0, 1) * Math.PI); return s * s; };

// Trick poses. `e` = how far into the pose (0..1), `u` = progress of a full rotation (0..1). bike: articulation of the bike under the rider; body: what the rider does.
// P (rider pose), B (bike articulation), s (state) and k (helpers). At e = 0 (u = 0 and 1) nothing may be left of the pose: it has to grow out of the ride and end in it.
export const TRICK_POSES = {
  // arms wide open, chest up, knees hold the saddle
  nohander: {
    bike(B, s, k, e) { B.pitch += 0.08 * e; },
    body(P, B, s, k, e) {
      const b = e ** 1.4;      // (the back follows the hands on the way out and is there before them on the way home, so that the bar is within reach when they come down to it)
      k.hips(-0.16, 0.66, b); k.pitch(0.12 + 0.03 * k.wave(0, 3), -0.20, b); P.headPitch = lerp(P.headPitch, -0.30, b); P.torsoYaw += 0.10 * k.wave(1, 2.3) * e; P.shoulderReach = lerp(P.shoulderReach, 0.5, b);
      // the hands go off the bar outwards and then up, arms long all the way, into a clear V; the same way back
      for (const L of SIDES) { const sg = L.sg; k.swing(L, 0.20 + 0.06 * k.wave(sg, 4.1), 0.76 + 0.09 * k.wave(sg + 3, 5.3) + 0.04 * sg, 0.84, 1.08, e ** (sg > 0 ? 1.45 : 1.60), 0.12, 0.05, 0.3 + 0.15 * k.wave(sg, 6)); k.pole(P[L.elbow], -1, -0.10, sg * 0.05, smooth(e * 1.5)); k.pole(P[L.knee], 1, 0.2, 0.05 * sg, e); }
    },
  },
  // tuck no-hander: chest on the stem, arms thrown back like wings
  tuck: {
    bike(B, s, k, e) { B.pitch += 0.10 * e; },
    body(P, B, s, k, e) {                    // first the chest goes down to the stem, then the hands let go; they are back before it comes up again
      const b = smooth(e / 0.85), a = e ** 1.6; k.hips(-0.265, 0.735, b); k.pitch(0.92, 1.18, b); P.headPitch = lerp(P.headPitch, 0.22, b);
      for (const L of SIDES) { const sg = L.sg; k.air(L, -0.46 + 0.05 * k.wave(sg, 4.3), 0.26 + 0.07 * k.wave(sg + 2, 5.1), 1.24, a, 0.3, 0, 0.2, 0.20, 0.05); k.pole(P[L.elbow], -0.5, 0.1, sg * 0.8, a); k.pole(P[L.knee], 1, 0.3, 0.20 * sg, b); }
    },
  },
  // superman: both hands on the bar, arms and body stretched out behind the bike; s.seat: held longer he lets go altogether and flies behind it, arms spread like wings
  superman: {
    feet: true,      // they leave the pedals
    bike(B, s, k, e) { const b = smooth((e - 0.35) / 0.65); B.pitch += (0.34 + 0.05 * k.wave(4, 3.7)) * b; },
    body(P, B, s, k, e) {
      const a = smooth(e / 0.55), b = smooth((e - 0.35) / 0.65), m = Math.max(a, b);
      const sh = k.short; k.hips(lerp(-0.30 + 0.5 * sh, -0.70 + 1.8 * sh, b), lerp(0.92 - 0.2 * sh, 0.99, b), m);      // (who has shorter arms hangs nearer to the bar)
      k.pitch(lerp(0.9, 1.33, b), lerp(1.05, 1.06, b), m); P.headPitch = lerp(P.headPitch, 0.55, b); P.shoulderReach = lerp(P.shoulderReach, 0.75, b);
      P.hips.z += 0.04 * b; P.torsoYaw -= (0.05 + 0.03 * k.wave(5, 2.7)) * b; P.hipYaw -= 0.22 * b; P.torsoRoll += 0.03 * b; P.headYaw += 0.06 * b; B.roll -= 0.05 * b;      // the legs trail to the right: from behind one sees how long he makes himself. Shoulders and bar stay square to each other, so that both arms do the same
      k.reach(1.0, b);
      k.legs(); for (const L of SIDES) {
        const sg = L.sg, kick = 0.15 * Math.sin(Math.min(1, s.hold / 0.34) * Math.PI) + 0.05 * k.wave(sg * 2, 5.5);
        k.leg(L, lerp(0.30, 1.58, b) + kick * b, lerp(1.55, 2.86, b), lerp(0.25 * sg, (0.10 + 0.03 * k.wave(sg, 3.1)) * sg + 0.24, b), a, lerp(-0.5, -1.35, b), 0.16 * b); k.pole(P[L.elbow], -0.3, 0.1, sg, b);
      }
      if (s.seat > 0) for (const L of SIDES) { const sg = L.sg; k.swing(L, 0.28 + 0.05 * k.wave(sg, 4.1), 0.22 + 0.08 * k.wave(sg + 3, 5.3), 0.95, 1.06, s.seat * smooth(e), 0.12, 0.05, 0.3 + 0.15 * k.wave(sg, 6)); k.pole(P[L.elbow], -1, -0.10, sg * 0.05, smooth(s.seat * 1.5) * smooth(e)); }
    },
  },
  // barspin: knees pinch the saddle. The right hand throws the bar and goes a little way with it, the left one opens at once; both wait just above the circle of the grips, elbows out as in the ride. The left one takes the bar
  // out of the turn where it comes round in front, the right one closes last
  barspin: {
    bike(B, s, k, e, u) { B.bar += throwIt(u); },
    body(P, B, s, k, e, u) {
      const b = bell(u, 0.32); k.hips(-0.24, 0.70, b); k.pitch(0.60, 0.74, b); P.headPitch = lerp(P.headPitch, 0.46, b); P.torsoYaw += 0.16 * Math.sin(u * Math.PI * 2) * b;
      for (const L of SIDES) {
        const sg = L.sg, off = sg > 0 ? smooth((u - 0.06) / 0.32) * (1 - smooth((u - 0.64) / 0.33)) : smooth(u / 0.28) * (1 - smooth((u - 0.50) / 0.37)), G = k.bikePoint(_w.set(BIKE.grip.x - 0.05 + (sg > 0 ? 0.05 * (1 - smooth((u - 0.32) / 0.34)) - 0.02 : 0.03 * Math.sin(u * 9 - 1)), BIKE.grip.y + 0.09 + 0.02 * Math.sin(u * 7 + sg), (BIKE.grip.z + 0.05) * sg), B);
        k.hand(L, G.x, G.y, G.z, off, 0.30, 0.06, 0.05, 0.02); P[L.hand].hold *= 1 - smooth(off * 1.5); k.pole(P[L.elbow], -0.45, -0.40, 0.8 * sg, off); P[L.open] = Math.min(P[L.open], 0.8); k.pole(P[L.knee], 1, 0.2, 0.02 * sg, b);
      }
    },
  },
  // tailwhip: the frame flies around the head tube while the rider hangs on to the bar, knees at the chest: shins and shoes stay above the saddle, which comes up a hand's breadth on its way round
  tailwhip: {
    bike(B, s, k, e, u) { B.whip += Math.PI * 2 * glide((u - 0.15) / 0.71, 0.32, 0.40) - 0.14 * there(u, 0, 0.36); },
    body(P, B, s, k, e, u) {                 // the frame swings to the right and comes back from the left
      const out = smooth(u / 0.32) * (1 - smooth((u - 0.68) / 0.32)), a = Math.sin(u * Math.PI * 2);
      k.hips(-0.22, 0.99, out); k.pitch(1.02, 1.12, out); P.hips.z -= 0.05 * a; P.torsoRoll += 0.10 * a; P.hipRoll += 0.10 * a; P.hipYaw -= 0.16 * a; P.headPitch = lerp(P.headPitch, 0.40, out); P.headYaw -= 0.22 * a;
      for (const L of SIDES) {               // off the pedals one after the other, and the right foot is back on them first; on the way they go round the saddle outside
        const sg = L.sg, w = smooth((u - (sg > 0 ? 0 : 0.01)) / 0.34) * (1 - smooth((u - (sg > 0 ? 0.65 : 0.67)) / 0.33));
        k.foot(L, -0.45 + 0.03 * Math.sin(u * 9 + sg), 0.72 + 0.02 * Math.cos(u * 8 + sg), 0.13 * sg - 0.03 * a, w, -0.80, 0.08 * sg); P[L.foot].pos.z += 0.10 * sg * Math.sin(w * Math.PI); k.pole(P[L.knee], 1, 0.05, 0.10 * sg, w);
      }
    },
  },
  // tabletop / whip: the bike is laid flat to the side, wheels kicked out towards the camera. He leans and turns with it, so that the upper end of the bar comes in front of his chest: the elbow on that side hangs down and out,
  // the other one points outwards, and both forearms can be seen. While he holds it bike and shoulders go on drifting: a little flatter and further out
  tabletop: {
    bike(B, s, k, e) {
      const d = smooth(s.hold / 0.8) * smooth((e - 0.5) / 0.5); B.roll -= (0.881 + (0.07 + 0.03 * k.wave(6, 2.4)) * d) * e; B.yaw += (0.133 + (0.09 + 0.04 * k.wave(7, 2.1)) * d) * e; B.pitch += (0.167 + 0.02 * k.wave(8, 2.8) * d) * e; B.bar -= 0.203 * e;
      B.dx -= 0.044 * e; B.dy += 0.143 * e; B.dz += 0.132 * e; B.crank -= 0.449 * e;
    },
    body(P, B, s, k, e) {
      const q = Math.sin(e * Math.PI), d = smooth(s.hold / 0.8) * smooth((e - 0.5) / 0.5);      // on the way the bar wanders to the left and its right end comes up to the shoulder: he stands up, turns and leans with it, so that both hands stay in sight
      k.hips(-0.276, 0.684, e); P.hips.y += (0.12 - 0.25 * k.short) * q; P.hips.z -= 0.013 * e + 0.06 * q; k.pitch(0.718, 0.996, e); P.torsoYaw += 0.35 * q - (0.406 + 0.03 * k.wave(9, 2.3) * d) * e; P.torsoRoll -= (0.65 + 0.03 * k.wave(10, 2.0) * d) * e + 0.30 * q; P.hipRoll -= 0.65 * e; P.hipYaw -= 0.13 * e;
      P.headPitch = lerp(P.headPitch, 0.214, e); P.headYaw -= 0.199 * e; P.headRoll -= 0.34 * e; k.pole(P.kneeR, 1, 0.519, 0.576, e); k.pole(P.kneeL, 1, -0.127, -0.639, e); k.pole(P.elbowR, 0.21, -1.2, 0.44, smooth(e / 0.3)); k.pole(P.elbowL, -0.35, 0.22, -0.91, e);      // (the elbow has to be down before the end of the bar comes up, or it stays beside the helmet)
    },
  },
  // one leg swings over to the camera side
  cancan: {
    bike(B, s, k, e) { B.roll += 0.30 * e; B.yaw += -0.22 * e; },
    body(P, B, s, k, e) { k.hips(-0.20, 0.80, e); k.pitch(0.62, 0.70, e); P.torsoRoll += -0.16 * e; k.foot(SIDES[1], 0.42, 0.50, 0.52, e, 0.35, -0.5, 0.2); k.pole(P.kneeL, 0.6, 1, 0.4, e); },
  },
  // whole bike + rider spin around the vertical axis: only the lean and the head are posed here
  spin: {
    bike(B, s, k, e, u) { B.bar += 0.18 * bell(u, 0.24); },
    body(P, B, s, k, e, u) { const b = bell(u, 0.24), f = smooth(u / 0.2); k.hips(-0.22, 0.70, b * 0.8); k.pitch(0.80, 1.0, b * 0.8); P.headYaw += 0.85 * f * (1 - smooth((u - 0.65) / 0.33)); P.torsoYaw += 0.38 * f * (1 - smooth((u - 0.7) / 0.3)) - 0.12 * Math.sin(clamp((u - 0.7) / 0.3, 0, 1) * Math.PI); P.torsoRoll += -0.12 * b; },
  },
};

// Numbers of bike and body that are carried over a change of pose
const BK = ['bar', 'whip', 'roll', 'yaw', 'pitch', 'dx', 'dy', 'dz', 'crank'], BD = ['hipPitch', 'chestPitch', 'torsoRoll', 'torsoYaw', 'hipRoll', 'hipYaw', 'headPitch', 'headYaw', 'headRoll', 'shoulderReach', 'openR', 'openL'], NB = BK.length, LIMBS = NB + BD.length + 3, NN = LIMBS + 44, HOME = 26;

// What the player must see of the arms (`_open`): shoulders so high above the grips, measured across his line of sight (metres, for a rider of scale 1), and arms at least so long (parts of their length); second number: how much that
// changes when he looks down steeply, as on a ramp; LEAST: what the skeleton itself still allows when one shoulder is nearer to its grip than the other (curves); WRIST: from the grip to the wrist
const HIGH = [0.32, 0.035], OPEN = [0.74, -0.05], LEAST = 0.04, WRIST = [-0.07, 0.035], steep = (view) => smooth((view - 0.26) / 0.20);
const BEND = [0, 0.35, 0.75, 1];      // how the bend of the back is spread over its joints (riderRig.js)
// follows a number like something with weight, critically damped (dt < 0: a picture by itself)
const late = (q, to, dt, r) => { if (dt < 0) { q.v = 0; return (q.x = to); } const d = q.x - to, j = (q.v + d * r) * dt, e = Math.exp(-r * dt); q.v = (q.v - j * r) * e; return (q.x = to + (d + j) * e); };
const give = (x, m) => x <= -m ? 0 : x < m ? (x + m) * (x + m) / (4 * m) : x;      // what is missing up to a limit, softly begun
const xyz = (v, a, i, back) => { if (back) v.set(a[i], a[i + 1], a[i + 2]); else { a[i] = v.x; a[i + 1] = v.y; a[i + 2] = v.z; } return i + 3; };

export class RiderAnimator {
  constructor(rig) {
    this.rig = rig; this.P = newPose(); this.S = newState();
    this.scale = rig.dim.scale;
    this.B = { steer: 0, bar: 0, whip: 0, roll: 0, yaw: 0, pitch: 0, dx: 0, dy: 0, dz: 0, crank: 0, pedalR: 0, pedalL: 0, quat: new THREE.Quaternion(), pivot: V(0.10, 0.45, 0), pos: V() };
    this.limit = () => this._seat(true); this.out = null; this.top = null; this.sit = 0; this.tip = 0; this.free = 1;      // seat of the trousers and top of the saddle (hero.js `measured`): outline round the hip joint, first the middle, then as wide as the saddle; height of the hips when he sits and waits
    this.next = this.low = this.line = 0; this.rise = { x: 0, v: 0 }; this.back2 = { x: 0, v: 0 }; this.last = null; this.fresh = true; for (const n of ['now', 'was', 'way', 'far', 'vel', 'rate', 'old']) this[n] = new Float64Array(NN);
    { const R = rig.rest, A = ['hips', 'spine1', 'spine2', 'chest', 'upperArmR']; this.back = [0, 1, 2, 3].flatMap((i) => [R[A[i + 1]].p.x - R[A[i]].p.x, R[A[i + 1]].p.y - R[A[i]].p.y]); this.wide = Math.abs(R.upperArmR.p.z); }      // from hip joint to shoulder joint, joint by joint (forward, up)
    const P = this.P, self = this;
    this.k = {
      short: Math.max(0, 1.144 - rig.dim.arm - rig.dim.torso),      // by how much arms and back are shorter than those of the tallest rider
      hips(x, y, w) { P.hips.x = lerp(P.hips.x, x, w); P.hips.y = lerp(P.hips.y, y, w); },
      pitch(h, c, w) { P.hipPitch = lerp(P.hipPitch, h, w); P.chestPitch = lerp(P.chestPitch, c, w); },
      pole(v, x, y, z, w) { v.lerp(_v.set(x, y, z).normalize(), w).normalize(); },
      // the hand opens, lifts off the bar in a small arc and hangs from the forearm; the same way back
      hand(L, x, y, z, w, ext = 0, dev = 0, twist = 0, arc = 0.13) { const H = P[L.hand]; if (w <= 0) return; _from.copy(H.pos); H.pos.lerp(_v.set(x, y, z), w); H.pos.y += arc * Math.sin(Math.min(1, w) * Math.PI); self.k.off(L, H); H.ext = ext; H.dev = dev; H.twist = twist; },
      // How far it is from the bar says what the hand does: the fingers open before it leaves and close when it is there again (a closed fist never goes through the rubber), and arms and back only feel the bar when the palm is on it
      off(L, H) { const d = _from.distanceTo(H.pos); H.hold *= 1 - smooth(d / 0.30); P[L.open] = Math.max(P[L.open], smooth(d / 0.045)); },
      // the same, measured from the shoulders in lengths of the arm (z from the middle of the body), so that short and tall riders do the same thing. out: how far the way goes round outside
      air(L, x, y, z, w, ext = 0, dev = 0, twist = 0, out = 0.1, arc = 0.13) {
        if (w <= 0) return; const D = self.rig.dim, a = (P.hipPitch + P.chestPitch) / 2, n = D.arm, H = P[L.hand]; self.k.hand(L, P.hips.x + D.torso * Math.sin(a) + x * n, P.hips.y + D.torso * Math.cos(a) + y * n, z * n * L.sg + P.hips.z, w, ext, dev, twist, arc); H.pos.z += L.sg * out * Math.sin(Math.min(1, w) * Math.PI);
      },
      // As far back from the bar as the arms are long (r: how much of that) and square in front of it: so both are straight and do the same, whoever he is and however bike and hips lie
      reach(r, w) {
        const R = self.rig, a = R.wp.upperArmR, b = R.wp.upperArmL, A = P.handR.pos, C = P.handL.pos;
        R.shoulders(P); P.torsoYaw -= w * (Math.atan2(a.x - b.x, a.z - b.z) - Math.atan2(A.x - C.x, A.z - C.z)); R.shoulders(P);
        const y = (a.y + b.y - A.y - C.y) / 2, z = (A.z - C.z - a.z + b.z) / 2; P.hips.x += w * ((A.x + C.x - a.x - b.x) / 2 - Math.sqrt(Math.max(0.02, (r * R.dim.arm) ** 2 - y * y - z * z))); P.hips.z += w * (A.z + C.z - a.z - b.z) / 2;
      },
      // From the bar to a stretched arm: the arm turns about the shoulder in a wide arc, first outwards (and nearly straight at once), then to where it points in the end: (x, y, z) with z to the outside, r of its length.
      // A hand that takes the short way hangs from a folded arm like that of a puppet, and seen from behind the forearm is hidden by the elbow half of the time
      swing(L, x, y, z, r, w, ext = 0, dev = 0, twist = 0) {
        if (w <= 0) return; const D = self.rig.dim, a = (P.hipPitch + P.chestPitch) / 2, H = P[L.hand], q = Math.min(1, w), A = _w.set(P.hips.x + D.torso * Math.sin(a), P.hips.y + D.torso * Math.cos(a), P.hips.z + self.wide * L.sg), d = _v.copy(H.pos).sub(A), l = d.length(), m = 2.8 * q * (1 - q), g = (1 - q) * (1 - q) / l, t = q * q / Math.hypot(x, y, z);
        d.set(d.x * g + 0.30 * m + x * t, d.y * g - 0.12 * m + y * t, d.z * g + (m + z * t) * L.sg).normalize().multiplyScalar(lerp(l, r * D.arm, smooth(q * 2.2))); _from.copy(H.pos); H.pos.copy(A).add(d); self.k.off(L, H); H.ext = ext; H.dev = dev; H.twist = twist;
      },
      foot(L, x, y, z, w, pitch = 0, yaw = 0, roll = 0) { const F = P[L.foot]; if (w <= 0) return; F.pos.lerp(_v.set(x, y, z), w); F.rot.slerp(rot(pitch, yaw, roll, _q), w); F.up *= 1 - w; F.hold *= 1 - smooth(w * 3); },
      // A leg in the air as the joints feel it: th = the way from hip to ankle, seen from straight down to the back, kn = how far the knee is open (3.14 = straight), out = sideways part of the way.
      // Knees open and close evenly like this; a foot that is led along a line lets the knee shoot out just when the leg gets straight. Call legs() once before it
      legs() { self.rig._torso(P); },
      leg(L, th, kn, out, w, pitch = 0, yaw = 0) {
        if (w <= 0) return; const F = P[L.foot], R = self.rig, r = L.sg > 0, thigh = r ? 'thighR' : 'thighL', a = R.rest[thigh].len, b = R.rest[r ? 'shinR' : 'shinL'].len; R._child('hips', thigh); rot(pitch, yaw, 0, _q3); R._end(r ? 'soleR' : 'soleL', _w.set(0, 0, 0), _q3, _foot);
        _v.set(-Math.sin(th), -Math.cos(th), out).normalize().multiplyScalar(Math.sqrt(a * a + b * b - 2 * a * b * Math.cos(kn))).add(R.wp[thigh]).sub(_foot); F.pos.lerp(_v, w); F.rot.slerp(_q3, w); F.up *= 1 - w; F.hold *= 1 - smooth(w * 3); self.k.pole(P[L.knee], Math.cos(th), -Math.sin(th), 0.25 * L.sg, w);
      },
      bikePoint(v, B) { return v.sub(B.pivot).applyQuaternion(B.quat).add(B.pivot).add(B.pos); },
      wave(n, f) { const t = self.S.time * f + n * 2.1; return 0.7 * Math.sin(t) + 0.3 * Math.sin(t * 1.7 + n); },
    };
  }

  // Grip and pedal of one side, wherever the bike is just now
  _grip(L) {
    const B = this.B, H = this.P[L.hand], a = B.steer + B.bar, sg = L.sg; H.pos.copy(BIKE.grip); H.pos.z *= sg; H.pos.sub(BIKE.headTop).applyAxisAngle(BIKE.axis, a).add(BIKE.headTop); this.k.bikePoint(H.pos, B);
    // along the bar with back- and up-sweep, always to the rider's right; the knuckles point forward and hardly down, so that the heel of the hand lies on the grip from behind
    H.axis.set(-0.1398 * sg, 0.0714 * sg, 0.9876).applyAxisAngle(BIKE.axis, a).applyQuaternion(B.quat).normalize(); H.fwd.set(0.9945, -0.1045, 0).applyAxisAngle(BIKE.axis, a).applyQuaternion(B.quat); H.hold = 1; H.ext = H.dev = H.twist = 0;
  }
  _pedal(L, pitch) {
    const B = this.B, F = this.P[L.foot], sg = L.sg, a = B.crank; F.pos.set(BIKE.crank * Math.cos(a) * sg, -BIKE.crank * Math.sin(a) * sg, BIKE.pedalZ * sg); if (B.whip) F.pos.sub(BIKE.headTop).applyAxisAngle(BIKE.axis, B.whip).add(BIKE.headTop); this.k.bikePoint(F.pos, B);
    F.rot.copy(B.quat); if (B.whip) F.rot.multiply(_q2.setFromAxisAngle(BIKE.axis, B.whip)); F.rot.multiply(rot(pitch, -0.07 * sg, 0, _q)); F.up = BIKE.pedalTop; F.hold = 1;
  }

  // Computes the pose from state S (this.S) and applies it to the skeleton. Returns B, the bike's articulation.
  // dt: seconds since the last picture; without it the pose stands by itself (pictures, viewers)
  solve(dt = -1) {
    const { P, S, B, k, rig } = this, sc = this.scale, T = S.trick ? TRICK_POSES[S.trick] : null;
    B.steer = S.steer; B.bar = -S.whip * 0.8; B.whip = 0; B.roll = S.roll; B.yaw = S.whip; B.pitch = B.dx = B.dy = B.dz = 0; B.crank = S.crank;
    // ---- base stance ------------------------------------------------------------------------------------------
    const c = S.crouch, up = Math.max(0, -c), dn = Math.max(0, c), lb = Math.max(0, -S.lean), lf = Math.max(0, S.lean);
    let hx = -0.205, hy = 0.775, hp = 0.74, cp = 1.02;
    // (from the tall stance down into the crouch in 0.1 s: the path is rounded where he stands in the middle, so that the body does not change its way in one picture)
    const cs = this.low = dt < 0 || this.fresh ? c : c + (this.low - c) * Math.exp(-7 * dt), mid = (Math.sqrt(c * c + 0.49) - 0.7) / 2, lift = mid - c / 2, mids = (Math.sqrt(cs * cs + 0.49) - 0.7) / 2, sink = mids + cs / 2, tall = mids - cs / 2; hx += 0.02 + lift * 0.10; hy += dn * -0.09 + up * 0.105; hp += sink * 0.05 - tall * 0.20; cp += sink * 0.06 - tall * 0.22;
    // (while he pedals and until the pedals have come level he stays over them, then he moves back: with one foot right down the saddle would keep him too high for that leg)
    const low = Math.max(smooth((Math.sin(S.crank) ** 2 - 0.34) / 0.5), 0.6 * clamp(S.pedal * 4, 0, 1)), go = 1 - 0.9 * (this.late = dt < 0 || this.fresh ? low : this.late + (low - this.late) * (1 - Math.exp(-6 * dt)));
    hx += lb * -0.24 * go + lf * 0.20; hy += lb * -0.085 + lf * 0.045; hp += lb * 0.10 + lf * 0.02; cp += lb * 0.02 + lf * -0.02;
    // on a steep slope and in the air the bike tips under him: hips over the high end, back not as steep as the frame
    if (S.tilt) { const d = Math.max(0, -S.tilt); hx += -d * 0.26; hy += -d * 0.04; hp -= d * 0.30; cp -= d * 0.62; }
    // in the middle of a flip the knees come up to the chest and the arms pull the bar in
    if (S.tuck) { const t = S.tuck; hx += 0.05 * t; hy -= 0.155 * t; hp += 0.16 * t; cp += 0.20 * t; }
    // on the brakes he sinks back behind the saddle and holds against the bar
    if (S.brake) { const b = S.brake * clamp(S.speed / 7, 0, 1); hx -= 0.125 * b * go; hy -= 0.060 * b; hp += 0.05 * b; cp -= 0.03 * b; }
    // pedalling: hips up and forward, body rocks
    const pd = S.pedal, ph = Math.sin(S.crank), ph2 = Math.sin(S.crank * 2 + 0.6);
    hx += pd * 0.075; hy += pd * (0.055 + 0.018 * ph2); hp -= pd * 0.05; cp += pd * 0.02;
    P.hips.set(hx + S.hipX, hy * (0.55 + 0.45 * sc) + S.hipY, pd * 0.022 * ph);
    P.hipPitch = hp - S.hipY * 0.75 + S.arms * 0.3; P.chestPitch = cp - S.hipY * 0.9 + S.hipX * 0.3 + S.arms; const open = S.show * (T ? 1 - S.e : 1); this._open(S.view, open, this.fresh ? -1 : dt); rig.fold = lerp(0.57, OPEN[0] + OPEN[1] * steep(S.view) - LEAST, clamp(open, 0, 1) * (1 - S.idle));
    P.hipRoll = P.hipYaw = 0; P.torsoRoll = pd * 0.05 * ph; P.torsoYaw = -pd * 0.07 * ph + S.steer * 0.25; B.roll += -pd * 0.075 * ph;
    P.headPitch = 0.20 + S.look + dn * 0.05; P.headYaw = S.steer * 0.35; P.headRoll = 0; P.shoulderReach = 0.25; P.openR = P.openL = 0; P.pullR = P.pullL = S.brake;
    if (S.flip) { const f = S.flip; P.headPitch += -0.55 * Math.abs(f); P.hipPitch += f > 0 ? -0.10 * f : -0.18 * f; P.hips.y -= Math.abs(f) * 0.05; P.hips.x += f * 0.035; }
    if (S.style) { const w = S.style * (T ? 1 - S.e : 1); B.yaw += 0.17 * w; B.roll += 0.17 * w; B.bar -= 0.20 * w; P.headYaw += 0.50 * w; }      // … the bike is turned against him, the head looks past the front wheel (hero.js)
    if (S.over) { const w = S.over; P.hips.x += 0.057 * w; P.hips.y += 0.102 * w; P.hipPitch += 0.30 * w; P.chestPitch += 0.04 * w; }      // coming round from a front flip he rises over the bar (hero.js)
    P.elbowR.set(-0.35, 0.30, 1); P.elbowL.set(-0.35, 0.30, -1);
    const kn = 0.24 + dn * 0.34; P.kneeR.set(1, 0.3, kn); P.kneeL.set(1, 0.3, -kn);
    // in a curve the bike leans more than the body: head level, outer elbow up, inner knee open
    if (S.lateral) { const l = S.lateral, a = Math.abs(l), r = l > 0; P.hips.z -= 0.10 * l; P.torsoRoll -= 0.25 * l; P.headRoll -= 0.75 * l; P.headYaw -= 0.5 * l; (r ? P.elbowL : P.elbowR).y += a * 0.45; (r ? P.elbowR : P.elbowL).y -= a * 0.35; (r ? P.kneeR : P.kneeL).z += Math.sign(l) * a * 0.7; }
    P.elbowR.normalize(); P.elbowL.normalize(); P.kneeR.normalize(); P.kneeL.normalize(); this._seat(); if (S.idle) this._idleBase(S.idle); if (S.sad) this._sad(S.sad);
    // ---- the bike under him, then hands and feet on it, then what the trick does with them ---------------------
    if (T) T.bike(B, S, k, S.e, S.u);
    this._carry(dt, 0); B.quat.copy(rot(B.pitch, B.yaw, B.roll, _q2)); B.pos.set(B.dx, B.dy, B.dz);
    const h0 = 0.10 + 0.10 * S.brake + 0.12 * dn + 0.10 * lb; B.pedalR = h0 + 0.03 - 0.22 * pd * Math.max(0, ph); B.pedalL = h0 - 0.22 * pd * Math.max(0, -ph);
    for (const L of SIDES) { this._grip(L); this._pedal(L, L.sg > 0 ? B.pedalR : B.pedalL); }
    if (S.idle) this._idleLimbs(S.idle);
    if (S.back) k.reach(0.93, S.back * (T ? 1 - S.e : 1));      // he leans back into a back flip, arms long: folded behind the shoulders they are stumps for who looks from behind
    if (T) { if (T.feet) rig.stand(P); T.body(P, B, S, k, S.e, S.u); }
    if (S.cheer) this._cheer(S.cheer);
    this._carry(dt, 1); this.free = S.idle ? 0 : dt < 0 ? 1 : Math.min(1, this.free + dt * 2.5); rig.limit = S.idle || !this.out ? null : this.limit;      // (getting up from the saddle the limit comes in slowly)
    rig.eye.copy(S.eye); rig.top.copy(S.top); rig.over = Math.abs(S.flip);
    // In a flip the player's line of sight goes round him. An elbow that only makes way for it is pushed along in front of it, and the forearm stays a stump for a quarter of the turn: he acts on where it will be a moment later, so the elbow changes to the other side in time
    const line = Math.atan2(S.eye.y, S.eye.x), ahead = dt > 0 ? clamp(wrap(line - this.line) / dt * 0.14, -0.9, 0.9) * rig.over : 0; this.line = line; if (ahead) { rig.eye.applyAxisAngle(_w.set(0, 0, 1), ahead); rig.top.applyAxisAngle(_w, ahead); }
    rig.see = S.see * (1 - S.idle); rig.low = rig.see * (1 - Math.abs(S.flip)) * (T ? 1 - S.e : 1);
    rig.apply(P, dt); B.pedalR += P.footR.tip * P.footR.hold; B.pedalL += P.footL.tip * P.footL.hold;
    return B;
  }

  // The player looks at him from behind and above, view radians steeper than the bike's own line. When the chest goes down to the bar, elbow, sleeve, glove and grip lie behind each other in that line and the arm looks
  // cut off; and an arm folded that far has no place left for the elbow but at shoulder height or down at the ribs, because the wrist does not bend any further to the side. So in the deepest crouch, too, the arms keep a part
  // of their length (what is missing the back gives: the chest comes up) and the shoulders a height above the grips (hips and knees give it: up and forward, across the line of sight). w: how much of that counts
  _open(view, w, dt = -1) {
    const { P, back: b, S } = this, G = BIKE.grip, sc = this.scale, k = steep(view), wx = G.x + WRIST[0] * sc, wy = G.y + WRIST[1] * sc, wz = G.z - this.wide, len = (OPEN[0] + OPEN[1] * k) * this.rig.dim.arm + 0.10 * Math.abs(S.lateral);
    let rx = 0, ry = 0, up = 0; for (let i = 0; i < 4; i++) { const a = lerp(P.hipPitch, P.chestPitch, BEND[i]), c = Math.cos(a), s = Math.sin(a); rx += b[i * 2] * c + b[i * 2 + 1] * s; ry += b[i * 2 + 1] * c - b[i * 2] * s; }      // from the hip joint to the shoulder joint
    for (let i = 0; i < 2; i++) { const dx = P.hips.x + rx - wx, dy = P.hips.y + ry - wy, d = Math.hypot(dx, dy, wz), n = give(len - d, i ? 0 : 0.05); if (n < 1e-4) break;
      const t = Math.min(0.5, n / Math.max(0.15, (rx * dy - ry * dx) / d)), c = Math.cos(t), s = Math.sin(t), x = rx * c - ry * s; ry = rx * s + ry * c; rx = x; up += t; }
    const tip = 0.25 * (Math.sqrt(S.lateral * S.lateral + 0.01) - 0.1);      // (a bike that leans lifts the grip of the outer hand up to his elbow: he stands a little taller in curves)
    const c = Math.cos(view), s = Math.sin(view), e = give((HIGH[0] + HIGH[1] * k + Math.max(0, wz - 0.14)) * sc + tip - (P.hips.y + ry - G.y) * c - (P.hips.x + rx - G.x) * s, 0.05);
    // A blow comes faster than back and legs can answer: for a moment he is pressed down between his arms, then he comes up again to where the arms can be seen
    const t1 = w * late(this.back2, up, dt, 45), e1 = w * late(this.rise, e, dt, 45); P.hipPitch -= t1; P.chestPitch -= t1; P.hips.x += e1 * s; P.hips.y += e1 * c;
  }

  // However hard the blow: he lands on the saddle at the lowest, not in it, and behind it the tyre leaves no room at all (half of its way up is kept free, so that a hard landing does not throw him up in one picture)
  // The outline is that of the real trousers and the saddle that of this bike (hero.js `measured`), everything in the space of the bike. fin: at the very end, when bike, trick and what was left of the last pose are in it
  _seat(fin) {
    const O = this.out; if (!O) return this._guess(); const { P, S, B } = this, h = P.hips, T = this.top, n = O.length / 3; let x = h.x, y = h.y, z = 0, t = P.hipPitch;
    let w = 1; if (fin) { w = 1 - smooth((Math.abs(wrap(B.whip)) - 0.02) / 0.25); w *= smooth(this.free); if (w <= 0) return; _v.copy(h).sub(B.pos).sub(B.pivot).applyQuaternion(_q.copy(B.quat).invert()).add(B.pivot); x = _v.x; y = _v.y; z = Math.abs(_v.z); _w.set(1, 0, 0).applyQuaternion(B.quat); t += Math.atan2(_w.y, _w.x); } const ay = BIKE.rear.y + Math.max(S.rear, 0.09); if (y > Math.max(T.hi, ay + 0.366) + O.r + 0.04 || y < 0.2) return;
    const c = Math.cos(t), s = Math.sin(t), ax = BIKE.rear.x - 0.008; let need = -1;
    for (let i = 2 * n; i < 3 * n; i += 2) { const a = O[i], b = O[i + 1]; if (a === 0 && b === 0) continue; const q = x + a * c + b * s - ax, e = 0.134 - q * q; if (e > 0) need = Math.max(need, ay + Math.sqrt(e) - (y - a * s + b * c)); }
    for (let i = 0; i < n; i += 2) { const a = O[i], b = O[i + 1]; if (a === 0 && b === 0) continue; const q = x + a * c + b * s, k = (clamp(q, T.x0, T.x1) + 0.30) / 0.03, j = Math.min(Math.floor(k), T.length - 2); need = Math.max(need, T[j] + (T[j + 1] - T[j]) * (k - j) - 3 * Math.max(0, q - T.x1) - 0.6 * Math.max(0, T.x0 - q) - 0.010 - (y - a * s + b * c)); }
    for (let i = n; i < 2 * n; i += 2) { const a = O[i], b = O[i + 1]; if (a === 0 && b === 0) continue; const q = x + a * c + b * s, k = (clamp(q, T.x0, T.x1) + 0.30) / 0.03, j = Math.min(Math.floor(k), T.length - 2); need = Math.max(need, T[j] + (T[j + 1] - T[j]) * (k - j) - 1.5 * Math.max(0, q - T.x1, q + 0.18) - 0.6 * Math.max(0, T.x0 - q) - 0.010 - (y - a * s + b * c)); }      // (its ends fall away, so nothing begins in one picture; in front it is too narrow for the thighs)
    const d = 3 * Math.max(0, z - 0.09) - need; if (d >= 0.04) return; const up = (0.04 * Math.exp((d - 0.04) / 0.04) - d) * w; if (fin) h.addScaledVector(_w.set(0, 1, 0).applyQuaternion(B.quat), up); else h.y += up;
  }
  _guess() {
    const { P, S } = this, r = 0.115 * this.scale, x = P.hips.x, low = Math.max(BIKE.saddle.y + r - 3 * Math.max(0, x + 0.05) - 1.2 * Math.max(0, -0.34 - x), 0.02 + Math.max(S.rear, 0.09) + Math.sqrt(Math.max(0, (0.37 + r) ** 2 - (x - BIKE.rear.x) ** 2))), d = P.hips.y - low; if (d < 0.04) P.hips.y = low + 0.04 * Math.exp((d - 0.04) / 0.04);
  }

  // A new pose never starts in one picture: what was different at the change is taken along with the speed it had and dies away, so hands and feet come home in a curve
  // and the bike swings back under the rider. part 0: the bike, 1: body and limbs (hands and feet as seen from grip and pedal, wherever these are)
  // (bike and body: in the picture of the change they go on as before; from the next one on it is known how fast the new pose itself moves, and only what differs from that has to die away.
  // Hands and feet, for which grip and pedal stand still: they go home as fast as they were and slow down on the rest of the way, but not through the grip)
  _carry(dt, part) {
    const { S, now, was, way, far, vel, rate, old } = this, n = part ? NN : NB; let i = part ? NB : 0, any = false; if (part) this._body(now, i, false); else { this._bike(now, false); this._turn = dt >= 0 && !this.fresh && S.trick !== this.last; if (this._turn) this.next = 1; else if (this.next && dt > 0) this.next = this.next === 1 ? 2 : 0; }
    if (dt < 0 || this.fresh) { this.next = 0; for (; i < n; i++) { far[i] = vel[i] = way[i] = 0; old[i] = was[i] = now[i]; } if (part) { this.fresh = dt < 0; this.last = S.trick; } return; }
    const e0 = Math.exp(-HOME * dt), turn = this._turn, second = this.next === 2;
    for (; i < n; i++) {
      const limb = i >= LIMBS;
      if (turn && !limb) { far[i] = was[i] + clamp(way[i], -20, 20) * dt - now[i]; if (i < 5) far[i] = wrap(far[i]); vel[i] = 0; rate[i] = HOME; }
      else {
        if (second && !limb) vel[i] = clamp(way[i] - (i < 5 ? wrap(now[i] - old[i]) : now[i] - old[i]) / dt, -20, 20);
        else if (turn) { far[i] = was[i] - now[i]; vel[i] = clamp(way[i], -20, 20); rate[i] = HOME; if (vel[i] * far[i] < 0) { const r = Math.abs(vel[i] / far[i]); if (r > HOME) { rate[i] = Math.min(r, 60); if (r > 60) vel[i] = -60 * far[i]; } } }
        if (far[i] !== 0 || vel[i] !== 0) { const r = rate[i], e = r === HOME ? e0 : Math.exp(-r * dt), j = vel[i] + far[i] * r; far[i] = e * (far[i] + j * dt); vel[i] = e * (vel[i] - j * r * dt); if (Math.abs(far[i]) < 1e-5 && Math.abs(vel[i]) < 1e-3) far[i] = vel[i] = 0; }
      }
      if (far[i] !== 0) any = true; const x = now[i] + far[i]; if (dt > 0) way[i] = (i < 5 ? wrap(x - was[i]) : x - was[i]) / dt; was[i] = x; old[i] = now[i];
    }
    if (any) { if (part) this._body(was, NB, true); else this._bike(was, true); } if (part) this.last = S.trick;
  }
  _bike(a, back) { const B = this.B; for (let i = 0; i < NB; i++) if (back) B[BK[i]] = a[i]; else a[i] = B[BK[i]]; }
  _body(a, i, back) {
    const { P, B, k } = this; for (const n of BD) if (back) P[n] = a[i++]; else a[i++] = P[n]; i = xyz(P.hips, a, i, back);
    for (const L of SIDES) {
      const H = P[L.hand], F = P[L.foot], bar = B.steer + B.bar, c = BIKE.crank * L.sg;
      _w.copy(BIKE.grip); _w.z *= L.sg; k.bikePoint(_w.sub(BIKE.headTop).applyAxisAngle(BIKE.axis, bar).add(BIKE.headTop), B); _q3.copy(B.quat).multiply(_q2.setFromAxisAngle(BIKE.axis, bar));
      if (back) { i = xyz(H.pos, a, i, true); H.pos.applyQuaternion(_q3).add(_w); H.hold = clamp(a[i], 0, 1); H.ext = a[i + 1]; H.dev = a[i + 2]; H.twist = a[i + 3]; } else { _v.copy(H.pos).sub(_w).applyQuaternion(_q3.invert()); i = xyz(_v, a, i, false); a[i] = H.hold; a[i + 1] = H.ext; a[i + 2] = H.dev; a[i + 3] = H.twist; } i += 4;
      _w.set(c * Math.cos(B.crank), -c * Math.sin(B.crank), BIKE.pedalZ * L.sg); _q3.copy(B.quat); if (B.whip) { _w.sub(BIKE.headTop).applyAxisAngle(BIKE.axis, B.whip).add(BIKE.headTop); _q3.multiply(_q2.setFromAxisAngle(BIKE.axis, B.whip)); } k.bikePoint(_w, B);
      if (back) { i = xyz(F.pos, a, i, true); F.pos.applyQuaternion(_q3).add(_w); F.rot.set(a[i], a[i + 1], a[i + 2], a[i + 3]).normalize().premultiply(_q3); F.hold = clamp(a[i + 4], 0, 1); F.up = a[i + 5]; }
      else { _q3.invert(); _v.copy(F.pos).sub(_w).applyQuaternion(_q3); i = xyz(_v, a, i, false); _q.copy(F.rot).premultiply(_q3); const m = _q.w < 0 ? -1 : 1; a[i] = _q.x * m; a[i + 1] = _q.y * m; a[i + 2] = _q.z * m; a[i + 3] = _q.w * m; a[i + 4] = F.hold; a[i + 5] = F.up; } i += 6;
      i = xyz(P[L.elbow], a, i, back); i = xyz(P[L.knee], a, i, back);
    }
  }

  // Standing astride the bike, left foot on the ground, the right one on the raised pedal, ready to push off (menu, start line). The length of the leg sets the height of the
  // hips: tall riders sit a little further back, so that the end of the saddle stays under them, short ones step forward over the frame, and the sole is on the ground for everyone
  _idleBase(w) {
    // He sits on the saddle of this bike (`sit`, hero.js `measured`), on its front half, so that its end with rails and clamp can be seen behind him, whatever the length of his legs: a longer leg bends a little more;
    // a shorter one leans the bike over to its side and stands on the ball of the foot, heel up
    const { P, S, B, rig } = this, R = rig.rest, hy = this.sit || 0.66, wz = R.thighR.p.z, br = Math.sin(S.time * 1.7), sw = Math.sin(S.time * 0.55), far = (l) => S.ground + R.footR.p.y + R.hips.p.y - R.thighR.p.y + wz * l + Math.sqrt((LEAN[2] * rig.dim.leg) ** 2 - (0.292 - 0.55 * l - wz) ** 2 - 0.003);
    const l = LEAN[0] + clamp((hy - far(LEAN[0]) - 0.03 * this.scale) * LEAN[3], 0, LEAN[1]), tip = this.tip = Math.asin(clamp((hy - far(l)) / (0.135 * this.scale), 0, 0.60)), hx = SEAT;
    B.crank = lerp(B.crank, B.crank + wrap(IDLE - B.crank), w); B.roll -= l * w; B.steer -= (0.10 + 0.04 * sw) * w;
    P.hips.set(lerp(P.hips.x, hx, w), lerp(P.hips.y, hy + 0.002 * br, w), -(0.55 * l + 0.008 + 0.006 * sw) * w); P.hipRoll -= l * w;
    // Ready to go: chest a little forward and level above the leaning bike, elbows bent outwards, so that from behind both forearms and gloves are seen beside him and not only two pads
    P.hipPitch = lerp(P.hipPitch, 0.30, w); P.chestPitch = lerp(P.chestPitch, 0.60 + 0.015 * br, w); P.torsoRoll += (0.06 - 0.02 * sw) * w; P.torsoYaw -= (0.08 + 0.04 * sw) * w;
    P.headPitch = lerp(P.headPitch, 0.10 + 0.03 * Math.sin(S.time * 0.8), w); P.headYaw += (0.30 - 0.28 * Math.sin(S.time * 0.37)) * w; this.k.pole(P.elbowR, -0.35, 0.30, 0.8, w); this.k.pole(P.elbowL, 0, 0.1, -0.8, w);
  }
  // The bike is gone: shoulders and head fall, then he slowly shakes his head
  _sad(w) {
    const { P, S } = this, n = Math.sin(S.time * 2.6); P.headPitch = lerp(P.headPitch, 0.92, w); P.headYaw = lerp(P.headYaw, 0.24 * n, w); P.headRoll += 0.05 * n * w; P.chestPitch += 0.20 * w; P.hipPitch += 0.06 * w; P.torsoYaw *= 1 - 0.7 * w; P.shoulderReach = lerp(P.shoulderReach, 0.75, w);
  }
  // On the way to its pedal the foot goes up and round it, not through it
  _idleLimbs(w) {
    const { P } = this, F = P.footL, a = Math.sin(w * Math.PI); F.pos.lerp(_v.set(0.02 - 0.08 * this.tip, this.S.ground + 0.006 * this.tip, -0.30 + 0.02 * this.tip), w); F.pos.y += 0.075 * a; F.pos.z -= 0.03 * a; F.rot.slerp(rot(-this.tip, 0.25, 0, _q), w); F.bend = this.tip * w; F.up *= 1 - w; F.hold = 1; this.k.pole(P.kneeL, 1, 0.1, -0.35, w);
  }
  _cheer(w) {
    const { P, S } = this, b = Math.abs(Math.sin(S.time * 5)) * 0.10;
    const a = Math.sin(w * Math.PI); this.k.hand(SIDES[0], 0.16, 1.70 + b, 0.34, w, 0.2, 0, 0, 0); P.handR.pos.x += 0.20 * a; P.handR.pos.z += 0.16 * a; P.openR = 0; this.k.pole(P.elbowR, 0.2, -0.3, 1, w); P.chestPitch = lerp(P.chestPitch, 0.25, w); P.hipPitch = lerp(P.hipPitch, 0.25, w); P.headPitch = lerp(P.headPitch, -0.1, w); P.shoulderReach = lerp(P.shoulderReach, 0.6, w);
  }
}

// ---- static presets for the viewer (dev/pose.js) ---------------------------------------------------------------
export const POSE_PRESETS = {
  attack: {}, crouch: { crouch: 1 }, extend: { crouch: -1 }, leanback: { lean: -1 }, leanfwd: { lean: 1 }, landing: { crouch: 0.9, hipY: -0.06 },
  pedal1: { pedal: 1, crank: 0.9 }, pedal2: { pedal: 1, crank: 2.5 }, pedal3: { pedal: 1, crank: 4.4 },
  nohander: { trick: 'nohander', e: 1 }, tuck: { trick: 'tuck', e: 1 }, nofooter: { trick: 'superman', e: 0.42 }, superman: { trick: 'superman', e: 1 }, seatgrab: { trick: 'superman', e: 1, seat: 1, hold: 1 },
  barspin: { trick: 'barspin', e: 1, u: 0.4 }, tailwhip1: { trick: 'tailwhip', e: 1, u: 0.25 }, tailwhip2: { trick: 'tailwhip', e: 1, u: 0.5 }, tailwhip3: { trick: 'tailwhip', e: 1, u: 0.75 },
  tabletop: { trick: 'tabletop', e: 1 }, cancan: { trick: 'cancan', e: 1 }, spin: { trick: 'spin', e: 1, u: 0.3 }, backflip: { flip: 1, crouch: 0.3 }, frontflip: { flip: -1, crouch: 0.4 }, idle: { idle: 1 }, cheer: { cheer: 1, crouch: -0.6 },
};

export class PoseMixer extends RiderAnimator {
  preview(state, bike) {
    Object.assign(this.S, state);
    const B = this.solve();
    if (bike) applyBike(bike, B);
    return B;
  }
}

// Applies the articulation computed by the animator to a BikeRig.
const _set = { rear: 0, front: 0, steer: 0, crank: 0, rearSpin: 0, frontSpin: 0, whip: 0, pedalR: 0, pedalL: 0, brake: 0 }, NONE = {};
export function applyBike(bike, B, extra = NONE) {
  const s = _set; s.rear = extra.rear || 0; s.front = extra.front || 0; s.steer = B.steer + B.bar; s.crank = B.crank; s.rearSpin = extra.rearSpin || 0; s.frontSpin = extra.frontSpin || 0; s.whip = B.whip; s.pedalR = B.pedalR; s.pedalL = B.pedalL; s.brake = extra.brake || 0; bike.set(s);
  bike.root.quaternion.copy(B.quat);
  bike.root.position.copy(B.pivot).negate().applyQuaternion(B.quat).add(B.pivot).add(B.pos);
}
