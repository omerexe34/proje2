// Turns gameplay state into a full-body pose: base riding stance + spring dynamics + trick poses.
// Everything happens in rider space (origin = bottom bracket, +X forward, +Y up, +Z rider's right).
import * as THREE from 'three';
import { newPose, rot } from './riderRig.js';

export const BIKE = {
  grip: new THREE.Vector3(0.455, 0.700, 0.335), headTop: new THREE.Vector3(0.459, 0.620, 0), axis: new THREE.Vector3(-0.4462, 0.8949, 0).normalize(),
  crank: 0.165, pedalZ: 0.150, pedalTop: 0.012, saddle: new THREE.Vector3(-0.215, 0.505, 0),
  rear: new THREE.Vector3(-0.440, 0.010, 0), front: new THREE.Vector3(0.815, 0.010, 0),
};
const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
const lerp = (a, b, t) => a + (b - a) * t, clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const smooth = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };
const _q = new THREE.Quaternion(), _q2 = new THREE.Quaternion(), _v = V(), _w = V(), _x = V(), _y = V(), _z = V(), _m = new THREE.Matrix4();

export function newState() {
  return {
    crouch: 0, lean: 0, air: 0, pedal: 0, crank: 0, brake: 0, steer: 0, speed: 0, look: 0, roll: 0,
    lateral: 0, whip: 0,                 // lean of rider and bike into a curve (rad, + = right), swing of the rear in the air
    hipX: 0, hipY: 0,                    // spring offset of the body relative to the bike (metres)
    trick: null, e: 0, u: 0,             // trick pose id, extension 0..1, progress 0..1 for spinning tricks
    tuck: 0, tilt: 0,                    // knees to the chest in the middle of a flip; slope of the bike (rad, + = nose up): the body stays more upright than the frame
    hold: 0,                             // seconds a held pose is fully out
    flip: 0,                             // -1 front flip … +1 back flip (head leads, body tucks)
    idle: 0, cheer: 0, time: 0,
    ground: -0.350,                      // height of the ground under the standing foot (bike space; the suspension sags)
  };
}

// Trick poses. `e` = how far into the pose (0..1), `u` = progress of a full rotation (0..1).
// Each receives P (rider pose), B (bike articulation), s (state) and k (helpers).
export const TRICK_POSES = {
  // arms wide open, chest up, knees hold the saddle
  nohander(P, B, s, k, e) {
    k.hips(-0.16, 0.66, e); k.pitch(0.12 + 0.03 * k.wave(0, 3), -0.20, e); P.headPitch = lerp(P.headPitch, -0.30, e); P.torsoYaw += 0.10 * k.wave(1, 2.3) * e;
    for (const [h, sg] of k.sides) { const a = smooth(e * 1.3 - (sg > 0 ? 0 : 0.3)), up = Math.sin(clamp(a, 0, 1) * Math.PI) * 0.16; k.free(P['hand' + h], 0.02 + up + 0.05 * k.wave(sg, 4.1), 1.38 + 0.06 * k.wave(sg + 3, 5.3) + 0.05 * sg, 0.80 * sg, a, 0.1, sg * -0.2, sg * 0.15 + 0.15 * k.wave(sg, 6)); P['open' + h] = smooth(a * 1.6); P['elbow' + h].set(-0.5, -0.5, sg * 0.5); P['knee' + h].set(1, 0.2, 0.05 * sg); }
    P.shoulderReach = lerp(P.shoulderReach, 0.5, e); B.pitch += 0.08 * e;
  },
  // tuck no-hander: chest on the stem, arms thrown back like wings
  tuck(P, B, s, k, e) {
    k.hips(-0.23, 0.70, e); k.pitch(1.12, 1.34, e); P.headPitch = lerp(P.headPitch, 0.25, e);
    for (const [h, sg] of k.sides) { k.free(P['hand' + h], -0.33, 1.22, 0.72 * sg, e, 0.4, sg * 0.9, 0); P['open' + h] = smooth(e * 1.6); P['elbow' + h].set(-0.3, 0.6, sg * 0.6); P['knee' + h].set(1, 0.3, 0.12 * sg); }
    B.pitch += 0.10 * e;
  },
  // superman: hands on the bar, body stretched out behind the bike
  superman(P, B, s, k, e) {
    const a = smooth(e / 0.55), b = smooth((e - 0.35) / 0.65);
    k.hips(lerp(-0.30, -0.56, b), lerp(0.92, 1.06, b), Math.max(a, b)); k.pitch(lerp(0.9, 1.50, b), lerp(1.05, 1.40, b), Math.max(a, b)); P.headPitch = lerp(P.headPitch, 0.55, b);
    for (const [h, sg] of k.sides) {
      const f = P['foot' + h];
      const kick = 0.13 * Math.sin(Math.min(1, S0(s.hold) / 0.34) * Math.PI) + 0.045 * k.wave(sg * 2, 5.5);
      _v.set(lerp(-0.42, -1.44, b), lerp(0.34, 1.10, b) + kick * b, lerp(0.30, 0.17 + 0.03 * k.wave(sg, 3.1), b) * sg);
      f.pos.lerp(_v, a); f.rot.slerp(rot(lerp(-0.5, -1.35, b), 0, 0, _q), a); P['knee' + h].lerp(_v.set(0.25, -1, 0.25 * sg), b);
      P['elbow' + h].lerp(_v.set(-0.4, -0.2, sg), b);
    }
    P.shoulderReach = lerp(P.shoulderReach, 0.75, b); P.torsoYaw += 0.05 * k.wave(5, 2.7) * b; B.pitch += (0.34 + 0.05 * k.wave(4, 3.7)) * b; B.crankLevel = Math.max(B.crankLevel, a);
  },
  // superman seat grab: left hand lets go of the bar and reaches for the saddle
  seatgrab(P, B, s, k, e) {
    TRICK_POSES.superman(P, B, s, k, 1);
    const g = k.bikePoint(_w.set(-0.20, 0.50, -0.07), B); P.handL.pos.lerp(g, e); P.handL.rot.slerp(rot(-0.9, 0, 0.2, _q), e); P.elbowL.lerp(_v.set(-0.3, 1, -0.6), e);
  },
  // barspin: knees pinch the saddle, hands throw the bar and catch it
  barspin(P, B, s, k, e, u) {
    k.hips(-0.17, 0.665, e); k.pitch(0.42, 0.40, e); P.headPitch = lerp(P.headPitch, 0.42, e);
    B.bar += throwIt(u) * Math.PI * 2 - 0.42 * Math.sin(Math.min(1, u / 0.24) * Math.PI) + 0.12 * Math.sin(clamp((u - 0.88) / 0.12, 0, 1) * Math.PI);
    P.torsoYaw += 0.16 * Math.sin(u * Math.PI * 2) * e; const off = smooth((u - 0.13) / 0.10) * (1 - smooth((u - 0.84) / 0.12));
    for (const [h, sg] of k.sides) { k.free(P['hand' + h], 0.24 + 0.07 * Math.sin(u * 6.3 + sg), 1.02 + 0.06 * Math.sin(u * Math.PI + sg * 0.6), (0.32 + 0.10 * Math.sin(u * Math.PI)) * sg, off, -0.2, 0, 0); P['open' + h] = off; P['elbow' + h].set(-0.5, -0.35, sg * 0.8); P['knee' + h].set(1, 0.2, 0.02 * sg); }
  },
  // tailwhip: the frame flies around the head tube while the rider hangs on to the bar
  tailwhip(P, B, s, k, e, u) {
    const load = Math.sin(Math.min(1, u / 0.22) * Math.PI); B.whip += throwIt(u) * Math.PI * 2 - 0.30 * load; B.crankLevel = 1;
    const off = smooth((u - 0.11) / 0.10) * (1 - smooth((u - 0.87) / 0.12)), swing = Math.sin(u * Math.PI);
    k.hips(-0.12 - 0.05 * swing, 0.86 + 0.13 * swing, e); k.pitch(0.86, 1.02, e); P.torsoRoll += (0.26 * Math.sin(u * Math.PI * 2) - 0.10 * load) * e; P.hips.z += 0.07 * Math.sin(u * Math.PI * 2) * e; P.headPitch = lerp(P.headPitch, 0.55, e * swing);
    for (const [h, sg] of k.sides) {
      const f = P['foot' + h]; if (off < 1) k.pedalTarget(f, h, B, 0.1);
      _v.set(0.02 - 0.16 * swing + 0.10 * sg * Math.cos(u * 7), 0.33 + 0.18 * swing + 0.05 * sg * Math.sin(u * 7), 0.17 * sg); k.pedalRest(f, h, 1 - off, _v, -0.25);
      P['knee' + h].set(1, 0.6, 0.45 * sg);
    }
  },
  // tabletop / whip: the bike is laid flat to the side, wheels kicked out towards the camera
  tabletop(P, B, s, k, e) {
    B.roll -= 1.22 * e; B.yaw += 0.62 * e; B.bar += -0.55 * e; B.dy += 0.10 * e; B.dz += 0.05 * e; B.crankLevel = Math.max(B.crankLevel, e);
    k.hips(-0.24, 0.86, e); k.pitch(0.75, 0.86, e); P.torsoRoll += 0.30 * e; P.torsoYaw += -0.18 * e; P.headYaw += -0.1 * e; P.headPitch = lerp(P.headPitch, 0.18, e);
    P.kneeR.lerp(_v.set(0.8, 0.5, 1), e); P.kneeL.lerp(_v.set(1, 0.8, 0.1), e); P.elbowR.lerp(_v.set(-0.4, 0.2, 1), e); P.elbowL.lerp(_v.set(-0.5, 0.6, -0.8), e);
  },
  // one leg swings over to the camera side
  cancan(P, B, s, k, e) {
    k.hips(-0.20, 0.80, e); k.pitch(0.62, 0.70, e); P.torsoRoll += -0.16 * e; B.roll += 0.30 * e; B.yaw += -0.22 * e;
    const f = P.footL; k.free(f, 0.42, 0.50, 0.52, e, 0.35, -0.5, 0.2); P.kneeL.lerp(_v.set(0.6, 1, 0.4), e);
    const g = P.footR; void g;
  },
  // whole bike + rider spin around the vertical axis: only the lean and the head are posed here
  spin(P, B, s, k, e, u) {
    k.hips(-0.22, 0.70, e * 0.8); k.pitch(0.80, 1.0, e * 0.8); P.headYaw += 0.85 * e * (1 - smooth((u - 0.65) / 0.3)); P.torsoYaw += 0.38 * e * (1 - smooth((u - 0.7) / 0.3)) - 0.12 * Math.sin(clamp((u - 0.7) / 0.3, 0, 1) * Math.PI); P.torsoRoll += -0.12 * e; B.bar += 0.18 * e;
  },
};

// Slow at first, fast in the middle, caught a moment before the end: how something thrown goes round (0 … 1)
const throwIt = (u) => { const t = clamp((u - 0.10) / 0.80, 0, 1); return lerp(t, t * t * (3 - 2 * t), 0.6); }, S0 = (v) => v || 0;

export class RiderAnimator {
  constructor(rig) {
    this.rig = rig; this.P = newPose(); this.S = newState();
    this.scale = rig.dim.scale;
    this.B = { steer: 0, bar: 0, whip: 0, roll: 0, yaw: 0, pitch: 0, dx: 0, dy: 0, dz: 0, crank: 0, crankLevel: 0, pedalR: 0, pedalL: 0, quat: new THREE.Quaternion(), pivot: V(0.10, 0.45, 0), pos: V() };
    const self = this;
    this.k = {
      sides: [['R', 1], ['L', -1]],
      hips(x, y, w) { const P = self.P; P.hips.x = lerp(P.hips.x, x, w); P.hips.y = lerp(P.hips.y, y, w); },
      pitch(h, c, w) { const P = self.P; P.hipPitch = lerp(P.hipPitch, h, w); P.chestPitch = lerp(P.chestPitch, c, w); },
      free(t, x, y, z, w, pitch = 0, yaw = 0, roll = 0) { t.pos.lerp(_v.set(x, y, z), w); t.rot.slerp(rot(pitch, yaw, roll, _q), w); },
      bikePoint(v, B) { return v.sub(B.pivot).applyQuaternion(B.quat).add(B.pivot).add(B.pos); },
      wave(n, f) { const t = self.S.time * f + n * 2.1; return 0.7 * Math.sin(t) + 0.3 * Math.sin(t * 1.7 + n); },
      pedalTarget() {},
      pedalRest(f, h, w, away, pitch) { f.pos.lerp(away, 1 - w); f.rot.slerp(rot(pitch, 0, 0, _q), 1 - w); },
    };
  }

  // Bike articulation → quaternion and offset of the bike relative to the rider
  _bikeQuat() { const B = this.B; B.quat.copy(rot(B.pitch, B.yaw, B.roll, _q2)); B.pos.set(B.dx, B.dy, B.dz); }

  _grip(h, out, outRot) {
    const B = this.B, sg = h === 'R' ? 1 : -1, a = B.steer + B.bar;
    out.copy(BIKE.grip); out.z *= sg; out.sub(BIKE.headTop).applyAxisAngle(BIKE.axis, a).add(BIKE.headTop); this.k.bikePoint(out, B);
    // bar axis with back- and up-sweep, always pointing to the rider's right
    _z.set(-0.139 * sg, 0.087 * sg, 0.986).applyAxisAngle(BIKE.axis, a).applyQuaternion(B.quat).normalize();
    const P = this.P;                    // forearm direction guess: from the shoulder to the grip, a little flatter
    _x.copy(out).sub(_w.set(P.hips.x + Math.sin(P.chestPitch * 0.9) * 0.48 * this.scale, P.hips.y + Math.cos(P.chestPitch * 0.9) * 0.48 * this.scale, 0.3 * sg));
    _x.y *= 0.8; _x.x += 0.10; _x.addScaledVector(_z, -_x.dot(_z)).normalize(); _y.crossVectors(_z, _x);
    outRot.setFromRotationMatrix(_m.makeBasis(_x, _y, _z));
  }
  _pedal(h, out, outRot, pitch) {
    const B = this.B, sg = h === 'R' ? 1 : -1, a = B.crank;
    out.set(BIKE.crank * Math.cos(a) * sg, -BIKE.crank * Math.sin(a) * sg, BIKE.pedalZ * sg); out.y += BIKE.pedalTop;
    if (B.whip) out.sub(BIKE.headTop).applyAxisAngle(BIKE.axis, B.whip).add(BIKE.headTop);
    this.k.bikePoint(out, B);
    outRot.copy(B.quat).multiply(rot(pitch, 0, 0, _q));
  }

  // Computes the pose from state S (this.S) and applies it to the skeleton. Returns B, the bike's articulation.
  solve() {
    const { P, S, B, k, rig } = this, sc = this.scale;
    Object.assign(B, { steer: S.steer, bar: -S.whip * 0.8, whip: 0, roll: S.roll, yaw: S.whip, pitch: 0, dx: 0, dy: 0, dz: 0, crank: S.crank, crankLevel: 0 });
    // ---- base stance ------------------------------------------------------------------------------------------
    const c = S.crouch, up = Math.max(0, -c), dn = Math.max(0, c), lb = Math.max(0, -S.lean), lf = Math.max(0, S.lean);
    let hx = -0.205, hy = 0.775, hp = 0.74, cp = 1.02;
    hx += dn * -0.075 + up * 0.10; hy += dn * -0.122 + up * 0.115; hp += dn * 0.14 - up * 0.26; cp += dn * 0.16 - up * 0.34;
    hx += lb * -0.24 + lf * 0.20; hy += lb * -0.085 + lf * 0.045; hp += lb * 0.10 + lf * 0.02; cp += lb * 0.02 + lf * -0.02;
    // on a steep slope and in the air the bike tips under him: hips over the high end, back not as steep as the frame
    if (S.tilt) { const d = Math.max(0, -S.tilt), n = Math.max(0, S.tilt); hx += -d * 0.26 + n * 0.12; hy += -d * 0.04; hp -= d * 0.30 - n * 0.18; cp -= d * 0.62 - n * 0.20; }
    // in the middle of a flip the knees come up to the chest and the arms pull the bar in
    if (S.tuck) { const t = S.tuck; hx += 0.05 * t; hy -= 0.155 * t; hp += 0.16 * t; cp += 0.20 * t; }
    // pedalling: hips up and forward, body rocks
    const pd = S.pedal, ph = Math.sin(S.crank), ph2 = Math.sin(S.crank * 2 + 0.6);
    hx += pd * 0.075; hy += pd * (0.055 + 0.018 * ph2); hp -= pd * 0.05; cp += pd * 0.02;
    P.hips.set(hx + S.hipX, hy * (0.55 + 0.45 * sc) + S.hipY, pd * 0.022 * ph);
    P.hipPitch = hp - S.hipY * 0.75; P.chestPitch = cp - S.hipY * 0.9 + S.hipX * 0.3;
    P.torsoRoll = pd * 0.05 * ph; P.torsoYaw = -pd * 0.07 * ph + S.steer * 0.25; B.roll += -pd * 0.075 * ph;
    P.headPitch = 0.20 + S.look + dn * 0.05; P.headYaw = S.steer * 0.35; P.headRoll = 0; P.shoulderReach = 0.25; P.openR = P.openL = 0;
    if (S.flip) { const f = S.flip; P.headPitch += f > 0 ? -0.55 * f : -0.55 * f; P.hipPitch += f > 0 ? -0.10 * f : -0.18 * f; P.hips.y -= Math.abs(f) * 0.05; P.hips.x += f * 0.035; }
    P.elbowR.set(-0.35, 0.30 + dn * 0.25, 1); P.elbowL.set(-0.35, 0.30 + dn * 0.25, -1);
    const kn = 0.24 + dn * 0.34; P.kneeR.set(1, 0.3, kn); P.kneeL.set(1, 0.3, -kn);
    // in a curve the bike leans more than the body: head level, outer elbow up, inner knee open
    if (S.lateral) { const l = S.lateral, a = Math.abs(l), [ei, eo, ki] = l > 0 ? [P.elbowR, P.elbowL, P.kneeR] : [P.elbowL, P.elbowR, P.kneeL]; P.hips.z -= 0.16 * l; P.torsoRoll -= 0.35 * l; P.headRoll -= 0.75 * l; P.headYaw -= 0.5 * l; eo.y += a * 1.1; ei.y -= a * 0.5; ki.z += Math.sign(l) * a * 0.7; }
    // ---- trick: first bike articulation (needs a pre-pass because hands and feet follow the bike) --------------
    const T = S.trick && TRICK_POSES[S.trick];
    if (S.idle) this._idleBase(S.idle);
    if (T) { T(P, B, S, k, S.e, S.u); if (B.crankLevel) B.crank = levelCrank(B.crank, B.crankLevel); }
    this._bikeQuat();
    const hipsX = P.hips.x, hipsY = P.hips.y, save = [P.hipPitch, P.chestPitch, P.torsoRoll, P.torsoYaw, P.headPitch, P.headYaw];
    // ---- hands and feet on the bike ----------------------------------------------------------------------------
    const heel = 0.13 + 0.10 * S.brake + 0.12 * dn + 0.10 * lb - 0.22 * pd * Math.max(0, Math.sin(S.crank)), heel2 = 0.10 + 0.10 * S.brake + 0.12 * dn + 0.10 * lb - 0.22 * pd * Math.max(0, -Math.sin(S.crank));
    B.pedalR = heel; B.pedalL = heel2;
    for (const [h] of k.sides) { this._grip(h, P['hand' + h].pos, P['hand' + h].rot); this._pedal(h, P['foot' + h].pos, P['foot' + h].rot, h === 'R' ? heel : heel2); }
    if (S.idle) this._idleLimbs(S.idle);
    // ---- trick: second pass, now moving hands/feet away from the bike where the trick wants it -------------------
    if (T) {
      const b = { ...B, quat: B.quat, pivot: B.pivot, pos: B.pos }; [P.hipPitch, P.chestPitch, P.torsoRoll, P.torsoYaw, P.headPitch, P.headYaw] = save; P.hips.x = hipsX; P.hips.y = hipsY;
      const keep = [P.torsoRoll, P.torsoYaw, P.headYaw];
      T(P, b, S, k, S.e, S.u); [P.torsoRoll, P.torsoYaw, P.headYaw] = keep;
      P.hips.x = hipsX; P.hips.y = hipsY; [P.hipPitch, P.chestPitch] = save;
      if (S.trick === 'seatgrab') { /* saddle position already follows B */ }
    }
    if (S.cheer) this._cheer(S.cheer);
    rig.apply(P);
    return B;
  }

  // Standing astride the bike, right foot on the ground (menu, start line). The length of the leg sets the height of the hips: tall riders stand
  // behind and above the saddle, short ones step forward over the frame, and the sole is on the ground for everyone
  _idleBase(w) {
    const { P, S, B, rig } = this, R = rig.rest, hy = S.ground + R.footR.p.y + R.hips.p.y - R.thighR.p.y + Math.sqrt((0.980 * rig.dim.leg) ** 2 - 0.016), hx = clamp(-0.17 + (0.645 - hy) * 0.9, -0.225, -0.145), br = Math.sin(S.time * 1.7), sw = Math.sin(S.time * 0.55);
    B.crank = lerp(B.crank, -0.55, w); B.roll += 0.085 * w; B.steer += (0.10 + 0.04 * sw) * w;
    P.hips.set(lerp(P.hips.x, hx, w), lerp(P.hips.y, hy + 0.004 * br, w), 0.055 * w + 0.008 * sw);
    P.hipPitch = lerp(P.hipPitch, 0.30, w); P.chestPitch = lerp(P.chestPitch, 0.46 + 0.015 * br, w); P.torsoRoll += (0.05 + 0.02 * sw) * w; P.torsoYaw += (-0.10 + 0.04 * sw) * w;
    P.headPitch = lerp(P.headPitch, 0.10 + 0.03 * Math.sin(S.time * 0.8), w); P.headYaw += (-0.30 + 0.28 * Math.sin(S.time * 0.37)) * w; P.elbowR.lerp(_v.set(-0.7, -0.1, 0.8), w); P.elbowL.lerp(_v.set(-0.7, -0.1, -0.8), w);
  }
  _idleLimbs(w) {
    const { P } = this; P.footR.pos.lerp(_v.set(0.02, this.S.ground, 0.30), w); P.footR.rot.slerp(rot(0, -0.25, 0, _q), w); P.kneeR.lerp(_v.set(1, 0.1, 0.35), w);
  }
  _cheer(w) {
    const { P, S } = this, b = Math.abs(Math.sin(S.time * 5)) * 0.10;
    this.k.free(P.handR, 0.16, 1.70 + b, 0.34, w, 1.4, 0, 0); P.elbowR.lerp(_v.set(0.2, -0.3, 1), w); P.chestPitch = lerp(P.chestPitch, 0.25, w); P.hipPitch = lerp(P.hipPitch, 0.25, w); P.headPitch = lerp(P.headPitch, -0.1, w); P.shoulderReach = lerp(P.shoulderReach, 0.6, w);
  }
}

// Brings the crank to the nearest level position, blended by w
function levelCrank(a, w) { const t = Math.round(a / Math.PI) * Math.PI; return lerp(a, t, w); }

// ---- static presets for the viewer (dev/pose.js) ---------------------------------------------------------------
export const POSE_PRESETS = {
  attack: {}, crouch: { crouch: 1 }, extend: { crouch: -1 }, leanback: { lean: -1 }, leanfwd: { lean: 1 }, landing: { crouch: 0.9, hipY: -0.06 },
  pedal1: { pedal: 1, crank: 0.9 }, pedal2: { pedal: 1, crank: 2.5 }, pedal3: { pedal: 1, crank: 4.4 },
  nohander: { trick: 'nohander', e: 1 }, tuck: { trick: 'tuck', e: 1 }, nofooter: { trick: 'superman', e: 0.42 }, superman: { trick: 'superman', e: 1 }, seatgrab: { trick: 'seatgrab', e: 1 },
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
export function applyBike(bike, B, extra = {}) {
  bike.set({ rear: extra.rear || 0, front: extra.front || 0, steer: B.steer + B.bar, crank: B.crank, rearSpin: extra.rearSpin || 0, frontSpin: extra.frontSpin || 0, whip: B.whip, pedalR: B.pedalR, pedalL: B.pedalL, brake: extra.brake || 0 });
  bike.root.quaternion.copy(B.quat);
  bike.root.position.copy(B.pivot).negate().applyQuaternion(B.quat).add(B.pivot).add(B.pos);
}
