// Procedural full-body animation for the rider.
//
// The rig does not care how the model's bones are oriented: for every bone it remembers the rest pose and rotates it by
// "the rotation that takes the rest direction (and its bend plane) to the wanted direction (and bend plane)".
// All targets are given in rider space = the space of `root` (the caller puts root at the bottom bracket, +X forward).
import * as THREE from 'three';

const V = () => new THREE.Vector3();
const _a = V(), _b = V(), _c = V(), _d = V(), _e = V(), _f = V(), _g = V(), _h = V(), _u = V(), _w = V(), _x = V(), _y = V(), _z = V(), _m = new THREE.Matrix4(), _m2 = new THREE.Matrix4();
const _q = new THREE.Quaternion(), _q2 = new THREE.Quaternion(), _qa = new THREE.Quaternion(), _qb = new THREE.Quaternion();
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
// Keeps x between lo and hi and gives way from m before the end, so that nothing runs into a stop
const soft = (x, lo, hi, m) => (x > hi - m ? hi - m * Math.exp((hi - m - x) / m) : x < lo + m ? lo + m * Math.exp((x - lo - m) / m) : x);
// The names of both sides, put together once and not in every picture
const SIDES = ['R', 'L'].map((s) => Object.fromEntries([['s', s], ['sg', s === 'R' ? 1 : -1], ...['clav', 'upperArm', 'foreArm', 'hand', 'thigh', 'shin', 'foot', 'toe', 'grip', 'sole', 'elbow', 'knee', 'open', 'pull', 'lift'].map((n) => [n, n + s])]));
// What a body can do (radians, parts of the length of the limb): arms and legs that hold on never lock out and never fold up completely
const ARM = [0.33, 0.972, 0.57], LEG = [0.42, 0.970], WRIST = [-0.30, 0.90], SIDEWAYS = [-0.74, 0.24], ANKLE = [-0.70, 0.47];
const GIVE = 0.022, STAY = 0.10, QUICK = 150, KNEE = 34;              // … · seconds for which the other side has to be the better one before an elbow goes there · how fast it can start to swing (rad/s²)
const FORE = 0.83, SINK = 0.40, CLEAR = 0.55;             // for the player's eye: the most of the forearm that may point away from him (its length across his line of sight never gets below 0.56 of the whole by itself) · how far the elbow should be below the shoulder in the picture, as a part of the upper arm · how far the wrist stays away from the upper arm there, in the same measure
const UPWARDS = 0.30, OVER = 0.20, ROUND = 20, COS = Array.from({ length: ROUND }, (_, i) => Math.cos(i / ROUND * 2 * Math.PI)), SIN = Array.from({ length: ROUND }, (_, i) => Math.sin(i / ROUND * 2 * Math.PI)), HU = [0.115, -0.085, 0.055, 0.035, -0.115, 0.075], BAR = [0.528, 0.728, 0.022, 0.470, 0.690, 0.050];   // helmet (chin bar, jaw: forward, up, radius) and what is in front of it (upper edge of the number plate, stem: x, y, radius)

// Orthonormal basis with X = dir and Y as close as possible to `pole`.
function basis(out, dir, pole) {
  _x.copy(dir).normalize();
  _y.copy(pole).addScaledVector(_x, -pole.dot(_x));
  if (_y.lengthSq() < 1e-10) _y.set(-_x.y, _x.x, 0.001).addScaledVector(_x, 0);
  _y.normalize(); _z.crossVectors(_x, _y);
  return out.makeBasis(_x, _y, _z);
}

const CHAIN = ['hips', 'spine1', 'spine2', 'chest', 'neck', 'head'], SPINE = [0, 0.35, 0.75, 1];
const AIR = [0.2, 0.3, 0.5, 0.8];                                  // how much of the wind of the ride each piece of a braid takes: close to the back it is calm

export class RiderRig {
  constructor(gltfScene) {
    this.root = new THREE.Group(); this.root.name = 'RiderRoot';
    this.root.add(gltfScene);
    this.scene = gltfScene;
    this.bones = {}; this.rest = {}; this.anchor = {}; this.morphs = []; this.tail = [];
    gltfScene.updateMatrixWorld(true);
    const inv = _m2.copy(this.root.matrixWorld).invert().clone();
    gltfScene.traverse((o) => {
      if (o.isBone) this.bones[o.name] = o;
      else if (/^(grip|sole)[RL]$|^(seat|headCenter)$/.test(o.name)) this.anchor[o.name] = o;
      if (o.isMesh && o.morphTargetDictionary) this.morphs.push(o);
      if (o.isMesh) o.frustumCulled = false;
    });
    for (let i = 1; this.bones['tail' + i]; i++) this.tail.push(this.bones['tail' + i]);
    for (const [n, b] of Object.entries(this.bones)) {
      const M = inv.clone().multiply(b.matrixWorld), p = V(), q = new THREE.Quaternion(), s = V();
      M.decompose(p, q, s);
      this.rest[n] = { p, q, dir: V(), pole: V(), len: 0 };
    }
    const R = this.rest, link = (n, c) => { R[n].dir.copy(R[c].p).sub(R[n].p); R[n].len = R[n].dir.length(); R[n].dir.normalize(); };
    link('hips', 'spine1'); link('spine1', 'spine2'); link('spine2', 'chest'); link('chest', 'neck'); link('neck', 'head');
    R.head.dir.copy(R.neck.dir); R.head.len = 0.2;
    for (const n of CHAIN) R[n].pole.set(1, 0, 0);
    for (const s of ['R', 'L']) {
      link('clav' + s, 'upperArm' + s); link('upperArm' + s, 'foreArm' + s); link('foreArm' + s, 'hand' + s);
      link('thigh' + s, 'shin' + s); link('shin' + s, 'foot' + s); link('foot' + s, 'toe' + s);
      R['clav' + s].pole.set(0, 1, 0);
      this._restPole('upperArm' + s, 'foreArm' + s, 'hand' + s); this._restPole('thigh' + s, 'shin' + s, 'foot' + s);
    }
    // anchor offsets relative to their bone, in the bone's rest frame
    this.off = {};
    for (const [n, a] of Object.entries(this.anchor)) {
      const M = inv.clone().multiply(a.matrixWorld), p = V(), q = new THREE.Quaternion(); M.decompose(p, q, V());
      const bn = a.parent.name, b = R[bn];
      const iq = b.q.clone().invert();
      this.off[n] = { bone: bn, p: p.clone().sub(b.p).applyQuaternion(iq), q: iq.multiply(q) };
    }
    const legs = R.thighR.len + R.shinR.len;
    this.dim = {
      leg: legs, arm: R.upperArmR.len + R.foreArmR.len, torso: R.hips.p.distanceTo(R.neck.p),
      hipZ: Math.abs(R.thighR.p.z), shoulderZ: Math.abs(R.upperArmR.p.z), scale: legs / 0.86,
    };
    this.wq = {}; this.wp = {};           // current pose in rider space
    for (const n of Object.keys(this.bones)) { this.wq[n] = R[n].q.clone(); this.wp[n] = R[n].p.clone(); }
    this.neutral = {}; for (const L of SIDES) this.neutral[L.hand] = R[L.foreArm].q.clone().invert().multiply(R[L.hand].q).multiply(this.off[L.grip].q);     // the fist as it hangs from the forearm by itself
    this.pose = newPose(); this.dt = -1; for (const n of ['elbowR', 'elbowL', 'kneeR', 'kneeL']) (this.bend = this.bend || {})[n] = V();      // where elbows and knees pointed in the last picture
    this.eye = V().set(1, 0, 0); this.top = V().set(0, 1, 0); this.see = this.low = this.over = 0;      // the player's line of sight, what is up in his picture, how much that counts for the arms, how much he turns over just now (riderPoses.js)
    this.fold = ARM[2]; this.J = new Float64Array(27); this.S = new Float64Array(ROUND); this.up = 0; this.gave = V();
    this.turn = [0, 1].map(() => ({ v: 0, w: 0, v1: 0, w1: 0, on: 1 })); this.most = new Float64Array(4); this.knee = [{ v: 0 }, { v: 0 }];      // elbows: speed of the swing and how long the other side has been the better one, before and after this picture
    this.order = Object.keys(this.bones).filter((n) => !n.startsWith('tail')).map((n) => { const b = this.bones[n], up = b.parent.isBone ? b.parent.name : null; return { b, q: this.wq[n], p: this.wp[n], up: up && this.wq[up] }; });
    this._tailInit();
  }

  _restPole(a, b, c) {                     // bend direction of a two-bone limb in the rest pose
    const R = this.rest, ac = _a.copy(R[c].p).sub(R[a].p).normalize(), ab = _b.copy(R[b].p).sub(R[a].p);
    const pole = V().copy(ab).addScaledVector(ac, -ab.dot(ac)).normalize();
    R[a].pole.copy(pole); R[b].pole.copy(pole);
  }

  // World (rider-space) rotation that moves bone n from its rest direction/pole to dir/pole.
  _aim(n, dir, pole, out) {
    const r = this.rest[n];
    basis(_m, dir, pole); basis(_m2, r.dir, r.pole);
    out.setFromRotationMatrix(_m); _q2.setFromRotationMatrix(_m2).invert();
    return out.multiply(_q2).multiply(r.q);
  }
  _child(parent, child) {                  // position of a child joint from the parent's current transform
    const R = this.rest;
    _q.copy(this.wq[parent]).multiply(_q2.copy(R[parent].q).invert());
    return this.wp[child].copy(R[child].p).sub(R[parent].p).applyQuaternion(_q).add(this.wp[parent]);
  }

  // p: a pose object (see newPose). Positions in rider space. dt: seconds since the last picture (-1: a picture by itself)
  apply(p, dt = -1) {
    this.dt = dt; this._torso(p); this._prop(p);
    // Where arms and legs were too short the body has given way (_near). When a hand lets go it does not fall back in one picture: it starts from where it had given way to and swings home
    const G = this.gave, hx = p.hips.x, hy = p.hips.y, hz = p.hips.z; G.multiplyScalar(dt < 0 ? 0 : Math.exp(-13 * dt)); if (G.lengthSq() > 1e-8) { p.hips.add(G); for (const n of CHAIN) this.wp[n].add(G); }
    this.held = false; for (let i = 0; i < 6 && this._near(p, !i, i); i++); G.set(p.hips.x - hx, p.hips.y - hy, p.hips.z - hz);
    for (const L of SIDES) {
      const H = p[L.hand], F = p[L.foot]; this._shoulder(p, L); if (H.free) this._loose(L.upperArm, L.foreArm, L.hand, H.pos, p[L.elbow], L.sg); else this._arm(p, L);
      this._child('hips', L.thigh); if (F.free) this._loose(L.thigh, L.shin, L.foot, F.pos, p[L.knee], L.sg); else this._leg(p, L);
      this._child(L.foot, L.toe); this.wq[L.toe].copy(this.wq[L.foot]).multiply(_q.copy(this.rest[L.foot].q).invert()).multiply(this.rest[L.toe].q);
      if (F.bend) { this.wq[L.toe].premultiply(_q.setFromAxisAngle(_z.set(0, 0, 1).applyQuaternion(F.rot), F.bend)); F.bend = 0; }      // heel up: the toes stay flat on the ground
    }
    this._write();
    for (const m of this.morphs) for (const L of SIDES) { const i = m.morphTargetDictionary[L.open], j = m.morphTargetDictionary[L.pull]; if (i !== undefined) m.morphTargetInfluences[i] = p[L.open]; if (j !== undefined) m.morphTargetInfluences[j] = p[L.pull] * p[L.hand].hold;
      const l = m.morphTargetDictionary[L.lift]; if (l !== undefined) m.morphTargetInfluences[l] = clamp(-((p[L.hand].turned || 0) + 0.105) / 0.436, -0.3, 1.2) * p[L.hand].hold; }      // the fist has turned further over the bar than the brake lever: the index finger reaches higher      // (pull: the finger on the brake lever, for gloves that have it)
  }

  // Hips position and a spine that bends from the pitch of the hips to the pitch of the chest (0 = upright, + = leaning forward)
  _torso(p) {
    const { rest: R, wq, wp } = this, roll = p.torsoRoll, yaw = p.torsoYaw; wp.hips.copy(p.hips);
    for (let i = 0; i < 4; i++) { const n = CHAIN[i], k = i / 3; if (i) this._child(CHAIN[i - 1], n); rotTorso(wq[n], lerp(p.hipPitch, p.chestPitch, SPINE[i]), roll * (0.4 + 0.6 * k) + p.hipRoll * (1 - k), yaw * (0.3 + 0.7 * k) + p.hipYaw * (1 - k)).multiply(R[n].q); }
    // the head looks along headPitch / headYaw (absolute), the neck shares the difference
    this._child('chest', 'neck'); rotTorso(wq.neck, lerp(p.chestPitch, p.headPitch, 0.45), roll * 0.6 + p.headRoll * 0.4, yaw * 0.5 + p.headYaw * 0.5).multiply(R.neck.q);
    this._child('neck', 'head'); rotTorso(wq.head, p.headPitch, p.headRoll, p.headYaw).multiply(R.head.q);
  }

  // The collar bone follows the hand a little: shoulders shrug and reach
  // where the shoulders come to be in pose p (wp.upperArmR, wp.upperArmL), before arms and legs are put on
  shoulders(p) { this._torso(p); for (const L of SIDES) this._shoulder(p, L); }
  _shoulder(p, L) {
    const { rest: R, wq, wp } = this; this._child('chest', L.clav); _q.copy(wq.chest).multiply(_q2.copy(R.chest.q).invert());
    _d.copy(R[L.clav].dir).applyQuaternion(_q); _e.copy(p[L.hand].pos).sub(wp[L.clav]).normalize(); if (p[L.hand].free) { _e.copy(p[L.hand].at).sub(wp[L.clav]).normalize(); _d.addScaledVector(_e, 1.5).normalize(); } else _d.addScaledVector(_e, p.shoulderReach).normalize(); _f.set(0, 1, 0).applyQuaternion(_q);
    this._aim(L.clav, _d, _f, wq[L.clav]); this._child(L.clav, L.upperArm);
  }

  // Arms fold only so far, then they hold the chest up: it turns about the hips, away from the bar
  _prop(p) {
    const { wp, dim: D } = this; let to = 0;
    for (let i = 0; i < 3; i++) {
      let turn = 0;
      for (const L of SIDES) {
        const H = p[L.hand], A = wp[L.upperArm]; if (H.hold < 0.01 || H.free) continue; this._shoulder(p, L); _g.copy(H.pos).sub(A).normalize(); this._fist(H, _g, _qa); this._end(L.grip, H.pos, _qa, _a);
        const d = _b.copy(A).sub(_a).length(), x = D.arm * this.fold + 0.025 - d, s = x <= 0 ? 0 : x < 0.05 ? x * x / 0.1 : x - 0.025; if (!i) this.J[L.sg > 0 ? 0 : 1] = d + s * H.hold ** 5; const need = this.J[L.sg > 0 ? 0 : 1] - d; if (need < 1e-4) continue;
        const rx = A.x - wp.hips.x, ry = A.y - wp.hips.y, r = Math.hypot(rx, ry); turn = Math.max(turn, need / (r * Math.max(0.35, (rx * _b.y - ry * _b.x) / (r * d))));
      }
      turn = Math.min(turn, 0.7 - to); if (turn < 1e-4) break; to += turn; p.hipPitch -= turn; p.chestPitch -= turn; this._torso(p);
    }
    // muscles take a moment: the chest is pushed up and comes down again, it does not jump
    const h = this.dt, up = this.up = h < 0 ? to : this.up + (to - this.up) * (1 - Math.exp(-15 * h)), d = to - up; if (Math.abs(d) > 1e-4) { p.hipPitch += d; p.chestPitch += d; this._torso(p); }
  }
  // How high the legs let him stand on the pedals. A trick that takes the feet off starts from there and comes home to there: otherwise he rises as soon as they are in the air and is pulled down in one picture when they are back
  stand(p) {
    for (let i = 0; i < 2; i++) { this._torso(p); for (const L of SIDES) { const F = p[L.foot]; this._child('hips', L.thigh); this._end(L.sole, F.pos, F.rot, _a).add(_c.set(0, F.up, 0).applyQuaternion(F.rot)); const m = this.dim.leg * LEG[1], d = _b.copy(_a).sub(this.wp[L.thigh]).length(), x = d - Math.min(m, soft(d, 0, m, GIVE * m)); if (x > 1e-4) { p.hips.addScaledVector(_b, x / d); for (const n of CHAIN) this.wp[n].addScaledVector(_b, x / d); } } }
  }
  // Hands that hold the bar and feet that stand on the pedals stay where they are: where arms or legs are too short (or folded too far) the body gives way
  _near(p, first, turn) {
    const { wp, wq, dim: D } = this; let moved = false;
    for (const L of SIDES) {
      const H = p[L.hand], F = p[L.foot];
      if (H.hold > 0.01 && !H.free) { this._shoulder(p, L); _g.copy(H.pos).sub(wp[L.upperArm]).normalize(); this._fist(H, _g, _qa); this._end(L.grip, H.pos, _qa, _a); moved = this._pull(p, wp[L.upperArm], _a, D.arm * ARM[0], this._most(L.sg > 0 ? 0 : 1, wp[L.upperArm], _a, D.arm * ARM[1], first), H.hold ** 5) || moved; }
      if (F.hold > 0.01 && !F.free) { this._child('hips', L.thigh); this._end(L.sole, F.pos, F.rot, _a).add(_c.set(0, F.up, 0).applyQuaternion(F.rot)); moved = this._pull(p, wp[L.thigh], _a, D.leg * LEG[0], Math.max(turn > 2 ? D.leg * 0.985 : 0, this._most(L.sg > 0 ? 2 : 3, wp[L.thigh], _a, D.leg * LEG[1], first)), F.hold) || moved; }      // (when saddle, arms and pedals pull in different directions the leg gets nearly straight before the foot has to leave the pedal)
    }
    // the seat above saddle and rear tyre (riderPoses.js `_seat`): the body goes up as a whole
    if (this.limit) { const h = p.hips; _c.copy(h); this.limit(); _c.subVectors(h, _c); if (_c.lengthSq() > 1e-7) { this.held = true; for (const n of CHAIN) wp[n].add(_c); if (turn < 1 && _c.lengthSq() > 1e-5) moved = true; } }
    // and the chin stays above stem and number plate, however low the chest comes
    if (p.clear > 0) {
      const o = this.off.headCenter, q = _q.copy(wq.head).multiply(_q2.copy(this.rest.head.q).invert()), C = _a.copy(o.p).applyQuaternion(wq.head).add(wp.head), X = _x.set(1, 0, 0).applyQuaternion(q), Y = _y.set(0, 1, 0).applyQuaternion(q);
      for (let i = 0; i < 6; i += 3) for (let j = 0; j < 6; j += 3) {
        _b.copy(C).addScaledVector(X, HU[i]).addScaledVector(Y, HU[i + 1]); _b.x -= BAR[j]; _b.y -= BAR[j + 1]; const z = Math.max(0, Math.abs(_b.z) - 0.06), d = Math.hypot(_b.x, _b.y, z), x = HU[i + 2] + BAR[j + 2] + 0.012 - d; if (x < 1e-3) continue;
        _b.z = 0; if (_b.y < 0.3 * Math.abs(_b.x)) _b.y = 0.3 * Math.abs(_b.x) + 1e-3; _b.normalize().multiplyScalar(x * p.clear); p.hips.add(_b); for (const n of CHAIN) wp[n].add(_b); C.add(_b); moved = true;
      }
    }
    return moved;
  }
  // A limb does not snap straight: the last finger's breadth before its full length the body already gives way a little (near the end of its reach a knee or elbow moves ten times as far as the hip)
  _most(i, A, E, max, first) { return first ? (this.most[i] = Math.min(max, soft(_b.copy(E).sub(A).length(), 0, max, GIVE * max))) : this.most[i]; }
  _pull(p, A, E, min, max, w) {
    const d = _b.copy(E).sub(A).length(), x = d > max ? d - max : d < min ? d - min : 0; if (Math.abs(x) < 1e-4) return false;
    _b.multiplyScalar(x * w / d); p.hips.add(_b); for (const n of CHAIN) this.wp[n].add(_b); return true;
  }
  // Where the joint is when its anchor (centre of the fist, middle of the sole) is at pos with the orientation q
  _end(anchor, pos, q, out) { const o = this.off[anchor]; return out.copy(o.p).applyQuaternion(_q.copy(q).multiply(_q2.copy(o.q).invert())).negate().add(pos); }

  // The fist on the bar, for a forearm that points along f: it keeps its place on the bar and only turns about it as far as the wrist asks for (across it it lies as the glove was made: every rider's hand holds the rubber at its own slant)
  _fist(H, f, out) {
    const a = H.axis; _x.copy(f).addScaledVector(a, -f.dot(a)); if (_x.lengthSq() < 1e-6) _x.copy(H.fwd); _x.normalize(); _y.crossVectors(a, _x);
    const e0 = Math.atan2(H.fwd.dot(_y), H.fwd.dot(_x)), e = soft(e0, WRIST[0], WRIST[1], 0.20);
    H.turned = e - e0; _x.multiplyScalar(Math.cos(e)).addScaledVector(_y, Math.sin(e)); _y.crossVectors(a, _x); return out.setFromRotationMatrix(_m.makeBasis(_x, _y, a));
  }

  // Arm: the fist sits on the bar or hangs free from the forearm (hold 1 … 0); the elbow goes where the pose wants it, as far as the wrist allows
  _arm(p, L) {
    const { rest: R, wq, wp } = this, H = p[L.hand], off = this.off[L.grip], LA = R[L.upperArm].len, LB = R[L.foreArm].len, A = wp[L.upperArm], M = wp[L.foreArm], E = wp[L.hand], w = H.hold, a = H.axis, sg = L.sg;
    const f = _g.copy(H.pos).sub(A).normalize(), last = this.bend[L.elbow], bk = _d.set(-1, 0, 0).applyQuaternion(_q.copy(wq.chest).multiply(_q2.copy(R.chest.q).invert())), rt = _e.set(0, 0, sg).applyQuaternion(_q); let way = 0; _qb.copy(this.neutral[L.hand]); const T = this.turn[sg > 0 ? 0 : 1]; T.v = T.v1; T.w = T.w1; T.v1 = T.w1 = 0; T.on = this.dt < 0 ? 1 : w > 0.98 ? Math.min(1, T.on + this.dt * 4) : 0;
    for (let k = this.dt >= 0 && last.lengthSq() > 0.5 ? -1 : 0; k < 3; k++) {      // (first with the elbow where it was: the forearm says how the fist lies on the bar, and that how far the wrist is bent)
      if (w < 1) { _u.copy(p[L.elbow]); this._aim(L.foreArm, f, _u, wq[L.foreArm]); _qb.copy(wq[L.foreArm]).multiply(this.neutral[L.hand]).multiply(rot(H.ext, H.dev * sg, H.twist * sg, _q)); }
      if (w > 0) { this._fist(H, f, _qa); if (w < 1) _qa.slerp(_qb, 1 - w); } else _qa.copy(_qb);
      this._end(L.grip, H.pos, _qa, E); const dir = _b.copy(E).sub(A), d0 = dir.length(), d = soft(d0, Math.abs(LA - LB) + 0.12, (LA + LB) * (0.975 + 0.023 * w), 0.004 + 0.02 * (1 - w)); dir.divideScalar(d0); if (d !== d0) E.copy(A).addScaledVector(dir, d);
      const x = (LA * LA - LB * LB + d * d) / (2 * d), h = Math.sqrt(Math.max(0, LA * LA - x * x)); _u.copy(p[L.elbow]).addScaledVector(dir, -p[L.elbow].dot(dir)); if (_u.lengthSq() < 1e-8) _u.set(0, 0, sg); _u.normalize();
      // The elbow can go round on a circle about the line shoulder – wrist. It goes as near to where the pose wants it as the body allows: the hand on the bar bends only so far to
      // the side, the upper arm neither goes behind the back nor through the ribs
      _w.crossVectors(dir, _u); const J = this.J, r = h / LA; J[0] = (d - x) / LB * dir.dot(a) * sg; J[1] = -h / LB * _u.dot(a) * sg; J[2] = -h / LB * _w.dot(a) * sg; J[3] = x / LA * dir.dot(bk); J[4] = r * _u.dot(bk); J[5] = r * _w.dot(bk); J[6] = x / LA * dir.dot(rt); J[7] = r * _u.dot(rt); J[8] = r * _w.dot(rt); J[9] = w; J[10] = _u.y; J[11] = _w.y;
      if (this.see > 0) {      // … and what the player sees of it: how much of the forearm points away from him; where elbow and wrist are in his picture, up and to the outside
        const e = this.eye, t = this.top, s = _c.crossVectors(e, t).multiplyScalar(sg); J[14] = this.see * (0.35 + 0.65 * w) * T.on; J[15] = (d - x) / LB * dir.dot(e); J[16] = -h / LB * _u.dot(e); J[17] = -h / LB * _w.dot(e); J[18] = x / LA * dir.dot(t); J[19] = r * _u.dot(t); J[20] = r * _w.dot(t); J[21] = x / LA * dir.dot(s); J[22] = r * _u.dot(s); J[23] = r * _w.dot(s); J[24] = this.low * w; J[25] = d / LA * dir.dot(t); J[26] = d / LA * dir.dot(s);
      } else J[14] = J[24] = 0;
      if (k < 0) way = Math.atan2(last.dot(_w), last.dot(_u)); else if (k < 2) way = this._round(J, last.dot(_u), last.dot(_w), T); _u.multiplyScalar(Math.cos(way)).addScaledVector(_w, Math.sin(way));
      M.copy(A).addScaledVector(dir, x).addScaledVector(_u, h); f.copy(E).sub(M).normalize();
    }
    last.copy(_u); this._aim(L.upperArm, _c.copy(M).sub(A), _u, wq[L.upperArm]); this._aim(L.foreArm, f, _u, wq[L.foreArm]);
    // turning the hand turns the forearm with it, half each
    _q.copy(wq[L.foreArm]).multiply(this.neutral[L.hand]).invert().premultiply(_qa); let t = 2 * Math.atan2(_q.x * f.x + _q.y * f.y + _q.z * f.z, _q.w); if (t > Math.PI) t -= 2 * Math.PI; else if (t < -Math.PI) t += 2 * Math.PI; wq[L.foreArm].premultiply(_q2.setFromAxisAngle(f, t * 0.5));
    wq[L.hand].copy(_qa).multiply(_q2.copy(off.q).invert());
  }

  // Angle of the elbow on its circle, from where the pose wants it (0). J: numbers of the arm, see above; lu, lw: where it was. It never swings round faster than an arm can.
  // A bent arm has two good places for it, above and below the line of the bar, and between them the hand would bend far to the side: it changes sides only as long as that costs next to nothing (or the other one is very much better)
  _round(J, lu, lw, T) {
    const live = this.dt >= 0 && lu * lu + lw * lw > 1e-4, l = live ? 1 / Math.hypot(lu, lw) : 0; let best = 1e9, at = 0; lu *= l; lw *= l;
    J[12] = lu; J[13] = lw; strain(J, ROUND, COS, SIN, this.S); for (let i = 0; i < ROUND; i++) { const v = this.S[i]; if (v < best) { best = v; at = i; } }
    if (live) { const S = this.S, now = (Math.round(Math.atan2(lw, lu) / (2 * Math.PI) * ROUND) + ROUND) % ROUND; let i = now; for (;;) { const a = (i + 1) % ROUND, b = (i + ROUND - 1) % ROUND, n = S[a] < S[b] ? a : b; if (S[n] >= S[i]) break; i = n; } let d = (at - now + ROUND) % ROUND, go = 1, top = S[now]; if (d > ROUND / 2) { d = ROUND - d; go = ROUND - 1; } for (let k = 1, j = now; k < d; k++) { j = (j + go) % ROUND; top = Math.max(top, S[j]); } if (top > S[now] + OVER && S[i] < best + 0.8 - 0.4 * this.over) { at = i; best = S[i]; }
      // when both are nearly as good the better one changes from picture to picture: he only goes over when it has been the other one for a while
      const far = Math.abs(at - i); if (Math.min(far, ROUND - far) > 2 && (T.w1 = T.w + this.dt) < STAY * (1 - 0.5 * this.over)) { at = i; best = S[i]; } }
    let y = at / ROUND * 2 * Math.PI; for (let s = Math.PI / ROUND; s > 0.004; s *= 0.4) { _c2[0] = Math.cos(y - s); _s2[0] = Math.sin(y - s); _c2[1] = Math.cos(y + s); _s2[1] = Math.sin(y + s); strain(J, 2, _c2, _s2, _o2); const m = _o2[0], n = _o2[1], q = m + n - 2 * best; y += q > 1e-12 ? clamp(0.5 * s * (m - n) / q, -s, s) : 0; _c2[0] = Math.cos(y); _s2[0] = Math.sin(y); strain(J, 1, _c2, _s2, _o2); best = _o2[0]; }
    if (!live) return wrap(y); const a = Math.atan2(lw, lu), h = Math.min(this.dt, 0.05), d = wrap(y - a), v = clamp(d * 20, -11, 11), up = QUICK * (v * T.v >= 0 && Math.abs(v) > Math.abs(T.v) ? 1 : 2) * h, k = T.v1 = T.v + clamp(v - T.v, -up, up);
    return a + (k * d > 0 && Math.abs(k * h) > Math.abs(d) ? d : k * h);
  }

  // Leg: the sole stands on the pedal (or is in the air); when the ankle cannot bend any further the heel comes up and the pedal turns with the foot (tip)
  _leg(p, L) {
    const { rest: R, wq, wp } = this, F = p[L.foot], off = this.off[L.sole], LA = R[L.thigh].len, LB = R[L.shin].len, A = wp[L.thigh], M = wp[L.shin], E = wp[L.foot]; let tip = 0;
    // the knee goes round to where the pose wants it like something that has weight: when a leg folds or stretches quickly it does not turn from one picture to the next
    const last = this.bend[L.knee], T = this.knee[L.sg > 0 ? 0 : 1], live = this.dt >= 0 && last.lengthSq() > 0.5; if (!live) T.v = 0;
    for (let k = 0; k < 4; k++) {
      _qa.copy(F.rot); if (tip) _qa.multiply(_q.setFromAxisAngle(_z.set(0, 0, 1), tip));
      this._end(L.sole, F.pos, _qa, E).add(_c.set(0, F.up, 0).applyQuaternion(_qa)); const dir = _b.copy(E).sub(A), d0 = dir.length(), d = soft(soft(d0, Math.abs(LA - LB) + 0.12, 9, 0.003 + 0.07 * (1 - F.hold)), -9, (LA + LB) * (0.985 + 0.0135 * F.hold), 0.003 + 0.022 * (1 - F.hold)); dir.divideScalar(d0); if (d !== d0) E.copy(A).addScaledVector(dir, d);      // (a foot in the air never pulls its leg quite straight: there the knee would fly ten times as far as the foot)
      const x = (LA * LA - LB * LB + d * d) / (2 * d), h = Math.sqrt(Math.max(0, LA * LA - x * x)); _u.copy(p[L.knee]).addScaledVector(dir, -p[L.knee].dot(dir)); if (_u.lengthSq() < 1e-8) _u.set(0, 0, L.sg); _u.normalize();
      if (live) { _w.crossVectors(dir, _u); const t = Math.min(this.dt, 0.05), a = Math.atan2(last.dot(_w), last.dot(_u)), j = (T.v + a * KNEE) * t, e = Math.exp(-KNEE * t), way = (a + j) * e; if (k === 3) T.v = (T.v - j * KNEE) * e; _u.multiplyScalar(Math.cos(way)).addScaledVector(_w, Math.sin(way)); }
      M.copy(A).addScaledVector(dir, x).addScaledVector(_u, h);
      if (k < 3) { _c.copy(M).sub(E); const raw = Math.atan2(_c.dot(_x.set(1, 0, 0).applyQuaternion(_qa)), _c.dot(_y.set(0, 1, 0).applyQuaternion(_qa))) - tip; tip = soft(raw, ANKLE[0], ANKLE[1], 0.22) - raw; }
    }
    last.copy(_u); this._aim(L.thigh, _c.copy(M).sub(A), _u, wq[L.thigh]); this._aim(L.shin, _c.copy(E).sub(M), _u, wq[L.shin]); wq[L.foot].copy(_qa).multiply(_q2.copy(off.q).invert()); F.tip = tip;
  }

  // A limb without anything to hold on to: wrist or ankle at pos, hand and foot simply go on in its direction (crash)
  _loose(a, b, c, pos, pole, sg) {
    const { rest: R, wq, wp } = this, LA = R[a].len, LB = R[b].len, A = wp[a], M = wp[b], E = wp[c].copy(pos), dir = _b.copy(E).sub(A), d0 = dir.length() || 1e-6, d = clamp(d0, Math.abs(LA - LB) + 0.12, (LA + LB) * 0.9985); dir.divideScalar(d0); if (d !== d0) E.copy(A).addScaledVector(dir, d);
    const x = (LA * LA - LB * LB + d * d) / (2 * d), h = Math.sqrt(Math.max(0, LA * LA - x * x)); _u.copy(pole).addScaledVector(dir, -pole.dot(dir)); if (_u.lengthSq() < 1e-8) _u.set(0, 0, sg); _u.normalize(); M.copy(A).addScaledVector(dir, x).addScaledVector(_u, h);
    this._aim(a, _c.copy(M).sub(A), _u, wq[a]); this._aim(b, _c.copy(E).sub(M), _u, wq[b]); wq[c].copy(wq[b]).multiply(_q2.copy(R[b].q).invert()).multiply(R[c].q);
  }

  // Converts rider-space bone transforms to local ones, honouring the model's hierarchy.
  _write() {
    for (const o of this.order) {
      if (o.up) { o.b.quaternion.copy(_q.copy(o.up).invert()).multiply(o.q); continue; }        // the offsets stay as they are: nothing is stretched
      const arm = o.b.parent; arm.updateMatrix(); _m.copy(this._armInv || (this._armInv = armatureInverse(arm, this.root))); o.b.position.copy(o.p).applyMatrix4(_m); o.b.quaternion.setFromRotationMatrix(_m2.extractRotation(_m)).multiply(o.q);
    }
  }

  // --- secondary motion: a verlet chain for hair braids, simulated in world space
  _tailInit() {
    if (!this.tail.length) return;
    const R = this.rest; this.tl = this.tail.map((b, i) => {
      const n = b.name, nx = this.tail[i + 1]?.name; if (nx) { R[n].dir.copy(R[nx].p).sub(R[n].p); R[n].len = R[n].dir.length(); R[n].dir.normalize(); }
      else { const pv = this.tail[i - 1]?.name; R[n].dir.copy(pv ? R[pv].dir : _a.set(0, -1, 0)); R[n].len = pv ? R[pv].len : 0.1; }
      R[n].pole.set(1, 0, 0.01);
      return { p: V(), o: V(), b, r: R[n] };
    });
    this.tailReady = false;
  }
  updateTail(dt, wind = null) {
    if (!this.tail.length) return;
    const head = this.bones.head; head.updateWorldMatrix(true, false);
    const first = this.tail[0]; first.updateWorldMatrix(true, false);
    const root = _a.setFromMatrixPosition(first.matrixWorld), T = this.tl, h = Math.min(dt, 1 / 30);
    const was = this._tailAt || (this._tailAt = V()); if (!this.tailReady) was.copy(root); _c.copy(root).sub(was); was.copy(root); const calm = Math.pow(0.93, h * 60), on = dt > 1e-4, go = on && this.tailReady ? Math.min(dt / (this._tailH || dt), 6) : 1; if (on) this._tailH = dt;      // it swings out against the head it hangs on, not against the street; pictures come in uneven steps: its way is measured by the time (it was thrown over the helmet by every short picture after a long one)
    for (let i = 0; i < T.length; i++) {
      const t = T[i]; if (!this.tailReady) { t.p.copy(root).add(_b.set(-0.3, -1, 0).normalize().multiplyScalar(t.r.len * (i + 1))); t.o.copy(t.p); }
      if (!on) { t.p.add(_c); t.o.add(_c); continue; }
      _b.copy(t.p).sub(t.o).multiplyScalar(go).sub(_c).multiplyScalar(calm).add(_c); t.o.copy(t.p); t.p.add(_b); t.p.y -= 9.8 * h * h; if (wind) t.p.addScaledVector(wind, h * h * AIR[Math.min(i, 3)]);
    }
    this.tailReady = true;
    const hc = _d.setFromMatrixPosition(this.anchor.headCenter ? this.anchor.headCenter.matrixWorld : head.matrixWorld);
    for (let k = 0; k < 4; k++) { for (let i = 0; i < T.length; i++) {
      const t = T[i], prev = i ? T[i - 1].p : root;
      if (i) {                                                         // hair does not kink: at most 30° from one piece to the next, the rest of the bend goes on along the braid
        const a = i > 1 ? T[i - 2].p : root, c = t.p, x = prev.x - (a.x + c.x) / 2, y = prev.y - (a.y + c.y) / 2, z = prev.z - (a.z + c.z) / 2, s = Math.sqrt(x * x + y * y + z * z), most = 0.13 * (t.r.len + T[i - 1].r.len);
        if (s > most) { const e = 0.5 * (s - most) / s; prev.x -= x * e; prev.y -= y * e; prev.z -= z * e; c.x += x * e; c.y += y * e; c.z += z * e; _b.copy(prev).sub(a); prev.copy(a).addScaledVector(_b, T[i - 1].r.len / (_b.length() || 1e-6)); }
      }
      _b.copy(t.p).sub(prev); const d = _b.length() || 1e-6; t.p.copy(prev).addScaledVector(_b, t.r.len / d);
      _e.copy(t.p).sub(hc); if (_e.lengthSq() < 0.0225) t.p.copy(hc).addScaledVector(_e.normalize(), 0.15);
      if (this.floor) t.p.y = Math.max(t.p.y, this.floor(t.p.x, t.p.y) + 0.02);      // in a fall the braid lies on the ground
    } this.tailGuard?.(T, root, k, on && k === 3, on ? h : 0); }                       // out of the back plate and the neck brace (bodygear.js)
    // Every piece goes on from the one before it by the shortest way: no twist, a braid that points straight back is not wrung
    head.getWorldQuaternion(_qa); _qb.copy(this.rest.head.q).invert().premultiply(_qa);
    for (let i = 0; i < T.length; i++) {
      const t = T[i], r = t.r; _b.copy(t.p).sub(i ? T[i - 1].p : root).normalize(); _e.copy(r.dir).applyQuaternion(_qb).normalize(); _qb.premultiply(_q.setFromUnitVectors(_e, _b));
      t.b.quaternion.copy(_qa.invert()).multiply(_q.copy(_qb).multiply(r.q)); _qa.copy(_q);
    }
  }
}

function armatureInverse(arm, root) {
  const M = new THREE.Matrix4(); let o = arm;
  while (o && o !== root) { o.updateMatrix(); M.premultiply(o.matrix); o = o.parent; }
  return M.invert();
}
// How little an arm likes to have its elbow at the angle with this cosine and sine: away from the pose, hand bent sideways, elbow behind the back, elbow in the ribs, another place than before,
// and rather up than down while the hand holds the bar
// (n angles in one go, cosines and sines in C and S, the answers in out: single numbers that go into a function and come back are wrapped up as objects, sixty times for every picture)
const _c2 = new Float64Array(2), _s2 = new Float64Array(2), _o2 = new Float64Array(2);
function strain(J, n, C, S, out) { const lu = J[12], lw = J[13]; for (let i = 0; i < n; i++) { const c = C[i], s = S[i];
  const g = J[0] + J[1] * c + J[2] * s, b = J[3] + J[4] * c + J[5] * s - 0.12, r = 0.12 - J[6] - J[7] * c - J[8] * s, o = g < SIDEWAYS[0] + 0.1 ? SIDEWAYS[0] + 0.1 - g : g > SIDEWAYS[1] - 0.1 ? g - SIDEWAYS[1] + 0.1 : 0;
  out[i] = 1 - c + J[9] * 70 * o * o + (b > 0 ? 9 * b * b : 0) + (r > 0 ? 14 * r * r : 0) + 0.12 * (1 - c * lu - s * lw) - UPWARDS * (J[9] - J[24]) * (J[10] * c + J[11] * s);
  if (J[14] > 0) {      // a forearm that points away from the player is a stump on his screen, a fist right behind the elbow is no hand, and with the elbow at the height of the shoulder he looks like a scarecrow
    const q = Math.abs(J[15] + J[16] * c + J[17] * s) - FORE, h = J[18] + J[19] * c + J[20] * s, z = J[21] + J[22] * c + J[23] * s, k = clamp((h * J[25] + z * J[26]) / (h * h + z * z + 1e-6), 0, 1), v = CLEAR - Math.hypot(J[25] - k * h, J[26] - k * z), y = h + SINK;
    out[i] += J[14] * ((q > 0 ? 300 * q * q : 0) + (v > 0 ? 30 * v * v : 0)) + (y > 0 ? J[24] * 20 * y * y : 0);
  } }
}
const lerp = (a, b, t) => a + (b - a) * t, wrap = (a) => a - 2 * Math.PI * Math.round(a / (2 * Math.PI));
const _e1 = new THREE.Euler();
// pitch: + = forward (clockwise seen from the camera), roll: + = towards the rider's right, yaw: + = to the rider's left
function rotTorso(q, pitch, roll, yaw) { return q.setFromEuler(_e1.set(roll, yaw, -pitch, 'YZX')); }

// Orientation from bike-style angles: forward direction pitch (up = +), then yaw, then roll.
export function rot(pitchUp = 0, yaw = 0, roll = 0, q = new THREE.Quaternion()) { return q.setFromEuler(_e1.set(roll, yaw, pitchUp, 'YZX')); }

// hold: 1 = the hand is bound to the bar (axis: along the bar to the right, fwd: where the knuckles point), the foot to the pedal; 0 = it hangs free from the forearm,
// bent by ext (up), dev (towards the thumb) and twist. free: in a fall, the shoulder goes to at as far as the collar bone can. A foot always has the orientation rot and stands up above pos; tip (result) = how far the heel had to come up
export function newPose() {
  const h = () => ({ pos: V(), rot: new THREE.Quaternion(), free: false, hold: 1, at: V(), axis: V().set(0, 0, 1), fwd: V().set(1, 0, 0), ext: 0, dev: 0, twist: 0, up: 0, tip: 0 });
  return {
    hips: V().set(-0.2, 0.74, 0), hipPitch: 0.6, chestPitch: 0.9, torsoRoll: 0, torsoYaw: 0, hipRoll: 0, hipYaw: 0, headPitch: 0.1, headYaw: 0, headRoll: 0, clear: 1,
    handR: h(), handL: h(), footR: h(), footL: h(), shoulderReach: 0.25,
    elbowR: V().set(-0.4, 0.35, 1), elbowL: V().set(-0.4, 0.35, -1), kneeR: V().set(1, 0.3, 0.35), kneeL: V().set(1, 0.3, -0.35),
    openR: 0, openL: 0, pullR: 0, pullL: 0,
  };
}
export { clamp };
