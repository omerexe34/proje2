// Procedural full-body animation for the rider.
//
// The rig does not care how the model's bones are oriented: for every bone it remembers the rest pose and rotates it by
// "the rotation that takes the rest direction (and its bend plane) to the wanted direction (and bend plane)".
// All targets are given in rider space = the space of `root` (the caller puts root at the bottom bracket, +X forward).
import * as THREE from 'three';

const V = () => new THREE.Vector3();
const _a = V(), _b = V(), _c = V(), _d = V(), _e = V(), _f = V(), _x = V(), _y = V(), _z = V(), _m = new THREE.Matrix4(), _m2 = new THREE.Matrix4();
const _q = new THREE.Quaternion(), _q2 = new THREE.Quaternion();
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);

// Orthonormal basis with X = dir and Y as close as possible to `pole`.
function basis(out, dir, pole) {
  _x.copy(dir).normalize();
  _y.copy(pole).addScaledVector(_x, -pole.dot(_x));
  if (_y.lengthSq() < 1e-10) _y.set(-_x.y, _x.x, 0.001).addScaledVector(_x, 0);
  _y.normalize(); _z.crossVectors(_x, _y);
  return out.makeBasis(_x, _y, _z);
}

const CHAIN = ['hips', 'spine1', 'spine2', 'chest', 'neck', 'head'];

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
    this.pose = newPose();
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

  // p: a pose object (see newPose). Positions in rider space.
  apply(p) {
    const { rest: R, wq, wp } = this, D = this.dim;
    // --- torso: hips position + a spine curve from hip pitch to chest pitch (0 = upright, + = leaning forward)
    const roll = p.torsoRoll, yaw = p.torsoYaw;
    wp.hips.copy(p.hips);
    const pitches = [p.hipPitch, lerp(p.hipPitch, p.chestPitch, 0.35), lerp(p.hipPitch, p.chestPitch, 0.75), p.chestPitch];
    for (let i = 0; i < 4; i++) {
      const n = CHAIN[i], k = i / 3;
      if (i) this._child(CHAIN[i - 1], n);
      rotTorso(wq[n], pitches[i], roll * (0.4 + 0.6 * k), yaw * (0.3 + 0.7 * k)).multiply(R[n].q);
    }
    // --- neck and head: look along headPitch/headYaw (absolute), neck shares the difference
    this._child('chest', 'neck');
    const np = lerp(p.chestPitch, p.headPitch, 0.45);
    rotTorso(wq.neck, np, roll * 0.6 + p.headRoll * 0.4, yaw * 0.5 + p.headYaw * 0.5).multiply(R.neck.q);
    this._child('neck', 'head');
    rotTorso(wq.head, p.headPitch, p.headRoll, p.headYaw).multiply(R.head.q);
    // --- arms and legs
    for (const s of ['R', 'L']) {
      const hand = p['hand' + s], foot = p['foot' + s], sg = s === 'R' ? 1 : -1;
      // clavicle follows the hand a little so that shoulders shrug and reach
      this._child('chest', 'clav' + s);
      _q.copy(wq.chest).multiply(_q2.copy(R.chest.q).invert());
      const cd = _d.copy(R['clav' + s].dir).applyQuaternion(_q);
      _e.copy(hand.pos).sub(wp['clav' + s]).normalize();
      cd.addScaledVector(_e, p.shoulderReach); _f.set(0, 1, 0).applyQuaternion(_q);
      this._aim('clav' + s, cd.normalize(), _f, wq['clav' + s]);
      this._child('clav' + s, 'upperArm' + s);
      this._limb('upperArm' + s, 'foreArm' + s, 'hand' + s, hand, 'grip' + s, _f.copy(p['elbow' + s]), sg);
      this._child('hips', 'thigh' + s);
      this._limb('thigh' + s, 'shin' + s, 'foot' + s, foot, 'sole' + s, _f.copy(p['knee' + s]), sg);
      // toe bends up when the heel lifts
      this._child('foot' + s, 'toe' + s); wq['toe' + s].copy(wq['foot' + s]).multiply(_q.copy(R['foot' + s].q).invert()).multiply(R['toe' + s].q);
    }
    this._write();
    for (const m of this.morphs) for (const s of ['R', 'L']) {
      const i = m.morphTargetDictionary['open' + s]; if (i !== undefined) m.morphTargetInfluences[i] = p['open' + s];
    }
  }

  // Two-bone IK so that the anchor (fist centre / sole) sits on target.pos with orientation target.rot.
  _limb(a, b, c, target, anchor, pole, sg) {
    const { rest: R, wq, wp } = this, off = this.off[anchor], LA = R[a].len, LB = R[b].len, A = wp[a];
    // end joint orientation and position from the anchor
    const qe = wq[c];
    if (target.free) qe.copy(R[c].q); else qe.copy(target.rot).multiply(_q.copy(off.q).invert());
    const E = target.free ? _a.copy(target.pos) : _a.copy(off.p).applyQuaternion(qe).negate().add(target.pos);
    const dir = _b.copy(E).sub(A); let d = dir.length();
    const max = (LA + LB) * 0.9985;
    if (d > max) { dir.multiplyScalar(max / d); d = max; E.copy(A).add(dir); }
    const min = Math.abs(LA - LB) + 0.12; if (d < min) { dir.setLength(min); d = min; E.copy(A).add(dir); }
    dir.divideScalar(d);
    const x = (LA * LA - LB * LB + d * d) / (2 * d), h = Math.sqrt(Math.max(0, LA * LA - x * x));
    pole.addScaledVector(dir, -pole.dot(dir)); if (pole.lengthSq() < 1e-8) pole.set(0, 0, sg); pole.normalize();
    const mid = wp[b].copy(A).addScaledVector(dir, x).addScaledVector(pole, h);
    this._aim(a, _c.copy(mid).sub(A), pole, wq[a]);
    this._aim(b, _c.copy(E).sub(mid), pole, wq[b]);
    wp[c].copy(E);
    if (target.free) {                     // hand/foot simply continues the limb
      _q.copy(wq[b]).multiply(_q2.copy(R[b].q).invert()); qe.copy(_q).multiply(R[c].q);
    }
  }

  // Converts rider-space bone transforms to local ones, honouring the model's hierarchy.
  _write() {
    const { bones, wq, wp } = this;
    for (const n of Object.keys(bones)) {
      const b = bones[n]; if (n.startsWith('tail')) continue;
      const pn = b.parent.isBone ? b.parent.name : null;
      if (pn) {
        b.quaternion.copy(_q.copy(wq[pn]).invert()).multiply(wq[n]);
        // keep rest offsets (no stretching) except for the root
      } else {
        const arm = b.parent; arm.updateMatrix();
        _m.copy(this._armInv || (this._armInv = armatureInverse(arm, this.root)));
        b.position.copy(wp[n]).applyMatrix4(_m);
        b.quaternion.setFromRotationMatrix(_m2.extractRotation(_m)).multiply(wq[n]);
      }
    }
  }

  // --- secondary motion: a verlet chain for hair braids, simulated in world space
  _tailInit() {
    if (!this.tail.length) return;
    const R = this.rest; this.tl = this.tail.map((b, i) => {
      const n = b.name, nx = this.tail[i + 1]?.name; if (nx) { R[n].dir.copy(R[nx].p).sub(R[n].p); R[n].len = R[n].dir.length(); R[n].dir.normalize(); }
      else { const pv = this.tail[i - 1]?.name; R[n].dir.copy(pv ? R[pv].dir : _a.set(0, -1, 0)); R[n].len = pv ? R[pv].len : 0.1; }
      R[n].pole.set(1, 0, 0.01);
      return { p: V(), o: V() };
    });
    this.tailReady = false;
  }
  updateTail(dt, wind = null) {
    if (!this.tail.length) return;
    const head = this.bones.head; head.updateWorldMatrix(true, false);
    const first = this.tail[0]; first.updateWorldMatrix(true, false);
    const root = _a.setFromMatrixPosition(first.matrixWorld), T = this.tl, R = this.rest;
    const h = Math.min(dt, 1 / 30);
    T.forEach((t, i) => {
      const L = R[this.tail[i].name].len;
      if (!this.tailReady) { t.p.copy(root).add(_b.set(-0.3, -1, 0).normalize().multiplyScalar(L * (i + 1))); t.o.copy(t.p); }
      _b.copy(t.p).sub(t.o).multiplyScalar(0.985); t.o.copy(t.p); t.p.add(_b); t.p.y -= 9.8 * h * h; if (wind) t.p.addScaledVector(wind, h * h);
    });
    this.tailReady = true;
    const back = _c.set(-1, 0, 0).transformDirection(this.root.matrixWorld), hc = _d.setFromMatrixPosition(this.anchor.headCenter ? this.anchor.headCenter.matrixWorld : head.matrixWorld);
    for (let k = 0; k < 4; k++) {
      let prev = root;
      T.forEach((t, i) => {
        const L = R[this.tail[i].name].len; _b.copy(t.p).sub(prev); const d = _b.length() || 1e-6; t.p.copy(prev).addScaledVector(_b, L / d);
        _e.copy(t.p).sub(hc); if (_e.lengthSq() < 0.0225) t.p.copy(hc).addScaledVector(_e.normalize(), 0.15);
        prev = t.p;
      });
    }
    let parentQ = head.getWorldQuaternion(new THREE.Quaternion()), prev = root; const rootQ = this.root.getWorldQuaternion(_q2.clone());
    this.tail.forEach((b, i) => {
      const n = b.name, r = R[n]; _b.copy(T[i].p).sub(prev).normalize();
      basis(_m, _b, back); basis(_m2, r.dir, r.pole); const q = new THREE.Quaternion().setFromRotationMatrix(_m).multiply(_q.setFromRotationMatrix(_m2).invert()).multiply(r.q);
      b.quaternion.copy(_q.copy(parentQ).invert()).multiply(q); parentQ = q; prev = T[i].p;
    });
    void rootQ;
  }
}

function armatureInverse(arm, root) {
  const M = new THREE.Matrix4(); let o = arm;
  while (o && o !== root) { o.updateMatrix(); M.premultiply(o.matrix); o = o.parent; }
  return M.invert();
}
const lerp = (a, b, t) => a + (b - a) * t;
const _e1 = new THREE.Euler();
// pitch: + = forward (clockwise seen from the camera), roll: + = towards the rider's right, yaw: + = to the rider's left
function rotTorso(q, pitch, roll, yaw) { return q.setFromEuler(_e1.set(roll, yaw, -pitch, 'YZX')); }

// Orientation from bike-style angles: forward direction pitch (up = +), then yaw, then roll.
export function rot(pitchUp = 0, yaw = 0, roll = 0, q = new THREE.Quaternion()) { return q.setFromEuler(_e1.set(roll, yaw, pitchUp, 'YZX')); }

export function newPose() {
  const h = () => ({ pos: V(), rot: new THREE.Quaternion(), free: false });
  return {
    hips: V().set(-0.2, 0.74, 0), hipPitch: 0.6, chestPitch: 0.9, torsoRoll: 0, torsoYaw: 0, headPitch: 0.1, headYaw: 0, headRoll: 0,
    handR: h(), handL: h(), footR: h(), footL: h(), shoulderReach: 0.25,
    elbowR: V().set(-0.4, 0.35, 1), elbowL: V().set(-0.4, 0.35, -1), kneeR: V().set(1, 0.3, 0.35), kneeL: V().set(1, 0.3, -0.35),
    openR: 0, openL: 0,
  };
}
export { clamp };
