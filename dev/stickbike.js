// Stand-in with the same interface as BikeRig, built from the contract's hard points. For tests only.
import * as THREE from 'three';
const AX = new THREE.Vector3(-0.4462, 0.8949, 0).normalize(), HT = new THREE.Vector3(0.459, 0.620, 0);
export class StickBike {
  constructor() {
    this.root = new THREE.Group(); this.inner = new THREE.Group(); this.root.add(this.inner);
    const M = (c, r = 0.5) => new THREE.MeshStandardMaterial({ color: c, roughness: r });
    const blue = M('#1b4d8f', 0.3), dark = M('#15171a', 0.7), gold = M('#c79a45', 0.3);
    const tube = (p, a, b, r, m) => { const d = new THREE.Vector3().subVectors(b, a), g = new THREE.CylinderGeometry(r, r, d.length(), 12), o = new THREE.Mesh(g, m); o.position.copy(a).addScaledVector(d, 0.5); o.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize()); p.add(o); return o; };
    const P = (x, y, z = 0) => new THREE.Vector3(x, y, z);
    const F = this.inner; tube(F, P(0, 0), P(0.49, 0.53), 0.032, blue); tube(F, P(-0.10, 0.36), P(0.465, 0.60), 0.022, blue); tube(F, P(0, 0), P(-0.13, 0.42), 0.022, blue); tube(F, P(-0.13, 0.42), P(-0.17, 0.5), 0.014, dark);
    const sad = new THREE.Mesh(new THREE.CapsuleGeometry(0.035, 0.2, 4, 10).rotateZ(Math.PI / 2).scale(1, 0.5, 1.4), dark); sad.position.set(-0.215, 0.488, 0); F.add(sad);
    this.swing = new THREE.Group(); this.swing.position.set(0.02, 0.10, 0); F.add(this.swing);
    for (const z of [-0.07, 0.07]) { tube(this.swing, P(0, 0, z * 0.7), P(-0.46, -0.09, z), 0.014, blue); tube(this.swing, P(-0.15, 0.17, z * 0.6), P(-0.46, -0.09, z), 0.010, blue); }
    this.rw = this._wheel(M); this.rw.position.set(-0.46, -0.09, 0); this.swing.add(this.rw);
    this.crank = new THREE.Group(); F.add(this.crank); this.ped = {};
    for (const s of [1, -1]) { tube(this.crank, P(0, 0, 0.07 * s), P(0.165 * s, 0, 0.085 * s), 0.012, dark); const g = new THREE.Group(); g.position.set(0.165 * s, 0, 0.15 * s); this.crank.add(g); g.add(new THREE.Mesh(new THREE.BoxGeometry(0.105, 0.018, 0.1), dark)); this.ped[s] = g; }
    const cr = new THREE.Mesh(new THREE.TorusGeometry(0.075, 0.006, 6, 30), dark); cr.position.z = 0.055; this.crank.add(cr);
    this.steer = new THREE.Group(); this.steer.position.copy(HT); F.add(this.steer);
    const L = (v) => v.clone().sub(HT); for (const z of [-0.09, 0.09]) tube(this.steer, L(P(0.50, 0.66, z)), L(P(0.63, 0.40, z)), 0.02, gold);
    tube(this.steer, L(P(0.488, 0.668, -0.05)), L(P(0.488, 0.668, 0.05)), 0.03, dark);
    for (const s of [1, -1]) { tube(this.steer, L(P(0.488, 0.668, 0)), L(P(0.485, 0.695, 0.12 * s)), 0.015, dark); tube(this.steer, L(P(0.485, 0.695, 0.12 * s)), L(P(0.446, 0.705, 0.40 * s)), 0.015, dark); }
    this.low = new THREE.Group(); this.steer.add(this.low); for (const z of [-0.09, 0.09]) tube(this.low, L(P(0.60, 0.44, z)), L(P(0.815, 0.01, z)), 0.027, blue);
    this.fw = this._wheel(M); this.fw.position.copy(L(P(0.815, 0.01))); this.low.add(this.fw); this.lowY = AX.clone();
  }
  _wheel(M) {
    const g = new THREE.Group(); g.add(new THREE.Mesh(new THREE.TorusGeometry(0.33, 0.03, 10, 40), M('#121212', 0.95)), new THREE.Mesh(new THREE.TorusGeometry(0.295, 0.012, 8, 40), M('#d04020', 0.4)));
    for (let i = 0; i < 10; i++) { const s = new THREE.Mesh(new THREE.CylinderGeometry(0.0015, 0.0015, 0.58), M('#999')); s.rotation.z = i * Math.PI / 10; g.add(s); }
    return g;
  }
  set({ rear = 0, front = 0, steer = 0, crank = 0, rearSpin = 0, frontSpin = 0, whip = 0, pedalR = 0, pedalL = 0 }) {
    const q = new THREE.Quaternion().setFromAxisAngle(AX, whip); this.inner.quaternion.copy(q); this.inner.position.copy(HT).negate().applyQuaternion(q).add(HT);
    this.steer.quaternion.setFromAxisAngle(AX, steer - whip); this.low.position.copy(this.lowY).multiplyScalar(front);
    this.swing.rotation.z = -Math.asin(Math.min(1, rear / 0.469)); this.rw.rotation.z = -rearSpin; this.fw.rotation.z = -frontSpin; this.crank.rotation.z = -crank;
    this.ped[1].rotation.z = crank + pedalR; this.ped[-1].rotation.z = crank + pedalL;
  }
}
