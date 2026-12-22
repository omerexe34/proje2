// Side-chase camera: a little behind the pure side view, looks ahead with speed, pulls back for big airs and never dips into the hill.
import * as THREE from 'three';
import { clamp, damp, lerp, DEG, noise1, smoothstep } from '../core/math.js';

export class CameraRig {
  constructor(cam) { this.cam = cam; this.style = {}; this.shake = 0; this.t = 0; this.mode = 'ride'; this.o = { x: 0, y: 0, vx: 0, vy: 0, dist: 11, yaw: 20, pitch: 0, fov: 40, roll: 0 }; this.first = true; this.kick = 0; }
  addShake(v) { this.shake = Math.min(1.4, this.shake + v); }
  // s: { x, y, vx, vy, speed, air (s), height (m above ground), ground (y under rider), flip, slowmo, crash, finish, track }
  update(dt, s, world) {
    const Y = this.style, o = this.o, c = this.cam, asp = c.aspect, portrait = asp < 1, sp = clamp(s.speed / 22, 0, 1.3), h = clamp(s.height / 9, 0, 1), k = this.first ? 1e3 : 1; this.t += dt;
    // on narrow screens the view needs more distance to show what is coming
    const wide = clamp(1.78 / asp, 0.82, 2.1), fit = lerp(1, wide, 0.55), want = s.crash ? 9 : ((Y.dist ?? 9.2) + 3.1 * sp + 4.6 * h) * fit;
    o.dist = damp(o.dist, want, (want > o.dist ? 1.7 : 1.1) * k, dt); o.yaw = damp(o.yaw, (s.finish ? 34 : s.crash ? 12 : 15 + 11 * sp - 5 * h), 1.6 * k, dt);
    o.fov = damp(o.fov, (portrait ? 50 : 39) + 6 * sp + (s.slowmo ? -5 : 0), 2.2 * k, dt);
    // look at a point ahead of the rider and between rider and landing
    const up = Y.up ?? 0.75, ahead = (portrait ? 0.9 : 2.0) + (portrait ? 1.9 : 3.3) * sp, slope = clamp(s.vy / Math.max(4, s.vx), -0.9, 0.5), tx = s.x + ahead, ty = s.y + up + ahead * slope * 0.55 - Math.max(0, s.height - 1.5) * 0.30;
    if (this.first) { o.x = tx; o.y = ty; } o.x = damp(o.x, tx, 9 * k, dt); o.y = damp(o.y, ty, (s.air > 0.15 ? 5.2 : 7.5) * k, dt); if (Math.abs(tx - o.x) > 6) o.x = tx - 6 * Math.sign(tx - o.x);
    const yaw = o.yaw * DEG, pitch = ((Y.pitch ?? 9.5) + (portrait ? 1.5 : 0)) * DEG - slope * 0.10, cp = Math.cos(pitch), d = o.dist, px = o.x - Math.sin(yaw) * d * cp, pz = Math.cos(yaw) * d * cp; let py = o.y + Math.sin(pitch) * d;
    if (world) { const g = Math.max(world.H(px, pz), world.H(px + 1.5, pz - 1.5), world.H(px + 3, pz - 3.5) - 0.2) + 1.15; this.lift = damp(this.lift || 0, Math.max(0, g - py), 6 * k, dt); py = Math.max(py + this.lift, g - 0.3); }
    c.position.set(px, py, pz); c.up.set(0, 1, 0); c.lookAt(o.x, o.y + (this.lift || 0) * 0.35, 0);
    this.shake = Math.max(0, this.shake - dt * 2.6 * (0.3 + this.shake)); const a = this.shake * this.shake, rough = s.grounded ? 0.0016 * s.speed / 14 * (s.rough || 1) : 0; if (a + rough > 1e-5) { const f = this.t * 23, m = this.reduce ? 0.25 : 1; c.rotateX((a * 0.030 + rough) * noise1(f, 1) * m); c.rotateY((a * 0.026 + rough) * noise1(f, 2) * m); c.rotateZ((a * 0.035 + rough * 0.6) * noise1(f, 3) * m); }
    if (Math.abs(c.fov - o.fov) > 0.01) { c.fov = o.fov; c.updateProjectionMatrix(); } c.updateMatrixWorld(); this.first = false;
  }
  snap() { this.first = true; this.lift = 0; }
}
void THREE; void smoothstep;
