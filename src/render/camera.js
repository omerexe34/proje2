// Side-chase camera: a little behind the pure side view, looks ahead with speed, pulls back for big airs and never dips into the hill.
import * as THREE from 'three';
import { clamp, damp, lerp, DEG, noise1, smoothstep } from '../core/math.js';

// How far behind the rider (settings)
const DIST = { near: { dist: 4.9, pitch: 13, fov: 52, up: 1.05, ahead: 2.2 }, mid: { dist: 6.4, pitch: 17, fov: 50, up: 0.95, ahead: 2.6 }, far: { dist: 7.4, pitch: 25, fov: 50, up: 0.7, ahead: 3.4 } };
export class CameraRig {
  constructor(cam) { this.cam = cam; this.style = {}; this.shake = 0; this.t = 0; this.mode = 'ride'; this.o = { x: 0, y: 0, vx: 0, vy: 0, dist: 11, yaw: 20, pitch: 0, fov: 40, roll: 0 }; this.first = true; this.kick = 0; }
  addShake(v) { this.shake = Math.min(1.4, this.shake + v); }
  // A hard landing presses the camera down a hand's breadth and lets it rise again, softly at both ends. v: speed into the ground, m/s
  press(v) { this.push = Math.min(1, (this.push || 0) + clamp((v - 3.5) / 7, 0, 1)); }
  _dip(dt) { const t = Math.min(dt, 0.034), p = this.push = (this.push || 0) * Math.exp(-13 * t); this.dv = (this.dv || 0) + (22 * p - 68 * (this.dip || 0) - 12.5 * (this.dv || 0)) * t; return (this.dip = (this.dip || 0) + this.dv * t) * (this.reduce ? 0.25 : 1); }
  // s: { x, y, vx, vy, speed, air (s), height (m above ground), ground (y under rider), flip, slowmo, crash, finish, track }
  update(dt, s, world) {
    const Y = this.style, o = this.o, c = this.cam, asp = c.aspect, portrait = asp < 1, sp = clamp(s.speed / 22, 0, 1.3), h = clamp(s.height / 9, 0, 1), k = this.first ? 1e3 : 1; this.t += dt;
    if (Y.chase !== false && (this.view === 'behind')) { this._behind(dt, s, k, sp, h, asp); return; }
    // on narrow screens the view needs more distance to show what is coming
    const wide = clamp(1.78 / asp, 0.82, 2.1), fit = lerp(1, wide, 0.55), want = s.caught ? 6.8 * fit : s.crash ? 9 : ((Y.dist ?? 9.2) + 3.1 * sp + 4.6 * h) * fit;
    o.dist = damp(o.dist, want, (want > o.dist ? 1.7 : 1.1) * k, dt); o.yaw = damp(o.yaw, (s.finish ? 34 : s.crash ? 12 : 15 + 11 * sp - 5 * h), 1.6 * k, dt);
    o.fov = damp(o.fov, (portrait ? 50 : 39) + 6 * sp + (s.slowmo ? -5 : 0), 2.2 * k, dt);
    // look at a point ahead of the rider and between rider and landing
    const up = s.caught ? 0.25 : Y.up ?? 0.75, ahead = s.caught ? s.caught.x : this._end(dt, s, k, portrait ? 0.9 : s.menu ? -3.7 : 2.0, portrait ? 0.9 : -4) + (portrait ? 1.9 : 3.3) * sp, slope = clamp(s.vy / Math.max(4, s.vx), -0.9, 0.5), tx = s.x + ahead, ty = s.y + up + ahead * slope * 0.55 - Math.max(0, s.height - 1.5) * 0.30;
    if (this.first) { o.x = tx; o.y = ty; } o.x = damp(o.x, tx, 9 * k, dt); o.y = damp(o.y, ty, (s.air > 0.15 ? 5.2 : 7.5) * k, dt); if (Math.abs(tx - o.x) > 6) o.x = tx - 6 * Math.sign(tx - o.x);
    const yaw = o.yaw * DEG, pitch = ((Y.pitch ?? 9.5) + (portrait ? 1.5 : 0)) * DEG - slope * 0.10, cp = Math.cos(pitch), d = o.dist, px = o.x - Math.sin(yaw) * d * cp, pz = Math.cos(yaw) * d * cp; let py = o.y + Math.sin(pitch) * d;
    if (world) { const g = Math.max(world.H(px, pz), world.H(px + 1.5, pz - 1.5), world.H(px + 3, pz - 3.5) - 0.2) + 1.15; this.lift = damp(this.lift || 0, Math.max(0, g - py), 6 * k, dt); py = Math.max(py + this.lift, g - 0.3); }
    c.position.set(px, py, pz); c.up.set(0, 1, 0); c.lookAt(o.x, o.y + (this.lift || 0) * 0.35, 0);
    this._finish(dt, s);
  }
  // Exactly behind the rider and above, for upright phones: the rider in the middle of the lower half, the street ahead above
  _behind(dt, s, k, sp, h, asp) {
    if (s.caught) return this._caught(dt, s); if (this._own !== this.style.behind || this._far !== this.far) { this._own = this.style.behind; this._far = this.far; this._Y = { ...(DIST[this.far] || DIST.mid), ...this._own }; } const Y = this._Y, o = this.o, c = this.cam, slope = clamp(s.vy / Math.max(4, s.vx), -0.9, 0.5), z = s.z || 0; const ch = this.ch = damp(this.ch || 0, s.chase && !s.crash ? 1 : 0, 1.6 * k, dt), want = s.crash ? 5.6 : s.finish ? 6.2 : (Y.dist ?? 6.6) + 1.6 * sp + 2.6 * h + (2.6 + Math.max(0, 9 - Y.dist) * 0.8) * ch;  // somebody runs behind the bike: further away, so that he is in the picture
    o.dist = damp(o.dist, want, (want > o.dist ? 1.7 : 1.1) * k, dt); o.yaw = damp(o.yaw, s.finish ? 38 : (s.menu ? 52 : Y.yaw ?? 90), 1.5 * k, dt); o.pitch = damp(o.pitch, (Y.pitch ?? 17) + 2.5 * h + 2 * ch - (s.crash ? 4 : 0), 1.5 * k, dt); o.fov = damp(o.fov, (Y.fov ?? 50) + 7 * sp + (s.slowmo ? -5 : 0) - (asp > 0.62 ? 4 : 0), 2.2 * k, dt);
    o.sl = damp(o.sl ?? slope, slope, 2.2 * k, dt); const ahead = this._end(dt, s, k, s.crash ? 0.3 : s.menu ? 0.6 : Y.ahead ?? 2.2, asp > 1 ? -2.8 : -0.5) + 1.3 * sp, tx = s.x + ahead, ty = s.y + (s.menu ? -0.75 : (Y.up ?? 0.95) * (1 - o.end)) + ahead * o.sl * 0.8 - Math.max(0, s.height - 1.2) * 0.34;
    if (this.first) { o.x = tx; o.y = ty; o.z = z; } o.x = damp(o.x, tx, 11 * k, dt); if (Math.abs(tx - o.x) > 5) o.x = tx - 5 * Math.sign(tx - o.x); o.y = damp(o.y, ty, (s.air > 0.15 ? 5.5 : 8.5) * k, dt); o.z = damp(o.z ?? 0, z + (s.vz || 0) * 0.05, 10 * k, dt);
    const yaw = o.yaw * DEG, pitch = o.pitch * DEG - o.sl * 0.35, cp = Math.cos(pitch), d = o.dist, px = o.x - Math.sin(yaw) * d * cp, pz = o.z + Math.cos(yaw) * d * cp; let py = o.y + Math.sin(pitch) * d; if (s.roof) py = Math.min(py, s.roof(px, pz)); const g = s.floor ? s.floor(px) + 1.6 : -1e9; this.low = this.first || !(this.low > g) ? g : damp(this.low, g, 4.5 * k, dt); py = Math.max(py, this.low); const dip = this._dip(dt); c.position.set(px, py - dip, pz); c.up.set(0, 1, 0); c.lookAt(o.x, o.y - dip * 0.8, o.z); this._finish(dt, s);
  }
  // Behind the finish the camera moves over, so that the rider stands where the last screen has no writing: right in a wide picture, in the middle of a tall one
  _end(dt, s, k, ride, end) { const o = this.o; o.end = s.finish ? damp(o.end || 0, 1, 1.8 * k, dt) : 0; return lerp(ride, end, o.end); }
  // Caught: over the rider's shoulder, so that he who scolds and he who hangs his head are both in the picture. s.caught (modes.js `_stand`): how far away, what it looks at (from the rider), pitch, how far to the side of him
  _caught(dt, s) {
    const o = this.o, c = this.cam, F = s.caught, z = s.z || 0, r = 3.0, d = o.dist = damp(o.dist, F.d + (c.aspect < 0.62 ? 0.6 : 0), r, dt); o.pitch = damp(o.pitch, F.pitch, r, dt); const cp = Math.cos(o.pitch * DEG); o.yaw = damp(o.yaw, Math.acos(clamp(F.side / (d * cp), -0.9, 0.9)) / DEG, r, dt); o.fov = damp(o.fov, 50, r, dt); o.sl = damp(o.sl ?? 0, 0, r, dt);
    o.x = damp(o.x, s.x + F.x, r + 2, dt); o.y = damp(o.y, s.y + F.y, r + 2, dt); o.z = damp(o.z ?? 0, z + F.z, r + 2, dt); const yaw = o.yaw * DEG, px = o.x - Math.sin(yaw) * d * cp, pz = o.z + Math.cos(yaw) * d * cp, g = s.floor ? s.floor(px) + 1.15 : -1e9; let py = o.y + Math.sin(o.pitch * DEG) * d; if (s.roof) py = Math.min(py, s.roof(px, pz)); this.low = damp(this.low ?? g, g, 4.5, dt); py = Math.max(py, this.low);
    c.position.set(px, py, pz); c.up.set(0, 1, 0); c.lookAt(o.x, o.y, o.z); this._finish(dt, s);
  }
  _finish(dt, s) {
    const c = this.cam, o = this.o; this.shake = Math.max(0, this.shake - dt * 2.6 * (0.3 + this.shake)); const a = this.shake * this.shake, rough = s.grounded ? 0.0016 * s.speed / 14 * (s.rough || 1) : 0; if (a + rough > 1e-5) { const f = this.t * 23, m = this.reduce ? 0.25 : 1; c.rotateX((a * 0.030 + rough) * noise1(f, 1) * m); c.rotateY((a * 0.026 + rough) * noise1(f, 2) * m); c.rotateZ((a * 0.035 + rough * 0.6) * noise1(f, 3) * m); }
    if (Math.abs(c.fov - o.fov) > 0.01) { c.fov = o.fov; c.updateProjectionMatrix(); } c.updateMatrixWorld(); this.first = false;
  }
  snap() { this.first = true; this.lift = this.push = this.dv = this.dip = 0; }
}
void THREE; void smoothstep;
