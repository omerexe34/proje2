// Crash simulation: the rider becomes a 3D verlet ragdoll, the bike a loose rigid body tumbling along the trail.
import { G, WHEEL_R } from './physics.js';
import { clamp, damp, rng } from '../core/math.js';

// Particle order. Names match the joints of the rider rig.
export const JOINTS = ['hips', 'chest', 'head', 'shR', 'elR', 'haR', 'shL', 'elL', 'haL', 'hiR', 'knR', 'anR', 'hiL', 'knL', 'anL'];
const IDX = Object.fromEntries(JOINTS.map((n, i) => [n, i]));
// How far the body with helmet and armour reaches around each joint
const RAD = [0.13, 0.20, 0.27, 0.08, 0.06, 0.06, 0.08, 0.06, 0.06, 0.1, 0.08, 0.08, 0.1, 0.08, 0.08];
const STICKS = [['hips', 'chest'], ['chest', 'head'], ['chest', 'shR'], ['chest', 'shL'], ['shR', 'shL'], ['hips', 'hiR'], ['hips', 'hiL'], ['hiR', 'hiL'], ['hips', 'shR'], ['hips', 'shL'], ['chest', 'hiR'], ['chest', 'hiL'], ['shR', 'hiL'], ['shL', 'hiR'],
  ['shR', 'elR'], ['elR', 'haR'], ['shL', 'elL'], ['elL', 'haL'], ['hiR', 'knR'], ['knR', 'anR'], ['hiL', 'knL'], ['knL', 'anL'], ['shR', 'head'], ['shL', 'head']];
// Minimum distances keep joints from folding through themselves (fraction of the two-bone length)
const MINS = [['shR', 'haR', 0.35], ['shL', 'haL', 0.35], ['hiR', 'anR', 0.42], ['hiL', 'anL', 0.42], ['chest', 'knR', 0.45], ['chest', 'knL', 0.45], ['knR', 'knL', 0.2], ['head', 'hips', 0.75], ['anR', 'anL', 0.12], ['haR', 'haL', 0.12]];

export class Ragdoll {
  constructor(track, seed = 1) { this.track = track; this.p = JOINTS.map(() => ({ x: 0, y: 0, z: 0, ox: 0, oy: 0, oz: 0 })); this.rand = rng(seed); this.active = false; this.hits = []; }
  // points: {name: {x,y,z}} world joint positions, v: velocity, spin: angular velocity about z around the hips
  start(points, vx, vy, spin, kick = 0) {
    const h = points.hips, r = this.rand; this.dt0 = 1 / 120; this.rest = []; this.t = 0; this.still = 0; this.active = true; this.acc = 0; this.hits.length = 0;
    JOINTS.forEach((n, i) => {
      const q = this.p[i], s = points[n]; q.x = s.x; q.y = s.y; q.z = s.z;
      const wx = -spin * (s.y - h.y), wy = spin * (s.x - h.x), j = 0.8 + kick * 0.5;
      q.ox = q.x - (vx + wx + r.range(-j, j)) * this.dt0; q.oy = q.y - (vy + wy + r.range(-j, j) * 0.7) * this.dt0; q.oz = q.z - (r.range(-1, 1) * (0.7 + kick) + s.z * 1.2) * this.dt0;
    });
    const d = (a, b) => { const A = this.p[IDX[a]], B = this.p[IDX[b]]; return Math.hypot(A.x - B.x, A.y - B.y, A.z - B.z); };
    this.sticks = STICKS.map(([a, b]) => [IDX[a], IDX[b], d(a, b)]);
    const two = (a, m, b) => d(a, m) + d(m, b);
    this.mins = MINS.map(([a, b, f]) => { const L = a.startsWith('sh') ? two(a, a.replace('sh', 'el'), b) : a.startsWith('hi') && b.startsWith('an') ? two(a, a.replace('hi', 'kn'), b) : a === 'chest' ? d('chest', 'hips') + d(b.replace('kn', 'hi'), b) : a === 'head' ? d('head', 'chest') + d('chest', 'hips') : 1; return [IDX[a], IDX[b], L * f]; });
  }
  step(dt, heightAt) {
    if (!this.active) return; this.acc += Math.min(dt, 0.05); this.t += dt;
    while (this.acc >= this.dt0) { this.acc -= this.dt0; this._tick(this.dt0, heightAt); }
    const h = this.p[0], v = Math.hypot(h.x - h.ox, h.y - h.oy) / this.dt0; this.speed = v; this.still = v < 0.6 ? this.still + dt : 0;
  }
  _tick(h, heightAt) {
    const T = this.track, g = heightAt || ((x, z, y) => T.topBelow(x, y + 0.5));
    for (const q of this.p) { const vx = (q.x - q.ox) * 0.9985, vy = (q.y - q.oy) * 0.9985, vz = (q.z - q.oz) * 0.996; q.ox = q.x; q.oy = q.y; q.oz = q.z; q.x += vx; q.y += vy - G * h * h; q.z += vz; }
    for (let k = 0; k < 8; k++) {
      for (const [a, b, L] of this.sticks) { const A = this.p[a], B = this.p[b], dx = B.x - A.x, dy = B.y - A.y, dz = B.z - A.z, d = Math.hypot(dx, dy, dz) || 1e-6, f = (d - L) / d * 0.5; A.x += dx * f; A.y += dy * f; A.z += dz * f; B.x -= dx * f; B.y -= dy * f; B.z -= dz * f; }
      for (const [a, b, L] of this.mins) { const A = this.p[a], B = this.p[b], dx = B.x - A.x, dy = B.y - A.y, dz = B.z - A.z, d = Math.hypot(dx, dy, dz) || 1e-6; if (d >= L) continue; const f = (d - L) / d * 0.25; A.x += dx * f; A.y += dy * f; A.z += dz * f; B.x -= dx * f; B.y -= dy * f; B.z -= dz * f; }
      if (k & 1) this.p.forEach((q, i) => {
        const r = RAD[i], y = g(q.x, q.z, q.y); if (q.y - r >= y) return;
        const s = (g(q.x + 0.15, q.z, q.y) - g(q.x - 0.15, q.z, q.y)) / 0.3, l = Math.hypot(1, s), nx = -s / l, ny = 1 / l, pen = Math.min(0.5, (y + r - q.y) * ny);
        const vx = q.x - q.ox, vy = q.y - q.oy, vn = vx * nx + vy * ny; if (vn < -0.03 && k === 1) this.hits.push({ x: q.x, y: q.y - r, z: q.z, v: -vn / h, i });
        q.x += nx * pen; q.y += ny * pen;
        const tx = ny, ty = -nx, vt = (q.x - q.ox) * tx + (q.y - q.oy) * ty, mu = 0.10; q.ox += tx * vt * mu; q.oy += ty * vt * mu; q.oz += (q.z - q.oz) * 0.2;
      });
      if (k === 7) for (const q of this.p) if (Math.abs(q.z) > 2.6) q.oz = q.z = clamp(q.z, -2.6, 2.6);
    }
  }
  drainHits() { const h = this.hits.slice(); this.hits.length = 0; return h; }
}

// Bike without rider: chassis + wheels as one body with contact circles; lies down on its side over time (visual roll).
const PTS = [[-0.44, 0.01, WHEEL_R], [0.815, 0.01, WHEEL_R], [-0.2, 0.5, 0.07], [0.46, 0.72, 0.06], [0.05, -0.08, 0.1]];
const LIE = 1.26;                               // lying on handlebar, pedal and wheels
export class LooseBike {
  constructor(track) { this.track = track; this.active = false; }
  start(x, y, a, vx, vy, w, seed = 1) { const r = rng(seed); Object.assign(this, { x, y, a, vx, vy, w: w + r.range(-2, 2), roll: 0, vroll: 0, yaw: 0, vyaw: r.range(-2.5, 2.5), z: 0, vz: r.range(-1, 1), active: true, acc: 0, wheel: 0, side: r.sign(), rest: 0, hit: 0 }); this.vroll = this.side * r.range(1.5, 3); }
  step(dt) {
    if (!this.active) return; this.acc += Math.min(dt, 0.05); const h = 1 / 240; this.hit = 0;
    while (this.acc >= h) { this.acc -= h; this._tick(h); }
  }
  _tick(h) {
    const m = 17, I = 3.0, T = this.track, flat = Math.min(1, Math.abs(this.roll) / 1.2), squash = 1 - 0.82 * flat; let down = 0;
    this.vy -= G * h; this.x += this.vx * h; this.y += this.vy * h; this.a += this.w * h; const c = Math.cos(this.a), s = Math.sin(this.a);
    for (const [px, py, pr] of PTS) {
      const r = pr * squash + 0.04 * flat, rx = px * c - py * squash * s, ry = px * s + py * squash * c, wx = this.x + rx, wy = this.y + ry, g = T.topBelow(wx, wy + 0.6), pen = g + r - wy; if (pen <= 0) continue;
      const sl = (T.topBelow(wx + 0.2, wy + 0.6) - T.topBelow(wx - 0.2, wy + 0.6)) / 0.4, l = Math.hypot(1, sl), nx = -sl / l, ny = 1 / l, bx = rx - nx * r, by = ry - ny * r; down++;
      const vx = this.vx - this.w * by, vy = this.vy + this.w * bx, vn = vx * nx + vy * ny, cn = bx * ny - by * nx, K = 1 / m + cn * cn / I, e = vn < -1.5 ? 0.25 : 0;
      const jn = Math.max(0, (-(1 + e) * vn + Math.min(3, pen * ny * 0.15 / h)) / K); if (-vn > this.hit) this.hit = -vn;
      const tx = ny, ty = -nx, vt = vx * tx + vy * ty, ct = bx * ty - by * tx, wheel = pr === WHEEL_R && flat < 0.5, jt = clamp(-vt / (1 / m + ct * ct / I), -jn * (wheel ? 0.06 : 0.55), jn * (wheel ? 0.06 : 0.55));
      const ix = nx * jn + tx * jt, iy = ny * jn + ty * jt; this.vx += ix / m; this.vy += iy / m; this.w += (bx * iy - by * ix) / I;
      if (wheel) this.wheel += vt * h / WHEEL_R;
    }
    // falls over sideways once it touches down
    this.roll += this.vroll * h; this.vroll += (down ? (this.side * LIE - this.roll) * 40 - this.vroll * 9 : 0) * h; if (down && Math.abs(this.roll) > LIE) { this.roll = Math.sign(this.roll) * Math.max(LIE, Math.abs(this.roll) - 9 * h); if (this.roll * this.vroll > 0) this.vroll = 0; } this.yaw += this.vyaw * h; this.vyaw *= down ? 1 - 3 * h : 1; this.z = clamp(this.z + this.vz * h, -1.8, 1.8); if (down) { this.vz *= 1 - 3 * h; this.w *= 1 - 1.2 * h * (1 + flat); this.vx *= 1 - 0.5 * h * (1 + 2 * flat); }
  }
}
void damp;
