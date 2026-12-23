// Crash simulation: the rider becomes a 3D verlet ragdoll, the bike a loose rigid body tumbling along the trail.
import { G, WHEEL_R } from './physics.js';
import { clamp, damp, rng } from '../core/math.js';
import { EDGE } from './track.js';

// Particle order. Names match the joints of the rider rig.
export const JOINTS = ['hips', 'chest', 'head', 'shR', 'elR', 'haR', 'shL', 'elL', 'haL', 'hiR', 'knR', 'anR', 'hiL', 'knL', 'anL'];
const IDX = Object.fromEntries(JOINTS.map((n, i) => [n, i]));
// How far the body with helmet and armour reaches around each joint, and what it weighs (kg)
const RAD = [0.13, 0.20, 0.27, 0.08, 0.08, 0.06, 0.08, 0.08, 0.06, 0.1, 0.09, 0.08, 0.1, 0.09, 0.08], KG = [12, 15, 6, 4, 2.4, 1.6, 4, 2.4, 1.6, 7, 5, 2.6, 7, 5, 2.6];
const STICKS = [['hips', 'chest'], ['chest', 'head'], ['chest', 'shR'], ['chest', 'shL'], ['shR', 'shL'], ['hips', 'hiR'], ['hips', 'hiL'], ['hiR', 'hiL'], ['hips', 'shR'], ['hips', 'shL'], ['chest', 'hiR'], ['chest', 'hiL'], ['shR', 'hiL'], ['shL', 'hiR'],
  ['shR', 'elR'], ['elR', 'haR'], ['shL', 'elL'], ['elL', 'haL'], ['hiR', 'knR'], ['knR', 'anR'], ['hiL', 'knL'], ['knL', 'anL'], ['shR', 'head'], ['shL', 'head']];
// Minimum distances keep joints from folding through themselves (fraction of the two-bone length)
const MINS = [['shR', 'haR', 0.35], ['shL', 'haL', 0.35], ['hiR', 'anR', 0.42], ['hiL', 'anL', 0.42], ['chest', 'knR', 0.45], ['chest', 'knL', 0.45], ['knR', 'knL', 0.2], ['head', 'hips', 0.75], ['anR', 'anL', 0.14], ['haR', 'haL', 0.12], ['haR', 'hips', 0.22], ['haL', 'hips', 0.22]];
// What the rider does while he tumbles: hands to the helmet, elbows in, knees up. [a, b, tucked, lying] in fractions of the full reach
const PULL = [['haR', 'head', 0.36, 0.72], ['haL', 'head', 0.42, 0.86], ['elR', 'chest', 0.36, 0.42], ['elL', 'chest', 0.38, 0.44], ['knR', 'chest', 0.60, 0.93], ['knL', 'chest', 0.68, 0.86], ['hiR', 'anR', 0.62, 0.95], ['hiL', 'anL', 0.72, 0.80]];
// How he leaves the bike: share of the speed kept, push up (m/s), somersault (rad/s, − = forwards), roll about the way of travel, sideways push
const LEAVE = {
  nose: [0.86, 2.6, -7.0, 1.2, 0.8], head: [0.80, 1.2, -5.0, 2.0, 1.0], body: [0.85, 0.8, -3.0, 2.5, 1.2], backwards: [0.88, 1.0, 4.0, 1.5, 0.9], hard: [0.84, 1.3, -3.0, 2.2, 1.0], trick: [0.88, 1.2, -1.5, 3.2, 1.6],
  wall: [-0.12, 1.8, -4.0, 1.5, 0.8], default: [0.88, 1.2, -3.0, 2.2, 1.0],
};
const MU = 0.80;                                // jersey, armour and gloves on stone or earth
// At the moment of a fall parts of body and bike are often already in the ground, in the side of a step or beyond the place where they may lie.
// They come out of it slowly (m/s) and keep no speed from it: nothing is flung into the air, nothing jumps
const LIFT = 2.5, ASIDE = 1.6;
// Where they may lie sideways: on the street, or on the roof beside it
const space = (z, half, roof) => (z > EDGE ? [z - roof, z + roof] : [-half, half]);
// (Everything that runs in every step of a fall works in lists that are there already: a fall must not leave rubbish behind that the phone has to sweep up in the middle of it)
const SIDES = [[1, 9, 3], [-1, 12, 6]], root = Math.sqrt;
const inside = (z, s, by) => (z > s[1] ? Math.max(s[1], z - by) : z < s[0] ? Math.min(s[0], z + by) : z);

export class Ragdoll {
  constructor(track, seed = 1) { this.track = track; this.p = JOINTS.map((n, i) => ({ x: 0, y: 0, z: 0, ox: 0, oy: 0, oz: 0, w: 5 / KG[i] })); this.rand = rng(seed); this.active = false; this.hits = []; this.rad = RAD.slice(); this.hat = { x: 0, y: 0.1, z: 0 }; }
  // How thick the dressed rider is around his joints (hero.girth): he lies on his jersey, his pads and his soles and not in the ground
  dress(t) { if (!t) return; const R = this.rad, set = (i, v, lo, hi) => { if (v > 0) R[i] = clamp(v, lo, hi); }; set(0, t.hips, 0.13, 0.24); set(1, t.chest, 0.17, 0.25); set(9, t.hi, 0.08, 0.15); set(10, t.kn, 0.08, 0.12); set(11, t.an, 0.08, 0.11); R[12] = R[9]; R[13] = R[10]; R[14] = R[11]; }
  // points: {name: {x,y,z}} world joint positions, v: velocity, spin: angular velocity about z around the hips, why: reason of the fall
  start(points, vx, vy, spin, kick = 0, why = 'default') {
    const c = points.chest, h = points.hips, r = this.rand, M = LEAVE[why] || LEAVE.default, cx = (c.x + h.x) / 2, cy = (c.y + h.y) / 2, cz = (c.z + h.z) / 2, side = this.side = r.sign(); this.room = space(cz, 2.6, 1.2); this.dt0 = 1 / 120; this.t = 0; this.still = 0; this.active = true; this.acc = 0; this.hits.length = 0;
    const sx = vx * M[0], sy = vy + M[1] * r.range(0.85, 1.15), sz = side * M[4] * r.range(0.6, 1.2), wz = clamp(spin * 0.6 + M[2] * r.range(0.8, 1.2), -9, 9), wx = side * M[3] * r.range(0.7, 1.3); void kick;
    JOINTS.forEach((n, i) => {
      const q = this.p[i], s = points[n]; q.x = s.x; q.y = s.y; q.z = s.z; const dx = s.x - cx, dy = s.y - cy, dz = s.z - cz, j = 0.35;
      q.ox = q.x - (sx - wz * dy + r.range(-j, j)) * this.dt0; q.oy = q.y - (sy + wz * dx - wx * dz + r.range(-j, j)) * this.dt0; q.oz = q.z - (sz + wx * dy + r.range(-j, j)) * this.dt0;
    });
    const d = (a, b) => { const A = this.p[IDX[a]], B = this.p[IDX[b]]; return Math.hypot(A.x - B.x, A.y - B.y, A.z - B.z); };
    this.sticks = STICKS.map(([a, b]) => [IDX[a], IDX[b], d(a, b)]);
    const two = (a, m, b) => d(a, m) + d(m, b), reach = (a, b) => (a.startsWith('sh') ? two(a, a.replace('sh', 'el'), b) : a.startsWith('hi') && b.startsWith('an') ? two(a, a.replace('hi', 'kn'), b) : a === 'chest' ? d('chest', 'hips') + d(b.replace('kn', 'hi'), b) : a === 'head' ? d('head', 'chest') + d('chest', 'hips') : 1);
    this.mins = MINS.map(([a, b, f]) => [IDX[a], IDX[b], reach(a, b) * f]);
    this.pull = PULL.map(([a, b, f, g]) => { const L = a.startsWith('ha') ? d(a.replace('ha', 'sh'), a.replace('ha', 'el')) + d(a.replace('ha', 'el'), a) + 0.25 : a.startsWith('el') ? 1 : reach(b, a) !== 1 ? reach(b, a) : reach(a, b), v = r.range(0.92, 1.08); return [IDX[a], IDX[b], L * f * v, L * g * v]; });
    this.len = Object.fromEntries(['R', 'L'].flatMap((s) => [['th' + s, d('hi' + s, 'kn' + s)], ['sh' + s, d('kn' + s, 'an' + s)], ['ua' + s, d('sh' + s, 'el' + s)], ['fa' + s, d('el' + s, 'ha' + s)]])); this.neck = d('chest', 'head');
    this.limb = ['R', 'L'].map((s) => ['th', 'sh', 'ua', 'fa'].map((k) => this.len[k + s])); this._g = (x, z, y) => this.track.topBelow(x, y + 0.5);
  }
  step(dt, heightAt) {
    if (!this.active) return; this.acc += Math.min(dt, 0.05); this.t += dt;
    while (this.acc >= this.dt0) { this.acc -= this.dt0; this._tick(this.dt0, heightAt); }
    const h = this.p[0], v = Math.hypot(h.x - h.ox, h.y - h.oy) / this.dt0; this.speed = v; this.still = v < 0.6 ? this.still + dt : 0;
  }
  // Moves b by k metres along (x, y, z) and a the other way, the light one more
  _part(a, b, x, y, z, k) { const A = this.p[a], B = this.p[b], w = A.w + B.w, i = k * B.w / w, j = k * A.w / w; B.x += x * i; B.y += y * i; B.z += z * i; A.x -= x * j; A.y -= y * j; A.z -= z * j; }
  // Knees and elbows bend one way only, thighs and arms stay within what a body can do
  _limits() {
    const p = this.p, F = this._f || (this._f = { u: [0, 0, 0], r: [0, 0, 0], f: [0, 0, 0], m: [0, 0, 0], d: [0, 0, 0] }), u = F.u, r = F.r, f = F.f, h = p[0], c = p[1], R = p[3], L = p[6], HR = p[9], HL = p[12];
    u[0] = c.x - h.x; u[1] = c.y - h.y; u[2] = c.z - h.z; let l = root(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) || 1; for (let i = 0; i < 3; i++) u[i] /= l;
    r[0] = R.x - L.x + (HR.x - HL.x) * 0.6; r[1] = R.y - L.y + (HR.y - HL.y) * 0.6; r[2] = R.z - L.z + (HR.z - HL.z) * 0.6; l = r[0] * u[0] + r[1] * u[1] + r[2] * u[2]; for (let i = 0; i < 3; i++) r[i] -= u[i] * l; l = root(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) || 1; for (let i = 0; i < 3; i++) r[i] /= l;
    f[0] = u[1] * r[2] - u[2] * r[1]; f[1] = u[2] * r[0] - u[0] * r[2]; f[2] = u[0] * r[1] - u[1] * r[0];
    this._min(1, 2, u, this.neck * 0.80); this._max(1, 2, f, this.neck * 0.5); this._min(1, 2, f, -this.neck * 0.25);
    for (let q = 0; q < 2; q++) {
      const S = SIDES[q], n = this.limb[q], th = n[0], shin = n[1], ua = n[2], fa = n[3], hi = S[1], sh = S[2], kn = hi + 1, an = hi + 2, el = sh + 1, ha = sh + 2, side = S[0] > 0 ? r : F.m; if (S[0] < 0) for (let i = 0; i < 3; i++) side[i] = -r[i];
      this._min(hi, kn, f, -0.20 * th); this._min(hi, kn, side, -0.12 * th); this._max(hi, kn, side, 0.55 * th); this._max(hi, kn, u, 0.55 * th);
      this._hinge(hi, kn, an, 1, shin); this._max(kn, an, side, 0.30 * shin); this._min(kn, an, side, -0.30 * shin);
      this._min(sh, el, f, -0.55 * ua); this._min(sh, el, side, -0.25 * ua); this._hinge(sh, el, ha, -1, fa);
    }
  }
  // Forearms and fists stay outside of the helmet (where it is shown: hat, as seen from the simulated head) and of the trunk; an arm that is caught between body and ground lifts the body
  _arms() {
    const p = this.p, H = p[2], o = this.hat, h = p[0], c = p[1], ux = c.x - h.x, uy = c.y - h.y, uz = c.z - h.z, uu = ux * ux + uy * uy + uz * uz || 1e-6, R = this.rad[1] * 0.80 + 0.045;
    for (let a = 4; a < 8; a += 3) { const E = p[a], W = p[a + 1]; for (let n = 0; n < 5; n++) {
      const t = n * 0.33, x = E.x + (W.x - E.x) * t, y = E.y + (W.y - E.y) * t, z = E.z + (W.z - E.z) * t; this._off(E, W, t, H, H, 0, x - H.x - o.x, y - H.y - o.y, z - H.z - o.z, n > 2 ? 0.22 : 0.21);
      const s = clamp(((x - h.x) * ux + (y - h.y) * uy + (z - h.z) * uz) / uu, 0, 1.05); this._off(E, W, t, h, c, s, x - h.x - ux * s, y - h.y - uy * s, z - h.z - uz * s, R);
    } }
  }
  // Pushes the point at t between E and W out to the distance r of the point at s between A and B, the light ones more
  _off(E, W, t, A, B, s, x, y, z, r) {
    const d = root(x * x + y * y + z * z); if (d >= r || d < 1e-4) return; const e = Math.min(r - d, 0.02) / d / (E.w * (1 - t) * (1 - t) + W.w * t * t + A.w * (1 - s) * (1 - s) + B.w * s * s), i = e * E.w * (1 - t), j = e * W.w * t, k = e * A.w * (1 - s), l = e * B.w * s;
    E.x += x * i; E.y += y * i; E.z += z * i; W.x += x * j; W.y += y * j; W.z += z * j; A.x -= x * k; A.y -= y * k; A.z -= z * k; if (l) { B.x -= x * l; B.y -= y * l; B.z -= z * l; }
  }
  // How far b lies from a along v; at least m, at most m of it. A limb that has got to the wrong side is turned back within a few pictures and not in one (most: metres per round)
  _along(a, b, v) { const A = this.p[a], B = this.p[b]; return (B.x - A.x) * v[0] + (B.y - A.y) * v[1] + (B.z - A.z) * v[2]; }
  _min(a, b, v, m, most = 0.010) { const e = m - this._along(a, b, v); if (e > 0) this._part(a, b, v[0], v[1], v[2], Math.min(e * 0.5, most)); }
  _max(a, b, v, m, most = 0.010) { const e = this._along(a, b, v) - m; if (e > 0) this._part(a, b, v[0], v[1], v[2], -Math.min(e * 0.5, most)); }
  _hinge(a, b, e, sg, len) {
    const A = this.p[a], B = this.p[b], r = this._f.r, d = this._f.d, tx = B.x - A.x, ty = B.y - A.y, tz = B.z - A.z; d[0] = (ty * r[2] - tz * r[1]) * sg; d[1] = (tz * r[0] - tx * r[2]) * sg; d[2] = (tx * r[1] - ty * r[0]) * sg;
    const q = root(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]); if (q < 0.4 * root(tx * tx + ty * ty + tz * tz)) return; for (let i = 0; i < 3; i++) d[i] /= q; this._min(b, e, d, 0.06 * len, 0.004);
  }
  _tick(h, heightAt) {
    const g = heightAt || this._g, P = this.p, S = this.sticks, M = this.mins, L = this.pull;
    // flesh and muscles: neighbouring joints share their speed, limbs do not rattle
    for (let i = 0; i < S.length; i++) { const A = P[S[i][0]], B = P[S[i][1]], w = 0.05 / (A.w + B.w), dx = (B.x - B.ox - A.x + A.ox) * w, dy = (B.y - B.oy - A.y + A.oy) * w, dz = (B.z - B.oz - A.z + A.oz) * w; A.ox -= dx * A.w; A.oy -= dy * A.w; A.oz -= dz * A.w; B.ox += dx * B.w; B.oy += dy * B.w; B.oz += dz * B.w; }
    for (let i = 0; i < P.length; i++) { const q = P[i], vx = (q.x - q.ox) * 0.9995, vy = (q.y - q.oy) * 0.9995, vz = (q.z - q.oz) * 0.998; q.ox = q.x; q.oy = q.y; q.oz = q.z; q.x += vx; q.y += vy - G * h * h; q.z += vz; }
    let mu = MU; { const v = this.speed ?? 9, act = clamp((v - 1.2) / 3.5, 0, 1); mu = this.t < 0.6 ? MU : 0.30 + (MU - 0.30) * clamp((v - 0.5) / 2, 0, 1);      /* limp at the end: the body slides out flat */ const k = this.t < 0.10 ? 0 : 0.012 + 0.05 * act; for (let i = 0; i < L.length; i++) { const s = L[i], A = P[s[0]], B = P[s[1]], dx = B.x - A.x, dy = B.y - A.y, dz = B.z - A.z, d = root(dx * dx + dy * dy + dz * dz) || 1e-6, e = (d - (s[3] + (s[2] - s[3]) * act)) * k; this._part(s[0], s[1], dx / d, dy / d, dz / d, -e); } }
    for (let k = 0; k < 8; k++) {
      for (let i = 0; i < S.length; i++) { const s = S[i], A = P[s[0]], B = P[s[1]], dx = B.x - A.x, dy = B.y - A.y, dz = B.z - A.z, d = root(dx * dx + dy * dy + dz * dz) || 1e-6; this._part(s[0], s[1], dx / d, dy / d, dz / d, s[2] - d); }
      for (let i = 0; i < M.length; i++) { const s = M[i], A = P[s[0]], B = P[s[1]], dx = B.x - A.x, dy = B.y - A.y, dz = B.z - A.z, d = root(dx * dx + dy * dy + dz * dz) || 1e-6; if (d < s[2]) this._part(s[0], s[1], dx / d, dy / d, dz / d, (s[2] - d) * 0.5); }
      if (k < 6) this._limits(); if (k > 1) this._arms();
      if (k & 1) for (let i = 0; i < P.length; i++) {
        const q = P[i], r = this.rad[i], y = g(q.x, q.z, q.y); if (q.y - r >= y) continue;
        const s = (g(q.x + 0.15, q.z, q.y) - g(q.x - 0.15, q.z, q.y)) / 0.3, l = root(1 + s * s), nx = -s / l, ny = 1 / l, pen = Math.min(0.5, (y + r - q.y) * ny);
        const vx = q.x - q.ox, vy = q.y - q.oy, vn = vx * nx + vy * ny; if (vn < -0.03 && k === 1) this.hits.push({ x: q.x, y: q.y - r, z: q.z, v: -vn / h, i });
        // the ground takes the speed into it, whatever is deeper comes out slowly
        const stop = Math.max(0, -vn), push = Math.min(pen, stop + LIFT * h / 4), out = Math.max(0, push - stop); q.x += nx * push; q.y += ny * push; q.ox += nx * out; q.oy += ny * out;
        // sliding friction: never more than the push of the ground allows
        const tx = ny, ty = -nx, vt = (q.x - q.ox) * tx + (q.y - q.oy) * ty, vz = q.z - q.oz, v = root(vt * vt + vz * vz); if (v < 1e-9) continue; const f = Math.min(1, mu * push / v); q.x -= tx * vt * f; q.y -= ty * vt * f; q.z -= vz * f;
      }
      if (k === 7) for (let i = 0; i < P.length; i++) { const q = P[i], z = inside(q.z, this.room, ASIDE * h); if (z !== q.z) q.oz = q.z = z; }
    }
  }
  drainHits() { const h = this.hits.slice(); this.hits.length = 0; return h; }
}

// Bike without rider: chassis + wheels as one body with contact circles; lies down on its side over time (visual roll).
const PTS = [[-0.44, 0.01, WHEEL_R], [0.815, 0.01, WHEEL_R], [-0.2, 0.5, 0.07], [0.46, 0.72, 0.06], [0.05, -0.08, 0.1]];
const LIE = 1.26;                               // lying on handlebar, pedal and wheels
export class LooseBike {
  constructor(track) { this.track = track; this.active = false; }
  start(x, y, a, vx, vy, w, seed = 1) { const r = rng(seed); Object.assign(this, { x, y, a, vx, vy, w: w + r.range(-2, 2), roll: 0, vroll: 0, yaw: 0, vyaw: r.range(-2.5, 2.5), z: 0, vz: r.range(-1, 1), active: true, room: null, acc: 0, wheel: 0, side: r.sign(), rest: 0, hit: 0 }); this.vroll = this.side * r.range(1.5, 3); }
  step(dt) {
    if (!this.active) return; this.acc += Math.min(dt, 0.05); const h = 1 / 240; this.hit = 0;
    while (this.acc >= h) { this.acc -= h; this._tick(h); }
  }
  _tick(h) {
    const m = 17, I = 3.0, T = this.track, flat = Math.min(1, Math.abs(this.roll) / 1.2), squash = 1 - 0.82 * flat; let down = 0;
    this.vy -= G * h; this.x += this.vx * h; this.y += this.vy * h; this.a += this.w * h; const c = Math.cos(this.a), s = Math.sin(this.a);
    for (let i = 0; i < PTS.length; i++) {
      const px = PTS[i][0], py = PTS[i][1], pr = PTS[i][2], r = pr * squash + 0.04 * flat, rx = px * c - py * squash * s, ry = px * s + py * squash * c, wx = this.x + rx, wy = this.y + ry, g = T.topBelow(wx, wy + 0.6), pen = g + r - wy; if (pen <= 0) continue;
      const sl = (T.topBelow(wx + 0.2, wy + 0.6) - T.topBelow(wx - 0.2, wy + 0.6)) / 0.4, l = root(1 + sl * sl), nx = -sl / l, ny = 1 / l, bx = rx - nx * r, by = ry - ny * r; down++;
      const vx = this.vx - this.w * by, vy = this.vy + this.w * bx, vn = vx * nx + vy * ny, cn = bx * ny - by * nx, K = 1 / m + cn * cn / I, e = vn < -1.5 ? 0.25 : 0;
      const jn = Math.max(0, (-(1 + e) * vn + Math.min(3, pen * ny * 0.15 / h)) / K); if (-vn > this.hit) this.hit = -vn;
      const tx = ny, ty = -nx, vt = vx * tx + vy * ty, ct = bx * ty - by * tx, wheel = pr === WHEEL_R && flat < 0.5, jt = clamp(-vt / (1 / m + ct * ct / I), -jn * (wheel ? 0.06 : 0.55), jn * (wheel ? 0.06 : 0.55));
      const ix = nx * jn + tx * jt, iy = ny * jn + ty * jt; this.vx += ix / m; this.vy += iy / m; this.w += (bx * iy - by * ix) / I;
      if (wheel) this.wheel += vt * h / WHEEL_R;
    }
    // falls over sideways once it touches down
    this.roll += this.vroll * h; this.vroll += (down ? (this.side * LIE - this.roll) * 40 - this.vroll * 9 : 0) * h; if (down && Math.abs(this.roll) > LIE) { this.roll = Math.sign(this.roll) * Math.max(LIE, Math.abs(this.roll) - 9 * h); if (this.roll * this.vroll > 0) this.vroll = 0; } this.yaw += this.vyaw * h; this.vyaw *= down ? 1 - 3 * h : 1; { const s = this.room || (this.room = space(this.z, 1.8, 0.9)), z = this.z + this.vz * h, k = inside(z, s, ASIDE * h + Math.abs(this.vz) * h); if (k !== z) this.vz = 0; this.z = k; } if (down) { this.vz *= 1 - 3 * h; this.w *= 1 - 1.2 * h * (1 + flat); this.vx *= 1 - 0.5 * h * (1 + 2 * flat); }
  }
}
void damp;
