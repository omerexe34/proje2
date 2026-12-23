// 2D physics of bike + rider: four bodies (chassis, rider mass, two wheels) held together by three slider joints
// (rear suspension, fork, the rider's legs and arms) and solved with small sub-steps and sequential impulses.
// Angles are counter-clockwise: positive chassis angle = nose up. The bike rides towards +X.
import { clamp, clamp01, approach, wrapPi, DEG, TAU, lerp } from '../core/math.js';
import { SURF } from './track.js';

export const G = 10.4;                         // a touch above earth: snappier, still floaty enough for big tricks
export const WHEEL_R = 0.36;
const SUB = 1 / 480;                           // longest sub-step
// Hard points relative to the chassis' centre of mass, which sits at COM (from the bottom bracket)
const COM = { x: 0.06, y: 0.16 };
const M_CH = 27, I_CH = 3.6, M_RD = 60, M_WH = 2.3, I_WH = 0.24;
export const M_TOTAL = M_CH + M_RD + 2 * M_WH;
const TRAVEL = 0.2;
const RIDER_REST = 0.62, RIDER_MIN = 0.36, RIDER_MAX = 0.86;    // rider mass above the bottom bracket along the chassis' up axis

const REAR = { x: -0.440, y: 0.010, ux: -0.05, uy: 0.99875 }, FRONT = { x: 0.815, y: 0.010, ux: -0.4462, uy: 0.8949 };

class Slider {                                 // point body P slides along an axis fixed to the chassis
  constructor(P, ax, ay, ux, uy, lo, hi) { Object.assign(this, { P, ax, ay, ux, uy, lo, hi, s: 0, v: 0, rest: 0, k: 0, c: 0, js: 0, jn: 0, jl: 0, jh: 0 }); }
}
const body = (m, i) => ({ x: 0, y: 0, vx: 0, vy: 0, im: 1 / m, a: 0, w: 0, ii: i ? 1 / i : 0 });

export class BikeSim {
  constructor(track, opts = {}) {
    this.track = track; this.gravity = opts.gravity ?? G;
    this.ch = body(M_CH, I_CH); this.rd = body(M_RD, 0); this.rw = body(M_WH, I_WH); this.fw = body(M_WH, I_WH);
    this.jr = new Slider(this.rw, REAR.x - COM.x, REAR.y - COM.y, REAR.ux, REAR.uy, 0, TRAVEL);
    this.jf = new Slider(this.fw, FRONT.x - COM.x, FRONT.y - COM.y, FRONT.ux, FRONT.uy, 0, TRAVEL);
    this.jb = new Slider(this.rd, -COM.x, -COM.y, 0, 1, RIDER_MIN, RIDER_MAX);
    this.joints = [this.jr, this.jf, this.jb]; this.susp = [this.jr, this.jf];
    this.wheels = [this.rw, this.fw]; this.all = [this.ch, this.rd, this.rw, this.fw];      // lists made once: nothing is thrown away while riding
    this.con = [[], []]; this.warm = new Float64Array(8); this.pool = Array.from({ length: 8 }, () => ({}));
    this.input = { pedal: 0, brake: 0, lean: 0, jump: false, flip: 0, pump: false };
    // rider / bike character: 1 = standard
    this.stats = { power: 1, topSpeed: 1, spin: 1, pop: 1, grip: 1, tough: 1, ...(opts.stats || {}) };
    this.assist = opts.assist ?? 1;            // 1 = the bike flips, jumps and levels by itself (Yardımlı), 0.6 = the player does all of it, landings forgive (Bende), 0 = no help (Usta)
    this.soft = this.assist >= 0.5; this.aimZ = null;      // aimZ: where the rider is going sideways during a transfer
    this.hard = opts.hard || 0;                // 0 … 5: later trails of the endless ride forgive less at the landing, the controls stay the same
    this.events = [];
    this.reset(opts.x ?? track.startX ?? 2, opts.speed ?? 0);
  }

  reset(x, speed = 0) {
    const t = this.track, h = 0.627, a = Math.atan2(t.top(x + h) - t.top(x - h), 2 * h);
    const c = Math.cos(a), s = Math.sin(a), px = x, py = t.top(x) + 0.31;
    const place = (b, lx, ly) => { b.x = px + lx * c - ly * s; b.y = py + lx * s + ly * c; b.vx = speed * c; b.vy = speed * s; b.w = 0; b.a = 0; };
    place(this.ch, COM.x, COM.y); this.ch.a = a;
    place(this.rw, REAR.x, REAR.y + 0.05); place(this.fw, FRONT.x - 0.02, FRONT.y + 0.05); place(this.rd, 0, RIDER_REST - 0.03);
    this.rw.w = this.fw.w = -speed / WHEEL_R;
    for (const j of this.joints) { j.js = j.jn = j.jl = j.jh = 0; }
    Object.assign(this, {
      time: 0, crank: 0, cad: 0, airTime: 0, groundTime: 1, grounded: true, wheelsDown: 2, contact: [true, true], lastTouch: [0, 0], charge: 0, jumpHeld: false, legs: RIDER_REST, shift: 0,
      crashed: false, spinAir: 0, airStart: null, manual: 0, noseManual: 0, surface: SURF[t.surfaceAt(x)].id, skid: 0, slip: [0, 0], load: [0, 0], impact: 0, landPred: null, hopCool: 0, boost: 0, tuck: 0,
      maxAir: 0, coyote: 0, catch: 0, flip: null, autoPop: false, jumpHeldAir: false, trickBusy: 0, dead: false, wasDeck: false, accX: 0, accY: 0, stall: 0, hopped: false, press: false, float: false,
    });
    this.events.length = 0;
  }

  // Moves everything by (dx, dy): the endless ride goes on at another place
  move(dx, dy) { for (const b of this.all) { b.x += dx; b.y += dy; } for (const o of [this.airStart, this.landPred]) if (o) { o.x += dx; o.y += dy; } }

  get x() { return this.ch.x; } get y() { return this.ch.y; } get angle() { return this.ch.a; }
  get speed() { return Math.hypot(this.ch.vx, this.ch.vy); }
  // Bottom-bracket position: the origin of the bike model
  bb(out = {}) { const c = Math.cos(this.ch.a), s = Math.sin(this.ch.a); out.x = this.ch.x - COM.x * c + COM.y * s; out.y = this.ch.y - COM.x * s - COM.y * c; return out; }

  step(dt) {
    dt = Math.min(dt, 1 / 20); if (dt <= 0) return;
    const vx0 = this.ch.vx, vy0 = this.ch.vy, n = Math.ceil(dt / SUB), h = dt / n;
    this._predict(); if (this.soft && !this.crashed && this.airTime > 0.1) this._ledge(dt);
    for (let i = 0; i < n; i++) this._sub(h);
    this.accX = (this.ch.vx - vx0) / dt; this.accY = (this.ch.vy - vy0) / dt;
    this._state(dt);
  }

  // ------------------------------------------------------------------------------------------------ one sub-step
  _sub(h) {
    const { ch, rd, rw, fw, input: I, stats: S } = this;
    // --- controls ---
    const pedal = I.pedal, brake = I.brake, lean = I.lean;
    const v = Math.max(0, ch.vx * Math.cos(ch.a) + ch.vy * Math.sin(ch.a));
    // gravity and air drag (crouching and tucking helps)
    const drag = (0.0080 - 0.0016 * clamp01((RIDER_REST - this.legs) / 0.2)) / (S.topSpeed * S.topSpeed), sp = Math.hypot(ch.vx, ch.vy), d = 1 - Math.min(0.5, drag * sp * h);
    const g = this.gravity + (this.press ? 34 : 0); for (const b of this.all) { b.vy -= g * h; b.vx *= d; b.vy = b.vy * (1 + (d - 1) * 0.35); }
    // drive: strong at low speed, fading out where the legs cannot keep up
    const vmax = 13.5 * S.topSpeed * (pedal > 1 ? 1.12 : 1), f = pedal * 330 * S.power * clamp01(1.12 - v / vmax);
    if (this.contact[0] || this.groundTime > 0) rw.w -= f * WHEEL_R * h * rw.ii; else rw.w -= Math.min(1, pedal) * 6 * h * (v < vmax ? 1 : 0);
    this.cad = approach(this.cad, pedal ? clamp(v / 2.1, 4.2, 11) : 0, 40 * h); this.crank += this.cad * h;
    // brakes: torque between wheel and chassis
    if (brake > 0) for (let i = 0; i < 2; i++) {
      const b = this.wheels[i], max = brake * (i ? 150 : 135) * h, want = (b.w - ch.w) / (b.ii + ch.ii), t = clamp(want, -max, max);
      b.w -= t * b.ii; ch.w += t * ch.ii * (i ? 0.55 : 1);
    }
    // rider: fore-aft shift and leg length
    this.shift = approach(this.shift, lean * 0.17, 1.5 * h); this.jb.ax = -COM.x + this.shift - 0.03;
    const want = this.jumpHeld ? 0.44 : this.boost > 0 ? 0.80 : RIDER_REST;
    this.legs = approach(this.legs, want, (want > this.legs ? 3.2 : 1.9) * h); if (this.boost > 0) this.boost -= h;
    this.jb.rest = this.legs; this.jb.k = 15500; this.jb.c = 1500;
    // suspension: progressive spring, firmer rebound
    for (const j of this.susp) { const q = clamp01(j.s / TRAVEL); j.rest = 0; j.k = 7000 * (1 + 2.0 * q * q * q) + (j === this.jr ? 900 : 0); j.c = j.v > 0 ? 640 + 1100 * q * q : 900; }
    this._balance(h, lean);
    // --- constraints ---
    const c = Math.cos(ch.a), s = Math.sin(ch.a);
    for (const j of this.joints) this._prepJoint(j, c, s, h);
    this._collide(0); this._collide(1);
    for (let k = 0; k < 5; k++) {
      for (const j of this.joints) this._solveJoint(j);
      this._solveContacts(0, h); this._solveContacts(1, h);
    }
    // --- integrate ---
    for (const b of this.all) { b.x += b.vx * h; b.y += b.vy * h; }
    ch.a += ch.w * h; rw.a += rw.w * h; fw.a += fw.w * h;
    for (const j of this.joints) { const P = j.P, cx = Math.cos(ch.a), sx = Math.sin(ch.a), dx = P.x - ch.x - (j.ax * cx - j.ay * sx), dy = P.y - ch.y - (j.ax * sx + j.ay * cx); j.s = dx * (j.ux * cx - j.uy * sx) + dy * (j.ux * sx + j.uy * cx); }
    this.time += h;
  }

  // Attitude control: flips in the air, manual / nose press on the ground, plus the help the assist gives.
  _balance(h, lean) {
    const ch = this.ch, air = !this.contact[0] && !this.contact[1];
    if (air && this.press) this._spin(clamp(wrapPi(this.track.slopeAngle(ch.x, true) - ch.a) * 8 - ch.w, -60 * h, 60 * h));
    else if (air) {
      const ask = this.input.flip; if (ask && (this.flip || this.airTime > 0.05)) { this.input.flip = 0; this._askFlip(ask); }
      if (this.assist >= 1 || this.flip) { this._airEasy(h, this.assist >= 1 ? lean : 0); return; }
      const S = this.stats.spin * (1 + 0.28 * this.tuck);
      let target, rate;
      const tl = this.landPred ? this.landPred.t : 1.5, small = this.soft && Math.abs(this.spinAir) < 0.7 && tl < 0.62;      // too low for a flip: the bike only tips, however hard the player pulls
      if (small && Math.abs(lean) > 0.05) { const goal = this.landPred ? this.landPred.angle : 0, tip = -lean * 0.38 * clamp01((tl - 0.12) / 0.3); target = clamp(wrapPi(goal + tip - ch.a) * 5, -5, 5); rate = 24; }
      else if (Math.abs(lean) > 0.05 && this.airTime > 0.05) {
        target = -lean * (lean < 0 ? 6.7 : 6.4) * S; rate = 24 * S;
        // Assist: on the last alignment with the landing that still fits into the flight, catch the rotation for the player
        const p = this.landPred;
        if (this.assist > 0 && p && Math.abs(this.spinAir) > 1.2 && this.spinAir * target > 0) {
          const dir = Math.sign(target), e = (((p.angle - ch.a) * dir) % TAU + TAU) % TAU, near = e < 1.15 ? e : e > TAU - 0.9 ? e - TAU : null;
          if (near !== null && p.t * Math.abs(target) < near + TAU - 0.5) { target = clamp(near * dir * 5.2, -6, 6); rate = 26; }
        }
      }
      else {
        const p = this.landPred, goal = p ? p.angle : Math.atan2(ch.vy, Math.max(1, ch.vx)) * 0.6, e = wrapPi(goal - ch.a), t = p ? p.t : 1;
        // steer the nearest upright attitude onto the landing slope; stronger when the ground is close
        const k = Math.min(1, this.assist * 1.4) * (Math.abs(e) < 1.9 ? 1 : 0.35);
        target = clamp(e * (t < 0.55 ? 4.6 : 2.6), -4.6, 4.6) * k; rate = this.soft ? 8 + 34 * k : 3 + 13 * k;
        const dir = Math.sign(ch.w), left = ((goal - ch.a) * dir % TAU + TAU) % TAU;      // a flip that is nearly round carries on by itself; one that is round already is stopped
        if (Math.abs(ch.w) > 4 && Math.abs(e) > 0.9 && left < (this.soft ? 2.6 : 9)) { target = ch.w * 0.9; rate = 3; }
      }
      const dw = clamp(target - ch.w, -rate * h, rate * h);
      this._spin(dw);
    } else if (this.contact[0] || this.contact[1]) {
      const slope = this.track.slopeAngle(ch.x), rel = wrapPi(ch.a - slope);
      if (lean < -0.05 && this.contact[0]) {                       // manual: lifts the front, eases off near the balance point
        // the arms tire: a manual can be held for about three seconds, less at walking pace
        const tired = clamp01((this.manual - 2.4) / 1.0), goal = 0.40 * (1 - tired) + 0.03 * Math.sin(this.time * 7), w = clamp((goal - rel) * 6.5, -2.2, 2.6) * -lean;
        if (this.speed > 1.5 && (rel < 0.62 || this.assist > 0)) this._spin(clamp(w - ch.w, -14 * h, 42 * (1 - tired * 0.93) * h));
      } else if (lean > 0.05 && this.contact[1]) {
        const tired = clamp01((this.noseManual - 1.2) / 0.8), goal = -0.24 * (1 - tired), w = clamp((goal - rel) * 6, -2.0, 2.2) * lean;
        if (this.speed > 3) this._spin(clamp(w - ch.w, -90 * (1 - tired * 0.95) * h, 14 * h));
      }
      if (this.catch > 0) { this.catch -= h; this._spin(clamp(-rel * 7 - ch.w, -60 * h, 60 * h)); }
      // riding or landing over an edge: the nose may drop, but it does not dive
      if (this.soft && lean < 0.05 && ch.w < -2 && rel < 0.35) this._spin(Math.min(-2 - ch.w, 110 * h));
      if (this.assist > 0 && !this.contact[1] && rel > 0.75) this._spin(-8 * h * this.assist);
      if (this.assist > 0 && !this.contact[0] && rel < -0.55) this._spin(8 * h * this.assist);
    }
  }
  // Easy mode: one press is one complete flip. It only starts when the flight is long enough, finishes by itself and
  // sets the bike down along the slope; otherwise the bike just tips a little.
  // Radians left in a flip that way (dir 1 = back) until the wheels point along the landing
  _turn(dir) { const p = this.landPred, ch = this.ch, goal = p ? p.angle : Math.atan2(ch.vy, Math.max(1, ch.vx)) * 0.6; return ((goal - ch.a) * dir % TAU + TAU) % TAU; }
  canFlip(dir, spare = 0) { const F = this.flip, tl = this.landPred ? this.landPred.t : 1.5; let r; if (F) { if (F.dir !== dir) return false; r = F.left + TAU; } else { r = this._turn(dir); if (r < 1.9) r += TAU; } return r / Math.max(0.05, tl - 0.10 - spare) < 8.6 * this.stats.spin; }
  // A press on a flip button: one whole flip, one more while the first is still turning
  _askFlip(dir) { if (!this.canFlip(dir)) return; if (this.flip) { if (this.flip.left < TAU * 0.98) this.flip.left += TAU; return; } let r = this._turn(dir); if (r < 1.9) r += TAU; this.flip = { dir, left: r, done: 0 }; }
  _airEasy(h, lean) {
    const ch = this.ch, p = this.landPred, goal = p ? p.angle : Math.atan2(ch.vy, Math.max(1, ch.vx)) * 0.6, tl = p ? p.t : 1.5, S = this.stats.spin; let F = this.flip;
    const turn = (dir) => ((goal - ch.a) * dir % TAU + TAU) % TAU;
    if (!F && Math.abs(lean) > 0.3 && this.airTime > 0.05) { this._askFlip(-Math.sign(lean)); F = this.flip; }
    let target, rate;
    if (F) {
      let r = turn(F.dir); if (r > F.left + 2.5) r -= TAU; else if (r < F.left - 2.5) r += TAU; F.done += F.left - r; F.left = r;
      if (r < 0.10) { this.flip = null; target = 0; rate = 30; }
      else { target = F.dir * clamp(r / Math.max(0.06, tl - 0.10), Math.min(5.8 * S, 1.2 + r * 7), 9.6 * S); rate = 34 * S; }
    } else {
      const tip = Math.abs(lean) > 0.3 ? -lean * 0.34 * clamp01((tl - 0.12) / 0.3) : 0, e = wrapPi(goal + tip - ch.a); target = clamp(e * (tl < 0.55 ? 6.5 : 3.2), -7, 7); rate = 30;
    }
    this._spin(clamp(target - ch.w, -rate * h, rate * h));
  }
  // Velocity of the common centre of mass: steady in a flip, unlike that of the frame alone
  drift(o) { const { ch, rd, rw, fw } = this; o.vx = (ch.vx * M_CH + rd.vx * M_RD + (rw.vx + fw.vx) * M_WH) / M_TOTAL; o.vy = (ch.vy * M_CH + rd.vy * M_RD + (rw.vy + fw.vy) * M_WH) / M_TOTAL; return o; }
  // Changes the spin of the whole system about its common centre of mass by dw.
  _spin(dw) {
    const { ch, rd, rw, fw } = this, cx = (ch.x * M_CH + rd.x * M_RD + rw.x * M_WH + fw.x * M_WH) / M_TOTAL, cy = (ch.y * M_CH + rd.y * M_RD + rw.y * M_WH + fw.y * M_WH) / M_TOTAL;
    for (const b of this.all) { b.vx -= dw * (b.y - cy); b.vy += dw * (b.x - cx); }
    ch.w += dw;
  }

  _prepJoint(j, c, s, h) {
    const { ch } = this, P = j.P;
    const rx = j.ax * c - j.ay * s, ry = j.ax * s + j.ay * c;
    const ux = j.ux * c - j.uy * s, uy = j.ux * s + j.uy * c, nx = -uy, ny = ux;
    const dx = P.x - ch.x - rx, dy = P.y - ch.y - ry, Rx = rx + dx, Ry = ry + dy;
    j.wx = ux; j.wy = uy; j.nx = nx; j.ny = ny;
    j.cu = Rx * uy - Ry * ux; j.cn = Rx * ny - Ry * nx;
    j.s = dx * ux + dy * uy; const e = dx * nx + dy * ny;
    const Ku = P.im + ch.im + j.cu * j.cu * ch.ii, Kn = P.im + ch.im + j.cn * j.cn * ch.ii;
    const g = 1 / (h * (j.c + h * j.k)); j.gam = g; j.bias = (j.s - j.rest) * h * j.k * g; j.ms = 1 / (Ku + g); j.mu = 1 / Ku; j.mn = 1 / Kn;
    j.eb = clamp(0.25 / h * e, -4, 4);
    j.bl = (j.s - j.lo) / h; j.bh = (j.hi - j.s) / h;
    if (j.bl < 0) j.bl = Math.max(j.bl * 0.2, -3); if (j.bh < 0) j.bh = Math.max(j.bh * 0.2, -3);
    // warm start
    const iu = j.js + j.jl - j.jh; this._imp(j, iu, ux, uy, j.cu); this._imp(j, j.jn, nx, ny, j.cn);
  }
  _imp(j, i, qx, qy, cr) { const P = j.P, ch = this.ch; P.vx += i * qx * P.im; P.vy += i * qy * P.im; ch.vx -= i * qx * ch.im; ch.vy -= i * qy * ch.im; ch.w -= cr * i * ch.ii; }
  _rel(j, qx, qy, cr) { const P = j.P, ch = this.ch; return (P.vx - ch.vx) * qx + (P.vy - ch.vy) * qy - ch.w * cr; }
  _solveJoint(j) {
    let v = this._rel(j, j.wx, j.wy, j.cu); j.v = v;
    let i = -j.ms * (v + j.bias + j.gam * j.js); j.js += i; this._imp(j, i, j.wx, j.wy, j.cu);
    v = this._rel(j, j.wx, j.wy, j.cu); let n = Math.max(j.jl - j.mu * (v + j.bl), 0); i = n - j.jl; j.jl = n; if (i) this._imp(j, i, j.wx, j.wy, j.cu);
    v = this._rel(j, j.wx, j.wy, j.cu); n = Math.max(j.jh - j.mu * (-v + j.bh), 0); i = n - j.jh; j.jh = n; if (i) this._imp(j, -i, j.wx, j.wy, j.cu);
    v = this._rel(j, j.nx, j.ny, j.cn); i = -j.mn * (v + j.eb); j.jn += i; this._imp(j, i, j.nx, j.ny, j.cn);
  }

  _collide(i) {
    const b = this.wheels[i], list = this.con[i], old0 = list[0], old1 = list[1], on = list.length;
    const c = this.track.collideCircle(b.x, b.y, WHEEL_R, b.vy, this._cc || (this._cc = [{}, {}]));
    const W = this.warm; if (on > 0) { W[0] = old0.jn; W[1] = old0.jt; W[2] = old0.nx; W[3] = old0.ny; } if (on > 1) { W[4] = old1.jn; W[5] = old1.jt; W[6] = old1.nx; W[7] = old1.ny; }
    list.length = 0;
    for (let k = 0; k < c; k++) {
      const s = this._cc[k], o = this.pool[i * 2 + k]; o.nx = s.nx; o.ny = s.ny; o.pen = s.pen; o.surf = s.surf; o.jn = o.jt = 0; o.deck = s.deck; o.fx = s.fx;
      for (let w = 0; w < on * 4 && w < 8; w += 4) if (W[w + 2] * o.nx + W[w + 3] * o.ny > 0.9) { o.jn = W[w]; o.jt = W[w + 1]; b.vx += (o.nx * o.jn + o.ny * o.jt) * b.im; b.vy += (o.ny * o.jn - o.nx * o.jt) * b.im; b.w += WHEEL_R * o.jt * b.ii; break; }
      list.push(o);
    }
  }
  _solveContacts(i, h) {
    const b = this.wheels[i], S = this.stats;
    for (const o of this.con[i]) {
      const sf = SURF[o.surf], tx = o.ny, ty = -o.nx;
      let vt = b.vx * tx + b.vy * ty + b.w * WHEEL_R, lim = sf.mu * S.grip * o.jn, n = clamp(o.jt - vt / (b.im + WHEEL_R * WHEEL_R * b.ii), -lim, lim), j = n - o.jt; o.jt = n;
      b.vx += j * tx * b.im; b.vy += j * ty * b.im; b.w += WHEEL_R * j * b.ii;
      // slightly soft tyre: keeps small bumps from ringing
      const vn = b.vx * o.nx + b.vy * o.ny, bias = o.pen > 0.004 ? Math.min((o.pen - 0.004) * 0.18 / h, 2.4) : 0, soft = 1 / (h * (900 + h * 260000));
      n = Math.max(o.jn - (vn - bias + soft * o.jn) / (b.im + soft), 0); j = n - o.jn; o.jn = n; b.vx += j * o.nx * b.im; b.vy += j * o.ny * b.im;
      // rolling resistance
      const rr = sf.roll * o.jn, vr = b.vx * tx + b.vy * ty; const q = clamp(vr / b.im, -rr, rr) / 5; b.vx -= q * tx * b.im; b.vy -= q * ty * b.im;
    }
  }

  // Easy mode: whoever would miss the edge of a roof or a step by a hand's breadth is carried over it, gently and unseen
  _ledge(dt) {
    const ch = this.ch, T = this.track, cap = ch.y + 0.5; const tilt = Math.sin(ch.a); if (ch.vx < 4 || Math.cos(ch.a) < 0.6 || this.flip || Math.abs(this.input.lean) > 0.3) return; let h0 = T.topBelow(ch.x + 0.6, cap);
    for (let d = 0.8; d < ch.vx * 0.55 + 0.8; d += 0.2) {
      const h1 = T.topBelow(ch.x + d, cap), rise = h1 - h0; h0 = h1; if (rise < 0.3) continue;
      const t = Math.max(0.05, (d - 0.75) / ch.vx), miss = h1 + 0.76 + 0.6 * Math.abs(tilt) - (ch.y + ch.vy * t - this.gravity * t * t / 2); if (miss <= 0 || miss > (this.assist >= 1 ? 1.15 : 0.6)) return;
      const dv = Math.min(2 * miss / t, 60 * dt); for (const b of this.all) b.vy += dv; return;
    }
  }

  // … and whoever still touches it with the wheel just below the top is set on it and only loses speed
  _climb(b) {
    if (!this.soft || this.crashed || Math.cos(this.ch.a) < 0.5) return false; const top = this.track.topBelow(b.x + WHEEL_R + 0.25, this.ch.y + 0.6), up = top + WHEEL_R + 0.03 - b.y; if (up > (this.assist >= 1 ? 0.62 : 0.48) || up < 0) return false;
    const v = this.preV; for (const q of this.all) { q.y += up; q.vx = v.vx * 0.82; q.vy = Math.max(v.vy * 0.2, 1.2); } this.ch.w *= 0.3; for (const j of this.joints) j.js = j.jn = j.jl = j.jh = 0; for (const c of this.con) c.length = 0; return true;
  }

  // Ballistic look-ahead: where and on what slope will we land?
  _predict() {
    const ch = this.ch; this.landPred = null;
    if (this.contact[0] || this.contact[1]) return;
    let { x, y, vx, vy } = ch; const st = 0.04, base = 0.36 + 0.30, T = this.track, rz = T.rz; if (this.aimZ !== null) T.rz = this.aimZ; try {
    for (let t = st; t < 5; t += st) {
      vy -= this.gravity * st; x += vx * st; y += vy * st;
      const g = this.track.topBelow(x, y + 0.6);
      if (y - base <= g) { const a = this.track.slopeAngle(x + 0.15, true); this.landPred = { t, x, y: g, angle: clamp(a, -1.15, 0.7), vy, vx }; return; }
    } } finally { T.rz = rz; }
  }

  // ---------------------------------------------------------------------------- per-frame state and game events
  _state(dt) {
    const { ch, input: I } = this, now = this.time, ev = this.events, wasAir = this.airTime;
    let down = 0, impact = 0, surf = null, deck = false; const was0 = this.contact[0];
    for (let i = 0; i < 2; i++) {
      const c = this.con[i]; let load = 0; for (const o of c) { load += o.jn; surf = o.surf; deck = deck || o.deck; }
      this.load[i] = load * 480 / (M_TOTAL * G); this.contact[i] = c.length > 0 && load > 0; if (this.contact[i]) { down++; this.lastTouch[i] = now; }
      const b = this.wheels[i], sl = c[0] ? Math.abs(b.vx * c[0].ny - b.vy * c[0].nx + b.w * WHEEL_R) : 0; this.slip[i] = this.contact[i] ? sl : 0;
    }
    if (surf !== null) this.surface = SURF[surf].id; this.wheelsDown = down; this.onDeck = deck;
    const spd = this.speed; this.skid = clamp01((Math.max(this.slip[0], this.slip[1]) - 1.2) / 4) * (down ? 1 : 0);
    impact = Math.max(this.jr.v, this.jf.v, 0);
    this.impact = impact;
    if (down) {
      if (wasAir > 0.22) {                                         // ---- touchdown
        const c = this.con[was0 || !this.contact[0] ? 1 : 0][0] || this.con[0][0] || this.con[1][0], nx = c ? c.nx : 0, ny = c ? c.ny : 1;
        const s0 = Math.atan2(-nx, ny), st = this.track.slopeAngle(ch.x + 0.4, true), slope = this.soft && Math.abs(s0 - st) > 0.6 ? st : s0, a = wrapPi(ch.a - slope), pv = this.preV || ch, vn = -(pv.vx * nx + pv.vy * ny);
        const L = { type: 'land', air: wasAir, angle: a, vn: Math.max(0, vn), slope, speed: spd, x: ch.x, from: this.airStart, dist: this.airStart ? ch.x - this.airStart.x : 0, drop: this.airStart ? this.airStart.y - ch.y : 0, rot: this.spinAir, surface: this.surface };
        // easy mode forgives crooked landings and unfinished tricks (they only cost style), full simulation does not
        const easy = this.soft, lim = (lerp(48, 88, Math.min(1, this.assist * 1.25)) - 8 * this.hard * this.assist) * DEG * (0.85 + 0.15 * this.stats.tough);
        if (Math.abs(a) > lim) this.crash(a > 0 ? 'backwards' : 'nose', L);
        else if (this.trickBusy > (easy && this.hard < 2 ? 1 : 0)) this.crash('trick', L);
        else if (vn > (this.assist >= 1 ? 21 - this.hard : easy ? 18.5 - this.hard * 0.7 : 14.5) * this.stats.tough) this.crash('hard', L);
        else {
          const q = Math.abs(a) / DEG; L.grade = this.trickBusy > 0 ? 'sketchy' : q < (easy ? 14 : 11) && vn < (easy ? 16 : 11) ? 'perfect' : q < (easy ? 32 : 27) ? 'good' : 'sketchy';
          if (L.grade === 'sketchy') { this._scale(0.88); if (easy) { this.catch = 0.35; } } else if (L.grade === 'perfect') this._scale(1.035);
        }
        if (!this.crashed) ev.push(L);
      }
      this.groundTime += dt; this.airTime = 0; this.spinAir = 0; this.flip = null; this.airStart = null; this.tuck = 0;
      // wall / obstacle hit
      for (let i = 0; i < 2; i++) for (const o of this.con[i]) if (o.nx < -0.80 && o.fx < -0.7 && this.preV && this.preV.vx > 6.5 && o.jn * 480 > 9000 && !this._climb(this.wheels[i])) this.crash('wall');
    } else {
      if (this.airTime === 0) { this.airStart = { x: ch.x, y: ch.y, speed: spd, angle: ch.a, time: now }; this.takeoff = true; if (this.jumpHeld && this.assist >= 1 && this.charge > 0.2) this.autoPop = true; }
      this.airTime += dt; this.spinAir += ch.w * dt; if (this.airTime > 0.22 && this.takeoff) { this.takeoff = false; ev.push({ type: 'air', speed: spd, ...this.airStart }); }
      if (this.airTime > 0.12) this.groundTime = 0; this.maxAir = Math.max(this.maxAir, this.airTime);
      this.tuck = approach(this.tuck, this.assist < 1 && I.jump && this.airTime > 0.25 ? 1 : 0, 5 * dt);
    }
    this.grounded = down > 0 || this.airTime < 0.09;
    const V = this.preV || (this.preV = { vx: 0, vy: 0 }); V.vx = ch.vx; V.vy = ch.vy;
    // ---- preload and pop
    if (this.hopCool > 0) this.hopCool -= dt;
    if (I.jump && this.grounded && !this.crashed && !this.autoPop) { if (!this.jumpHeld) { this.jumpHeld = true; ev.push({ type: 'preload' }); } this.charge = Math.min(1, this.charge + dt / 0.38); }
    else if (this.jumpHeld) {
      // with help switched on, riding off a lip with the button held pops by itself
      const auto = this.autoPop; this.autoPop = false; this.jumpHeld = false;
      if (this.airTime < 0.13 && this.hopCool <= 0 && (!I.jump || auto)) {
        // jump velocity counts from the ground up, whatever the rider's body was doing at that moment
        const sl = this.track.lipAngle(ch.x), want = (this.assist >= 1 ? 2.45 + 1.65 * this.charge : 1.9 + 2.6 * this.charge) * Math.sqrt(this.stats.pop) * (I.pump ? 1.16 : 1), nx = -Math.sin(sl) * 0.35, ny = 0.35 * Math.cos(sl) + 0.65;
        const vn = ((ch.vx * M_CH + this.rd.vx * M_RD) * -Math.sin(sl) + (ch.vy * M_CH + this.rd.vy * M_RD) * Math.cos(sl)) / (M_CH + M_RD), up = clamp(want - vn, want * 0.65, want * 1.5);
        for (const b of this.all) { b.vx += nx * up; b.vy += ny * up; }
        this._spin(0.35 * this.charge); this.boost = 0.22; this.hopCool = 0.25; this.hopped = true; ev.push({ type: 'hop', power: this.charge, auto, x: ch.x });
      }
      this.charge = 0; I.pump = false;      // pump: a jump for a flip goes a little higher
    } else if (!I.jump) this.charge = 0;
    this.press = this._pressed();
    // ---- manual / nose manual timers
    const sl = this.track.slopeAngle(ch.x), rel = wrapPi(ch.a - sl);
    this.manual = this.contact[0] && !this.contact[1] && rel > 0.10 && spd > 2 && now - this.lastTouch[1] > 0.12 ? this.manual + dt : 0;
    this.noseManual = this.contact[1] && !this.contact[0] && rel < -0.08 && spd > 2 && now - this.lastTouch[0] > 0.12 ? this.noseManual + dt : 0;
    // ---- body contact and falling out of the world
    if (!this.crashed) {
      const c = Math.cos(ch.a), s = Math.sin(ch.a), hx = this.rd.x + 0.24 * c - 0.52 * s, hy = this.rd.y + 0.24 * s + 0.52 * c;
      if (this.track.topBelow(hx, hy + 0.3) > hy - 0.15) this.crash('head');
      else if (this.track.topBelow(this.rd.x, this.rd.y + 0.2) > this.rd.y - 0.14) this.crash('body');
      if (ch.y < this.track.killY(ch.x)) { this.crash('fall'); }
      this.stall = spd < 0.4 && Math.abs(rel) > 1.1 ? this.stall + dt : 0; if (this.stall > 0.6) this.crash('tip');
    }
  }
  // Without a jump the bike rolls down the stairs, step by step, instead of sailing over them from the first edge
  _pressed() {
    if (this.grounded && this.groundTime > 0.05) this.hopped = false; if (this.hopped || this.jumpHeld || this.float || this.crashed || !this.assist || Math.abs(this.input.lean) > 0.05 || this.contact[0] || this.contact[1] || this.airTime > 0.35) return false; const T = this.track, x = this.ch.x;
    if (!T.features.some((f) => f.type === 'stairs' && x > f.x0 - 0.5 && x < f.x1 + 0.6)) return false; const [a, b] = this.wheels, gap = Math.min(a.y - T.topBelow(a.x, a.y), b.y - T.topBelow(b.x, b.y)) - WHEEL_R; return gap > 0.004 && gap < 0.5;
  }
  _scale(k) { for (const b of [this.ch, this.rd, this.rw, this.fw]) { b.vx *= k; } this.rw.w *= k; this.fw.w *= k; }
  crash(reason, info) { if (this.crashed) return; this.crashed = true; this.events.push({ type: 'crash', reason, info, speed: this.speed, x: this.ch.x, y: this.ch.y }); }
  drain() { const e = this.events.slice(); this.events.length = 0; return e; }
}
