// One run down a trail: start, riding, crashing, checkpoints, pickups, finish. Pure logic, no rendering.
//
// Input is deliberately small: { left, right, action, brake } plus optional direct trick keys.
//   action on the ground = crouch while held, jump on release (or by itself at a lip); in the air = trick (tap: spin, hold: pose)
//   left / right in the air = backflip / frontflip; on the ground left = manual, right = pedal harder. Pedalling is automatic.
import { BikeSim } from './physics.js';
import { TrickSystem, TRICK_KEYS } from './tricks.js';
import { Ragdoll, LooseBike } from './ragdoll.js';
import { clamp, clamp01 } from '../core/math.js';

const NONE = Object.fromEntries(TRICK_KEYS.map((k) => [k, false]));
const NOBODY = {};
export const EASY = 1, NORMAL = 0.6, EXPERT = 0;

export class Run {
  constructor(track, { stats, assist = EASY, startSpeed = 0, hard = 0 } = {}) {
    this.track = track; this.assist = assist; this.base = { power: 1, topSpeed: 1, spin: 1, pop: 1, grip: 1, tough: 1, ...stats }; this.sim = new BikeSim(track, { stats: { ...this.base }, assist, hard }); this.tricks = new TrickSystem(this.sim); this.ragdoll = new Ragdoll(track); this.loose = new LooseBike(track);
    this.events = []; this.startSpeed = startSpeed; this.restart();
  }
  restart() {
    this.state = 'ready'; this.over = false; this.time = 0; this.clock = 0; this.cp = -1; this.crashes = 0; this.crashT = 0; this.taken = new Set(); this.broken = new Set(); this.finishT = 0; this.gapsDone = new Set(); this.maxSpeed = 0; this.events.length = 0; this.gearCombo = 0; this.lastGear = -9; this.hintI = 0; this.stuckT = 0; this.stuckX = 0; this.boosting = 0;
    this.sim.reset(this.track.startX, this.startSpeed); this.tricks.resetRun(); this.ragdoll.active = this.loose.active = false; this.prevHeld = { ...NONE }; this.prev = { left: false, right: false, action: false }; this.pressT = { left: -9, right: -9 }; this.leftGround = -9; this.wasGrounded = true; this.airAction = false; this.late = this.kick = 0; this.lipX = -99; this.splits = []; this._gi = this._si = 0; this.magnet = new Map(); this.chase = null; this.threat = 0; this.z = this.vz = 0;
  }
  go() { if (this.state === 'ready') { this.state = 'ride'; this.events.push({ type: 'go' }); } }
  get progress() { return clamp((this.sim.x - this.track.startX) / this.track.length, 0, 1); }

  update(dt, input) {
    const S = this.sim, T = this.tricks, ev = this.events; this.clock += dt;
    if (this.state === 'ready') { S.input.pedal = 0; S.input.brake = 1; S.input.lean = 0; S.input.jump = false; S.step(dt); S.drain(); return; }
    if (this.state === 'ride' || this.state === 'finish') {
      const ride = this.state === 'ride', held = { ...NONE }; if (ride) { this.time += dt; this._controls(dt, input, held); } else { this.finishT += dt; S.input.pedal = 0; S.input.lean = 0; S.input.jump = false; S.input.brake = this.finishT > 0.7 ? 0.75 : 0; }
      const cz = T.crazy > 0; S.stats.topSpeed = this.base.topSpeed * (cz ? 1.22 : 1); S.stats.power = this.base.power * (cz ? 1.5 : 1); S.stats.spin = this.base.spin * (cz ? 1.12 : 1);
      if (ride) this._help(dt); this._steer(dt, ride ? input : NOBODY); S.step(dt);
      const pressed = {}; for (const k of TRICK_KEYS) { pressed[k] = held[k] && !this.prevHeld[k]; this.prevHeld[k] = !!held[k]; }
      T.update(dt, held, pressed); this.maxSpeed = Math.max(this.maxSpeed, S.speed);
      for (const e of S.drain()) { if (e.type === 'land') { if (this.kick) { this._push(this.kick * clamp01((17 - S.speed) / 4)); this.kick = 0; } const r = T.land(e); ev.push({ ...e, scored: r }); this._gap(e); } else if (e.type === 'crash') this._crash(e); else { if (e.type === 'hop') this._hop(e); ev.push(e); } }
      for (const e of T.drain()) ev.push(e);
      if (this.state === 'ride') { this._pickups(dt); this._checkpoints(); this._chase(dt); this._stuck(dt); if (S.x >= this.track.finishX) { this.state = 'finish'; this.over = true; /* a fall in the run-out has no consequences */ this.finishT = 0; ev.push({ type: 'finish', result: this.result() }); } }
    } else if (this.state === 'crash') {
      this.time += dt; this.crashT += dt; this.loose.step(dt); this.ragdoll.step(dt, this.groundAt); const hits = this.ragdoll.drainHits(); if (hits.length) ev.push({ type: 'bodyHit', hits });
      const any = input.action || input.left || input.right; if (!any) this.crashHeld = false;
      if (this.over) return;                                        // no lives left (endless ride)
      if (this.crashT > (this.assist >= 1 ? 1.35 : 2.4) || (this.crashT > 0.5 && any && !this.crashHeld)) this.respawn();
    }
  }
  _controls(dt, I, held) {
    const S = this.sim, T = this.tricks, air = !S.grounded, now = this.clock; if (this.wasGrounded && air) this.leftGround = now; this.wasGrounded = !air;
    for (const k of ['left', 'right']) if (I[k] && !this.prev[k]) this.pressT[k] = now;
    // a key that was already held long before take-off does not start a flip by accident
    const hand = this.hand, fresh = (k) => I[k] && this.pressT[k] > this.leftGround - (hand ? 0.02 : 0.32); let lean = 0;
    if (air) lean = (fresh('right') ? 1 : 0) - (fresh('left') ? 1 : 0); else lean = I.left && !hand ? -1 : 0; if (I.lean) lean = clamp(I.lean, -1, 1);
    S.input.lean = lean; S.input.brake = I.brake ? 1 : 0; S.input.pedal = I.brake ? 0 : (I.right && !hand) || T.crazy > 0 ? 1.7 : I.pedal === 0 ? 0 : 1;
    const press = I.action && !this.prev.action; if (press) this.airAction = air && S.airTime > 0.1 && !S.jumpHeld; if (!I.action) this.airAction = false; S.input.jump = !!I.action && !this.airAction;
    const a = T.auto(this.airAction, press && this.airAction); for (const k of TRICK_KEYS) held[k] = !!I[k] || a[k];
    if (!I.action && this.prev.action && now < this.late) this._timed();
    this.prev.left = !!I.left; this.prev.right = !!I.right; this.prev.action = !!I.action;
  }
  // Sideways on the street. With `hand` (view from behind) left / right steer on the ground; otherwise the rider finds the gears alone.
  // The lane narrows by itself in front of ramps and roofs, so steering can never spoil a jump.
  _steer(dt, I) {
    const S = this.sim, v = Math.max(0, S.ch.vx), L = this.track.lane(S.x + v * 0.12), G = this.track.gears, dir = this.hand && S.grounded ? (I.right ? 1 : 0) - (I.left ? 1 : 0) : 0, most = clamp(v * 0.42, 0.5, 4.6); let want = 0, rate = S.grounded ? 9 : 1.2;
    if (dir) want = dir * most; else if (S.grounded || !this.hand) { let g = null; for (let i = this._gi || 0; i < G.length && G[i].x < S.x + 4 + v * 0.9; i++) if (G[i].x > S.x + 0.6 && !this.taken.has(G[i].id)) { g = G[i]; break; } const e = g ? (g.z || 0) - this.z : 0; if (g && (!this.hand || (this.assist >= 1 && Math.abs(e) < 0.9))) want = clamp(e * 2.6, -most, most) * (this.hand ? 0.6 : 1); }
    this.vz += (want - this.vz) * (1 - Math.exp(-rate * dt)); const pull = this.z < L[0] ? L[0] - this.z : this.z > L[1] ? L[1] - this.z : 0; if (pull) { if (this.vz * pull < 0) this.vz *= Math.exp(-22 * dt); this.z += pull * (1 - Math.exp(-(7 + v * 0.25) * dt)); this.vz += pull * 9 * dt; } this.z += this.vz * dt;
  }
  // Invisible help: enough speed for the next gap, arrows on the ground, the rush
  _help(dt) {
    const S = this.sim, x = S.x, v = S.speed; let want = 0, dist = 1; this.boosting = Math.max(0, this.boosting - dt);
    if (S.grounded && this.assist > 0) for (const f of this.track.features) { if (!f.vmin || f.lipX < x || f.lipX > x + 34) continue; const n = f.vmin * (this.assist >= 1 ? 1.06 : 1); if (v < n) { want = n; dist = Math.max(1.5, f.lipX - x); } break; }
    if (want) this._push(clamp((want * want - v * v) / (2 * dist), 0, 16) * dt);
    if (S.grounded) for (const b of this.track.boosts) if (x > b.x0 && x < b.x1) { if (!this.boosting) this.events.push({ type: 'boost', x }); this.boosting = 0.5; if (v < b.v) this._push(26 * dt); }
  }
  _push(dv) { const S = this.sim, v = Math.max(0.5, S.speed), ux = S.ch.vx / v, uy = S.ch.vy / v; for (const b of [S.ch, S.rd, S.rw, S.fw]) { b.vx += ux * dv; b.vy += uy * dv; } S.rw.w -= dv / 0.36; S.fw.w -= dv / 0.36; }
  // Whoever crouches in time and lets go right at the edge of a ramp gets points, a push and some flow. Letting go a moment too late (the bike
  // has popped by itself then) counts too; only holding on does not. The push comes at the landing: in the air it would carry past the gears, and whoever is very fast already gets none.
  _hop(e) { const w = 0.12 * Math.max(4, this.sim.speed), m = e.power > 0.6 && this.track.marks.find((q) => q.type === 'lip' && Math.abs(q.x - e.x) < w && q.x !== this.lipX); this.late = 0; if (!m) return; this.lipX = m.x; if (e.auto) this.late = this.clock + 0.12; else this._timed(); }
  _timed() { this.late = 0; this.kick = 1.5; this.tricks.bonus('Tam zamanında', 150, true); }
  _gap(L) {                                                         // named gaps pay a bonus the first time they are cleared
    for (const f of this.track.features) if (f.title && !this.gapsDone.has(f) && L.from && L.from.x <= f.lipX + 1.5 && L.x >= (f.clearX ?? f.lipX + (f.gap || 0) * 0.92)) { this.gapsDone.add(f); this.tricks.bonus(f.title, f.points || 500); }
  }
  _crash(e) {
    this.state = 'crash'; this.crashT = this.kick = 0; this.crashes++; this.crashHeld = true; this.crashX = this.sim.x; this.tricks.crash(); const S = this.sim, b = S.bb();
    this.loose.start(b.x, b.y, S.angle, S.ch.vx, S.ch.vy, S.ch.w, this.crashes); this.loose.z = this.z; this.loose.vz += this.vz * 0.5; this.events.push({ ...e, needPose: true });
  }
  // The renderer hands over the rider's joint positions at the moment of the crash
  startRagdoll(points, kick = 1) { const S = this.sim; this.ragdoll.start(points, S.rd.vx * 0.92, S.rd.vy * 0.8 + 0.6, clamp(S.ch.w, -8, 8) - 1.5, kick); }
  // Easy: carry on just behind the obstacle. Otherwise: back to the last checkpoint.
  respawn() {
    const T = this.track; if (this.chase) this.chase.x = Math.min(this.chase.x, this.crashX - this.chase.def.gap); let x, v; this.again = Math.abs(this.crashX - (this.againX ?? -99)) < 25 ? this.again + 1 : 1; this.againX = this.crashX;      // third fall at the same place: even experts go on behind it
    if (this.assist > 0 || this.again >= 3) { const f = T.features.find((q) => this.crashX > q.x0 - 1 && this.crashX < q.x1 + 1 && q.lipX !== undefined); x = T.safeAfter(f ? Math.max(f.x1, this.crashX) : this.crashX + 1); v = 8.5; } else { const c = this.cp >= 0 ? T.checkpoints[this.cp] : null; x = c ? c.x : T.startX; v = c ? (c.speed ?? 6.5) : this.startSpeed; }
    this.airBest = Math.max(this.airBest || 0, this.sim.maxAir); this.sim.reset(x, v); this.vz = 0; { const l = T.lane(x); this.z = clamp(this.z, l[0], l[1]); } this.tricks.resetAir(); this.ragdoll.active = this.loose.active = false; this.state = 'ride'; this.wasGrounded = true; this.airAction = false; this.stuckT = 0; this.events.push({ type: 'respawn', x: this.sim.x });
  }
  _stuck(dt) { const S = this.sim; if (S.x > this.stuckX + 1.5) { this.stuckX = S.x; this.stuckT = 0; } else if (Math.abs(S.x - this.stuckX) > 30) this.stuckX = S.x; else if ((this.stuckT += dt) > 3.2 && !S.input.brake) { this.crashX = S.x + 2; this.respawn(); this.stuckX = S.x; } }
  // The avalanche: keeps up the pressure but waits a little for slow riders (never catches a rider in easy mode who keeps moving)
  _chase(dt) {
    const S = this.sim, D = this.track.chases.find((c) => S.x >= c.x0 && S.x < c.x1); if (!D) { if (this.chase) { this.chase.fade = (this.chase.fade || 0) + dt; this.chase.x += this.chase.v * dt * Math.max(0, 1 - this.chase.fade / 2.5); this.threat = Math.max(0, this.threat - dt); if (this.chase.fade > 6) this.chase = null; } return; }
    if (!this.chase || this.chase.def !== D) { this.chase = { def: D, x: S.x - D.gap, v: D.speed, fade: 0 }; this.events.push({ type: 'chase', x: S.x }); } const c = this.chase, d = S.x - c.x, easy = this.assist >= 1 ? 1 : this.assist > 0 ? 0.5 : 0;
    const near = Math.max(0, 1 - d / 14), want = D.speed + Math.max(0, d - D.gap) * 0.55 - near * easy * 7; c.v += (want - c.v) * Math.min(1, dt * 1.6); c.x += Math.max(2, c.v) * dt; this.threat = clamp(1 - (d - 5) / (D.gap * 0.9), 0, 1);
    if (d < 1.2) { c.x -= 24; S.crash('avalanche'); }
  }
  _checkpoints() {
    const C = this.track.checkpoints, H = this.track.hints; while (this.cp + 1 < C.length && this.sim.x >= C[this.cp + 1].x) { this.cp++; this.splits.push(this.time); this.events.push({ type: 'checkpoint', index: this.cp, time: this.time, x: C[this.cp].x }); }
    while (this.hintI < H.length && this.sim.x >= H[this.hintI].x) this.events.push({ type: 'hint', id: H[this.hintI++].id });
  }
  _pickups(dt) {
    const S = this.sim, G = this.track.gears, K = this.track.smash, bx = S.x, by = S.y + 0.35, cz = this.tricks.crazy > 0, rad = cz ? 5.5 : this.assist >= 1 ? 1.75 : 1.35; let lo = this._gi || 0; while (lo > 0 && G[lo - 1]?.x > bx - 7) lo--; while (lo < G.length && G[lo].x < bx - 7) lo++; this._gi = lo;
    for (let i = lo; i < G.length && G[i].x < bx + 7; i++) {
      const g = G[i]; if (this.taken.has(g.id)) continue; const dx = g.x - bx, dy = g.y - by, d = Math.hypot(dx, dy, ((g.z || 0) - this.z) * 0.85); let m = this.magnet.get(g.id); if (d < rad && m === undefined) this.magnet.set(g.id, m = 0); if (m === undefined) continue;
      m += dt * (cz ? 4.5 : 9); this.magnet.set(g.id, m); if (m < 1 && d > 0.9) continue; this.magnet.delete(g.id); this.taken.add(g.id); this.gearCombo = this.clock - this.lastGear < 1.2 ? this.gearCombo + 1 : 0; this.lastGear = this.clock; this.tricks.score += 50 * (cz ? 2 : 1); this.events.push({ type: 'gear', id: g.id, x: g.x, y: g.y, z: g.z || 0, combo: this.gearCombo });
    }
    let sl = this._si || 0; while (sl < K.length && K[sl].x < bx - 3) sl++; this._si = sl; for (let i = sl; i < K.length && K[i].x < bx + 3; i++) { const o = K[i]; if (this.broken.has(o.id) || Math.abs(o.x - bx) > 1.0 || Math.abs((o.z || 0) - this.z) > 0.95 || Math.abs(o.y + 0.35 - (S.y - 0.1)) > 1.15) continue; this.broken.add(o.id); this.tricks._gain(0.02); this.tricks.score += 100; this.events.push({ type: 'smash', kind: o.kind, x: o.x, y: o.y, z: o.z || 0, id: o.id, speed: S.speed }); }
  }
  result() { const s = this.tricks.stats; return { time: this.time, score: this.tricks.score, gears: this.taken.size, gearsTotal: this.track.gears.length, crashes: this.crashes, maxSpeed: this.maxSpeed, ...s, maxAir: Math.max(this.airBest || 0, this.sim.maxAir), gaps: this.gapsDone.size, gapsTotal: this.track.features.filter((f) => f.title).length, smashed: this.broken.size }; }
  drain() { const e = this.events.slice(); this.events.length = 0; return e; }
}
