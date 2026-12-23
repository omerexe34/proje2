// One run down a trail: start, riding, crashing, checkpoints, pickups, finish. Pure logic, no rendering.
//
// Two ways to ride. `free` (settings "Normal" and "Uzman", the usual way): the player does it all. Input: x (−1 left … 1 right), y (1 up … −1 down), action.
//   ground: x steers, y up = pedal hard, y down = brake; action = crouch, jump on release (longer = higher; nothing jumps by itself)
//   air: y down = backflip, up = frontflip, as long as it is held; x pushes the bike sideways (transfers); action or a trick key = trick
// `assist` 1 ("Kolay") is the old, very easy way: { left, right, action, brake } plus optional direct trick keys.
//   action on the ground = crouch while held, jump on release (or by itself at a lip); in the air = trick (tap: spin, hold: pose)
//   left / right in the air = backflip / frontflip; on the ground left = manual, right = pedal harder. Pedalling is automatic.
import { BikeSim } from './physics.js';
import { TrickSystem, TRICK_KEYS, TRICKS, FLIP_KEYS } from './tricks.js';
import { Ragdoll, LooseBike } from './ragdoll.js';
import { Hunt } from './hunt.js';
import { EDGE } from './track.js';
import { clamp, clamp01 } from '../core/math.js';

const NONE = Object.fromEntries(TRICK_KEYS.map((k) => [k, false]));
const NOBODY = {};
// What the bike does when it loses its rider: share of the speed kept, kick up (m/s), turn (rad/s, − = over the front wheel)
const TUMBLE = { nose: [0.72, 2.0, -5.5], head: [0.75, 1.0, -3], wall: [-0.10, 1.2, -3], backwards: [0.92, 0.6, 2.5], default: [0.84, 0.8, -1.5] };
const ASK = [...TRICK_KEYS, ...Object.keys(FLIP_KEYS)], POSE = 0.55, KEEP = 0.6;      // s: how long a pose stays out after a single tap, and how long a press waits for the take-off
export const EASY = 1, NORMAL = 0.6, EXPERT = 0;
// With full help the bike finds its way alone, but somebody has to ride it: after NAP seconds without a thumb on the glass it only rolls along at the edge of the street, away from the gears, until it is touched again
const NAP = 5;

export class Run {
  constructor(track, { stats, assist = EASY, startSpeed = 0, hard = 0, loop = false } = {}) {
    this.loop = loop ? track.loop : null;                            // rides that never end: through the tunnel behind the finish and out of the one before the start (modes.js)
    this.track = track; this.assist = assist; this.base = { power: 1, topSpeed: 1, spin: 1, pop: 1, grip: 1, tough: 1, ...stats }; this.sim = new BikeSim(track, { stats: { ...this.base }, assist, hard }); this.tricks = new TrickSystem(this.sim); this.tricks.rush *= this.base.rush || 1; this.ragdoll = new Ragdoll(track); this.loose = new LooseBike(track);
    this.free = assist < 1; this.wish = assist; this.hunt = new Hunt(this); this.events = []; this.startSpeed = startSpeed; this.restart();
  }
  restart() {
    this.lap = 0; this.bag = this.wrecked = 0; this.arch = false; this.state = 'ready'; this.over = false; this.time = 0; this.clock = 0; this.cp = -1; this.crashes = 0; this.crashT = 0; this.track.plain = !this.free; this.taken = new Set(this.free ? [] : this.track.gears.filter((g) => g.side).map((g) => g.id)); this.held0 = this.taken.size; /* with help on there are no lines beside the street */ this.broken = new Set(); this.finishT = 0; this.gapsDone = new Set(); this.maxSpeed = 0; this.events.length = 0; this.gearCombo = 0; this.lastGear = -9; this.hintI = 0; this.stuckT = 0; this.stuckX = 0; this.boosting = 0; this.idle = 0;
    this.sim.reset(this.track.startX, this.startSpeed); this.tricks.resetRun(); this.ragdoll.active = this.loose.active = false; this.prevHeld = { ...NONE }; this.prev = { left: false, right: false, action: false }; this.pressT = { left: -9, right: -9 }; this.leftGround = -9; this.wasGrounded = true; this.airAction = false; this.asked = {}; this.want = this.lift = this.using = null; this.poseT = 0; this.late = this.kick = this.downT = 0; this.lipX = -99; this.splits = []; this._gi = this._si = 0; this.magnet = new Map(); this.chase = null; this.threat = 0; this.z = this.vz = 0; this.aim = this.from = null; this.jumped = false; this.done = new Set(); this.transfers = 0; this.ix = this.iy = 0; this.stickY = 0; this.stickT = 0; this.airY = null; this.sim.aimZ = null; this.track.rz = 0; this.hunt.reset();
  }
  // Another help level in the middle of a ride (settings behind the pause screen). It holds as soon as he is on the street: with full help the walls and roofs beside it do not exist, nor their gears
  _ease() {
    const a = this.wish, S = this.sim, was = this.free; if (a >= 1 && was && (this.state !== 'ride' || !S.grounded || this.track.sideAt(S.x, S.y - 0.55, this.z))) return; this.assist = S.assist = a; S.soft = a >= 0.5; this.free = a < 1; this.asked = {}; this.using = null; if (this.free === was) return;
    this.track.plain = !this.free; S.aimZ = this.aim = null; for (const g of this.track.gears) if (g.side) { if (!this.free) { if (!this.taken.has(g.id)) { this.taken.add(g.id); this.held0++; } } else if (g.x > S.x + 4 && this.taken.delete(g.id)) this.held0--; }
  }
  go() { if (this.state === 'ready') { this.state = 'ride'; this.events.push({ type: 'go' }); } }
  get asleep() { return this.hand && !this.free && this.idle > NAP; }
  get got() { return Math.max(0, this.bag + this.taken.size - this.held0 - this.hunt.lost); }
  // Metres since the start, over all rounds
  get metres() { const L = this.loop; return Math.max(0, this.sim.x - this.track.startX + (L ? this.lap * L.round : 0)); }
  get hunter() { return this.hunt.h; } get shots() { return this.hunt.shots; } get folk() { return this.hunt.folk; }
  get progress() { return clamp((this.sim.x - this.track.startX) / this.track.length, 0, 1); }

  update(dt, input) {
    if (this.wish !== this.assist) this._ease();
    if (!this.free && input.up && !input.action) input = { ...input, action: true }; const S = this.sim, T = this.tricks, ev = this.events; this.clock += dt; this.track.rz = this.z; if (this.state === 'ride' || this.state === 'crash') this.hunt.update(dt);
    if (this.state === 'ready') { S.input.pedal = 0; S.input.brake = 1; S.input.lean = 0; S.input.jump = false; S.step(dt); S.drain(); return; }
    if (this.state === 'ride' || this.state === 'finish') {
      const ride = this.state === 'ride', held = { ...NONE }; if (ride) { this.time += dt; this._controls(dt, input, held); } else { this.finishT += dt; S.input.pedal = 0; S.input.lean = 0; S.input.jump = false; S.input.brake = this.finishT > 0.7 ? 0.75 : 0; }
      const cz = T.crazy > 0; S.stats.topSpeed = this.base.topSpeed * (cz ? 1.22 : 1); S.stats.power = this.base.power * (cz ? 1.5 : 1); S.stats.spin = this.base.spin * (cz ? 1.12 : 1);
      if (ride && !this.halt) this._help(dt); if (this.free && this.hand) this._slide(dt, ride); else this._steer(dt, ride ? input : NOBODY); this.track.rz = this.z; S.drift(this.v0 || (this.v0 = {})); S.step(dt); this._carry(dt);
      const pressed = {}; for (const k of TRICK_KEYS) { pressed[k] = held[k] && !this.prevHeld[k]; this.prevHeld[k] = !!held[k]; }
      T.update(dt, held, pressed); this.maxSpeed = Math.max(this.maxSpeed, S.speed);
      for (const e of S.drain()) { if (e.type === 'land') { if (this.kick) { this._push(this.kick * clamp01((17 - S.speed) / 4)); this.kick = 0; } const r = T.land(e); ev.push({ ...e, scored: r }); this._down(e); this._gap(e); this._transfer(e); } else if (e.type === 'crash') this._crash(e); else { if (e.type === 'hop') { this.jumped = true; this.downT = 0; this._hop(e); } else if (e.type === 'air') { this.from = this.track.sideAt(e.x, e.y - 0.55, this.z); this.fromX = e.x; } ev.push(e); } }
      for (const e of T.drain()) ev.push(e);
      if (this.state === 'ride') { this._pickups(dt); this._checkpoints(); this._chase(dt); this._stuck(dt); if (S.x >= this.track.finishX) { if (this.loop) this._round(); else { this.state = 'finish'; this.over = true; /* a fall in the run-out has no consequences */ this.finishT = 0; ev.push({ type: 'finish', result: this.result() }); } } }
    } else if (this.state === 'crash') {
      this.time += dt; this.crashT += dt; this.loose.step(dt); this.ragdoll.step(dt, this.groundAt); if (this.crashT > 0.1 && this.ragdoll.active) this._untangle(dt); const hits = this.ragdoll.drainHits(); if (hits.length) ev.push({ type: 'bodyHit', hits });
      const any = input.action || input.left || input.right || ASK.some((k) => input[k]); if (!any) this.crashHeld = false;
      if (this.over) return;                                        // no lives left (endless ride)
      if (this.crashT > (this.assist >= 1 ? 1.3 : 1.5) || (this.crashT > 0.5 && any && !this.crashHeld)) this.respawn();
    }
  }
  // The trick buttons. One press is one whole trick: a spin or flip goes round, a pose stays out for a moment (longer while held).
  // On the ground the button is a jump with that trick in it: hold it, the rider pops at the lip and starts as soon as he flies.
  _asks(I, held, air, now) {
    const S = this.sim, T = this.tricks; S.input.flip = 0;
    for (const k of ASK) { const d = !!I[k]; if (d && !this.asked[k]) { this.want = { k, t: now }; this.using = null; if (!air || (S.airTime < 0.06 && !this.jumped)) this.lift = k; } this.asked[k] = d; }
    if (this.lift) { S.input.pump = !!FLIP_KEYS[this.lift]; if (this.want) this.want.t = now; if (!I[this.lift] || S.airTime > 0.03) this.lift = null; }
    const w = this.want; if (w) {
      if (now - w.t > KEEP) this.want = null;
      else if (air && !S.jumpHeld && S.airTime > 0.10 && T.fits(w.k)) { this.want = null; if (FLIP_KEYS[w.k]) S.input.flip = FLIP_KEYS[w.k]; else { held[w.k] = true; if (TRICKS[w.k].kind === 'hold') this._pose(w.k, now); } }
    }
    const u = this.using; if (u) { if (!air) this.using = null; else if (I[u] || I.action || now < this.poseT) held[u] = !this.assist && S.landPred && S.landPred.t < TRICKS[u].out + 0.12 && !I[u] ? false : true; else this.using = null; }
    return !!this.lift;
  }
  _pose(k, now) { this.using = k; this.poseT = now + TRICKS[k].in + POSE; }
  // The big button in the air: a trick that fits, another one every time (expert: always the barspin)
  _any(press, held, now) {
    const T = this.tricks; if (!this.assist) { if (press && this.airAction) held.bar = true; return; }
    if (press) this.using = null; const a = T.auto(this.airAction, press && this.airAction); for (const k of TRICK_KEYS) if (a[k]) { held[k] = true; if (TRICKS[k].kind === 'hold' && this.using !== k) this._pose(k, now); }
  }
  _controls(dt, I, held) {
    const S = this.sim, T = this.tricks, air = !S.grounded, now = this.clock; if (this.wasGrounded && air) this.leftGround = now; if (!air && S.groundTime > 0.15) this.jumped = false; this.wasGrounded = !air; const lift = this._asks(I, held, air, now);
    if (this.free) {
      let x = I.x || (I.right ? 1 : 0) - (I.left ? 1 : 0), y = I.y || (I.up ? 1 : 0) - (I.brake ? 1 : 0); if (!this.hand) { if (!y) y = 0; if (Math.abs(x) > Math.abs(y)) { y = x; } x = 0; }      // seen from the side, right means forward
      this.ix = Math.abs(x) < 0.12 ? 0 : x; this.iy = Math.abs(y) < 0.25 ? 0 : y; if (air && !this.airY && Math.abs(this.iy) > 0.3 && now - this.leftGround < 0.12 && this.groundY) this.airY = 'wait'; if (this.airY && !this.iy) this.airY = null; if (!air) { this.airY = null; const g = Math.abs(this.iy) > 0.3 ? Math.sign(this.iy) : 0; if (g !== this.stickY) { this.stickY = g; this.stickT = now; } this.groundY = g && now - this.stickT > 0.24 ? g : 0; }
      // pedalling or braking right up to the lip does not start a flip: that takes a push from the last 0.3 s, or pulling back a little longer
      const turn = this.airY === 'wait' && (this.iy > 0 || now - this.leftGround < 0.3) ? 0 : this.iy; S.input.lean = air && Math.abs(turn) > 0.3 ? clamp(turn * 1.25, -1, 1) : I.lean ? clamp(I.lean, -1, 1) : 0;
      S.input.brake = !air && this.iy < 0 ? -this.iy : 0; S.input.pedal = this.iy < 0 || air ? 0 : this.iy > 0 || T.crazy > 0 ? 1.7 : S.speed < 6.2 ? 0.8 : 0;
      const press = I.action && !this.prev.action; if (press) this.airAction = air && S.airTime > 0.06 && !S.jumpHeld; S.input.jump = lift || (!!I.action && !this.airAction);
      this._any(press, held, now); if (!I.action) this.airAction = false;
      this.prev.action = !!I.action; return;
    }
    this.idle = I.left || I.right || I.action || I.brake || I.lean || lift ? 0 : this.idle + dt; const nap = this.asleep;
    for (const k of ['left', 'right']) if (I[k] && !this.prev[k]) this.pressT[k] = now;
    // a key that was already held long before take-off does not start a flip by accident
    const hand = this.hand, fresh = (k) => I[k] && this.pressT[k] > this.leftGround - (hand ? 0.02 : 0.32); let lean = 0;
    if (air) lean = (fresh('right') ? 1 : 0) - (fresh('left') ? 1 : 0); else lean = I.left && !hand ? -1 : 0; if (I.lean) lean = clamp(I.lean, -1, 1);
    S.input.lean = lean; S.input.brake = I.brake ? 1 : 0; S.input.pedal = I.brake ? 0 : (I.right && !hand) || T.crazy > 0 ? 1.7 : I.pedal === 0 ? 0 : 1; if (nap && !air && S.speed > 7.5) this._doze();
    const press = I.action && !this.prev.action; if (press) this.airAction = air && S.airTime > 0.1 && !S.jumpHeld; if (!I.action) this.airAction = false; S.input.jump = lift || (!!I.action && !this.airAction);
    this._any(press, held, now);
    if (!I.action && this.prev.action && now < this.late) this._timed();
    this.prev.left = !!I.left; this.prev.right = !!I.right; this.prev.action = !!I.action;
  }
  // Sideways on the street. With `hand` (view from behind) left / right steer on the ground; otherwise the rider finds the gears alone.
  // The lane narrows by itself in front of ramps and roofs, so steering can never spoil a jump.
  _steer(dt, I) {
    const S = this.sim, v = Math.max(0, S.ch.vx), L = this.track.lane(S.x + v * 0.12), G = this.track.gears, dir = this.hand && S.grounded ? (I.right ? 1 : 0) - (I.left ? 1 : 0) : 0, most = clamp(v * 0.42, 0.5, 4.6); let want = 0, rate = S.grounded ? 9 : 1.2;
    if (dir) want = dir * most; else if (this.asleep) { const n = this._next(v), far = n && (n.z || 0) > this.z - 0.1 ? L[0] + 0.15 : L[1] - 0.15; want = S.grounded ? clamp((far - this.z) * 1.4, -1.3, 1.3) : 0; } else if (S.grounded || !this.hand) { let g = null; for (let i = this._gi || 0; i < G.length && G[i].x < S.x + 4 + v * 0.9; i++) if (G[i].x > S.x + 0.6 && !this.taken.has(G[i].id)) { g = G[i]; break; } const e = g ? (g.z || 0) - this.z : 0; if (g && (!this.hand || (this.assist >= 1 && Math.abs(e) < 0.9))) want = clamp(e * 2.6, -most, most) * (this.hand ? 0.6 : 1); }
    if (this.hand) for (const d of this.track.sides || []) if (d.z1 < 0 && S.x > d.x0 - 12 && S.x < d.x1 + 1) L[0] = Math.max(L[0], d.z1 + 0.35); this.vz += (want - this.vz) * (1 - Math.exp(-rate * dt)); const pull = this.z < L[0] ? L[0] - this.z : this.z > L[1] ? L[1] - this.z : 0; if (pull) { if (this.vz * pull < 0) this.vz *= Math.exp(-22 * dt); this.z += pull * (1 - Math.exp(-(7 + v * 0.25) * dt)); this.vz += pull * 9 * dt; } this.z += this.vz * dt;
  }
  _next(v) { const G = this.track.gears, x = this.sim.x; for (let i = this._gi || 0; i < G.length && G[i].x < x + 6 + v * 0.9; i++) if (G[i].x > x + 0.6 && !this.taken.has(G[i].id)) return G[i]; return null; }
  // Nobody at the bars: no pedalling and one finger on the brake wherever the street is free; ramps are still taken with enough speed
  _doze() { const S = this.sim; for (const f of this.track.features) if (f.x1 > S.x && f.x0 < S.x + 30) return; S.input.pedal = 0; if (S.speed > 9) S.input.brake = 0.5; }
  // Sideways with the player in charge: no gear is found by itself, the line in the air is the one that was taken off with, plus a little push.
  // A jump towards a wall, a roof or a bus beside the street is carried there when it can be reached (`aim`): that is a transfer.
  _slide(dt, ride) {
    const S = this.sim, T = this.track, v = Math.max(0, S.ch.vx), air = !S.grounded, x = ride ? this.ix : 0, foot = S.y - 0.55, W = T.lane(S.x + v * 0.12, undefined, true), here = T.sideAt(S.x, foot, this.z); let lo = W[0], hi = W[1];
    S.float = Math.abs(x) > 0.25 && T.sides.some((d) => d !== here && (d.z - this.z) * x > 0.2 && d.x0 < S.x + 20 && d.x1 > S.x + 2);      // steering towards a wall or roof at the stairs: fly, do not roll
    if (here && here.z0 > EDGE) { lo = here.z0 + 0.1; hi = S.x > here.x1 - 4 ? lo + 0.35 : here.z1; /* towards the street at its end */ } else if (here) { lo = Math.min(lo, here.z0); hi = Math.max(hi, here.z1); }
    if (!air || S.airTime < 0.06) { this.aim = null; if (air && !here) hi = Math.min(hi, W[1]); }
    else { const n = this._reach(x, foot, here); if (n) { this.aim = n; this.aimT = this.clock; } else if (this.aim && this.clock - this.aimT > 0.15) this.aim = null; }
    // raised lines on the street are walls for whoever is below them
    if (!this.aim) for (const d of T.sides) { if (d === here || d.z0 > EDGE || S.x < d.x0 - 0.9 - v * 0.3 || S.x > d.x1 + 0.6) continue; const top = T.deckHeight(d, clamp(S.x, d.x0, d.x1)); if (S.x < d.x0 ? T.height(d.x0) + 0.4 > d.ys[0] : foot > top - 0.3) continue; if (this.z > d.z) lo = Math.max(lo, d.z1 + 0.32); else hi = Math.min(hi, d.z0 - 0.32); }
    const A = this.aim, most = clamp(v * 0.42, 0.5, 4.8); S.aimZ = A ? A.z : null;
    if (A) { const t = Math.max(0.12, (S.landPred ? S.landPred.t : 0.5) - 0.12), want = clamp((A.z + x * A.half * 0.6 - this.z) / t, -9, 9); this.vz += (want - this.vz) * (1 - Math.exp(-14 * dt)); this.z += this.vz * dt; return; }
    const want = air ? clamp(this.vz + x * 7 * dt * 6, -5, 5) : x * most; this.vz += (want - this.vz) * (1 - Math.exp(-(air ? 1.6 : 10) * dt)); const pull = this.z < lo ? lo - this.z : this.z > hi ? hi - this.z : 0; if (pull) { if (this.vz * pull < 0) this.vz *= Math.exp(-22 * dt); this.z += pull * (1 - Math.exp(-(7 + v * 0.25) * dt)); this.vz += pull * 9 * dt; } this.z += this.vz * dt;
  }
  // Which line beside the street does this flight reach? → { z, half, d } (d null: back onto the street), or nothing
  _reach(x, foot, here) {
    const S = this.sim, T = this.track, { vx, vy } = S.drift(this._dr || (this._dr = {})), dir = x || (Math.abs(this.vz) > 0.8 ? Math.sign(this.vz) * 0.5 : 0), out = this.z > EDGE - 0.3;
    const meet = (H, x1) => { for (let t = 0.08; t < 2.4; t += 0.04) { const q = S.x + vx * t, y = foot + vy * t - S.gravity / 2 * t * t, h = H(q); if (q > x1) return null; if (h !== null && y <= h + 0.05) return y < h - 0.75 ? null : t; } return null; };
    const on = (d) => (d.x1 < S.x + 1 || d.x0 > S.x + 30 ? null : meet((q) => (q < d.x0 + 0.2 ? null : T.deckHeight(d, Math.min(q, d.x1))), d.x1 - 1.3)), to = (d, loose) => ({ z: d.z, half: (d.z1 - d.z0) / 2, d, loose });
    // beyond the edge there is no ground: onto a roof if the flight ends on one, otherwise back to the street in time
    if (out) { if (dir > -0.2) for (const d of T.sides) if (d.z0 > EDGE && on(d) !== null) return to(d, true); return { z: 0.7, half: 0.5, d: null, loose: true }; }
    if (Math.abs(dir) < 0.2) return null;
    let best = null; for (const d of T.sides) { if (d === here || (d.z - this.z) * dir <= 0 || (d.z0 < this.z && d.z1 > this.z)) continue; const t = on(d); if (t !== null && Math.abs(d.z - this.z) / t < 11 && (!best || Math.abs(d.z - this.z) < Math.abs(best.z - this.z))) best = to(d, true); }
    return best;
  }
  // From one line to another through the air: paid by where it started and where it ended
  _transfer(e) {
    const to = this.track.sideAt(e.x, this.sim.y - 0.55, this.z), from = this.from; this.aim = null; this.from = null; if (to === from || !(to || from) || !e.from) return; const st = this.track.features.find((f) => f.type === 'stairs' && this.fromX > f.x0 - 0.5 && this.fromX < f.x1 + 0.5), id = to ? to.x0 : -from.x0; if (this.done.has(id)) return; this.done.add(id);
    const up = to?.title.replace(/ Transfer$/, ' Çıkış'), name = to ? (st ? `Merdivenden ${up.replace(/ Çıkış$/, '').toLocaleLowerCase('tr-TR')}` : up) : 'Sokağa dönüş', pts = to ? to.points * (st ? 1.5 : 1) : 400; this.transfers++; this.tricks.bonus(name, Math.round(pts)); this.tricks._gain(0.12); this.events.push({ type: 'transfer', name, stairs: !!st, x: e.x, y: this.sim.y, z: this.z });
  }
  // Invisible help: enough speed for the next gap, arrows on the ground, the rush
  _help(dt) {
    if (this.free && this.track.sideAt(this.sim.x, this.sim.y - 0.55, this.z)) return; const S = this.sim, x = S.x, v = S.speed; let want = 0, dist = 1; this.boosting = Math.max(0, this.boosting - dt);
    if (S.grounded && this.assist > 0) for (const f of this.track.features) { if (!f.vmin || f.lipX < x || f.lipX > x + 34) continue; const n = f.vmin * (this.assist >= 1 ? 1.06 : 1); if (this.free && (v < n * 0.72 || (Math.abs(this.z) > 1.35 && f.angle))) break; if (v < n) { want = n; dist = Math.max(1.5, f.lipX - x); } break; }
    if (want) this._push(clamp((want * want - v * v) / (2 * dist), 0, this.free ? 9 : 16) * dt);
    if (S.grounded) for (const b of this.track.boosts) if (x > b.x0 && x < b.x1) { if (!this.boosting) this.events.push({ type: 'boost', x }); this.boosting = 0.5; if (v < b.v) this._push(26 * dt); }
  }
  _push(dv) { const S = this.sim, v = Math.max(0.5, S.speed), ux = S.ch.vx / v, uy = S.ch.vy / v; for (const b of [S.ch, S.rd, S.rw, S.fw]) { b.vx += ux * dv; b.vy += uy * dv; } S.rw.w -= dv / 0.36; S.fw.w -= dv / 0.36; }
  // A landing that is caught carries its speed on. After a long flight the tyres sink into the ground for a moment and would catch on every little edge of it: that took up to half of the speed, right after the best
  // moment of a trail. And the bike stays down: tyres, springs and legs swallow the blow, it does not hop on like a ball (who jumps again is let go at once)
  _down(e) { const V = this.v0, a = e.slope; if (e.grade === 'sketchy' || e.air < 0.6) return; this.downT = 0.4; this.downV = (V.vx * Math.cos(a) + V.vy * Math.sin(a)) * (e.grade === 'perfect' ? 0.98 : 0.92); this.downN = e.vn; }
  _carry(dt) {
    const S = this.sim, brake = S.input.brake; if (!(this.downT > 0)) return; this.downT -= dt; if (S.crashed || this.halt || (this.downT < 0.25 && S.airTime > 0.03 && S.airTime + (S.landPred?.t ?? 0) > 0.36)) { this.downT = 0; return; } if (brake) this.downV = Math.max(0, this.downV - 10 * brake * dt);      // (the brake takes from it what a brake takes, so nothing pushes when it is let go; whoever flies again is let go for good)
    const a = this.track.slopeAngle(S.x, true), c = Math.cos(a), s = Math.sin(a), D = S.drift(this._dr || (this._dr = {})), v = D.vx * c + D.vy * s, up = D.vy * c - D.vx * s;
    const dv = clamp(this.downV - v, 0, 60 * dt), dn = this.downN > 7 && up > 0.7 ? (0.7 - up) * (1 - Math.exp(-16 * dt)) : 0; if (!dv && !dn) return; for (const b of S.all) { b.vx += c * dv - s * dn; b.vy += s * dv + c * dn; } S.rw.w -= dv / 0.36; S.fw.w -= dv / 0.36;
  }
  // Whoever crouches in time and lets go right at the edge of a ramp gets points, a push and some flow. Letting go a moment too late (the bike
  // has popped by itself then) counts too; only holding on does not. The push comes at the landing: in the air it would carry past the gears, and whoever is very fast already gets none.
  _hop(e) { const w = 0.12 * Math.max(4, this.sim.speed), m = e.power > 0.6 && this.track.marks.find((q) => q.type === 'lip' && Math.abs(q.x - e.x) < w && q.x !== this.lipX); this.late = 0; if (!m) return; this.lipX = m.x; if (e.auto) this.late = this.clock + 0.12; else this._timed(); }
  _timed() { this.late = 0; this.kick = 1.5; this.tricks.bonus('Tam zamanında', 150, true); }
  _gap(L) {                                                         // named gaps pay a bonus the first time they are cleared
    for (const f of this.track.features) if (f.title && !this.gapsDone.has(f) && L.from && L.from.x <= f.lipX + 1.5 && L.x >= (f.clearX ?? f.lipX + (f.gap || 0) * 0.92)) { this.gapsDone.add(f); this.tricks.bonus(f.title, f.points || 500); }
  }
  _crash(e) {
    this.state = 'crash'; this.crashT = this.kick = this.downT = 0; this.crashes++; this.crashHeld = true; this.crashX = this.sim.x; this.tricks.crash(); const S = this.sim, b = S.bb();
    const [keep, up, turn] = TUMBLE[e.reason] || TUMBLE.default; this.why = e.reason; this.loose.start(b.x, b.y, S.angle, S.ch.vx * keep, S.ch.vy + up, S.ch.w * 0.6 + turn, this.crashes); this.loose.z = this.z; this.loose.vz += this.vz * 0.5; this.events.push({ ...e, needPose: true });
  }
  // The renderer hands over the rider's joint positions at the moment of the crash
  startRagdoll(points, kick = 1) { const S = this.sim; const along = S.rd.vx * Math.tan(clamp(this.track.slopeAngle(S.x, true), -1, 1)); this.ragdoll.start(points, S.rd.vx, S.rd.vy < along && this.why !== 'fall' ? along + 0.25 * (S.rd.vy - along) : S.rd.vy, clamp(S.ch.w, -8, 8), kick, this.why); this.loose.vz = this.vz * 0.5 - this.ragdoll.side * 1.5; this.apart = this.loose.z > this.ragdoll.p[0].z + 0.05 ? 1 : this.loose.z < this.ragdoll.p[0].z - 0.05 ? -1 : -this.ragdoll.side; }
  // Rider and bike do not come to rest inside each other: while they overlap they slide apart sideways
  _untangle(dt) {
    const K = this.loose, P = this.ragdoll.p, h = P[0], c = P[1], mx = (h.x + c.x) / 2, mz = (h.z + c.z) / 2, far = Math.abs(K.x - mx); if (far > 1.7 || (h.y + c.y) / 2 > K.y + 0.9) return; const gap = (K.z - mz) * this.apart, need = 1.05 * clamp((1.7 - far) / 0.6, 0, 1); if (gap >= need) return;
    const d = Math.min(need - gap, 1) * Math.min(1, 5 * dt), room = 1.7 - K.z * this.apart, a = Math.min(d * 0.5, Math.max(0, room)), b = d - a; K.z += this.apart * a; for (const q of P) { q.z -= this.apart * b; q.oz -= this.apart * b; }
  }
  // Easy: carry on just behind the obstacle. Otherwise: back to the last checkpoint.
  respawn(at = null) {
    const T = this.track; if (this.chase) this.chase.x = Math.min(this.chase.x, this.crashX - this.chase.def.gap); let x, v; this.again = Math.abs(this.crashX - (this.againX ?? -99)) < 25 ? this.again + 1 : 1; this.againX = this.crashX;      // third fall at the same place: even experts go on behind it
    if (this.assist > 0 || this.again >= 3) { const f = T.features.find((q) => this.crashX > q.x0 - 1 && this.crashX < q.x1 + 1 && q.lipX !== undefined); x = T.safeAfter(f ? Math.max(f.x1, this.crashX) : this.crashX + 1); v = 8.5; } else { const c = this.cp >= 0 ? T.checkpoints[this.cp] : null; x = c ? c.x : T.startX; v = c ? (c.speed ?? 6.5) : this.startSpeed; } if (at !== null) { x = at; v = 7; this._gi = this._si = 0; const lost = this.hunt.lost; this.hunt.reset(); this.hunt.lost = lost; this.done.clear(); this.gapsDone.clear(); }      // `at`: the player has asked to go back there
    this.airBest = Math.max(this.airBest || 0, this.sim.maxAir); this.sim.reset(x, v); this.vz = 0; this.aim = this.sim.aimZ = null; { const l = T.lane(x); this.z = clamp(this.z, l[0], l[1]); } this.tricks.resetAir(); this.ragdoll.active = this.loose.active = false; this.state = 'ride'; this.wasGrounded = true; this.airAction = false; this.stuckT = 0; this.events.push({ type: 'respawn', x: this.sim.x });
    this.stuckX = this.sim.x;                                         // (put back by some metres he has not got stuck: he has only not been there again yet)
    this.hazards?.clear(this.sim.x);
  }
  // Under the finish arch the next round begins; the tunnel behind it leads back to the top. Both tunnels look the same, so nobody sees the move:
  // everything that is measured in metres of the trail is moved along with the rider
  _round() {
    const L = this.loop, S = this.sim, T = this.track; if (!this.arch) { this.arch = true; this.events.push({ type: 'arch', lap: this.lap + 1, x: T.finishX }); } if (S.x < L.at) return;
    const dx = L.to - L.at, dy = T.height(S.x + dx) - T.height(S.x); S.move(dx, dy); this.lap++; this.arch = false; this.bag += this.taken.size - this.held0 - this.hunt.lost; this.wrecked += this.broken.size;
    this.taken = new Set(this.free ? [] : T.gears.filter((g) => g.side).map((g) => g.id)); this.held0 = this.taken.size; this.broken = new Set(); this.gapsDone = new Set(); this.done = new Set(); this.magnet.clear(); this.splits = []; this.cp = -1; this.hintI = T.hints.length; this._gi = this._si = 0; this.lipX = this.againX = -99; this.stuckX = S.x; this.aim = this.from = this.chase = null; this.hunt.reset(); this.track.rz = this.z;
    this.events.push({ type: 'lap', lap: this.lap, dx, dy, x: S.x });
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
    while (this.hintI < H.length && this.sim.x + 0.8 * this.sim.speed - 4 >= H[this.hintI].x) this.events.push({ type: 'hint', id: H[this.hintI++].id });
  }
  _pickups(dt) {
    const S = this.sim, G = this.track.gears, K = this.track.smash, bx = S.x, by = S.y + 0.35, cz = this.tricks.crazy > 0, rad = cz ? 5.5 : (this.asleep ? 0.5 : this.assist >= 1 ? 1.75 : 1.35) * (this.base.reach || 1); let lo = this._gi || 0; while (lo > 0 && G[lo - 1]?.x > bx - 7) lo--; while (lo < G.length && G[lo].x < bx - 7) lo++; this._gi = lo;
    for (let i = lo; i < G.length && G[i].x < bx + 7; i++) {
      const g = G[i]; if (this.taken.has(g.id)) continue; const dx = g.x - bx, dy = g.y - by, d = Math.hypot(dx, dy, ((g.z || 0) - this.z) * 0.85); let m = this.magnet.get(g.id); if (d < rad && m === undefined) this.magnet.set(g.id, m = 0); if (m === undefined) continue;
      m += dt * (cz ? 4.5 : 9); this.magnet.set(g.id, m); if (m < 1 && d > 0.9) continue; this.magnet.delete(g.id); this.taken.add(g.id); this.gearCombo = this.clock - this.lastGear < 1.2 ? this.gearCombo + 1 : 0; this.lastGear = this.clock; this.tricks.score += 50 * (cz ? 2 : 1) * this.tricks.worth; this.events.push({ type: 'gear', id: g.id, x: g.x, y: g.y, z: g.z || 0, combo: this.gearCombo });
    }
    let sl = this._si || 0; while (sl < K.length && K[sl].x < bx - 3) sl++; this._si = sl; for (let i = sl; i < K.length && K[i].x < bx + 3; i++) { const o = K[i]; if (this.broken.has(o.id) || Math.abs(o.x - bx) > 1.0 || Math.abs((o.z || 0) - this.z) > 0.95 || Math.abs(o.y + 0.35 - (S.y - 0.1)) > 1.15) continue; this.broken.add(o.id); this.tricks._gain(0.02); this.tricks.score += 100 * this.tricks.worth; this.events.push({ type: 'smash', kind: o.kind, x: o.x, y: o.y, z: o.z || 0, id: o.id, speed: S.speed }); }
  }
  result() { const s = this.tricks.stats; return { time: this.time, score: this.tricks.score, gears: this.got, gearsTotal: this.track.total, crashes: this.crashes, maxSpeed: this.maxSpeed, ...s, maxAir: Math.max(this.airBest || 0, this.sim.maxAir), gaps: this.gapsDone.size, gapsTotal: this.track.features.filter((f) => f.title).length, smashed: this.wrecked + this.broken.size, metres: this.metres, laps: this.lap, transfers: this.transfers }; }
  drain() { const e = this.events.slice(); this.events.length = 0; return e; }
}
