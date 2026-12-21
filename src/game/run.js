// One run down a trail: start, riding, crashing, checkpoints, pickups, finish. Pure logic, no rendering.
import { BikeSim } from './physics.js';
import { TrickSystem, TRICK_KEYS } from './tricks.js';
import { Ragdoll, LooseBike } from './ragdoll.js';
import { clamp } from '../core/math.js';

const NONE = Object.fromEntries(TRICK_KEYS.map((k) => [k, false]));

export class Run {
  constructor(track, { stats, assist = 1, startSpeed = 0 } = {}) {
    this.track = track; this.sim = new BikeSim(track, { stats, assist }); this.tricks = new TrickSystem(this.sim); this.ragdoll = new Ragdoll(track); this.loose = new LooseBike(track);
    this.events = []; this.startSpeed = startSpeed; this.restart();
  }
  restart() {
    this.state = 'ready'; this.time = 0; this.clock = 0; this.cp = -1; this.crashes = 0; this.crashT = 0; this.taken = new Set(); this.finishT = 0; this.gapsDone = new Set(); this.maxSpeed = 0; this.events.length = 0; this.gearCombo = 0; this.lastGear = -9;
    this.sim.reset(this.track.startX, this.startSpeed); this.tricks.resetRun(); this.ragdoll.active = this.loose.active = false; this.prevHeld = { ...NONE }; this.splits = [];
  }
  go() { if (this.state === 'ready') { this.state = 'ride'; this.events.push({ type: 'go' }); } }
  get progress() { return clamp((this.sim.x - this.track.startX) / this.track.length, 0, 1); }

  // input: {pedal, brake, lean, jump, bar, whip, spin, super, nohand, table}
  update(dt, input) {
    const S = this.sim, T = this.tricks, ev = this.events; this.clock += dt;
    if (this.state === 'ready') { S.input.pedal = 0; S.input.brake = 1; S.input.lean = 0; S.input.jump = false; S.step(dt); S.drain(); return; }
    if (this.state === 'ride' || this.state === 'finish') {
      if (this.state === 'ride') { this.time += dt; S.input.pedal = input.pedal ? 1 : 0; S.input.brake = input.brake ? 1 : 0; S.input.lean = clamp(input.lean || 0, -1, 1); S.input.jump = !!input.jump; }
      else { this.finishT += dt; S.input.pedal = 0; S.input.lean = 0; S.input.jump = false; S.input.brake = this.finishT > 0.7 ? 0.75 : 0; }
      S.step(dt);
      const held = this.state === 'ride' ? input : NONE, pressed = {}; for (const k of TRICK_KEYS) { pressed[k] = held[k] && !this.prevHeld[k]; this.prevHeld[k] = !!held[k]; }
      T.update(dt, held, pressed); this.maxSpeed = Math.max(this.maxSpeed, S.speed);
      for (const e of S.drain()) { if (e.type === 'land') { const r = T.land(e); ev.push({ ...e, scored: r }); this._gap(e); } else if (e.type === 'crash') this._crash(e); else ev.push(e); }
      for (const e of T.drain()) ev.push(e);
      if (this.state === 'ride') { this._pickups(); this._checkpoints(); if (S.x >= this.track.finishX) { this.state = 'finish'; this.finishT = 0; ev.push({ type: 'finish', result: this.result() }); } }
    } else if (this.state === 'crash') {
      this.time += dt; this.crashT += dt; this.loose.step(dt); this.ragdoll.step(dt, this.groundAt); const hits = this.ragdoll.drainHits(); if (hits.length) ev.push({ type: 'bodyHit', hits });
      if (this.crashT > 2.6 || (this.crashT > 0.55 && (input.jump || input.pedal) && !this.crashHeld) || (this.crashT > 1.5 && this.ragdoll.still > 0.3)) this.respawn();
      if (!input.jump && !input.pedal) this.crashHeld = false;
    }
  }
  _gap(L) {                                                         // named gaps pay a bonus the first time they are cleared
    for (const f of this.track.features) if (f.title && !this.gapsDone.has(f) && L.from && L.from.x <= f.lipX + 1.5 && L.x >= (f.clearX ?? f.lipX + (f.gap || 0) * 0.92)) { this.gapsDone.add(f); this.tricks.bonus(f.title, f.points || 500); }
  }
  _crash(e) {
    this.state = 'crash'; this.crashT = 0; this.crashes++; this.crashHeld = true; this.tricks.crash(); const S = this.sim, b = S.bb();
    this.loose.start(b.x, b.y, S.angle, S.ch.vx, S.ch.vy, S.ch.w, this.crashes); this.events.push({ ...e, needPose: true });
  }
  // The renderer hands over the rider's joint positions at the moment of the crash
  startRagdoll(points, kick = 1) { const S = this.sim; this.ragdoll.start(points, S.rd.vx * 0.92, S.rd.vy * 0.8 + 0.6, clamp(S.ch.w, -8, 8) - 1.5, kick); }
  respawn() {
    const c = this.cp >= 0 ? this.track.checkpoints[this.cp] : null; this.sim.reset(c ? c.x : this.track.startX, c ? (c.speed ?? 6.5) : this.startSpeed); this.tricks.resetAir(); this.ragdoll.active = this.loose.active = false; this.state = 'ride';
    this.events.push({ type: 'respawn', x: this.sim.x });
  }
  _checkpoints() { const C = this.track.checkpoints; while (this.cp + 1 < C.length && this.sim.x >= C[this.cp + 1].x) { this.cp++; this.splits.push(this.time); this.events.push({ type: 'checkpoint', index: this.cp, time: this.time }); } }
  _pickups() {
    const S = this.sim, G = this.track.gears, bx = S.x, by = S.y + 0.35; let lo = this._gi || 0; while (lo > 0 && G[lo - 1]?.x > bx - 3) lo--; while (lo < G.length && G[lo].x < bx - 3) lo++; this._gi = lo;
    for (let i = lo; i < G.length && G[i].x < bx + 3; i++) { const g = G[i]; if (this.taken.has(g.id)) continue; const dx = g.x - bx, dy = g.y - by; if (dx * dx + dy * dy > 1.35 * 1.35) continue; this.taken.add(g.id); this.gearCombo = this.clock - this.lastGear < 1.2 ? this.gearCombo + 1 : 0; this.lastGear = this.clock; this.tricks.score += 50; this.events.push({ type: 'gear', id: g.id, x: g.x, y: g.y, combo: this.gearCombo }); }
  }
  result() { const s = this.tricks.stats; return { time: this.time, score: this.tricks.score, gears: this.taken.size, gearsTotal: this.track.gears.length, crashes: this.crashes, maxSpeed: this.maxSpeed, ...s, gaps: this.gapsDone.size, gapsTotal: this.track.features.filter((f) => f.title).length }; }
  drain() { const e = this.events.slice(); this.events.length = 0; return e; }
}
