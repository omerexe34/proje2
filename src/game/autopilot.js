// A simple rider for tests, the attract mode behind the menu and level balancing.
import { TRICK_KEYS } from './tricks.js';
import { rng, clamp } from '../core/math.js';

export class Autopilot {
  // skill 0 = just rides down, 1 = pops lips and does tricks whenever the flight is long enough
  constructor(run, { skill = 0, seed = 1, vmax = 99, style = 'mixed' } = {}) { this.run = run; this.skill = skill; this.r = rng(seed); this.vmax = vmax; this.style = style; this.plan = null; this.out = { left: false, right: false, action: false, brake: false, lean: 0 }; for (const k of TRICK_KEYS) this.out[k] = false; }
  think() {
    if (this.run.free) return this.free(); const { run, out } = this, S = run.sim, T = run.track, v = S.speed; for (const k of TRICK_KEYS) out[k] = false; out.lean = 0; out.left = out.right = false;
    let vt = this.vmax; for (const f of T.features) if (f.vmax && S.x > f.x0 - 28 && S.x < (f.lipX ?? f.x0)) vt = Math.min(vt, f.vmax); let vn = 0; for (const f of T.features) if (f.vmin && S.x > f.x0 - 60 && S.x < (f.lipX ?? f.x0)) vn = Math.max(vn, f.vmin); void vn;
    out.brake = v > vt + 1; out.action = false;
    if (S.grounded) {
      this.plan = null; if (run.hand) { const g = T.gears.find((q) => q.x > S.x + 1 && q.x < S.x + 5 + v && !run.taken.has(q.id)), e = g ? (g.z || 0) - run.z - run.vz * 0.15 : 0; out.right = e > 0.45; out.left = e < -0.45; }
      if (this.skill > 0) { const m = this.nextLip(S.x); if (m && m.x - S.x < v * 0.45 && m.x - S.x > v * 0.045) out.action = true; }
    } else if (this.skill > 0 && S.landPred) {
      const t = S.landPred.t + S.airTime;
      if (!this.plan && S.airTime > 0.10) this.plan = this.choose(t); const p = this.plan;
      if (p) { if (p.flip && S.airTime < p.until) out.lean = p.flip; for (const q of p.keys) if (S.airTime > q.at && S.airTime < q.at + q.len) out[q.k] = true; }
    }
    return out;
  }
  // The player's way of riding: pedals and brakes for the next jump, steers for gears and ramps, lets go at the lip, holds flips until they are round
  free() {
    const { run, out } = this, S = run.sim, T = run.track, v = S.speed, L = this.level ?? 1; for (const k of TRICK_KEYS) out[k] = false; out.x = out.y = 0; out.action = false; let to = null;
    if (S.grounded) {
      this.plan = null; const m = this.nextLip(S.x), f = m && T.features.find((q) => Math.abs(q.lipX - m.x) < 0.2), d = m ? m.x - S.x : 99, need = f?.vmin ? f.vmin * 1.04 : 9.5; out.y = v < (d < 45 ? need : 10.5) ? 1 : v > (f && d < 14 && f.vmin ? f.vmin * 1.45 : 17) ? -0.7 : 0;
      const g = T.gears.find((q) => q.x > S.x + 1 && q.x < S.x + 5 + v && !run.taken.has(q.id)); if (f?.angle && d < 24) to = 0; else if (g) to = g.z || 0; for (const s of T.sides) if (this.style === 'transfer' && (s.z0 < 2 || true) && s.x0 - S.x < 14 && s.x1 - S.x > 3) to = s.z;
      if (to !== null) { const e = to - run.z - run.vz * 0.12; out.x = Math.abs(e) > 0.15 ? clamp(e * 1.4, -1, 1) : 0; } if (this.skill > 0 && m && d < v * 0.5 && d > v * 0.028) out.action = true; if (this.style === 'transfer' && T.sides.some((s) => s !== T.sideAt(S.x, S.y - 0.55, run.z) && S.x > s.x0 - v * 0.9 && S.x < s.x1 - v * 0.8)) out.action = (run.clock % 1.1) < 0.5;
    } else {
      if (this.style === 'transfer') { const s = T.sides.find((q) => q.x1 > S.x + 2 && q.x0 < S.x + 20); if (s && !T.sideAt(S.x, S.y - 0.55, run.z)) out.x = Math.sign(s.z - run.z); }
      if (this.skill > 0 && S.landPred) {
        const t = S.landPred.t + S.airTime; if (!this.plan && S.airTime > 0.10) this.plan = this.choose(t); const p = this.plan;
        if (p) { if (p.flip) { const left = Math.PI * 2 - Math.abs(S.spinAir), turn = Math.abs(S.spinAir) > 0.4 || S.landPred.t > 1.05; if (turn && left > 0.5) out.y = p.flip; } for (const q of p.keys) if (S.airTime > q.at && S.airTime < q.at + q.len) out[q.k] = true; }
      }
    }
    if (this.skill > 0 && S.grounded && run.hunter?.reach > (this.wake ??= 0.4)) out.y = 1;                              // a hand at the saddle: push on (`wake`: how long it takes until he has understood)
    return out;
  }
  nextLip(x) { for (const m of this.run.track.marks) if (m.type === 'lip' && m.x > x) return m; return null; }
  choose(t) {
    const r = this.r, p = { flip: 0, until: 0, keys: [] }; if (t < 0.85) return p;
    const flip = t > 1.35 && r.chance(0.55); if (flip) { p.flip = r.chance(0.65) ? -1 : 1; p.until = t - 0.12; }
    const room = t - 0.3; if (t > (flip ? 1.6 : 0.9)) { const k = r.pick(room > 1 ? ['bar', 'whip', 'super', 'nohand', 'table', 'spin'] : ['bar', 'table', 'nohand']); p.keys.push({ k, at: 0.14 + r() * 0.1, len: ['super', 'nohand', 'table'].includes(k) ? clamp(room - 0.45, 0.25, 1.2) : 0.06 }); if (t > 1.9) p.keys.push({ k: r.pick(['bar', 'whip', 'table']), at: 1.1, len: 0.3 }); }
    return p;
  }
}

// Somebody's little cousin: hammers the three buttons at random. Easy mode has to survive this.
export class Masher { constructor(run, { seed = 1 } = {}) { this.run = run; this.r = rng(seed); this.out = { left: false, right: false, action: false, brake: false }; this.t = { left: 0, right: 0, action: 0 }; } think() { for (const k of ['left', 'right', 'action']) { this.t[k] -= 1 / 60; if (this.t[k] <= 0) { this.out[k] = !this.out[k] && this.r.chance(k === 'action' ? 0.8 : 0.5); this.t[k] = this.r.range(0.08, this.out[k] ? 0.9 : 0.7); } } if (this.out.left && this.out.right) this.out[this.r.chance(0.5) ? 'left' : 'right'] = false; if (this.run?.free) { if ((this.w = (this.w || 0) - 1 / 60) <= 0) { this.w = this.r.range(0.15, 1.1); this.sx = this.r.range(-1, 1); this.sy = this.r.chance(0.5) ? 1 : this.r.range(-1, 1); } return { x: this.sx, y: this.sy, action: this.out.action }; } return this.out; } }

// Rides a whole track and reports; used by the tests and the balancing tool.
export function simulate(track, { skill = 0, seed = 1, stats, assist = 1, limit = 400, vmax, onFrame, Run, bot } = {}) {
  const run = new Run(track, { stats, assist }), ap = bot === 'masher' ? new Masher(run, { seed }) : new Autopilot(run, { skill, seed, vmax }), log = []; for (let i = 0; i < 40; i++) run.update(1 / 60, ap.out); run.go(); let t = 0;
  while (run.state !== 'finish' && t < limit) { run.update(1 / 60, ap.think()); t += 1 / 60; if (run.state === 'crash' && !run.ragdoll.active) run.crashT += 1; onFrame?.(run, t); for (const e of run.drain()) { if (e.type === 'crash') log.push({ crash: e.reason, x: +e.x.toFixed(1), v: +e.speed.toFixed(1), t: +t.toFixed(1), info: e.info ? { a: +(e.info.angle * 57.3).toFixed(0), vn: +e.info.vn.toFixed(1), air: +e.info.air.toFixed(2) } : undefined }); else if (e.type === 'scored' && e.points) log.push({ trick: e.name, p: e.points, g: e.grade, air: +e.air.toFixed(2), dist: +e.dist.toFixed(1), x: +run.sim.x.toFixed(0) }); else if (e.type === 'bonus') log.push({ bonus: e.name, p: e.points }); else if (e.type === 'crazy') log.push({ bonus: 'DELİ MOD', p: 0 }); } }
  return { finished: run.state === 'finish', result: run.result(), log, run };
}
