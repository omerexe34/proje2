// A simple rider for tests, the attract mode behind the menu and level balancing.
import { TRICK_KEYS } from './tricks.js';
import { rng, clamp } from '../core/math.js';

export class Autopilot {
  // skill 0 = just rides down, 1 = pops lips and does tricks whenever the flight is long enough
  constructor(run, { skill = 0, seed = 1, vmax = 99, style = 'mixed' } = {}) { this.run = run; this.skill = skill; this.r = rng(seed); this.vmax = vmax; this.style = style; this.plan = null; this.out = { pedal: 0, brake: 0, lean: 0, jump: false }; for (const k of TRICK_KEYS) this.out[k] = false; }
  think() {
    const { run, out } = this, S = run.sim, T = run.track, v = S.speed; for (const k of TRICK_KEYS) out[k] = false; out.lean = 0;
    let vt = this.vmax; for (const f of T.features) if (f.vmax && S.x > f.x0 - 28 && S.x < (f.lipX ?? f.x0)) vt = Math.min(vt, f.vmax); let vn = 0; for (const f of T.features) if (f.vmin && S.x > f.x0 - 60 && S.x < (f.lipX ?? f.x0)) vn = Math.max(vn, f.vmin); void vn;
    out.pedal = v < vt - 0.3 ? 1 : 0; out.brake = v > vt + 1 ? 1 : 0; out.jump = false;
    if (S.grounded) {
      this.plan = null;
      if (this.skill > 0) { const m = this.nextLip(S.x); if (m && m.x - S.x < v * 0.45 && m.x - S.x > v * 0.045) out.jump = true; }
    } else if (this.skill > 0 && S.landPred) {
      const t = S.landPred.t + S.airTime;
      if (!this.plan && S.airTime > 0.10) this.plan = this.choose(t); const p = this.plan;
      if (p) { if (p.flip && S.airTime < p.until) out.lean = p.flip; for (const q of p.keys) if (S.airTime > q.at && S.airTime < q.at + q.len) out[q.k] = true; }
    }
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

// Rides a whole track and reports; used by the tests and the balancing tool.
export function simulate(track, { skill = 0, seed = 1, stats, assist = 1, limit = 400, vmax, onFrame, Run } = {}) {
  const run = new Run(track, { stats, assist }), ap = new Autopilot(run, { skill, seed, vmax }), log = []; for (let i = 0; i < 40; i++) run.update(1 / 60, ap.out); run.go(); let t = 0;
  while (run.state !== 'finish' && t < limit) { run.update(1 / 60, ap.think()); t += 1 / 60; onFrame?.(run, t); for (const e of run.drain()) { if (e.type === 'crash') log.push({ crash: e.reason, x: +e.x.toFixed(1), v: +e.speed.toFixed(1), t: +t.toFixed(1), info: e.info ? { a: +(e.info.angle * 57.3).toFixed(0), vn: +e.info.vn.toFixed(1), air: +e.info.air.toFixed(2) } : undefined }); else if (e.type === 'scored' && e.points) log.push({ trick: e.name, p: e.points, g: e.grade, air: +e.air.toFixed(2), dist: +e.dist.toFixed(1), x: +run.sim.x.toFixed(0) }); else if (e.type === 'bonus') log.push({ bonus: e.name, p: e.points }); } }
  return { finished: run.state === 'finish', result: run.result(), log, run };
}
