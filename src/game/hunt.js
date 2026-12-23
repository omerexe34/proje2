// Neighbours who have had enough of bicycles: a dayı on his stool (or a dog) who runs after the rider and throws his slippers, and a teyze at her door
// who throws hers from the front. Pure logic: run.hunter, run.folk and run.shots say what to draw, events say what to hear and read.
// Nobody is hurt: a slipper costs speed and flow, being caught costs a few gears. Steering or jumping out of the way pays.
import { clamp } from '../core/math.js';

const SELF = { dayi: 0.46, kopek: 0.36 };      // half the width that somebody needs beside a ramp
const BEHIND = 2.3, FLY = 0.8, STEP = 0.75, HAND = 0.62;                                       // seconds a slipper is in the air; metres that are enough to dodge it; seconds until it leaves the hand (render/folk.js)
export class Hunt {
  constructor(run) { this.run = run; this.reset(); }
  reset() { const T = this.run.track; this.h = null; this.next = 0; this.shots = []; this.id = 0; this.folk = (T.people || []).map((p, i) => ({ ...p, id: i, y: T.street(p.x) + p.dy, mode: 'idle', t: 0, done: false })); this.lost = 0; }
  say(what, o) { this.run.events.push({ type: 'folk', what, ...o }); }
  // off: nobody is annoyed today (Serbest Sürüş)
  update(dt) {
    if (this.off) return; const R = this.run, S = R.sim, T = R.track, L = T.hunts || [], x = S.x, v = S.speed, down = R.state === 'crash';
    if (!this.h) { while (this.next < L.length && L[this.next].x1 < x) this.next++; const d = L[this.next]; if (d && x > d.x - 45 && x < d.x + 6) this.h = { kind: d.kind, def: d, x: d.x, y: T.street(d.x), z: d.z, v: 0, mode: 'sit', t: 0, shot: 1.6, shout: 0.2, time: 0 }; }
    const h = this.h; if (h) this._hunter(h, dt, x, v, down, S);
    for (const p of this.folk) {
      if (p.x < x - 14 || p.x > x + 60) continue; p.t += dt; const d = p.x - x;
      if (!p.done && !down && d > 3 && d < v * (FLY + HAND + 0.15) + 5 && v > 4) { p.done = true; p.mode = 'throw'; p.t = 0; this.say('shout', { kind: p.kind, x: p.x, y: p.y, z: p.z }); p.wait = HAND; }
      if (p.wait > 0 && (p.wait -= dt) <= 0) this._throw(p.kind, p.x, p.y + 1.5, p.z, Math.max(0.35, Math.min(FLY, (p.x - x) / (v + 1))));
      if (p.mode === 'throw' && p.t > 1.15) { p.mode = 'fist'; p.t = 0; }
    }
    this._fly(dt);
  }
  _go(h, mode) { h.mode = mode; h.t = 0; }
  _hunter(h, dt, x, v, down, S) {
    const R = this.run, T = R.track, d = x - h.x, vr = down ? 0 : v, at = { kind: h.kind, x: h.x, y: h.y, z: h.z }; h.t += dt; let want = 0;
    if (h.mode === 'sit') { if (d > -15) { this._go(h, 'start'); this.say('start', at); } }
    else if (h.mode === 'start') { if (h.t > 0.45 && d > 1) { this._go(h, 'run'); h.v = Math.min(v, 8); } }              // on his feet, fist up; he runs only when the bike is past him: he always comes from behind
    else if (h.mode === 'run' || h.mode === 'throw') {
      h.time += dt; const near = v < 4.5 ? 1.05 : BEHIND + 0.6 * Math.sin(h.time * 0.9 - 0.8);              // behind the back wheel and a little to the side, now nearer, now further
      want = clamp(vr + (d - near) * 1.5, 0, v < 5 ? 9 : 15); if (d > 26) h.x = x - 26;
      if (h.mode === 'throw' && h.t > 1.1) this._go(h, 'run'); if ((h.shout -= dt) < 0) { h.shout = 2.6 + (h.time * 7 % 1.4); this.say('shout', at); }
      if (h.kind === 'dayi' && (h.shot -= dt) < 0 && !down && d < 12 && v > 4) { h.shot = 3.4; this._go(h, 'throw'); h.wait = HAND; }
      if (h.wait > 0 && (h.wait -= dt) <= 0) this._throw(h.kind, h.x + 0.4, h.y + 1.6, h.z, FLY, true);
      if (d < 1.25 && v < 4.5 && !down && h.time > 1.5) { this._go(h, 'catch'); const n = Math.min(5, R.got); this.lost += Math.max(0, n); R.tricks.flow *= 0.5; this.say('caught', { ...at, lost: Math.max(0, n) }); }
      else if (x > h.def.x1) { this._go(h, h.kind === 'dayi' ? (this.next % 2 ? 'trip' : 'stop') : 'stop'); R.tricks.bonus(h.kind === 'dayi' ? 'Dayıdan kaçtın' : 'Köpekten kaçtın', 1000); this.say('escape', at); }
    } else if (h.mode === 'catch') { if (h.t > 1.2) { this._go(h, 'stop'); } }
    if (h.mode === 'trip') want = Math.max(0, h.v - 9 * dt); h.v += clamp(want - h.v, -(h.mode === 'run' ? 14 : 20) * dt, 16 * dt); h.x += h.v * dt; if ((h.mode === 'run' || h.mode === 'throw') && h.x > x - 0.9) { h.x = Math.max(x - 0.9, h.x - 6 * dt); h.v = Math.min(h.v, vr); }              // never past the back wheel
    const g = T.street(h.x), lift = Math.max(0, g - h.y); h.y = lift > 0 ? h.y + lift * Math.min(1, dt * 16) : Math.max(g, h.y - (3 + (h.y - g) * 7) * dt);
    // sideways: beside the rider, but round what stands in the street (he does not ride over ramps); also while he runs out
    const goes = h.mode === 'run' || h.mode === 'throw' || (h.mode === 'start' && h.t > 0.2); if (goes || ((h.mode === 'stop' || h.mode === 'trip') && h.v > 1)) {
      let side = h.z; if (goes) { side = R.z > (h.right ? -2.0 : -2.7) ? R.z - 1.3 : R.z + 1.3; h.right = side > R.z; side = clamp(side, -4, 1.4); } h.z += clamp(T.round(h.x, side, h.z, h.v, SELF[h.kind] || 0.4) - h.z, -2.4 * dt, 2.4 * dt);
    }
    if (d > 30 && h.mode !== 'sit') { this.h = null; this.next++; }
  }
  _throw(by, x, y, z, T, behind = false) { const R = this.run, S = R.sim; this.shots.push({ id: this.id++, kind: 'terlik', by, from: by, x, y, z, a: 0, x0: x - S.x, y0: y, z0: z, z1: R.z + R.vz * T * 0.55, t: 0, T, behind }); this.say('throw', { kind: by, x, y, z }); }
  // A slipper flies in the rider's own frame, so that it always arrives after T seconds; where to is settled at the throw
  _fly(dt) {
    const R = this.run, S = R.sim; for (let i = this.shots.length - 1; i >= 0; i--) {
      const s = this.shots[i]; s.t += dt; const k = s.t / s.T; s.a += dt * 17;
      if (k < 1) { const y1 = R.track.street(S.x) + 1.35; s.x = S.x + s.x0 * (1 - k); s.y = s.y0 + (y1 - s.y0) * k + Math.sin(k * Math.PI) * 0.7; s.z = s.z0 + (s.z1 - s.z0) * k; if (k > 0.35) s.warned = true; continue; }
      if (!s.over) { s.over = true; const at = { kind: s.by, x: s.x, y: s.y, z: s.z }; s.vx = s.behind ? S.speed + 3 : -3; s.vy = 1;
        if (R.state === 'ride') { const off = Math.abs(s.z1 - R.z) > STEP || S.y - R.track.street(S.x) > 1.9; if (off) { R.tricks.bonus('Terlikten kaçtın', 200); this.say('miss', at); } else { S._scale(0.8); R.tricks.flow *= 0.7; s.vx = S.speed * 0.4; s.vy = 3.5; this.say('hit', at); } } }
      s.x += s.vx * dt; s.vy -= 10 * dt; s.y += s.vy * dt; const g = R.track.street(s.x) + 0.05; if (s.y < g) { s.y = g; s.vy *= -0.3; s.vx *= 0.6; s.a = Math.round(s.a / Math.PI) * Math.PI; } if (s.t > s.T + 1.6) this.shots.splice(i, 1);
    }
  }
}
