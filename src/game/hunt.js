// Neighbours who have had enough of bicycles: a dayı on his stool (or a dog) who runs after the rider and throws his slippers, and a teyze at her door
// who throws hers from the front. Pure logic: run.hunter, run.folk and run.shots say what to draw, events say what to hear and read.
// Nobody is hurt: a slipper costs speed and flow, being caught costs a few gears and half of the speed. Steering or jumping out of the way pays.
//
// The distance is what the rider makes of it (`_lead`): whoever pushes on pulls away, whoever lets it roll is caught up with, and in the middle the hunter has one spurt in him, so that he is close behind everybody once.
// Before he catches anybody he stretches out his hand (`_hand`, event 'near', about a second): pushing on, a jump or a swerve is a way out ('slip'), nothing at all is not. With full help he only follows, and catches who stands.
import { clamp } from '../core/math.js';

const SELF = { dayi: 0.46, kopek: 0.36 };      // half the width that somebody needs beside a ramp
const BEHIND = 2.3, FLY = 0.8, STEP = 0.75, HAND = 0.62;                                       // seconds a slipper is in the air; metres that are enough to dodge it; seconds until it leaves the hand (render/folk.js)
// lead: metres behind the middle of the bike, at the beginning and at most; push, roll, brake, spurt: how much it changes with every metre of the trail (so it is the same on slow and on fast ones); take: gears it costs
const WAYS = { dayi: { lead: 3.8, most: 4.4, push: 0.10, roll: 0.105, brake: 0.24, spurt: 0.22, take: 8 }, kopek: { lead: 3.6, most: 4.6, push: 0.11, roll: 0.115, brake: 0.26, spurt: 0.24, take: 5 } };
const REACH = 1.8, HOLD = 1.45, GRAB = 1.35, FIGHT = 0.5, SWERVE = 1.2, TUG = 0.95, HIGH = 1.5;      // metres from which his hand gets there; how far behind he runs then; seconds until it closes; seconds of pushing that shake it off (a nudge of the thumb is not enough); metres to the side that do; seconds he hangs on to the bike; from so far below (the rider is on a roof or a rock) he does not get at him
export class Hunt {
  constructor(run) { this.run = run; this.reset(); }
  reset() { const T = this.run.track; this.things = (T.smash || []).filter((o) => o.h < 0.5).map((o) => ({ x0: o.x - 0.45, x1: o.x + 0.45, z0: (o.z || 0) - 0.45, z1: (o.z || 0) + 0.45 })); this.h = null; this.next = 0; this.shots = []; this.id = 0; this.folk = (T.people || []).map((p, i) => ({ ...p, id: i, y: T.street(p.x) + p.dy, mode: 'idle', t: 0, done: false })); this.lost = 0; }
  say(what, o) { this.run.events.push({ type: 'folk', what, ...o }); }
  // off: nobody is annoyed today (Serbest Sürüş)
  update(dt) {
    if (this.off) return; const R = this.run, S = R.sim, T = R.track, L = T.hunts || [], x = S.x, v = S.speed, down = R.state === 'crash';
    if (!this.h) { while (this.next < L.length && L[this.next].x1 < x) this.next++; const d = L[this.next]; if (d && x > d.x - 45 && x < d.x + 6) this.h = { kind: d.kind, def: d, x: d.x, y: T.drive(d.x), z: d.z, v: 0, mode: 'sit', t: 0, shot: 1.6, shout: 0.2, time: 0 }; }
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
      h.time += dt; const near = this._lead(h, dt, v, down, S); want = clamp(vr + (d - near) * (R.free ? 2.2 : 1.5), 0, v < 5 ? 9 : R.free ? 17 : 15); if (d > 26) h.x = x - 26;
      // the ride is over: he comes up to whoever lies there, catches his breath, and that is it (he shouted for ever, and the music of the chase went on over the last screen)
      if (R.over && (!down || d < near + 0.5 || (h.late = (h.late || 0) + dt) > 2.5)) { h.reach = h.wait = 0; this._go(h, 'stop'); return; }
      if (h.mode === 'throw' && h.t > 1.1) this._go(h, 'run'); if ((h.shout -= dt) < 0 && !h.reach) { h.shout = 2.6 + (h.time * 7 % 1.4); this.say('shout', at); }
      if (h.kind === 'dayi' && !h.reach && (h.shot -= dt) < 0 && !down && d < 12 && v > 4) { h.shot = 3.4; this._go(h, 'throw'); h.wait = HAND; }
      if (h.wait > 0 && (h.wait -= dt) <= 0) this._throw(h.kind, h.x + 0.4, h.y + 1.6, h.z, FLY, true);
      if (R.free ? this._hand(h, dt, d, down, S, at) : d < 1.25 && v < 4.5 && !down && h.time > 1.5 && S.rw.y - h.y < HIGH) this._catch(h, at);
      else if (x > Math.min(h.def.x1, T.finishX - 1.5) && !h.reach) { this._go(h, h.kind === 'dayi' ? (this.next % 2 ? 'trip' : 'stop') : 'stop'); R.tricks.bonus(h.kind === 'dayi' ? 'Dayıdan kaçtın' : 'Köpekten kaçtın', h.hits ? 600 : 1000); this.say('escape', { ...at, close: !!h.slips || h.close < 2.1 }); }
    } else if (h.mode === 'catch') {                                // both hands on the bike, heels in the ground: it pulls him along and loses half of its speed
      if (R.free && h.t < TUG && !down && d < 3) { S._scale(1 - 0.72 * dt); want = vr + (d - 1.2) * 6; h.gx = S.rw.x - 0.12; h.gy = S.rw.y + 0.42; h.gz = R.z; h.z += clamp(R.z + (h.right ? 0.72 : -0.72) - h.z, -4 * dt, 4 * dt); } else h.gx = undefined; if (h.t > 1.2) this._go(h, 'stop'); }
    if (h.mode === 'trip') want = Math.max(0, h.v - 9 * dt); h.v += clamp(want - h.v, -(h.mode === 'run' ? 14 : 20) * dt, 16 * dt); h.x += h.v * dt; if ((h.mode === 'run' || h.mode === 'throw') && h.x > x - 0.9) { h.x = Math.max(x - 0.9, h.x - 6 * dt); h.v = Math.min(h.v, vr); }              // never past the back wheel
    const g = T.drive(h.x), lift = Math.max(0, g - h.y); h.y = lift > 0 ? h.y + lift * Math.min(1, dt * 16) : Math.max(g, h.y - (3 + (h.y - g) * 7) * dt);
    // sideways: beside the rider, but round what stands in the street (he does not ride over ramps and does not run through a stump or a crate); also while he runs out
    const goes = h.mode === 'run' || h.mode === 'throw' || (h.mode === 'start' && h.t > 0.2); if (goes || ((h.mode === 'stop' || h.mode === 'trip') && h.v > 1)) {
      let side = h.z; if (goes) { const by = h.reach ? 0.9 : 1.3; side = R.z > (h.right ? -2.0 : -2.7) ? R.z - by : R.z + by; h.right = side > R.z; side = T.mid(h.x, clamp(side, -4, 1.4), h.v); } h.z += clamp(T.round(h.x, side, h.z, h.v, SELF[h.kind] || 0.4, this.things) - h.z, -2.4 * dt, 2.4 * dt);
    }
    if (d > 30 && h.mode !== 'sit') { this.h = null; this.next++; }
  }
  // How far behind the bike he wants to be now
  _lead(h, dt, v, down, S) {
    const R = this.run, K = WAYS[h.kind] || WAYS.dayi; if (!R.free) return v < 4.5 ? 1.05 : BEHIND + 0.6 * Math.sin(h.time * 0.9 - 0.8);              // behind the back wheel and a little to the side, now nearer, now further
    h.lead ??= K.lead; if (down) return (h.lead = 2.6); if (h.reach) return HOLD; const m = Math.max(v, 6) * dt, u = (S.x - h.def.x) / (h.def.x1 - h.def.x), on = S.input.pedal > 1 || R.tricks.crazy > 0;
    const w = on ? K.push : S.airTime > 0.2 ? 0.05 : S.input.brake > 0.3 || v < 5 ? -K.brake : -K.roll; h.lead = clamp(h.lead + (w - (u > 0.34 && u < 0.62 ? K.spurt : 0)) * m, HOLD, K.most); if (h.time > 1.2) h.close = Math.min(h.close ?? 9, S.x - h.x); return h.lead;
  }
  // His hand is at the saddle. → true: he has him
  _hand(h, dt, d, down, S, at) {
    const R = this.run; if (down) { h.reach = 0; return false; } if (!h.reach) { if (d > REACH || h.lead > REACH || h.mode !== 'run' || h.time < 1 || h.time < (h.rest || 0) || !S.grounded || S.rw.y - h.y > HIGH || S.x + S.speed * (GRAB + TUG / 2) > h.def.x1) return false;      // (not so late that it would end on the next ramp)
       h.reach = 1e-3; h.fight = 0; h.rz = R.z; this.say('near', at); return false; }
    // (the thumb counts, not the pedals: over a wave they do nothing. And while the bike flies the hand waits as well)
    if (S.rw.y - h.y > HIGH) { h.reach = 0; return false; } if (S.grounded) h.reach += dt; if (S.input.pedal > 1 || R.iy > 0.3) h.fight += dt; if (h.fight < FIGHT && !(R.jumped && S.airTime > 0.1) && Math.abs(R.z - h.rz) < SWERVE) return h.reach > GRAB;
    h.reach = 0; h.rest = h.time + 1.6; h.lead = 3.4; h.v = Math.max(0, h.v - 4); h.slips = (h.slips || 0) + 1; R.tricks.bonus('Son anda', 300); this.say('slip', at); return false;
  }
  _catch(h, at) { const R = this.run, n = clamp(R.got, 0, R.free ? (WAYS[h.kind] || WAYS.dayi).take : 5); h.reach = 0; this._go(h, 'catch'); this.lost += n; R.tricks.flow *= 0.5; this.say('caught', { ...at, lost: n }); }
  _throw(by, x, y, z, T, behind = false) { const R = this.run, S = R.sim; this.shots.push({ id: this.id++, kind: 'terlik', by, from: by, x, y, z, a: 0, x0: x - S.x, y0: y, z0: z, z1: R.z + R.vz * T * 0.55, t: 0, T, behind }); this.say('throw', { kind: by, x, y, z }); }
  // A slipper flies in the rider's own frame, so that it always arrives after T seconds; where to is settled at the throw
  _fly(dt) {
    const R = this.run, S = R.sim; for (let i = this.shots.length - 1; i >= 0; i--) {
      const s = this.shots[i]; s.t += dt; const k = s.t / s.T; s.a += dt * 17;
      if (k < 1) { const y1 = R.track.drive(S.x) + 1.35; s.x = S.x + s.x0 * (1 - k); s.y = s.y0 + (y1 - s.y0) * k + Math.sin(k * Math.PI) * 0.7; s.z = s.z0 + (s.z1 - s.z0) * k; if (k > 0.35) s.warned = true; continue; }
      if (!s.over) { s.over = true; const at = { kind: s.by, x: s.x, y: s.y, z: s.z }; s.vx = s.behind ? S.speed + 3 : -3; s.vy = 1;
        if (R.state === 'ride') { const off = Math.abs(s.z1 - R.z) > STEP || S.y - R.track.drive(S.x) > 1.9; if (off) { R.tricks.bonus('Terlikten kaçtın', 200); this.say('miss', at); } else { S._scale(0.8); if (s.behind && this.h) { this.h.hits = (this.h.hits || 0) + 1; if (this.h.lead) this.h.lead = Math.max(HOLD, this.h.lead - 0.9); } R.tricks.flow *= 0.7; s.vx = S.speed * 0.4; s.vy = 3.5; this.say('hit', at); } } }
      s.x += s.vx * dt; s.vy -= 10 * dt; s.y += s.vy * dt; const g = R.track.drive(s.x) + 0.05; if (s.y < g) { s.y = g; s.vy *= -0.3; s.vx *= 0.6; s.a = Math.round(s.a / Math.PI) * Math.PI; } if (s.t > s.T + 1.6) this.shots.splice(i, 1);
    }
  }
}
