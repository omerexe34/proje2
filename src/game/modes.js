// The ways to play. All of them use the same trails; a mode sets up the ride, listens to its events, fills the display and says when it is over.
// Pure logic, no drawing and no page. The game calls, in this order: begin(run) for every new ride, on(event) for every event, update(dt) after every
// step of the ride, hud(h) for the display, end(result) once when the ride is over; `over` means that the ride has ended without a finish line.
//   race   the trail with its three stars             free   no clock, no end, everything can be tried again
//   last   one life, no end, always faster             chase  the dayı on his moped gets nearer
//   duel   against another rider down to the finish    tour   all trails one after the other with three lives (tour.js)
//   day    the trail of the day: chosen by the date, with one thing that is different (goals.js, RULES)
import { Run } from './run.js';
import { Autopilot } from './autopilot.js';
import { Hazards } from './hazards.js';
import { clamp, lerp } from '../core/math.js';

// open: every trail can be ridden, also those that still wait for their stars. kits: models that this way of playing needs besides those of the trail
export const MODES = [
  { id: 'race', name: 'Yarış', icon: 'flag', line: 'Üç yıldız topla, yeni parkur aç' },
  { id: 'day', name: 'Günün Parkuru', icon: 'day', line: 'Her gün başka bir parkur, başka bir kural', open: true, kits: ['play'] },
  { id: 'free', name: 'Serbest', icon: 'loop', line: 'Süre yok, bitiş yok. Kilitli parkurlar da açık', open: true, loop: true, kits: ['play'] },
  { id: 'last', name: 'Ölene Kadar', icon: 'skull', line: 'Tek can. Her turda daha hızlı', loop: true, kits: ['play'] },
  { id: 'chase', name: 'Dayıdan Kaç', icon: 'moped', line: 'Mobiletle peşinde. Hareket yap, arayı aç', loop: true, kits: ['play'] },
  { id: 'duel', name: 'Düello', icon: 'duel', line: 'Aşağı ilk inen kazanır' },
  { id: 'tour', name: 'Türkiye Turu', icon: 'map', line: 'Üç can, bütün parkurlar art arda' },
];
export const modeById = (id) => MODES.find((m) => m.id === id) || MODES[0];
export function makeMode(id, o) { return new ({ race: Race, day: Day, free: Free, last: Last, chase: Chase, duel: Duel }[id] || Race)(modeById(id), o); }

// o: { level: id of the trail, wild: true on the mountain, best: record of this way of playing on this trail, seed, opt: what the player has chosen (save.d.modes.opt) }
class Race {
  constructor(def, o = {}) { this.def = def; this.o = o; this.best = o.best || null; this.over = false; }
  get id() { return this.def.id; } get loop() { return !!this.def.loop; }
  get pace() { return 1; } get hard() { return 0; }
  begin(run) { this.run = run; this.over = false; this.news = false; }
  on() {} update() {} hud() {}
  end(r) { return r; }
  // What is kept as the record: better(new, old)
  record() { return null; }
}

// Everything else shares the round trip through the tunnel, the obstacles and the growing speed
class Endless extends Race {
  begin(run) { super.begin(run); this.base = { ...run.base }; const Z = this._deal(); run.hazards = this.hazards = Z ? new Hazards(run, { place: this.o.wild ? 'wild' : 'town', seed: this.o.seed || 1, ...Z }) : null; this.hazards?.deal(0); this._gears(); }
  _deal() { return {}; }
  // The gears of the trail plus the lines that show the free side beside the obstacles
  _gears() {
    const T = this.run.track, own = T.own || (T.own = T.gears), more = this.hazards?.gears || [], H = this.hazards?.list.filter((o) => o.K.hard && !o.K.roll) || [], L = own.filter((g) => !H.some((o) => Math.abs(o.x - g.x) < 1.2 && Math.abs((g.z || 0) - o.z) < o.K.half + 0.5 && g.y < o.y + 2.2));
    T.gears = L.concat(more).sort((a, b) => a.x - b.x).map((g, id) => ({ ...g, id })); this.run._gi = 0; if (!this.run.free) { this.run.taken = new Set(T.gears.filter((g) => g.side).map((g) => g.id)); this.run.held0 = this.run.taken.size; }
  }
  on(e) { if (e.type === 'lap') this._next(e.lap); }
  // A new round: new obstacles, and faster than before
  _next(lap) { const k = this.speed(lap), B = this.run.base; B.topSpeed = this.base.topSpeed * k; B.power = this.base.power * k; this.run.sim.hard = this.tough(lap); this.hazards?.deal(lap); this._gears(); }
  speed(lap) { return 1 + 0.42 * (1 - Math.exp(-lap / 5)); }
  tough(lap) { return Math.min(4, lap * 0.7); }
  update(dt) { this.hazards?.update(dt); }
}

// Down to the finish as in the race, but one thing is different today. o.day: { level, rule }
export class Day extends Endless {
  get rule() { return this.o.day?.rule || 'fast'; }
  _deal() { return this.rule === 'busy' ? { most: 13 } : null; }
  begin(run) {
    super.begin(run); const R = this.rule, B = run.base; if (R === 'fast') { B.topSpeed *= 1.2; B.power *= 1.45; } else if (R === 'moon') run.sim.gravity = 6.2; else if (R === 'flow') run.tricks.rich = 2.4; else if (R === 'busy') { this.hazards.deal(4); this._gears(); }
  }
  end(r) { return { ...r, gears: this.rule === 'gold' ? r.gears * 2 : r.gears }; }
}

// One life. The metres count; a flag stands where the last record ended
export class Last extends Endless {
  // One thing in the first round only bursts and does not end the ride: the hand has to find the brake first
  _deal() { return { luck: 1 }; }
  // Every round is clearly faster than the one before, and brings something new (hazards.js deals it)
  speed(lap) { return 1 + 0.5 * (1 - Math.exp(-lap / 3)); }
  // What is new in this round is read under the arch: only what really stands there, and every kind once
  _next(lap) { super._next(lap); const L = this.hazards.list, new_ = { 'Alçak engelden atla': L.some((o) => o.K.low), 'Varil geliyor': L.some((o) => o.kind === 'barrel'), 'Engeller peş peşe': this.hazards.twice }; this.word = Object.keys(new_).find((k) => new_[k] && !this.told.has(k)) || ''; if (this.word) this.told.add(this.word); }
  fresh() { return this.word ? `Daha hızlı! ${this.word}` : ''; }
  begin(run) { this.told = new Set(); this.word = ''; super.begin(run); this.mark = this.best?.metres > 80 ? this.best.metres : 0; this.passed = false; }
  on(e) { super.on(e); if (e.type === 'crash' && !this.over) { this.over = true; this.run.over = true; } }
  update(dt) { super.update(dt); if (this.mark && !this.passed && this.run.metres > this.mark) { this.passed = true; this.run.events.push({ type: 'record', metres: this.mark, x: this.run.sim.x }); } }
  // Place of the flag on the trail in this round, or null
  get flag() { if (!this.mark || this.passed) return null; const L = this.run.loop, x = this.mark + this.run.track.startX - this.run.lap * L.round; return x < L.at && x > this.run.track.startX ? x : null; }
  hud(h) { h.metres = this.run.metres; h.mark = this.passed ? 0 : this.mark; h.lap = this.run.lap + 1; }
  end(r) { this.news = !this.best || Math.floor(r.metres) > this.best.metres; return r; }
  record(r) { const b = this.best || {}; return { metres: Math.max(b.metres || 0, Math.floor(r.metres)), score: Math.max(b.score || 0, r.score), runs: (b.runs || 0) + 1 }; }
}

// The dayı has got himself a moped. Everything that goes well takes the rider further away from him, every fall and every stop brings him nearer
// FAR: metres he falls back at most. BASE, LATE: m/s at the start, and what he gains with every minute. PULL: … and with every metre beyond REST (far behind he hurries, close behind he saves the engine).
// GAS: every so many seconds he opens the throttle and comes close to everybody, then the old engine coughs and he falls back: the distance breathes. LAZY: seconds without a push on the pedals until he sees that somebody is tired
const FAR = 45, BASE = 12.4, LATE = 1.4, PULL = 0.1, REST = 16, GAS = 26, LAZY = 5;
export class Chase extends Endless {
  _deal() { return { most: 9, soft: true }; }
  begin(run) { super.begin(run); run.hunt.off = true; run.hunt.reset(); this.gap = 26; this.v = 6; this.lazy = 0; this.near = 0; this.caught = false; this.C = null; run.halt = null; this.say = 3; this.clock = 0; this.falls = 0; this.shot = 5; this.H = { kind: 'dayi', x: 0, y: 0, z: 0, v: 0, mode: 'ride', t: 0, steer: 0, slope: 0 }; }
  on(e) {
    super.on(e); if (this.caught) { const C = this.C; if (e.type === 'lap' && C) { C.x0 += e.dx; C.x1 += e.dx; this.H.x += e.dx; } return; } const p = this.gap; switch (e.type) {
      case 'gear': this.gap += 0.45; break; case 'smash': this.gap += 1.5; break; case 'transfer': this.gap += 5; break; case 'crazy': this.gap += 7; break; case 'land': if (e.scored?.points) this.gap += clamp(e.scored.points / 500 / this.run.tricks.worth, 0.5, 7); break;
      case 'hazard': if (e.what === 'treat') this.gap += 1; else if (e.what === 'near') this.gap += 1.5; break; case 'crash': this.falls++; break;
    }
    this.gap = Math.min(FAR, this.gap); if (this.gap - p >= 1) this.won = (this.won || 0) + this.gap - p;
  }
  // How fast he drives. A rider is worth about 12 m/s to him when he only rolls, 15 to 17 with gears, tricks and pedals (tools/try/fair.mjs), so everybody can stay ahead for some minutes and nobody for ever
  get tired() { return clamp((this.lazy - LAZY) * 0.16, 0, 4); }
  get drive() {
    const g = this.gap, tired = this.tired, u = (this.clock + GAS - 17) % GAS, gas = u < 6 ? 4.5 * clamp((g - 5) / 9, 0, 1) : u < 11 ? -1.8 : 0; return BASE - 2.4 * Math.exp(-this.clock / 14) + LATE * this.clock / 60 + PULL * (g - REST) * (g < REST ? Math.max(0, 1 - tired) : 1) + gas + tired;      // (the engine is cold at first)
  }
  update(dt) {
    super.update(dt); const R = this.run, S = R.sim; if (this.caught) return this._stand(dt); if (this.over || (R.state !== 'ride' && R.state !== 'crash')) return; const u0 = (this.clock + GAS - 17) % GAS; this.clock += dt; if ((this.clock + GAS - 17) % GAS < u0) this.say = 0; const v = R.state === 'ride' ? Math.max(0, S.ch.vx) : 0; this.lazy = S.input.pedal > 1 || !S.grounded || R.state !== 'ride' || R.tricks.crazy > 0 || (!R.free && !(R.idle > 1)) ? (S.input.pedal > 1 || R.state !== 'ride' || !R.free ? 0 : this.lazy) : this.lazy + dt;
    this.v += ((R.state === 'crash' ? 8 : this.drive) - this.v) * Math.min(1, dt * (R.state === 'crash' ? 3 : 0.9));      // (whoever has fallen gets a moment: he slows down to have a look)
   
    this.gap = Math.min(FAR, this.gap + (v - this.v * (this.gap < 6 && this.tired < 1 ? 0.93 : 1)) * dt); this.near = this.gap < 2.4 ? this.near + dt : Math.max(0, this.near - dt * 1.5);
    if ((this.say -= dt) < 0 && this.gap < 16) { this.say = 3.2 + (this.clock * 7 % 2); R.events.push({ type: 'folk', what: this.gap < 7 ? 'near' : 'shout', kind: 'dayi', moped: true, x: S.x - 2, y: S.y, z: R.z - 1.4 }); }
    if (this.gap <= 0 || this.near > 2.6) { this.gap = Math.max(0, this.gap); this.over = this.caught = true; R.over = true; R.events.push({ type: 'caught', x: S.x, y: S.y, z: R.z }); }
    this._place(dt);
  }
  // Where he is to be drawn: in the track of the bike, a little to the left when he is close. Further back than the camera he is only in the mirror
  _place(dt) {
    const R = this.run, S = R.sim, T = R.track, h = this.H, x = Math.min(S.x, S.rw.x) - 1.15 - this.gap, f = !R.hunt.h; h.t += dt; h.v = this.v; h.x = x; const y0 = T.drive(x - 0.5), y1 = T.drive(x + 0.64), y = y0 + (y1 - y0) * 0.44, fly = !f && h.y - y > 0.5, a = fly ? Math.max(-0.55, Math.atan2(h.vy || 0, Math.max(6, this.v))) : clamp(Math.atan2(y1 - y0, 1.14), -0.9, 0.7), z = T.round(x + 0.1, T.mid(x, clamp(R.z - (this.gap < 5 ? 0.75 : 0.35), -3.2, 1.3), this.v), f ? R.z : h.z, this.v, 0.5, this._ways());      // (never through a ramp or a crate: round it, as he would have to)
    // (over the edge of a roof he falls like a bike, and the street does not pull him down)
    if (fly) { h.vy = Math.min(h.vy || 0, 0.5) - 20 * dt; h.y = Math.max(y, h.y + h.vy * dt); } else { h.vy = 0; h.y = f || y > h.y + 0.5 ? y : Math.max(y, h.y - (4 + (h.y - y) * 8) * dt); }
    h.slope = f ? a : h.slope + (a - h.slope) * Math.min(1, dt * 9); const vz = f ? 0 : clamp((z - h.z) * 3, -2.6, 2.6); h.z = f ? z : h.z + vz * dt; h.steer += (vz - h.steer) * Math.min(1, dt * 6); h.pitch = h.slope; h.yaw = -Math.atan2(h.steer, Math.max(5, h.v)) * 0.8; h.lean = clamp(h.steer * 0.13 + 0.02 * Math.sin(h.t * 3.1), -0.4, 0.4); h.spin = (h.spin || 0) + h.v * dt / 0.28; R.hunt.h = h; h.gap = this.gap;
  }
  // He has him: past the bike on its free side and across in front of it, one foot on the ground (folk.js `scold`). The bike brakes meanwhile, its rider puts a foot down and hangs his head.
  // Who is still flying lands first; who has fallen is waited for until he lies still, then the moped stops behind him
  _stand(dt) {
    const R = this.run, S = R.sim, T = R.track, h = this.H, down = R.state === 'crash', lies = down && R.ragdoll.active, K = lies ? R.ragdoll.p[0] : S, zr = lies ? K.z : R.z; let C = this.C; if (!C && (this.late = (this.late || 0) + dt) < 2 && (down ? R.crashT < 0.8 || (lies && R.ragdoll.speed > 1.6) : !S.grounded)) return this._place(dt);
    if (!C) {
      const v = down ? 0 : Math.max(0, S.ch.vx), stop = clamp(v / 10, 0.45, 1.25), z = zr, side = h.z > z + 0.2 ? 1 : -1, end = K.x + v * stop / 2, cam = z > -0.9 ? -1 : 1, things = [...(T.bars || []), ...(this._ways() || []), ...T.sides.filter((d) => d.z1 < 0).map((d) => ({ x0: d.x0, x1: d.x1, z0: -9, z1: d.z1 + 0.08 })), ...(T.holes || []).map((o) => ({ x0: o.x0, x1: o.x1, z0: -9, z1: 9 })) /* (nor in the gap between two roofs) */];
      const free = (x, q, l = 1.05, w = 0.42) => !things.some((b) => x > b.x0 - l && x < b.x1 + l && q > b.z0 - w && q < b.z1 + w), way = (x, q, w) => { for (let p = h.x + 0.8; p < x - 0.5; p += 0.6) if (!free(p, q)) return false; return free(x, q, 1.05, w); };
      // Where he stops: across in front of the wheel, a little to the side where the street leaves room for the camera; if something stands there, beside the rider; if he cannot get past or the rider lies on the ground, behind him,
      // further back when there is a ramp
      const lane = clamp(z + side * 1.2, -3.3, 2.05), past = !down && Math.abs(lane - z) > 0.72, by = clamp(z + side * 1.55, -3.3, 2), front = clamp(z + cam * 0.55, -2.6, 0.5), back = end - (down ? 1.7 : 2.3), wide = z > -1 ? -0.95 : 0.95; let P = null, bk = back;
      // Who has fallen lies there with his bike: round both of them, and across in front of him, so that he looks at him (and at us) while he scolds. Both boxes reach as far as they may still slide
      if (lies) { const J = R.ragdoll.p, B = R.loose, sl = R.ragdoll.speed * 0.5; let ax = 1e9, bx = -1e9, az = 1e9, bz = -1e9; for (const j of J) { ax = Math.min(ax, j.x); bx = Math.max(bx, j.x); az = Math.min(az, j.z); bz = Math.max(bz, j.z); } bx += 0.1 + sl; ax -= 0.1; if (B?.active) things.push({ x0: B.x - 0.9 + Math.min(0, B.vx * 0.4), x1: B.x + 0.9 + Math.max(0, B.vx * 0.4), z0: B.z - 0.8 + Math.min(0, B.vz * 0.4), z1: B.z + 0.8 + Math.max(0, B.vz * 0.4) });
        const b = B?.active ? things[things.length - 1] : null; for (const wide of b ? [false, true] : [false]) for (const q of h.x < ax - 1.6 ? [side, -side] : [side]) { const e = q > 0 ? bz + 0.76 : az - 0.76, l = !wide ? e : q > 0 ? Math.max(e, b.z1 + 0.47) : Math.min(e, b.z0 - 0.47), zz = (wide && b.x1 < bx + 0.2 ? e : l) - q * 0.25; if (P || l > 2.0 || l < -3.25) continue;      // (close by the body, else round the bike as well)
          for (let d = 0.85; d < 2.7 && !P; d += 0.35) if (way(bx + d, l, 0.45) && free(bx + d, zz, 0.75, 0.95)) P = { x: bx + d, z: zz, yaw: q * 1.15, lane: l, q }; } bk = Math.min(back, ax - 1.1); }
      if (lies && K.y < h.y - 1.8) P = { near: true, x: this._firm(h.x + 0.6), z: clamp(h.z, 0, 0.3), yaw: h.z > 0 ? 1.05 : -1.05 };      // (fallen between two roofs: he stops across at the edge and shouts down)
      if (!P && past && way(end + 1, lane) && free(end + 2.4, front, 0.8, 1)) P = { x: end + 2.3, z: front, yaw: side * 1.2 };
      if (!P && past) for (const d of [0.8, -0.7]) if (!P && way(end + d, by, 0.85)) P = { near: true, x: end + d, z: by, yaw: side * 0.7 };
      for (let d = 0; !P && d < 9 && bk - d > h.x + 0.5; d += 0.6) for (const q of [wide, -wide, side * 0.5, -2.8 - z, 1.6 - z]) { const zz = clamp(z + q, -3.2, 1.6); if (!P && way(bk - d, zz, 0.6)) P = { near: true, x: bk - d, z: zz, yaw: Math.sign(q) * 0.34 }; }
      P ||= { near: true, x: this._firm(h.x + 0.6), z: h.z, yaw: 0.2 };
      C = this.C = { t: 0, v, stop, T: Math.max(stop + 0.1, P.q ? 1.35 : 1.1), side, x0: h.x, z0: h.z, v0: Math.max(h.v, v, 5), x1: P.x, z1: P.z, yaw: P.yaw, near: !!P.near, lane: P.lane, vz: 0, said: false }; if (P.q) C.side = P.q; C.y1 = T.drive(C.x1); R.halt = { C, end, down }; this.since = 0;      // (for the camera: camera.js `_caught`)
    }
    C.t += dt; if (!down && (S.grounded || S.airTime < 0.3)) { const want = C.v * clamp(1 - C.t / C.stop, 0, 1); if (S.ch.vx > want + 0.05) R._push(Math.max(-40 * dt, want - S.ch.vx)); }
    if (!C.near && !down && C.t < C.T + 0.2) { const to = S.x + Math.max(0, S.ch.vx) * clamp(C.stop - C.t, 0.08, 1) * 0.5 + 2.3; if (to > C.x1 && this._firm(to) === to) C.x1 = to; }      // (on a steep or rough way the bike rolls further: he stops further down, never in it)
    const u = clamp(C.t / C.T, 0, 1), u2 = u * u, u3 = u2 * u, x = C.x0 + (u3 - 2 * u2 + u) * Math.min(C.v0 * C.T, 2.8 * (C.x1 - C.x0)) + (3 * u2 - 2 * u3) * (C.x1 - C.x0), z0 = zr, rel = x - K.x, e = (a, b, q) => { const t = clamp((q - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
    const by = C.near ? C.z1 : C.lane ?? clamp(z0 + C.side * 1.2, -3.3, 2.05), pass = lerp(C.z0, by, e(0, 0.26, C.t)), z = lerp(pass, C.z1, Math.max(e(1.0, 2.3, rel), e(0.8, 1, u))), vx = dt > 0 ? Math.max(0, (x - h.x) / dt) : 0, vz = dt > 0 ? (z - h.z) / dt : 0; C.vz += (vz - C.vz) * Math.min(1, dt * 12);
    const turn = e(C.lane === undefined ? 0.5 : 0.74, 1, u), yaw = lerp(-Math.atan2(C.vz, Math.max(vx, 2.5)), C.yaw, turn); h.yaw = u < 1 ? (h.yaw || 0) + (yaw - (h.yaw || 0)) * Math.min(1, dt * 14) : h.yaw + (yaw - h.yaw) * Math.min(1, dt * 5); h.x = x; h.z = z; h.v = vx; h.t += dt; h.spin = (h.spin || 0) + vx * dt / 0.28; h.gap = 0;
    const c = Math.cos(h.yaw), y0 = T.drive(x - 0.5 * c), y1 = T.drive(x + 0.64 * c), y = y0 + (y1 - y0) * 0.44; h.y = Math.max(y, h.y - (4 + (h.y - y) * 8) * dt); h.pitch = h.slope = (h.slope || 0) + (Math.atan2(y1 - y0, 1.14) - (h.slope || 0)) * Math.min(1, dt * 12);
    const k = h.halt = e(C.T - 0.22, C.T + 0.28, C.t); h.steer = lerp(C.vz, -C.yaw * 1.4, turn); h.lean = lerp(clamp(C.vz * 0.13, -0.4, 0.4), (h.look ?? -C.yaw) < 0 ? 0.07 : -0.07, turn); h.step = clamp(T.drive(x - 0.42 * Math.abs(Math.sin(h.yaw))) - h.y, -0.3, 0.3); if (k > 0) { h.since = this.since += dt; let a = Math.atan2(-(z0 - z), K.x - x) - h.yaw; a = Math.atan2(Math.sin(a), Math.cos(a)); h.look = a; }
    if (!C.said && C.t > C.T - 0.1) { C.said = true; R.events.push({ type: 'folk', what: 'take', kind: 'dayi', moped: true, x, y: h.y, z }); } R.hunt.h = h;
  }
  // The next place from x on where a moped can stand: not over a gap and not across an edge
  _firm(x) { for (const o of this.run.track.holes || []) if (x > o.x0 - 1 && x < o.x1 + 1) return !o.leap || x - o.x0 < o.x1 - x ? o.x0 - 1.05 : o.x1 + 1.05; return x; }
  // What he has to steer around besides the ramps: everything that was put in the way and stands beside a free lane
  _ways() { const H = this.hazards; if (!H) return undefined; if (this._wv !== H.version || this._wl !== H.list) { this._wv = H.version; this._wl = H.list; this._w = H.list.filter((o) => !o.K.roll && !o.K.low).map((o) => ({ x0: o.x - o.K.len / 2, x1: o.x + o.K.len / 2, z0: o.z - o.K.half, z1: o.z + o.K.half })); } return this._w; }
  hud(h) { h.metres = this.run.metres; h.gap = this.gap; h.far = FAR; h.near = this.near; h.lap = this.run.lap + 1; h.push = this.tired > 0.1 && !this.caught; }
  end(r) { this.news = !this.best || Math.floor(r.metres) > this.best.metres; return { ...r, caught: this.caught }; }
  record(r) { const b = this.best || {}; return { metres: Math.max(b.metres || 0, Math.floor(r.metres)), score: Math.max(b.score || 0, r.score), runs: (b.runs || 0) + 1 }; }
}

// Nothing is counted against the player. opt: { hazards, hunts, moon }
export class Free extends Endless {
  _deal() { return this.o.opt?.hazards ? { most: 8 } : null; }
  begin(run) { super.begin(run); const O = this.o.opt || {}; run.hunt.off = O.hunts === false; if (O.moon) run.sim.gravity = 6.2; this.top = 0; this.far = 0; this.at = run.sim.x; }
  // The metres he has really ridden: going back takes none away, and the leap to a later checkpoint brings none
  update(dt) { super.update(dt); const x = this.run.sim.x, d = x - this.at; if (d > 0 && d < 3) this.far += d; this.at = x; }
  end(r) { return { ...super.end(r), metres: this.far }; }
  speed() { return 1; } tough() { return 0; }
  // Back to before the last jump, to try it again
  rewind() {
    const R = this.run, T = R.track, x = R.state === 'crash' ? R.crashX : R.sim.x; let lip = null; for (const f of T.features) if (f.lipX !== undefined && f.lipX < x - 1 && (lip === null || f.lipX > lip)) lip = f.lipX;
    this.back(Math.max(T.startX, T.safeBefore(lip !== null && x - lip < 70 ? lip - 15 : x - 25)));
  }
  back(x) { this.run.respawn(x); }
  hud(h) { h.metres = this.far; h.free = true; h.lap = this.run.lap + 1; }
  record(r) { const b = this.best || {}; return { metres: Math.max(b.metres || 0, Math.floor(r.metres)), score: Math.max(b.score || 0, r.score), trick: Math.max(b.trick || 0, r.bestTrick || 0), trickName: (r.bestTrick || 0) > (b.trick || 0) ? r.bestTrickName : b.trickName || '', air: Math.max(b.air || 0, r.maxAir || 0), runs: (b.runs || 0) + 1 }; }
}

// Another rider: robot hands on the same bike. He is held near the player, so that it stays exciting to the last metre
export const RIVALS = [{ name: 'Kolay', pace: 0.94, pull: 0.97, skill: 1 }, { name: 'Orta', pace: 1.0, pull: 1, skill: 1 }, { name: 'Zor', pace: 1.06, pull: 1.08, skill: 1 }];
export class Duel extends Race {
  get foe() { return (this._f ||= { ...RIVALS[clamp(this.o.foe ?? 0, 0, 2)], ...(this.o.who ? { name: this.o.who } : {}) }); }      // (with the name of the rider one sees)
  begin(run) {
    super.begin(run); const T = Object.create(run.track), F = this.foe; T.rz = null; T._hits = Array.from({ length: 12 }, () => ({})); T._ln = [0, 0]; const R = this.rival = new Run(T, { stats: { topSpeed: F.pace, power: F.pace * 1.05, tough: 1.2 }, assist: 0.6 }); R.hand = true; R.z = -1.9; this.bot = new Autopilot(R, { skill: F.skill, seed: (this.o.seed || 1) + 7 }); this.bot.level = 1; run.z = 0.2; this.phase = (this.o.seed || 1) * 1.7 % 6.283; this.first = null; this.lead = 0; this.passes = 0; this.told = false; this.slot = null;
  }
  update(dt) {
    const A = this.run, B = this.rival, d = B.sim.x - A.sim.x; if (A.state !== 'ready' && B.state === 'ready') B.go(); const F = this.foe, wave = 1 + 0.075 * Math.sin(B.sim.x / 34 + this.phase), k = wave * (d > 5 ? lerp(1, 0.84, clamp((d - 5) / 22, 0, 1)) : d < -5 ? lerp(1, 1.17 * F.pull, clamp((-d - 5) / 20, 0, 1)) : 1); B.base.topSpeed = F.pace * k; B.base.power = F.pace * 1.05 * k;
    const I = this.bot.think(); if (Math.abs(d) < 2.6 && B.sim.grounded) { const e = B.z - A.z; if (Math.abs(e) < 1.05) I.x = clamp((e >= 0 ? 1 : -1) * (1.2 - Math.abs(e)) * 2, -1, 1); if (B.z < -2.9 && I.x < 0) I.x = 0.6; if (B.z > 0.9 && I.x > 0) I.x = -0.6; } B.update(dt, I); this._file(d, dt);
    const lead = Math.sign(-d); if (Math.abs(d) > 1.2 && lead !== this.lead && A.state === 'ride') { if (this.lead) { this.passes++; A.events.push({ type: 'pass', ahead: lead > 0, x: A.sim.x }); } this.lead = lead; }
    if (B.state === 'finish' && !this.first) { this.first = A.state === 'finish' ? 'me' : 'foe'; this.foeTime = B.time; if (this.first === 'foe') A.events.push({ type: 'foeDone', x: B.sim.x }); }
  }
  // A wall, a pipe or a plank has no room for two: he sees it coming and drops back a length, or gets away when he is in front already. After it he comes back to the place he had (slot), so that nobody
  // wins or loses the race by that
  _file(d, dt) {
    const B = this.rival, S = B.sim, T = B.track, x = S.x; if (B.state !== 'ride') { this.slot = null; return; } if (!S.grounded) return;
    for (const q of T.decks) if (q.x1 > x && q.x0 < x + 2 + S.speed * 1.5 && q.z1 - q.z0 < 2.3 && B.z > q.z0 - 1.6 && B.z < q.z1 + 1.6) { if (Math.abs(d) <= 2.9) { this.slot ??= d; this.late = 4; S._scale(1 + (d > 0.3 ? 0.16 : -0.30) * dt); } return; }
    if (this.slot == null) return; const e = this.slot - d; if ((this.late -= dt) < 0 || Math.abs(e) < 0.2) { this.slot = null; return; } S._scale(1 + clamp((clamp(e, -2.2, 2.2) - S.ch.vx + this.run.sim.ch.vx) * 0.10, -0.20, 0.14) * dt);
  }
  on(e) { if (e.type === 'finish') { if (!this.first) this.first = 'me'; this.margin = this.run.sim.x - this.rival.sim.x; } }
  hud(h) { h.lead = this.run.sim.x - this.rival.sim.x; h.foe = this.foe.name; h.place = h.lead >= 0 ? 1 : 2; h.foeAt = this.rival.progress; }
  end(r) { const win = this.first !== 'foe', gap = win ? Math.max(0, this.margin ?? 0) : r.time - (this.foeTime ?? r.time); this.news = win && !this.best?.won?.[this.o.foe ?? 0]; return { ...r, win, gap, foe: this.foe.name, passes: this.passes }; }
  record(r) { const b = this.best || {}, won = [0, 1, 2].map((i) => !!b.won?.[i] || (r.win && i === (this.o.foe ?? 0))); return { won, time: Math.min(b.time || 1e9, r.time), runs: (b.runs || 0) + 1 }; }
}
