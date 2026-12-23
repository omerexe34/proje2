// Things that stand or roll in the way in the rides without an end: barriers and crates to steer around, logs to jump over, melons and barrels that come
// rolling down the street. Pure logic: `list` says what to draw (render/hazards.js), events say what to hear and read. They are dealt anew for every round,
// always on calm ground (never behind a jump) and always with a gap that is wide enough; a line of gears leads through it.
import { rng, clamp } from '../core/math.js';
import { LANE } from './track.js';

// len: along the street, half: half the width, h: height (metres). hard: whoever hits it falls. low: made to be jumped over. soft: costs a little speed.
// roll: comes rolling, r = radius. The models are in kit_play_<look>.glb and have the same names
export const HAZARDS = {
  barrier: { len: 0.5, half: 1.2, h: 1.0, hard: true, bits: 'wood' },
  crates: { len: 1.1, half: 0.75, h: 1.15, hard: true, bits: 'crate' },
  sofa: { len: 0.95, half: 1.0, h: 0.86, hard: true, bits: 'cloth' },
  simit_cart: { len: 1.0, half: 0.95, h: 1.9, hard: true, bits: 'wood' },
  melon_cart: { len: 2.0, half: 0.72, h: 1.35, hard: true, bits: 'melon' },
  hay: { len: 1.0, half: 1.0, h: 1.1, hard: true, bits: 'hay' },
  rock: { len: 1.2, half: 0.8, h: 0.95, hard: true, bits: 'stone' },
  log: { len: 0.45, half: 2.15, h: 0.42, hard: true, low: true, bits: 'wood' },
  sandbags: { len: 0.5, half: 2.15, h: 0.4, hard: true, low: true, bits: 'sand' },
  cone: { len: 0.4, half: 0.2, h: 0.7, soft: true, bits: 'cone' },
  stools: { len: 0.9, half: 0.6, h: 0.62, soft: true, bits: 'wood' },
  barrel: { len: 0.6, half: 0.45, h: 0.6, hard: true, roll: true, r: 0.3, v: 6.5, bits: 'metal' },
  melon: { len: 0.4, half: 0.2, h: 0.38, treat: true, roll: true, r: 0.19, v: 8, bits: 'melon' },
};
// So many of a kind are drawn at once (render/playset.js): three loads of melons may roll along with the rider, four rows of cones stand in sight
export const SEEN = (kind) => (kind === 'melon' ? 28 : kind === 'cone' ? 20 : 10);
// What fits where
const TOWN = ['barrier', 'crates', 'sofa', 'simit_cart', 'melon_cart'], WILD = ['barrier', 'hay', 'rock', 'crates'];
export const PLACES = {
  town: { hard: TOWN, low: ['sandbags', 'log'], soft: ['cone', 'stools'], roll: ['barrel', 'melon'] },
  wild: { hard: WILD, low: ['log'], soft: ['cone'], roll: ['melon', 'barrel'] },
};
// Metres of free street in front of whoever has just landed. A quick rider touches down up to 20 m behind the far edge of a gap (measured with tools/try/fair.mjs), behind small ones a little earlier
const CLEAR = 20, FLIGHT = 0.95, behind = (f) => (f.gap || 3) + Math.min(20, 8 + 2 * (f.gap || 3)) + CLEAR;
const WAY = 1.5, L0 = LANE[0], L1 = LANE[1] + 0.45, NEAR = 0.75;       // metres that always stay free; the street between the kerb and the edge; what counts as a near miss

export class Hazards {
  constructor(run, { place = 'town', seed = 1, most = 1e9, soft = true, roll = true, luck = 0 } = {}) { this.run = run; this.luck = luck; this.place = PLACES[place] || PLACES.town; this.r = rng(seed * 977 + 13); this.most = most; this.withSoft = soft; this.withRoll = roll; this.list = []; this.id = 0; this.version = 0; this.gears = []; this.spots = this._spots(); this.calm = new Set(this._spots(true)); this.air = 0; this.landX = -99; }
  // Calm ground: nothing to jump near by, room to land and to look
  // … `strict`: places for things as wide as the street. They must be jumped, so nobody may still be busy with a hop over a wave or a step there
  _spots(strict = false) {
    const T = this.run.track, out = [], shut = []; for (const f of T.features) if (f.lipX !== undefined) shut.push([f.lipX - 13, f.lipX + behind(f)]); else if (f.type === 'stairs') shut.push([f.x0 - 5, f.x1 + (strict ? 12 + CLEAR : CLEAR)]); else if (strict && f.type === 'rollers') shut.push([f.x0 - 5, f.x1 + CLEAR]);
    for (const o of T.objects) if (o.ride) shut.push([o.ride[0] - 13, o.ride[1] + (strict ? 12 + CLEAR : 22)]); for (const d of T.sides) if (strict || d.z0 < 2) shut.push([d.x0 - 7, d.x1 + (strict ? 12 + CLEAR : 24)]);
    for (const b of T.boosts) shut.push([b.x0 - 1, b.x1 + 16]); for (const c of T.checkpoints) shut.push([c.x - 3, c.x + 3]); for (const p of T.people || []) shut.push([p.x - 6, p.x + 6]);
    for (const x of T.safe) { const q = x + 4; if (q < T.finishX - 14 && !shut.some(([a, b]) => q > a && q < b)) out.push(q); } return out;
  }
  // A new set for round `lap` (0 = the first): more of them, closer together, more often two side by side
  deal(lap, from = 45) {
    const T = this.run.track, r = this.r, hard = clamp(lap / 4, 0, 1), room = 46 - 22 * hard, want = Math.min(this.most, 3 + 3 * lap), S = this.spots.filter((x) => x > (lap ? 26 : from)); this.list = []; this.gears = []; this.version++; this.landX = -99; this.twice = false;
    // the places are spread over the whole round: cut into as many pieces as there are things, one in each
    let last = -99; const n = Math.min(want, S.length); for (let i = 0; i < n; i++) { const a = Math.floor(i * S.length / n), b = Math.max(a + 1, Math.floor((i + 1) * S.length / n)), c = S.slice(a, b).filter((x) => x - last > room); if (!c.length) continue; const x = c[Math.floor(r() * c.length)]; last = x; this._set(x, hard, lap, i); if (lap > 2 && r() < 0.1 + 0.12 * lap) this._gate(x); }
    this.list.sort((a, b) => a.x - b.x); this.next = 0; return this;
  }
  _set(x, hard, lap, i) {
    const r = this.r, P = this.place, k = r(); if (this.withRoll && lap + (i > 0) > 0 && k < 0.16 + 0.10 * hard) { this._roll(lap < 2 ? 'melon' : P.roll[Math.floor(r() * P.roll.length)], x); return; }      // (barrels from the third round on)
    if (k < 0.55 && lap > 0 && this.calm.has(x)) { this._put(P.low[Math.floor(r() * P.low.length)], x, (L0 + L1) / 2 - 0.1); return; }
    if (this.withSoft && k > (lap ? 0.9 : 0.82)) { const n = P.soft[Math.floor(r() * P.soft.length)]; if (n === 'cone') { const s = r() < 0.5 ? 1 : -1; for (let q = 0; q < 5; q++) this._put(n, x + q * 1.5, (L0 + L1) / 2 + s * (0.9 - q * 0.45)); } else this._put(n, x, L0 + 0.8 + r() * 2.6); return; }
    const a = P.hard[Math.floor(r() * P.hard.length)], A = HAZARDS[a].half; if (r() < 0.12 + 0.5 * hard) { const b = P.hard[Math.floor(r() * P.hard.length)], B = HAZARDS[b].half, free = L1 - L0 - 2 * A - 2 * B; if (free >= WAY) { const g = r() < 0.4 ? 0 : r() < 0.5 ? 1 : 2; /* gap in the middle, left, right */ const za = g === 1 ? L0 + free + A : L0 + A, zb = g === 2 ? za + A + B : L1 - B; this._put(a, x, za); this._put(b, x + 0.3, zb); this._way(x, g === 0 ? (za + A + zb - B) / 2 : g === 1 ? L0 + free / 2 : L1 - free / 2); return; } }
    const side = r(), z = side < 0.36 ? L0 + A + 0.1 : side < 0.72 ? L1 - A - 0.1 : clamp((L0 + L1) / 2 + (r() - 0.5) * 0.8, L0 + WAY + A, L1 - WAY - A); this._put(a, x, z); this._way(x, z > (L0 + L1) / 2 ? (L0 + z - A) / 2 : (z + A + L1) / 2);
  }
  // From the fourth round on: a second thing twelve metres behind the first, on the other side
  _gate(x) {
    const a = this.list[this.list.length - 1], q = this.spots.find((s) => s > x + 11 && s < x + 15); if (!q || !a || a.K.roll || a.K.low || a.K.soft || Math.abs(a.x - x) > 0.1) return; const P = this.place, n = P.hard[Math.floor(this.r() * P.hard.length)], A = HAZARDS[n].half, left = a.z < (L0 + L1) / 2, z = left ? L1 - A - 0.1 : L0 + A + 0.1; this._put(n, q, z); this.twice = true; this._way(q, left ? (L0 + z - A) / 2 : (z + A + L1) / 2);
  }
  _put(kind, x, z) { const K = HAZARDS[kind], T = this.run.track; this.list.push({ id: this.id++, kind, x, z: clamp(z, L0 + K.half - 0.15, L1 - K.half + 0.15), y: T.street(x), a: 0, yaw: K.low || K.roll ? 0 : (this.r() - 0.5) * 0.24, on: true, K }); }
  // Gears that show the free side
  _way(x, z) { const T = this.run.track; for (let i = -2; i <= 2; i++) { const q = x + i * 1.7; this.gears.push({ x: q, y: T.top(q) + 1.05, z: clamp(z, LANE[0], LANE[1]) }); } }
  // Rolls off when the rider comes near: one barrel, or a whole load of melons
  _roll(kind, x) { const K = HAZARDS[kind], n = kind === 'melon' ? 7 : 1, r = this.r; for (let i = 0; i < n; i++) { this._put(kind, x + (n > 1 ? (r() - 0.5) * 5 : 0), n > 1 ? L0 + 0.4 + r() * (L1 - L0 - 0.8) : r() < 0.5 ? L0 + 0.5 : L1 - 0.6); const o = this.list[this.list.length - 1]; Object.assign(o, { wait: true, home: x, v: 0, vy: 0, vz: (r() - 0.5) * 1.6, want: K.v * (0.85 + 0.35 * r()), y: o.y + K.r, end: x + 75 + r() * 20 }); } }

  update(dt) {
    const R = this.run, S = R.sim, T = R.track, L = this.list; if (!L.length) return; const x = S.x, ev = R.events, live = R.state === 'ride'; if (!S.grounded) this.air = S.airTime; else if (this.air) { if (this.air > FLIGHT) this.landX = x; this.air = 0; }
    for (const o of L) {
      if (!o.on || o.x < x - 12 || (o.wait ? o.home : o.x) > x + 60) continue; const K = o.K;
      if (K.roll) { if (o.wait) { if (o.home - x > 38) continue; o.wait = false; ev.push({ type: 'hazard', what: 'roll', kind: o.kind, x: o.x, y: o.y, z: o.z }); } this._move(o, K, dt, T); if (o.x > o.end) { this._break(o, 'gone'); continue; } }
      if (!live || S.crashed || o.hit) continue; const side = Math.abs(o.z - R.z) - K.half, base = K.roll ? o.y - K.r : o.y; let hit = false, over = 1e9;
      for (const w of S.wheels) { if (Math.abs(w.x - o.x) > K.len / 2 + 0.22) continue; const up = w.y - 0.36 - (base + K.h); over = Math.min(over, up); if (up < -0.05 && side < 0.24) hit = true; }
      if (hit) { o.hit = true; const at = { type: 'hazard', kind: o.kind, x: o.x, y: base + K.h / 2, z: o.z, speed: S.speed, bits: K.bits };
        if (K.treat) { R.tricks._gain(0.03); R.tricks.score += 150; ev.push({ ...at, what: 'treat', points: 150 }); } else if (K.soft || R.assist >= 1 || (x > this.landX && x - this.landX < CLEAR) || (this.luck > 0 && R.lap === 0 && this.luck-- > 0)) {      // (whoever comes down from a long flight goes through whatever stands in the first metres)
          S._scale(K.soft ? 0.86 : 0.45); ev.push({ ...at, what: 'bump' }); } else { ev.push({ ...at, what: 'crash' }); S.crash('wall'); }
        this._break(o, 'hit'); continue; }
      if (K.hard && !o.near && over < 1e9 && S.speed > 8 && ((over < -0.05 && side < NEAR) || (over >= -0.05 && over < 0.45 && side < 0.2))) o.near = side < 0.2 ? 'over' : 'side';
      if (o.near && !o.told && Math.min(S.rw.x, S.fw.x) > o.x + K.len / 2 + 0.3) { o.told = true; const p = o.near === 'over' ? 200 : 150; R.tricks._gain(0.05); R.tricks.bonus(o.near === 'over' ? 'Üstünden!' : 'Kıl payı!', p, true); ev.push({ type: 'hazard', what: 'near', kind: o.kind, x: o.x, y: o.y, z: o.z }); }
    }
  }
  // Rolls down the street, bounces on the steps and between the kerb and the edge
  _move(o, K, dt, T) { o.v += (o.want - o.v) * Math.min(1, dt * 1.6); o.x += o.v * dt; o.z += o.vz * dt; if (o.z < L0 + 0.1) { o.z = L0 + 0.1; o.vz = Math.abs(o.vz); } if (o.z > L1 - 0.2) { o.z = L1 - 0.2; o.vz = -Math.abs(o.vz); } o.a += o.v / K.r * dt; o.vy -= 10.4 * dt; o.y += o.vy * dt; const g = T.street(o.x) + K.r; if (o.y < g) { const v = (g - o.y) / Math.max(dt, 1e-3); o.y = g; o.vy = Math.max(o.vy < -1.6 ? -o.vy * 0.38 : 0, Math.min(v, 0)); } }
  _break(o, why) { o.on = false; this.version++; void why; }
  // Somebody is put back on the street at x: nothing to fall over stands in his way for the first two seconds, and nothing rolls into his back
  clear(x) { for (const o of this.list) if (o.on && o.K.hard && (o.wait ? o.home > x + 6 && o.home < x + 14 : o.x > x - (o.K.roll ? 12 : 2) && o.x < x + 24)) this._break(o, 'away'); }
}
