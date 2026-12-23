// Tricks and scoring. Watches the physics, runs trick animations (extension e, progress u) and turns landings into points.
import { approach, clamp, clamp01, wrapPi, TAU } from '../core/math.js';

// kind 'spin': one full rotation per press, 'hold': stays out while the button is held.
export const TRICKS = {
  bar:    { kind: 'spin', pose: 'barspin',  time: 0.46, pts: 250, name: 'Barspin' },
  whip:   { kind: 'spin', pose: 'tailwhip', time: 0.64, pts: 400, name: 'Tailwhip' },
  spin:   { kind: 'spin', pose: 'spin',     time: 0.84, pts: 450, name: '360' },
  super:  { kind: 'hold', pose: 'superman', in: 0.32, out: 0.24, name: 'Superman', stages: [[0.35, 'No-Footer', 150], [0.92, 'Superman', 450], [1.5, 'Superman Seat Grab', 750]], rate: 420 },
  nohand: { kind: 'hold', pose: 'nohander', in: 0.20, out: 0.17, name: 'No-Hander', stages: [[0.5, 'No-Hander', 300]], rate: 380 },
  tuck:   { kind: 'hold', pose: 'tuck',     in: 0.20, out: 0.17, name: 'Tuck No-Hander', stages: [[0.5, 'Tuck No-Hander', 350]], rate: 400 },
  table:  { kind: 'hold', pose: 'tabletop', in: 0.28, out: 0.24, name: 'Tabletop', stages: [[0.35, 'Tabletop', 120], [0.9, 'Tabletop', 300]], rate: 340 },
  can:    { kind: 'hold', pose: 'cancan',   in: 0.24, out: 0.20, name: 'Can-Can', stages: [[0.6, 'Can-Can', 260]], rate: 320 },
};
export const TRICK_KEYS = ['bar', 'whip', 'spin', 'super', 'nohand', 'table'];
export const FLIP_KEYS = { flipb: 1, flipf: -1 };      // one press: one whole flip

const TIMES = ['', '', 'Çifte ', 'Üçlü ', 'Dörtlü '];
const FLIP = { back: [0, 500, 1500, 3600, 7000], front: [0, 600, 1900, 4200, 8000] };
// Names riders really use for combinations (keys sorted alphabetically)
const COMBO = {
  'back+spin': 'Cork 720', 'front+spin': 'İleri Cork', 'back+whip': 'Takla + Tailwhip', 'front+whip': 'İleri takla + Tailwhip', 'back+bar': 'Takla + Barspin', 'front+bar': 'İleri takla + Barspin',
  'bar+spin': 'Truckdriver', 'spin+whip': '360 Tailwhip', 'back+super': 'Takla + Superman', 'back+nohand': 'Takla + No-Hander', 'back+tuck': 'Takla + No-Hander', 'back+table': 'Takla + Tabletop', 'front+nohand': 'İleri takla + No-Hander',
  'nohand+spin': '360 No-Hander', 'spin+super': '360 Superman', 'spin+table': '360 Tabletop', 'back+can': 'Takla + Can-Can', 'back+spin+whip': 'Cork Whip', 'back+bar+spin': 'Cork Barspin', 'bar+whip': 'Barspin + Tailwhip',
};

// CALM: seconds between the end of the last trick and the wheels on the ground that make a landing perfect: who is still busy in the last moment lands well, no more. (With help every trick is ready in time, so this is what tells
// somebody who rides from somebody who presses everything.) WORTH: what points are worth with full help, where the bike does most of it by itself
const CALM = 0.2, WORTH = 0.5, PAYS = { perfect: 1.5, good: 0.9, sketchy: 0.5 }, FILLS = { perfect: 1.5, good: 0.75, sketchy: 0.3 };
const CRAZY = 9;                                // seconds of rush (rush: those of this bike, see GIFT in market.js)

export class TrickSystem {
  constructor(sim) { this.sim = sim; this.rush = CRAZY; this.resetRun(); }
  resetRun() { this.count = {}; this.crazy = 0; this.autoHold = this.autoTap = null; this.score = 0; this.flow = 0; this.mult = 1; this.used = {}; this.list = []; this.best = null; this.stats = { tricks: 0, flips: 0, perfect: 0, bestAir: 0, bestTrick: 0, bestTrickName: '', manual: 0, longest: 0 }; this.events = []; this.resetAir(); this.manualT = 0; this.manualPts = 0; this.idle = 0; }
  // One button for everything: a press throws the least used spin, holding on stretches into a pose that lasts until release.
  auto(held, pressed) {
    const S = this.sim, out = { bar: false, whip: false, spin: false, super: false, nohand: false, table: false }; if (S.grounded || S.crashed || S.airTime < 0.05) { this.autoHold = null; return out; }
    const tl = S.landPred ? S.landPred.t : 9, least = (list) => list.filter((k) => tl > (TRICKS[k].kind === 'spin' ? TRICKS[k].time * 0.8 : TRICKS[k].in + TRICKS[k].out + 0.05)).sort((a, b) => (this.air.done[a] || 0) * 9 + (this.count[a] || 0) - (this.air.done[b] || 0) * 9 - (this.count[b] || 0))[0];
    if (pressed) { const k = least(['bar', 'whip', 'spin']) || least(['table', 'nohand']); if (k) { this.count[k] = (this.count[k] || 0) + 1; if (TRICKS[k].kind === 'spin') this.autoTap = k; else this.autoHold = k; } }
    if (this.autoTap) { out[this.autoTap] = true; this.autoTap = null; }
    if (held && !this.cur && !this.autoHold && this.air.any) { const k = least(['super', 'nohand', 'table']); if (k) { this.count[k] = (this.count[k] || 0) + 1; this.autoHold = k; } }
    if (!held) this.autoHold = null; if (this.autoHold) out[this.autoHold] = true; return out;
  }
  // Chosen by hand: nothing is held in the air longer than the player holds it
  resetAir() { this.cur = null; this.e = 0; this.u = 0; this.queue = 0; this.air = { done: {}, pts: 0, hold: {} }; this.busyT = 0; this.live = ''; this.yaw = 0; this.locked = false; }

  // buttons: {bar, whip, spin, super, nohand, table} booleans (held); pressed: the same, true only in the frame of the press
  update(dt, held, pressed) {
    const S = this.sim, T = TRICKS, ev = this.events, flying = !S.grounded && S.airTime > 0.10 && !S.crashed;
    if (!S.crashed) {
      const p = S.landPred, tl = p ? p.t : 9;
      if (flying) {
        if (this.cur || S.flip) this.busyT = S.airTime;
        for (const k of TRICK_KEYS) if (pressed[k]) this._start(k === 'nohand' && S.input.lean > 0.3 ? 'tuck' : k, tl);
        const c = this.cur && T[this.cur];
        if (c?.kind === 'hold') {
          const key = this.cur === 'tuck' ? 'nohand' : this.cur, bail = S.assist > 0 && tl < c.out + 0.10, want = held[key] && !bail && !this.locked ? 1 : 0; if (bail) this.locked = true;
          this.e = approach(this.e, want, dt / (want ? c.in : c.out) * S.stats.spin);
          const h = this.air.hold[this.cur] || (this.air.hold[this.cur] = { peak: 0, time: 0 }); h.peak = Math.max(h.peak, this.e); if (this.e > 0.95) h.time += dt;
          if (this.cur === 'super') this.seat = approach(this.seat || 0, h.time > 0.42 && want ? 1 : 0, dt / 0.2);
          if (this.e <= 0 && !want) { this._finishHold(); if (this.next) { const n = this.next; this.next = null; this._start(n, tl); } }
        } else if (c) {
          // with help, a spin that is running late hurries up to be ready for the landing
          const rate = S.stats.spin * (S.assist > 0 ? clamp((1 - this.u) * c.time / Math.max(0.08, tl - 0.10), 1, 1.45) : 1); this.u += dt / c.time * rate; this.e = clamp01(Math.min(this.u / 0.18, (1 - this.u) / 0.15 + (this.queue ? 1 : 0)));
          if (this.u >= 1) { this._count(this.cur); if (this.queue > 0 && (S.assist <= 0 || tl > c.time * 0.75)) { this.queue--; this.u -= 1; } else { this.cur = null; this.u = 0; this.e = 0; this.queue = 0; if (this.next) { const n = this.next; this.next = null; this._start(n, tl); } } }
        }
        this._live();
      } else if (this.cur) {                                        // on the ground: whatever is nearly done snaps home
        const c = T[this.cur]; if (c.kind === 'hold') { this.e = approach(this.e, 0, dt / 0.10); if (this.e <= 0) this.cur = null; } else { this.u += dt / 0.12; if (this.u >= 1) { this.cur = null; this.u = 0; this.e = 0; } }
      }
      const c = this.cur && T[this.cur]; S.trickBusy = !c ? 0 : c.kind === 'hold' ? (this.e > 0.55 ? 1 : 0) : (this.u > 0.14 && this.u < 0.84 ? 1 : 0);
      this._manual(dt);
    }
    // flow: the multiplier drains slowly while nothing happens
    // a full meter starts the rush ("Deli Mod"): double points, more speed, pickups fly to the rider
    if (this.crazy > 0) { this.crazy = Math.max(0, this.crazy - dt); this.flow = this.crazy > 0 ? Math.max(0.05, this.crazy / this.rush) : 0.25; if (!this.crazy) ev.push({ type: 'crazyEnd' }); }
    else if (this.flow >= 0.999) { this.crazy = this.rush; this.stats.crazy = (this.stats.crazy || 0) + 1; ev.push({ type: 'crazy' }); }
    this.idle += dt; if (this.crazy <= 0 && this.idle > 4 && this.flow > 0) { this.flow = Math.max(0, this.flow - dt * 0.055 * (1 + (this.idle - 4) * 0.12)); }
    this.mult = this.crazy > 0 ? 8 : 1 + Math.floor(this.flow * 4 + 1e-6);
  }

  // Is there still room for this one before the landing? The buttons ask with some time in hand (spare), so that one that is lit always works
  fits(k, spare = 0) { const S = this.sim, c = TRICKS[k], tl = S.landPred ? S.landPred.t : 9; return FLIP_KEYS[k] ? S.canFlip(FLIP_KEYS[k], spare) : tl - spare >= (c.kind === 'spin' ? c.time * 0.70 : c.in + c.out); }
  _start(k, tl) {
    const c = TRICKS[k]; if (this.cur) { const a = TRICKS[this.cur]; if (this.cur === k && a.kind === 'spin') this.queue = Math.min(3, this.queue + 1); else if (this.cur !== k) this.next = k; return; }
    if (this.sim.assist > 0 && !this.fits(k)) return;       // no room left: ignore instead of punishing
    this.cur = k; this.e = 0; this.u = 0; this.queue = 0; this.locked = false; this.seat = 0; this.air.any = true; this.events.push({ type: 'trickStart', id: k });
  }
  _count(k, n = 1) { this.air.done[k] = (this.air.done[k] || 0) + n; this.events.push({ type: 'trickDone', id: k, n: this.air.done[k] }); }
  _finishHold() { const h = this.air.hold[this.cur]; if (h && h.peak >= TRICKS[this.cur].stages[0][0]) this._count(this.cur, this.air.done[this.cur] ? 0 : 1); this.cur = null; this.seat = 0; }

  // How many full flips does the current rotation amount to? (exact at landing, provisional in the air)
  flips(final = false) {
    const S = this.sim, a0 = S.airStart ? S.airStart.angle : this.a0 ?? 0, r = final ? final.rot : S.spinAir, now = wrapPi(S.angle), n = Math.round((r - (now - wrapPi(a0))) / TAU);
    return final ? n : Math.abs(r) > 3.4 ? Math.sign(r) * Math.max(1, Math.abs(n)) : 0;
  }
  _describe(flips) {
    const A = this.air, parts = [], keys = []; let pts = 0;
    const f = Math.min(4, Math.abs(flips)); if (f) { const k = flips > 0 ? 'back' : 'front'; keys.push(k); pts += FLIP[k][f]; parts.push(TIMES[f] + (k === 'back' ? (f > 1 ? 'geri takla' : 'Geri takla') : f > 1 ? 'ileri takla' : 'İleri takla')); }
    for (const [k, n] of Object.entries(A.done)) {
      const c = TRICKS[k]; keys.push(k);
      if (c.kind === 'spin') { const q = Math.max(1, n); pts += c.pts * q * (1 + 0.35 * (q - 1)); parts.push(k === 'spin' ? String(360 * q) : TIMES[Math.min(4, q)] + c.name); }
      else { const h = A.hold[k]; let st = null; for (const s of c.stages) if (h.peak >= Math.min(1, s[0]) && (s[0] <= 1 || h.time > s[0] - 1)) st = s; if (st) { pts += st[2] + Math.min(2.5, h.time) * c.rate; parts.push(st[1]); } }
    }
    let name = parts.join(' + '); const key = keys.slice().sort().join('+'); if (f <= 1 && COMBO[key] && Object.entries(A.done).every(([k, n]) => TRICKS[k].kind === 'hold' || n <= 1)) name = COMBO[key];
    return { name, pts: pts * (1 + 0.25 * Math.max(0, parts.length - 1)), n: parts.length };
  }
  _live() {
    const A = this.air, save = A.done; let done = save; const c = this.cur && TRICKS[this.cur];
    if (c && !(this.cur in save) && (c.kind === 'spin' ? this.u > 0.3 : this.e >= c.stages[0][0])) done = { ...save, [this.cur]: 1 };
    A.done = done; const d = this._describe(this.flips()); A.done = save; this.live = d.name; this.livePts = d.pts;
  }

  // Called with the physics' landing event
  land(L) {
    if (this.cur && TRICKS[this.cur].kind === 'hold') this._finishHold(); else if (this.cur && this.u >= 0.84) this._count(this.cur);
    const flips = this.flips(L), d = this._describe(flips), air = Math.max(0, L.air - 0.45); if (d.n && L.grade === 'perfect' && L.air - this.busyT < CALM) L.grade = 'good'; const g = PAYS[L.grade];
    const airPts = L.air > 0.9 ? Math.round(90 * air * air + 60 * air) : 0; let name = d.name, pts = d.pts;
    if (d.n) { const c = this.used[name] || 0; this.used[name] = c + 1; pts *= Math.max(0.4, 1 - 0.2 * c); this.stats.tricks += d.n; this.stats.flips += Math.abs(flips); }
    else if (airPts) name = L.air > 2.2 ? 'Dev uçuş' : L.air > 1.5 ? 'Uzun uçuş' : 'Uçuş';
    const base = (pts + airPts) * g * this.worth; let gain = Math.round(base * this.mult / 10) * 10;
    if (d.n) this._gain((0.13 + 0.06 * d.n + clamp(pts / 9000, 0, 0.2)) * FILLS[L.grade]); else if (airPts && L.grade === 'perfect') this._gain(0.05);
    if (d.n || airPts) this.idle = 0; if (L.grade === 'perfect' && L.air > 0.6) this.stats.perfect++;
    this.stats.bestAir = Math.max(this.stats.bestAir, L.air); this.stats.longest = Math.max(this.stats.longest, L.dist);
    if (gain > 0) { this.score += gain; if (gain > this.stats.bestTrick) { this.stats.bestTrick = gain; this.stats.bestTrickName = name; } }
    const e = { type: 'scored', name, points: gain, grade: L.grade, tricks: d.n, flips, air: L.air, dist: L.dist, drop: L.drop, mult: this.mult, big: gain > 1500 }; this.events.push(e); this.resetAir(); return e;
  }
  // rich: on some days the bar fills faster
  _gain(v) { v *= this.rich || 1; if (this.crazy > 0) this.crazy = Math.min(this.rush, this.crazy + v * 6); else this.flow = clamp01(this.flow + v); }
  get worth() { return this.sim.assist >= 1 ? WORTH : 1; }
  bonus(name, pts, timed = false) { const p = Math.round(pts * this.mult * this.worth / 10) * 10; this.score += p; this.idle = 0; this._gain(0.07); this.events.push({ type: 'bonus', name, points: p, timed }); }
  crash() { this.flow = this.sim.assist >= 1 ? this.flow * 0.4 : 0; this.crazy = 0; this.mult = 1; this.resetAir(); this.manualT = this.manualPts = 0; }
  _manual(dt) {
    const S = this.sim, m = Math.max(S.manual, S.noseManual);
    if (m > 0.45) { this.manualKind = S.manual > 0 ? 'Tek teker' : 'Ön teker'; const r = (S.manual > 0 ? 130 : 220) * dt * this.mult * this.worth; this.manualPts += r; this.manualT = m; this.idle = Math.min(this.idle, 1.5); this.stats.manual = Math.max(this.stats.manual, m); }
    else if (this.manualT) { const p = Math.round(this.manualPts / 10) * 10; if (p >= 40) { this.score += p; this._gain(0.03 + this.manualT * 0.02); this.events.push({ type: 'bonus', name: this.manualKind, points: p }); } this.manualT = this.manualPts = 0; }
  }
  drain() { const e = this.events.slice(); this.events.length = 0; return e; }
}
