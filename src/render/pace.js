// How large the picture is drawn, and how often. A chip that is not ready when the screen wants the next picture makes the ride stutter, so the
// size follows the chip: down at once when pictures come late because of it, up again seldom and carefully. Nothing here knows the page or
// the chip; a test can feed it with the clock of any phone. All times in milliseconds.
//
// Three clocks decide. The time between two pictures: late or not. The rhythm of the screen: 60, 90, 120 per second, or 30 when the phone saves its
// battery. And now and then the time the chip really needed (chip(), measured by the stage), which tells a slow chip from a slow screen or a busy page: only
// a slow chip is helped by a smaller picture.
const GOAL = 1000 / 60, RATES = [240, 165, 144, 120, 100, 90, 75, 72, 60, 50, 48, 40, 30, 24, 20].map((h) => 1000 / h), N = 256;
const rate = (ms) => RATES.find((k) => Math.abs(k / ms - 1) < 0.045) || ms, clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const EASY = 0.78, FULL = 0.85, REST = 12e3, LONG = 300e3;      // the chip should need this share of the time · from here on it is the one that is late · waits before a doubtful try to go up

export class Pace {
  constructor() { this.raw = new Float32Array(N); this.win = new Float32Array(N); this.tmp = new Float32Array(N); this.chips = new Float32Array(5); this.D = GOAL; this.last = this.drawn = 0; this.nr = 0; this.steady = 0; this.start(); }
  // A new level, map or screen. From a measurement while loading (chip: ms for one picture at full size, all: with the work of the page, fix: share of the chip's time that does not depend
  // on the size) follows the first size, that leaves a good third of the time free; without one it is `scale` (side length, 1 = full size). min: smallest
  start({ scale = 1, min = 0.5, chip = 0, all = 0, fix = 0.3 } = {}) {
    Object.assign(this, { min, max: 1, all, fix, calm: 0, trial: 0, tired: false, relax: false, blind: 0, low: 0, stuck: false, since: 0, peak: chip, peak0: 0, age: 0, known: 0, wait: 0 }); this._rhythm();
    if (chip) { const best = () => this._size(this.T * 0.66 / chip); scale = best(); if (this.T < 15 && scale < 0.85) { this.relax = true; this._rhythm(); scale = best(); } } this.scale = this.from = this._fine(clamp(scale, min, 1));
  }
  // Between 93 % and full size a picture looks hardly sharper than at 93 %, but swims a little: left out
  _fine(s) { return s > 0.93 && s < 0.995 ? 0.93 : s; }
  // What a size costs, as a share of full size, and back
  _cost(s) { return this.fix + (1 - this.fix) * s * s; }
  _size(c) { return c > this.fix ? Math.sqrt((c - this.fix) / (1 - this.fix)) : 0; }
  _fresh(quiet = 0) { this.n = this.sum = this.late = 0; this.quiet = quiet; }
  // Screens faster than 100 per second: every picture only when there is plenty of time, else every second one: 60 even pictures, full sharpness and a cool phone
  _rhythm() { const D = this.D, e = D > 9.5 || (!this.tired && this.all > 0 && this.all < D * 0.5) ? 1 : Math.floor(17.2 / D); this.every = Math.max(1, e); this.T = Math.max(D * this.every, this.relax ? GOAL : 0); this.roof = 9; this.rest = REST; this._fresh(150); }
  // Pictures come in the rhythm of 60 although the screen is faster: it had better show 60 itself (platform.rate()), or some of them stand longer than others
  get sixty() { return this.every > 1 || this.relax; }
  _sort(a, n) { const s = this.tmp.subarray(0, n); s.set(a.subarray(0, n)); return s.sort(); }

  // At every refresh of the screen; false: this one is left out
  beat(now) {
    const d = now - this.last; this.last = now; if (d > 250) { this._fresh(1000); this.known = 0; } else if (d > 1) this.raw[this.nr++] = d;      // (the player was away, or a map was loading)
    if (this.nr >= 60) { const n = this.nr, s = this._sort(this.raw, n), lo = s[n * 0.1 | 0], m = s[n >> 1]; this.nr = 0; this.steady = lo > m * 0.94 && s[n * 0.9 | 0] < m * 1.06 ? m : 0; if (lo < this.D * 0.85) { this.D = rate(lo); this.relax = false; this._rhythm(); } }
    if (this.every > 1 && now - this.drawn < this.D * (this.every - 0.5)) return false; this.drawn = now; return true;
  }
  // Is it worth asking the chip now? Not while everything is at its best
  probe() { return this.since > 350 && (this.scale < this.max || this.late > 0 || this.trial > 0); }
  chip(ms) { if (this.since > 2500) this.known = 0; this.seen = true; this.chips.copyWithin(1, 0); this.chips[0] = ms; this.known = Math.min(5, (this.known || 0) + 1); this.since = 0; }
  get gpu() { const n = this.known; if (!(n >= 2) || this.since > 2500) return 0; return this._sort(this.chips, n)[n >> 1]; }

  // After every picture, dt: since the one before. true: `scale` is a new one
  frame(dt) {
    this.since += dt; if (dt > 250) { this._fresh(1000); this.known = 0; return false; }          // the player was away
    if (this.quiet > 0) { this.quiet -= dt; return false; } this.win[this.n++] = dt; this.sum += dt; if (dt > this.T * 1.4) this.late++;
    if (this.n < 12 || (this.sum < (this.trial > 0 || this.late * 3 > this.n ? 450 : 1000) && this.n < N)) return false;
    const n = this.n, t = this.sum, late = this.late / n, m = this._sort(this.win, n)[n >> 1], G = this.gpu, T = this.T; this.ms = t / n; this._fresh(); this._note(t, G);
    if (late <= 0.08 && m < T * 1.3) return this._up(t, late, G);
    this.calm = 0; if (this.every === 1 && this.D < 9.5) { this.tired = true; this._rhythm(); return false; }
    if (G && G < T * FULL) {      // the chip was ready in time: a slower screen, or the page itself is busy. The size stays
      this.blind = 0; if (this.steady > T * 1.2) { this.D = rate(this.steady); this.relax = false; this._rhythm(); } return false;
    }
    if (!G && this.seen && ++this.wait < 4) return false; this.wait = 0; return this._down(m, G);      // (it was not asked for a while: its answer is on the way)
  }
  // The heaviest place of the last one to two minutes, as ms at full size
  _note(t, G) { if ((this.age += t) > 6e4) { this.age = 0; this.peak0 = this.peak; this.peak = 0; } if (G) this.peak = Math.max(this.peak, G / this._cost(this.scale)); }
  _down(m, G) {
    const s = this.scale, T = this.T; if (this.trial > 0) { this.rest = Math.min(LONG, this.rest * 2.5); this.roof = s; return this._set(Math.min(this.from, s * 0.96)); }
    let to; if (G) to = this._size(this._cost(s) * T * FULL / G); else {
      // no word from the chip: does it help at all? After three steps without any effect it is not the size
      if (!this.blind) { this.keep = s; this.was = m; this.blind = 1; } else if (m > this.was * 0.94) { if (++this.blind > 3) { this.blind = 0; if (this.steady > T * 1.2) { this.D = rate(this.steady); this._rhythm(); } else this.quiet = 30e3; return this._set(this.keep, this.quiet); } } else { this.was = m; this.blind = 1; }
      to = s * (m > T * 1.3 ? 0.87 : 0.93);
    }
    if (!this.relax && T < 15 && to < 0.85) { this.relax = true; this._rhythm(); return false; }      // 90 per second would cost too much sharpness: 60 on average will do
    if (s <= this.min * 1.001) { if (++this.low > 1) { this.low = 0; this.stuck = true; } return false; }
    this.roof = s; this.rest = Math.min(LONG, this.rest * 2.5); return this._set(Math.max(this.min, clamp(to, s * 0.85, s * 0.96)));
  }
  _up(t, late, G) {
    if (this.trial > 0 && (this.trial -= t) <= 0) { this.trial = 0; if (this.scale > this.roof * 0.99) { this.roof = this.scale * 1.07; this.rest = Math.max(REST, this.rest / 2); } }      // it can do more than was thought
    this.low = 0; if (late > 0.03) { this.calm = 0; return false; } this.calm += t; this.rest = Math.max(REST, this.rest - t * 0.05); this.blind = 0; if (this.scale >= this.max || this.trial > 0) return false;
    let to = this.scale * 1.06; if (to > 0.93) to = this.scale < 0.925 ? 0.93 : 1; to = Math.min(this.max, to);
    // by all that is known there is room; perhaps; hardly (but a chip that has slowed down to save power only shows what it can do when it is asked)
    const k = G ? Math.max(this.peak, this.peak0) * this._cost(to) / this.T : 0.9, wait = to > this.roof * 0.97 || k > 0.97 ? 3 * this.rest : k > EASY ? this.rest : 4e3; if (this.calm < wait) return false;
    const was = this.scale; this._set(to); this.from = was; this.trial = 3000; return true;
  }
  _set(s, quiet = 150) { s = clamp(this._fine(s), this.min, this.max); const was = this.scale; this.scale = s; this.calm = this.trial = this.known = 0; this._fresh(quiet); return s !== was; }
}
