// How large the picture is drawn, and how often. A phone that is not ready when the screen wants the next picture makes the ride stutter, so size and rhythm follow the phone: down at once
// when pictures come late, up again seldom and only with proof that there is room. Nothing here knows the page or the chip; a test can feed it with the clock of any phone
// (tools/try/rhythm.mjs). All times in milliseconds.
//
// Four clocks decide. The time between two pictures: late or not. The rhythm of the screen: 60, 90, 120 per second, or 30 when the phone saves its battery. The time the page works for one
// picture (busy()). And now and then the time the chip really needed (chip(), measured by the stage). A slow chip is helped by a smaller picture; a slow page is not: then only every
// second refresh gets a picture. Thirty pictures at even distances look smooth, forty-five at uneven ones do not.
const GOAL = 1000 / 60, RATES = [240, 165, 144, 120, 100, 90, 75, 72, 60, 50, 48, 40, 30, 24, 20].map((h) => 1000 / h), N = 256;
const rate = (ms) => RATES.find((k) => Math.abs(k / ms - 1) < 0.045) || ms, clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const REST = 12e3, LONG = 300e3;      // waits before a doubtful try to go up
// Shares of the time: of the first size · that the chip should need · from here on it is the one that is late. A phone has no fan: what it does with all its strength it does only for a minute or two
const WARM = [0.66, 0.78, 0.85], COOL = [0.5, 0.62, 0.8];

export class Pace {
  constructor() { this.raw = new Float32Array(N); this.win = new Float32Array(N); this.tmp = new Float32Array(N); this.chips = new Float32Array(5); this.jobs = new Float32Array(64); this.nj = 0; this.D = GOAL; this.last = this.drawn = 0; this.nr = 0; this.steady = 0; this.cool = false; this.start(); }
  // A new level, map or screen. From a measurement while loading (chip: ms for one picture at full size, all: with the work of the page, fix: share of the chip's time that does not depend
  // on the size) follow the first size and rhythm; without one it is `scale` (side length, 1 = full size). min: smallest
  start({ scale = 1, min = 0.5, chip = 0, all = 0, fix = 0.3, slow = 0 } = {}) {
    Object.assign(this, { min, max: 1, all, fix, calm: 0, trial: 0, tired: false, blind: 0, low: 0, stuck: false, since: 0, guess: chip, sure: 0, peak: 0, peak0: 0, age: 0, known: 0, wait: 0, slow, lame: 0, ease: 0, hold: 8e3, test: 0 }); if (chip) { this.nj = 0; this.J = Math.max(0, all - chip); } this._rhythm();
    if (chip) { while (this._work(this.J) > this.T * 1.05 && this._more()); scale = this._size(this.T * this.share[0] / chip); } this.scale = this.from = this._fine(clamp(scale, min, 1));
  }
  get share() { return this.cool ? COOL : WARM; }
  // Between 93 % and full size a picture looks hardly sharper than at 93 %, but swims a little: left out
  _fine(s) { return s > 0.93 && s < 0.995 ? 0.93 : s; }
  // What a size costs, as a share of full size, and back
  _cost(s) { return this.fix + (1 - this.fix) * s * s; }
  _size(c) { return c > this.fix ? Math.sqrt((c - this.fix) / (1 - this.fix)) : 0; }
  // What a picture asks of the page altogether: our own work, and what the browser adds
  _work(j) { return j * 1.15 + 1.5; }
  _fresh(quiet = 0) { this.n = this.sum = this.late = 0; this.quiet = quiet; }
  // Every how many refreshes there is a picture. A screen faster than 60: all of them only when there is plenty of time (never on a phone that has to stay cool), else 60 to 45 of them, evenly.
  // slow: so many more are left out, because the page cannot keep up
  _rhythm() {
    const D = this.D, fast = D < 15, all = fast && !this.cool && !this.tired && this.all > 0 && this.all < D * 0.5; this.base = !fast || all ? 1 : Math.max(D > 9.5 ? 2 : 1, Math.floor(17.2 / D));
    while (this.slow > 0 && D * (this.base + this.slow) > 51) this.slow--; this.every = this.base + this.slow; this.T = D * this.every; this.roof = 9; this.rest = REST; this.lame = this.ease = 0; this._fresh(150);
  }
  _more() { if (this.D * (this.every + 1) > (this.D > 15 ? 34 : 38)) return false; this.slow++; this._rhythm(); return true; }
  // The screen is faster than the pictures: it had better show 60 itself (platform.rate()), that is even and saves the battery
  get sixty() { return this.D < 15 && this.every > 1; }
  _sort(a, n) { const s = this.tmp.subarray(0, n); s.set(a.subarray(0, n)); return s.sort(); }

  // At every refresh of the screen; false: this one is left out
  beat(now) {
    const d = now - this.last; this.last = now; if (d > 250) { this._fresh(1000); this.known = this.nr = 0; } else if (d > 1) this.raw[this.nr++] = d;      // (the player was away, or a map was loading)
    if (this.nr >= 60) {
      const n = this.nr, s = this._sort(this.raw, n), lo = s[n * 0.1 | 0], m = s[n >> 1]; this.nr = 0; this.steady = lo > m * 0.94 && s[n * 0.9 | 0] < m * 1.06 ? m : 0;
      // (slower than it was thought: our own work can only make it a whole number of times as slow; that much only counts when there was hardly any)
      const k = this.steady / this.D; if (lo < this.D * 0.85 || (k > 1.2 && (Math.abs(k - Math.round(k)) > 0.12 || Math.max(this._work(this.J), this.gpu || 0) < this.D * 0.8))) { this.D = rate(lo < this.D * 0.85 ? lo : this.steady); this.slow = 0; this._rhythm(); }
    }
    if (this.every > 1 && now - this.drawn < this.D * (this.every - 0.5)) return false; this.drawn = now; return true;
  }
  // Is it worth asking the chip now? Not while everything is at its best
  probe() { return this.since > 350 && (this.scale < this.max || this.late > 0 || this.trial > 0 || this.slow > 0); }
  chip(ms) { if (this.since > 2500) this.known = 0; this.seen = true; this.chips.copyWithin(1, 0); this.chips[0] = ms; this.known = Math.min(5, (this.known || 0) + 1); this.since = 0; }
  get gpu() { const n = this.known; if (!(n >= 2) || this.since > 2500) return 0; return this._sort(this.chips, n)[n >> 1]; }
  // How long the page has worked for a picture
  busy(ms) { this.jobs[this.nj++ % 64] = ms; }
  _job() { const n = Math.min(64, this.nj); return n < 8 ? this.J : this._sort(this.jobs, n)[n * 0.7 | 0]; }

  // After every picture, dt: since the one before. true: `scale` is a new one
  frame(dt) {
    this.since += dt; if (dt > 250) { this._fresh(1000); this.known = 0; return false; }          // the player was away
    if (this.quiet > 0) { this.quiet -= dt; return false; } this.win[this.n++] = dt; this.sum += dt; if (dt > this.T * 1.4) this.late++;
    if (this.n < 12 || (this.sum < (this.trial > 0 || this.test > 0 || this.late * 3 > this.n ? 450 : 1000) && this.n < N)) return false;
    const n = this.n, t = this.sum, late = this.late / n, J = (this.J = this._job()), m = this._sort(this.win, n)[n >> 1], G = this.gpu, T = this.T, full = this.share[2]; this.ms = t / n; this._fresh(); this._note(t, G);
    if (late <= 0.08 && m < T * 1.3) return this._up(t, late, G, J);
    this.calm = this.ease = 0; if (this.every === 1 && this.D < 15) { this.tired = true; this._rhythm(); return false; }
    if (this.test > 0) { this.test = 0; this.hold = Math.min(LONG, this.hold * 2.5); this.slow++; this._rhythm(); return false; }      // back to the slower rhythm: it was too early
    if (G && G < T * full) {      // the chip was ready in time, so the page itself is busy: a smaller picture would not help it. Three times running (or twice, when nearly every one is late): every second refresh
      this.blind = 0; this.lame += late > 0.4 ? 1.5 : 1; if (this.lame >= 3 && (late > 0.12 || this._work(J) > T * 0.9)) this._more(); return false;
    }
    if (!G && this.seen && ++this.wait < 4) return false; this.wait = 0; return this._down(m, G);      // (it was not asked for a while: its answer is on the way)
  }
  // The heaviest place of the last one to two minutes, as ms at full size
  _note(t, G) { if ((this.age += t) > 6e4) { this.age = 0; this.peak0 = this.peak; this.peak = 0; } if (G) { this.sure += t; this.peak = Math.max(this.peak, G / this._cost(this.scale)); } }
  // (what was measured while loading counts until the ride itself has shown more for a while)
  get most() { return Math.max(this.sure > 12e3 ? 0 : this.guess, this.peak, this.peak0); }
  _down(m, G) {
    const s = this.scale, T = this.T; if (this.trial > 0) { this.rest = Math.min(LONG, this.rest * 2.5); this.roof = s; return this._set(Math.min(this.from, s * 0.96)); }
    let to; if (G) to = this._size(this._cost(s) * T * (this.share[1] + this.share[2]) / 2 / G); else {
      // no word from the chip: does it help at all? After three steps without any effect it is not the size
      if (!this.blind) { this.keep = s; this.was = m; this.blind = 1; } else if (m > this.was * 0.94) { if (++this.blind > 3) { this.blind = 0; if (!this._more()) this.quiet = 30e3; return this._set(this.keep, this.quiet); } } else { this.was = m; this.blind = 1; }
      to = s * (m > T * 1.3 ? 0.87 : 0.93);
    }
    if (s <= this.min * 1.001) { if (++this.low === 2) this.stuck = true; else if (this.low > 4) { this.low = 0; this._more(); } return false; }      // the smallest one is too much: another level, and if there is none, fewer pictures
    this.roof = s; this.rest = Math.min(LONG, this.rest * 2.5); return this._set(Math.max(this.min, clamp(to, s * (G ? 0.72 : 0.85), s * 0.96)));
  }
  _up(t, late, G, J) {
    if (this.trial > 0 && (this.trial -= t) <= 0) { this.trial = 0; if (this.scale > this.roof * 0.99) { this.roof = this.scale * 1.07; this.rest = Math.max(REST, this.rest / 2); } }      // it can do more than was thought
    if (this.test > 0 && (this.test -= t) <= 0) this.hold = Math.max(8e3, this.hold / 2); this.low = 0; this.lame = Math.max(0, this.lame - 1); if (late > 0.03) { this.calm = this.ease = 0; return false; }
    // in the slower rhythm the size stays as it is. When page and chip have been fast enough for the quicker one for a while, that comes back
    if (this.slow) { const Q = this.D * (this.every - 1); this.ease = G && G < Q * 0.7 && this._work(J) < Q * 0.72 ? this.ease + t : 0; if (this.ease > this.hold) { this.slow--; this._rhythm(); this.test = 4000; } return false; }
    this.calm += t; this.rest = Math.max(REST, this.rest - t * 0.05); this.blind = 0; if (this.scale >= this.max || this.trial > 0) return false;
    let to = this.scale * 1.06; if (to > 0.93) to = this.scale < 0.925 ? 0.93 : 1; to = Math.min(this.max, to);
    // by all that is known there is room; perhaps; hardly (but a chip that has slowed down to save power only shows what it can do when it is asked)
    const k = G ? this.most * this._cost(to) / this.T : 0.9; if (this.cool && k > this.share[1]) return false; const wait = to > this.roof * 0.97 || k > 0.97 ? 3 * this.rest : k > this.share[1] ? this.rest : 3e3; if (this.calm < wait) return false;
    const was = this.scale; this._set(to); this.from = was; this.trial = 3000; return true;
  }
  _set(s, quiet = 150) { s = clamp(this._fine(s), this.min, this.max); const was = this.scale; this.scale = s; this.calm = this.trial = this.known = 0; this._fresh(quiet); return s !== was; }
}
