// The best run of the player on a trail, kept as a thin trace: when was the front wheel where? One time for every STEP metres and one for the finish, about 180 letters for a trail
// (save.d.trace). While racing it tells where that run would be now (the pale dot on the line of the trail) and by how much the player is ahead or behind (at the checkpoints).
const STEP = 10, MOST = 36 * 36 - 1;                                 // a step is two letters: hundredths of a second, so at most 12.95 s

// A trail that has been built anew has other times: the trace of the old one must not be used any more
const mark = (track) => `${Math.round(track.finishX - track.startX)}.${track.features.length}.${track.checkpoints.length}`;

export class Trace {
  // old: what has been kept of the best run, or nothing
  constructor(track, old = null) { this.x0 = track.startX; this.end = track.finishX; this.n = Math.ceil((this.end - this.x0) / STEP) + 1; this.id = mark(track); this.t = []; this.best = read(old, this.id, this.n); this.i = 0; }
  _at(i) { return Math.min(this.x0 + i * STEP, this.end); }
  // Every picture of the ride. A fall may put the rider back: the first time counts
  add(x, time) { while (this.t.length < this.n && x >= this._at(this.t.length)) this.t.push(time); }
  // How much later than the best run is somebody who is at x now? Less than 0: ahead. null: nothing to compare with
  gap(x, time) { const B = this.best; if (!B) return null; const i = Math.min(this.n - 2, Math.max(0, Math.floor((x - this.x0) / STEP))), a = this._at(i), u = Math.min(1, Math.max(0, (x - a) / (this._at(i + 1) - a))); return time - (B[i] + (B[i + 1] - B[i]) * u); }
  // Where was the best run at this time? null: there is none
  where(time) { const B = this.best; if (!B) return null; if (time < B[this.i]) this.i = 0; while (this.i < this.n - 1 && B[this.i + 1] <= time) this.i++; const i = this.i; if (i === this.n - 1) return this.end; const a = this._at(i); return a + (this._at(i + 1) - a) * Math.max(0, time - B[i]) / Math.max(1e-3, B[i + 1] - B[i]); }
  // For the save, when a run has reached the finish as the fastest one
  pack() { if (this.t.length < this.n) return null; let s = '', sum = 0; for (let i = 1; i < this.n; i++) { const d = Math.min(MOST, Math.max(0, Math.round(this.t[i] * 100) - sum)); sum += d; s += d.toString(36).padStart(2, '0'); } return { id: this.id, t: s }; }
}
function read(old, id, n) { if (!old || old.id !== id || typeof old.t !== 'string' || old.t.length !== 2 * (n - 1)) return null; const B = [0]; for (let i = 0; i < old.t.length; i += 2) { const d = parseInt(old.t.slice(i, i + 2), 36); if (!(d >= 0)) return null; B.push(B[B.length - 1] + d / 100); } return B; }
