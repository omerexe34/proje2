// The endless ride: all trails one after the other with three lives. A crash costs one; a trail finished without a fall gives one back, a trail
// with fewer than NEED tricks costs one (nobody wins by just watching). Every trail is a little faster, forgives less at the landing and pays
// 10 % more than the one before. Score, gears and statistics go on from trail to trail.
import { LEVELS } from './levels/index.js';

export const LIVES = 3, NEED = 3;
const SUM = ['time', 'gears', 'gearsTotal', 'crashes', 'tricks', 'flips', 'perfect', 'gaps', 'gapsTotal', 'smashed'], MAX = ['maxSpeed', 'maxAir', 'bestAir', 'manual', 'longest'];
export class Tour {
  constructor(first) { this.maps = LEVELS.filter((l) => l.ready && !l.endless).map((l) => l.id); this.shift = Math.max(0, this.maps.indexOf(first)); this.lives = LIVES; this.stage = 0; this.score = 0; this.sum = {}; this.done = false; }
  get map() { return this.maps[(this.stage + this.shift) % this.maps.length]; }
  get bonus() { return 1 + 0.1 * this.stage; }
  get pace() { return 1 + 0.06 * this.stage; }                       // top speed and pedal power
  get hard() { return Math.min(5, this.stage); }                     // see BikeSim: the buttons keep working the same
  // Settles the lives at the finish; `why` tells the display what happened
  settle(r) { this.why = r.tricks < NEED ? 'lazy' : r.crashes ? 'fell' : this.lives < LIVES ? 'back' : 'full'; this.lives += { lazy: -1, back: 1 }[this.why] || 0; this.done = this.lives <= 0; }
  // Adds a finished (or ended) trail to the total
  add(r) { const S = this.sum; for (const k of SUM) S[k] = (S[k] || 0) + (r[k] || 0); for (const k of MAX) S[k] = Math.max(S[k] || 0, r[k] || 0); if ((r.bestTrick || 0) > (S.bestTrick || 0)) { S.bestTrick = r.bestTrick; S.bestTrickName = r.bestTrickName; } this.score += Math.round(r.score * this.bonus); }
  next() { this.stage++; }
  result() { return { ...this.sum, score: this.score, stages: this.stage }; }
}
