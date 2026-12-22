// Player progress and settings, kept in localStorage, in the app also in the phone's own store (the game also works when storage is not available).
import { store } from './platform.js';
export const KEY = 'dik-inis-v1';
export const DEFAULTS = {
  v: 1, gears: 0, earned: 0, seenHelp: false, level: 'balat',
  taught: {},                                                        // tips the player has already followed
  best: {},                                                          // levelId → { score, time, gears, stars, trick }
  owned: {},                                                         // 'slot/item' → true
  look: { rider: 'kaan', number: '61', bike: { paint: 'fabrika' }, riders: {} },   // riders: id → { slot: { item, color } }
  set: { music: 0.7, sfx: 0.9, quality: 'auto', help: 'easy', shake: true, vibrate: true, touch: 'auto', view: 'auto', touchSize: 1, swap: false },
};
const clone = (o) => JSON.parse(JSON.stringify(o));
const merge = (a, b) => { for (const k of Object.keys(b || {})) if (b[k] && typeof b[k] === 'object' && !Array.isArray(b[k]) && a[k] && typeof a[k] === 'object') merge(a[k], b[k]); else if (b[k] !== undefined) a[k] = b[k]; return a; };

export class Save {
  constructor() { this.d = clone(DEFAULTS); try { const s = store.get(KEY); if (s) merge(this.d, JSON.parse(s)); } catch { /* damaged */ } }
  write() { clearTimeout(this._t); this._t = setTimeout(() => this.flush(), 200); }
  flush() { clearTimeout(this._t); this.d.at = Date.now(); store.set(KEY, JSON.stringify(this.d)); }
  reset() { this.d = clone(DEFAULTS); this.flush(); }
  export() { return clone(this.d); }
  import(d) { this.d = merge(clone(DEFAULTS), d); this.write(); }

  get gears() { return this.d.gears; }
  pay(n) { if (this.d.gears < n) return false; this.d.gears -= n; this.write(); return true; }
  earn(n) { this.d.gears += n; this.d.earned += n; this.write(); }
  owns(slot, item, price = 0) { return !price || !!this.d.owned[`${slot}/${item}`]; }
  own(slot, item) { this.d.owned[`${slot}/${item}`] = true; this.write(); }
  best(level) { return this.d.best[level] || null; }
  stars() { return Object.values(this.d.best).reduce((a, b) => a + (b.stars?.filter(Boolean).length || 0), 0); }
  // Stores a finished run; returns what is new about it
  record(level, r, stars) {
    const b = this.d.best[level], n = { first: !b, score: !b || r.score > b.score, time: !b || r.time < b.time, stars: stars.map((s, i) => s && !b?.stars?.[i]) }, old = b || { score: 0, time: 1e9, gears: 0, stars: [false, false, false], trick: 0, trickName: '' };
    this.d.best[level] = { score: Math.max(old.score, r.score), time: Math.min(old.time, r.time), gears: Math.max(old.gears, r.gears), stars: stars.map((s, i) => s || old.stars[i]), trick: Math.max(old.trick, r.bestTrick || 0), trickName: (r.bestTrick || 0) > old.trick ? r.bestTrickName : old.trickName, runs: (old.runs || 0) + 1 }; this.write(); return n;
  }
}
