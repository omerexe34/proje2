// Player progress and settings, kept in localStorage, in the app also in the phone's own store (the game also works when storage is not available).
import { store } from './platform.js';
import { heal } from '../game/heal.js';
export const KEY = 'dik-inis-v1';
export const DEFAULTS = {
  v: 1, gears: 0, earned: 0, seenHelp: false, level: 'balat',
  taught: {},                                                        // tips the player has already followed
  best: {},                                                          // levelId → { score, time, gears, stars, trick }
  trace: {},                                                         // levelId → the fastest run as a thin trace (game/trace.js)
  owned: {},                                                         // 'slot/item' → true
  modes: { pick: 'race', foe: 0, opt: { hazards: true, hunts: true, moon: false }, best: {} },   // ways to play; best: 'last/balat' → record of that way on that trail
  goals: { on: [], old: [], maps: [], done: 0, xp: 0 },              // game/goals.js: the three goals (k: kind, t: how hard, h: how far), finished ones, experience
  open: [],                                                          // trails that have been open once: they stay open
  day: { got: '', n: 0, trail: '', on: '', best: 0 },                // last present, presents so far, trail of the day: finished on, best score of
  bikes: { own: ['dh'], up: {}, paid: [], tried: { day: '', ids: [] } },                        // game/market.js: bikes of the player, tuning (id → steps of the four stats), payments, test rides of the day
  look: { rider: 'kaan', number: '61', bike: { paints: {} }, riders: {} },   // riders: id → { slot: { item, color } }
  set: { music: 0.7, sfx: 0.9, quality: 'auto', help: 'normal', ctl: 2, dist: 'mid', shake: true, vibrate: true, touch: 'auto', view: 'auto', touchSize: 1, swap: false },
};
const clone = (o) => JSON.parse(JSON.stringify(o));
// Takes over a stored game. A value of the wrong kind is left out, so that a damaged save can never stop the game from starting.
const kind = (v) => (v === null ? 'null' : Array.isArray(v) ? 'array' : typeof v);
const merge = (a, b) => { if (kind(b) !== 'object') return a; for (const k of Object.keys(b)) { const v = b[k]; if (v === undefined || v === null || (typeof v === 'number' && !isFinite(v))) continue; if (k in a && kind(a[k]) !== kind(v)) continue; if (kind(v) === 'object' && kind(a[k]) === 'object') merge(a[k], v); else a[k] = v; } return a; };
const sound = (d) => { for (const [k, b] of Object.entries(d.best)) if (kind(b) !== 'object' || !Array.isArray(b.stars)) delete d.best[k]; for (const [k, r] of Object.entries(d.look.riders)) if (kind(r) !== 'object') delete d.look.riders[k]; else if (r.helmet?.[0] === 'keci') r.helmet[0] = 'karbon'; for (const [k, b] of Object.entries(d.modes.best)) if (kind(b) !== 'object') delete d.modes.best[k]; for (const [k, u] of Object.entries(d.bikes.up)) if (!Array.isArray(u)) delete d.bikes.up[k]; if (!Array.isArray(d.bikes.tried.ids)) d.bikes.tried = { day: '', ids: [] }; if (d.owned['helmet/keci']) { delete d.owned['helmet/keci']; d.owned['helmet/karbon'] = true; }   // (a helmet of the first versions was replaced)
  // Once there was one paint for all bikes: the one that was ridden keeps it, unless it is only the colour everybody began with
  const B = d.look.bike; if (kind(B.paint) === 'string' && B.paint !== 'kirmizi') B.paints[B.model || 'v'] = B.paint; delete B.paint; for (const [k, v] of Object.entries(B.paints)) if (kind(v) !== 'string') delete B.paints[k]; return d; };

export class Save {
  constructor() { this.d = clone(DEFAULTS); try { const s = store.get(KEY); if (s) { const o = JSON.parse(s); heal(sound(merge(this.d, o)), DEFAULTS, o); if (!o.bikes) this._first(o); if (!(o.set?.ctl >= 2)) { this.d.set.help = o.set?.help === 'expert' ? 'expert' : 'normal'; this.d.set.ctl = 2; this.d.taught = {}; /* the controls changed: everybody starts with the new ones and their tips */ } } } catch { this.d = clone(DEFAULTS); /* damaged */ } this.text = JSON.stringify(this.d); }
  // A game from before the shop: the two bikes that were free then stay the player's, and so does the one that was ridden
  _first(o) { this.d.bikes.own = ['dh', 'v']; if (!o.look?.bike?.model) this.d.look.bike.model = 'v'; }
  write() { clearTimeout(this._t); this._t = setTimeout(() => this.flush(), 200); }
  flush() { clearTimeout(this._t); this.d.at = Date.now(); store.set(KEY, (this.text = JSON.stringify(this.d))); }
  // The page goes away: only what has not been written yet (a second tab with the game may have a newer save by now, and this old one must not wipe it out)
  leave() { if (JSON.stringify(this.d) !== this.text) this.flush(); }
  // Back in this tab: what another one has written in the meantime is taken over. → true: there was something newer
  again() {
    try { const s = store.get(KEY); if (!s || s === this.text) return false; const o = JSON.parse(s); if (!(o.at > (this.d.at || 0))) return false; clearTimeout(this._t); this.d = heal(sound(merge(clone(DEFAULTS), o)), DEFAULTS, o); this.text = JSON.stringify(this.d); return true; } catch { return false; /* damaged: this one is better */ }
  }
  reset() { this.d = clone(DEFAULTS); this.flush(); }
  export() { return clone(this.d); }
  import(d) { this.d = heal(sound(merge(clone(DEFAULTS), d)), DEFAULTS, d); this.write(); }

  get gears() { return this.d.gears; }
  pay(n) { if (!(n >= 0) || this.d.gears < n) return false; this.d.gears -= n; this.write(); return true; }
  // (never a number that is none: it would eat up the purse)
  earn(n) { if (!(n > 0) || !isFinite(n)) return; this.d.gears += n; this.d.earned += n; this.write(); }
  owns(slot, item, price = 0) { return !price || !!this.d.owned[`${slot}/${item}`]; }
  own(slot, item) { this.d.owned[`${slot}/${item}`] = true; this.write(); }
  best(level) { return this.d.best[level] || null; }
  // Records of the other ways to play (game/modes.js)
  mode(id, level) { return this.d.modes.best[`${id}/${level}`] || null; }
  keep(id, level, rec) { if (!rec) return; this.d.modes.best[`${id}/${level}`] = rec; this.write(); }
  stars() { return Object.values(this.d.best).reduce((a, b) => a + (b.stars?.filter(Boolean).length || 0), 0); }
  // Stores a finished run; returns what is new about it
  record(level, r, stars) {
    const b = this.d.best[level], n = { first: !b, score: !b || r.score > b.score, time: !b || r.time < b.time, stars: stars.map((s, i) => s && !b?.stars?.[i]) }, old = b || { score: 0, time: 1e9, gears: 0, stars: [false, false, false], trick: 0, trickName: '' };
    this.d.best[level] = { score: Math.max(old.score, r.score), time: Math.min(old.time, r.time), gears: Math.max(old.gears, r.gears), stars: stars.map((s, i) => s || old.stars[i]), trick: Math.max(old.trick, r.bestTrick || 0), trickName: (r.bestTrick || 0) > old.trick ? r.bestTrickName : old.trickName, runs: (old.runs || 0) + 1 }; this.write(); return n;
  }
}
