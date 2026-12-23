// Puts a stored game right: one of an older version, a damaged one, one that somebody changed by hand. Pure logic; core/save.js sends everything through here that comes from outside, so that
// no number, list or name can stop the game later or spoil the purse. What cannot be understood is left out or set to its beginning; what was won stays won.
import { RIDERS, SLOTS } from './garage.js';
import { SHOP, STEPS } from './market.js';
import { POOL } from './goals.js';
import { FULL, TASKS } from './tasks.js';

const MOST = 1e9, SLOW = 5999;                                       // more gears than anybody can collect; the time that stands for a broken one (99:59, the next ride beats it)
const some = (v, most = MOST) => (typeof v === 'number' && v > 0 ? Math.min(most, v) : 0), whole = (v, most = MOST) => Math.floor(some(v, most));
const object = (v) => !!v && typeof v === 'object' && !Array.isArray(v), words = (L, most) => (Array.isArray(L) ? [...new Set(L.filter((s) => typeof s === 'string' && s))].slice(-most) : []);
const VALUES = { quality: ['auto', 'low', 'medium', 'high', 'ultra'], help: ['easy', 'normal', 'expert'], dist: ['near', 'mid', 'far'], touch: ['auto', 'on', 'off'], view: ['auto', 'behind', 'side'] }, REACH = { music: [0, 1], sfx: [0, 1], touchSize: [0.6, 1.6] };
// Trails that asked for fewer stars in an earlier version: who had them open keeps them open
const ONCE = { mardin: 1, liman: 3, uludag: 5, galata: 8 };              // the first version
const THEN = { mardin: 1, fener: 2, liman: 3, kapadokya: 4, uludag: 5, midyat: 7, karadeniz: 8, galata: 9, tersane: 11, sarialan: 13, karakoy: 15 };      // those that brought the ways to play. Later ones write down themselves what is open

// d: the stored game, already of the right shape (kinds of values, see merge() in core/save.js); base: a new game; old: as it was stored
export function heal(d, base, old = {}) {
  d.gears = whole(d.gears); d.earned = Math.max(d.gears, whole(d.earned));
  for (const [k, b] of Object.entries(d.best)) {
    if (!object(b)) { delete d.best[k]; continue; }
    b.score = whole(b.score, 1e12); b.time = typeof b.time === 'number' && b.time > 1 && b.time < SLOW ? b.time : SLOW; b.gears = whole(b.gears); b.trick = whole(b.trick, 1e12); if (typeof b.trickName !== 'string') b.trickName = ''; b.runs = Math.max(1, whole(b.runs)); b.stars = [0, 1, 2].map((i) => !!b.stars?.[i]);
  }
  const M = d.modes, G = d.goals, D = d.day, B = d.bikes, L = d.look, S = d.set, stars = Object.values(d.best).reduce((n, b) => n + b.stars.filter(Boolean).length, 0);
  // Records of the other ways to play: a number that is broken starts again
  for (const [k, b] of Object.entries(M.best)) { if (!object(b)) { delete M.best[k]; continue; } for (const q of ['metres', 'score', 'trick', 'air', 'runs']) if (q in b) b[q] = some(b[q], 1e12); if ('trickName' in b && typeof b.trickName !== 'string') b.trickName = ''; if ('won' in b) { b.won = [0, 1, 2].map((i) => !!b.won?.[i]); b.time = b.time > 1 ? b.time : 1e9; } }
  M.foe = Math.min(2, whole(M.foe));
  G.on = (Array.isArray(G.on) ? G.on : []).filter((g, i, A) => object(g) && POOL.some((p) => p.k === g.k) && [0, 1, 2].includes(g.t) && A.findIndex((q) => q?.k === g.k) === i).slice(0, 3).map((g) => ({ ...g, h: some(g.h), r: whole(g.r) }));
  G.old = words(G.old, 9); G.maps = words(G.maps, 12); G.done = whole(G.done); G.xp = whole(G.xp);
  if (whole(G.late)) G.late = whole(G.late, 5000); else delete G.late;      // (experience of rides that the phone has closed)
  // the tasks of the trails (three bits for each) and the aim of the week
  G.own = object(G.own) ? Object.fromEntries(Object.entries(G.own).filter(([k, n]) => TASKS[k] && whole(n) & FULL).map(([k, n]) => [k, whole(n) & FULL])) : {};
  if (object(G.due)) G.due = Object.fromEntries(Object.entries(G.due).filter(([k, n]) => TASKS[k] && whole(n) & FULL).map(([k, n]) => [k, whole(n) & FULL])); else delete G.due;      // (done, not paid yet)
  if (!object(G.week) || !Number.isInteger(G.week.w)) delete G.week; else G.week = { w: G.week.w, h: words(G.week.h, 12), km: some(G.week.km, 1e6), done: G.week.done === true };
  D.n = whole(D.n); D.best = whole(D.best, 1e12); for (const k of ['got', 'trail', 'on']) if (!/^\d{4}-\d\d-\d\d$/.test(D[k])) D[k] = '';
  B.own = [...new Set(['dh', ...words(B.own, 20).filter((id) => SHOP[id])])]; B.paid = words(B.paid, 200); if (!object(B.tried) || !Array.isArray(B.tried.ids)) B.tried = { ...base.bikes.tried, ids: [] };
  for (const [id, u] of Object.entries(B.up)) if (!SHOP[id] || !Array.isArray(u)) delete B.up[id]; else B.up[id] = [0, 1, 2, 3].map((i) => whole(u[i], STEPS));
  if (!RIDERS.some((r) => r.id === L.rider)) L.rider = base.look.rider; if (!/^\d{1,3}$/.test(L.number)) L.number = base.look.number;
  for (const [id, r] of Object.entries(L.riders)) { if (!object(r)) { delete L.riders[id]; continue; } for (const [slot, v] of Object.entries(r)) if (!SLOTS.some((s) => s.id === slot) || !(v === null || (Array.isArray(v) && typeof v[0] === 'string' && typeof v[1] === 'string'))) delete r[slot]; }
  for (const [k, list] of Object.entries(VALUES)) if (!list.includes(S[k])) S[k] = base.set[k];
  for (const [k, [lo, hi]] of Object.entries(REACH)) S[k] = Math.min(hi, Math.max(lo, S[k]));
  // Trails that have been open once stay open, whatever the list asks for today
  d.open = words(d.open, 40); for (const [id, n] of Object.entries(!old?.modes ? ONCE : Array.isArray(old.open) ? {} : THEN)) if (stars >= n && !d.open.includes(id)) d.open.push(id);
  return d;
}
