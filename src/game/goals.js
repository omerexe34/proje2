// Something to do in every ride: three goals at a time, levels, a present for every day and the trail of the day. Pure logic; what is kept lies in save.d.goals and save.d.day.
// The three tasks every trail has of its own are in tasks.js; they are counted, told and paid here like the others.
//   const G = new Goals(save);  G.begin(way, level) before a ride · G.on(event, run) for every event · G.watch(run) now and then · G.finish(result, way, level) at its end
// on() and watch() return the goal that has just been reached, or null; finish() returns { done: [goals], level: { from, to, gift } | null } for the last screen.
import { clamp, dots } from '../core/math.js';
import { FULL, tasksOf, TASK_PAY, TASK_XP, TrailTasks } from './tasks.js';

const N = dots;
// n: how much, for beginners, for the experienced, for masters · best: the best single one counts, once: all in one ride, otherwise it adds up over the rides · way: only there
export const POOL = [
  { k: 'flip1', best: true, once: true, n: [1, 4, 8], text: (n) => (n > 1 ? `Bir sürüşte ${n} takla at` : 'Bir takla at') },
  { k: 'flips', n: [6, 18, 40], text: (n) => `Toplam ${n} takla at` },
  { k: 'super', n: [2, 6, 14], text: (n) => `${n} kez Superman yap` },
  { k: 'spin', n: [2, 7, 16], text: (n) => `${n} kez 360 at` },
  { k: 'whip', n: [2, 6, 14], text: (n) => `${n} kez Tailwhip yap` },
  { k: 'nohand', n: [2, 7, 15], text: (n) => `${n} kez No-Hander yap` },
  { k: 'combo', best: true, n: [2, 3, 4], text: (n) => `Tek atlayışta ${n} hareket yap` },
  { k: 'air', best: true, n: [1.8, 2.2, 2.5], unit: ' sn', text: (n) => `Tek atlayışta ${String(n).replace('.', ',')} saniye havada kal` },
  { k: 'gears', once: true, n: [40, 70, 95], text: (n) => `Bir sürüşte ${n} dişli topla` },
  { k: 'smash', n: [5, 15, 35], text: (n) => `${n} kasa ya da saksı kır` },
  { k: 'transfer', n: [2, 7, 16], text: (n) => `${n} kez duvara ya da çatıya çık` },
  { k: 'transfer1', once: true, n: [1, 2, 3], text: (n) => (n < 2 ? 'Bir sürüşte duvara ya da çatıya çık' : `Bir sürüşte ${n} kez duvara ya da çatıya çık`) },
  { k: 'clean', n: [1, 2, 4], text: (n) => (n > 1 ? `${n} yarışı hiç düşmeden bitir` : 'Bir yarışı hiç düşmeden bitir') },
  { k: 'speed', best: true, n: [68, 74, 78], unit: ' km/sa', text: (n) => `${n} km/sa hıza çık` },
  { k: 'crazy', n: [1, 4, 10], text: (n) => (n > 1 ? `Deli Mod’u ${n} kez aç` : 'Deli Mod’u aç') },
  { k: 'escape', n: [3, 8, 16], text: (n) => `Dayıdan ya da köpekten ${n} kez kaç` },
  { k: 'dodge', n: [2, 6, 14], text: (n) => `${n} terlikten kaç` },
  { k: 'perfect', n: [15, 45, 100], text: (n) => `${n} kusursuz iniş yap` },
  { k: 'points', best: true, n: [4000, 9000, 18000], text: (n) => `Tek atlayışta ${N(n)} puan al` },
  { k: 'score', best: true, end: true, n: [30000, 80000, 140000], text: (n) => `Bir yarışta ${N(n)} puan topla` },
  { k: 'last', way: 'last', best: true, n: [400, 800, 1500], unit: ' m', text: (n) => `Ölene Kadar’da ${N(n)} m git` },
  { k: 'chase', way: 'chase', best: true, n: [600, 1400, 2600], unit: ' m', text: (n) => `Dayıdan Kaç’ta ${N(n)} m git` },
  { k: 'duel', way: 'duel', n: [1, 3, 6], text: (n) => (n > 1 ? `${n} düello kazan` : 'Bir düello kazan') },
  { k: 'near', way: 'last', n: [2, 5, 12], text: (n) => `${n} engeli kıl payı geç` },
  { k: 'maps', best: true, n: [2, 3, 5], text: (n) => `${n} farklı parkurda sür` },
];
const byKind = (k) => POOL.find((g) => g.k === k), PAY = [40, 80, 150], XP = [100, 180, 300];
const FIRST = [['flip1', 0], ['gears', 0], ['transfer', 0]];         // the three of a new player: jump, collect, leave the street

// ---- levels ----------------------------------------------------------------------------------------------------------------
export const RANKS = [[1, 'Çaylak'], [5, 'Çırak'], [10, 'Kalfa'], [16, 'Usta'], [24, 'Yokuş Ustası'], [35, 'Efsane']];
export const rankOf = (lv) => RANKS.filter(([n]) => lv >= n).pop()[1];
const need = (lv) => 220 + 45 * (lv - 1);                            // experience from this level to the next
// xp in all → { level, have, need }
export function levelOf(xp) { let lv = 1, x = xp; while (x >= need(lv) && lv < 99) x -= need(lv++); return { level: lv, have: Math.floor(x), need: need(lv) }; }
// Every fifth level brings a piece of equipment, the others gears. Who has it already gets gears for it
const GIFTS = { 5: ['goggles', 'hafif'], 10: ['knee', 'sert'], 15: ['helmet', 'enduro'], 20: ['chest', 'yaris'], 25: ['helmet', 'retro'], 30: ['neck', 'karbon'], 40: ['helmet', 'karbon'] };
export const giftAfter = (lv) => { const n = Object.keys(GIFTS).map(Number).find((k) => k > lv); return n ? { level: n, item: GIFTS[n] } : null; };

// ---- every day -------------------------------------------------------------------------------------------------------------
export const PRESENTS = [40, 60, 80, 100, 120, 150, 300];             // seven days, then from the beginning; a day missed does no harm
export const dayOf = (t = new Date()) => `${t.getFullYear()}-${String(t.getMonth() + 1).padStart(2, '0')}-${String(t.getDate()).padStart(2, '0')}`;
const hash = (s) => { let h = 2166136261; for (const c of s) h = Math.imul(h ^ c.charCodeAt(0), 16777619); h ^= h >>> 13; return Math.imul(h, 0x5bd1e995) >>> 0; };
// What is different on the trail of the day (game/modes.js, Daily)
export const RULES = [
  { id: 'fast', name: 'Hızlı gün', line: 'bisiklet çok daha hızlı' }, { id: 'moon', name: 'Ay günü', line: 'yer çekimi az, atlayışlar uzun' }, { id: 'busy', name: 'Kalabalık gün', line: 'yol engel dolu' },
  { id: 'gold', name: 'Bol dişli günü', line: 'her dişli iki sayılır' }, { id: 'flow', name: 'Deli gün', line: 'Deli Mod iki kat hızlı dolar' },
];
// The same for everybody on the same date. list: ids of the trails
export function trailOf(day, list) { const h = hash(day), L = list[h % list.length], R = RULES[(h >>> 8) % RULES.length]; return { day, level: L, rule: R.id, pay: 120 }; }

// ---- every week ------------------------------------------------------------------------------------------------------------
// One larger aim from Monday to Sunday, the same for everybody: each asks for something else than the same ride again. Nothing is lost when it stays open, on Monday the next one is there
export const WEEKS = [
  { k: 'ways', n: 5, text: 'Bu hafta 5 farklı biçimde sür' }, { k: 'km', n: 25, unit: ' km', text: 'Bu hafta 25 km sür' }, { k: 'trails', n: 6, text: 'Bu hafta 6 farklı parkurda sür' }, { k: 'days', n: 3, text: 'Bu hafta 3 gün Günün Parkuru’nu bitir' },
], WEEK_PAY = 250, WEEK_XP = 400;
export const weekOf = (day) => { const [y, m, d] = day.split('-').map(Number); return Math.floor((Date.UTC(y, m - 1, d) / 864e5 + 3) / 7); };

// What several rides have brought, told on one last screen: goals and presents together, from the first level to the last one, every paint (ids with a comma between them)
const sum = (a, b) => (a && b ? { gears: (a.gears || 0) + (b.gears || 0), item: b.item || a.item } : a || b || null);
export const both = (A, B) => ({ done: [...A.done, ...B.done], level: A.level && B.level ? { ...B.level, from: A.level.from, gift: sum(A.level.gift, B.level.gift) } : B.level || A.level || null, paint: [A.paint, B.paint].filter(Boolean).join() });

export class Goals {
  constructor(save) { this.save = save; this.now = {}; this.way = 'race'; this.T = new TrailTasks(); this.wait = []; this._fill(); }
  get S() { return this.save.d.goals; }
  get level() { return levelOf(this.S.xp); }
  // The three goals as they are shown
  get list() { return this.S.on.map((g) => { const P = byKind(g.k), n = P.n[g.t], have = Math.min(n, this._have(g, P)); return { k: g.k, text: P.text(n), n, have, unit: P.unit || '', share: clamp(have / n, 0, 1), pay: PAY[g.t], done: have >= n || !!g.done, way: P.way || '', swap: !g.done && (g.r || 0) >= 3 }; }); }
  _have(g, P) { const v = this.now[g.k] || 0; return P.once ? Math.max(g.h || 0, v) : P.best ? Math.max(g.h || 0, v) : (g.h || 0) + v; }
  // (on "Kolay" the game keeps the rider on the street: no goal sends him to a wall or a roof)
  _can(k) { return !(k.startsWith('transfer') && this.easy); }
  _fill() {
    const S = this.S, lv = this.level.level; S.on = (S.on || []).filter((g) => byKind(g.k) && this._can(g.k) && g.t >= 0 && g.t < 3).slice(0, 3); if (!S.done && !S.on.length) S.on = FIRST.filter(([k]) => this._can(k)).map(([k, t]) => ({ k, t, h: 0 }));
    while (S.on.length < 3) { const n = S.done + S.on.length, r = hash(`${n}/${S.xp}/${S.on.map((g) => g.k).join()}`), old = new Set([...(S.old || []), ...S.on.map((g) => g.k)]), free = POOL.filter((p) => !old.has(p.k) && this._can(p.k) && !(p.way && S.on.some((g) => byKind(g.k).way))), P = free[r % free.length], t = lv < 4 ? 0 : lv < 9 ? (r >>> 9) % 2 : lv < 16 ? 1 : 1 + (r >>> 9) % 2; if (P.k === 'maps') S.maps = []; S.on.push({ k: P.k, t, h: 0 }); }
  }

  // ---- one ride ------------------------------------------------------------------------------------------------------------
  begin(way = 'race', level = '') { this.now = {}; this.way = way || 'race'; this.map = level; this.told = new Set(); this.won = []; this.wait.length = 0; this.T.begin(level, this.way, (this.S.own?.[level] || 0) | (this.S.due?.[level] || 0), this.easy); }
  get easy() { return this.save.d.set?.help === 'easy'; }
  // A task is done: written down at once, for the phone may close the game before the ride is over. It is paid at the end of this ride, or of the next one
  _due(t) { if (!t) return; this.wait.push(t); const D = (this.S.due ||= {}); D[this.map] = (D[this.map] || 0) | this.T.got; this.save.write(); }
  // The phone had closed the game in the middle of a ride. g: `now` of that ride. It goes on …
  back(g) { for (const k in g) if (byKind(k) && g[k] > 0 && Number.isFinite(g[k])) this.now[k] = g[k]; this.fresh = true; }
  // … or it ended there: what it has brought is kept, and is paid and shown at the end of the next ride (nobody would see a new level at the start of the game)
  late(g, level, metres) {
    const S = this.S, m = metres > 0 && metres < 1e5 ? metres : 0; this.begin('left', level); this.back(g); if (m > 120) { S.maps = [...(S.maps || []).filter((k) => k !== level), level].slice(-12); this._max('maps', S.maps.length); }
    for (const q of S.on) { const P = byKind(q.k), h = this._have(q, P); if (h >= P.n[q.t]) q.done = true; else if (!P.once) q.h = h; }
    if (m >= 120) { S.late = (S.late || 0) + Math.round(12 + Math.min(120, m / 25)); this._week().km += m / 1000; } this.now = {}; this.save.write();
  }
  // (a goal and a task of the trail in the same moment: one after the other)
  on(e, run) { this._due(this.T.on(e, run)); return this._on(e, run) || this.wait.shift() || null; }
  watch(run) { this._due(this.T.watch(run)); return this._watch(run) || this.wait.shift() || null; }
  _add(k, v = 1) { this.now[k] = (this.now[k] || 0) + v; this.fresh = true; } _max(k, v) { if (v > (this.now[k] || 0)) { this.now[k] = v; this.fresh = true; } }
  _on(e, run) {
    switch (e.type) {
      case 'land': { const s = e.scored; if (e.grade === 'perfect' && e.air > 0.6) this._add('perfect'); this._max('air', Math.round(e.air * 10) / 10); if (s) { const f = Math.abs(s.flips || 0); if (f) { this._add('flip1', f); this._add('flips', f); } this._max('combo', s.tricks || 0); this._max('points', s.points || 0); } break; }
      case 'trickDone': if (e.id === 'super' || e.id === 'spin' || e.id === 'whip' || e.id === 'nohand') this._add(e.id); else if (e.id === 'tuck') this._add('nohand'); break;
      case 'gear': this._add('gears'); break; case 'smash': this._add('smash'); break; case 'transfer': if (e.name === 'Sokağa dönüş') return null; this._add('transfer'); this._add('transfer1'); break; case 'crazy': this._add('crazy'); break;
      case 'folk': if (e.what === 'escape') this._add('escape'); else if (e.what === 'miss') this._add('dodge'); break;
      case 'hazard': if (e.what === 'near') this._add('near'); break; default: return null;
    } return this._look(run);
  }
  _watch(run) { this._max('speed', Math.round(run.maxSpeed * 3.6)); if (this.way === 'last' || this.way === 'chase') this._max(this.way, Math.floor(run.metres)); return this._look(run); }
  // Has one just been reached? Every one is told once
  _look() { if (!this.fresh) return null; this.fresh = false; for (const g of this.S.on) { const P = byKind(g.k); if (this.told?.has(g.k) || g.done || P.end) continue; if (this._have(g, P) >= P.n[g.t]) { this.told.add(g.k); g.done = true; return { text: P.text(P.n[g.t]), pay: PAY[g.t] }; } } return null; }
  // The ride is over: goals that are reached are paid, new ones take their place
  finish(r, way = this.way, level = this.map) {
    const S = this.S; if (way === 'race' || way === 'day') { if (!r.crashes) this._add('clean'); this._max('score', r.score); } if (way === 'duel' && r.win) this._add('duel'); if (r.metres > 120 || way === 'race') { S.maps = (S.maps || []).filter((m) => m !== level); S.maps.push(level); if (S.maps.length > 12) S.maps.shift(); this._max('maps', S.maps.length); } this.watch({ maxSpeed: r.maxSpeed || 0, tricks: { stats: r }, metres: r.metres || 0 });
    // a start that went wrong and was tried again after a few metres is no ride: it brings no experience, and no goal is given up for it
    const short = r.metres < 120;
    const from = this.level.level, done = [], left = []; for (const g of S.on) { const P = byKind(g.k), h = this._have(g, P); if (g.done || h >= P.n[g.t]) { done.push({ text: P.text(P.n[g.t]), pay: PAY[g.t] }); S.xp += XP[g.t]; S.done++; S.old = [...(S.old || []), g.k].slice(-9); this.save.earn(PAY[g.t]); if (g.k === 'maps') S.maps = []; } else { g.h = P.once ? 0 : h; if (!short) g.r = (g.r || 0) + 1; if (!(g.r >= 14)) left.push(g); else S.old = [...(S.old || []), g.k].slice(-9); /* too hard for now: another one */ } }
    S.xp += S.late || 0; delete S.late;
    // the tasks of this trail and the aim of the week
    const O = (S.own ||= {}), W = this._week(), A = WEEKS[W.w % WEEKS.length]; let paint = '';
    const due = { ...S.due, [level]: (S.due?.[level] || 0) | this.T.finish(r, way) }; delete S.due;
    for (const id in due) { const had = O[id] || 0, all = had | due[id], L = tasksOf(id, this.easy); if (all === had || !L.length) continue; L.forEach((t, i) => { if ((all & ~had) >> i & 1) { done.push({ text: t.text, pay: TASK_PAY }); S.xp += TASK_XP; this.save.earn(TASK_PAY); } }); O[id] = all; if (all === FULL) paint = [paint, id].filter(Boolean).join(); }
    if (!W.done) { const add = (v) => { if (!W.h.includes(v)) W.h.push(v); }; W.km += (r.metres || 0) / 1000; if (way !== 'left') { if (A.k === 'ways') add(way); else if (A.k === 'trails') add(level); else if (A.k === 'days' && way === 'day') add(dayOf()); } if ((A.k === 'km' ? W.km : W.h.length) >= A.n) { W.done = true; done.push({ text: A.text, pay: WEEK_PAY }); S.xp += WEEK_XP; this.save.earn(WEEK_PAY); } }
    S.xp += short ? 0 : Math.round(12 + Math.min(120, (r.metres || 700) / 25)); S.on = left; this.now = {}; const to = this.level.level; let gift = null; for (let l = from + 1; l <= to; l++) gift = sum(gift, this._gift(l)); this._fill(); this.save.write(); return { done, level: to > from ? { from, to, rank: rankOf(to), gift } : null, paint };
  }
  _week(w = weekOf(dayOf())) { const S = this.S; if (S.week?.w !== w) S.week = { w, h: [], km: 0, done: false }; return S.week; }
  // The aim of this week and the tasks of a trail, as rows like those of `list`
  get week() { const W = this._week(), A = WEEKS[W.w % WEEKS.length], have = W.done ? A.n : Math.min(A.n, A.k === 'km' ? Math.floor(W.km * 10) / 10 : W.h.length); return { k: 'week', text: A.text, n: A.n, have, unit: A.unit || '', share: have / A.n, pay: WEEK_PAY, done: W.done, way: '', swap: false }; }
  own(id) { const bits = (this.S.own?.[id] || 0) | (this.S.due?.[id] || 0) | (this.map === id ? this.T.got : 0); return tasksOf(id, this.easy).map((t, i) => { const done = !!(bits >> i & 1); return { k: 'own', text: t.text, n: 1, have: done ? 1 : 0, unit: '', share: done ? 1 : 0, pay: TASK_PAY, done, way: t.way || '', swap: false }; }); }
  // The first of them that is still to be done, or null
  next(id) { return this.own(id).find((t) => !t.done) || null; }
  // Whose three tasks are done: the paint of that trail belongs to the player
  full(id) { return this.S.own?.[id] === FULL; }
  // The player wants another goal (after three rides without success): one that is not harder
  swap(k) { const S = this.S, i = S.on.findIndex((g) => g.k === k), g = S.on[i]; if (!g || (g.r || 0) < 3) return false; S.on.splice(i, 1); S.old = [...(S.old || []), k].slice(-9); this._fill(); const n = S.on.pop(); n.t = Math.min(n.t, g.t); S.on.splice(i, 0, n); this.save.write(); return true; }
  _gift(lv) { const it = GIFTS[lv]; if (it && !this.save.owns(it[0], it[1], 1)) { this.save.own(...it); return { item: it }; } const n = it ? 300 : 40 + 10 * Math.min(lv, 30); this.save.earn(n); return { gears: n }; }

  // ---- every day -----------------------------------------------------------------------------------------------------------
  get D() { return this.save.d.day; }
  // The present that waits today, or null
  // (days that lie behind the last present bring none: setting the clock to and fro would empty the bank. Was the clock wrong by days when it was taken, it counts as the one of today)
  present(day = dayOf()) { const D = this.D; if (D.got > day && Date.parse(D.got) - Date.parse(day) > 1.5 * 864e5) D.got = day; return D.got >= day ? null : { n: PRESENTS[D.n % 7], at: D.n % 7 }; }
  take(day = dayOf()) { const p = this.present(day), D = this.D; if (!p) return 0; D.got = day; D.n++; this.save.earn(p.n); return p.n; }
  trail(list, day = dayOf()) { const t = trailOf(day, list), { name, line } = RULES.find((r) => r.id === t.rule); return { ...t, name, line, done: this.D.trail === day, best: this.D.on === day ? this.D.best : 0 }; }
  // The trail of the day has been finished. → gears for it (once a day)
  daily(r, t, day = dayOf()) { const D = this.D; if (D.on !== day) { D.on = day; D.best = 0; } D.best = Math.max(D.best, r.score); if (D.trail === day) { this.save.write(); return 0; } D.trail = day; this.save.earn(t.pay); return t.pay; }
}
