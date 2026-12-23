// Plays the career of a new player with the real functions of the game (rides, stars, gears, goals, levels, shop, presents) and prints what happens when.
//   node tools/economy.mjs                         three players (clever, average, child), 80 minutes each, one line for every ride, then what was dull; about a minute
//   node tools/economy.mjs average 300 7           one of them, minutes of play, seed        … short   only the summary
//   node tools/economy.mjs trails [rides] [ids]    every trail with every player at the beginning and later: points, time, gears, falls, which stars
//   node tools/economy.mjs ways [rides]            gears and experience per minute of the seven ways to play
//   node tools/economy.mjs goals [rides]           how often every goal is reached in one ride, and by whom
//   node tools/economy.mjs tasks [rides] [ids]     the three tasks of every trail: how often somebody gets there who tries for it
// Nobody touches a screen here: the hands are robots that make the mistakes people make. Time on the screens between two rides is counted as REST and MOVE.
import { registerHooks } from 'node:module';
import { pathToFileURL } from 'node:url';

const HOME = new URL('..', import.meta.url), V = new URL('vendor/three/', HOME).href, NATIVE = Date;
registerHooks({ resolve(s, c, next) { if (s === 'three') return { url: V + 'three.module.min.js', shortCircuit: true, format: 'module' }; if (s.startsWith('three/addons/')) return { url: V + 'addons/' + s.slice(13), shortCircuit: true, format: 'module' }; return next(s, c); } });
// A page without a page, and a clock of its own: presents and the trail of the day ask for the date
let clock = NATIVE.UTC(2027, 0, 4, 15, 0, 0); const store = {};
globalThis.localStorage = { getItem: (k) => store[k] ?? null, setItem: (k, v) => { store[k] = v; }, removeItem: (k) => { delete store[k]; } }; globalThis.addEventListener = () => {}; globalThis.location = { search: '' }; globalThis.document = { addEventListener() {}, visibilityState: 'visible' };
globalThis.Date = class extends NATIVE { constructor(...a) { if (a.length) super(...a); else super(clock); } static now() { return clock; } };
const I = (p) => import(new URL(`src/${p}.js`, HOME).href);
const { Game } = await I('game'), { UI } = await I('ui/ui'), { Ways } = await I('ways'), { MODES } = await I('game/modes'), { LEVELS, scanLevels, starsFor, levelById } = await I('game/levels/index'), { Tour } = await I('game/tour'), { Autopilot, Masher } = await I('game/autopilot');
const { Market, STATS } = await I('game/market'), { Save } = await I('core/save'), { READY, SLOTS, BIKES, isFree } = await I('game/garage'), { POOL, dayOf } = await I('game/goals'), { rng, clamp } = await I('core/math'), { rankOf } = await I('game/goals'), { TASKS, FULL } = await I('game/tasks');
for (const l of LEVELS) delete l.soon; await scanLevels();           // (trails that are only waiting for their pictures are counted as open)

const { LANE } = await I('game/track'), L0 = LANE[0], L1 = LANE[1] + 0.45;
const DT = 1 / 60, REST = 15, MOVE = 22;                             // seconds from a finish line to the next start: the same trail again, another trail or a walk through the menu
const TRAILS = LEVELS.filter((l) => l.ready && !l.endless), MAKE = {}; for (const l of TRAILS) MAKE[l.id] = (await I(`game/levels/${l.id}`)).default;

// ---- hands -----------------------------------------------------------------------------------------------------------------
// s: 0 (first time) … 1 (knows it by heart). aim: what this ride is for: 'time', 'score', 'gears' or 'mixed'
export class Hands extends Autopilot {
  constructor(run, { s = 0.5, seed = 1, aim = 'mixed', wish = null } = {}) { super(run, { skill: 1, seed, style: aim !== 'time' && rng(seed + 99)() < 0.25 + 0.5 * s ? 'transfer' : 'mixed' }); this.s = s; this.aim = aim; this.lag = Math.round((0.24 - 0.15 * s) * 60); this.line = []; this.push = true; this.pushT = 0; this.off = 0; this.offT = 0; this.J = null; this.G = null; this.wish = wish; this.wake = 99; this.slow = 0.35 + 0.5 * (1 - s); this.heed = 0.6 + 0.4 * s; if (wish?.up) this.style = 'transfer'; else if (wish) this.style = 'mixed'; }
  free() {
    const { run, r, s, aim } = this, S = run.sim, T = run.track, v = S.speed, p = this.plan, o = super.free(); if (S.grounded) {
      // the jump: seen or not, let go a little too early or too late
      const m = this.nextLip(S.x), d = m ? m.x - S.x : 99; if (m && this.J?.x !== m.x) this.J = { x: m.x, on: r.chance(0.5 + 0.55 * s), e: r.gauss() * 0.07 * (1 - s) }; if (o.action && this.style !== 'transfer') o.action = false; if (m && this.J.on && d < v * 0.5 && d > v * (0.028 + this.J.e)) o.action = true;
      // the pedals: whoever wants a good time pushes all the way, the others forget it again and again
      if ((this.pushT -= DT) < 0) { this.pushT = r.range(0.7, 2.2); this.push = r.chance(aim === 'time' ? 0.72 + 0.28 * s : 0.3 + 0.3 * s); } const f = m && T.features.find((q) => Math.abs(q.lipX - m.x) < 0.2); if (this.push && o.y >= 0) o.y = f?.vmin && d < 12 && v > f.vmin * 1.7 && s > 0.5 ? 0 : 1; else if (o.y > 0 && v > 6 && !(d < 40 && f?.vmin && v < f.vmin)) o.y = r.chance(0.5 + 0.5 * s) ? 1 : 0;
      // the gears: some lines are not seen at all, and the hand is not exact
      const g = T.gears.find((q) => q.x > S.x + 1 && q.x < S.x + 5 + v && !run.taken.has(q.id)); if (g) { if (!this.G || g.x - this.G.x > 5) this.G = { x: g.x, on: r.chance((aim === 'gears' ? 0.7 : aim === 'time' ? 0.45 : 0.55) + 0.5 * s) }; else this.G.x = Math.max(this.G.x, g.x); if (!this.G.on) o.x = 0; } if ((this.offT -= DT) < 0) { this.offT = r.range(0.4, 1.2); this.off = r.gauss() * 0.55 * (1 - s); } o.x = clamp((o.x || 0) + this.off, -1, 1);
      // things in the way: seen in time or not; a log is jumped, the rest passed where there is more room
      const h = run.hazards?.list.find((q) => q.on && !q.hit && q.K.hard && q.x > S.x + 0.5 && q.x < S.x + v * 1.4 && (q.K.low || Math.abs(q.z - run.z) < q.K.half + 0.75)); if (h) { if (this.D?.h !== h) this.D = { h, on: r.chance(0.6 + 0.38 * s), at: 0.33 + r.gauss() * 0.06 * (1 - s), to: h.z - h.K.half - L0 > L1 - h.z - h.K.half ? -1 : 1 }; const far = h.x - S.x; if (this.D.on && h.K.low) { o.action = far > v * this.D.at && far < v * 0.9; } else if (this.D.on) o.x = this.D.to; }
    } else if (this.plan && this.plan !== p) {
      // somebody who has a task in mind does at that jump what it asks for, as well as he can
      { const w = this.wish, X = S.airStart?.x, f = w?.at && T.features.find((q) => w.at.includes(q.title) && X <= q.lipX + 1.5 && X > q.lipX - 9); if (f && r.chance(0.5 + 0.5 * s)) { Object.assign(this.plan, { flip: w.flip ? (r.chance(0.7) ? -1 : 1) : 0, keys: w.keys.map((k, i) => ({ ...k, at: k.at + r() * 0.12 * (1 - s) })), bad: 0 }); this.line.push(o.x); o.x = this.line.length > this.lag ? this.line.shift() : 0; return o; } }
      // in the air: one trick, two, or none; a flip that is let go at the wrong moment ends on the ground
      const q = this.plan, dare = aim === 'score' ? 0.4 + 0.6 * s : aim === 'time' ? 0.15 + 0.45 * s : 0.25 + 0.65 * s; if (!r.chance(dare)) { q.flip = 0; q.keys = []; } if (q.flip && !r.chance(0.35 + 0.65 * s)) q.flip = 0; q.bad = q.flip && r.chance(0.42 * (1 - s) ** 1.4) ? r.range(0.8, 2.4) : 0;
      // the thumb is still pushing somewhere when the wheels leave the ground: half a flip that nobody has asked for
      if (r.chance(0.17 * (1 - s) ** 2)) { q.flip = 0; q.keys = []; q.slip = r.sign(); q.till = r.range(0.35, 0.95); }
    }
    if (!S.grounded && this.plan?.slip) o.y = S.airTime < this.plan.till ? this.plan.slip : 0;
    if (!S.grounded && this.plan?.bad) { const left = Math.PI * 2 - Math.abs(S.spinAir); o.y = left > this.plan.bad ? this.plan.flip : 0; }
    // the warning of somebody who runs behind him is seen or not, and always a little late
    const near = run.hunter?.reach || 0; if (near && !this.near) this.sees = r.chance(this.heed); this.near = near; if (near > this.slow && this.sees) o.y = 1;
    // steering is late by as much as eyes and thumb need
    this.line.push(o.x); o.x = this.line.length > this.lag ? this.line.shift() : 0; return o;
  }
}
// A small child: both thumbs all over the glass, from time to time towards the gears
export class Child { constructor(run, { s = 0, seed = 1, wish = null } = {}) { this.run = run; this.m = new Masher(run, { seed }); this.h = new Hands(run, { s: 0.3 + 0.4 * s, seed: seed + 5, wish }); this.r = rng(seed + 3); this.k = 0; this.own = 0.1 + 0.55 * s; } think() { const a = this.m.think(), b = this.h.think(); if ((this.k -= DT) < 0) { this.k = this.r.range(1, 3.5); this.good = this.r.chance(this.own); } return this.good ? b : a; } }

// Who plays: how good at the start and in the end, after how many rides half of that is learned; what is done between the rides
const WHO = {
  clever: { name: 'Clever', from: 0.55, to: 1, half: 9, make: (run, o) => new Hands(run, o), stay: 0.35, look: 3, other: 5, home: 0.05 },
  average: { name: 'Average', from: 0.2, to: 0.8, half: 22, make: (run, o) => new Hands(run, o), stay: 0.25, look: 5, other: 6, home: 0.1 },
  child: { name: 'Child', from: 0, to: 0.7, half: 40, make: (run, o) => new Child(run, o), stay: 0.12, look: 9, other: 5, home: 0.3 },
};
const KEY = { super: { k: 'super', at: 0.14, len: 0.75 }, nohand: { k: 'nohand', at: 0.14, len: 0.6 }, whip: { k: 'whip', at: 0.14, len: 0.06 }, spin: { k: 'spin', at: 0.14, len: 0.06 }, bar: { k: 'bar', at: 0.14, len: 0.06 } }, MANY = [[], [KEY.bar], [KEY.bar, { ...KEY.whip, at: 0.66 }], [KEY.bar, { ...KEY.whip, at: 0.66 }, { k: 'table', at: 1.36, len: 0.32 }]];
// What a task of a trail means for the thumbs
const wishOf = (t) => (!t || t.way ? null : t.up ? { up: true } : { at: t.all || [t.at], flip: t.flip || 0, keys: t.trick ? [KEY[t.trick]] : MANY[t.tricks || 0] });
const skillOf = (W, rides, known = 0) => clamp(W.from + (W.to - W.from) * (1 - 0.5 ** (rides / W.half)) + Math.min(0.12, known * 0.04), 0, 1);

// ---- the game without its pictures -----------------------------------------------------------------------------------------
const NOTHING = () => {}, deaf = new Proxy({}, { get: (t, k) => (k === 'pts' ? null : NOTHING) });
export class Player {
  constructor(who, seed = 1) {
    clock += 7919;                                                   // (what stands in the way is dealt by the clock: not the same for everybody)
    for (const k in store) delete store[k]; const save = new Save(), g = this.g = Object.create(Game.prototype); this.W = WHO[who]; this.who = who; this.r = rng(seed * 7919 + 13); this.seed = seed;
    Object.assign(g, { save, riders: READY.riders, bodyKit: true, hasGarage: true, state: 'menu', ui: deaf, stage: { calm: NOTHING }, rig: { view: 'behind' }, time: 0, tour: null, demo: null, busy: 0, folk: null, sfx: NOTHING }); g.ways = new Ways(g); Object.defineProperty(g.ways, 'missing', { value: false }); g.market = new Market(save); this.u = Object.assign(Object.create(UI.prototype), { g }); this.rides = 0; this.known = {}; this.sec = 0; this.play = 0;
  }
  get save() { return this.g.save; }
  // One stretch from the start to the finish, or to the end of a ride without one. → what the last screen gets
  stretch(id, aim, most = 240, wish = null) {
    const g = this.g; g.def = levelById(id); g.track = MAKE[id](); g.newRun(); const R = g.run, w = g.ways, s = skillOf(this.W, this.rides, this.known[id] || 0), hands = this.W.make(R, { s, seed: this.seed * 1000 + this.rides * 17 + (g.tour?.stage || 0), aim, wish }); g.state = 'ride'; g.results = null; for (let i = 0; i < 24; i++) R.update(DT, {}); R.go(); let t = 0; const seen = {};
    while (t < most) {
      R.update(DT, w.stop || hands.think()); w.update(DT); t += DT; if (R.state === 'crash' && R.crashT > 0.9 && !R.over) R.respawn();
      for (const e of R.drain()) { w.on(e); seen[e.type] = (seen[e.type] || 0) + 1; if (e.type === 'crash' && g.tour && g.state !== 'finish') { const T = g.tour; if (--T.lives <= 0) { T.done = true; R.over = true; g.state = 'finish'; g.finish(R.result()); } } if (e.type === 'finish') { g.state = 'finish'; g.finish(e.result); } }
      if (g.state === 'finish') break; if (w.over) { g.state = 'finish'; w.finish(R.result()); break; }
    }
    if (g.state !== 'finish') { g.state = 'pause'; if (w.settle()) g.state = 'results'; else g._keep(); } this.known[id] = (this.known[id] || 0) + 1; this.play += t; this.last = { t, seen, s, run: R }; return g.results;
  }
  // A whole ride in one of the ways: → { results, seconds }
  ride(way, id, aim = 'mixed', wish = null) {
    const g = this.g; g.ways.choose(way); if (way === 'day') id = g.ways.day.level; g.tour = way === 'tour' ? new Tour(id) : null; let sec = 0, R = null; if (g.tour) { for (;;) { R = this.stretch(g.tour.map, aim); sec += this.last.t + 5; if (g.tour.done) break; if (g.tour.stage > 10) { g.state = 'pause'; g._endTour(); R = g.results; break; } g.tour.next(); } this.stages = g.tour.stage + 1; g.tour = null; } else { R = this.stretch(id, aim, way === 'free' ? this.r.range(60, 150) : 400, wish); sec = this.last.t + 5; } this.rides++; return { R, sec };
  }
}

const num = (n) => Math.round(n).toLocaleString('de-DE'), mean = (a) => a.reduce((x, y) => x + y, 0) / Math.max(1, a.length), pad = (s, n) => String(s).padEnd(n).slice(0, n), lead = (s, n) => String(s).padStart(n), share = (n) => (n * 100).toFixed(0) + '%';
const stars = (S) => S.map((x) => (x ? '*' : '.')).join('');

// ---- a career --------------------------------------------------------------------------------------------------------------
// What somebody does after a ride is what the game offers: the big button, the goals, the trail of the day; now and then something else.
export function career(who, minutes = 120, seed = 1, tell = console.log) {
  const P = new Player(who, seed), { g, W, r } = P, S = P.save, ways = g.ways, G = ways.goals, U = P.u, big = [], log = [], news = [], count = {}, first = new Set(), gold = new Set(); let min = 0, day = 0, left = 20, id = 'balat', wayN = 0, prev = 0, came = 0; const note = (t, what) => { big.push([min, t, what]); }, open = () => TRAILS.filter((l) => g.unlocked(l));
  const today = () => { const p = G.present(); if (p) { const n = G.take(); log.push(`present ${n}`); } };
  tell(`\n${W.name}, ${minutes} minutes of play, about 20 a day`); tell(`${lead('min', 5)} ${lead('ride', 4)} ${pad('way', 6)}${pad('trail', 11)}${lead('points', 8)} ${lead('sec', 5)} ${lead('gears', 6)} ${pad('fall', 4)} ${pad('stars', 5)} ${lead('all', 3)} ${lead('purse', 6)} ${lead('lv', 3)}  what is new`);
  let want = null, stay = 0; while (min < minutes) {
    if (left <= 0) { day++; left = r.range(14, 26); clock += 864e5; came = min; } log.length = 0; if (P.rides > 0) today();
    // what is ridden now
    let way = 'race', aim = 'mixed'; const D = ways.day, goalWay = G.list.find((q) => q.way && !q.done)?.way; if (P.rides > 3 && !D.done && r.chance(0.3)) way = 'day'; else if (P.rides > 4 && goalWay && P.rides - wayN >= W.look && open().length > 1) { way = goalWay; wayN = P.rides; } else if (P.rides > 5 && r.chance(1 / W.other)) { way = r.pick(['free', 'last', 'chase', 'duel', S.stars() >= 2 ? 'tour' : 'last']); wayN = P.rides; }
    if (way === 'race') { if (want) id = want; const b = S.best(id)?.stars || []; aim = b.length ? (!b[1] && r.chance(0.6) ? 'time' : !b[0] ? 'score' : !b[2] ? 'gears' : 'score') : 'mixed'; } else if (way !== 'day') id = r.pick(open()).id;
    // three stars, but a task of the trail is still open: most people try for it
    let wish = null; if (way === 'race' && (S.best(id)?.stars || []).filter(Boolean).length === 3 && r.chance(0.7)) { const t = TASKS[id].find((q, i) => !((G.S.own?.[id] || 0) >> i & 1)); if (t?.way) { way = t.way; wayN = P.rides; } else wish = wishOf(t); } const big0 = big.length;
    if (way === 'last') aim = 'time'; if (way === 'duel') { const w = ways.best(id, 'duel')?.won || []; ways.S.foe = [0, 1, 2].find((i) => !w[i]) ?? 2; }
    const had = new Set(open().map((l) => l.id)), had0 = S.stars(), xp0 = G.S.xp, lv0 = G.level.level, purse0 = S.d.earned, rank0 = rankOf(lv0), { R, sec } = P.ride(way, id, aim, wish), rid = way === 'day' ? D.level : id, move = way !== 'race' || want !== null || rid !== prev; prev = way === 'race' ? rid : ''; const dt = (sec + (move ? MOVE : REST)) / 60; min += dt; left -= dt; const res = R?.r || P.last.run.result();
    if (way === 'tour') for (let i = 1; i < P.stages; i++) big.push([min - dt * (1 - i / P.stages), 'stage', i]); // (every trail of the tour is something new for him)
    // what it has brought
    for (const l of open()) if (!had.has(l.id)) { log.push(`TRAIL ${l.name}`); note('trail', l.name); } const more = S.stars() - had0; if (more) note('star', more); if (!first.has(way)) { first.add(way); if (way !== 'race') { note('way', way); log.push(`first ${way}`); } } if (way === 'race' && !first.has(rid)) { first.add(rid); note('ride', rid); }
    if (way === 'race' && !gold.has(rid) && (S.best(rid)?.score || 0) >= levelById(rid).goals.gold) { gold.add(rid); log.push('GOLD'); note('gold', rid); } const L = R?.goals; for (const d of L?.done || []) { log.push(`goal "${d.text}" +${d.pay}`); note('goal', d.text); } if (L?.level) { log.push(`level ${L.level.to}${L.level.gift?.item ? ' ' + L.level.gift.item.join('/') : ` +${L.level.gift?.gears}`}`); note('level', L.level.to); if (L.level.gift?.item) note('item', L.level.gift.item.join('/')); if (rankOf(L.level.to) !== rank0) { log.push(`RANK ${rankOf(L.level.to)}`); note('rank', rankOf(L.level.to)); } }
    if (L?.paint) { log.push(`PAINT ${L.paint}`); note('paint', L.paint); } if (R?.news?.score && !R?.news?.first) log.push('record'); if (way === 'duel') { log.push(R.r.win ? `won ${ways.S.foe + 1}` : 'lost'); if (R.news.score) note('win', `${rid} ${ways.S.foe + 1}`); }
    // the shop: a bike is what everybody saves for; who cannot wait buys small things; the rest goes into the bike that is ridden
    const own = S.d.look.bike.model || 'dh', next = BIKES.filter((b) => !g.market.owns(b.id)).sort((a, b) => g.market.price(a.id) - g.market.price(b.id))[0], can = next && S.gears >= g.market.price(next.id); if (can) { g.market.buy(next.id); S.d.look.bike.model = next.id; log.push(`BIKE ${next.name}`); note('bike', next.name); }
    else { const save = next && who !== 'child' ? g.market.price(next.id) * (who === 'clever' ? 0.12 : 0.25) : 0, room = S.gears - save, part = STATS.map((s) => [g.market.cost(own, s.id), s.id]).filter(([c]) => c && c <= room && c < (next ? g.market.price(next.id) * 0.14 : 1e9)).sort((a, b) => a[0] - b[0])[0], thing = SLOTS.flatMap((s) => s.items.map((i) => [i.price, s.id, i.id])).filter(([c, s, i]) => c && c <= room && !S.owns(s, i, c) && !isFree(S.d.look.rider, s, i)).sort((a, b) => b[0] - a[0])[0]; const roll = r(); if (thing && roll < (who === 'child' ? 0.3 : 0.14)) { S.pay(thing[0]); S.own(thing[1], thing[2]); log.push(`buys ${thing[1]}/${thing[2]} ${thing[0]}`); note('part', thing.slice(1).join('/')); } else if (part && roll < (who === 'clever' ? 0.8 : 0.45)) { g.market.tune(own, part[1]); log.push(`tunes ${part[1]} ${part[0]}`); note('tune', part[1]); } }
    news.push([min, big.length > big0]); const c = (count[way] ||= { n: 0, min: 0, gears: 0, xp: 0 }); c.n++; c.min += dt; c.gears += S.d.earned - purse0; c.xp += G.S.xp - xp0;
    tell(`${lead(min.toFixed(1), 5)} ${lead(P.rides, 4)} ${pad(way, 6)}${pad(rid, 11)}${lead(num(res.score), 8)} ${lead(res.time.toFixed(1), 5)} ${lead(`${res.gears}/${way === 'race' ? res.gearsTotal : ''}`, 6)} ${pad(res.crashes || '', 4)} ${pad(way === 'race' ? stars(R.stars) : '', 5)} ${lead(S.stars(), 3)} ${lead(num(S.gears), 6)} ${lead(G.level.level, 3)}  ${log.join(', ')}`);
    // the big button of the last screen: the next trail that still has stars; whoever is close to a star tries again
    const b = S.best(rid)?.stars || []; want = null; if (way === 'race') { const near = b.filter(Boolean).length < 3 && (stay < 4 && r.chance(W.stay) || !b.some(Boolean)); if (near && stay < 6) { stay++; } else { stay = 0; const N = R.unlocked[0] || U.nextFor(rid); want = N && N.id !== rid ? N.id : null; if (r.chance(W.home) || !want) want = r.pick(open()).id; } } else { want = U.nextFor('')?.id || r.pick(open()).id; }
  }
  // ---- what it was like
  const gaps = (kinds, over) => { const at = [0, ...big.filter(([, k]) => !kinds || kinds.includes(k)).map(([m]) => m), min], out = []; for (let i = 1; i < at.length; i++) if (at[i] - at[i - 1] > over) out.push(`${at[i - 1].toFixed(0)}-${at[i].toFixed(0)}`); return out; }, BIG = ['trail', 'star', 'ride', 'way', 'bike', 'item', 'rank', 'gold', 'paint', 'part', 'win'], of = (k) => big.filter((b) => b[1] === k);
  const early = news.filter(([m]) => m <= 12), done = Object.values(G.S.own || {}).reduce((n, b) => n + (b & 1) + (b >> 1 & 1) + (b >> 2 & 1), 0);
  tell(`${W.name}: ${P.rides} rides, ${day + 1} days, ${S.stars()}/${TRAILS.length * 3 + 3} stars, ${gold.size} gold, ${done}/${TRAILS.length * 3} tasks, level ${G.level.level} ${rankOf(G.level.level)}, ${G.S.done} goals, earned ${num(S.d.earned)}, bikes ${S.d.bikes.own.join(' ')}`);
  tell(`   trails: ${of('trail').map(([m, , n]) => `${n} ${m.toFixed(0)}'`).join(', ') || 'none'} | bikes: ${of('bike').map(([m, , n]) => `${n} ${m.toFixed(0)}'`).join(', ') || 'none'} | paints ${of('paint').map(([m, , n]) => `${n} ${m.toFixed(0)}'`).join(', ') || 'none'} | rides with something new in the first 12 minutes: ${early.filter((e) => e[1]).length}/${early.length}`);
  tell(`   more than 10 minutes without anything large: ${gaps(BIG, 10).join(', ') || 'never'} | without a new trail: ${gaps(['trail'], 20).join(', ') || 'never more than 20'} | without anything at all: ${gaps(null, 6).join(', ') || 'never more than 6'}`);
  tell(`   ${Object.entries(count).map(([k, c]) => `${k} ${c.n}x ${(c.gears / c.min).toFixed(0)} gears/min ${(c.xp / c.min).toFixed(0)} xp/min`).join(' | ')}`); return { P, big, min };
}

// ---- tables ----------------------------------------------------------------------------------------------------------------
const quant = (a, q) => { const b = [...a].sort((x, y) => x - y); return b[Math.min(b.length - 1, Math.floor(q * b.length))]; };
function trails(n = 6, only = '') {
  console.log('each player with the skill of the first ride and of a practised one; points: a quarter of the rides below, middle, a quarter above; stars: how often each one is reached in a single ride');
  for (const l of TRAILS.filter((q) => !only || only.split(',').includes(q.id))) { const G = l.goals; console.log(`${l.name} (${num(G.score)} points, ${G.time} s, 90% gears, gold ${num(G.gold)}, need ${l.need})`); for (const [who, W] of Object.entries(WHO)) for (const [k, rides, aim] of [['first', 0, 'mixed'], ['later', 60, 'score'], ['later', 60, 'time'], ['later', 60, 'gears']]) { if (who === 'child' && k === 'later' && aim !== 'score') continue; const sc = [], tm = [], ge = [], fa = [], st = [0, 0, 0]; for (let i = 0; i < n; i++) { const P = new Player(who, i + 1); P.rides = rides; P.stretch(l.id, aim); const r = P.last.run.result(); sc.push(r.score); tm.push(r.time); ge.push(r.gears / r.gearsTotal); fa.push(r.crashes); starsFor(l, r).forEach((x, j) => { st[j] += x ? 1 : 0; }); } console.log(`   ${pad(W.name, 8)}${pad(`${k}, for ${aim}`, 18)} points ${lead(num(quant(sc, 0.25)), 7)} ${lead(num(quant(sc, 0.5)), 7)} ${lead(num(quant(sc, 0.75)), 7)}  time ${quant(tm, 0.25).toFixed(1)} ${quant(tm, 0.5).toFixed(1)} ${quant(tm, 0.75).toFixed(1)}  gears ${share(quant(ge, 0.25))} ${share(quant(ge, 0.5))} ${share(quant(ge, 0.75))}  falls ${mean(fa).toFixed(1)}  stars ${st.map((x) => share(x / n)).join(' ')}`); } }
}
function waysTable(n = 6) {
  console.log('gears and experience per minute, with the time between the rides; without goals and presents'); const ids = TRAILS.map((l) => l.id);
  for (const [who, W] of Object.entries(WHO)) for (const rides of [10, 80]) { const row = []; for (const m of MODES) { let ge = 0, sec = 0, len = []; for (let i = 0; i < n; i++) { const P = new Player(who, i + 1); P.rides = rides; const S = P.save, id = ids[(i * 5 + 1) % ids.length]; for (const l of TRAILS) S.d.best[l.id] = { score: 1e9, time: 1, gears: 999, stars: [true, true, true], trick: 0, trickName: '', runs: 3 }; if (m.id !== 'duel') for (const l of TRAILS) S.d.modes.best[`${m.id}/${l.id}`] = { metres: 1e6, score: 1e9, runs: 3 }; else { P.g.ways.S.foe = 1; for (const l of TRAILS) S.d.modes.best[`duel/${l.id}`] = { won: [true, true, true], runs: 3 }; } P.g.ways.goals.S.on = []; P.g.ways.goals.finish = () => ({ done: [], level: null }); const a = S.d.earned, { sec: t } = P.ride(m.id, id); ge += S.d.earned - a; sec += t + REST; len.push(t); } row.push(`${m.id} ${(ge / sec * 60).toFixed(0)} (${mean(len).toFixed(0)} s)`); } console.log(`${pad(W.name, 8)} after ${lead(rides, 2)} rides: ${row.join('  ')}`); }
}
function goalsTable(n = 8) {
  console.log('share of rides in which the goal is reached in one single ride (small, middle, large); what adds up over several rides: rides needed'); const best = {};
  for (const [who] of Object.entries(WHO)) for (const rides of [3, 60]) { const got = {}, ids = TRAILS.map((l) => l.id); let m = 0; for (let i = 0; i < n; i++) for (const way of ['race', 'last', 'chase', 'duel']) { const P = new Player(who, i + 1); P.rides = rides; const G = P.g.ways.goals; let now = null; const f = G.finish; G.finish = function (r, w, id) { const S = this.S, on = S.on; S.on = []; const x = f.call(this, r, w, id); S.on = on; return x; }; const b = G.begin; G.begin = function (...a) { b.apply(this, a); now = this.now; }; P.ride(way, ids[(i * 7 + 2) % ids.length], way === 'last' ? 'time' : 'score'); m++; for (const g of POOL) { if (g.way && g.way !== way) continue; if (!g.way && way !== 'race') continue; const v = now?.[g.k] || 0; (got[g.k] ||= []).push(v); } } best[`${who} ${rides}`] = got; }
  const col = Object.keys(best); console.log(pad('', 10) + col.map((c) => pad(c, 22)).join('')); for (const g of POOL) console.log(pad(g.k, 10) + col.map((c) => { const L = best[c][g.k] || []; return pad(g.best || g.once ? g.n.map((q) => share(L.filter((v) => v >= q).length / Math.max(1, L.length))).join(' ') : g.n.map((q) => { const a = mean(L); return a ? (q / a).toFixed(1) : '-'; }).join(' ') + ' r', 22); }).join('') + ` ${g.n.join('/')}`);
}

function tasksTable(n = 6, only = '') {
  console.log('how often a task of the trail is done by somebody who tries for it: clever after 40 rides | average after 25 | child after 30'); for (const l of TRAILS.filter((q) => !only || only.split(',').includes(q.id))) for (const [i, t] of TASKS[l.id].entries()) { const row = []; for (const [who, rides] of [['clever', 40], ['average', 25], ['child', 30]]) { let k = 0; for (let j = 0; j < n; j++) { const P = new Player(who, j + 1); P.rides = rides; P.g.ways.S.foe = 0; P.ride(t.way || 'race', l.id, t.way === 'last' || t.way === 'duel' ? 'time' : 'score', wishOf(t)); if (P.g.ways.goals.T.got >> i & 1) k++; } row.push(`${k}/${n}`); } console.log(`${pad(i ? '' : l.name, 11)}${pad(t.text, 46)} ${row.join(' | ')}`); }
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const A = process.argv.slice(2), what = A[0] || 'all'; if (what === 'trails') trails(+A[1] || 6, A[2]); else if (what === 'ways') waysTable(+A[1] || 6); else if (what === 'goals') goalsTable(+A[1] || 8); else if (what === 'tasks') tasksTable(+A[1] || 6, A[2]);
  else { const short = A.includes('short'), B = A.filter((a) => a !== 'short'), who = WHO[B[0]] ? [B[0]] : Object.keys(WHO), N = B.map(Number).filter((n) => n > 0); for (const w of who) career(w, N[0] || 80, N[1] || 1, short ? (t) => { if (/^\n|^[A-Z]|^ {3}\D/.test(t) && !/^\s*min/.test(t)) console.log(t); } : console.log); }
}
void dayOf; void FULL;
