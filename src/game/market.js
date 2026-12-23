// The bike shop: what every bike can do, what it costs, how far it has been improved, which ones belong to the player. Pure logic; kept in save.d.bikes.
// Bikes cost gears. They can be sold for real money as well: PRODUCTS are the articles as they are entered in the Play Console and in App Store Connect, and a
// provider (src/core/shop.js) does the talking with the store. Without a provider nothing of that is seen anywhere; docs/mobil/SATIS.md says how to switch it on.
//   provider: { products(ids) → [{ id, price: '₺149,99' }], buy(id) → { id, transaction } | { id, pending } | null (thought better of it), owned() → [{ id, transaction }],
//               refresh(): asks the store afresh, tidy(): what has to be done at every start }
export const STATS = [{ id: 'speed', name: 'Hız' }, { id: 'jump', name: 'Zıplama' }, { id: 'grip', name: 'Tutuş' }, { id: 'tough', name: 'Sağlamlık' }];
export const BARS = 12, STEPS = 5;                                   // a bar has 12 parts, 5 of them can be added by tuning
const EVEN = 4;                                                      // with this many parts a bike rides as the trails were made for
// base: speed, jump, grip, toughness as the bike is sold · dear: how much its tuning costs
export const SHOP = {
  dh: { price: 0, base: [4, 4, 4, 5], dear: 0.7 },
  v: { price: 1500, base: [6, 4, 6, 5], dear: 1 },
  t: { price: 4500, base: [5, 7, 5, 6], dear: 1.2 },
  c: { price: 9000, base: [7, 6, 7, 6], dear: 1.5 },
};
const COST = [60, 120, 220, 380, 600], ten = (n) => Math.round(n / 10) * 10;
// What one part of a bar brings (good robot riders on ten trails: a full bar of speed saves 1 to 2 seconds and nobody falls more often; from 1.16 on the longest jumps are overshot, so nothing goes beyond MOST)
const PART = { speed: { topSpeed: 0.015, power: 0.032 }, jump: { pop: 0.024, spin: 0.014 }, grip: { grip: 0.030 }, tough: { tough: 0.045 } }, MOST = { topSpeed: 1.16, power: 1.34, pop: 1.28, spin: 1.34, grip: 1.36, tough: 1.66 };
// What only this bike can do: reach = how far away it pulls the gears, spin = how fast it turns in the air, rush = how long the Deli Mod lasts
export const GIFT = {
  dh: { line: 'İlk bisikletin, her yola gelir', does: {} },
  v: { line: 'Dişlileri uzaktan çeker', does: { reach: 1.9 } },
  t: { line: 'Takla ve 360 daha hızlı döner', does: { spin: 1.15 } },
  c: { line: 'Deli Mod 9 değil, 14 saniye sürer', does: { rush: 14 / 9 } },
};

export const PRODUCTS = [{ id: 'bike_yaman', bike: 'v' }, { id: 'bike_zipkin', bike: 't' }, { id: 'bike_fisek', bike: 'c' }];

export class Market {
  constructor(save, now = () => new Date()) { this.save = save; this.now = now; this.provider = null; this.prices = {}; this.busy = false; }
  get S() { return this.save.d.bikes; }
  owns(id) { return !SHOP[id]?.price || this.S.own.includes(id); }
  price(id) { return SHOP[id]?.price || 0; }
  // Buys it for gears
  buy(id) { if (this.owns(id) || !this.save.pay(this.price(id))) return false; return this._add(id); }
  _add(id) { if (!this.S.own.includes(id)) this.S.own.push(id); this.save.write(); return true; }

  // ---- tuning --------------------------------------------------------------------------------------------------------------
  _i(stat) { return STATS.findIndex((s) => s.id === stat); }
  level(id, stat) { return Math.min(STEPS, this.S.up[id]?.[this._i(stat)] || 0); }
  // Gears for the next step, 0 when there is none
  cost(id, stat) { const l = this.level(id, stat); return l < STEPS ? ten(COST[l] * (SHOP[id]?.dear || 1)) : 0; }
  tune(id, stat) { const c = this.cost(id, stat), i = this._i(stat); if (i < 0 || !c || !this.owns(id) || !this.save.pay(c)) return false; const u = this.S.up[id] || (this.S.up[id] = [0, 0, 0, 0]); u[i] = (u[i] || 0) + 1; this.save.write(); return true; }
  // [{ id, name, base, up, next }] for the bars
  bars(id) { const B = SHOP[id] || SHOP.dh; return STATS.map((s, i) => ({ ...s, base: B.base[i], up: this.level(id, s.id), next: this.cost(id, s.id) })); }
  // The talents of the rider (game/garage.js) on this bike, as the ride wants them
  stats(rider, id) {
    const r = { ...rider }; for (const b of this.bars(id)) for (const [k, v] of Object.entries(PART[b.id])) r[k] = (r[k] || 1) * (1 + v * (b.base + b.up - EVEN));
    for (const [k, v] of Object.entries(GIFT[id]?.does || {})) r[k] = (r[k] || 1) * v; for (const [k, v] of Object.entries(MOST)) if (r[k] > v) r[k] = v; return r;
  }
  // What only this bike can do, in one line; how much better or worse its bars are than those of another one: [{ id, name, more }]
  gift(id) { return GIFT[id]?.line || ''; }
  against(id, mine) { const A = this.bars(id), B = this.bars(mine); return A.map((a, i) => ({ id: a.id, name: a.name, more: a.base + a.up - B[i].base - B[i].up })).filter((d) => d.more); }

  // ---- one ride to try it --------------------------------------------------------------------------------------------------
  _day() { const t = this.now(); return `${t.getFullYear()}-${t.getMonth() + 1}-${t.getDate()}`; }
  canTry(id) { const T = this.S.tried; return !this.owns(id) && !(T.day === this._day() && T.ids.includes(id)); }
  try(id) { if (!this.canTry(id)) return false; const d = this._day(); if (this.S.tried.day !== d) this.S.tried = { day: d, ids: [] }; this.S.tried.ids.push(id); this.save.trial = id; this.save.write(); return true; }

  // ---- real money ----------------------------------------------------------------------------------------------------------
  // The store is there: what do things cost, and has something been bought that is not in this save (a new phone, a purchase that was cut off)?
  async connect(provider) { this.provider = null; if (!provider) return false; const L = await provider.products(PRODUCTS.map((p) => p.id)); this.prices = Object.fromEntries(L.filter((p) => p.price).map((p) => [p.id, p.price])); if (!Object.keys(this.prices).length) return false; this.provider = provider; await provider.tidy?.().catch?.(() => {}); await this.restore(); return true; }
  // Price of a bike in the money of the player, or '' when it is not sold for money
  money(id) { const p = PRODUCTS.find((q) => q.bike === id); return this.provider && p ? this.prices[p.id] || '' : ''; }
  // → 'done', 'no' (the player has changed their mind), 'wait' (paid later, for example by a parent) or 'error'
  async pay(id) {
    const p = PRODUCTS.find((q) => q.bike === id); if (!this.money(id) || this.busy) return 'error'; this.busy = true;
    try { const r = await this.provider.buy(p.id); if (!r) return 'no'; if (r.pending) return 'wait'; return this._grant(r) || this.owns(id) ? 'done' : 'error'; } catch (e) { console.warn('shop: ' + (e?.message || e)); return 'error'; } finally { this.busy = false; }
  }
  // The button for it: asks the store afresh. → number of bikes that came back, or -1 when the store cannot be reached
  async again() { if (!this.provider || this.busy) return -1; this.busy = true; try { await this.provider.refresh?.(); return await this.restore(); } catch (e) { console.warn('shop: ' + (e?.message || e)); return -1; } finally { this.busy = false; } }
  // Everything this player has ever paid for. → number of bikes that came back
  async restore() { if (!this.provider) return 0; let n = 0; for (const r of await this.provider.owned()) if (this._grant(r)) n++; return n; }
  // Hands over what has been paid, once for every payment
  _grant({ id, transaction }) { const p = PRODUCTS.find((q) => q.id === id), had = p && this.S.own.includes(p.bike); if (!p) return false; if (transaction && !this.S.paid.includes(transaction)) this.S.paid.push(transaction); this._add(p.bike); return !had; }
}
