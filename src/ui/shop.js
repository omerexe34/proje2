// The bike tab of the garage: the shop. The bikes, what they can do, tuning, a ride to try one, paying with gears and, when a store is connected, with money (logic: game/market.js).
import { icon, lineIcon } from './icons.js';
import { BIKES, bikeOf } from '../game/garage.js';
import { BARS } from '../game/market.js';
import { dots } from '../core/math.js';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])), num = dots;
// A spot on the button in the menu: there is a bike the player can pay for, and has not seen it since
const best = (g) => Math.max(0, ...BIKES.filter((b) => !g.market.owns(b.id) && g.market.price(b.id) <= g.save.d.gears).map((b) => g.market.price(b.id)));
export const shopBadge = (g) => (best(g) > (g.save.d.taught.shop || 0) ? '<i class="spot"></i>' : ''), shopSeen = (g) => { g.save.d.taught.shop = best(g); };
// On the last screen of a test ride
// The bike of a test ride
export const lent = (g) => BIKES.find((q) => q.id === g.save.trial);
export const tried = (g) => { const id = g.save.trial, b = id && BIKES.find((q) => q.id === id); return b ? `<div class="nx"><span>${esc(b.name)} hoşuna gitti mi?</span><button data-a="garage">${icon('gear')}${num(g.market.price(id))}</button></div>` : ''; };

// The button that pays; while the gears do not suffice it shows how far they reach
export const buyFor = (price, gears, act, word) => (gears < price ? `<button class="go far" data-a="${act}" disabled style="--have:${Math.floor(gears / price * 100)}%">${icon('gear')}${num(price - gears)} eksik</button>` : `<button class="go" data-a="${act}">${word}${icon('gear')}${num(price)}</button>`);

export class Shop {
  constructor(g) { this.g = g; this.M = g.market; this.arm = ''; this.word = ''; shopSeen(g); }
  // The bike on the stand: one's own, or one that is only looked at
  get seen() { return bikeOf(this.g.save); }
  // The bikes: picture, name, what only this one can do, price. Below: how it compares with the player's own. shot(slot, id): picture of an article, '' if there is none
  models(shot = () => '') {
    const id = this.seen, M = this.M, own = this.g.save.d.look.bike.model || BIKES[0].id, line = BIKES.find((b) => b.id === id)?.line || '', diff = id === own ? '' : M.against(id, own).map((d) => `${d.name} ${d.more > 0 ? '+' : '−'}${Math.abs(d.more)}`).join(', ');
    return `<div class="gitems">${BIKES.map((b) => { const on = b.id === id, mine = M.owns(b.id), pic = shot('bike', b.id); return `<button class="gitem bk ${pic ? 'pic' : ''} ${on ? 'on' : ''} ${mine ? '' : 'buy'}" data-a="item:${b.id}" aria-pressed="${on}">${pic}<strong>${esc(b.name)}</strong><span>${mine ? (on ? 'Seçili' : 'Senin') : icon('gear') + num(M.price(b.id))}</span><em>${esc(M.gift(b.id))}</em></button>`; }).join('')}</div><p class="gsay">${diff ? `<b>${diff}</b>` : esc(line)}</p>`;
  }
  // What the bike on the stand can do, and what each step costs: always four rows of twelve parts
  tuning() {
    const id = this.seen, M = this.M, own = M.owns(id);
    const bar = (b) => { const arm = own && this.arm === b.id, at = b.base + b.up, parts = Array.from({ length: BARS }, (_, i) => `<b class="${i < at ? 'on' : arm && i === at ? 'new' : i >= b.base + 5 ? 'no' : ''}"></b>`).join(''), row = `<span>${b.name}</span><i>${parts}</i>`; return own && b.next ? `<button class="tn ${arm ? 'arm' : ''}" data-a="tune:${b.id}" aria-pressed="${arm}" aria-label="${b.name}: geliştir, ${b.next} dişli">${row}<em>${icon('gear')}${b.next}</em></button>` : `<div class="tn">${row}${own ? '<em class="end">Tam</em>' : ''}</div>`; };
    return `<div class="tune${own ? '' : ' show'}">${M.bars(id).map(bar).join('')}</div>`;
  }
  // The buttons below: '' = the usual ones. A price that is still out of reach fills up
  foot() {
    const S = this.g.save, M = this.M, id = this.seen, gears = S.d.gears; if (this.word) return `<p class="word">${esc(this.word)}</p>`;
    if (!M.owns(id)) { const p = M.price(id), m = M.money(id); return `${M.canTry(id) ? '<button data-a="test">Bir tur dene</button>' : '<button data-a="off">Vazgeç</button>'}${buyFor(p, gears, 'buy', m ? '' : 'Satın al ')}${m ? `<button class="go cash" data-a="pay">${esc(m)}</button>` : ''}`; }
    if (this.arm) { const b = M.bars(id).find((q) => q.id === this.arm); if (b?.next) return `<button data-a="off">Vazgeç</button>${buyFor(b.next, gears, 'up', 'Geliştir ')}`; this.arm = ''; }
    return '';
  }
  // Something else is looked at. → true: another bike has to be put on the stand
  look(id) { const S = this.g.save; this.arm = ''; this.word = ''; if (id === this.seen) return false; if (this.M.owns(id)) { S.tryBike = null; S.d.look.bike.model = id; S.write(); } else S.tryBike = id; return true; }
  // Leaves the tab: a bike that has not been bought goes back to its place. → true: another bike has to be put on the stand
  leave() { const S = this.g.save; this.arm = this.word = ''; if (!S.tryBike) return false; S.tryBike = null; return true; }
  _mine(id) { const S = this.g.save; S.tryBike = null; S.d.look.bike.model = id; S.write(); }
  buy() { const id = this.seen; if (!this.M.buy(id)) return false; this._mine(id); return true; }
  // (one step for each tap: the second one of a quick double tap would pay for the next, dearer step as well)
  tune() {
    const id = this.seen, a = this.arm, now = performance.now(); if (now - (this.did ?? -1e3) < 350 || !this.M.tune(id, a)) return false; this.did = now; if (!this.M.cost(id, a)) this.arm = ''; return true;
  }
  // With money: the store shows its own window; afterwards the bike is there, or a line says why not
  async pay(again) { const id = this.seen; this.word = 'Mağaza açılıyor…'; again(); const r = await this.M.pay(id); this.word = ''; if (r === 'done') this._mine(id); else if (r === 'wait') this.word = 'Ödeme onay bekliyor. Onaylanınca bisiklet garajında olacak.'; else if (r === 'error') this.word = 'Mağazaya ulaşılamadı. Para çekilmedi.'; again(); if (this.word) setTimeout(() => { if (this.word) { this.word = ''; again(); } }, 4200); return r === 'done'; }
}
