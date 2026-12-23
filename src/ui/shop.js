// The bike tab of the garage: the shop. The bikes, what they can do, tuning, a ride to try one, paying with gears and, when a store is connected, with money (logic: game/market.js).
import { icon, lineIcon } from './icons.js';
import { BIKES, bikeOf } from '../game/garage.js';
import { BARS } from '../game/market.js';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])), num = (n) => n.toLocaleString('tr-TR');
// A spot on the button in the menu: there is a bike the player can pay for
export const shopBadge = (g) => (BIKES.some((b) => !g.market.owns(b.id) && g.market.price(b.id) <= g.save.d.gears) ? '<i class="spot"></i>' : '');
// On the last screen of a test ride
export const tried = (g) => { const id = g.save.trial, b = id && BIKES.find((q) => q.id === id); return b ? `<div class="note">${lineIcon('bike')}<span>${esc(b.name)} hoşuna gitti mi?</span><button data-a="garage">${icon('gear')}${num(g.market.price(id))}</button></div>` : ''; };

export class Shop {
  constructor(g) { this.g = g; this.M = g.market; this.arm = ''; this.word = ''; }
  // The bike on the stand: one's own, or one that is only looked at
  get seen() { return bikeOf(this.g.save); }
  // The bikes. shot(slot, id): picture of an article, '' if there is none
  models(shot = () => '') {
    const id = this.seen, M = this.M, gears = this.g.save.d.gears; return `<div class="gitems">${BIKES.map((b) => { const on = b.id === id, mine = M.owns(b.id), p = M.price(b.id), pic = shot('bike', b.id); return `<button class="gitem bk ${pic ? 'pic' : ''} ${on ? 'on' : ''} ${mine ? '' : 'buy'} ${!mine && gears < p ? 'poor' : ''}" data-a="item:${b.id}">${pic}<strong>${esc(b.name)}</strong>${pic ? '' : `<em>${esc(b.line)}</em>`}${mine ? `<span>${on ? 'Seçili' : 'Senin'}</span>` : `<span>${icon('gear')}${num(p)}</span>`}</button>`; }).join('')}</div>${shot('bike', id) ? `<p class="gsay">${esc(BIKES.find((b) => b.id === id)?.line || '')}</p>` : ''}`;
  }
  // What the bike on the stand can do, and what each step costs
  tuning() {
    const id = this.seen, M = this.M, own = M.owns(id), gears = this.g.save.d.gears;
    const bar = (b) => { const arm = own && this.arm === b.id, parts = Array.from({ length: BARS }, (_, i) => `<b class="${i < b.base ? 'on' : i < b.base + b.up ? 'up' : arm && i === b.base + b.up ? 'new' : i >= b.base + 5 ? 'no' : ''}"></b>`).join(''), name = `<span>${b.name}</span>`; return own && b.next ? `<button class="tn ${arm ? 'arm' : ''} ${gears < b.next ? 'poor' : ''}" data-a="tune:${b.id}" aria-label="${b.name}: geliştir, ${b.next} dişli">${name}<em>${icon('gear')}${b.next}</em><i>${parts}</i></button>` : `<div class="tn">${name}<em>${own ? 'Tam' : ''}</em><i>${parts}</i></div>`; };
    return `<p class="gline">${esc(BIKES.find((b) => b.id === id)?.name || '')}</p><div class="tune">${M.bars(id).map(bar).join('')}</div>`;
  }
  // The buttons below: '' = the usual ones
  foot() {
    const S = this.g.save, M = this.M, id = this.seen, gears = S.d.gears, short = (n) => `${icon('gear')}${num(n - gears)} eksik`; if (this.word) return `<p class="word">${esc(this.word)}</p>`;
    if (!M.owns(id)) { const p = M.price(id), m = M.money(id), poor = gears < p; return `${M.canTry(id) ? '<button data-a="test">Dene</button>' : '<button data-a="off">Vazgeç</button>'}<button class="go" data-a="buy" ${poor ? 'disabled' : ''}>${m ? `${icon('gear')}${num(p)}` : poor ? short(p) : `Satın al ${icon('gear')}${num(p)}`}</button>${m ? `<button class="go cash" data-a="pay">${esc(m)}</button>` : ''}`; }
    if (this.arm) { const b = M.bars(id).find((q) => q.id === this.arm); if (b?.next) return `<button data-a="off">Vazgeç</button><button class="go" data-a="up" ${gears < b.next ? 'disabled' : ''}>${gears < b.next ? short(b.next) : `Geliştir ${icon('gear')}${b.next}`}</button>`; this.arm = ''; }
    return '';
  }
  // Something else is looked at. → true: another bike has to be put on the stand
  look(id) { const S = this.g.save; this.arm = ''; this.word = ''; if (id === this.seen) return false; if (this.M.owns(id)) { S.tryBike = null; S.d.look.bike.model = id; S.write(); } else S.tryBike = id; return true; }
  // Leaves the tab: a bike that has not been bought goes back to its place. → true: another bike has to be put on the stand
  leave() { const S = this.g.save; this.arm = this.word = ''; if (!S.tryBike) return false; S.tryBike = null; return true; }
  _mine(id) { const S = this.g.save; S.tryBike = null; S.d.look.bike.model = id; S.write(); }
  buy() { const id = this.seen; if (!this.M.buy(id)) return false; this._mine(id); return true; }
  tune() { const id = this.seen, a = this.arm; if (!this.M.tune(id, a)) return false; if (!this.M.cost(id, a)) this.arm = ''; return true; }
  // With money: the store shows its own window; afterwards the bike is there, or a line says why not
  async pay(again) { const id = this.seen; this.word = 'Mağaza açılıyor…'; again(); const r = await this.M.pay(id); this.word = ''; if (r === 'done') this._mine(id); else if (r === 'wait') this.word = 'Ödeme onay bekliyor. Onaylanınca bisiklet garajında olacak.'; else if (r === 'error') this.word = 'Mağazaya ulaşılamadı. Para çekilmedi.'; again(); if (this.word) setTimeout(() => { if (this.word) { this.word = ''; again(); } }, 4200); return r === 'done'; }
}
