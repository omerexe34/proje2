// The garage screen: choose a rider, dress them, colour the bike. The rider stands behind the panel and can be turned with a finger.
import { icon } from './icons.js';
import { Shop } from './shop.js';
import { COLORS, RIDERS, colorById, isFree, lookOf, tabs } from '../game/garage.js';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const el = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const bar = (n) => `<i class="pips">${[1, 2, 3, 4, 5].map((i) => `<b class="${i <= n ? 'on' : ''}"></b>`).join('')}</i>`;
const swatch = (c, on, slot) => `<button class="sw ${on ? 'on' : ''}" data-a="color:${c.id}" aria-label="${esc(c.name)}" title="${esc(c.name)}" style="background:linear-gradient(${slot === 'bike' ? 120 : 160}deg, ${c.c[0]} 0 52%, ${c.c[1]} 52% 78%, ${c.c[2]} 78%)"></button>`;

export function garageScreen(ui) {
  const g = ui.g, save = g.save, d = save.d, T = tabs(g.bodyKit); let tab = ui.gtab && T.some((t) => t.id === ui.gtab) ? ui.gtab : 'rider';
  const n = el(`<div class="scr garage"><div class="gtop"><button class="quiet" data-a="back">${icon('goleft')}Geri</button><div class="purse"><span>${icon('gear')}<b></b></span></div></div><div class="gbox"><div class="gtabs">${T.map((t) => `<button data-a="tab:${t.id}">${esc(t.name)}</button>`).join('')}</div><div class="gbody"></div><div class="acts"></div></div></div>`);
  const shop = new Shop(g, (c, on) => swatch(c, on, 'bike')), swap = () => g.changeRider(), body = n.querySelector('.gbody'), purse = n.querySelector('.purse b'), look = () => lookOf(save), mine = () => (d.look.riders[d.look.rider] ||= {});
  const has = (slot, it) => save.owns(slot, it.id, it.price) || isFree(d.look.rider, slot, it.id);
  // A tap on something not bought yet only puts it on; the button below buys it. Leaving the tab, the rider or the garage takes it off again.
  const drop = () => { if (shop.leave()) swap(); if (!save.tryOn) return false; save.tryOn = null; g.dress(); return true; }, trying = () => save.tryOn?.[tab], item = (id) => T.find((q) => q.id === tab)?.items?.find((q) => q.id === id);
  const foot = () => { const own = tab === 'bike' && shop.foot(); if (own) { n.querySelector('.acts').innerHTML = own; return; } const t = trying(), it = t && item(t[0]), miss = it ? it.price - d.gears : 0; n.querySelector('.acts').innerHTML = it ? `<button data-a="off">Vazgeç</button><button class="go" data-a="buy" ${miss > 0 ? 'disabled' : ''}>${miss > 0 ? `${icon('gear')}${miss} dişli eksik` : `Satın al: ${icon('gear')}${it.price}`}</button>` : '<button class="go" data-a="play">Sür</button>'; };
  const paint = () => {
    foot(); ui.gtab = tab; purse.textContent = d.gears.toLocaleString('tr-TR'); for (const b of n.querySelectorAll('.gtabs button')) b.classList.toggle('on', b.dataset.a === 'tab:' + tab); g.garageFocus(tab);
    if (tab === 'rider') { body.innerHTML = `<div class="gitems">${RIDERS.filter((r) => g.riders.includes(r.id)).map((r) => `<button class="gitem who ${r.id === d.look.rider ? 'on' : ''}" data-a="rider:${r.id}"><strong>${esc(r.name)}</strong><em>${esc(r.line)}</em><span>Hız${bar(r.bars.hiz)}</span><span>Takla${bar(r.bars.takla)}</span><span>Sağlam${bar(r.bars.saglam)}</span></button>`).join('')}</div>`; return; }
    if (tab === 'bike') { body.innerHTML = shop.body(); return; } const t = T.find((q) => q.id === tab), cur = look()[tab], items = t.items || [];
    const card = (it) => { const on = cur?.[0] === it.id, own = has(tab, it); return `<button class="gitem ${on ? 'on' : ''} ${on && !own && trying() ? 'try' : ''} ${own ? '' : 'buy'} ${!own && d.gears < it.price ? 'poor' : ''}" data-a="item:${it.id}"><strong>${esc(it.name)}</strong><em>${esc(it.line || '')}</em>${own ? `<span>${on ? 'Takılı' : 'Tak'}</span>` : `<span class="price">${icon('gear')}${it.price}</span>`}</button>`; };
    body.innerHTML = `${items.length > 1 || t.optional ? `<div class="gitems">${t.optional ? `<button class="gitem none ${cur ? '' : 'on'}" data-a="item:"><strong>Yok</strong><em>${esc(t.name)} takma</em></button>` : ''}${items.map(card).join('')}</div>` : ''}${cur ? `<div class="gsw">${(t.colors || COLORS).map((c) => swatch(c, c.id === cur[1], tab)).join('')}</div>` : ''}`; body.querySelector('.gitem.on')?.scrollIntoView({ block: 'nearest', inline: 'center' });
  };
  // the chosen card is always in sight; the row stays where the finger left it as long as that is the case
  const draw = () => {
    const x = body.querySelector('.gitems')?.scrollLeft || 0, was = draw.tab; draw.tab = tab; paint();
    requestAnimationFrame(() => { for (const [row, on] of [[body.querySelector('.gitems'), body.querySelector('.gitem.on')], [n.querySelector('.gtabs'), n.querySelector('.gtabs .on')]]) { if (!row || !on) continue; if (row.className === 'gitems') row.scrollLeft = was === tab ? x : 0; const r = row.getBoundingClientRect(), o = on.getBoundingClientRect(); if (o.left < r.left + 8 || o.right > r.right - 8) row.scrollLeft += o.left + o.width / 2 - r.left - r.width / 2; } });
  };
  ui._on(n, {
    back: () => g.leaveGarage(), play: () => g.leaveGarage(true), tab: (id) => { if (id !== tab) drop(); tab = id; draw(); }, off: () => { drop(); draw(); },
    test: () => { if (!g.testRide(shop.seen)) g.sfx('uiDeny'); }, tune: (id) => { shop.arm = shop.arm === id ? '' : id; draw(); }, up: () => { if (!shop.tune()) { g.sfx('uiDeny'); return; } g.sfx('medal'); draw(); }, pay: async () => { if (await shop.pay(draw)) { g.sfx('medal'); n.querySelector('.gitem.on')?.classList.add('got'); } },
    buy: () => { if (tab === 'bike') { if (!shop.buy()) { g.sfx('uiDeny'); return; } g.sfx('medal'); g.sfx('cheer', { gain: 0.6 }); draw(); n.querySelector('.gitem.on')?.classList.add('got'); return; } const t = trying(), it = t && item(t[0]); if (!it || !save.pay(it.price)) { g.sfx('uiDeny'); return; } save.own(tab, it.id); mine()[tab] = t; save.tryOn = null; save.write(); g.sfx('medal'); draw(); n.querySelector('.gitem.on')?.classList.add('got'); },
    rider: async (id) => { if (id === d.look.rider) return; save.tryOn = save.tryBike = null; d.look.rider = id; save.write(); draw(); await g.changeRider(); },
    item: async (id) => {
      if (tab === 'bike') { const other = shop.look(id); draw(); if (other) await swap(); return; }
      if (!id) { save.tryOn = null; mine()[tab] = null; save.write(); draw(); g.dress(); return; }
      const c = look()[tab]?.[1] || (tab === 'helmet' ? 'fabrika' : look().jersey?.[1] || 'gece'); if (has(tab, item(id))) { save.tryOn = null; mine()[tab] = [id, c]; save.write(); } else save.tryOn = { [tab]: [id, c] }; draw(); g.dress();
    },
    color: (id) => {
      if (trying()) { trying()[1] = id; draw(); g.dress(); return; } if (tab === 'bike') { d.look.bike.paint = id; const S = g.run.sim; for (const b of [S.ch, S.rd]) b.vy -= 0.9; /* the new bike bounces once */ } else mine()[tab] = [look()[tab][0], id]; save.write(); draw(); g.dress();
    },
  }); draw(); void colorById; return n;
}
