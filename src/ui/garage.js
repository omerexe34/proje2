// The garage screen: choose a rider, dress them, colour the bike. The rider stands behind the panel and can be turned with a finger.
import { icon } from './icons.js';
import { COLORS, RIDERS, colorById, isFree, lookOf, tabs } from '../game/garage.js';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const el = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const bar = (n) => `<i class="pips">${[1, 2, 3, 4, 5].map((i) => `<b class="${i <= n ? 'on' : ''}"></b>`).join('')}</i>`;
const swatch = (c, on, slot) => `<button class="sw ${on ? 'on' : ''}" data-a="color:${c.id}" aria-label="${esc(c.name)}" title="${esc(c.name)}" style="background:linear-gradient(${slot === 'bike' ? 120 : 160}deg, ${c.c[0]} 0 52%, ${c.c[1]} 52% 78%, ${c.c[2]} 78%)"></button>`;

export function garageScreen(ui) {
  const g = ui.g, save = g.save, d = save.d, T = tabs(g.bodyKit); let tab = ui.gtab && T.some((t) => t.id === ui.gtab) ? ui.gtab : 'rider';
  const n = el(`<div class="scr garage"><div class="gtop"><button class="quiet" data-a="back">${icon('goleft')}Geri</button><div class="purse"><span>${icon('gear')}<b></b></span></div></div><div class="gbox"><div class="gtabs">${T.map((t) => `<button data-a="tab:${t.id}">${esc(t.name)}</button>`).join('')}</div><div class="gbody"></div><div class="acts"><button class="go" data-a="play">Sür</button></div></div></div>`);
  const body = n.querySelector('.gbody'), purse = n.querySelector('.purse b'), look = () => lookOf(save), mine = () => (d.look.riders[d.look.rider] ||= {});
  const has = (slot, it) => save.owns(slot, it.id, it.price) || isFree(d.look.rider, slot, it.id);
  const paint = () => {
    ui.gtab = tab; purse.textContent = d.gears.toLocaleString('tr-TR'); for (const b of n.querySelectorAll('.gtabs button')) b.classList.toggle('on', b.dataset.a === 'tab:' + tab); g.garageFocus(tab);
    if (tab === 'rider') { body.innerHTML = `<div class="gitems">${RIDERS.filter((r) => g.riders.includes(r.id)).map((r) => `<button class="gitem who ${r.id === d.look.rider ? 'on' : ''}" data-a="rider:${r.id}"><strong>${esc(r.name)}</strong><em>${esc(r.line)}</em><span>Hız${bar(r.bars.hiz)}</span><span>Takla${bar(r.bars.takla)}</span><span>Sağlam${bar(r.bars.saglam)}</span></button>`).join('')}</div>`; return; }
    const t = T.find((q) => q.id === tab), cur = tab === 'bike' ? ['bike', d.look.bike.paint] : look()[tab], items = t.items || [];
    const card = (it) => { const on = cur?.[0] === it.id, own = has(tab, it); return `<button class="gitem ${on ? 'on' : ''} ${own ? '' : 'buy'} ${!own && d.gears < it.price ? 'poor' : ''}" data-a="item:${it.id}"><strong>${esc(it.name)}</strong><em>${esc(it.line || '')}</em>${own ? `<span>${on ? 'Takılı' : 'Tak'}</span>` : `<span class="price">${icon('gear')}${it.price}</span>`}</button>`; };
    body.innerHTML = `${items.length > 1 || t.optional ? `<div class="gitems">${t.optional ? `<button class="gitem none ${cur ? '' : 'on'}" data-a="item:"><strong>Yok</strong><em>${esc(t.name)} takma</em></button>` : ''}${items.map(card).join('')}</div>` : ''}${cur ? `<div class="gsw">${(t.colors || COLORS).map((c) => swatch(c, c.id === cur[1], tab)).join('')}</div>` : ''}`; body.querySelector('.gitem.on')?.scrollIntoView({ block: 'nearest', inline: 'center' });
  };
  // the chosen card is always in sight; the row stays where the finger left it as long as that is the case
  const draw = () => {
    const x = body.querySelector('.gitems')?.scrollLeft || 0, was = draw.tab; draw.tab = tab; paint();
    requestAnimationFrame(() => { for (const [row, on] of [[body.querySelector('.gitems'), body.querySelector('.gitem.on')], [n.querySelector('.gtabs'), n.querySelector('.gtabs .on')]]) { if (!row || !on) continue; if (row.className === 'gitems') row.scrollLeft = was === tab ? x : 0; const r = row.getBoundingClientRect(), o = on.getBoundingClientRect(); if (o.left < r.left + 8 || o.right > r.right - 8) row.scrollLeft += o.left + o.width / 2 - r.left - r.width / 2; } });
  };
  ui._on(n, {
    back: () => g.leaveGarage(), play: () => g.leaveGarage(true), tab: (id) => { tab = id; draw(); },
    rider: async (id) => { if (id === d.look.rider) return; d.look.rider = id; save.write(); draw(); await g.changeRider(); },
    item: (id, b) => {
      if (!id) { mine()[tab] = null; save.write(); draw(); g.dress(); return; } const t = T.find((q) => q.id === tab), it = t.items.find((q) => q.id === id);
      if (!has(tab, it)) { if (!save.pay(it.price)) { g.sfx('uiDeny'); b.classList.remove('no'); void b.offsetWidth; b.classList.add('no'); b.querySelector('.price').innerHTML = `${icon('gear')}${it.price - d.gears} eksik`; return; } save.own(tab, id); g.sfx('medal'); }
      const c = look()[tab]?.[1] || (tab === 'helmet' ? 'fabrika' : look().jersey?.[1] || 'gece'); mine()[tab] = [id, c]; save.write(); draw(); g.dress();
    },
    color: (id) => { if (tab === 'bike') d.look.bike.paint = id; else mine()[tab] = [look()[tab][0], id]; save.write(); draw(); g.dress(); },
  }); draw(); void colorById; return n;
}
