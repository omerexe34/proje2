// The garage: rider, bike, clothes. The stage above shows everything at once and can be turned with a finger; the sheet below holds what can be chosen.
import { icon, lineIcon } from './icons.js';
import { Shop, buyFor } from './shop.js';
import { SHOTS, SIZE } from './shots.js';
import * as G from '../game/garage.js';
import { dots } from '../core/math.js';
const { COLORS, RIDERS, isFree, lookOf, tabs } = G;

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])), num = dots;
const el = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const pips = (name, n) => `<div class="tn"><span>${name}</span><i style="grid-template-columns:repeat(5,1fr)">${[1, 2, 3, 4, 5].map((i) => `<b class="${i <= n ? 'on' : ''}"></b>`).join('')}</i></div>`;
const swatch = (c, on, slot) => `<button class="sw ${on ? 'on' : ''}" data-a="color:${c.id}" aria-pressed="${on}" aria-label="${esc(c.name)}" title="${esc(c.name)}" style="background:linear-gradient(${slot === 'bike' ? 120 : 160}deg, ${c.c[0]} 0 52%, ${c.c[1]} 52% 78%, ${c.c[2]} 78%)"></button>`;
// The picture of an article, if there is one
export const shot = (slot, id) => { const p = SHOTS[`${slot}/${id}`]; return p ? `<i class="shot" style="background-image:url(./assets/ui/items.webp);background-size:${SIZE[0] * 100}% ${SIZE[1] * 100}%;background-position:${SIZE[0] > 1 ? p[0] * 100 / (SIZE[0] - 1) : 0}% ${SIZE[1] > 1 ? p[1] * 100 / (SIZE[1] - 1) : 0}%"></i>` : ''; };
// Close looks at the bike (VIEW in game.js)
const VIEWS = [['bike', 'Tamamı'], ['fork', 'Maşa'], ['shock', 'Amortisör'], ['rear', 'Arka teker']], PART = { speed: 'rear', jump: 'shock', grip: 'fork', tough: 'bike' };

export function garageScreen(ui) {
  const g = ui.g, save = g.save, d = save.d, T = tabs(g.bodyKit), slots = T.filter((t) => !['rider', 'bike', 'hub'].includes(t.id));
  const MAIN = [{ id: 'rider', name: 'Sürücü', subs: [] }, { id: 'bike', name: 'Bisiklet', subs: [{ id: 'bike', name: 'Modeller' }, { id: 'tune', name: 'Geliştir' }, { id: 'paint', name: 'Boya' }, ...T.filter((t) => t.id === 'hub').map((t) => ({ id: 'hub', name: t.name }))] }, { id: 'wear', name: 'Kıyafet', subs: slots }];
  const groupOf = (id) => MAIN.find((m) => m.id === id || m.subs.some((s) => s.id === id)) || MAIN[0]; let tab = ui.gtab && T.concat(MAIN[1].subs).some((t) => t.id === ui.gtab) ? ui.gtab : 'rider';
  const n = el(`<div class="scr garage"><div class="gtop"><button data-a="back">${lineIcon('left')}Garaj</button><div class="purse"><span>${icon('gear')}<b></b></span></div></div><div class="gdown"><div class="gview" hidden>${g.garageView ? VIEWS.map(([id, name]) => `<button data-a="view:${id}">${name}</button>`).join('') : ''}</div><div class="gbox"><i class="gwait"><b></b></i><div class="gmain">${MAIN.map((m) => `<button data-a="main:${m.id}">${m.name}</button>`).join('')}</div><div class="gtabs"></div><div class="gbody"></div><div class="acts"></div></div></div></div>`);
  const q = (s) => n.querySelector(s), shop = new Shop(g), body = q('.gbody'), look = () => lookOf(save), mine = () => (d.look.riders[d.look.rider] ||= {}), isBike = () => groupOf(tab).id === 'bike';
  // What takes longer than a moment (another rider or bike on a slow phone) shows a running line on the edge of the sheet: the name is already the new one while the old rider still stands there
  let open = 0; const wait = (p) => { open++; const t = setTimeout(() => n.classList.add('wait'), 250), end = () => { clearTimeout(t); if (!--open) n.classList.remove('wait'); }; Promise.resolve(p).then(end, end); return p; }, swap = () => wait(g.changeRider()), dress = () => wait(g.dress());
  const has = (slot, it) => save.owns(slot, it.id, it.price) || isFree(d.look.rider, slot, it.id);
  // A tap on something not bought yet only puts it on; the button below buys it. Leaving the tab, the rider or the garage takes it off again.
  const drop = () => { if (shop.leave()) swap(); if (!save.tryOn) return false; save.tryOn = null; dress(); return true; }, trying = () => save.tryOn?.[tab], item = (id) => T.find((t) => t.id === tab)?.items?.find((i) => i.id === id);
  const foot = () => {
    const own = isBike() && tab !== 'hub' && shop.foot(); if (own) { q('.acts').innerHTML = own; return; } const t = trying(), it = t && item(t[0]);
    q('.acts').innerHTML = it ? `<button data-a="off">Vazgeç</button>${buyFor(it.price, d.gears, 'buy', 'Satın al ')}` : '<button class="go" data-a="play">Sür</button>';
  };
  const see = (id = 'bike') => { for (const b of n.querySelectorAll('.gview button')) b.classList.toggle('on', b.dataset.a === 'view:' + id); };
  const colors = (list, cur, slot, wide = slot === 'bike' ? 'all' : '') => `<div class="gsw ${wide}">${list.map((c) => swatch(c, c.id === cur, slot)).join('')}</div>`;
  // the paints of the trails whose three tasks are done, in a row of their own; until there is one: how to get them
  const trailPaint = () => G.TRAIL_PAINT.filter((p) => g.ways.goals.full(p.trail)), more = () => (trailPaint().length ? colors(trailPaint(), G.paintOf(save), 'bike', 'more') : '<p class="gsay">Bir parkurun üç görevini bitir, boyası senin</p>');
  const paint = () => {
    const m = groupOf(tab); ui.gtab = tab; if (m.id === 'wear') ui.gslot = tab; foot(); q('.purse b').textContent = num(d.gears); g.garageFocus(isBike() && tab !== 'hub' ? 'bike' : tab); q('.gview').hidden = !isBike() || tab === 'hub' || !g.garageView; see(g.ga?.view);
    for (const b of n.querySelectorAll('.gmain button')) b.classList.toggle('on', b.dataset.a === 'main:' + m.id); q('.gtabs').innerHTML = m.subs.map((s) => `<button class="${s.id === tab ? 'on' : ''}" data-a="tab:${s.id}">${esc(s.name)}</button>`).join('');
    if (tab === 'rider') { const r = RIDERS.find((o) => o.id === d.look.rider) || RIDERS[0]; body.innerHTML = `<div class="rnames">${RIDERS.filter((o) => g.riders.includes(o.id)).map((o) => `<button class="${o === r ? 'on' : ''}" data-a="rider:${o.id}" aria-pressed="${o === r}">${esc(o.name)}</button>`).join('')}</div><p class="rline">${esc(r.line)}</p><div class="tune show">${pips('Hız', r.bars.hiz)}${pips('Takla', r.bars.takla)}${pips('Sağlamlık', r.bars.saglam)}</div>`; return; }
    if (tab === 'bike') { body.innerHTML = shop.models(shot); return; } if (tab === 'tune') { body.innerHTML = shop.tuning(); return; } if (tab === 'paint') { body.innerHTML = `<p class="gline">${esc(G.paintById(G.paintOf(save)).name)}</p>${colors([G.paintById(G.BIKES.find((b) => b.id === G.bikeOf(save)).paint), ...G.BIKE_PAINT], G.paintOf(save), 'bike', trailPaint().length ? 'all tight' : 'all')}${more()}`; return; }
    const t = T.find((s) => s.id === tab), hub = tab === 'hub', cur = hub ? [G.HUB_SOUNDS[G.hubOf(save)].id] : look()[tab], items = t.items || [];
    const card = (it) => { const on = cur?.[0] === it.id, own = hub || has(tab, it), pic = shot(tab, it.id); return `<button class="gitem ${pic ? 'pic' : ''} ${on ? 'on' : ''} ${own ? '' : 'buy'}" data-a="item:${it.id}" aria-pressed="${on}">${pic}<strong>${esc(it.name)}</strong>${pic ? '' : `<em>${esc(it.line || '')}</em>`}${own ? `<span>${hub ? (on ? 'Takılı, dinle' : 'Dinle') : on ? 'Takılı' : 'Tak'}</span>` : `<span>${icon('gear')}${num(it.price)}</span>`}</button>`; };
    body.innerHTML = `${items.length > 1 || t.optional ? `<div class="gitems">${t.optional ? `<button class="gitem ${cur ? '' : 'on'}" data-a="item:"><strong>Yok</strong><span>${cur ? 'Çıkar' : 'Takılı değil'}</span></button>` : ''}${items.map(card).join('')}</div>` : ''}${cur && !hub ? (items.length > 1 || t.optional ? colors(t.colors || COLORS, cur[1], tab) : `<p class="gline">${esc((t.colors || COLORS).find((c) => c.id === cur[1])?.name || '')}</p>${colors(t.colors || COLORS, cur[1], tab, 'all seven')}`) : ''}`;
  };
  // the chosen card is always in sight; the row stays where the finger left it as long as that is the case
  const draw = () => {
    const x = body.querySelector('.gitems')?.scrollLeft || 0, was = draw.tab; draw.tab = tab; paint();
    requestAnimationFrame(() => { for (const [row, on] of [[body.querySelector('.gitems'), body.querySelector('.gitem.on')], [q('.gtabs'), q('.gtabs .on')], [body.querySelector('.gsw'), body.querySelector('.gsw:not(.more) .sw.on')], [body.querySelector('.gsw.more'), body.querySelector('.gsw.more .sw.on')], [body.querySelector('.rnames'), body.querySelector('.rnames .on')]]) { if (!row || !on) continue; if (row.className === 'gitems') row.scrollLeft = was === tab ? x : 0; const r = row.getBoundingClientRect(), o = on.getBoundingClientRect(); if (o.left < r.left + 8 || o.right > r.right - 8) row.scrollLeft += o.left + o.width / 2 - r.left - r.width / 2; } });
  };
  const go = (id) => { const same = groupOf(id) === groupOf(tab) && isBike(); if (id !== tab && !same) drop(); else shop.arm = shop.word = ''; tab = id; draw(); if (id === 'hub') g.spinHub?.(); }, won = () => { g.sfx('medal'); draw(); body.querySelector('.gitem.on')?.classList.add('got'); };
  ui._on(n, {
    back: () => g.leaveGarage(), play: () => g.leaveGarage(true), main: (id) => { const m = MAIN.find((s) => s.id === id); if (m !== groupOf(tab)) go(m.id === 'wear' ? ui.gslot || slots[0].id : m.id); }, tab: go, off: () => { drop(); draw(); }, view: (id) => { g.garageView(id); see(id); },
    test: () => { if (!g.testRide(shop.seen)) g.sfx('uiDeny'); }, tune: (id) => { shop.arm = shop.arm === id ? '' : id; draw(); const v = shop.arm ? PART[id] : 'bike'; if (g.garageView && g.ga?.view !== v) { g.garageView(v); see(v); } }, up: () => { if (!shop.tune()) { g.sfx('uiDeny'); return; } g.sfx('medal'); draw(); }, pay: async () => { if (await shop.pay(draw)) won(); },
    buy: () => { if (isBike()) { if (!shop.buy()) { g.sfx('uiDeny'); return; } g.sfx('cheer', { gain: 0.6 }); won(); return; } const t = trying(), it = t && item(t[0]); if (!it || !save.pay(it.price)) { g.sfx('uiDeny'); return; } save.own(tab, it.id); mine()[tab] = t; save.tryOn = null; save.write(); won(); },
    rider: async (id) => { if (id === d.look.rider) return; save.tryOn = save.tryBike = null; d.look.rider = id; save.write(); draw(); await swap(); },
    item: async (id) => {
      if (tab === 'hub') { d.look.bike.hub = id; save.write(); draw(); g.spinHub?.(); return; } if (tab === 'bike') { const other = shop.look(id); draw(); if (other) await swap(); return; }
      if (!id) { save.tryOn = null; mine()[tab] = null; save.write(); draw(); dress(); return; }
      const c = look()[tab]?.[1] || (tab === 'helmet' ? 'fabrika' : look().jersey?.[1] || 'gece'); if (has(tab, item(id))) { save.tryOn = null; mine()[tab] = [id, c]; save.write(); } else save.tryOn = { [tab]: [id, c] }; draw(); dress();
    },
    color: (id) => {
      if (trying()) { trying()[1] = id; draw(); dress(); return; } if (tab === 'paint') { (d.look.bike.paints ||= {})[G.bikeOf(save)] = id; const S = g.run.sim; for (const b of [S.ch, S.rd]) b.vy -= 0.9; /* the new bike bounces once */ } else mine()[tab] = [look()[tab][0], id]; save.write(); draw(); dress();
    },
  }); draw(); return n;
}
