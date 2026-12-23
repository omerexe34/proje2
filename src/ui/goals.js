// Goals, level and the present of the day on screen (logic: game/goals.js).
import { icon, lineIcon } from './icons.js';
import { PRESENTS, giftAfter, rankOf } from '../game/goals.js';
import { TRAIL_PAINT, slotById } from '../game/garage.js';
import { dots } from '../core/math.js';
import { levelById } from '../game/levels/index.js';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const num = (n) => (Number.isInteger(n) ? dots(n) : n.toFixed(1).replace('.', ','));
const itemName = ([slot, id]) => { const S = slotById(slot), I = S?.items.find((q) => q.id === id); return I ? `${I.name} ${S.name.toLocaleLowerCase('tr-TR')}` : ''; };

// A red spot on the button in the menu: a present is waiting
export const goalsBadge = (G) => (G.present() ? '<i class="spot"></i>' : '');

// On the last screen: everything the ride has brought as one sum, and what it is made of
export function goalsPay(R, earn, purse, prize = 0) {
  const D = R?.done || [], L = R?.level, a = D.reduce((n, d) => n + d.pay, 0), b = L?.gift?.gears || 0, of = [`Sürüş +${num(earn - prize)}`]; if (prize) of.push(`günün ödülü +${num(prize)}`); if (a) of.push(`${D.length > 1 ? D.length + ' ' : ''}görev +${num(a)}`); if (b) of.push(`seviye ${L.to} +${num(b)}`);
  return `<div class="pay">${icon('gear')}<b>+${num(earn + a + b)}</b><small>${of.length > 1 ? of.join(', ') : `Toplam ${num(purse)} dişli`}</small></div>`;
}
// A new piece of equipment or a new rank, '' if there is neither
export function goalsWon(R) { const L = R?.level; const N = [...(R?.paint ? R.paint.split(',').map((p) => `${esc(paintOf(p))} boyası`) : []), ...(L?.gift?.item ? [esc(itemName(L.gift.item))] : [])], z = N.pop(); if (z) return `${N.length ? N.join(', ') + ' ve ' : ''}${z} artık senin`; if (!L) return ''; return rankOf(L.from) === L.rank ? '' : `Seviye ${L.to}: artık ${esc(L.rank)}${/e$/.test(L.rank) ? 'sin' : 'sın'}`; }

const paintOf = (trail) => TRAIL_PAINT.find((p) => p.trail === trail)?.name || '';
// What else this ride can bring, a line for each: the open tasks of the trail that can be done in this way to play, then the aim of the week. While loading, before the start and in the pause
export const taskAims = (G, id, way, lines = 9) => {
  const W = G.week, L = G.own(id).filter((t) => !t.done && (!t.way || t.way === way)).slice(0, Math.max(0, lines - (W.done ? 0 : 1))).map((t) => esc(t.text)); if (!W.done && lines > 0) L.push(`${esc(W.text)}<em>${num(W.have)}/${num(W.n)}${W.unit}</em>`);
  return L.length ? `<div class="aims">${L.map((t) => `<div>${lineIcon('goals')}<span>${t}</span></div>`).join('')}</div>` : '';
};

const SIZE = [21, 21, 21, 26, 26, 32, 42], AT = { 5: 'te', 10: 'da', 15: 'te', 20: 'de', 25: 'te', 30: 'da', 40: 'ta' };
export function goalsScreen(ui) {
  let still = 0; const g = ui.g, G = g.ways.goals, ride = () => { ui.show('menu'); const b = ui.scr.querySelector('.go'); if (b.classList.contains('shut')) b.click(); b.click(); };
  const here = () => g.ways.fixed || g.save.d.level;                 // the trail the menu shows: the tasks below are its tasks, and a tap on one starts there
  const n = ui.page('goalp', `${ui.head('Görevlerin')}<div class="gin"></div>`, '<button class="go" data-first></button>', { back: () => ui.back(), play: () => { if (performance.now() > still) ride(); }, way: (id) => { g.ways.choose(id); ride(); }, own: (id) => { const at = here(); g.ways.choose(id); g.save.d.level = at; ride(); }, swap: (k) => { if (G.swap(k)) draw(); }, take: () => { if (!G.take()) return; still = performance.now() + 800; g.sfx('medal'); draw(); } }), body = n.querySelector('.gin'), go = n.querySelector('.acts .go');
  const row = (q) => { const way = q.way && !q.swap, tag = way ? 'button' : 'div', have = q.n > 1 || q.unit ? `<em>${num(q.have)}/${num(q.n)}${q.unit}</em>` : ''; return `<${tag} class="g3" style="--p:${q.share.toFixed(3)}"${way ? ` data-a="way:${q.way}"` : ''}><span>${esc(q.text)}${have}</span>${q.swap ? `<button data-a="swap:${q.k}">Değiştir</button>` : ''}<b>${icon('gear')}${q.pay}</b>${way ? lineIcon('right', 'go1') : ''}</${tag}>`; };
  const tick = (q) => (q.done ? `<div class="g3 did"><span>${esc(q.text)}</span><b>${lineIcon('check')}</b></div>` : q.k === 'own' ? row(q).replace('data-a="way:', 'data-a="own:') : row(q));
  // the tasks of the trail that is chosen in the menu, and what all three of them bring
  const tasks = () => { const id = here(), T = G.own(id).map((t) => (g.unlocked(levelById(id)) ? t : { ...t, way: '' })), n = T.filter((t) => t.done).length, P = TRAIL_PAINT.find((p) => p.trail === id); return T.length ? `<section class="own"><div class="head"><h3>${esc(levelById(id).name)}<em>${n}/${T.length}</em></h3>${P ? `<p class="brings"><i style="background:linear-gradient(120deg, ${P.c[0]} 0 52%, ${P.c[1]} 52% 78%, ${P.c[2]} 78%)"></i>${n < T.length ? `Ödül: ${esc(P.name)} boyası` : `${esc(P.name)} boyası senin`}</p>` : ''}</div><div class="goals3">${T.map(tick).join('')}</div></section>` : ''; };
  const draw = () => {
    const L = G.level, p = G.present(), at = G.D.n % 7, got = (i) => i < at || (!p && !at), nx = giftAfter(L.level);
    body.innerHTML = `<div class="lv"><b>${L.level}</b><strong>${esc(rankOf(L.level))}<em>${num(L.have)}/${num(L.need)} XP</em></strong><i class="bar"><i style="transform:scaleX(${(L.have / L.need).toFixed(3)})"></i></i>${nx ? `<span>Seviye ${nx.level}’${AT[nx.level] || 'de'} ${esc(itemName(nx.item).toLocaleLowerCase('tr-TR'))} senin</span>` : ''}</div>
      <div class="goals3">${G.list.map(row).join('')}${tick(G.week)}</div>${tasks()}
      <div class="gift"><h3>Günlük hediye<em>${p ? '' : `bugünkünü aldın, yarın ${PRESENTS[at]}`}</em></h3><div class="days">${PRESENTS.map((v, i) => `<div class="${got(i) ? 'got' : p && i === at ? 'now' : ''}" style="--s:${SIZE[i]}px">${v}</div>`).join('')}</div></div>`;
    go.dataset.a = p ? 'take' : 'play'; go.innerHTML = p ? `Hediyeni al ${icon('gear')}${p.n}` : 'Sür';
  };
  draw(); return n;
}
