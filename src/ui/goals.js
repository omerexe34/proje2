// Goals, level and the present of the day on screen (logic: game/goals.js).
import { icon, lineIcon } from './icons.js';
import { PRESENTS, rankOf } from '../game/goals.js';
import { slotById } from '../game/garage.js';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const num = (n) => (Number.isInteger(n) ? n.toLocaleString('tr-TR') : n.toFixed(1).replace('.', ','));
const el = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const itemName = ([slot, id]) => { const S = slotById(slot), I = S?.items.find((q) => q.id === id); return I ? `${I.name} ${S.name.toLocaleLowerCase('tr-TR')}` : ''; };

// A red spot on the button in the menu: a present is waiting
export const goalsBadge = (G) => (G.present() ? '<i class="spot"></i>' : '');

// On the last screen: what has been reached in this ride, and the new level
export function goalsDone(R) {
  if (!R) return ''; const L = R.level; return `${R.done.map((d) => `<div class="note">${lineIcon('check')}<span>${esc(d.text)}</span><b class="pay">${icon('gear')}+${d.pay}</b></div>`).join('')}${L ? `<div class="note">${lineIcon('goals')}<span>Seviye ${L.to}: ${esc(L.rank)}${L.gift?.item ? `. ${esc(itemName(L.gift.item))} artık senin` : L.gift?.gears ? `. +${L.gift.gears} dişli` : ''}</span></div>` : ''}`;
}

export function goalsScreen(ui) {
  const g = ui.g, G = g.ways.goals, n = ui.page('', `${ui.head('Görevler')}<div class="gin"></div>`, '<button class="go" data-first></button>', { back: () => ui.back(), play: () => { ui.show('menu'); ui.scr.querySelector('.go:not([disabled])')?.click(); }, swap: (k) => { if (G.swap(k)) draw(); }, take: () => { if (!G.take()) return; g.sfx('medal'); draw(); } }), body = n.querySelector('.gin'), go = n.querySelector('.acts .go');
  const draw = () => {
    const L = G.level, p = G.present(), at = G.D.n % 7, got = (i) => i < at || (!p && i === (at + 6) % 7);
    body.innerHTML = `<div class="lv"><b>${L.level}</b><strong>${esc(rankOf(L.level))}</strong><div><span>Sonraki seviyeye ${num(L.need - L.have)} puan</span><i class="bar" style="margin-top:8px"><i style="transform:scaleX(${(L.have / L.need).toFixed(3)})"></i></i></div></div>
      <h3>Sıradaki görevler</h3>${G.list.map((q) => `<div class="g3"><strong>${esc(q.text)}</strong><b>${icon('gear')}${q.pay}</b><i class="bar"><i style="transform:scaleX(${q.share.toFixed(3)})"></i></i><small>${num(q.have)} / ${num(q.n)}${q.unit}</small>${q.swap ? `<button data-a="swap:${q.k}">Değiştir</button>` : '<i></i>'}</div>`).join('')}
      <h3>Günlük hediye</h3><div class="days">${PRESENTS.map((v, i) => `<div class="${got(i) ? 'got' : p && i === at ? 'now' : ''}">${got(i) ? lineIcon('check') : icon('gear')}${v}</div>`).join('')}</div>${p ? '' : '<p>Bugünkü hediyeni aldın. Yarın yenisi var.</p>'}`;
    go.dataset.a = p ? 'take' : 'play'; go.innerHTML = p ? `Hediyeni al ${icon('gear')}${p.n}` : 'Sür';
  };
  draw(); return n;
}
