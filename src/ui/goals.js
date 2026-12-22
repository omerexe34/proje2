// Goals, level and the present of the day on screen (logic: game/goals.js).
import { icon } from './icons.js';
import { PRESENTS, rankOf } from '../game/goals.js';
import { slotById } from '../game/garage.js';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const num = (n) => (Number.isInteger(n) ? n.toLocaleString('tr-TR') : n.toFixed(1).replace('.', ','));
const el = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const itemName = ([slot, id]) => { const S = slotById(slot), I = S?.items.find((q) => q.id === id); return I ? `${I.name} ${S.name.toLocaleLowerCase('tr-TR')}` : ''; };

// A red spot on the button in the menu: a present is waiting
export const goalsBadge = (G) => (G.present() ? '<i class="spot"></i>' : '');

// On the last screen: what has been reached in this ride, and how far the others are
export function goalsDone(R) {
  if (!R) return ''; const L = R.level; return `${R.done.length ? `<div class="gok">${R.done.map((d) => `<div>${icon('check')}<span>${esc(d.text)}</span><b>${icon('gear')}+${d.pay}</b></div>`).join('')}</div>` : ''}${L ? `<div class="unl lvl"><b>Seviye ${L.to}</b><span>${esc(L.rank)}${L.gift?.item ? `: ${esc(itemName(L.gift.item))} artık senin` : L.gift?.gears ? `: +${L.gift.gears} dişli` : ''}</span></div>` : ''}`;
}

export function goalsScreen(ui) {
  const g = ui.g, G = g.ways.goals, n = el('<div class="scr panel"><div class="card gs"><button class="x" data-a="back" aria-label="Kapat">×</button><h2>Görevler</h2><div class="in"></div><div class="acts"><button class="go" data-a="play" data-first>Sür</button><button data-a="back">Geri</button></div></div></div>'), body = n.querySelector('.in');
  const draw = () => {
    const L = G.level, p = G.present(), at = G.D.n % 7; body.innerHTML = `<div class="lv"><b>${L.level}</b><div><strong>${esc(rankOf(L.level))}</strong><i class="bar"><i style="transform:scaleX(${(L.have / L.need).toFixed(3)})"></i></i></div></div>
      <div class="gl">${G.list.map((q) => `<div class="g3"><div><strong>${esc(q.text)}</strong><i class="bar"><i style="transform:scaleX(${q.share.toFixed(3)})"></i></i><small>${num(q.have)} / ${num(q.n)}${q.unit}</small></div><div><b>${icon('gear')}${q.pay}</b>${q.swap ? `<button data-a="swap:${q.k}">Değiştir</button>` : ''}</div></div>`).join('')}</div>
      <h3>Günlük hediye</h3><div class="days">${PRESENTS.map((v, i) => `<div class="${i < at || (!p && i === (at + 6) % 7) ? 'got' : p && i === at ? 'now' : ''}">${icon(i < at || (!p && i === (at + 6) % 7) ? 'check' : 'gear')}<b>${v}</b></div>`).join('')}</div>${p ? `<button class="go take" data-a="take">Hediyeni al: ${icon('gear')}${p.n}</button>` : '<p class="soft">Yarın yine gel, hediye burada olacak.</p>'}`;
  };
  ui._on(n, { back: () => ui.back(), play: () => { ui.show('menu'); ui.scr.querySelector('.go')?.click(); }, swap: (k) => { if (G.swap(k)) draw(); }, take: () => { if (!G.take()) return; g.sfx('medal'); draw(); body.querySelector('.days')?.classList.add('fresh'); } }); draw(); return n;
}
