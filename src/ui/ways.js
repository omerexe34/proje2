// The ways to play, on screen: the row above the trails in the menu, the display while riding, the last screen (logic: ways.js, game/modes.js).
import { icon, lineIcon } from './icons.js';
import { MODES, RIVALS } from '../game/modes.js';
import { goalsDone } from './goals.js';
import { tried } from './shop.js';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const num = (n) => Math.round(n).toLocaleString('tr-TR'), dec = (n) => n.toFixed(1).replace('.', ',');
const el = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const clock = (t) => { const m = Math.floor(t / 60), s = t - m * 60; return `${m}:${s < 10 ? '0' : ''}${dec(s)}`; };

// ---- menu ------------------------------------------------------------------------------------------------------------------
export const wayRow = (W) => `<div class="ways" role="tablist">${MODES.map((m) => `<button role="tab" aria-selected="${m.id === W.pick.id}" class="${m.id === W.pick.id ? 'on' : ''}" data-a="way:${m.id}">${lineIcon(m.icon)}${esc(m.name)}${m.id === 'day' && !W.day.done ? '<i class="spot"></i>' : ''}</button>`).join('')}</div><div class="wopt">${wayLine(W)}</div>`;
// One line of explanation; where there is something to choose, the choice
export function wayLine(W) {
  const d = W.pick, O = W.S.opt; if (d.id === 'duel') return `<span>Rakip</span>${RIVALS.map((r, i) => `<button data-a="foe:${i}" class="${W.S.foe === i ? 'on' : ''}">${esc(r.name)}</button>`).join('')}`;
  if (d.id === 'free') return [['hazards', 'Engeller'], ['hunts', 'Dayı'], ['moon', 'Ay yer çekimi']].map(([k, n]) => `<button data-a="opt:${k}" aria-pressed="${!!O[k]}" class="${O[k] ? 'on' : ''}">${n}</button>`).join('');
  if (d.id === 'day') { const D = W.day; return `<span><b>${esc(D.name)}:</b> ${esc(D.line)}</span>`; }
  return `<span>${esc(d.line)}</span>`;
}
// What the card of a trail says in this way of playing
export function wayBest(W, id) {
  if (W.pick.id === 'day') { const D = W.day; return D.done ? `Bugün bitti, en iyi puanın ${num(D.best)}` : `Bitirene ${D.pay} dişli`; }
  const b = W.best(id); if (!b) return null; switch (W.pick.id) {
    case 'last': case 'chase': return `Rekor ${num(b.metres)} m`; case 'free': return b.trick ? `En iyi hareket ${num(b.trick)}` : `${num(b.metres)} m sürdün`;
    case 'duel': { const w = RIVALS.filter((r, i) => b.won?.[i]).map((r) => r.name); return w.length ? `Yendin: ${w.join(', ')}` : 'Henüz yenemedin'; }
  } return null;
}

// ---- riding ----------------------------------------------------------------------------------------------------------------
// d.way: the way of playing, '' in the race. Everything here is only touched when it changes
export class WayHud {
  constructor(ui) {
    this.ui = ui; const h = ui.h; this.last = {}; this.n = el('<div class="wy" hidden><div class="gap"><i></i><b></b></div><div class="vs"><b></b><span></span></div></div>'); h.append(this.n); this.back = el(`<button class="quiet rewind" hidden aria-label="Geri sar">${icon('rewind')}<span>Geri sar</span></button>`); h.append(this.back); this.dot2 = el('<i class="foe" hidden></i>'); h.querySelector('.map').append(this.dot2);
    const q = (s) => this.n.querySelector(s); this.e = { gap: q('.gap'), bar: q('.gap i'), gt: q('.gap b'), vs: q('.vs'), place: q('.vs b'), vt: q('.vs span') }; this.back.addEventListener('click', () => ui.g.rewind());
  }
  draw(d) {
    const L = this.last, e = this.e, u = this.ui.e, put = (k, n, v) => { if (L[k] !== v) { L[k] = v; n.textContent = v; } }, w = d.way || '';
    if (L.way !== w) { L.way = w; this.ui.h.dataset.way = w; this.n.hidden = w !== 'chase' && w !== 'duel'; e.gap.hidden = w !== 'chase'; e.vs.hidden = w !== 'duel'; this.back.hidden = w !== 'free'; this.dot2.hidden = w !== 'duel'; L.gap = L.fa = null; }
    if (w === 'last' || w === 'chase') { put('score', u.score, num(d.metres) + ' m'); put('time', u.time, `${d.lap}. tur`); }
    else if (w === 'free') put('time', u.time, `${num(d.metres)} m`);
    if (w === 'chase') { const k = Math.round(Math.max(0, 1 - d.gap / d.far) * 50) / 50; if (L.gap !== k) { L.gap = k; e.bar.style.transform = `scaleX(${k})`; const c = d.gap < 6 ? 'gap hot' : d.gap < 14 ? 'gap warm' : 'gap'; if (e.gap.className !== c) e.gap.className = c; } put('gt', e.gt, d.gap < 1 ? 'Dayı ensende!' : `Dayı ${Math.round(d.gap)} m`); }
    if (w === 'duel') { const a = Math.abs(d.lead), p = `${d.place}.`; if (L.p !== p) { L.p = p; e.place.textContent = p; e.vs.classList.toggle('first', d.place === 1); } put('vt', e.vt, a < 1 ? `${d.foe} yanında` : `${d.foe} ${Math.round(a)} m ${d.lead > 0 ? 'geride' : 'önde'}`); const f = Math.round(Math.min(1, d.foeAt) * 200) / 2; if (L.fa !== f) { L.fa = f; this.dot2.style.left = f + '%'; } }
  }
}

// In the pause: how far it has gone; free riding can go on from every gate of the trail
export function wayPause(W) {
  const M = W.mode, R = W.g.run, T = W.g.track; if (!M) return ''; if (M.id === 'last' || M.id === 'chase') return `<p class="wpos"><b>${num(R.metres)} m</b>${M.best?.metres ? ` Rekorun ${num(M.best.metres)} m` : ''}</p>`; if (M.id !== 'free') return '';
  return `<p class="wpos">Buradan sür:</p><div class="wto"><button data-a="to:${T.startX}">Baş</button>${T.checkpoints.map((c, i) => `<button data-a="to:${c.x.toFixed(1)}">${i + 1}</button>`).join('')}</div>`;
}

// ---- the end ---------------------------------------------------------------------------------------------------------------
export function wayResults(ui, R) {
  const g = ui.g, { way, def, r, earn, best, old, news } = R, d = MODES.find((m) => m.id === way), far = way === 'last' || way === 'chase'; let big, head = d.name, sub = '', note = '';
  if (way === 'duel') { big = r.win ? 'Kazandın!' : 'Kaybettin'; sub = r.win ? `${esc(r.foe)} ${num(r.gap)} m geride kaldı` : `${esc(r.foe)} ${dec(Math.max(0.1, r.gap))} saniye önce bitirdi`; if (r.win && r.next !== undefined) note = `Yeni rakip seni bekliyor: <b>${esc(RIVALS[r.next].name)}</b>`; else if (!r.win) note = 'Yokuşta yukarı iterek pedal bas, zıplayışı rampanın ucuna denk getir'; }
  else if (far) { big = `${num(r.metres)} m`; const was = old?.metres || 0; sub = r.caught ? 'Dayı bisikleti aldı' : `${r.laps + 1}. turda bitti`; if (news.score && was) note = `Eski rekorun ${num(was)} m idi`; else if (was) { const miss = was - r.metres; note = `Rekora <b>${num(Math.max(1, miss))} m</b> kaldı`; } }
  else if (way === 'day') { const D = R.day; big = num(r.score); sub = `${esc(D.name)}: ${esc(D.line)}`; note = r.prize ? `Günün ödülü: <b>${r.prize} dişli</b>` : news.score ? `Bugünkü en iyi puanın ${num(old.score)} idi` : `Bugünkü en iyi puanına <b>${num(Math.max(10, old.score - r.score))}</b> kaldı`; }
  else { big = num(r.score); sub = `${num(r.metres)} m sürdün`; }
  const prize = !!r.prize, F = [...(far ? [['Puan', num(r.score)]] : []), ['En iyi hareket', r.bestTrickName || 'Yok'], ['Hareket', r.tricks], ['En uzun hava', `${dec(r.maxAir || 0)} sn`], ['En yüksek hız', `${Math.round(r.maxSpeed * 3.6)} km/sa`], ['Süre', clock(r.time)], ...(far ? [] : [['Düşüş', r.crashes]])].slice(0, 6);
  const next = way === 'duel' && r.win && r.next !== undefined; void best;
  return ui._on(el(`<div class="scr panel"><div class="card res way-${way} ${r.win === false || r.caught ? 'lost' : ''}"><div class="tape"></div><div class="big"><div><h2>${esc(head)}: ${esc(def.name)}</h2><b>${big}</b><p class="sub">${sub}</p></div><div>${news.score && !news.first && way !== 'duel' ? '<span class="new">Yeni rekor</span>' : ''}<div class="purse" style="background:none;padding:8px 0 0"><span>${icon('gear')}+${num(earn)}</span></div></div></div>${note ? `<div class="unl ${news.score || next || prize ? '' : 'soft'}">${news.score || next || prize ? '' : lineIcon(d.icon)}<span>${note}</span></div>` : ''}${goalsDone(R.goals)}${tried(g)}<div class="facts">${F.map(([k, v]) => `<div><b>${esc(v)}</b>${k}</div>`).join('')}</div><div class="acts"><button class="go" data-a="${next ? 'foe' : 're'}" data-first>${next ? `Sıradaki: ${esc(RIVALS[r.next].name)}` : way === 'free' ? 'Yine sür' : 'Bir daha'}</button>${g.hasGarage ? '<button data-a="garage">Garaj</button>' : ''}<button data-a="quit">Menü</button></div></div></div>`), { re: () => g.restart(), foe: () => { g.ways.S.foe = r.next; g.save.write(); g.restart(); }, quit: () => g.quit(), garage: () => g.garage() });
}
