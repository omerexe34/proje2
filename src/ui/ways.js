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
const lineOf = (W, d) => (d.id === 'day' ? `${esc(W.day.name)}: ${esc(W.day.line)}` : esc(d.line));
// On the first screen: the way that is chosen, and what can be chosen in it
export const wayPick = (W) => { const d = W.pick; return `<button class="pickway" data-a="ways">${lineIcon(d.icon)}<span><b>${esc(d.name)}</b><small>${lineOf(W, d)}</small></span>${lineIcon('right')}</button><div class="wopt">${wayOpt(W)}</div>`; };
export function wayOpt(W) {
  const d = W.pick, O = W.S.opt; if (d.id === 'duel') return `<div class="seg">${RIVALS.map((r, i) => `<button data-a="foe:${i}" class="${W.S.foe === i ? 'on' : ''}">${esc(r.name)}</button>`).join('')}</div>`;
  if (d.id === 'free') return `<div class="seg many">${[['hazards', 'Engeller'], ['hunts', 'Dayı'], ['moon', 'Ay çekimi']].map(([k, n]) => `<button data-a="opt:${k}" aria-pressed="${!!O[k]}" class="${O[k] ? 'on' : ''}">${n}</button>`).join('')}</div>`; return '';
}
// All of them, in the sheet
export const wayList = (W, level) => `<div class="wayl">${MODES.map((m) => { const on = m.id === W.pick.id, b = W.best(level, m.id), rec = b?.metres && (m.id === 'last' || m.id === 'chase') ? `. Rekorun ${num(b.metres)} m` : ''; return `<button data-a="way:${m.id}" class="${on ? 'on' : ''}">${lineIcon(m.icon)}<span><b>${esc(m.name)}${m.id === 'day' && !W.day.done ? '<i class="spot"></i>' : ''}</b><small>${m.id === 'day' ? lineOf(W, m) : esc(m.line) + rec}</small></span>${on ? lineIcon('check') : '<i></i>'}</button>`; }).join('')}</div>`;
// What the card of a trail says in this way of playing
export function wayBest(W, id) {
  if (W.pick.id === 'day') { const D = W.day; return D.done ? `Bugün bitti, en iyi puanın ${num(D.best)}` : `Bitirene ${D.pay} dişli`; }
  const b = W.best(id); if (!b) return null; switch (W.pick.id) {
    case 'last': case 'chase': return `Rekor ${num(b.metres)} m`; case 'free': return b.trick ? `En iyi hareket ${num(b.trick)}` : `${num(b.metres)} m sürdün`;
    case 'duel': { const w = RIVALS.filter((r, i) => b.won?.[i]).map((r) => r.name); return w.length ? `Yendin: ${w.join(', ')}` : 'Henüz yenemedin'; }
  } return null;
}

// ---- riding ----------------------------------------------------------------------------------------------------------------
const WHO = { dayi: 'Dayı', kopek: 'Köpek', teyze: 'Teyze' };
// d.way: the way of playing, '' in the race. Everything here is only touched when it changes
export class WayHud {
  constructor(ui) {
    this.ui = ui; const h = ui.h; this.last = {}; this.n = el('<div class="wy" hidden><div class="gap"><b></b></div><div class="vs"><b></b><span></span></div></div>'); this.glass = el('<i class="glass"></i>'); h.append(this.glass, this.n); this.back = el(`<button class="rewind" hidden aria-label="Geri sar">${lineIcon('undo')}<span>Geri sar</span></button>`); h.append(this.back); this.dot2 = el('<i class="foe" hidden></i>'); h.querySelector('.map').append(this.dot2);
    const q = (s) => this.n.querySelector(s); this.e = { gap: q('.gap'), gt: q('.gap b'), vs: q('.vs'), place: q('.vs b'), vt: q('.vs span') }; this.back.addEventListener('click', () => ui.g.rewind());
  }
  // Where the mirror hangs (render/rear.js draws it, the page only keeps the place)
  place() { const r = this.glass.getBoundingClientRect(); return r.width ? [r.left, r.top, r.width, r.height] : null; }
  draw(d) {
    const L = this.last, e = this.e, u = this.ui.e, put = (k, n, v) => { if (L[k] !== v) { L[k] = v; n.textContent = v; } }, w = d.way || '';
    if (L.way !== w) { L.way = w; this.ui.h.dataset.way = w; e.vs.hidden = w !== 'duel'; L.who = undefined; this.back.hidden = w !== 'free'; this.dot2.hidden = w !== 'duel'; L.gap = L.fa = null; }
    if (w === 'last' || w === 'chase') { put('score', u.score, num(d.metres) + ' m'); put('time', u.time, `${d.lap}. tur`); }
    else if (w === 'free') put('time', u.time, `${num(d.metres)} m`);
    // somebody comes from behind: who, and how far away
    const who = w === 'chase' ? 'dayi' : d.who || ''; if (L.who !== who) { L.who = who; e.gap.hidden = !who; this.n.hidden = !who && w !== 'duel'; this.ui.h.classList.toggle('rear', !!who); }
    if (who) { const g = Math.round(w === 'chase' ? d.gap : d.whoGap); if (L.gap !== g) { L.gap = g; e.gt.textContent = g < 1 ? 'Ensende!' : `${WHO[who] || 'Dayı'} ${g} m`; const c = g < 6 ? 'gap hot' : 'gap'; if (e.gap.className !== c) e.gap.className = c; } }
    if (w === 'duel') { const a = Math.abs(d.lead), p = `${d.place}.`; if (L.p !== p) { L.p = p; e.place.textContent = p; } put('vt', e.vt, a < 1 ? `${d.foe} yanında` : `${d.foe} ${Math.round(a)} m ${d.lead > 0 ? 'geride' : 'önde'}`); const f = Math.round(Math.min(1, d.foeAt) * 200) / 2; if (L.fa !== f) { L.fa = f; this.dot2.style.left = f + '%'; } }
  }
}

// In the pause: how far it has gone; free riding can go on from every gate of the trail
export function wayPause(W) {
  const M = W.mode, R = W.g.run, T = W.g.track; if (!M) return ''; if (M.id === 'last' || M.id === 'chase') return `<p class="wpos"><b>${num(R.metres)} m</b></p>${M.best?.metres ? `<p>Rekorun ${num(M.best.metres)} m</p>` : ''}`; if (M.id !== 'free') return '';
  return `<p>Hangi kapıdan devam?</p><div class="wto"><button data-a="to:${T.startX}">Baş</button>${T.checkpoints.map((c, i) => `<button data-a="to:${c.x.toFixed(1)}">${i + 1}</button>`).join('')}</div>`;
}

// ---- the end ---------------------------------------------------------------------------------------------------------------
export function wayResults(ui, R) {
  const g = ui.g, { way, def, r, earn, best, old, news } = R, d = MODES.find((m) => m.id === way), far = way === 'last' || way === 'chase'; let big, head = d.name, sub = '', note = '';
  if (way === 'duel') { big = r.win ? 'Kazandın!' : 'Kaybettin'; sub = r.win ? `${esc(r.foe)} ${num(r.gap)} m geride kaldı` : `${esc(r.foe)} ${dec(Math.max(0.1, r.gap))} saniye önce bitirdi`; if (r.win && r.next !== undefined) note = `Yeni rakip seni bekliyor: ${esc(RIVALS[r.next].name)}`; else if (!r.win) note = 'Yokuşta yukarı iterek pedal bas, zıplayışı rampanın ucuna denk getir'; }
  else if (far) { big = `${num(r.metres)} m`; const was = old?.metres || 0; sub = r.caught ? 'Dayı bisikleti aldı' : `${r.laps + 1}. turda bitti`; if (news.score && was) note = `Eski rekorun ${num(was)} m idi`; else if (was) { const miss = was - r.metres; note = `Rekora ${num(Math.max(1, miss))} m kaldı`; } }
  else if (way === 'day') { const D = R.day; big = num(r.score); sub = `${esc(D.name)}: ${esc(D.line)}`; note = r.prize ? `Günün ödülü: ${r.prize} dişli` : news.score ? `Bugünkü en iyi puanın ${num(old.score)} idi` : `Bugünkü en iyi puanına ${num(Math.max(10, old.score - r.score))} kaldı`; }
  else { big = num(r.score); sub = `${num(r.metres)} m sürdün`; }
  const F = [...(far ? [['Puan', num(r.score)]] : []), ['En iyi hareket', r.bestTrickName || 'Yok'], ['Hareket', r.tricks], ['En uzun hava', `${dec(r.maxAir || 0)} sn`], ['En yüksek hız', `${Math.round(r.maxSpeed * 3.6)} km/sa`], ['Süre', clock(r.time)], ...(far ? [] : [['Düşüş', r.crashes]])].slice(0, 7);
  const next = way === 'duel' && r.win && r.next !== undefined, record = news.score && !news.first && way !== 'duel'; void best;
  const n = ui.page(`end way-${way}`, `<p class="where">${esc(head)}, ${esc(def.name)}<span>${icon('gear')}+${num(earn)}</span></p><b class="sum">${big}</b>${record ? '<p class="sub new">Yeni rekor</p>' : ''}<p class="sub">${sub}</p>${note ? `<div class="note">${lineIcon(d.icon)}<span>${note}</span></div>` : ''}${goalsDone(R.goals)}${tried(g)}${ui.facts(F)}`,
    `<button class="go" data-a="${next ? 'foe' : 're'}" data-first>${next ? `Sıradaki: ${esc(RIVALS[r.next].name)}` : way === 'free' ? 'Yine sür' : 'Bir daha'}</button>${g.hasGarage ? '<button data-a="garage">Garaj</button>' : ''}<button data-a="quit">Menü</button>`, { re: () => g.restart(), foe: () => { g.ways.S.foe = r.next; g.save.write(); g.restart(); }, quit: () => g.quit(), garage: () => g.garage() });
  if (way !== 'duel') ui.count(n, far ? r.metres : r.score, far ? ' m' : ''); return n;
}
