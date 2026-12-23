// The ways to play, on screen: the row above the trails in the menu, the display while riding, the last screen (logic: ways.js, game/modes.js).
import { icon, lineIcon } from './icons.js';
import { MODES, RIVALS } from '../game/modes.js';
import { goalsPay, goalsWon } from './goals.js';
import { tried } from './shop.js';
import { dots } from '../core/math.js';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const num = dots, dec = (n) => n.toFixed(1).replace('.', ',');
const el = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const clock = (t) => { const m = Math.floor(t / 60), s = t - m * 60; return `${m}:${s < 10 ? '0' : ''}${dec(s)}`; };

// ---- menu ------------------------------------------------------------------------------------------------------------------
const lineOf = (W, d) => (d.id === 'day' ? (W.day.done ? 'Bugünkünü bitirdin. Yarın yenisi var' : `${esc(W.day.name)}: ${esc(W.day.line)}`) : d.id === 'tour' ? `Üç can, ${W.g.trails().length} parkur, art arda` : esc(d.line));
// On the first screen: the way that is chosen, and what can be chosen in it. note: 'shut' the trail waits for its stars, 'day' say so when the trail of the day is waiting
export const wayPick = (W, note = '') => { const d = W.pick, say = note === 'shut' ? 'Kilitli. Serbest’te şimdi de sürebilirsin' : note === 'day' && d.id === 'race' && !W.day.done ? `<i class="spot"></i>Günün Parkuru hazır: ${W.day.pay} dişli` : d.id === 'duel' ? `Rakibin ${esc(W.rivalOf().name)}. ${lineOf(W, d)}` : lineOf(W, d); return `<button class="pickway" data-a="ways">${lineIcon(d.icon)}<span><b>${esc(d.name)}</b><small>${say}</small></span>${lineIcon('right')}</button><div class="wopt">${wayOpt(W)}</div>`; };
export function wayOpt(W) {
  const d = W.pick, O = W.S.opt; if (d.id === 'duel') return `<div class="seg" role="group" aria-label="Rakip">${RIVALS.map((r, i) => { const on = W.S.foe === i; return `<button data-a="foe:${i}" class="${on ? 'on' : ''}" aria-pressed="${on}">${esc(r.name)}</button>`; }).join('')}</div>`;
  if (d.id === 'free') return `<div class="seg many" role="group" aria-label="Seçenekler">${[['hazards', 'Engeller'], ['hunts', 'Dayı'], ['moon', 'Ay çekimi']].map(([k, n]) => `<button data-a="opt:${k}" aria-pressed="${!!O[k]}" class="${O[k] ? 'on' : ''}">${O[k] ? lineIcon('check') : ''}${n}</button>`).join('')}</div>`; return '';
}
// All of them, in the sheet; on the right what has been reached there, or what it brings
export const wayList = (W, level, stars = 0) => `<div class="wayl">${MODES.map((m) => {
  const on = m.id === W.pick.id, b = W.best(level, m.id), D = m.id === 'day' && W.day, got = m.id === 'race' ? [stars, 'yıldız'] : D ? (D.done ? [num(D.best), 'puan'] : [D.pay, 'dişli']) : (m.id === 'last' || m.id === 'chase') && b?.metres ? [num(b.metres), 'm'] : m.id === 'duel' && b?.won ? [`${b.won.filter(Boolean).length}/3`, ''] : m.id === 'tour' && W.g.save.best('sonsuz') ? [`${W.g.save.best('sonsuz').stars.filter(Boolean).length}/3`, 'yıldız'] : null;
  return `<button data-a="way:${m.id}" class="${on ? 'on' : ''}" aria-pressed="${on}">${lineIcon(m.icon)}<span><b>${esc(m.name)}</b>${D && !D.done ? '<i class="spot"></i>' : ''}<small>${lineOf(W, m)}</small></span>${got ? `<em>${got[0]}${got[1] ? `<small>${got[1]}</small>` : ''}</em>` : '<i></i>'}</button>`; }).join('')}</div>`;
// What the card of a trail says in this way of playing
export function wayBest(W, id) {
  if (W.pick.id === 'day') { const D = W.day; return D.done ? `En iyi puanın ${num(D.best)}` : `Bitirene ${D.pay} dişli`; }
  const b = W.best(id); if (!b) return null; switch (W.pick.id) {
    case 'last': case 'chase': return `Rekorun ${num(b.metres)} m`; case 'free': return b.trick ? `En iyi hareketin ${num(b.trick)} puan` : `${num(b.metres)} m sürdün`;
    case 'duel': { const w = RIVALS.filter((r, i) => b.won?.[i]).map((r) => r.name); return w.length ? `Kazandın: ${w.join(', ')}` : 'Henüz kazanmadın'; }
  } return null;
}

// ---- riding ----------------------------------------------------------------------------------------------------------------
const WHO = { dayi: 'Dayı', kopek: 'Köpek', teyze: 'Teyze' };
// d.way: the way of playing, '' in the race. Everything here is only touched when it changes
export class WayHud {
  constructor(ui) {
    this.ui = ui; const h = ui.h, map = h.querySelector('.map'); this.last = {}; this.n = el('<div class="wy" hidden><b> </b></div>'); this.vs = el('<div class="vs" hidden><b></b><span></span></div>'); this.glass = el('<i class="glass"></i>'); this.back = el(`<button class="rewind" hidden>${lineIcon('undo')}<span>Geri sar</span></button>`); this.dot2 = el('<i class="foe" hidden></i>'); h.append(this.glass, this.n, this.vs, this.back); map.insertBefore(this.dot2, map.querySelector('.me'));
    this.e = { who: this.n.firstChild, by: this.vs.firstChild, vt: this.vs.lastChild }; this.back.addEventListener('click', () => ui.g.rewind());
  }
  // Where the mirror hangs (render/rear.js draws it, the page only keeps the place)
  place() { const r = this.glass.getBoundingClientRect(); return r.width ? [r.left, r.top, r.width, r.height] : null; }
  draw(d) {
    const L = this.last, e = this.e, u = this.ui.e, put = (k, n, v) => this.ui.put(L, k, n, v), w = d.way || '';
    if (L.way !== w) { L.way = w; this.ui.h.dataset.way = w; this.vs.hidden = this.dot2.hidden = w !== 'duel'; L.who = undefined; L.gap = L.fa = L.score = L.time = null; }
    { const on = w === 'free' && d.metres > 12; if (L.back !== on) { L.back = on; this.back.hidden = !on; } }      // (before the start there is nothing to go back to)
    if (w === 'last' || w === 'chase') { put('score', u.score, num(d.metres) + ' m'); put('time', u.time, `${d.lap}. tur`); }
    else if (w === 'free') put('time', u.time, `${num(d.metres)} m`);
    // somebody comes from behind: who, and how far away
    { const push = w === 'chase' && !!d.push; if (L.push !== push) { L.push = push; this.ui.urge(push); } }      // (nobody on the pedals: the stick rings before the moped is there)
    // (not yet while it counts down: that is the time for the aims of the ride)
    const who = this.ui.g.state === 'count' ? '' : w === 'chase' ? 'dayi' : d.who || ''; if (L.who !== who) { L.who = who; L.gap = null; this.n.hidden = !who; this.ui.h.classList.toggle('rear', !!who); this.ui.moved(); }
    if (who) { const g = Math.round(w === 'chase' ? d.gap : d.whoGap); if (L.gap !== g) { L.gap = g; put('txt', e.who, g < 1 ? 'Ensende!' : `${WHO[who] || 'Dayı'} ${g} m`); const hot = g < (w === 'chase' ? 6 : 2); if (L.hot !== hot) { L.hot = hot; this.n.classList.toggle('hot', hot); } } }
    if (w === 'duel') { const a = Math.abs(d.lead), near = a < 1; put('by', e.by, near ? '' : `${Math.round(a)} m`); put('vt', e.vt, near ? 'Yan yana' : d.lead > 0 ? 'öndesin' : 'geridesin'); const f = Math.round(Math.min(1, d.foeAt) * 200) / 2; if (L.fa !== f) { L.fa = f; this.ui._dot(this.dot2, f); } }
  }
}

// Gears and best trick in one line (two tricks have long names: then only they stand there)
export const bestLine = (r) => `${r.gears} dişli${r.bestTrickName ? `, ${r.bestTrickName.length > 14 ? '' : 'en iyi hareket '}${esc(r.bestTrickName)}` : ''}`;
// In the pause: how far it has gone; free riding can go on from every gate of the trail
export function wayPause(W) {
  const M = W.mode, R = W.g.run, T = W.g.track; if (!M) return ''; if (M.id === 'last' || M.id === 'chase') return `<p class="wpos"><b>${num(R.metres)} m</b>${M.best?.metres ? `<small>Rekorun ${num(M.best.metres)} m</small>` : ''}</p>`; if (M.id !== 'free') return '';
  return `<p>Hangi ara noktadan devam?</p><div class="wto">${T.checkpoints.map((c, i) => `<button data-a="to:${c.x.toFixed(1)}">${i + 1}</button>`).join('')}</div>`;
}

// ---- the end ---------------------------------------------------------------------------------------------------------------
export function wayResults(ui, R) {
  const g = ui.g, { way, def, r, earn, old, news } = R, d = MODES.find((m) => m.id === way), far = way === 'last' || way === 'chase', duel = way === 'duel', more = duel && r.win && r.next !== undefined ? g.ways.rivalOf(r.next).name : '', rec = news.score && !news.first && !duel; let big = num(r.score), did = '', note = '', flag = rec ? 'Yeni rekor' : '', say = '';
  if (duel) { big = r.win ? 'Kazandın!' : 'Kaybettin'; did = r.win ? `${esc(r.foe)} ${num(r.gap)} m geride kaldı` : `${esc(r.foe)} ${dec(Math.max(0.1, r.gap))} saniye önce bitirdi`; note = r.win ? '' : 'Hızlan, rampanın tam ucunda zıpla'; }
  else if (far) { big = `${num(r.metres)} m`; const was = old?.metres || 0; did = r.caught ? 'Dayı bisikleti aldı' : `${r.laps + 1}. turda bitti`; if (was) note = news.score ? `Eski rekorun ${num(was)} m` : `Rekora ${num(Math.max(1, was - r.metres))} m kaldı`; say = `${d.name} modunda ${num(r.metres)} metre gittim.`; }
  else if (way === 'day') { const D = R.day; did = `${esc(D.name)}: ${esc(D.line)}`; if (r.prize && !flag) flag = 'Bugünkü tamam'; if (!r.prize) note = news.score ? `Önceki en iyi puanın ${num(old.score)}` : `Bugünkü en iyi puanına ${num(Math.max(10, old.score - r.score))} puan kaldı`; say = `Günün Parkuru’nda ${num(r.score)} puan yaptım.`; }
  else did = `${num(r.metres)} m sürdün`;
  const n = ui.won({ cls: ` way-${way}`, where: `${esc(d.name)}, ${esc(def.name)}`, big, did: [did, `${far || way === 'free' ? '' : `${clock(r.time)}, `}${bestLine(r)}`], flag, say: rec ? say : '', pay: goalsPay(R.goals, earn, g.save.d.gears, r.prize), again: !!more,
    next: tried(g) || (goalsWon(R.goals) || note ? `<div class="nx"><span>${goalsWon(R.goals) || note}</span></div>` : ''), go: more ? ui.rideButton('foe', `Sıradaki: ${esc(more)}`, def) : ui.rideButton('re', 'Tekrar sür', def) }, { foe: () => { g.ways.S.foe = r.next; g.save.write(); g.play(def.id); } });
  if (!duel) ui.count(n, far ? r.metres : r.score, far ? ' m' : ''); return n;
}
