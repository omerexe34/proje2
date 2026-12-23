// Interface: menu, riding display, touch buttons, pause, results, settings. Plain DOM over the canvas.
import { icon, lineIcon, trickIcon } from './icons.js';
import { STAGES, LEVELS, levelById, profileOf } from '../game/levels/index.js';
import { garageScreen } from './garage.js';
import { shopBadge, tried } from './shop.js';
import { goalsBadge, goalsDone, goalsScreen } from './goals.js';
import { WayHud, wayBest, wayList, wayOpt, wayPause, wayPick, wayResults } from './ways.js';
import { LIVES, NEED } from '../game/tour.js';
import { clamp } from '../core/math.js';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const num = (n) => Math.round(n).toLocaleString('tr-TR');
export const clockText = (t) => { const m = Math.floor(t / 60), s = t - m * 60; return `${m}:${s < 10 ? '0' : ''}${s.toFixed(1).replace('.', ',')}`; };
const el = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const pick = (a) => a[Math.floor(Math.random() * a.length)];
// The large picture of a trail (tools/heroes.mjs): upright for phones, wide for everything else
export const heroOf = (id) => `./assets/ui/hero/${id}${innerHeight > innerWidth ? '' : '_w'}.webp`;

const GRADE = { perfect: ['Mükemmel!', 'Pürüzsüz!', 'Tereyağı gibi!'], good: ['Temiz', 'Güzel iniş', 'Tamamdır'], sketchy: ['Kıl payı!', 'Ucuz atlattın!', 'Zor tuttun!'] };
const OUCH = { head: ['Kask işe yaradı!', 'Yıldızları gördün mü?'], nose: ['Burun üstü!', 'Fazla öne yattın'], backwards: ['Fazla geri yattın', 'Sırtüstü yayla'], trick: ['Hareket yarım kaldı!', 'Eller gidona!'], hard: ['Çok sert indin!'], wall: ['Duvara tosladın!', 'O yamaç oradaydı'], fall: ['Uçurum!', 'Çok uzun yol'], avalanche: ['Çığ yuttu!', 'Kar her yerde!'], default: ['Toz yuttun!', 'Olur öyle', 'Geçmiş olsun'] };
// The buttons for the air: name and trick, in the order of the grid
const MOVES = [['flipb', 'Geri takla'], ['flipf', 'İleri takla'], ['super', 'Superman'], ['whip', 'Whip'], ['spin', '360'], ['nohand', 'No-Hander']];
// One of these stands under the name while a map is loading
const TIPS = ['Zıplamak için düğmeyi basılı tut, rampanın ucunda bırak.', 'Merdivende sola itersen duvara, sağa itersen dama çıkarsın.', 'Yere değmeden hareketi bitir, yoksa düşersin.', 'Üstteki çubuk dolunca Deli Mod açılır: puanlar ikiye katlanır.', 'Dişlilerin yüzde doksanını topla, üçüncü yıldız senin.', 'Dayı peşindeyse fren yok. Hızlan!', 'Rampadan önce hareket düğmesini basılı tut: uçta kendi zıplar.', 'İnişte iki teker aynı anda yere değerse hızın artar.'];
export const HINTS = {
  steer: { key: ['left', 'right'], text: 'Sağa sola kay, dişlileri topla', keys: '← →', touch: ['goleft', 'goright'] }, jump: { key: 'action', text: 'Basılı tut, tepenin ucunda bırak', keys: 'Boşluk', touch: 'ZIPLA' }, flipB: { air: true, key: 'left', text: 'Havadayken bas: geri takla', keys: '←', touch: 'back' }, flipF: { air: true, key: 'right', text: 'Havadayken bas: ileri takla', keys: '→', touch: 'front' },
  trick: { air: true, key: 'moves', text: 'Havadayken bir düğmeye dokun', keys: '3', touch: 'HAREKET' }, fast: { key: 'right', text: 'Yerde basılı tut: daha hızlı pedal', keys: '→', touch: 'front' }, manual: { key: 'left', text: 'Yerde basılı tut: tek teker', keys: '←', touch: 'back' }, crazy: { text: 'Çubuk dolunca Deli Mod açılır' },
  dayi: { text: 'Dayı peşinde! Hızlan, terliklerden kaç' },
};
// The same tips for riders who steer with the stick
const FREE = {
  steer: { key: ['left', 'right'], text: 'Sağa sola it: dişlileri topla', touch: 'stick' }, jump: { key: 'action', text: 'Basılı tut, rampanın ucunda bırak', touch: 'ZIPLA' }, flipB: { air: true, key: 'flipb', text: 'Tek dokun: geri takla', keys: 'Q', touch: 'back' }, flipF: { air: true, key: 'flipf', text: 'Tek dokun: ileri takla', keys: 'E', touch: 'front' },
  fast: { key: 'up', text: 'Yukarı it: hızlı pedal', keys: '↑', touch: 'stick' }, brake: { key: 'brake', text: 'Aşağı çek: fren', keys: '↓', touch: 'stick' }, transfer: { key: 'left', text: 'Sola it: merdivenin yanındaki duvara çık', keys: '←', touch: 'stick' },
};
export const hintOf = (id, free) => (free && FREE[id] ? { ...HINTS[id], ...FREE[id] } : HINTS[id]);
const SHOUT = {
  dayi: { start: ['Heey! Yavaş evladım!', 'Hop hop hop!', 'Çayımı döktün!'], shout: ['Gel buraya!', 'Dur, kaçma!', 'Burası yarış pisti mi?', 'Babanı tanıyorum!', 'Merdivenden inilir mi öyle?', 'O bisikleti alırım!'], throw: ['Al sana terlik!', 'Tut bunu!'], caught: ['Yakaladım!'], escape: ['Eve de mi gitmeyeceksin!', 'Yarın yine geç buradan!', 'Dizlerim, dizlerim…'], hit: ['Oh olsun!'] },
  teyze: { shout: ['Saksılarım!', 'Aaa, terbiyesiz!', 'Yeni sildim orayı!'], hit: ['İyi mi oldu?'], miss: ['Terliğimi geri getir!'] }, kopek: {},
};

export class UI {
  constructor(root, game) { this.root = root; this.g = game; this.scr = null; this.name = ''; this.last = {}; this.toasts = 0; this.touch = false; this._hud(); }
  get s() { return this.g.save.d; }
  async init() { this._setTouch(); this.g.input.listen('press', () => { if (this.g.input.kind === 'touch' && !this.touch) this._setTouch(true); }); addEventListener('pointerdown', (e) => { if (e.pointerType === 'touch' && !this.touch) this._setTouch(true); }, true); addEventListener('keydown', () => { if (this.touch && this.s.set.touch !== 'on') this._setTouch(false); }, true); }
  _setTouch(v = null) { const m = this.s.set.touch; this.touch = m === 'on' ? true : m === 'off' ? false : v ?? matchMedia('(pointer: coarse)').matches; this.root.classList.toggle('touch', this.touch); this.root.classList.toggle('swap', !!this.s.set.swap); this.root.style.setProperty('--ts', this.s.set.touchSize || 1); }

  // ---- riding display ------------------------------------------------------------------------------------------------------
  _hud() {
    const h = this.h = el(`<div class="hud" hidden><div class="tl"><div class="score">0</div><div class="flow"><i></i></div><div class="under"><span class="mult">×1</span><span class="lives" hidden></span><span class="state"></span></div></div>
      <div class="map"><svg preserveAspectRatio="none"><path/></svg><svg class="done" preserveAspectRatio="none"><path/></svg><i></i></div><div class="tr"><div class="time">0:00,0</div><div class="gears">${icon('gear')}<span>0</span></div></div><button class="pausebtn" aria-label="Duraklat">${icon('pause')}</button>
      <div class="live" hidden></div><div class="pts"></div><div class="speed"><span>0</span><small>km/sa</small></div></div>`);
    this.pads = el(`<div class="pads"><div class="zone zl"></div><div class="zone zr"></div><div class="btn b1">${icon('back')}${icon('goleft')}</div><div class="btn b2">${icon('front')}${icon('goright')}</div><div class="stick"><i class="up">${icon('goright')}</i><i class="dn">${icon('goright')}</i><b></b></div><div class="btn b3">ZIPLA</div><div class="moves">${MOVES.map(([k, n]) => `<i data-k="${k}">${trickIcon(k)}<b>${n}</b></i>`).join('')}</div></div>`); this.moves = [...this.pads.querySelectorAll('.moves i')]; this.over = el('<div class="over"></div>'); this.root.append(h, this.pads, this.over);
    const q = (s) => h.querySelector(s); this.e = { score: q('.score'), flow: q('.flow i'), mult: q('.mult'), lives: q('.lives'), state: q('.state'), time: q('.time'), gears: q('.gears span'), gbox: q('.gears'), speed: q('.speed span'), live: q('.live'), pts: q('.pts'), map: q('.map svg'), done: q('.map .done'), p0: q('.map path'), p1: q('.map .done path'), dot: q('.map i'), b3: this.pads.querySelector('.b3') };
    q('.pausebtn').addEventListener('click', () => this.g.pause()); this.way = new WayHud(this); this._touchZones();
  }
  _touchZones() {
    const I = this.g.input, [zl, zr] = this.pads.querySelectorAll('.zone'), [b1, b2, b3] = this.pads.querySelectorAll('.btn'), ptr = new Map();
    const side = (e) => { const a = b1.getBoundingClientRect(), b = b2.getBoundingClientRect(); return e.clientX < (Math.min(a.left, b.left) + Math.max(a.right, b.right)) / 2 ? 'left' : 'right'; };
    // the stick: it appears under the thumb; its way from there is the steering (sideways), pedal and brake (up and down), flips in the air
    const st = this.pads.querySelector('.stick'), knob = st.querySelector('b'), T = { id: null, x: 0, y: 0 }, R = () => 44 * (this.s.set.touchSize || 1), free = () => this.root.classList.contains('free'), curve = (v) => Math.sign(v) * Math.min(1, Math.abs(v)) ** 1.25;
    const move = (e) => { const r = R(); let dx = (e.clientX - T.x) / r, dy = (e.clientY - T.y) / r; const l = Math.hypot(dx, dy); if (l > 1.5) { T.x += (dx - dx / l * 1.5) * r; T.y += (dy - dy / l * 1.5) * r; dx *= 1.5 / l; dy *= 1.5 / l; } const m = Math.max(1, Math.hypot(dx, dy)); I.held.x = curve(dx); I.held.y = Math.abs(dy) < 0.3 ? 0 : curve(-dy); knob.style.transform = `translate(${dx / m * r}px, ${dy / m * r}px)`; };
    const down = (e) => { T.id = e.pointerId; T.x = e.clientX; T.y = e.clientY; const q = this.pads.getBoundingClientRect(); st.style.left = `${e.clientX - q.left}px`; st.style.top = `${e.clientY - q.top}px`; st.style.bottom = 'auto'; st.classList.add('on'); I.kind = 'touch'; I.emit('press', 'stick'); move(e); };
    const off = () => { T.id = null; I.held.x = I.held.y = 0; knob.style.transform = ''; st.classList.remove('on'); st.style.left = st.style.top = st.style.bottom = ''; };
    // the right thumb: the jump button, over it one button for every trick. The nearest one counts, so a thumb that is a little off still hits
    const slide = new Map(), near = (e, now) => { let best = null, d = 1e9; for (const n of [b3, ...this.moves]) { const r = n.getBoundingClientRect(), k = n === b3 ? 'action' : n.dataset.k, q = Math.hypot(Math.max(r.left - e.clientX, 0, e.clientX - r.right), Math.max(r.top - e.clientY, 0, e.clientY - r.bottom)) - (k === now ? 8 : 0); if (q < d) { d = q; best = k; } } return best; };
    const put = (id, k) => { const o = ptr.get(id); if (o === k) return; if (o) I.set(o, false, 'touch' + id); if (k) { ptr.set(id, k); I.set(k, true, 'touch' + id); } else ptr.delete(id); b1.classList.toggle('on', !!I.held.left); b2.classList.toggle('on', !!I.held.right); b3.classList.toggle('on', !!I.held.action); };
    zl.addEventListener('pointerdown', (e) => { e.preventDefault(); try { zl.setPointerCapture(e.pointerId); } catch { /* synthetic */ } if (free()) { if (T.id === null) down(e); return; } put(e.pointerId, side(e)); }); zl.addEventListener('pointermove', (e) => { if (T.id === e.pointerId) move(e); else if (ptr.has(e.pointerId)) put(e.pointerId, side(e)); });
    zr.addEventListener('pointerdown', (e) => { e.preventDefault(); try { zr.setPointerCapture(e.pointerId); } catch { /* synthetic */ } slide.set(e.pointerId, this.pads.classList.contains('air')); put(e.pointerId, near(e)); }); zr.addEventListener('pointermove', (e) => { if (ptr.has(e.pointerId) && slide.get(e.pointerId)) put(e.pointerId, near(e, ptr.get(e.pointerId))); });
    for (const z of [zl, zr]) for (const t of ['pointerup', 'pointercancel', 'lostpointercapture']) z.addEventListener(t, (e) => { if (e.pointerId === T.id) off(); slide.delete(e.pointerId); put(e.pointerId, null); }); this.pads.addEventListener('contextmenu', (e) => e.preventDefault());
    this._releasePads = () => { ptr.clear(); slide.clear(); off(); for (const b of [b1, b2, b3]) b.classList.remove('on'); };
  }
  _map() { const t = this.g.track, e = this.e, P = this.prof = profileOf(t, 100); for (const v of [e.map, e.done]) v.setAttribute('viewBox', '0 0 100 40'); const d = P.map((p, i) => `${i ? 'L' : 'M'}${(p[0] * 100).toFixed(2)} ${(4 + p[1] * 32).toFixed(2)}`).join(''); e.p0.setAttribute('d', d); e.p1.setAttribute('d', d); this.last.map = t; }
  hud(d) {
    const e = this.e, L = this.last, W = d.way || '', far = W === 'last' || W === 'chase', put = (k, n, v) => { if (L[k] !== v) { L[k] = v; n.textContent = v; } }; if (L.map !== this.g.track) this._map(); if (L.way !== W) { L.way = W; L.score = L.time = L.state = null; this.root.dataset.way = W; }
    L.shown = L.shown ?? 0; const ds = d.score - L.shown; L.shown = Math.abs(ds) < 8 ? d.score : L.shown + ds * 0.18; { const s = num(L.shown); if (!far) put('score', e.score, s); if (L.wide !== s.length > 8) { L.wide = s.length > 8; e.score.classList.toggle('wide', L.wide); } } put('mult', e.mult, '×' + d.mult); if (!far && W !== 'free') put('time', e.time, clockText(d.time)); put('gears', e.gears, W && W !== 'duel' ? String(d.gears) : `${d.gears}/${d.gearsTotal}`); put('speed', e.speed, String(Math.round(d.speed)));
    if (L.lives !== d.lives) { L.lives = d.lives; e.lives.hidden = d.lives < 0; e.lives.innerHTML = d.lives < 0 ? '' : [0, 1, 2].map((i) => icon('heart', i < d.lives ? 'on' : '')).join(''); }
    const f = Math.round(clamp(d.flow, 0, 1) * 200) / 200; if (L.flow !== f) { L.flow = f; e.flow.style.transform = `scaleX(${f})`; } const cz = d.crazy > 0; if (L.cz !== cz) { L.cz = cz; this.h.classList.toggle('crazy', cz); } put('state', e.state, cz ? 'Deli Mod' : d.manual > 0.3 ? `Tek teker ${d.manual.toFixed(1).replace('.', ',')} sn` : W === 'last' && d.mark ? `Rekor ${num(d.mark)} m` : ''); this.way.draw(d);
    const pr = Math.round(d.progress * 500) / 5; if (L.pr !== pr) { L.pr = pr; e.done.style.clipPath = `inset(-10px ${100 - pr}% -10px -10px)`; const q = this.prof[Math.round(pr)] || [0, 0]; e.dot.style.left = pr + '%'; e.dot.style.top = `${(4 + q[1] * 32) * 2.5}%`; }
    const lv = d.live || ''; if (L.live !== lv) { L.live = lv; e.live.hidden = !lv; e.live.classList.toggle('long', lv.length > 15); e.live.classList.toggle('low', !!d.low); L.low = !!d.low; if (lv) { const t = this.over.querySelector('.toast:not(.crazyt)'); if (t) t.remove(); } if (lv) e.live.innerHTML = `${esc(lv)}<small></small>`; L.lp = null; } if (lv && L.lp !== d.livePts) { L.lp = d.livePts; e.live.lastElementChild.textContent = d.livePts ? '+' + num(d.livePts) : ''; }
    if (lv && L.low !== !!d.low) { L.low = !!d.low; e.live.classList.toggle('low', L.low); }
    { const f = !!this.g.run?.free; if (L.free !== f) { L.free = f; this.root.classList.toggle('free', f); } }
    if (this.touch) { const air = d.air > 0.12; if (L.b3 !== air) { L.b3 = air; this.pads.classList.toggle('air', air); e.b3.textContent = air ? (this.g.run.assist ? 'HAREKET' : 'BARSPIN') : 'ZIPLA'; e.b3.classList.toggle('small', air); }
      // lit: going on now or under the thumb; faded: no room for it any more before the landing
      const R = this.g.run, T = R.tricks, S = R.sim; for (const n of this.moves) { const k = n.dataset.k, on = this.g.input.held[k] || T.cur === k || (S.flip && (S.flip.dir > 0 ? 'flipb' : 'flipf') === k), c = on ? 'on' : air && !T.fits(k, 0.07) ? 'no' : ''; if (n.className !== c) n.className = c; } }
  }
  toast(html, cls = '', ms = 1350) { const old = this.over.querySelectorAll('.toast'); for (const o of old) o.remove(); const t = el(`<div class="toast ${cls}" style="animation-duration:${ms}ms">${html}</div>`); this.over.append(t); { const w = t.offsetWidth, W = innerWidth * 0.94; if (w > W) t.style.fontSize = `${Math.floor(parseFloat(getComputedStyle(t).fontSize) * W / w)}px`; } setTimeout(() => t.remove(), ms); }
  _points(name, pts, cls = '') { const n = el(`<div class="${cls}">${esc(name)}${pts ? ` <b>+${num(pts)}</b>` : ''}</div>`); this.e.pts.append(n); while (this.e.pts.children.length > (this.root.classList.contains('behind') ? 2 : 4)) this.e.pts.firstChild.remove(); setTimeout(() => n.remove(), 1700); }
  landed(e) { const s = e.scored; if (!s?.points && e.air < 0.75) return; if (s?.points && s.name) this.toast(`${esc(s.name)}<small>${pick(GRADE[e.grade])} +${num(s.points)}</small>`, e.grade + (s.name.length > 17 ? ' long' : ''), 1350); else if (e.grade !== 'good') this.toast(`<small>${pick(GRADE[e.grade])}</small>`, e.grade, 1000); if (s?.points) this._points(s.name || 'Hava', s.points); }
  crashed(e, lives) { this.toast(lives === 0 ? 'Yolun sonu!' : pick(OUCH[e.reason] || OUCH.default) + (lives > 0 ? `<small>${lives} can kaldı</small>` : ''), 'crash', 1350); }
  bonus(e) { this._points(e.name || 'Kırdın', e.points, e.timed ? 'timed' : ''); if (e.timed) this._flash('hit', this.e.b3, 420); }
  _flash(cls, n, ms) { n.classList.remove(cls); void n.offsetWidth; n.classList.add(cls); setTimeout(() => n.classList.remove(cls), ms); }
  gear() { const g = this.e.gbox; g.classList.remove('pop'); void g.offsetWidth; g.classList.add('pop'); }
  crazy(on) { if (on) this.toast('<span>DELİ MOD</span><small>Puanlar ikiye katlandı</small>', 'crazyt', 1700); }
  checkpoint(e) { this._points(`Ara nokta ${e.index + 1}`, 0); }
  respawned() {}
  finished(r, tour) {
    if (r?.way === 'duel') { this.pads.classList.remove('on'); this._releasePads(); this.toast(r.r.win ? `Kazandın!<small>${esc(r.r.foe)} geride kaldı</small>` : `${esc(r.r.foe)} kazandı<small>Bir daha dene</small>`, r.r.win ? 'perfect' : 'sketchy', 2200); return; }
    this.pads.classList.remove('on'); this._releasePads(); const T = tour, why = T && { full: 'Üç canın da duruyor', back: 'Düşmedin: bir can geri geldi', fell: `${T.lives} can kaldı`, lazy: T.done ? 'Hareket yok, son can da gitti' : `${NEED} hareket yapmadın: bir can gitti` }[T.why];
    this.toast(T ? `${T.stage + 1}. harita bitti<small>${why}</small>` : 'Finiş!', T?.why === 'lazy' ? 'sketchy' : 'perfect', T ? 2500 : 1900);
  }
  countdown(n) { this.over.querySelector('.count')?.remove(); const c = el(`<div class="count">${n || 'Sür!'}</div>`); this.over.append(c); setTimeout(() => c.remove(), 760); const T = this.g.tour; if (!n && T && !this.g.run.time) setTimeout(() => { if (this.name === 'hud') this.toast(`${T.stage + 1}. harita<small>${T.stage ? 'Daha hızlı, daha zor' : `Düşme, her haritada ${NEED} hareket yap`}</small>`, '', 1700); }, 780); }
  // What the neighbours have to say, in a bubble over their heads (place(x, y): from the game, every frame)
  shout(kind, what) { const L = SHOUT[kind]?.[what]; if (!L) return; this.say?.remove(); const n = this.say = el(`<div class="say">${pick(L)}</div>`); this.over.append(n); this.sayW = n.offsetWidth; clearTimeout(this._sayT); this._sayT = setTimeout(() => { n.remove(); if (this.say === n) this.say = null; }, 1700); }
  place(x, y) { if (this.say) this.say.style.transform = `translate(-50%, -100%) translate(${Math.round(x)}px, ${Math.round(y)}px)`; }
  // A goal has been reached in the middle of the ride
  goal(q) { const n = el(`<div class="gdone">${lineIcon('check')}<span>Görev tamam<small>${esc(q.text)}</small></span><b>${icon('gear')}+${q.pay}</b></div>`); this.over.append(n); setTimeout(() => n.remove(), 3200); }
  hint(id) { const H = hintOf(id, this.g.run?.free); if (!H) return; this.clearHint(); const key = this.touch ? [].concat(H.touch || []).map((t) => (t === 'stick' ? '<kbd class="st"><b></b></kbd>' : `<kbd>${/^[a-z]/.test(t) ? icon(t) : t}</kbd>`)).join('') : H.keys ? `<kbd>${H.keys}</kbd>` : ''; this.tip = el(`<div class="tip">${key}<span>${H.text}</span></div>`); this.over.append(this.tip); const F = this.g.run?.free; for (const k of [].concat(H.key || [])) this.pads.querySelector(k === 'action' ? '.b3' : k === 'moves' ? '.moves' : k.startsWith('flip') ? `.moves [data-k=${k}]` : F ? '.stick' : k === 'left' ? '.b1' : '.b2')?.classList.add('want'); clearTimeout(this._tipT); this._tipT = setTimeout(() => this.clearHint(), 4200); }
  clearHint() { this.tip?.remove(); this.tip = null; for (const b of this.pads.querySelectorAll('.want')) b.classList.remove('want'); }

  // ---- screens -------------------------------------------------------------------------------------------------------------
  show(name, data) {
    this.name = this.root.dataset.scr = name; this.shut(); this.scr?.remove(); this.scr = null; const ride = name === 'hud'; this.h.hidden = !(ride || name === 'pause'); this.pads.classList.toggle('on', ride); if (!ride) { this._releasePads(); this.clearHint(); } if (name === 'menu' || name === 'results') { this.over.replaceChildren(); this.last = {}; }
    if (ride) { this.last.shown = this.g.run.tricks.score; return; } const f = this['_' + name]; if (f) { this.scr = f.call(this, data); this.root.append(this.scr); this.scr.ready?.(); if (!this.touch) this.scr.querySelector('[data-first]')?.focus({ preventScroll: true }); }
  }
  refresh() { this._setTouch(); }
  back() { if (this.name === 'privacy') this.show('settings'); else if (this.name === 'garage') this.g.leaveGarage(); else if (this.name === 'goals') this.show('menu'); else if (this.name === 'help' && this.sub) { this.sub = false; this.show('settings'); } else if (this.name === 'settings' || this.name === 'help') this.show(this.from || 'menu'); else if (this.name === 'results') this.g.quit(); }
  _on(root, map) { root.addEventListener('click', (e) => { const b = e.target.closest('[data-a]'); if (!b || b.disabled) return; const [a, v] = b.dataset.a.split(':'); this.g.sfx(a === 'back' ? 'uiBack' : 'ui'); map[a]?.(v, b, e); }); return root; }
  // A sheet over the screen that is open. shut(): closes it again → true: there was one (back button of the phone)
  sheet(html, map) { this.shut(); const v = el('<div class="veil"></div>'), n = this._on(el(`<div class="sheet">${html}</div>`), map); v.addEventListener('click', () => { this.g.sfx('uiBack'); this.shut(); }); this.root.append(v, n); this.open = [v, n]; n.querySelector('.on')?.scrollIntoView({ block: 'nearest' }); return n; }
  shut() { const o = this.open; if (!o) return false; this.open = null; for (const n of o) n.remove(); return true; }

  // ---- loading: the picture of the trail, its name, and its line that fills up on the way down ----
  loading(id, p) { const L = levelById(id); if (this.name !== 'loading') { this.show('loading', L); } const b = this.scr?.querySelector('.run'); if (b) b.style.clipPath = `inset(-10px ${(100 - p * 100).toFixed(1)}% -10px -10px)`; }
  _loading(L) { const T = this.g.tour; return el(`<div class="scr home load"><div class="hero"><i class="on" style="background-image:url(${heroOf(L.id)})"></i></div><div class="top"><h1>Dik İniş</h1></div><div class="bottom">${T ? `<b>${T.stage + 1}. harita${T.stage ? ', daha hızlı' : ''}</b>` : ''}<h2>${esc(L.name)}</h2><p class="info">${T ? (T.lives < LIVES ? 'Düşmeden bitir, bir can geri gelsin.' : 'Üç canın var, her düşüş bir can götürür.') : pick(TIPS)}</p><div class="prof">${['rest', 'run'].map((c) => `<svg class="${c}" viewBox="0 0 100 34" preserveAspectRatio="none" style="${c === 'run' ? 'clip-path:inset(-10px 100% -10px -10px)' : ''}"><path d="${L.path || ''}"/></svg>`).join('')}</div></div></div>`); }
  _purse(more = '') { return `<div class="purse"><span>${icon('gear')}${num(this.s.gears)}</span><span>${icon('star')}${this.g.save.stars()}</span>${more}</div>`; }
  _stars(id) { const b = this.g.save.best(id), s = b?.stars || []; return `<span class="stars">${[0, 1, 2].map((i) => icon('star', s[i] ? 'on' : '')).join('')}${b && b.score >= levelById(id)?.goals.gold ? '<em>Altın</em>' : ''}</span>`; }

  // ---- the first screen: one trail at a time; the next one is a swipe away ----
  _menu() {
    const g = this.g, W = g.ways, list = () => LEVELS.filter((l) => !l.endless && (W.fixed ? l.id === W.fixed : l.ready)), sel = () => { const L = list(); return L.find((l) => l.id === this.s.level) || L[0] || LEVELS[0]; };
    const info = (l) => { if (!W.open(l)) return `${lineIcon('lock')}<span>${esc(l.line)}</span>`; const race = W.pick.id === 'race' || W.pick.id === 'tour', b = g.save.best(l.id); return `${race ? this._stars(l.id) : ''}<span>${race ? (b ? `En iyi ${num(b.score)}, ${clockText(b.time)}` : esc(l.line)) : wayBest(W, l.id) || esc(l.line)}</span>`; };
    const n = el(`<div class="scr home"><div class="hero"></div><div class="top"><h1>Dik İniş</h1>${this._purse(`<button data-a="full" aria-label="Tam ekran">${lineIcon('full')}</button>`)}</div><div class="bottom"><div class="names" role="tablist" aria-label="Parkur"></div><div class="info"></div><svg class="prof" viewBox="0 0 100 34" preserveAspectRatio="none"><path/></svg><div class="wp"></div><button class="go" data-a="play" data-first></button><div class="nav">${g.hasGarage ? `<button data-a="garage">${lineIcon('bike')}Garaj${shopBadge(g)}</button>` : ''}<button data-a="goals">${lineIcon('goals')}Görevler${goalsBadge(W.goals)}</button><button data-a="settings">${lineIcon('set')}Ayarlar</button></div></div></div>`);
    const q = (s) => n.querySelector(s), row = q('.names'), hero = q('.hero'), go = q('.go'); let wait = 0, late = 0;
    // the map that is loaded shows itself; every other one has a picture
    const look = (l) => { const live = g.world && g.def?.id === l.id; let i = [...hero.children].find((c) => c.dataset.id === l.id); if (!live && !i) { i = document.createElement('i'); i.dataset.id = l.id; i.style.backgroundImage = `url(${heroOf(l.id)})`; hero.append(i); void i.offsetWidth; } for (const c of hero.children) c.classList.toggle('on', c === i && !live); };
    const draw = () => { const l = sel(), need = W.open(l) ? 0 : l.need - g.save.stars(); for (const b of row.children) { const on = b.dataset.a === 'pick:' + l.id; b.classList.toggle('on', on); b.setAttribute('aria-selected', on); } q('.info').innerHTML = info(l); q('.prof path').setAttribute('d', l.path || ''); go.disabled = need > 0; go.textContent = need > 0 ? `${need} yıldız daha gerekli` : 'Sür'; look(l); };
    const to = (b, smooth = true) => { if (!b) return; wait = performance.now() + (smooth ? 700 : 60); row.scrollTo({ left: b.offsetLeft - row.firstElementChild.offsetLeft, behavior: smooth ? 'smooth' : 'auto' }); clearTimeout(late); if (smooth) late = setTimeout(() => to(row.querySelector('.on'), false), 720); };
    const fill = () => { const L = list(); row.innerHTML = L.map((l) => `<button role="tab" data-a="pick:${l.id}">${esc(l.name)}</button>`).join(''); row.classList.toggle('one', L.length < 2); q('.wp').innerHTML = wayPick(W); draw(); to(row.querySelector('.on'), false); };
    const choose = (id) => { if (sel().id === id) return; this.s.level = id; g.save.write(); draw(); }, step = (d) => { const b = row.querySelector('.on'), t = d > 0 ? b?.nextElementSibling : b?.previousElementSibling; if (!t) return; g.sfx('ui'); choose(t.dataset.a.slice(5)); to(t); };
    row.addEventListener('scroll', () => { if (performance.now() < wait) return; const x = row.scrollLeft, x0 = row.firstElementChild?.offsetLeft || 0; let best = null, d = 1e9; for (const b of row.children) { const e = Math.abs(b.offsetLeft - x0 - x); if (e < d) { d = e; best = b; } } if (best && d < 60) choose(best.dataset.a.slice(5)); }, { passive: true });
    let sx = null; n.addEventListener('pointerdown', (e) => { sx = e.target.closest('button, .names') ? null : [e.clientX, e.clientY]; }); n.addEventListener('pointerup', (e) => { if (!sx) return; const dx = e.clientX - sx[0], dy = e.clientY - sx[1]; sx = null; if (Math.abs(dx) > 42 && Math.abs(dx) > 1.4 * Math.abs(dy)) step(dx < 0 ? 1 : -1); }); n.addEventListener('keydown', (e) => { if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') step(e.key === 'ArrowRight' ? 1 : -1); });
    fill(); document.fonts?.load('italic 800 66px "Barlow Condensed"').then(() => to(row.querySelector('.on'), false)).catch(() => {}); n.ready = () => { to(row.querySelector('.on'), false); setTimeout(() => { for (const l of list()) if (l.id !== g.def?.id) new Image().src = heroOf(l.id); }, 600); };
    return this._on(n, { pick: (id, b) => { if (b.classList.contains('on')) { if (W.open(sel())) g.play(id); return; } choose(id); to(b); }, play: () => g.play(sel().id), settings: () => { this.from = 'menu'; this.show('settings'); }, goals: () => this.show('goals'), garage: () => g.garage(), full: () => g.fullscreen(),
      foe: (i) => { W.S.foe = +i; g.save.write(); q('.wp').innerHTML = wayPick(W); draw(); }, opt: (k) => { W.S.opt[k] = !W.S.opt[k]; g.save.write(); q('.wp').innerHTML = wayPick(W); },
      ways: () => this.sheet(`<h2>Nasıl süreceksin?</h2>${wayList(W, sel().id)}`, { way: (id) => { W.choose(id); this.shut(); fill(); } }) });
  }
  _goals() { return goalsScreen(this); }
  _garage() { return garageScreen(this); }

  // ---- pages: what is read is above, the button to press is always at the bottom ----
  page(cls, html, acts, map) { return this._on(el(`<div class="scr page ${cls}"><div class="in">${html}</div>${acts ? `<div class="acts">${acts}</div>` : ''}</div>`), map); }
  head(t) { return `<div class="head"><h2>${t}</h2><button class="x" data-a="back" aria-label="Kapat">${lineIcon('x')}</button></div>`; }
  _pause() {
    const g = this.g, got = g.run.got + (g.tour?.sum.gears || 0), line = (a, t) => `<button data-a="${a}">${t}</button>`;
    return this.page('low', `<h2>Mola</h2>${got ? `<p class="got">${icon('gear')}<span>${got} dişli topladın</span></p>` : ''}${wayPause(g.ways)}<div class="list">${g.tour ? '' : line('re', 'Baştan başla')}${line('settings', 'Ayarlar')}${line('help', 'Nasıl oynanır')}${line('quit', g.tour ? 'Turu bitir' : g.ways.mode?.loop && g.run.metres >= 150 ? 'Burada bitir' : 'Menüye dön')}</div>`, '<button class="go" data-a="go" data-first>Devam et</button>',
      { go: () => g.resume(), to: (x) => { g.ways.mode?.back?.(+x); g.resume(); }, re: () => { g.audio?.resume?.(); g.restart(); }, quit: () => g.quit(), settings: () => { this.from = 'pause'; this.show('settings'); }, help: () => { this.from = 'pause'; this.show('help'); } });
  }
  _help() {
    const t = this.touch, K = (...k) => `<span>${k.map((x) => `<kbd>${x}</kbd>`).join('')}</span>`, stick = '<span><kbd class="st"><b></b></kbd></span>', easy = this.s.set.help === 'easy';
    const rows = !easy ? (t ? [[stick, 'Sol başparmak. Yana it: yön. Yukarı: hızlı pedal. Aşağı: fren'], [K('ZIPLA'), 'Basılı tut, bırakınca zıplarsın. Uzun basarsan daha yüksek'], [K('Superman'), 'Her hareketin kendi düğmesi var. Havada bir kez dokun, hareket kendi tamamlanır. Soluk düğmeye süre yetmez'], [K('360'), 'Kolayı: rampadan önce düğmeyi basılı tut. Uçta kendi zıplar ve o hareketi yapar'], [K('HAREKET'), 'Havada dokun: oyun senin için bir hareket seçer'], [stick, 'Taklayı çubukla da atabilirsin: havada aşağı çek ya da yukarı it, bırakınca durur'], [K('ZIPLA', '→'), 'Merdivende yana it ya da zıpla: sola duvara, sağa dama transfer']] : [[K('←', '→'), 'Yön. Zıplarken basılı tut: transfer'], [K('↑'), 'Yerde hızlı pedal, havada ileri takla'], [K('↓'), 'Yerde fren, havada geri takla'], [K('Boşluk'), 'Basılı tut, bırakınca zıplarsın. Havada dokun: hareket'], [K('Q', 'E'), 'Tek dokunuşla geri ve ileri takla'], [K('1', '2', '3', '4', '5', '6'), 'İstediğin hareket. Rampadan önce basılı tutarsan onunla zıplarsın'], [K('P'), 'Mola'], [K('R'), 'Baştan']])
      : t ? [[K('ZIPLA'), 'Basılı tut, tepenin ucunda bırak: zıplarsın'], [K('HAREKET'), 'Aynı düğme havada bir hareket seçer. Belirli bir hareket için onun düğmesine dokun'], [K(icon('goleft'), icon('goright')), 'Yerde sola ve sağa kayarsın'], [K(icon('back'), icon('front')), 'Havada aynı düğmeler geri ve ileri takla atar']]
      : [[K('Boşluk'), 'Basılı tut, tepenin ucunda bırak: zıplarsın'], [K('Boşluk'), 'Havada hareket yapar. Basılı tutarsan poz uzar'], [K('←', '→'), 'Yerde sola ve sağa, havada geri ve ileri takla'], [K('↓'), 'Fren'], [K('1', '2', '3', '4', '5', '6'), 'İstersen belirli bir hareketi kendin seç'], [K('P'), 'Mola'], [K('R'), 'Baştan']];
    return this.page('', `${this.head('Nasıl oynanır')}<p>${easy ? 'Bisiklet kendi pedal çeviriyor. Senin işin havada gösteri yapmak.' : 'Bisiklet sende: yön, hız, zıplama ve takla senin elinde.'}</p><div class="keys">${rows.map(([k, d]) => `${k}<div>${d}</div>`).join('')}</div><p style="margin-top:18px">Hareketler üstteki çubuğu doldurur. Dolunca Deli Mod açılır: hızlanırsın, puanlar ikiye katlanır, dişliler sana uçar.</p><p>Her haritada üç yıldız var: puan, süre ve dişlilerin %90’ı. Yıldızlar yeni haritaları açar.</p>`, '<button class="go" data-a="back" data-first>Anladım</button>', { back: () => this.back() });
  }
  _settings() {
    const S = this.s.set, g = this.g, seg = (k, o) => `<div class="seg seg-${k}">${o.map(([v, n]) => `<button data-a="set:${k}=${v}" class="${String(S[k]) === String(v) ? 'on' : ''}">${n}</button>`).join('')}</div>`, two = (k, a = 'Açık', b = 'Kapalı') => seg(k, [[true, a], [false, b]]), row = (t, c, side = '', small = '') => `<div class="row ${side}"><div>${t}${small}</div>${c}</div>`, range = (id, k, t) => `<label class="row side" for="${id}"><span>${t}</span><input id="${id}" type="range" min="0" max="1" step="0.05" value="${S[k]}" style="--v:${S[k]}" data-k="${k}"></label>`;
    const n = this.page('', `${this.head('Ayarlar')}
      <h3>Oynanış</h3>${row('Kontrol', seg('help', [['normal', 'Bende'], ['easy', 'Yardımlı'], ['expert', 'Usta']]), '', '<small>Bende: her şeyi sen yaparsın. Yardımlı: oyun pedal çevirir, taklayı bitirir. Usta: hiç yardım yok.</small>')}${row('Titreşim', two('vibrate'), 'side')}
      <h3>Ses</h3>${range('v1', 'sfx', 'Efektler')}${range('v2', 'music', 'Müzik')}
      <h3>Görüntü</h3>${row('Kalite', seg('quality', [['auto', 'Otomatik'], ['low', 'Düşük'], ['medium', 'Orta'], ['high', 'Yüksek'], ['ultra', 'Ultra']]), '', `<small class="q-now">${this._now()}</small>`)}${row('Kamera', seg('view', [['auto', 'Otomatik'], ['behind', 'Arkadan'], ['side', 'Yandan']]))}${row('Kamera uzaklığı', seg('dist', [['near', 'Yakın'], ['mid', 'Orta'], ['far', 'Uzak']]))}${row('Sarsıntı', two('shake'), 'side')}
      <h3>Düğmeler</h3>${row('Boy', seg('touchSize', [[0.85, 'Küçük'], [1, 'Orta'], [1.2, 'Büyük']]))}${row('Zıpla düğmesi', two('swap', 'Solda', 'Sağda'), 'side')}${row('Ekranda düğmeler', seg('touch', [['auto', 'Otomatik'], ['on', 'Açık'], ['off', 'Kapalı']]))}
      <div class="list" style="margin-top:22px"><button data-a="help">Nasıl oynanır</button><button data-a="privacy">Gizlilik</button><button data-a="wipe">İlerlemeyi sıfırla</button></div>`, '<button class="go" data-a="back" data-first>Tamam</button>',
    { back: () => this.back(), help: () => { this.sub = true; this.show('help'); }, privacy: () => this.show('privacy'), wipe: (v, b) => { if (b.dataset.sure) { b.disabled = true; g.wipe(); } else { b.dataset.sure = 1; b.textContent = 'Emin misin? Her şey silinir. Tekrar bas'; b.scrollIntoView({ block: 'nearest' }); } }, set: (kv, b) => { const [k, raw] = kv.split('='), v = raw === 'true' ? true : raw === 'false' ? false : isNaN(+raw) ? raw : +raw; g.set(k, v); for (const c of b.parentNode.children) c.classList.toggle('on', c === b); } });
    n.addEventListener('input', (e) => { const k = e.target.dataset.k; if (k) { e.target.style.setProperty('--v', e.target.value); g.set(k, +e.target.value); } }); return n;
  }
  // What is really drawn: the level and the size of the picture. Changing it takes a moment
  _now() { const S = this.g.stage; return S?.W ? `Şu an ${{ low: 'düşük', medium: 'orta', high: 'yüksek', ultra: 'ultra' }[S.quality]}: ${S.W}\u00a0×\u00a0${S.H}\u00a0piksel` : ''; }
  quality(busy = false) { const e = this.scr?.querySelector('.q-now'); if (e) e.textContent = busy ? 'Hazırlanıyor…' : this._now(); }
  // The same facts as store/privacy/index.html in short; the shops want them inside the game too
  _privacy() { return this.page('', `${this.head('Gizlilik')}<p>Oyun senden hiçbir veri toplamaz ve hiçbir yere veri göndermez. Hesap, reklam, satın alma ve kullanım ölçümü yoktur.</p><p>Puanların, yıldızların, dişlilerin, seçtiğin sürücü ve ayarların yalnız bu cihazda durur. Biz bunları göremeyiz.</p><p>Silmek için Ayarlar’da “İlerlemeyi sıfırla”ya bas ya da oyunu kaldır.</p><p>Politikanın tamamı ve iletişim adresi, oyunun mağaza sayfasında.</p>`, '<button class="go" data-a="back" data-first>Tamam</button>', { back: () => this.back() }); }
  _trouble(o) { return this.page('low', `<h2>Harita yüklenemedi</h2><p>Bağlantı kopmuş olabilir. İlerlemen kayıtlı.</p>${o.menu ? '<div class="list"><button data-a="menu">Menüye dön</button></div>' : ''}`, '<button class="go" data-a="re" data-first>Tekrar dene</button>', { re: () => o.retry(), menu: () => o.menu() }); }
  // One line about what to do next: the locked trail that needs the fewest stars, and the open goal of this ride that was missed by the least
  _toNext({ def, r }) {
    const g = this.g, G = def.goals, line = (t) => `<div class="note">${icon('star')}<span>${t}</span></div>`; if (G.gold && r.score >= G.gold) return line('Altın yıldızlar senin!');
    const L = LEVELS.filter((l) => l.ready && !g.unlocked(l)).sort((a, b) => a.need - b.need)[0], S = g.save.best(def.id)?.stars || [], open = [];
    if (G.score && !S[0]) open.push([1 - r.score / G.score, `${num(Math.max(10, G.score - r.score))} puan kaldı`]); if (G.time && !S[1]) open.push([(r.time / G.time - 1) * 6, `${Math.max(0.1, r.time - G.time).toFixed(1).replace('.', ',')} saniye daha hızlı ol`]);
    if (!def.endless && !S[2]) { const n = Math.ceil(r.gearsTotal * 0.9) - r.gears; open.push([n / r.gearsTotal * 3, `${Math.max(1, n)} dişli kaldı`]); } open.sort((a, b) => a[0] - b[0]);
    if (!L) return open.length ? '' : G.gold ? line(`Altın yıldızlar için ${num(G.gold)} puan`) : ''; const other = LEVELS.find((l) => l.ready && !l.endless && l !== def && g.unlocked(l) && (g.save.best(l.id)?.stars || []).filter(Boolean).length < 3);
    return line(`${esc(L.name)} için ${L.need - g.save.stars()} yıldız daha${open.length ? ': ' + open[0][1] : other ? `: ${esc(other.name)} haritasını dene` : ''}`);
  }
  // The big number runs up to what was reached
  count(n, v, unit = '') { const e = n.querySelector('.sum'); if (!e || v < 20 || matchMedia('(prefers-reduced-motion: reduce)').matches) return; let t0 = 0; const go = (t) => { t0 ||= t; const k = Math.min(1, (t - t0) / 650); e.textContent = num(v * (1 - (1 - k) ** 3)) + unit; if (k < 1 && e.isConnected) requestAnimationFrame(go); }; e.textContent = 0 + unit; requestAnimationFrame(go); }
  facts(F) { return `<div class="facts">${F.map(([k, v]) => `<div class="${String(v).length > 11 ? 'wide' : ''}">${k}<b>${esc(v)}</b></div>`).join('')}</div>`; }
  _results(R) {
    if (R.way) return wayResults(this, R);
    const g = this.g, { def, r, stars, news, earn, unlocked } = R, G = def.goals; let goals = [[`${num(G.score)} puan`, stars[0], num(r.score)], [`${clockText(G.time)} altı`, stars[1], clockText(r.time)], [`${Math.ceil(r.gearsTotal * 0.9)} dişli`, stars[2], String(r.gears)]]; if (def.endless) goals = STAGES.map((n, i) => [`${n} harita`, stars[i], `${Math.min(r.stages, n)}/${n}`]);
    const next = LEVELS[LEVELS.indexOf(def) + 1], canNext = next?.ready && !next.endless && g.unlocked(next), F = [['En iyi hareket', r.bestTrickName || 'Yok'], ['Hareket', r.tricks], ['Mükemmel iniş', r.perfect ?? 0], ['En uzun hava', `${(r.maxAir || 0).toFixed(1).replace('.', ',')} sn`], ['En yüksek hız', `${Math.round(r.maxSpeed * 3.6)} km/sa`], ['Düşüş', r.crashes], ['Süre', clockText(r.time)]];
    const n = this.page('end', `<p class="where">${esc(def.name)}<span>${icon('gear')}+${num(earn)}</span></p><b class="sum">${num(r.score)}</b>${news.score && !news.first ? '<p class="sub new">Yeni rekor</p>' : ''}<div class="st3">${goals.map(([t, ok, v], i) => `<div class="${ok ? 'ok' : ''}">${icon('star', '" style="animation-delay:' + (0.3 + i * 0.2) + 's')}<b>${v}</b>${t}</div>`).join('')}</div>${unlocked.length ? `<div class="note">${lineIcon('flag')}<span>Yeni parkur açıldı: ${esc(unlocked.map((l) => l.name).join(', '))}</span></div>` : this._toNext(R)}${goalsDone(R.goals)}${tried(g)}${this.facts(F.slice(0, 7))}`,
      `${canNext ? `<button class="go" data-a="next" data-first>Sıradaki: ${esc(next.name)}</button><button data-a="re">Tekrar</button>` : '<button class="go" data-a="re" data-first>Tekrar sür</button>'}${g.hasGarage ? '<button data-a="garage">Garaj</button>' : ''}<button data-a="quit">Menü</button>`, { re: () => g.restart(), next: () => g.next(), quit: () => g.quit(), garage: () => g.garage() }); this.count(n, r.score); return n;
  }
}
